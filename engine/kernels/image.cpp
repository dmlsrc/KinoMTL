#include "engine/kernels/image.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <span>
#include <string>
#include <vector>

#include "engine/kernels/counts.hpp"
#include "engine/kernels/image.h"
#include "engine/kernels/primaries.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::kernels {

namespace {

constexpr Require require("image: ");

void check_reference_views(const runtime::Texture& frame, const runtime::TensorView& output) {
    require(frame.valid() && frame.format() == runtime::PlaneFormat::rgba8_uint,
            "a reference frame must be an rgba8_uint texture over its BGRA codes");
    require(output.dtype == runtime::DType::f16 && output.rank == 3 && output.is_dense() &&
                output.address != 0 && output.address % alignof(_Float16) == 0 &&
                output.dim(2) == 48,
            "the output must be dense F16 [height / 4, width / 4, 48], not " + output.describe());
    require(output.dim(0) > 0 && output.dim(1) > 0 && output.numel() <= std::int64_t{0xffffffff},
            "an output of " + output.describe() + " cannot be written");
}

double lanczos3(double distance) {
    if (distance == 0.0) {
        return 1.0;
    }
    if (std::abs(distance) >= 3.0) {
        return 0.0;
    }
    const double a = std::numbers::pi * distance;
    return 3.0 * std::sin(a) * std::sin(a / 3.0) / (a * a);
}

// Half-pixel centers. Widen the three-lobe window by the source step when reducing the image.
// A boundary window uses just the samples in the image, normalized to preserve a constant.
runtime::Buffer lanczos_axis(runtime::Gpu& gpu, std::uint32_t input, std::int64_t resized,
                             std::int64_t offset, std::uint32_t count, std::uint32_t& taps) {
    const double step = static_cast<double>(input) / static_cast<double>(resized);
    const double spread = std::max(1.0, step);
    const double radius = 3.0 * spread;
    taps = input == resized ? 1u
                            : static_cast<std::uint32_t>(
                                  std::min(static_cast<double>(input), std::ceil(2.0 * radius)));
    std::vector<image::LanczosTap> table(static_cast<std::size_t>(count) * taps);
    for (std::uint32_t i = 0; i < count; ++i) {
        auto row = std::span(table).subspan(static_cast<std::size_t>(i) * taps, taps);
        if (input == resized) {
            row.front() = {static_cast<std::uint32_t>(offset + i), 1.0f};
            continue;
        }
        const double center = (static_cast<double>(offset + i) + 0.5) * step - 0.5;
        const auto first = static_cast<std::uint32_t>(
            std::clamp(std::floor(center - radius) + 1.0, 0.0, static_cast<double>(input - taps)));
        double sum = 0.0;
        for (std::uint32_t k = 0; k < taps; ++k) {
            const double weight = lanczos3((static_cast<double>(first + k) - center) / spread);
            row[k] = {first + k, static_cast<float>(weight)};
            sum += weight;
        }
        for (auto& tap : row) {
            tap.weight = static_cast<float>(tap.weight / sum);
        }
    }
    const auto bytes = std::as_bytes(std::span(table));
    auto buffer =
        gpu.new_buffer(bytes.size(), runtime::Storage::shared, runtime::Residency::activations,
                       "SDR reference Lanczos coefficients");
    buffer.bytes().copy_from(bytes);
    return buffer;
}

}  // namespace

CoverCrop cover_crop(std::int64_t source_width, std::int64_t source_height, std::int64_t width,
                     std::int64_t height) {
    require(source_width > 0 && source_height > 0 && width > 0 && height > 0,
            "a cover crop of " + std::to_string(source_width) + "x" +
                std::to_string(source_height) + " to " + std::to_string(width) + "x" +
                std::to_string(height) + " needs positive sizes");
    const double scale = std::max(static_cast<double>(height) / static_cast<double>(source_height),
                                  static_cast<double>(width) / static_cast<double>(source_width));
    const double resized_height = std::ceil(static_cast<double>(source_height) * scale);
    const double resized_width = std::ceil(static_cast<double>(source_width) * scale);
    require(resized_height < 0x1p63 && resized_width < 0x1p63,
            "the cover resize exceeds the signed 64-bit dimension range");
    CoverCrop crop;
    crop.resized_height = static_cast<std::int64_t>(resized_height);
    crop.resized_width = static_cast<std::int64_t>(resized_width);
    crop.top = (crop.resized_height - height) / 2;
    crop.left = (crop.resized_width - width) / 2;
    crop.scale_y = static_cast<float>(static_cast<double>(source_height) /
                                      static_cast<double>(crop.resized_height));
    crop.scale_x = static_cast<float>(static_cast<double>(source_width) /
                                      static_cast<double>(crop.resized_width));
    return crop;
}

ReferenceGeometry reference_geometry(std::int64_t frame_width, std::int64_t frame_height,
                                     std::int64_t width, std::int64_t height, ReferenceFit fit) {
    require(frame_width > 0 && frame_height > 0 && width > 0 && height > 0,
            "a reference fit of " + std::to_string(frame_width) + "x" +
                std::to_string(frame_height) + " to " + std::to_string(width) + "x" +
                std::to_string(height) + " needs positive sizes");
    ReferenceGeometry geometry;
    if (fit == ReferenceFit::crop) {
        const CoverCrop crop = cover_crop(frame_width, frame_height, width, height);
        geometry.resized_width = crop.resized_width;
        geometry.resized_height = crop.resized_height;
        geometry.left = crop.left;
        geometry.top = crop.top;
        geometry.scale_x = crop.scale_x;
        geometry.scale_y = crop.scale_y;
        return geometry;
    }
    geometry.resized_width = frame_width;
    geometry.resized_height = frame_height;
    if (height < frame_height || width < frame_width) {
        const double scale =
            std::min(static_cast<double>(height) / static_cast<double>(frame_height),
                     static_cast<double>(width) / static_cast<double>(frame_width));
        // Rounded half to even, the default rounding mode, as Python's round.
        const auto resized = [&](std::int64_t side) {
            return std::max<std::int64_t>(
                1, static_cast<std::int64_t>(std::nearbyint(static_cast<double>(side) * scale)));
        };
        geometry.resized_height = resized(frame_height);
        geometry.resized_width = resized(frame_width);
        geometry.scale_y = static_cast<float>(static_cast<double>(frame_height) /
                                              static_cast<double>(geometry.resized_height));
        geometry.scale_x = static_cast<float>(static_cast<double>(frame_width) /
                                              static_cast<double>(geometry.resized_width));
    }
    geometry.reflect = height - geometry.resized_height < geometry.resized_height &&
                       width - geometry.resized_width < geometry.resized_width;
    return geometry;
}

ImageKernels::ImageKernels(runtime::Gpu& gpu) {
    const runtime::Library& library = gpu.library("image");
    image_in = library.pipeline("kinomtl_image_in");
    image_in_exr = library.pipeline("kinomtl_image_in_exr");
    reference_in = library.pipeline("kinomtl_reference_in");
    lanczos_horizontal = library.pipeline("kinomtl_reference_lanczos_horizontal");
    lanczos_vertical = library.pipeline("kinomtl_reference_lanczos_vertical");
}

void encode_image_in(const ImageKernels& kernels, runtime::CommandBuffer& commands,
                     const runtime::TensorView& pixels, int orientation,
                     const runtime::TensorView& output) {
    require(pixels.dtype == runtime::DType::u8 && pixels.rank == 3 && pixels.is_dense() &&
                pixels.address != 0 && pixels.dim(2) == 4,
            "the pixels must be dense U8 [height, width, 4], not " + pixels.describe());
    require(output.dtype == runtime::DType::f16 && output.rank == 3 && output.is_dense() &&
                output.address != 0 && output.dim(2) == 48,
            "the output must be dense F16 [height / 4, width / 4, 48], not " + output.describe());
    require(output.address % alignof(_Float16) == 0, "the output needs F16 alignment");
    require(pixels.address % 4 == 0, "the packed RGBA pixels need 4-byte alignment");
    require(orientation >= 1 && orientation <= 8,
            "the orientation must be EXIF's 1 to 8, not " + std::to_string(orientation));
    const std::int64_t stored_height = pixels.dim(0);
    const std::int64_t stored_width = pixels.dim(1);
    require(stored_width > 0 && stored_height > 0 &&
                checked_product({stored_width, stored_height}, "image pixel count") <=
                    std::int64_t{0xffffffff},
            "an image of " + std::to_string(stored_width) + "x" + std::to_string(stored_height) +
                " pixels cannot be read");
    const bool turned = orientation >= 5;
    const std::int64_t source_width = turned ? stored_height : stored_width;
    const std::int64_t source_height = turned ? stored_width : stored_height;
    const std::int64_t width = checked_product({output.dim(1), 4}, "image output width");
    const std::int64_t height = checked_product({output.dim(0), 4}, "image output height");
    require(width > 0 && height > 0 && output.numel() <= std::int64_t{0xffffffff},
            "an output of " + output.describe() + " cannot be written");
    const CoverCrop crop = cover_crop(source_width, source_height, width, height);
    const auto u32 = [](std::int64_t value) { return kernels::u32(value, "image dimensions"); };
    image::ImageInParams params{};
    params.stored_width = u32(stored_width);
    params.stored_height = u32(stored_height);
    params.orientation = u32(orientation);
    params.source_width = u32(source_width);
    params.source_height = u32(source_height);
    params.resized_width = u32(crop.resized_width);
    params.resized_height = u32(crop.resized_height);
    params.left = u32(crop.left);
    params.top = u32(crop.top);
    params.width = u32(width);
    params.height = u32(height);
    params.scale_x = crop.scale_x;
    params.scale_y = crop.scale_y;
    constexpr std::uint32_t kSide = 8;
    commands.barrier();
    commands.bind(image::kImageInPixels, pixels.address);
    commands.bind(image::kImageInOutput, output.address);
    commands.bind_constant(image::kImageInParams, params);
    commands.dispatch(kernels.image_in,
                      {static_cast<std::uint32_t>((output.dim(1) + kSide - 1) / kSide),
                       static_cast<std::uint32_t>((output.dim(0) + kSide - 1) / kSide), 1},
                      {kSide, kSide, 1});
}

void encode_image_in_exr(const ImageKernels& kernels, runtime::CommandBuffer& commands,
                         const runtime::TensorView& pixels, HdrAuthoring authoring,
                         const runtime::TensorView& output) {
    require(pixels.dtype == runtime::DType::f32 && pixels.rank == 3 && pixels.is_dense() &&
                pixels.address != 0 && pixels.address % 16 == 0 && pixels.dim(2) == 4,
            "an EXR's pixels must be dense F32 [height, width, 4] at a 16-byte address, not " +
                pixels.describe());
    require(output.dtype == runtime::DType::f16 && output.rank == 3 && output.is_dense() &&
                output.address != 0 && output.address % alignof(_Float16) == 0 &&
                output.dim(2) == 48,
            "the output must be dense F16 [height / 4, width / 4, 48], not " + output.describe());
    const std::int64_t stored_height = pixels.dim(0);
    const std::int64_t stored_width = pixels.dim(1);
    require(stored_width > 0 && stored_height > 0 &&
                checked_product({stored_width, stored_height}, "EXR pixel count") <=
                    std::int64_t{0xffffffff},
            "an EXR of " + std::to_string(stored_width) + "x" + std::to_string(stored_height) +
                " pixels cannot be read");
    const std::int64_t width = checked_product({output.dim(1), 4}, "image output width");
    const std::int64_t height = checked_product({output.dim(0), 4}, "image output height");
    require(width > 0 && height > 0 && output.numel() <= std::int64_t{0xffffffff},
            "an output of " + output.describe() + " cannot be written");
    const CoverCrop crop = cover_crop(stored_width, stored_height, width, height);
    const auto u32 = [](std::int64_t value) { return kernels::u32(value, "image dimensions"); };
    image::ExrInParams params{};
    params.stored_width = u32(stored_width);
    params.stored_height = u32(stored_height);
    params.resized_width = u32(crop.resized_width);
    params.resized_height = u32(crop.resized_height);
    params.left = u32(crop.left);
    params.top = u32(crop.top);
    params.width = u32(width);
    params.height = u32(height);
    params.scale_x = crop.scale_x;
    params.scale_y = crop.scale_y;
    params.signal = authoring == HdrAuthoring::acescct ? image::kExrInAcescct : image::kExrInLinear;
    const Matrix3 m = primaries_matrix(
        authoring == HdrAuthoring::srgb_linear ? Primaries::rec709 : Primaries::acescg,
        Primaries::acescg);
    const auto entry = [&](std::size_t index) { return static_cast<float>(m[index]); };
    params.m00 = entry(0);
    params.m01 = entry(1);
    params.m02 = entry(2);
    params.m10 = entry(3);
    params.m11 = entry(4);
    params.m12 = entry(5);
    params.m20 = entry(6);
    params.m21 = entry(7);
    params.m22 = entry(8);
    constexpr std::uint32_t kSide = 8;
    commands.barrier();
    commands.bind(image::kExrInPixels, pixels.address);
    commands.bind(image::kExrInOutput, output.address);
    commands.bind_constant(image::kExrInParams, params);
    commands.dispatch(kernels.image_in_exr,
                      {static_cast<std::uint32_t>((output.dim(1) + kSide - 1) / kSide),
                       static_cast<std::uint32_t>((output.dim(0) + kSide - 1) / kSide), 1},
                      {kSide, kSide, 1});
}

void encode_reference_in(const ImageKernels& kernels, runtime::CommandBuffer& commands,
                         const runtime::Texture& frame, std::optional<HdrWorking> working,
                         ReferenceFit fit, const runtime::TensorView& output) {
    check_reference_views(frame, output);
    const std::int64_t width = checked_product({output.dim(1), 4}, "reference output width");
    const std::int64_t height = checked_product({output.dim(0), 4}, "reference output height");
    const ReferenceGeometry geometry =
        reference_geometry(frame.width(), frame.height(), width, height, fit);
    const auto u32 = [](std::int64_t value) { return kernels::u32(value, "reference dimensions"); };
    image::ReferenceInParams params{};
    params.frame_width = frame.width();
    params.frame_height = frame.height();
    params.resized_width = u32(geometry.resized_width);
    params.resized_height = u32(geometry.resized_height);
    params.left = u32(geometry.left);
    params.top = u32(geometry.top);
    params.width = u32(width);
    params.height = u32(height);
    params.scale_x = geometry.scale_x;
    params.scale_y = geometry.scale_y;
    params.reflect = geometry.reflect ? 1u : 0u;
    params.signal =
        working == HdrWorking::acescct ? image::kReferenceInAcescct : image::kReferenceInCodes;
    const Matrix3 m = primaries_matrix(Primaries::rec709, Primaries::acescg);
    const auto entry = [&](std::size_t index) { return static_cast<float>(m[index]); };
    params.m00 = entry(0);
    params.m01 = entry(1);
    params.m02 = entry(2);
    params.m10 = entry(3);
    params.m11 = entry(4);
    params.m12 = entry(5);
    params.m20 = entry(6);
    params.m21 = entry(7);
    params.m22 = entry(8);
    constexpr std::uint32_t kSide = 8;
    commands.barrier();
    commands.bind_texture(image::kReferenceInFrame, frame);
    commands.bind(image::kReferenceInOutput, output.address);
    commands.bind_constant(image::kReferenceInParams, params);
    commands.dispatch(kernels.reference_in,
                      {static_cast<std::uint32_t>((output.dim(1) + kSide - 1) / kSide),
                       static_cast<std::uint32_t>((output.dim(0) + kSide - 1) / kSide), 1},
                      {kSide, kSide, 1});
}

ReferenceLanczos::ReferenceLanczos(runtime::Gpu& gpu, std::uint32_t frame_width,
                                   std::uint32_t frame_height, std::int64_t width,
                                   std::int64_t height, ReferenceFit fit)
    : fit_(fit) {
    const auto g = reference_geometry(frame_width, frame_height, width, height, fit);
    require(width % 4 == 0 && height % 4 == 0 &&
                checked_product({width, height, 3}, "Lanczos output elements") <= 0xffffffff,
            "the Lanczos output must fit the encoder's 4x4 patch grid");
    params_.frame_width = frame_width;
    params_.frame_height = frame_height;
    params_.width = u32(width, "Lanczos output width");
    params_.height = u32(height, "Lanczos output height");
    if (g.resized_width == frame_width && g.resized_height == frame_height) {
        return;
    }
    params_.columns = u32(std::min(width, g.resized_width), "Lanczos columns");
    params_.rows = u32(std::min(height, g.resized_height), "Lanczos rows");
    params_.reflect = g.reflect;
    x_taps_ =
        lanczos_axis(gpu, frame_width, g.resized_width, g.left, params_.columns, params_.x_taps);
    y_taps_ =
        lanczos_axis(gpu, frame_height, g.resized_height, g.top, params_.rows, params_.y_taps);
    const auto bytes = checked_product({frame_height, params_.columns, 3, sizeof(float)},
                                       "Lanczos intermediate bytes");
    intermediate_ = gpu.new_buffer(static_cast<std::size_t>(bytes), runtime::Storage::gpu_only,
                                   runtime::Residency::activations, "SDR reference Lanczos rows");
}

void ReferenceLanczos::encode(const ImageKernels& kernels, runtime::CommandBuffer& commands,
                              const runtime::Texture& frame,
                              const runtime::TensorView& output) const {
    check_reference_views(frame, output);
    require(frame.width() == params_.frame_width && frame.height() == params_.frame_height &&
                output.dim(0) * 4 == params_.height && output.dim(1) * 4 == params_.width,
            "the reference frame and output must match the Lanczos plan's dimensions");
    if (!intermediate_.valid()) {
        encode_reference_in(kernels, commands, frame, std::nullopt, fit_, output);
        return;
    }
    constexpr std::uint32_t side = 8;
    commands.barrier();
    commands.bind_texture(image::kLanczosFrame, frame);
    commands.bind(image::kLanczosTaps, x_taps_.gpu_address());
    commands.bind(image::kLanczosIntermediate, intermediate_.gpu_address());
    commands.bind_constant(image::kLanczosParams, params_);
    commands.dispatch(kernels.lanczos_horizontal,
                      {groups(params_.columns, side), groups(params_.frame_height, side), 1},
                      {side, side, 1});
    commands.barrier();
    commands.bind(image::kLanczosTaps, y_taps_.gpu_address());
    commands.bind(image::kLanczosOutput, output.address);
    commands.dispatch(kernels.lanczos_vertical,
                      {groups(output.dim(1), side), groups(output.dim(0), side), 1},
                      {side, side, 1});
}

}  // namespace kinomtl::kernels
