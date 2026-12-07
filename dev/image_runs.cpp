#include "dev/image_runs.hpp"

#include <span>
#include <string>
#include <vector>

#include "engine/media/image_reader.hpp"
#include "engine/models/ltx2/image_encoding.hpp"
#include "engine/models/ltx2/reference_encoding.hpp"
#include "engine/runtime/clock.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/version.hpp"

namespace kinomtl::dev {

namespace {

using runtime::Clock;
using runtime::DType;
using runtime::seconds_since;

template <class T>
std::span<const std::byte> bytes_of(const std::vector<T>& values) {
    return std::as_bytes(std::span(values));
}

}  // namespace

ImageEncodeReport run_image_encode(const ImageEncodeRequest& request) {
    if (std::filesystem::exists(request.output)) {
        throw Error(request.output.string() + " exists; the output must be a new file");
    }
    ImageEncodeReport report;
    auto start = Clock::now();
    const media::DecodedImage image = media::read_image(request.image);
    report.read_seconds = seconds_since(start);
    report.stored_width = image.width;
    report.stored_height = image.height;
    report.orientation = image.orientation;

    runtime::Gpu gpu;
    start = Clock::now();
    const runtime::SafetensorsFile vae(request.vae);
    ltx2::ImageEncoder encoder(gpu, vae);
    report.bind_seconds = seconds_since(start);

    const std::int64_t h = request.height / 32;
    const std::int64_t w = request.width / 32;
    constexpr std::int64_t kChannels = 128;
    runtime::Buffer latent =
        gpu.new_buffer(static_cast<std::size_t>(h * w * kChannels) * 2, runtime::Storage::shared,
                       runtime::Residency::activations, "image condition latent");
    start = Clock::now();
    encoder.encode(image, request.width, request.height,
                   runtime::view(latent, DType::f16, {h, w, kChannels}), request.hdr);
    report.encode_seconds = seconds_since(start);
    report.scratch_bytes = encoder.scratch_bytes();

    // Channels last to [1, C, 1, h, w], in FP32 as a sidecar stores the encoding.
    const auto tokens = latent.bytes().values<_Float16>();
    std::vector<float> planar(static_cast<std::size_t>(h * w * kChannels));
    for (std::int64_t c = 0; c < kChannels; ++c) {
        for (std::int64_t p = 0; p < h * w; ++p) {
            planar[static_cast<std::size_t>(c * h * w + p)] =
                static_cast<float>(tokens[p * kChannels + c]);
        }
    }
    std::vector<runtime::TensorData> tensors = {
        {"latent", DType::f32, {1, kChannels, 1, h, w}, bytes_of(planar)}};
    std::vector<_Float16> pixels;
    if (request.pixels) {
        // The patchified input back to [1, 3, 1, H, W]: channel c * 16 + dx * 4 + dy of patch
        // (y, x) is color c of row 4 y + dy, column 4 x + dx.
        const auto patches = encoder.pixels().host.values<_Float16>();
        const std::int64_t H = request.height;
        const std::int64_t W = request.width;
        pixels.resize(static_cast<std::size_t>(3 * H * W));
        for (std::int64_t r = 0; r < H; ++r) {
            for (std::int64_t col = 0; col < W; ++col) {
                const std::int64_t patch = (r / 4) * (W / 4) + col / 4;
                for (std::int64_t c = 0; c < 3; ++c) {
                    pixels[static_cast<std::size_t>((c * H + r) * W + col)] =
                        patches[patch * 48 + c * 16 + (col % 4) * 4 + r % 4];
                }
            }
        }
        tensors.push_back({"pixels", DType::f16, {1, 3, 1, H, W}, bytes_of(pixels)});
    }
    runtime::write_safetensors(request.output, request.leftovers, tensors,
                               {{"producer", std::string("kinomtl ") + version()},
                                {"width", std::to_string(request.width)},
                                {"height", std::to_string(request.height)},
                                {"orientation", std::to_string(image.orientation)}});
    return report;
}

VideoEncodeReport run_video_encode(const VideoEncodeRequest& request) {
    if (std::filesystem::exists(request.output)) {
        throw Error(request.output.string() + " exists; the output must be a new file");
    }
    VideoEncodeReport report;
    runtime::Gpu gpu;
    auto start = Clock::now();
    const runtime::SafetensorsFile vae(request.vae);
    ltx2::ConvVideoEncoder::Options options;
    options.fp32_transforms = request.fp32_transforms;
    ltx2::ReferenceEncoder encoder(gpu, vae, options);
    report.bind_seconds = seconds_since(start);

    const std::int64_t f = 1 + (request.frames - 1) / 8;
    const std::int64_t h = request.height / 32;
    const std::int64_t w = request.width / 32;
    constexpr std::int64_t kChannels = 128;
    runtime::Buffer latent = gpu.new_buffer(static_cast<std::size_t>(f * h * w * kChannels) * 2,
                                            runtime::Storage::shared,
                                            runtime::Residency::activations, "reference latent");
    start = Clock::now();
    encoder.encode(request.video, request.frames, request.width, request.height, request.working,
                   request.fit, runtime::view(latent, DType::f16, {f, h, w, kChannels}));
    report.encode_seconds = seconds_since(start);
    report.scratch_bytes = encoder.scratch_bytes();
    report.frame_width = encoder.frame_width();
    report.frame_height = encoder.frame_height();

    // Channels last to [1, C, f, h, w], in FP32.
    const auto tokens = latent.bytes().values<_Float16>();
    const std::int64_t plane = f * h * w;
    std::vector<float> planar(static_cast<std::size_t>(plane * kChannels));
    for (std::int64_t c = 0; c < kChannels; ++c) {
        for (std::int64_t p = 0; p < plane; ++p) {
            planar[static_cast<std::size_t>(c * plane + p)] =
                static_cast<float>(tokens[p * kChannels + c]);
        }
    }
    std::vector<runtime::TensorData> tensors = {
        {"latent", DType::f32, {1, kChannels, f, h, w}, bytes_of(planar)}};
    std::vector<_Float16> pixels;
    if (request.pixels) {
        // The patchified frames back to [1, 3, F, H, W]: channel c * 16 + dx * 4 + dy of patch
        // (y, x) is color c of row 4 y + dy, column 4 x + dx.
        const auto patches = encoder.pixels().host.values<_Float16>();
        const std::int64_t F = request.frames;
        const std::int64_t H = request.height;
        const std::int64_t W = request.width;
        pixels.resize(static_cast<std::size_t>(3 * F * H * W));
        for (std::int64_t frame = 0; frame < F; ++frame) {
            for (std::int64_t r = 0; r < H; ++r) {
                for (std::int64_t col = 0; col < W; ++col) {
                    const std::int64_t patch = (frame * (H / 4) + r / 4) * (W / 4) + col / 4;
                    for (std::int64_t c = 0; c < 3; ++c) {
                        pixels[static_cast<std::size_t>(((c * F + frame) * H + r) * W + col)] =
                            patches[patch * 48 + c * 16 + (col % 4) * 4 + r % 4];
                    }
                }
            }
        }
        tensors.push_back({"pixels", DType::f16, {1, 3, F, H, W}, bytes_of(pixels)});
    }
    runtime::write_safetensors(
        request.output, request.leftovers, tensors,
        {{"producer", std::string("kinomtl ") + version()},
         {"width", std::to_string(request.width)},
         {"height", std::to_string(request.height)},
         {"frames", std::to_string(request.frames)},
         {"working", request.working == kernels::HdrWorking::acescct ? "acescct" : "logc3"},
         {"fit", request.fit == kernels::ReferenceFit::crop ? "crop" : "pad"},
         {"fp32_transforms", request.fp32_transforms == ltx2::Fp32Transforms::all      ? "all"
                             : request.fp32_transforms == ltx2::Fp32Transforms::output ? "output"
                                                                                       : "none"}});
    return report;
}

}  // namespace kinomtl::dev
