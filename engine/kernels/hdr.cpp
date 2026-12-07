#include "engine/kernels/hdr.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

#include "engine/kernels/counts.hpp"
#include "engine/kernels/hdr.h"
#include "engine/kernels/primaries.hpp"
#include "engine/kernels/yuv.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::kernels {

namespace {

constexpr Require require("hdr: ");

// The PQ signal's peak, in cd/m2.
constexpr double kPqPeak = 10000.0;

Primaries working_primaries(HdrWorking working) {
    return working == HdrWorking::acescct ? Primaries::acescg : Primaries::rec709;
}

unsigned int working_signal(HdrWorking working) {
    return working == HdrWorking::acescct ? hdr::kWorkingAcescct : hdr::kWorkingLogc3;
}

// The matrix from the working primaries to `to`, times `scale`, each entry rounded once to FP32.
hdr::Matrix matrix(HdrWorking working, Primaries to, double scale) {
    const Matrix3 m = primaries_matrix(working_primaries(working), to);
    const auto entry = [&](std::size_t index) { return static_cast<float>(m[index] * scale); };
    return {entry(0), entry(1), entry(2), entry(3), entry(4),
            entry(5), entry(6), entry(7), entry(8)};
}

// A decoded frame's pixel count, once the frame is checked as dense F16 [H, W, 3] whose pixels,
// `channels` values each, are countable in 32 bits.
std::uint32_t frame_pixels(const runtime::TensorView& frame, std::int64_t channels) {
    require(frame.dtype == runtime::DType::f16 && frame.rank == 3 && frame.is_dense() &&
                frame.address != 0 && frame.address % 2 == 0 && frame.dim(2) == 3,
            "the frame must be dense F16 [H, W, 3], not " + frame.describe());
    require(frame.dim(0) > 0 && frame.dim(1) > 0, "the frame has no pixels: " + frame.describe());
    u32(checked_product({frame.dim(0), frame.dim(1), channels}, "hdr frame values"),
        "the frame's values");
    return static_cast<std::uint32_t>(frame.dim(0) * frame.dim(1));
}

// Checks `output` as dense `dtype` [H, W, channels] at the frame's size and a 2-byte address.
void require_output(const runtime::TensorView& output, const runtime::TensorView& frame,
                    runtime::DType dtype, std::int64_t channels, const std::string& expected) {
    require(output.dtype == dtype && output.rank == 3 && output.is_dense() && output.address != 0 &&
                output.address % 2 == 0 && output.dim(0) == frame.dim(0) &&
                output.dim(1) == frame.dim(1) && output.dim(2) == channels,
            "the output must be " + expected + " at the frame's size, not " + output.describe());
}

constexpr std::uint32_t kPixelThreads = 256;

}  // namespace

HdrKernels::HdrKernels(runtime::Gpu& gpu) {
    const runtime::Library& library = gpu.library("hdr");
    exr = library.pipeline("kinomtl_hdr_exr");
    pq = library.pipeline("kinomtl_hdr_pq");
    hlg = library.pipeline("kinomtl_hdr_hlg");
}

void encode_hdr_exr(const HdrKernels& kernels, runtime::CommandBuffer& commands,
                    const runtime::TensorView& frame, HdrWorking working, HdrAuthoring authoring,
                    const runtime::TensorView& output) {
    frame_pixels(frame, 3);
    require(output.dtype == runtime::DType::f16 && output.rank == 3 && output.is_dense() &&
                output.address != 0 && output.address % 2 == 0 && output.dim(0) == frame.dim(0) &&
                output.dim(1) == 3 && output.dim(2) == frame.dim(1),
            "the output must be dense F16 [H, 3, W] at the frame's size, not " + output.describe());
    hdr::ExrParams params{};
    params.width = static_cast<std::uint32_t>(frame.dim(1));
    params.height = static_cast<std::uint32_t>(frame.dim(0));
    params.working = working_signal(working);
    switch (authoring) {
        case HdrAuthoring::srgb_linear:
            params.encoding = hdr::kExrLinear;
            params.matrix = matrix(working, Primaries::rec709, 1.0);
            break;
        case HdrAuthoring::acescg:
            params.encoding = hdr::kExrLinear;
            params.matrix = matrix(working, Primaries::acescg, 1.0);
            break;
        case HdrAuthoring::acescct:
            params.encoding = working == HdrWorking::acescct ? hdr::kExrCodes : hdr::kExrAcescct;
            params.matrix = matrix(working, Primaries::acescg, 1.0);
            break;
    }
    commands.barrier();
    commands.bind(hdr::kExrFrame, frame.address);
    commands.bind(hdr::kExrOutput, output.address);
    commands.bind_constant(hdr::kExrParams, params);
    constexpr std::uint32_t kSide = 16;
    commands.dispatch(kernels.exr, {groups(params.width, kSide), groups(params.height, kSide), 1},
                      {kSide, kSide, 1});
}

void encode_hdr_pq(const HdrKernels& kernels, runtime::CommandBuffer& commands,
                   const runtime::TensorView& frame, HdrWorking working,
                   const runtime::TensorView& output) {
    const std::uint32_t pixels = frame_pixels(frame, 3);
    require_output(output, frame, runtime::DType::u16, 3, "dense U16 [H, W, 3]");
    hdr::PqParams params{};
    params.pixels = pixels;
    params.working = working_signal(working);
    params.matrix = matrix(working, Primaries::bt2020, kHdrReferenceWhite / kPqPeak);
    commands.barrier();
    commands.bind(hdr::kPqFrame, frame.address);
    commands.bind(hdr::kPqOutput, output.address);
    commands.bind_constant(hdr::kPqParams, params);
    commands.dispatch(kernels.pq, {groups(pixels, kPixelThreads), 1, 1}, {kPixelThreads, 1, 1});
}

void encode_hdr_hlg(const HdrKernels& kernels, runtime::CommandBuffer& commands,
                    const runtime::TensorView& frame, HdrWorking working,
                    const runtime::Texture& luma, const runtime::Texture& chroma) {
    const X420Size size = checked_x420("hdr: ", frame, luma, chroma);
    hdr::HlgParams params{};
    params.width = size.width;
    params.height = size.height;
    params.working = working_signal(working);
    params.matrix = matrix(working, Primaries::bt2020, 1.0);
    constexpr std::uint32_t kSide = 16;
    commands.barrier();
    commands.bind(hdr::kHlgFrame, frame.address);
    commands.bind_constant(hdr::kHlgParams, params);
    commands.bind_texture(hdr::kHlgLuma, luma);
    commands.bind_texture(hdr::kHlgChroma, chroma);
    commands.dispatch(kernels.hlg,
                      {groups(size.width / 2, kSide), groups(size.height / 2, kSide), 1},
                      {kSide, kSide, 1});
}

}  // namespace kinomtl::kernels
