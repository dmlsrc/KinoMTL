#include "engine/models/ltx2/kernels/seam.hpp"

#include <limits>
#include <string>

#include "engine/models/ltx2/kernels/seam.h"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using runtime::DType;
using runtime::TensorView;

constexpr Require require("LTX seam kernels: ");

bool is_frames(const TensorView& view) {
    return view.dtype == DType::f16 && view.rank == 4 && view.is_dense() && view.dim(0) > 0 &&
           view.dim(3) == 3 && (view.dim(1) * view.dim(2) * 3) % 4 == 0 && view.address % 8 == 0;
}

// A dense F32 [channels] view of `channels` means, 16-byte aligned for four-value loads.
bool is_means(const TensorView& view, std::int64_t channels) {
    return view.dtype == DType::f32 && view.rank == 1 && view.is_dense() &&
           view.dim(0) == channels && view.address % 16 == 0;
}

}  // namespace

SeamKernels::SeamKernels(runtime::Gpu& gpu) {
    const runtime::PipelineRequest requests[] = {
        {&crossfade, "ltx_seam_crossfade", {}, seam::kThreads},
        {&keep_exposure, "ltx_seam_keep_exposure", {}, seam::kThreads},
    };
    gpu.library("ltx2_seam").build(requests);
}

void encode_crossfade(const SeamKernels& kernels, runtime::CommandBuffer& commands,
                      const TensorView& held, const TensorView& incoming, std::int64_t first,
                      std::int64_t count) {
    require(is_frames(held) && is_frames(incoming),
            "both frames must be dense, 8-byte aligned F16 [frames, height, width, 3] of a "
            "multiple of four values a frame, not " +
                held.describe() + " and " + incoming.describe());
    require(
        held.dim(0) == incoming.dim(0) && held.dim(1) == incoming.dim(1) &&
            held.dim(2) == incoming.dim(2),
        "the frames must have one shape, not " + held.describe() + " and " + incoming.describe());
    const std::int64_t frames = held.dim(0);
    require(first >= 0 && count >= 1 && first + frames <= count &&
                count < std::numeric_limits<std::int32_t>::max(),
            "frames " + std::to_string(first) + " to " + std::to_string(first + frames - 1) +
                " are not frames of a blend of " + std::to_string(count));
    const std::int64_t quads = held.dim(1) * held.dim(2) * 3 / 4;
    require(quads * frames <= std::numeric_limits<std::int32_t>::max(),
            "the frames have more values than the kernel's offsets reach");
    commands.bind(seam::kCrossfadeHeld, held.address);
    commands.bind(seam::kCrossfadeIncoming, incoming.address);
    commands.bind_constant(
        seam::kCrossfadeParams,
        seam::CrossfadeParams{static_cast<std::uint32_t>(quads), static_cast<std::uint32_t>(first),
                              static_cast<std::uint32_t>(count)});
    commands.barrier();
    commands.dispatch(kernels.crossfade,
                      {static_cast<std::uint32_t>((quads + seam::kThreads - 1) / seam::kThreads),
                       static_cast<std::uint32_t>(frames), 1},
                      {seam::kThreads, 1, 1});
}

void encode_keep_exposure(const SeamKernels& kernels, runtime::CommandBuffer& commands,
                          const TensorView& latent, const TensorView& held_output,
                          const TensorView& held_start, const TensorView& frame_start,
                          const TensorView& frame_output) {
    require(latent.dtype == DType::f16 && latent.rank == 2 && latent.is_dense() &&
                latent.dim(0) > 0 && latent.dim(1) > 0 && latent.dim(1) % 4 == 0 &&
                latent.address % 8 == 0,
            "the latent must be a dense, 8-byte aligned F16 [tokens, channels] of a multiple of "
            "four channels, not " +
                latent.describe());
    const std::int64_t channels = latent.dim(1);
    for (const TensorView* means : {&held_output, &held_start, &frame_start, &frame_output}) {
        require(is_means(*means, channels), "each mean must be a dense, 16-byte aligned F32 [" +
                                                std::to_string(channels) + "], not " +
                                                means->describe());
    }
    const std::int64_t quads = latent.dim(0) * channels / 4;
    require(quads <= std::numeric_limits<std::int32_t>::max(),
            "the latent has more values than the kernel's offsets reach");
    commands.bind(seam::kKeepLatent, latent.address);
    commands.bind(seam::kKeepHeldOutput, held_output.address);
    commands.bind(seam::kKeepHeldStart, held_start.address);
    commands.bind(seam::kKeepFrameStart, frame_start.address);
    commands.bind(seam::kKeepFrameOutput, frame_output.address);
    commands.bind_constant(seam::kKeepParams,
                           seam::KeepExposureParams{static_cast<std::uint32_t>(quads),
                                                    static_cast<std::uint32_t>(channels / 4)});
    commands.barrier();
    commands.dispatch(
        kernels.keep_exposure,
        {static_cast<std::uint32_t>((quads + seam::kThreads - 1) / seam::kThreads), 1, 1},
        {seam::kThreads, 1, 1});
}

}  // namespace kinomtl::ltx2
