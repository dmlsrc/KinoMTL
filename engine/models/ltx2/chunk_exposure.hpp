// A chunked run's stage 2 keeping each later chunk's exposure (GenerateRequest::Chunks::exposure,
// ChunkExposure::keep). Refined beside the frames it carries in, held clean, a chunk's new frames
// move away from the exposure their stage-2 start gives them, brighter the further they lie from
// the carried frames, where a refine of the whole clip keeps it, with and without a refiner
// adapter. So each new latent frame is shifted, channel by channel, until its
// mean is its start's plus what the refine moved the carried frames by: the previous chunk's output
// for them less this chunk's start for them. The shift moves whole frames, so their texture, and
// what the carried frames hand on of it, stays as the refine made it. The means are the AdaIN
// kernels' (kernels/adain.hpp), the shift the seam family's (kernels/seam.hpp).
#pragma once

#include <cstdint>
#include <vector>

#include "engine/models/ltx2/kernels/adain.hpp"
#include "engine/models/ltx2/kernels/seam.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

class ExposureKeeper {
   public:
    // Builds its kernels, for latents of `channels` channels, which adain_channels() takes.
    ExposureKeeper(runtime::Gpu& gpu, std::int64_t channels);

    // Shifts each new latent frame of a chunk's refined latent in place and returns, for each in
    // order, the mean over channels of its shift's magnitude. `output` and `start` are the chunk's
    // video rows, dense F16 [frames x frame_tokens, channels]: its stage-2 result, and its stage-2
    // start, upscaled and restyled, before noise. Its first `held_frames` latent frames are those
    // it carries in, which `held_output`, dense F16 [held_frames x frame_tokens, channels], holds
    // as the previous chunk's stage 2 left them; the frames after them are its new frames, at least
    // one. Waits for the GPU. Throws kinomtl::Error, before encoding anything, for views that do
    // not fit.
    std::vector<double> keep(const runtime::TensorView& output, const runtime::TensorView& start,
                             const runtime::TensorView& held_output, std::int64_t frame_tokens,
                             std::int64_t held_frames);

   private:
    runtime::Gpu& gpu_;
    std::int64_t channels_;
    AdainKernels adain_;
    SeamKernels seam_;
};

}  // namespace kinomtl::ltx2
