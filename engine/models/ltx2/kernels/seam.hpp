// The chunk-seam kernels (seam.metal) on the host: where a chunked run's decoded chunks overlap,
// the earlier chunk's frames crossfaded into the later chunk's; and a later chunk's refined latent
// frame shifted to the exposure its stage-2 start gives it (models/ltx2/chunk_exposure.hpp).
#pragma once

#include <cstdint>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

// The family's pipelines, built when it is made.
class SeamKernels {
   public:
    explicit SeamKernels(runtime::Gpu& gpu);
    runtime::Pipeline crossfade;
    runtime::Pipeline keep_exposure;
};

// Blends `incoming`, a later chunk's decoded frames, dense F16 [n, height, width, 3], into `held`,
// the earlier chunk's same frames in the same layout, in place: frame f becomes held +
// w (incoming - held), w = (first + f + 1) / (count + 1), in FP32 with one rounding to F16, these n
// frames being frames first to first + n - 1 of a blend of `count`, the weights the Lightricks
// reference crossfades a seam with (chunks/operators.py, _crossfade_video_overlap). Puts a barrier
// before its dispatch. Throws kinomtl::Error, before encoding anything, for views or a range that
// do not fit.
void encode_crossfade(const SeamKernels& kernels, runtime::CommandBuffer& commands,
                      const runtime::TensorView& held, const runtime::TensorView& incoming,
                      std::int64_t first, std::int64_t count);

// Shifts `latent`, one latent frame's rows, dense F16 [tokens, channels], in place: each value
// gains its channel's (held_output - held_start) + (frame_start - frame_output), in FP32 with one
// rounding to F16. The four are channels' means, each dense F32 [channels], 16-byte aligned: the
// previous chunk's output and this chunk's stage-2 start over the frames it carries in, and this
// frame's start and its output before the shift. Puts a barrier before its dispatch. Throws
// kinomtl::Error, before encoding anything, for views that do not fit.
void encode_keep_exposure(const SeamKernels& kernels, runtime::CommandBuffer& commands,
                          const runtime::TensorView& latent, const runtime::TensorView& held_output,
                          const runtime::TensorView& held_start,
                          const runtime::TensorView& frame_start,
                          const runtime::TensorView& frame_output);

}  // namespace kinomtl::ltx2
