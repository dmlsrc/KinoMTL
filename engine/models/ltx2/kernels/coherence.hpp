// The temporal coherence kernels (coherence.metal) on the host: Enhance-A-Video's cross-frame
// intensity of a video self-attention's queries and keys over a stage's latent grid, and the gain
// it gives, applied to a copy of the attention's gate rows (Luo et al., "Enhance-A-Video: Better
// Generated Video for Free", arXiv 2502.07508), measured within a window of latent frames around
// each frame that slides inside the clip at its ends.
//
// Every encode function puts a barrier before each of its dispatches, so a sequence of them runs
// in order and each sees the writes of the ones before.
#pragma once

#include <cstdint>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

// The family's two pipelines, built at once when it is made.
class CoherenceKernels {
   public:
    explicit CoherenceKernels(runtime::Gpu& gpu);

    runtime::Pipeline partials;
    runtime::Pipeline finalize;
};

// The latent grid a call measures, which the stage's video tokens begin with, frame by frame:
// frame f's token at position s is token f x positions + s, the positions its rows x columns.
struct CoherenceGrid {
    std::int64_t frames = 0;
    std::int64_t positions = 0;
};

// n, the frames each query frame measures over and Enhance-A-Video's frame count: an odd `window`
// from 3, or the grid's `frames` when it has fewer or for the whole clip (`window` 0).
std::int64_t coherence_window_frames(std::int64_t window, std::int64_t frames) noexcept;

// Per head and position of `grid` over `queries` and `keys`, dense F16 [tokens, heads x 128] after
// their norm and RoPE, the grid's tokens their first: the sum over the grid's frames i of
// (1 - A_ii) / (n - 1), A_i the softmax over the frames j of i's window of q_i . k_j / sqrt(128),
// every window n = coherence_window_frames frames, centered on i, or the clip's first or last n
// near its ends, so a frame near an end measures over the n on its inner side; into `partials`,
// dense F32 [positions, heads]. From 2 to 65,536 frames, an odd window from 3 or 0 for the whole
// clip. Throws kinomtl::Error, before encoding anything, for anything else.
void encode_coherence_partials(const CoherenceKernels& kernels, runtime::CommandBuffer& commands,
                               const runtime::TensorView& queries, const runtime::TensorView& keys,
                               const CoherenceGrid& grid, std::int64_t window,
                               const runtime::TensorView& partials);

// From those partials of `grid`: the cross-frame intensity (CFI), their sum over positions x heads
// x frames, and the gain max(1, (tau + n) x CFI), n coherence_window_frames, into `record`, dense
// F32 [2], in FP32; and each row of `gate`, F32 [timesteps, width] with rows any stride apart and
// its values dense, times the gain into `scaled`, dense F32 [timesteps, width]. `tau` finite and
// above 0. Throws kinomtl::Error, before encoding anything, for anything else.
void encode_coherence_finalize(const CoherenceKernels& kernels, runtime::CommandBuffer& commands,
                               const runtime::TensorView& partials, const CoherenceGrid& grid,
                               std::int64_t window, double tau, const runtime::TensorView& gate,
                               const runtime::TensorView& scaled,
                               const runtime::TensorView& record);

}  // namespace kinomtl::ltx2
