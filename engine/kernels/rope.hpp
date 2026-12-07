// Query and key preparation for attention (rope.metal): weighted RMSNorm over each FP16 row of
// heads * head_dim, then split-half RoPE on every head, its angles computed in the kernel from each
// token's scaled positions and a frequency grid, which the model gives.
// Pair k of a token's heads * head_dim / 2 pairs (pair i of head h being k = h * head_dim / 2 + i,
// features h * head_dim + i and h * head_dim + head_dim / 2 + i) is unrotated below `padding`;
// past it, with m = k - padding, its angle is positions[token][m % axes] * grid[m / axes]. With
// no axes the rows are only normalized, as the text cross-attention's queries and keys are, in
// one read of each row.
//
// Every encode function puts a barrier before its dispatch, so a sequence of them runs in order
// and each sees the writes of the ones before.
#pragma once

#include <cstdint>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::kernels {

// Where a stream's rotary angles come from on the GPU.
struct RopeAngles {
    std::uint64_t positions = 0;       // F32 per token and axis: 2 * position / max_position - 1
    std::int64_t position_stride = 0;  // floats between tokens; 0 for `axes`
    std::uint64_t grid = 0;            // F32 frequencies, at least (pairs - padding) / axes
    int axes = 0;
    int padding = 0;
};

class RmsNormRope {
   public:
    // Builds the pipeline for rows of `heads` heads of `head_dim`, a multiple of 8, up to 8192
    // features, rotated over `axes` position axes, or not rotated with none; do this before any
    // timed work.
    RmsNormRope(runtime::Gpu& gpu, int heads, int head_dim, int axes);

    // Encodes one dispatch, one threadgroup per row, of FP16 rows [rows, heads * head_dim] into
    // an output of the same shape, which may be the input, normalized with the FP16 weight
    // [heads * head_dim] and `eps`, then rotated. Throws kinomtl::Error, before encoding
    // anything, for inputs the kernel does not handle. Without axes, `angles` is not read.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& input,
                const runtime::TensorView& weight, const runtime::TensorView& output,
                const RopeAngles& angles, float eps) const;

    int heads() const noexcept { return heads_; }
    int head_dim() const noexcept { return head_dim_; }
    int axes() const noexcept { return axes_; }

   private:
    int heads_;
    int head_dim_;
    int axes_;
    std::uint32_t threadgroup_size_ = 0;
    runtime::Pipeline pipeline_;
};

}  // namespace kinomtl::kernels
