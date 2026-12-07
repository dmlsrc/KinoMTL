// GroupNorm over a channels-last FP16 activation (group_norm.metal), PyTorch's affine GroupNorm
// with FP32 statistics, followed by an optional residual and an optional SiLU, rounded once:
//
//     y = SiLU((x - mean_g) / sqrt(var_g + eps) * gamma_c + beta_c + residual)
#pragma once

#include <cstddef>
#include <cstdint>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::kernels {

// The reduction's scratch: each chunk's partial sums, and each group's mean and reciprocal root.
struct GroupNormScratch {
    runtime::Buffer partials;    // F32 [chunks][groups]
    runtime::Buffer statistics;  // F32 [2][groups]
};

class GroupNormKernels {
   public:
    explicit GroupNormKernels(runtime::Gpu& gpu);

    // Bytes the scratch needs for `pixels` pixels and `groups` groups.
    static std::size_t partials_bytes(std::int64_t pixels, int groups);
    static std::size_t statistics_bytes(int groups);

    // Encodes the statistics passes and the apply over `input`, F16 [..., channels] read as
    // [pixels, channels], into `output`, of the input's shape and possibly the input or the
    // residual itself. `gamma` and `beta` are F32 [channels]. A group's channels must be a multiple
    // of 4 whose quarter is a power of two up to 32, and the channels' quarter at most 1024.
    // Throws kinomtl::Error, before encoding anything, for anything else.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& input, int groups,
                const runtime::TensorView& gamma, const runtime::TensorView& beta, float eps,
                const runtime::TensorView* residual, bool silu, const runtime::TensorView& output,
                const GroupNormScratch& scratch) const;

   private:
    runtime::Pipeline partials_;
    runtime::Pipeline finalize_;
    runtime::Pipeline apply_;
};

}  // namespace kinomtl::kernels
