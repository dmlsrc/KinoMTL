// Weighted RMSNorm over the last axis, rms_norm_weighted_fp32_opmath:
//
//     y = x / sqrt(mean(x^2) + eps) * (w + weight_offset)
//
// with the reduction, the reciprocal root and the scale in FP32 and one rounding to FP16 on store.
// Input, weight and output are FP16 and dense; the input may have any leading shape. A weight
// stored as w - 1, as Gemma 3's norms are, takes weight_offset 1.
//
// Rows of whole 4-element vectors up to 1,024 features, with 8-byte aligned views, take one
// simdgroup each, eight rows a threadgroup, each row read once into registers; other rows take a
// threadgroup each.
#pragma once

#include <cstdint>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::kernels {

class RmsNormWeighted {
   public:
    // Builds the pipeline for rows of `feature_dim` elements; do this before any timed work.
    RmsNormWeighted(runtime::Gpu& gpu, int feature_dim);

    // Encodes one dispatch, one threadgroup per row. Throws kinomtl::Error, before encoding
    // anything, for inputs the kernel does not handle.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& input,
                const runtime::TensorView& weight, const runtime::TensorView& output, float eps,
                float weight_offset) const;

    int feature_dim() const noexcept { return feature_dim_; }
    std::uint32_t threadgroup_size() const noexcept { return threadgroup_size_; }
    // Whether aligned rows of this width take a simdgroup each.
    bool simdgroup_rows() const noexcept { return rows_pipeline_.valid(); }

   private:
    int feature_dim_;
    std::uint32_t threadgroup_size_;
    runtime::Pipeline pipeline_;
    runtime::Pipeline rows_pipeline_;  // valid for a width a simdgroup holds
};

}  // namespace kinomtl::kernels
