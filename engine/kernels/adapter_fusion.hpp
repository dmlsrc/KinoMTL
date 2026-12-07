// Single-pass low-rank products, final dtype conversion and finite validation on the GPU.
#pragma once

#include <span>
#include <string>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::kernels {

struct LowRankTerm {
    runtime::TensorView down;
    runtime::TensorView up;
    float scale = 1.0f;
};

// Physical storage for a logical [out, in] result. Transpose stores [in, out]; input blocks
// store contiguous column chunks as [input_blocks * out, in / input_blocks]. The default
// preserves the base's stored shape, including an already transposed base.
struct AdapterOutputLayout {
    bool transposed = false;
    unsigned input_blocks = 1;
};

class AdapterFusion {
   public:
    explicit AdapterFusion(runtime::Gpu& gpu);
    // Shapes and dtypes must be admitted before encoding. The bounded single-pass route accepts
    // at most eight terms of rank <= 512, with at most one distinct product above rank 64.
    // The shared fuser handles other profiles in passes.
    static bool supports(std::span<const LowRankTerm> terms) noexcept;
    // The base is BF16, F16 or F32, or F8 (E4M3 or E5M2) with its `base_scale`, read as the F16
    // weight the byte times the scale rounds to.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& base,
                std::span<const LowRankTerm> terms, const runtime::TensorView& output,
                bool transposed, std::uint64_t failure, AdapterOutputLayout output_layout = {},
                float base_scale = 1.0f) const;
    // failure names one zero-initialized uint, set to one on a nonfinite destination. Multiple
    // dispatches may share it. Inspect it only after the owning GPU work has completed.
    void encode_check(runtime::CommandBuffer& commands, const runtime::TensorView& value,
                      std::uint64_t failure) const;
    // Builds the pipeline encode() would dispatch for these arguments, `check` standing for a
    // failure word, so that a caller holding several fusions can build theirs at once, on other
    // threads, before it encodes them.
    void build_for(const runtime::TensorView& base, std::span<const LowRankTerm> terms,
                   const runtime::TensorView& output, bool transposed, bool check,
                   AdapterOutputLayout output_layout = {}) const;

   private:
    const runtime::Pipeline& fusion_pipeline(const runtime::TensorView& base,
                                             std::span<const LowRankTerm> terms,
                                             const runtime::TensorView& output, bool transposed,
                                             bool check, AdapterOutputLayout output_layout) const;

    const runtime::Library& library_;
    runtime::PipelineCache<std::string> pipelines_;
};

}  // namespace kinomtl::kernels
