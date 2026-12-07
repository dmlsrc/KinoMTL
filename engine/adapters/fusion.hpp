// Ordered low-rank fusion in F32, with one final cast into a fresh stored weight.
#pragma once

#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "engine/adapters/lora.hpp"
#include "engine/kernels/product.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::adapters {

struct LoraFusionOptions {
    bool transposed = false;
    bool check_finite = true;
};

// Prepared storage and commands for one weight. Construction does no GPU work. Encoding neither
// submits nor waits, so a block can batch its weights while a previous block is running. Input
// owners remain alive through execution; check() reads only the GPU's small status word after
// the caller has established completion. Arithmetic and final-dtype checks happen on the GPU.
// The base may be F8 (E4M3 or E5M2) with its `base_scale`: each byte reads as the F16 weight the
// byte times the scale rounds to, as an FP8 checkpoint's weights are dequantized before fusion.
// A recycled output must be complete, have the same allocation size, and overlap no input. It
// is fully overwritten; reuse keeps streamed binding within its existing two staging slots.
class LoraFusion {
   public:
    LoraFusion(runtime::Gpu& gpu, const kernels::ProductKernels& products,
               const kernels::AdapterFusion& kernel, const runtime::TensorView& base,
               std::span<const LoraTerm> terms, runtime::DType destination,
               LoraFusionOptions options = {}, runtime::Buffer recycled_output = {},
               float base_scale = 1.0f);
    // Borrow final product storage instead of allocating a checkpoint-layout intermediate.
    // Its owner must outlive execution. The layout is KN, NK, or blocked NK from a linear map.
    LoraFusion(runtime::Gpu& gpu, const kernels::ProductKernels& products,
               const kernels::AdapterFusion& kernel, const runtime::TensorView& base,
               std::span<const LoraTerm> terms, const runtime::TensorView& destination,
               const kernels::WeightLayout& layout, LoraFusionOptions options = {},
               float base_scale = 1.0f);
    void encode(runtime::CommandBuffer& commands) const;
    // Builds the single-pass pipeline encode() will dispatch, if it takes that route, so that
    // a part's fusions can build theirs at once before any encodes.
    void build_pipeline() const;
    // After encode(), the working matrix and the widened factors, which only the encoded GPU work
    // reads: their storage goes once that work completes rather than with this object. Encode
    // only before it.
    void release_scratch() noexcept;
    void check() const;
    runtime::TensorView view() const [[clang::lifetimebound]];
    runtime::Buffer take_result() { return std::move(result_); }

   private:
    LoraFusion(runtime::Gpu& gpu, const kernels::ProductKernels& products,
               const kernels::AdapterFusion& kernel, const runtime::TensorView& base,
               std::span<const LoraTerm> terms, runtime::DType destination,
               LoraFusionOptions options, runtime::Buffer recycled_output,
               const runtime::TensorView& external, const kernels::WeightLayout* layout,
               float base_scale);
    const kernels::ProductKernels& products_;
    const kernels::AdapterFusion& kernel_;
    runtime::TensorView base_;
    float base_scale_ = 1.0f;
    runtime::TensorView output_;
    kernels::AdapterOutputLayout output_layout_;
    std::optional<kernels::WeightLayout> gather_layout_;
    runtime::DType destination_;
    LoraFusionOptions options_;
    bool single_pass_ = false;
    bool external_ = false;
    std::vector<LoraTerm> terms_;
    runtime::Buffer result_, working_, failure_;
    std::vector<runtime::Buffer> gates_, converted_;
    std::vector<std::pair<runtime::TensorView, runtime::TensorView>> conversions_;
};

// Base is a dense BF16/F16/F32 matrix, or F8 with its `base_scale`, physically [out, in], or
// [in, out] when transposed.
// Each term supplies dense down [rank, in] and up [out, rank], with a finite effective scale.
// The result has base's physical shape and destination dtype (F32 or F16). Terms accumulate in
// the given order in F32; only the final result is narrowed. Waits before returning. The optional
// finite check covers an actively adapted result, not disabled terms or an unchanged base.
// Model admission selects compatible targets and records skipped ones before this call.
// Input buffers stay untouched, including on failure.
runtime::Buffer fuse_lora(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                          const kernels::AdapterFusion& fusion, const runtime::TensorView& base,
                          std::span<const LoraTerm> terms, runtime::DType destination,
                          LoraFusionOptions options = {}, float base_scale = 1.0f);

}  // namespace kinomtl::adapters
