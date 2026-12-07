// A linear layer, y = x W^T + b, on the product kernels (engine/kernels/product.hpp): a
// checkpoint's (out, in) weight rearranged once into FP16 GPU-only storage, or F32 for a layer
// that keeps every weight exactly, in the layout its products run fastest in, and its bias in F32.
// Activations are FP16 or F32 rows: Signals of `rows` rows of features, contiguous by feature.
//
// The layouts, measured at 52,416 rows on the M1 Max:
//   kn          [in][out], read as [K][N]: square and narrower projections, about 2% faster
//               than nk.
//   nk          the checkpoint's [out][in], read transposed: a wide output (4096 to 16384),
//               whose [K][N] rows of 16384 elements run at under half the rate.
//   nk_blocked  input_blocks [out][in / blocks] matrices of the weight's column blocks, read
//               transposed by as many taps, each over one column block of the input's rows: a
//               wide input (16384 to 4096).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::layers {

// What follows a linear layer's bias, in this order: tanh GELU or SiLU, a gate, a residual laid
// out as the output (which may be the output itself, an accumulation in place).
struct LinearEpilogue {
    bool gelu = false;
    bool silu = false;
    std::uint64_t gate = 0;            // F32 rows of the layer's out features, or 0
    std::int64_t gate_row_stride = 0;  // 0: one row of factors for every output row
    const runtime::Signal* residual = nullptr;
    // The outputs stored where this puts them (product.h), with no gate or residual: the output
    // signal is then the placed grid's tokens, Placement::channels each.
    const kernels::product::Placement* placement = nullptr;
};

class Linear {
   public:
    using Layout = kernels::LinearLayout;

    struct Options {
        Layout layout = Layout::kn;
        int input_blocks = 1;  // nk_blocked only: in must be a multiple
        // N, K and the row strides compiled into the layer's product pipelines, which run
        // faster for it with the same bits; false reads them at run time, as conv layers do. The
        // rows stay a run-time parameter either way.
        bool fixed_widths = true;
        // The stored weight's type: FP16, or F32, which holds a BF16 or F16 weight exactly and
        // gives F32 outputs only.
        runtime::DType weights = runtime::DType::f16;
    };

    // `weight` is [out, in] and `bias` [out] or null, BF16, F16 or F32 on the GPU, as a
    // checkpoint stores them; or `weight` F8 with its `scale` (kernels::ProductWeights).
    Linear(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
           const runtime::TensorView& weight, const runtime::TensorView* bias,
           const Options& options, std::string_view label, float scale = 1.0f);

    // Registers an optional writer or encodes the rearrangement. Submit both before the first
    // product that reads the weight.
    void prepare(runtime::CommandBuffer& commands,
                 kernels::WeightPreparation* preparation = nullptr) const {
        weights_.prepare(commands, preparation);
    }

    // Points the layer at another [out, in] weight, with its scale for an F8 one, and at a bias
    // exactly when the layer has one, keeping its storage: the next prepare() rearranges them
    // into it, and `label` names the layer from then on (kernels::ProductWeights::rebind). Throws
    // kinomtl::Error, before changing anything, for a weight or bias that does not fit.
    void rebind(const runtime::TensorView& weight, const runtime::TensorView* bias,
                std::string_view label, float scale = 1.0f);

    std::int64_t in_features() const noexcept { return in_; }
    std::int64_t out_features() const noexcept { return out_; }
    bool has_bias() const noexcept { return weights_.bias() != 0; }
    const Options& options() const noexcept { return options_; }
    // The prepared weight, for kernels that read it themselves, valid while this layer lives.
    kernels::LinearWeights weights() const noexcept {
        return {in_, out_, options_.layout, options_.input_blocks, &weights_, label_};
    }
    // Bytes of stored weight (the bias aside).
    std::size_t weight_bytes() const noexcept { return weights_.bytes(); }
    const std::string& label() const noexcept { return label_; }

    // Encodes output = epilogue(input W^T + b) for FP16 or F32 input [rows, in] and output
    // [rows, out] with the same rows, F32 when the weights are, a residual in the output's type;
    // or, placed, into the output as the placement puts them. The output must not be the input.
    void encode(const kernels::ProductKernels& kernels, runtime::CommandBuffer& commands,
                const runtime::Signal& input, const runtime::Signal& output,
                const LinearEpilogue& epilogue = {}) const;
    // Builds the product pipeline encode() runs for `input` rows of that type into `output` rows
    // of that type with `epilogue`, whose kinds alone choose it: a gate, a residual and a
    // placement given or not, their addresses unread. A later encode finds it built. Any thread
    // may call this, so that a model builds its layers' pipelines at once
    // (runtime::run_concurrently) before any timed work.
    const runtime::Pipeline& build_for(const kernels::ProductKernels& kernels, runtime::DType input,
                                       runtime::DType output,
                                       const LinearEpilogue& epilogue = {}) const;

    // The same for a layer of `in` to `out` features, with a bias or not, made with `options`,
    // before it is bound: a model whose layers bind as it runs builds their pipelines ahead with
    // this. A list of a model's calls that misses one only leaves that pipeline to its encode.
    static const runtime::Pipeline& build_for(const kernels::ProductKernels& kernels,
                                              std::int64_t in, std::int64_t out, bool bias,
                                              const Options& options, runtime::DType input,
                                              runtime::DType output,
                                              const LinearEpilogue& epilogue = {});

   private:
    // The product's types, widths, layout and epilogue for a call: everything but its addresses,
    // rows, groups and taps.
    kernels::ProductCall product_call(runtime::DType input, runtime::DType output,
                                      const LinearEpilogue& epilogue) const;
    static kernels::ProductCall product_call(std::int64_t in, std::int64_t out, bool bias,
                                             const Options& options, runtime::DType stored,
                                             runtime::DType input, runtime::DType output,
                                             const LinearEpilogue& epilogue);

    std::string label_;
    Options options_;
    std::int64_t in_ = 0;
    std::int64_t out_ = 0;
    kernels::ProductWeights weights_;
    std::vector<kernels::product::Tap> taps_;
};

}  // namespace kinomtl::layers
