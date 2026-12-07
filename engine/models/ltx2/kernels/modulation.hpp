// LTX's modulation kernels (modulation.metal), FP16 rows in and out with F32 modulation:
//
//   Modulate         out = norm(x) * (1 + scale) + shift: AdaLN with RMSNorm unweighted, the
//                    output head with LayerNorm without affine parameters, or with no norm a
//                    block's text context; and the diffusion decoder's AdaLN, its weighted RMSNorm
//                    rounded to FP16 and modulated in FP16 steps
//   ModulationTable  a block's modulation rows, table[k] + embedding[r][first + k] (or every
//                    table row plus the one embedding row first, as the output head adds its
//                    timestep), for each of the step's distinct timesteps r
//   HeadGate         an attention's output times 2 * sigmoid of its head's gate logit
//   KeyframeMarker   LTX-2.5's learned keyframe marker added to the rows it marks
//
// A gated residual, x + y * gate, is the epilogue of the product that makes y (kernels/linear.hpp).
//
// Every encode function puts a barrier before its dispatch, so a sequence of them runs in order
// and each sees the writes of the ones before.
#pragma once

#include <cstdint>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

// A scale, shift or gate: F32 rows of a stream's width, one per distinct timestep of the step,
// and which of them each token reads.
struct Modulation {
    std::uint64_t address = 0;     // GPU address of row 0
    std::int64_t row_stride = 0;   // floats between consecutive rows; 0 with a single row
    std::uint64_t token_rows = 0;  // GPU address of a uint per token, or 0: every token reads row 0
};

class Modulate {
   public:
    // What a row is normalized with before it is modulated: nothing; RMSNorm without a weight;
    // LayerNorm without affine parameters; or, for the diffusion decoder, RMSNorm with an F16
    // weight, x * rsqrt(mean(x^2) + eps) * weight rounded to FP16, then modulated in FP16 steps:
    // times 1 + scale, then plus shift, the scale, 1 + scale, the shift and each result rounded
    // to FP16. The others modulate in FP32 and round once.
    enum class Norm { none, rms, layer, rms_weighted };

    // Builds the pipelines for rows of `feature_dim` features, a multiple of 4 up to 8192, in
    // `input` (F16, or F32 for the transformer's F32 hidden states; rms_weighted takes F16),
    // normalized with `norm` first; do this before any timed work. A row of up to 1024 features
    // takes one simdgroup, eight rows a threadgroup; a longer one takes a threadgroup.
    Modulate(runtime::Gpu& gpu, int feature_dim, Norm norm,
             runtime::DType input = runtime::DType::f16);

    // Encodes one dispatch of rows [rows, feature_dim] in the input type into FP16 rows of the
    // same shape, which may be the input when it is FP16; rms_weighted takes `weight`, dense F16
    // [feature_dim], and no other norm takes one. Throws kinomtl::Error, before encoding
    // anything, for inputs the kernel does not handle.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& input,
                const runtime::TensorView& output, const Modulation& scale, const Modulation& shift,
                float eps, const runtime::TensorView* weight = nullptr) const;

    int feature_dim() const noexcept { return feature_dim_; }
    Norm norm() const noexcept { return norm_; }
    runtime::DType input() const noexcept { return input_; }
    std::uint32_t threadgroup_size() const noexcept { return threadgroup_size_; }
    // Rows a threadgroup takes: one a simdgroup, or 1 for one across the threadgroup.
    std::uint32_t rows_per_threadgroup() const noexcept { return rows_per_threadgroup_; }

   private:
    int feature_dim_;
    Norm norm_;
    runtime::DType input_;
    std::uint32_t threadgroup_size_ = 0;
    std::uint32_t rows_per_threadgroup_ = 1;
    runtime::Pipeline shared_;   // every token reads row 0
    runtime::Pipeline indexed_;  // each token reads its own row
};

class ModulationTable {
   public:
    // Which embedding row each table row adds: its own, first + k, or the one row first for all.
    enum class Rows { each, shared };

    explicit ModulationTable(runtime::Gpu& gpu);

    // Encodes out[r][k][n] = table[k][n] + embedding[r][first + k][n] (or embedding[r][first][n]
    // with Rows::shared) for table [count, width] F32, embedding [rows, embedding_count, width]
    // F16 or F32 and output [rows, count, width] F32.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& table,
                const runtime::TensorView& embedding, int first, const runtime::TensorView& output,
                Rows rows = Rows::each) const;

   private:
    runtime::Pipeline from_half_;
    runtime::Pipeline from_float_;
};

class HeadGate {
   public:
    explicit HeadGate(runtime::Gpu& gpu);

    // Encodes out[t][h * head_dim + i] = x[t][h * head_dim + i] * 2 * sigmoid(logits[t][h]) for
    // FP16 x and output [tokens, heads * head_dim], which may be one buffer, and FP16 logits
    // [tokens, heads] or a [tokens, heads] view with rows `logits` strides apart.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& input,
                const runtime::TensorView& logits, const runtime::TensorView& output, int heads,
                int head_dim) const;

   private:
    runtime::Pipeline pipeline_;
};

class KeyframeMarker {
   public:
    explicit KeyframeMarker(runtime::Gpu& gpu);

    // Encodes x[row][n] += embedding[n] for the rows of [first_a, first_a + count_a) and of
    // [first_b, first_b + count_b), the sum in F32, for x F32 or F16 [rows, width], updated in
    // place, and embedding F16 [width]. Throws kinomtl::Error, before encoding anything, for a
    // range outside x's rows or misshapen inputs.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& x,
                const runtime::TensorView& embedding, std::int64_t first_a, std::int64_t count_a,
                std::int64_t first_b, std::int64_t count_b) const;

   private:
    runtime::Pipeline f16_;
    runtime::Pipeline f32_;
};

}  // namespace kinomtl::ltx2
