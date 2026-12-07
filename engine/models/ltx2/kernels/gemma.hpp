// Gemma 4's kernels (gemma.metal) on the host: its weighted RMSNorm, the post-norms that add a
// sub-layer's normalized output to the residual stream, the 49 states' normalization into the
// feature projection's layout, and causal grouped-query attention.
//
// Every encode function puts a barrier before its dispatches, so a sequence of them runs in order
// and each sees the writes of the ones before.
#pragma once

#include <cstdint>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

class GemmaNorm {
   public:
    // Builds the pipeline for rows of `feature_dim` features, a multiple of 4 up to 8192, read in
    // `input` (F32 or F16) and written in `output` (F16 or F32; from F16 rows, F16 only).
    GemmaNorm(runtime::Gpu& gpu, int feature_dim, runtime::DType input, runtime::DType output);

    // Encodes out = x / sqrt(mean(x^2) + eps) * w, one threadgroup per row, for input and output
    // [rows, feature_dim] and the F32 weight [feature_dim]. Throws kinomtl::Error, before encoding
    // anything, for views the kernel does not handle.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& input,
                const runtime::TensorView& weight, const runtime::TensorView& output,
                float eps) const;

   private:
    int feature_dim_;
    runtime::DType input_;
    runtime::DType output_;
    std::uint32_t threadgroup_size_ = 0;
    runtime::Pipeline pipeline_;
};

class GemmaResidualNorm {
   public:
    // Builds the pipeline for rows of `feature_dim` features, the residual stream in `stream`
    // (F32 or F16).
    GemmaResidualNorm(runtime::Gpu& gpu, int feature_dim, runtime::DType stream);

    // Encodes out = (residual + y / sqrt(mean(y^2) + eps) * w) * scale for y F32 [rows,
    // feature_dim], the residual and the output [rows, feature_dim] in the stream's type (the
    // output may be the residual) and the F32 weight [feature_dim].
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& y,
                const runtime::TensorView& residual, const runtime::TensorView& weight,
                const runtime::TensorView& output, float eps, float scale) const;

   private:
    int feature_dim_;
    runtime::DType stream_;
    std::uint32_t threadgroup_size_ = 0;
    runtime::Pipeline pipeline_;
};

class GemmaFeatures {
   public:
    // Builds the pipelines for states of `width` features in `states` (F32 or F16).
    GemmaFeatures(runtime::Gpu& gpu, int width, runtime::DType states);

    // Encodes the feature projection's inputs from the states [layers, tokens, width]: each row's
    // inverse RMS, 1 / sqrt(mean(row^2) + eps), into `inverse`, F32 [layers * tokens], then for
    // token t, feature h and layer l, video[t][h * layers + l] = states[l][t][h] * inverse[l][t] *
    // video_scale and the audio's with audio_scale, F16 [tokens, width * layers] each.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& states,
                const runtime::TensorView& inverse, const runtime::TensorView& video,
                const runtime::TensorView& audio, float eps, float video_scale,
                float audio_scale) const;

   private:
    int width_;
    runtime::DType states_;
    std::uint32_t threadgroup_size_ = 0;
    runtime::Pipeline inverse_rms_;
    runtime::Pipeline features_;
};

class CausalAttention {
   public:
    // Builds the pipeline for `heads` query heads over `kv_heads` key and value heads, which
    // divide them, of `head_dim` (256 or 512) features.
    CausalAttention(runtime::Gpu& gpu, int heads, int kv_heads, int head_dim);

    // The rows a query, key, value or output buffer holds for `tokens` tokens: whole tiles.
    static std::int64_t padded_rows(std::int64_t tokens);

    // Encodes softmax(scale Q K^T) V per head, query i attending to keys j <= i with
    // i - j < window, for FP16 queries and output [padded_rows(tokens), heads * head_dim] and
    // keys and values [padded_rows(tokens), kv_heads * head_dim] whose rows past `tokens` are
    // zero. Rows of the output past `tokens` are not written.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& queries,
                const runtime::TensorView& keys, const runtime::TensorView& values,
                const runtime::TensorView& output, std::int64_t tokens, std::uint32_t window,
                float scale) const;

    int heads() const noexcept { return heads_; }
    int kv_heads() const noexcept { return kv_heads_; }
    int head_dim() const noexcept { return head_dim_; }

   private:
    int heads_;
    int kv_heads_;
    int head_dim_;
    runtime::Pipeline pipeline_;
};

}  // namespace kinomtl::ltx2
