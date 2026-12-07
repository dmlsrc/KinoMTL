// FP16 dense attention (attention.metal): softmax(Q K^T / sqrt(D)) V per head over token-major FP16
// queries [query tokens, heads * D] and keys and values [key tokens, heads * D], D 64 or 128, every
// query attending to every key. Self- and cross-attention are the same call; the output has the
// queries' shape. Two pipelines, with and without a partial key tile, cover every token count. An
// attention built with key bias has two more, which add a bias to the logits of one rectangle of
// (query, key) pairs (KeyBias), and one built with key weights two more again, which add a bias
// per key to the logits of every query (KeyWeights). QueryKeyBiases adds independently biased
// keys to a selected query range.
//
// Every encode function puts a barrier before its dispatch, so a sequence of them runs in order
// and each sees the writes of the ones before.
#pragma once

#include <cstdint>
#include <span>

#include "engine/kernels/attention.h"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::kernels {

class DenseAttention {
   public:
    // An additive bias on the logits (q.k) / sqrt(D) of the queries in [query_first, query_end)
    // with the keys in [key_first, key_end), in every head, before the softmax. It is in
    // natural-log units, so a multiplicative attention mask whose value on that rectangle is m
    // (and 1 elsewhere) is the bias log m. A range may be empty, which biases nothing: an empty
    // rectangle, or a value of 0, leaves every output bit as without a bias. The value is finite
    // and at most kMaxKeyBias in magnitude.
    struct KeyBias {
        std::int64_t query_first = 0;
        std::int64_t query_end = 0;
        std::int64_t key_first = 0;
        std::int64_t key_end = 0;
        float value = 0.0f;
    };
    // The largest magnitude of a key bias: more than the natural log of any positive float, which
    // lies within +-104, and small enough that adding it to an FP32 score moves the biased logit by
    // at most 2^-16 beyond the score's own rounding.
    static constexpr float kMaxKeyBias = 128.0f;

    // A bias per key on the logits of every query: weights[k] for each key k in [first, end), none
    // for the keys outside it, in every head, before the softmax, in natural-log units as KeyBias.
    // `weights` is F32 [key tokens], dense, 4-byte aligned, in GPU memory that stays valid until
    // the dispatch completes. Its entries in [first, end) must be finite and at most kMaxKeyBias
    // in magnitude, which encode does not check, as it does not read the GPU's memory; entries
    // outside the range are never read. A weight of 0, or an empty range, leaves every output bit
    // as without weights.
    struct KeyWeights {
        runtime::TensorView weights;
        std::int64_t first = 0;
        std::int64_t end = 0;
    };

    // Biases for the queries in [query_first, query_end) and keys in [key_first, key_end).
    // score_biases is dense, 4-byte aligned F32 [key tokens], valid until the dispatch completes.
    // The entries in the key range are logits scaled by sqrt(D) and rounded to FP32 as KeyBias
    // scales them. Gaps between biased key ranges have zero entries. The GPU values must be
    // finite and within scaled_key_bias(kMaxKeyBias, head_dim()) in magnitude.
    struct QueryKeyBiases {
        runtime::TensorView score_biases;
        std::int64_t query_first = 0;
        std::int64_t query_end = 0;
        std::int64_t key_first = 0;
        std::int64_t key_end = 0;
    };

    static float scaled_key_bias(float value, int head_dim);

    // Expands a small table of ordered, disjoint ranges on the GPU into score_biases, one FP32
    // value per key with zeroes in the gaps. The command buffer owns the uploaded range table.
    void encode_key_biases(runtime::CommandBuffer& commands, const runtime::TensorView& output,
                           std::span<const attention::ScaledKeyBiasRange> ranges) const;

    // Builds the pipelines for `heads` heads of `head_dim` (64 or 128), with `key_bias` the pair
    // that takes a KeyBias as well, with `key_weights` the pair that takes KeyWeights, and with
    // `query_key_biases` the pair that takes QueryKeyBiases. Build before any timed work.
    DenseAttention(runtime::Gpu& gpu, int heads, int head_dim, bool key_bias = false,
                   bool key_weights = false, bool query_key_biases = false);

    // Encodes one dispatch, adding `bias` or `weights` to its logits when given. Throws
    // kinomtl::Error, before encoding anything, for inputs the kernel does not handle; for a bias
    // and weights together; for a bias given to an attention built without key bias, with a range
    // outside the query or key tokens, or with a value that is not finite or exceeds kMaxKeyBias in
    // magnitude; and for weights given to an attention built without key weights, in a view that
    // is not dense, 4-byte aligned F32 [key tokens], or with a range outside the key tokens.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& queries,
                const runtime::TensorView& keys, const runtime::TensorView& values,
                const runtime::TensorView& output, const KeyBias* bias = nullptr,
                const KeyWeights* weights = nullptr) const;

    // Encodes the query-range specialization. Throws before encoding for an unsupported view,
    // range, or an attention built without query key biases.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& queries,
                const runtime::TensorView& keys, const runtime::TensorView& values,
                const runtime::TensorView& output, const QueryKeyBiases& biases) const;

    int heads() const noexcept { return heads_; }
    int head_dim() const noexcept { return head_dim_; }
    // Whether this attention was built with key bias, so that encode takes a KeyBias.
    bool key_bias() const noexcept { return biased_whole_tiles_.valid(); }
    // Whether this attention was built with key weights, so that encode takes KeyWeights.
    bool key_weights() const noexcept { return weighted_whole_tiles_.valid(); }

   private:
    int heads_;
    int head_dim_;
    runtime::Pipeline whole_tiles_;         // the key count a multiple of the 16-key tile
    runtime::Pipeline key_tail_;            // a partial last key tile
    runtime::Pipeline biased_whole_tiles_;  // the same two with a key bias, when built with it
    runtime::Pipeline biased_key_tail_;
    runtime::Pipeline weighted_whole_tiles_;  // and with key weights, when built with them
    runtime::Pipeline weighted_key_tail_;
    runtime::Pipeline query_key_biases_whole_tiles_;
    runtime::Pipeline query_key_biases_key_tail_;
    runtime::Pipeline expand_key_biases_;
};

}  // namespace kinomtl::kernels
