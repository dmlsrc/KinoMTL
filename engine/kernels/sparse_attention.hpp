// Routed sparse attention, Sol-Attn (sparse_attention.metal), over token-major FP16 queries, keys
// and values [tokens, heads * 128]: every query attends to its routed key blocks exactly and to
// every other block through the block's mean key and mean value. A call takes its tokens in a
// routing order, such as encode_order's Morton order of a raster grid, and writes its output in the
// inputs' order. Its scratch carries the routing from one kernel to the next.
//
// Every encode function puts a barrier before each of its dispatches, so a sequence of them runs
// in order and each sees the writes of the ones before.
#pragma once

#include <cstdint>
#include <map>
#include <utility>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::kernels {

// What one call routes.
struct SparseAttentionCall {
    // Each query block routes the key blocks scoring above mean + tau std of its row, besides its
    // own block and both neighbors: a larger tau routes fewer. Finite.
    double tau = 1.0;
    // Error-ranked routing: each query block keeps the threshold's count of routed blocks and
    // fills it with the key blocks whose mean key and mean value would leave the largest weight
    // error, estimated on every fourth of its queries from each key block's mean key and
    // per-dimension key variance.
    bool error_routing = false;
    // PISA's first-order term: each unrouted block adds its mean-key weight over its length times
    // q G, with G each head's mean over the blocks of (k - kmean)^T v. Needs a scratch made for it.
    bool first_order = false;
};

// The buffers a call hands from one kernel to the next, for calls of up to `tokens` tokens of
// `heads` heads: the routing-order copies of the queries, keys and values, the blocks' means, the
// key statistics, and the routing's counts, scores, lists and words; with `first_order`, also the
// first-order matrices and q G, F32 [tokens, heads * 128]. A transformer keeps one, for its
// largest call.
class SparseAttentionScratch {
   public:
    SparseAttentionScratch(runtime::Gpu& gpu, std::int64_t tokens, int heads,
                           bool first_order = false);

    std::int64_t tokens() const noexcept { return tokens_; }
    int heads() const noexcept { return heads_; }
    // The bytes of its buffers.
    std::size_t bytes() const noexcept;
    // The routing of the last call encoded with this scratch, for checks: U32 [heads, blocks],
    // U16 [heads, blocks, blocks] and U32 [heads, blocks, words] of its token count.
    runtime::TensorView counts(std::int64_t tokens) const;
    runtime::TensorView lists(std::int64_t tokens) const;
    runtime::TensorView words(std::int64_t tokens) const;
    // Its routing-order queries, FP16 [tokens, heads * 128], and blocks' mean queries, keys and
    // values, F32, FP16 and FP16 [heads, blocks, 128].
    runtime::TensorView routed_queries(std::int64_t tokens) const;
    runtime::TensorView query_means(std::int64_t tokens) const;
    runtime::TensorView key_means(std::int64_t tokens) const;
    runtime::TensorView value_means(std::int64_t tokens) const;
    // With error routing, its blocks' key variances, FP16 [heads, blocks, 128], and its scores,
    // F32 [heads, blocks, blocks].
    runtime::TensorView key_variances(std::int64_t tokens) const;
    runtime::TensorView scores(std::int64_t tokens) const;
    // With the first-order term, its matrices, F32 [heads, 128, 128], and q G, F32 [tokens,
    // heads * 128] in routing order.
    runtime::TensorView first_order_matrices() const;
    runtime::TensorView query_first_order(std::int64_t tokens) const;
    bool first_order() const noexcept { return first_order_.valid(); }

   private:
    friend class SparseAttention;

    std::int64_t tokens_;
    int heads_;
    runtime::Buffer routed_queries_;
    runtime::Buffer routed_keys_;
    runtime::Buffer routed_values_;
    runtime::Buffer query_means_;
    runtime::Buffer key_means_;
    runtime::Buffer value_means_;
    runtime::Buffer key_variances_;
    runtime::Buffer statistics_;
    runtime::Buffer counts_;
    runtime::Buffer scores_;
    runtime::Buffer lists_;
    runtime::Buffer words_;
    runtime::Buffer first_order_;
    runtime::Buffer query_first_order_;
};

class SparseAttention {
   public:
    // Builds the pipelines for `heads` heads of 128; do this before any timed work.
    SparseAttention(runtime::Gpu& gpu, int heads);

    // Builds the attention's pipeline for calls of `tokens` tokens, which compiles the count in,
    // with or without the first-order term; do this before any timed work. encode builds it at a
    // count's first call otherwise.
    void build_for(std::int64_t tokens, bool first_order = false) const;

    // Encodes the routing order of `order`'s tokens, U32 [tokens]: a frames x height x width
    // raster grid along a 3-D Morton curve, then the tokens after the grid in their own order.
    // Throws kinomtl::Error, before encoding anything, for a grid the tokens cannot hold or with a
    // side of 65,536 or more.
    void encode_order(runtime::CommandBuffer& commands, const runtime::TensorView& order,
                      std::int64_t frames, std::int64_t height, std::int64_t width) const;

    // Encodes one call: `queries`, `keys` and `values`, FP16 [tokens, heads * 128] in input order,
    // routed in `order`, U32 [tokens], where routing row t is input row order[t], into `output`,
    // FP16 [tokens, heads * 128] in input order. Throws kinomtl::Error, before encoding anything,
    // for inputs the kernels do not handle or a scratch too small.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& queries,
                const runtime::TensorView& keys, const runtime::TensorView& values,
                const runtime::TensorView& order, const runtime::TensorView& output,
                const SparseAttentionCall& call, SparseAttentionScratch& scratch) const;

    int heads() const noexcept { return heads_; }

   private:
    // The attention's pipeline with `tokens` compiled in, with or without the first-order term,
    // built at its first use.
    const runtime::Pipeline& attention_for(std::int64_t tokens, bool first_order) const;

    int heads_;
    const runtime::Library* library_;
    mutable std::map<std::pair<std::int64_t, bool>, runtime::Pipeline> attention_;
    runtime::Pipeline order_;
    runtime::Pipeline prepare_;
    runtime::Pipeline prepare_variances_;
    runtime::Pipeline statistics_;
    runtime::Pipeline threshold_;
    runtime::Pipeline threshold_counts_;
    runtime::Pipeline error_scores_;
    runtime::Pipeline select_;
    runtime::Pipeline first_order_matrix_;
    runtime::Pipeline first_order_product_;
};

}  // namespace kinomtl::kernels
