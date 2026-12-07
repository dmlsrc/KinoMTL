#include "engine/kernels/sparse_attention.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <string>

#include "engine/kernels/counts.hpp"
#include "engine/kernels/sparse_attention.h"
#include "kinomtl/error.hpp"

namespace kinomtl::kernels {

namespace {

namespace s = sparse_attention;
using runtime::DType;
using runtime::Residency;
using runtime::TensorView;

constexpr Require require("sparse attention: ");

constexpr std::int64_t kHeadDim = s::kHeadDim;
constexpr std::int64_t kBlock = s::kBlock;

std::int64_t blocks_of(std::int64_t tokens) { return (tokens + kBlock - 1) / kBlock; }

std::int64_t words_of(std::int64_t blocks) { return (blocks + s::kWordBits - 1) / s::kWordBits; }

// A new shared buffer of `count` elements of `size` bytes, for activations.
runtime::Buffer scratch_buffer(runtime::Gpu& gpu, std::initializer_list<std::int64_t> extents,
                               std::int64_t size, const char* label) {
    std::int64_t count = size;
    for (const std::int64_t extent : extents) {
        count = checked_product({count, extent}, label);
    }
    return runtime::shared_buffer(gpu, static_cast<std::size_t>(count), Residency::activations,
                                  label);
}

void require_rows(const TensorView& view, std::int64_t width, const std::string& what) {
    require(view.dtype == DType::f16 && view.rank == 2 && view.is_dense() && view.dim(1) == width &&
                view.dim(0) > 0 && view.address % 8 == 0,
            what + " must be dense, 8-byte aligned F16 [tokens, " + std::to_string(width) +
                "] with at least one token, not " + view.describe());
}

}  // namespace

SparseAttentionScratch::SparseAttentionScratch(runtime::Gpu& gpu, std::int64_t tokens, int heads,
                                               bool first_order)
    : tokens_(tokens), heads_(heads) {
    require(tokens > 0 && tokens <= std::int64_t{s::kMaxBlocks} * kBlock && heads > 0,
            "a scratch needs from 1 to " + std::to_string(std::int64_t{s::kMaxBlocks} * kBlock) +
                " tokens and a positive head count, not " + std::to_string(tokens) + " of " +
                std::to_string(heads));
    const std::int64_t blocks = blocks_of(tokens);
    const std::int64_t width = std::int64_t{heads} * kHeadDim;
    routed_queries_ = scratch_buffer(gpu, {tokens, width}, 2, "sparse attention routed queries");
    routed_keys_ = scratch_buffer(gpu, {tokens, width}, 2, "sparse attention routed keys");
    routed_values_ = scratch_buffer(gpu, {tokens, width}, 2, "sparse attention routed values");
    query_means_ =
        scratch_buffer(gpu, {heads, blocks, kHeadDim}, 4, "sparse attention query means");
    key_means_ = scratch_buffer(gpu, {heads, blocks, kHeadDim}, 2, "sparse attention key means");
    value_means_ =
        scratch_buffer(gpu, {heads, blocks, kHeadDim}, 2, "sparse attention value means");
    key_variances_ =
        scratch_buffer(gpu, {heads, blocks, kHeadDim}, 2, "sparse attention key variances");
    statistics_ = scratch_buffer(gpu, {heads, 2, kHeadDim}, 4, "sparse attention key statistics");
    counts_ = scratch_buffer(gpu, {heads, blocks}, 4, "sparse attention counts");
    scores_ = scratch_buffer(gpu, {heads, blocks, blocks}, 4, "sparse attention scores");
    lists_ = scratch_buffer(gpu, {heads, blocks, blocks}, 2, "sparse attention lists");
    words_ = scratch_buffer(gpu, {heads, blocks, words_of(blocks)}, 4, "sparse attention words");
    if (first_order) {
        first_order_ =
            scratch_buffer(gpu, {heads, kHeadDim, kHeadDim}, 4, "sparse attention first order");
        query_first_order_ =
            scratch_buffer(gpu, {tokens, width}, 4, "sparse attention query first order");
    }
}

std::size_t SparseAttentionScratch::bytes() const noexcept {
    std::size_t total = 0;
    for (const runtime::Buffer* buffer :
         {&routed_queries_, &routed_keys_, &routed_values_, &query_means_, &key_means_,
          &value_means_, &key_variances_, &statistics_, &counts_, &scores_, &lists_, &words_,
          &first_order_, &query_first_order_}) {
        total += buffer->valid() ? buffer->size() : 0;
    }
    return total;
}

TensorView SparseAttentionScratch::counts(std::int64_t tokens) const {
    return runtime::view(counts_, DType::u32, {heads_, blocks_of(tokens)});
}

TensorView SparseAttentionScratch::lists(std::int64_t tokens) const {
    const std::int64_t blocks = blocks_of(tokens);
    return runtime::view(lists_, DType::u16, {heads_, blocks, blocks});
}

TensorView SparseAttentionScratch::words(std::int64_t tokens) const {
    const std::int64_t blocks = blocks_of(tokens);
    return runtime::view(words_, DType::u32, {heads_, blocks, words_of(blocks)});
}

TensorView SparseAttentionScratch::routed_queries(std::int64_t tokens) const {
    return runtime::view(routed_queries_, DType::f16, {tokens, std::int64_t{heads_} * kHeadDim});
}

TensorView SparseAttentionScratch::query_means(std::int64_t tokens) const {
    return runtime::view(query_means_, DType::f32, {heads_, blocks_of(tokens), kHeadDim});
}

TensorView SparseAttentionScratch::key_means(std::int64_t tokens) const {
    return runtime::view(key_means_, DType::f16, {heads_, blocks_of(tokens), kHeadDim});
}

TensorView SparseAttentionScratch::key_variances(std::int64_t tokens) const {
    return runtime::view(key_variances_, DType::f16, {heads_, blocks_of(tokens), kHeadDim});
}

TensorView SparseAttentionScratch::scores(std::int64_t tokens) const {
    const std::int64_t blocks = blocks_of(tokens);
    return runtime::view(scores_, DType::f32, {heads_, blocks, blocks});
}

TensorView SparseAttentionScratch::first_order_matrices() const {
    require(first_order_.valid(), "the scratch was made without the first-order term");
    return runtime::view(first_order_, DType::f32, {heads_, kHeadDim, kHeadDim});
}

TensorView SparseAttentionScratch::query_first_order(std::int64_t tokens) const {
    require(query_first_order_.valid(), "the scratch was made without the first-order term");
    return runtime::view(query_first_order_, DType::f32, {tokens, std::int64_t{heads_} * kHeadDim});
}

TensorView SparseAttentionScratch::value_means(std::int64_t tokens) const {
    return runtime::view(value_means_, DType::f16, {heads_, blocks_of(tokens), kHeadDim});
}

SparseAttention::SparseAttention(runtime::Gpu& gpu, int heads)
    : heads_(heads), library_(&gpu.library("sparse_attention")) {
    require(heads > 0, "heads must be positive, not " + std::to_string(heads));
    const runtime::Library& library = *library_;
    const auto head_count = static_cast<std::uint32_t>(heads);
    const runtime::FunctionConstant with_heads[] = {{s::kHeadsConstant, head_count}};
    const runtime::FunctionConstant means[] = {{s::kHeadsConstant, head_count},
                                               {s::kVarianceConstant, 0u}};
    const runtime::FunctionConstant variances[] = {{s::kHeadsConstant, head_count},
                                                   {s::kVarianceConstant, 1u}};
    const runtime::FunctionConstant with_scores[] = {{s::kScoresConstant, 1u}};
    const runtime::FunctionConstant counts_only[] = {{s::kScoresConstant, 0u}};
    // At once: one at a time, Metal took 0.22 s to compile them cold.
    const runtime::PipelineRequest requests[] = {
        {&order_, "morton_order", {}, s::kOrderThreads},
        {&prepare_, "sparse_attention_prepare", means},
        {&prepare_variances_, "sparse_attention_prepare", variances},
        {&statistics_, "sparse_attention_key_statistics", {}, s::kStatisticsThreads},
        {&threshold_, "sparse_attention_threshold", with_scores, s::kRoutingThreads},
        {&threshold_counts_, "sparse_attention_threshold", counts_only, s::kRoutingThreads},
        {&error_scores_, "sparse_attention_error_scores", with_heads, s::kScoreThreads},
        {&select_, "sparse_attention_select", {}, s::kRoutingThreads},
        {&first_order_matrix_, "sparse_attention_first_order_matrix", with_heads,
         s::kMatrixThreads},
        {&first_order_product_, "sparse_attention_first_order_product", with_heads,
         s::kProductThreads},
    };
    library.build(requests);
}

void SparseAttention::build_for(std::int64_t tokens, bool first_order) const {
    require(tokens > 0 && tokens <= std::int64_t{s::kMaxBlocks} * kBlock,
            "a call routes from 1 to " + std::to_string(std::int64_t{s::kMaxBlocks} * kBlock) +
                " tokens, not " + std::to_string(tokens));
    (void)attention_for(tokens, first_order);
}

const runtime::Pipeline& SparseAttention::attention_for(std::int64_t tokens,
                                                        bool first_order) const {
    const std::pair key{tokens, first_order};
    const auto found = attention_.find(key);
    if (found != attention_.end()) {
        return found->second;
    }
    const runtime::FunctionConstant constants[] = {
        {s::kHeadsConstant, static_cast<std::uint32_t>(heads_)},
        {s::kTokensConstant, static_cast<std::uint32_t>(tokens)},
        {s::kFirstOrderConstant, first_order ? 1u : 0u}};
    return attention_
        .emplace(key, library_->pipeline(
                          first_order ? "sparse_attention_merged_centroids" : "sparse_attention",
                          constants, s::kAttentionThreads))
        .first->second;
}

void SparseAttention::encode_order(runtime::CommandBuffer& commands, const TensorView& order,
                                   std::int64_t frames, std::int64_t height,
                                   std::int64_t width) const {
    require(
        order.dtype == DType::u32 && order.rank == 1 && order.is_dense() && order.dim(0) > 0,
        "the order must be dense U32 [tokens] with at least one token, not " + order.describe());
    const std::int64_t tokens = order.dim(0);
    require(frames > 0 && height > 0 && width > 0, "a Morton grid's sides must be positive");
    const std::int64_t side = std::max({frames, height, width});
    require(side < (std::int64_t{1} << s::kMaxGridBits),
            "a Morton grid's sides must be below 65,536, not " + std::to_string(side));
    const std::int64_t grid = checked_product({frames, height, width}, "Morton grid tokens");
    require(grid <= tokens, std::to_string(tokens) + " tokens cannot hold a " +
                                std::to_string(frames) + "x" + std::to_string(height) + "x" +
                                std::to_string(width) + " grid");
    const s::OrderParams params{
        u32(frames, "Morton grid frames"), u32(height, "Morton grid height"),
        u32(width, "Morton grid width"), u32(tokens, "Morton order tokens"),
        static_cast<std::uint32_t>(std::bit_width(static_cast<std::uint64_t>(side)))};
    commands.barrier();
    commands.bind(s::kOrder, order.address);
    commands.bind_constant(s::kParams, params);
    commands.dispatch(order_, {groups(tokens, s::kOrderThreads), 1, 1}, {s::kOrderThreads, 1, 1});
}

void SparseAttention::encode(runtime::CommandBuffer& commands, const TensorView& queries,
                             const TensorView& keys, const TensorView& values,
                             const TensorView& order, const TensorView& output,
                             const SparseAttentionCall& call,
                             SparseAttentionScratch& scratch) const {
    const std::int64_t width = std::int64_t{heads_} * kHeadDim;
    require_rows(queries, width, "the queries");
    require_rows(keys, width, "the keys");
    require_rows(values, width, "the values");
    require_rows(output, width, "the output");
    const std::int64_t tokens = queries.dim(0);
    require(
        keys.dim(0) == tokens && values.dim(0) == tokens && output.dim(0) == tokens,
        "the keys, values and output must have the queries' " + std::to_string(tokens) + " tokens");
    require(
        order.dtype == DType::u32 && order.rank == 1 && order.is_dense() && order.dim(0) == tokens,
        "the order must be dense U32 [" + std::to_string(tokens) + "], one index a token, not " +
            order.describe());
    require(tokens <= std::int64_t{s::kMaxBlocks} * kBlock,
            "a call routes at most " + std::to_string(s::kMaxBlocks) +
                " blocks of 64 tokens, not " + std::to_string(tokens) + " tokens");
    // The kernels' element offsets are 32-bit ints.
    require(queries.numel() <= std::numeric_limits<std::int32_t>::max(),
            "the queries have more elements than 31-bit offsets reach");
    require(std::isfinite(call.tau), "tau must be finite, not " + std::to_string(call.tau));
    require(scratch.heads() == heads_ && scratch.tokens() >= tokens,
            "the scratch holds " + std::to_string(scratch.tokens()) + " tokens of " +
                std::to_string(scratch.heads()) + " heads, not " + std::to_string(tokens) + " of " +
                std::to_string(heads_));
    require(!call.first_order || scratch.first_order(),
            "the first-order term needs a scratch made for it");

    const std::int64_t blocks = blocks_of(tokens);
    // The routing's scale and its square in double, each rounded once.
    const double log2_scale = std::pow(static_cast<double>(kHeadDim), -0.5) * 1.4426950408889634;
    const double root_dim = std::sqrt(static_cast<double>(kHeadDim));
    const std::int64_t last_length = tokens - (blocks - 1) * kBlock;
    const s::Params params{
        static_cast<std::uint32_t>(tokens),
        static_cast<std::uint32_t>(blocks),
        static_cast<std::uint32_t>(words_of(blocks)),
        static_cast<std::uint32_t>(last_length),
        static_cast<float>(call.tau),
        static_cast<float>(log2_scale),
        static_cast<float>(log2_scale * log2_scale),
        1.0e-6f,
        static_cast<float>(1.0 / static_cast<double>(blocks)),
        static_cast<float>(std::log(static_cast<double>(kBlock)) * root_dim),
        static_cast<float>(std::log(static_cast<double>(last_length)) * root_dim),
        static_cast<float>(1.0 / static_cast<double>(kBlock)),
        static_cast<float>(1.0 / static_cast<double>(last_length)),
    };
    const auto heads = static_cast<std::uint32_t>(heads_);
    const auto block_count = static_cast<std::uint32_t>(blocks);

    commands.bind(s::kQueries, queries.address);
    commands.bind(s::kKeys, keys.address);
    commands.bind(s::kValues, values.address);
    commands.bind(s::kOrder, order.address);
    commands.bind(s::kRoutedQueries, scratch.routed_queries_.gpu_address());
    commands.bind(s::kRoutedKeys, scratch.routed_keys_.gpu_address());
    commands.bind(s::kRoutedValues, scratch.routed_values_.gpu_address());
    commands.bind(s::kQueryMeans, scratch.query_means_.gpu_address());
    commands.bind(s::kKeyMeans, scratch.key_means_.gpu_address());
    commands.bind(s::kValueMeans, scratch.value_means_.gpu_address());
    commands.bind(s::kKeyVariances, scratch.key_variances_.gpu_address());
    commands.bind(s::kKeyStatistics, scratch.statistics_.gpu_address());
    commands.bind(s::kCounts, scratch.counts_.gpu_address());
    commands.bind(s::kScores, scratch.scores_.gpu_address());
    commands.bind(s::kLists, scratch.lists_.gpu_address());
    commands.bind(s::kWords, scratch.words_.gpu_address());
    commands.bind(s::kOutput, output.address);
    // Without the term the attention never reads q G; its slot holds the routed queries then.
    commands.bind(s::kQueryFirstOrder, call.first_order ? scratch.query_first_order_.gpu_address()
                                                        : scratch.routed_queries_.gpu_address());
    if (call.first_order) {
        commands.bind(s::kFirstOrder, scratch.first_order_.gpu_address());
    }
    commands.bind_constant(s::kParams, params);

    // Gather into routing order and take the blocks' means: one thread per 8 columns of a
    // block of q, k or v.
    const std::int64_t columns = width / s::kPrepareColumns;
    const std::uint32_t column_threads =
        std::min<std::uint32_t>(static_cast<std::uint32_t>(columns), s::kPrepareThreads);
    commands.barrier();
    commands.dispatch(call.error_routing ? prepare_variances_ : prepare_,
                      {groups(columns, column_threads), block_count, 3}, {column_threads, 1, 1});
    commands.barrier();
    commands.dispatch(statistics_, {heads, 1, 1}, {s::kStatisticsThreads, 1, 1});
    // The threshold's counts; its scores too, which the selection routes exactly, unless the
    // error scores take their place.
    commands.barrier();
    commands.dispatch(call.error_routing ? threshold_counts_ : threshold_,
                      {groups(blocks, s::kThresholdRows), heads, 1}, {s::kRoutingThreads, 1, 1});
    if (call.error_routing) {
        commands.barrier();
        commands.dispatch(error_scores_, {groups(blocks, s::kScoreBlocks), heads, 1},
                          {s::kScoreThreads, 1, 1});
    }
    commands.barrier();
    commands.dispatch(select_, {block_count, heads, 1}, {s::kRoutingThreads, 1, 1});
    if (call.first_order) {
        commands.barrier();
        commands.dispatch(first_order_matrix_, {s::kHeadDim / s::kMatrixSlab, heads, 1},
                          {s::kMatrixThreads, 1, 1});
        commands.barrier();
        commands.dispatch(first_order_product_, {groups(tokens, s::kProductQueries), heads, 1},
                          {s::kProductThreads, 1, 1});
    }
    commands.barrier();
    commands.dispatch(attention_for(tokens, call.first_order),
                      {groups(tokens, s::kQueryTile), heads, 1}, {s::kAttentionThreads, 1, 1});
}

}  // namespace kinomtl::kernels
