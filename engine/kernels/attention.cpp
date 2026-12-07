#include "engine/kernels/attention.hpp"

#include <cmath>
#include <limits>
#include <span>
#include <string>

#include "engine/kernels/attention.h"
#include "kinomtl/error.hpp"
#include "kinomtl/text/numbers.hpp"

namespace kinomtl::kernels {

namespace {

namespace a = attention;
using runtime::DType;
using runtime::TensorView;

constexpr Require require("dense attention: ");

const char* function_for(int head_dim) {
    return head_dim == 64 ? "dense_attention_64" : "dense_attention_128";
}

// Query rows per threadgroup: four SIMD groups of 8-row fragments, two each at 64 wide.
std::int64_t query_tile(int head_dim) { return a::kSimdGroups * 8 * (head_dim == 64 ? 2 : 1); }

runtime::Pipeline build(runtime::Gpu& gpu, int heads, int head_dim, bool key_tail,
                        a::KeyBiasMode mode, bool query_key_biases = false) {
    const runtime::FunctionConstant constants[] = {
        {a::kHeadsConstant, static_cast<std::uint32_t>(heads)},
        {a::kKeyTailConstant, key_tail ? 1u : 0u},
        {a::kKeyBiasConstant, mode},
    };
    const char* function = query_key_biases
                               ? (head_dim == 64 ? "dense_attention_query_key_biases_64"
                                                 : "dense_attention_query_key_biases_128")
                               : function_for(head_dim);
    return gpu.library("attention").pipeline(function, constants, a::kThreads);
}

void require_rows(const TensorView& view, std::int64_t width, const std::string& what) {
    require(view.dtype == DType::f16 && view.rank == 2 && view.is_dense() && view.dim(1) == width &&
                view.dim(0) > 0 && view.address % 8 == 0,
            what + " must be dense, 8-byte aligned F16 [tokens, " + std::to_string(width) +
                "] with at least one token, not " + view.describe());
}

// A range [first, end) of `tokens` tokens: within them, and possibly empty.
void require_range(std::int64_t first, std::int64_t end, std::int64_t tokens,
                   const std::string& what) {
    require(
        0 <= first && first <= end && end <= tokens,
        what + " must be a range [first, end) with 0 <= first <= end <= " + std::to_string(tokens) +
            ", not [" + std::to_string(first) + ", " + std::to_string(end) + ")");
}

void require_inputs(const TensorView& queries, const TensorView& keys, const TensorView& values,
                    const TensorView& output, std::int64_t width) {
    require_rows(queries, width, "the queries");
    require_rows(keys, width, "the keys");
    require_rows(values, width, "the values");
    require_rows(output, width, "the output");
    require(values.dim(0) == keys.dim(0),
            "the values must have the keys' " + std::to_string(keys.dim(0)) + " tokens");
    require(output.dim(0) == queries.dim(0),
            "the output must have the queries' " + std::to_string(queries.dim(0)) + " tokens");
    // The kernel's element offsets are 32-bit ints.
    require(queries.numel() <= std::numeric_limits<std::int32_t>::max() &&
                keys.numel() <= std::numeric_limits<std::int32_t>::max(),
            "the queries or keys have more elements than 31-bit offsets reach");
}

void require_key_values(const TensorView& view, std::int64_t tokens, const std::string& what) {
    require(view.dtype == DType::f32 && view.rank == 1 && view.is_dense() &&
                view.dim(0) == tokens && view.address % 4 == 0,
            what + " must be dense, 4-byte aligned F32 [" + std::to_string(tokens) +
                "], one for each key, not " + view.describe());
}

void dispatch(runtime::CommandBuffer& commands, const TensorView& queries, const TensorView& keys,
              const TensorView& values, const TensorView& output, const a::Params& params,
              const TensorView* key_values, const runtime::Pipeline& pipeline, int heads,
              int head_dim) {
    commands.barrier();
    commands.bind(a::kQueries, queries.address);
    commands.bind(a::kKeys, keys.address);
    commands.bind(a::kValues, values.address);
    commands.bind(a::kOutput, output.address);
    commands.bind_constant(a::kParams, params);
    if (key_values != nullptr) {
        commands.bind(a::kKeyWeights, key_values->address);
    }
    const std::int64_t tile = query_tile(head_dim);
    commands.dispatch(pipeline,
                      {static_cast<std::uint32_t>((params.query_tokens + tile - 1) / tile),
                       static_cast<std::uint32_t>(heads), 1},
                      {static_cast<std::uint32_t>(a::kThreads), 1, 1});
}

}  // namespace

float DenseAttention::scaled_key_bias(float value, int head_dim) {
    // The kernel scales the scores by 1 / sqrt(D) inside its exponent.
    return static_cast<float>(static_cast<double>(value) *
                              std::sqrt(static_cast<double>(head_dim)));
}

DenseAttention::DenseAttention(runtime::Gpu& gpu, int heads, int head_dim, bool key_bias,
                               bool key_weights, bool query_key_biases)
    : heads_(heads), head_dim_(head_dim) {
    require(heads > 0 && (head_dim == 64 || head_dim == 128),
            "heads must be positive and 64 or 128 wide, not " + std::to_string(heads) + " of " +
                std::to_string(head_dim));
    whole_tiles_ = build(gpu, heads, head_dim, false, a::kNoKeyBias);
    key_tail_ = build(gpu, heads, head_dim, true, a::kNoKeyBias);
    if (key_bias) {
        biased_whole_tiles_ = build(gpu, heads, head_dim, false, a::kRectangleBias);
        biased_key_tail_ = build(gpu, heads, head_dim, true, a::kRectangleBias);
    }
    if (key_weights) {
        weighted_whole_tiles_ = build(gpu, heads, head_dim, false, a::kKeyWeightsBias);
        weighted_key_tail_ = build(gpu, heads, head_dim, true, a::kKeyWeightsBias);
    }
    if (query_key_biases) {
        query_key_biases_whole_tiles_ = build(gpu, heads, head_dim, false, a::kNoKeyBias, true);
        query_key_biases_key_tail_ = build(gpu, heads, head_dim, true, a::kNoKeyBias, true);
        expand_key_biases_ =
            gpu.library("attention").pipeline("dense_attention_expand_key_biases", {}, a::kThreads);
    }
}

void DenseAttention::encode(runtime::CommandBuffer& commands, const TensorView& queries,
                            const TensorView& keys, const TensorView& values,
                            const TensorView& output, const KeyBias* bias,
                            const KeyWeights* weights) const {
    require_inputs(queries, keys, values, output, std::int64_t{heads_} * head_dim_);
    const std::int64_t query_tokens = queries.dim(0), key_tokens = keys.dim(0);
    const bool whole_tiles = key_tokens % a::kKeyTile == 0;
    const runtime::Pipeline* pipeline = whole_tiles ? &whole_tiles_ : &key_tail_;
    // Without a bias or weights, its fields stay 0; only the biased and weighted pipelines read
    // them.
    a::Params params{};
    params.query_tokens = static_cast<std::uint32_t>(query_tokens);
    params.key_tokens = static_cast<std::uint32_t>(key_tokens);
    require(bias == nullptr || weights == nullptr,
            "a call takes a key bias or key weights, not both");
    if (bias != nullptr) {
        require(key_bias(), "a key bias needs an attention built with key bias");
        require_range(bias->query_first, bias->query_end, query_tokens, "the key bias's queries");
        require_range(bias->key_first, bias->key_end, key_tokens, "the key bias's keys");
        // Infinities and NaN fail the comparison too.
        require(std::fabs(bias->value) <= kMaxKeyBias,
                "the key bias must be finite and at most " + text::shortest(kMaxKeyBias) +
                    " in magnitude, not " + text::shortest(bias->value));
        params.bias_query_first = static_cast<std::uint32_t>(bias->query_first);
        params.bias_query_end = static_cast<std::uint32_t>(bias->query_end);
        params.bias_key_first = static_cast<std::uint32_t>(bias->key_first);
        params.bias_key_end = static_cast<std::uint32_t>(bias->key_end);
        params.score_bias = scaled_key_bias(bias->value, head_dim_);
        pipeline = whole_tiles ? &biased_whole_tiles_ : &biased_key_tail_;
    }
    if (weights != nullptr) {
        require(key_weights(), "key weights need an attention built with key weights");
        require_key_values(weights->weights, key_tokens, "the key weights");
        require_range(weights->first, weights->end, key_tokens, "the key weights' keys");
        // An empty range goes as [0, 0), which no key tile meets: a tile that meets the range
        // then holds a weighted key, which the kernel's reads, clamped into the range, need.
        if (weights->first < weights->end) {
            params.bias_key_first = static_cast<std::uint32_t>(weights->first);
            params.bias_key_end = static_cast<std::uint32_t>(weights->end);
        }
        // The kernel multiplies each weight by sqrt(D), rounded once to FP32, to add it to the
        // unscaled scores.
        params.score_bias = static_cast<float>(std::sqrt(static_cast<double>(head_dim_)));
        pipeline = whole_tiles ? &weighted_whole_tiles_ : &weighted_key_tail_;
    }
    dispatch(commands, queries, keys, values, output, params,
             weights != nullptr ? &weights->weights : nullptr, *pipeline, heads_, head_dim_);
}

void DenseAttention::encode(runtime::CommandBuffer& commands, const TensorView& queries,
                            const TensorView& keys, const TensorView& values,
                            const TensorView& output, const QueryKeyBiases& biases) const {
    require_inputs(queries, keys, values, output, std::int64_t{heads_} * head_dim_);
    require(query_key_biases_whole_tiles_.valid(),
            "query key biases need an attention built with query key biases");
    const std::int64_t query_tokens = queries.dim(0), key_tokens = keys.dim(0);
    require_key_values(biases.score_biases, key_tokens, "the key biases");
    require_range(biases.query_first, biases.query_end, query_tokens, "the key biases' queries");
    require_range(biases.key_first, biases.key_end, key_tokens, "the key biases' keys");

    a::Params params{};
    params.query_tokens = static_cast<std::uint32_t>(query_tokens);
    params.key_tokens = static_cast<std::uint32_t>(key_tokens);
    const bool whole_tiles = key_tokens % a::kKeyTile == 0;
    if (biases.query_first == biases.query_end || biases.key_first == biases.key_end) {
        dispatch(commands, queries, keys, values, output, params, nullptr,
                 whole_tiles ? whole_tiles_ : key_tail_, heads_, head_dim_);
        return;
    }
    params.bias_query_first = static_cast<std::uint32_t>(biases.query_first);
    params.bias_query_end = static_cast<std::uint32_t>(biases.query_end);
    params.bias_key_first = static_cast<std::uint32_t>(biases.key_first);
    params.bias_key_end = static_cast<std::uint32_t>(biases.key_end);
    dispatch(commands, queries, keys, values, output, params, &biases.score_biases,
             whole_tiles ? query_key_biases_whole_tiles_ : query_key_biases_key_tail_, heads_,
             head_dim_);
}

void DenseAttention::encode_key_biases(runtime::CommandBuffer& commands, const TensorView& output,
                                       std::span<const a::ScaledKeyBiasRange> ranges) const {
    require(expand_key_biases_.valid(),
            "query key biases need an attention built with query key biases");
    const std::int64_t keys = output.rank == 1 ? output.dim(0) : 0;
    require_key_values(output, keys, "the key biases");
    require(output.address != 0 && keys > 0 && keys <= std::numeric_limits<std::int32_t>::max(),
            "key biases need a GPU buffer for 1 to 2^31 - 1 keys");
    std::uint32_t previous_end = 0;
    const float maximum = scaled_key_bias(kMaxKeyBias, head_dim_);
    for (const a::ScaledKeyBiasRange& range : ranges) {
        require(range.first >= previous_end && range.first < range.end && range.end <= keys,
                "key bias ranges must be ordered, disjoint, and inside the keys");
        require(std::fabs(range.score_bias) <= maximum,
                "key biases must be finite and at most 128 in magnitude before scaling");
        previous_end = range.end;
    }
    require(!ranges.empty(), "key bias expansion needs at least one key range");
    const a::ExpandKeyBiasParams params{static_cast<std::uint32_t>(keys),
                                        static_cast<std::uint32_t>(ranges.size())};
    commands.barrier();
    commands.bind(a::kExpandKeyBiasOutput, output.address);
    commands.bind_array(a::kExpandKeyBiasRanges, ranges);
    commands.bind_constant(a::kExpandKeyBiasParams, params);
    commands.dispatch(expand_key_biases_, {(params.keys + a::kThreads - 1) / a::kThreads, 1, 1},
                      {a::kThreads, 1, 1});
}

}  // namespace kinomtl::kernels
