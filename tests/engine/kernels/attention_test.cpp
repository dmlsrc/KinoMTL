// FP16 dense attention against exact softmax(Q K^T / sqrt(D) + B) V in double, per head, at 128-
// and 64-wide heads, B nothing, a key bias on one rectangle of (query, key) pairs, or key weights,
// a bias per key on the logits of every query: a partial last query tile, a partial last key tile,
// fewer keys than one tile, and hundreds of keys with scores spread widely enough that the running
// maximum moves. Each output lies within 1.125 half-spacings of the exact value plus what FP32
// scores, FP32 sums and the fast exponential can add, and with a bias or weights what their FP32
// rounding adds. Key counts with and without a partial tile take the kernel's two pipelines, its
// two biased ones and its two weighted ones, at both widths. Biases of 3 and -2 cover rectangles
// that cut through query tiles, query fragments and key tiles, and rectangles that hold the key
// tail, which the kernel folds in first at 128 wide and last at 64; biases of the largest magnitude
// cover a few keys and every key. Weights that differ from key to key, negative ones and those of
// the largest magnitude included, cover ranges that cut key tiles and ranges that hold the key
// tail, and a few keys near the start of text cross-attention's 1,024, as a prompt's weighted
// phrase does. The weights lie 4-byte but not 8-byte aligned, with NaN outside their range, which
// the kernel must never read. One weight over a range of keys is the rectangle bias over every
// query and those keys. A zero bias, a bias whose rectangle is empty, weights of 0 and an empty
// weighted range change no bit of the unbiased output, and no call builds a pipeline. Views the
// kernel cannot run are refused, each for its reason: alignment, type, width, rows that do not
// match, no tokens, and offsets past 31 bits; and an attention of heads other than 64 or 128 wide,
// or of none. A bias is refused by an attention built without key bias, and for ranges outside the
// tokens or a value that is not finite or is too large. Weights are refused by an attention built
// without key weights, beside a bias, in a view other than dense, 4-byte aligned F32 [key tokens],
// and for a range outside the keys.
#include "engine/kernels/attention.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/fp16_tolerance.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using kernels::DenseAttention;
using KeyBias = DenseAttention::KeyBias;
using KeyWeights = DenseAttention::KeyWeights;
using QueryKeyBiases = DenseAttention::QueryKeyBiases;
using kernels::attention::ScaledKeyBiasRange;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Storage;
using test::upload;

constexpr float kMaxKeyBias = DenseAttention::kMaxKeyBias;

// Key weights for a case: weight k is pattern[(k - first) % pattern.size()] for each key k in
// [first, end), and NaN outside the range, where the kernel must read nothing.
struct Weights {
    std::int64_t first = 0;
    std::int64_t end = 0;
    std::vector<float> pattern;

    float at(std::int64_t key) const {
        return key >= first && key < end
                   ? pattern[static_cast<std::size_t>(key - first) % pattern.size()]
                   : std::numeric_limits<float>::quiet_NaN();
    }
};

struct Case {
    const char* name;
    int heads;
    int head_dim;
    std::int64_t query_tokens;
    std::int64_t key_tokens;
    float stddev;  // of queries and keys; values are N(0, 1)
    std::uint64_t seed;
    std::optional<KeyBias> bias = std::nullopt;     // added by an attention built with key bias
    std::optional<Weights> weights = std::nullopt;  // added by one built with key weights
    std::span<const KeyBias> query_key_biases = {};
};

// `weights` for `keys` keys in a new buffer, one float in, so that they are 4-byte but not 8-byte
// aligned: NaN before them and outside their range.
Buffer upload_weights(runtime::Gpu& gpu, const Weights& weights, std::int64_t keys) {
    std::vector<float> values(static_cast<std::size_t>(keys) + 1,
                              std::numeric_limits<float>::quiet_NaN());
    for (std::int64_t key = 0; key < keys; ++key) {
        values[static_cast<std::size_t>(key) + 1] = weights.at(key);
    }
    return upload(gpu, values, "attention weights");
}

// The KeyWeights of `weights` as upload_weights placed them in `buffer`.
KeyWeights key_weights(const Buffer& buffer [[clang::lifetimebound]], const Weights& weights,
                       std::int64_t keys) {
    return {runtime::view(buffer, DType::f32, {keys}, sizeof(float)), weights.first, weights.end};
}

// A case's seeded queries, keys and values, on the CPU and on the GPU, and its weights on the GPU.
struct Inputs {
    std::int64_t width;
    std::vector<_Float16> q, k, v;
    Buffer q_buffer, k_buffer, v_buffer;
    Buffer weights_buffer;  // empty when the case has no weights

    Inputs(runtime::Gpu& gpu, const Case& c)
        : width(std::int64_t{c.heads} * c.head_dim),
          q(test::normal_f16(static_cast<std::size_t>(c.query_tokens * width), 0.0f, c.stddev,
                             c.seed)),
          k(test::normal_f16(static_cast<std::size_t>(c.key_tokens * width), 0.0f, c.stddev,
                             c.seed + 1)),
          v(test::normal_f16(static_cast<std::size_t>(c.key_tokens * width), 0.0f, 1.0f,
                             c.seed + 2)),
          q_buffer(upload(gpu, q, "attention q")),
          k_buffer(upload(gpu, k, "attention k")),
          v_buffer(upload(gpu, v, "attention v")),
          weights_buffer(c.weights ? upload_weights(gpu, *c.weights, c.key_tokens) : Buffer()) {}
};

// `attention`'s output for `c`'s inputs, with `bias` or `weights` when given: one call, waited
// for, into an output of NaNs, so that an element it leaves unwritten shows.
std::vector<_Float16> attend(runtime::Gpu& gpu, const DenseAttention& attention, const Case& c,
                             const Inputs& in, const KeyBias* bias,
                             const KeyWeights* weights = nullptr,
                             const QueryKeyBiases* biases = nullptr,
                             std::span<const ScaledKeyBiasRange> ranges = {}) {
    const Buffer out_buffer =
        test::nan_buffer(gpu, static_cast<std::size_t>(c.query_tokens * in.width), "attention out");
    runtime::CommandBuffer commands = gpu.begin(std::string("attention test: ") + c.name);
    const auto q = runtime::view(in.q_buffer, DType::f16, {c.query_tokens, in.width});
    const auto k = runtime::view(in.k_buffer, DType::f16, {c.key_tokens, in.width});
    const auto v = runtime::view(in.v_buffer, DType::f16, {c.key_tokens, in.width});
    const auto out = runtime::view(out_buffer, DType::f16, {c.query_tokens, in.width});
    if (biases != nullptr) {
        attention.encode_key_biases(commands, biases->score_biases, ranges);
        attention.encode(commands, q, k, v, out, *biases);
    } else {
        attention.encode(commands, q, k, v, out, bias, weights);
    }
    gpu.wait(gpu.commit(commands));
    return test::snapshot<_Float16>(out_buffer);
}

// Whether `bias` covers the pair of query `t` and key `j`.
bool covers(const KeyBias& bias, std::int64_t t, std::int64_t j) {
    return t >= bias.query_first && t < bias.query_end && j >= bias.key_first && j < bias.key_end;
}

// The logit bias of `c` on the pair of query `t` and key `j`: its rectangle's value where that
// covers the pair, and key j's weight where its weights' range holds the key.
double pair_bias(const Case& c, std::int64_t t, std::int64_t j) {
    double bias = 0.0;
    if (c.bias && covers(*c.bias, t, j)) {
        bias += static_cast<double>(c.bias->value);
    }
    if (c.weights && j >= c.weights->first && j < c.weights->end) {
        bias += static_cast<double>(c.weights->at(j));
    }
    for (const KeyBias& rectangle : c.query_key_biases) {
        if (covers(rectangle, t, j)) {
            bias += static_cast<double>(rectangle.value);
        }
    }
    return bias;
}

// The exact result of `c`'s attention, with its bias and weights, and each element's bound.
struct Exact {
    std::vector<double> values;
    std::vector<double> bounds;
};

Exact exact_result(const Case& c, const Inputs& in) {
    const std::int64_t width = in.width;
    const auto outputs = static_cast<std::size_t>(c.query_tokens * width);
    Exact exact{std::vector<double>(outputs), std::vector<double>(outputs)};
    const double scale = 1.0 / std::sqrt(static_cast<double>(c.head_dim));
    std::vector<double> scores(static_cast<std::size_t>(c.key_tokens));
    for (int h = 0; h < c.heads; ++h) {
        for (std::int64_t t = 0; t < c.query_tokens; ++t) {
            double largest = -std::numeric_limits<double>::infinity();
            double score_error = 0.0;
            for (std::int64_t j = 0; j < c.key_tokens; ++j) {
                double dot = 0.0, terms = 0.0;
                for (int d = 0; d < c.head_dim; ++d) {
                    const std::int64_t column = h * c.head_dim + d;
                    const double product =
                        static_cast<double>(in.q[static_cast<std::size_t>(t * width + column)]) *
                        static_cast<double>(in.k[static_cast<std::size_t>(j * width + column)]);
                    dot += product;
                    terms += std::fabs(product);
                }
                // A biased logit gains the bias. The kernel adds it to the FP32 score in the
                // score's units, the bias times sqrt(D) rounded to FP32 (a weight times sqrt(D)
                // rounded to FP32, rounded again), and rounds the sum: each rounding moves the
                // logit by at most |bias| 2^-24 beyond the score's own error, doubled here.
                const double bias = pair_bias(c, t, j);
                scores[static_cast<std::size_t>(j)] = dot * scale + bias;
                largest = std::max(largest, scores[static_cast<std::size_t>(j)]);
                score_error =
                    std::max(score_error, test::attention_score_error(terms, c.head_dim, scale) +
                                              4.0 * std::fabs(bias) * 0x1p-24);
            }
            double total = 0.0;
            for (double& score : scores) {
                score = std::exp(score - largest);
                total += score;
            }
            for (int d = 0; d < c.head_dim; ++d) {
                double value = 0.0, magnitude = 0.0;
                for (std::int64_t j = 0; j < c.key_tokens; ++j) {
                    const double weight = scores[static_cast<std::size_t>(j)] / total;
                    const double element = static_cast<double>(
                        in.v[static_cast<std::size_t>(j * width + h * c.head_dim + d)]);
                    value += weight * element;
                    magnitude += weight * std::fabs(element);
                }
                const auto index = static_cast<std::size_t>(t * width + h * c.head_dim + d);
                exact.values[index] = value;
                exact.bounds[index] =
                    test::attention_bound(value, magnitude, score_error, c.key_tokens);
            }
        }
    }
    return exact;
}

// Expects every element of `out` finite and within its bound of the exact value, printing the
// worst error.
void expect_within(const std::string& name, const std::vector<_Float16>& out, const Exact& exact) {
    double worst = 0.0;
    std::size_t worst_index = 0;
    bool finite = true;
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double value = static_cast<double>(out[i]);
        finite = finite && std::isfinite(value);
        const double ratio = std::fabs(value - exact.values[i]) / exact.bounds[i];
        if (!(ratio <= worst)) {
            worst = ratio;
            worst_index = i;
        }
    }
    std::print("{}: worst error {:.3f} of the bound (element {:d})\n", name, worst, worst_index);
    KINOMTL_EXPECT(finite, name + ": an output is not finite");
    const double worst_value = static_cast<double>(out[worst_index]);
    KINOMTL_EXPECT(worst <= 1.0, name + ": element " + std::to_string(worst_index) + " is " +
                                     std::to_string(worst_value) + ", exact " +
                                     std::to_string(exact.values[worst_index]));
}

void check(runtime::Gpu& gpu, const Case& c) {
    const Inputs in(gpu, c);
    const Exact exact = exact_result(c, in);

    // The attention builds every pipeline it runs when it is made, so its call builds none.
    const DenseAttention attention(gpu, c.heads, c.head_dim, c.bias.has_value(),
                                   c.weights.has_value());
    const std::uint64_t built = runtime::pipeline_builds("attention");
    std::optional<KeyWeights> weights;
    if (c.weights) {
        weights = key_weights(in.weights_buffer, *c.weights, c.key_tokens);
    }
    const std::vector<_Float16> out =
        attend(gpu, attention, c, in, c.bias ? &*c.bias : nullptr, weights ? &*weights : nullptr);
    KINOMTL_EXPECT(runtime::pipeline_builds("attention") == built,
                   std::string(c.name) + ": the call builds no pipeline");
    expect_within(c.name, out, exact);
}

bool same_bits(std::span<const _Float16> a, std::span<const _Float16> b) {
    return std::ranges::equal(a, b, [](_Float16 x, _Float16 y) {
        return std::bit_cast<std::uint16_t>(x) == std::bit_cast<std::uint16_t>(y);
    });
}

// Distinct boosts on two ranges with a gap between them. The query range starts and stops
// within SIMD groups, the second key range reaches the end of the keys, and both widths run
// with whole and partial key tiles. The GPU expansion and attention share a command buffer.
void check_query_key_biases(runtime::Gpu& gpu) {
    for (const int dim : {64, 128}) {
        for (const std::uint32_t keys : {37u, 48u}) {
            const std::int64_t queries = dim == 64 ? 130 : 70;
            const std::int64_t first_query = dim == 64 ? 50 : 13;
            const std::int64_t end_query = queries - 3;
            constexpr float first_boost = 3.3f, second_boost = -2.25f;
            const KeyBias rectangles[] = {{first_query, end_query, 5, 12, first_boost},
                                          {first_query, end_query, 27, keys, second_boost}};
            const std::string name = std::to_string(dim) + " wide, two key biases over " +
                                     std::to_string(keys) + " keys";
            const Case c{.name = name.c_str(),
                         .heads = 2,
                         .head_dim = dim,
                         .query_tokens = queries,
                         .key_tokens = keys,
                         .stddev = 1.0f,
                         .seed = 97,
                         .query_key_biases = rectangles};
            const Inputs in(gpu, c);
            const DenseAttention attention(gpu, c.heads, c.head_dim, false, false, true);
            const auto built = runtime::pipeline_builds("attention");
            const Buffer biases_buffer = gpu.new_buffer(
                (static_cast<std::size_t>(keys) + 1) * sizeof(float), Storage::gpu_only,
                Residency::activations, "attention test pre-scaled biases");
            const QueryKeyBiases biases{
                .score_biases = runtime::view(biases_buffer, DType::f32, {keys}, sizeof(float)),
                .query_first = first_query,
                .query_end = end_query,
                .key_first = 5,
                .key_end = keys};
            const auto scale = [&](float value) {
                return static_cast<float>(static_cast<double>(value) *
                                          std::sqrt(static_cast<double>(dim)));
            };
            KINOMTL_EXPECT(DenseAttention::scaled_key_bias(first_boost, dim) == scale(first_boost),
                           name + ": the CPU scales in double and rounds once");
            const ScaledKeyBiasRange ranges[] = {{5, 12, scale(first_boost)},
                                                 {27, keys, scale(second_boost)}};
            const std::vector<_Float16> unbiased = attend(gpu, attention, c, in, nullptr);
            const std::vector<_Float16> out =
                attend(gpu, attention, c, in, nullptr, nullptr, &biases, ranges);
            expect_within(name, out, exact_result(c, in));
            const auto before = [&](const auto& values) {
                return std::span(values).first(static_cast<std::size_t>(first_query * in.width));
            };
            const auto after = [&](const auto& values) {
                return std::span(values).subspan(static_cast<std::size_t>(end_query * in.width));
            };
            KINOMTL_EXPECT(
                same_bits(before(unbiased), before(out)) && same_bits(after(unbiased), after(out)),
                name + ": queries outside the range are bit-for-bit unbiased");
            const ScaledKeyBiasRange zero[] = {{5, keys, 0.0f}};
            KINOMTL_EXPECT(
                same_bits(unbiased, attend(gpu, attention, c, in, nullptr, nullptr, &biases, zero)),
                name + ": zero boosts leave every output bit unchanged");
            KINOMTL_EXPECT(runtime::pipeline_builds("attention") == built,
                           name + ": the calls build no pipeline");
        }
    }
}

// A bias of 0 over every pair, biases of 3 whose query or key range is empty, weights of 0 and -0
// on every key, and weights of 3 over empty ranges, leave every output bit as the unbiased
// pipelines' at both widths, with and without a key tail. The empty ranges sit inside a SIMD
// group's rows and inside a key tile, where the kernel tests each row and each key, and at the
// first and the last key.
void check_biases_that_change_nothing(runtime::Gpu& gpu) {
    for (const Case& c : {Case{"128 wide, a key tail", 2, 128, 70, 37, 1.0f, 91},
                          Case{"64 wide, whole key tiles", 2, 64, 130, 48, 1.0f, 92}}) {
        const Inputs in(gpu, c);
        const DenseAttention attention(gpu, c.heads, c.head_dim, true, true);
        const std::vector<_Float16> unbiased = attend(gpu, attention, c, in, nullptr);
        KINOMTL_EXPECT(
            std::ranges::all_of(unbiased, [](_Float16 x) { return std::isfinite(double{x}); }),
            std::string(c.name) + ": the unbiased output is finite");
        const std::pair<KeyBias, const char*> biases[] = {
            {{0, c.query_tokens, 0, c.key_tokens, 0.0f}, "a bias of 0 over every pair"},
            {{43, 43, 0, c.key_tokens, 3.0f}, "a bias of 3 on no query"},
            {{0, c.query_tokens, 21, 21, 3.0f}, "a bias of 3 on no key"},
        };
        for (const auto& [bias, what] : biases) {
            KINOMTL_EXPECT(
                same_bits(attend(gpu, attention, c, in, &bias), unbiased),
                std::string(c.name) + ": " + what + " leaves every output bit as without a bias");
        }
        const std::pair<Weights, const char*> weightings[] = {
            {{0, c.key_tokens, {0.0f, -0.0f}}, "weights of 0 and -0 on every key"},
            {{21, 21, {3.0f}}, "weights of 3 on no key, inside a key tile"},
            {{0, 0, {3.0f}}, "weights of 3 on no key, at the first"},
            {{c.key_tokens, c.key_tokens, {3.0f}}, "weights of 3 on no key, past the last"},
        };
        for (const auto& [weights, what] : weightings) {
            const Buffer buffer = upload_weights(gpu, weights, c.key_tokens);
            const KeyWeights view = key_weights(buffer, weights, c.key_tokens);
            KINOMTL_EXPECT(
                same_bits(attend(gpu, attention, c, in, nullptr, &view), unbiased),
                std::string(c.name) + ": " + what + " leave every output bit as without weights");
        }
    }
}

// One weight over a range of keys is the rectangle bias of that value over every query and those
// keys: at both widths, over a range that cuts a key tile and holds the key tail and over one that
// cuts the first and last of three whole tiles, the weighted call meets each element's bound of
// the rectangle's exact result, as the rectangle's own call does. Prints how many elements differ
// between the two calls.
void check_weights_as_rectangle(runtime::Gpu& gpu) {
    for (const Case& c : {Case{"128 wide, a weight of 2.5 on keys 9 to 36", 2, 128, 70, 37, 1.0f,
                               93, KeyBias{0, 70, 9, 37, 2.5f}},
                          Case{"64 wide, a weight of -1.5 on keys 5 to 39", 2, 64, 130, 48, 1.0f,
                               94, KeyBias{0, 130, 5, 40, -1.5f}}}) {
        const Inputs in(gpu, c);
        const Exact exact = exact_result(c, in);
        const DenseAttention attention(gpu, c.heads, c.head_dim, true, true);
        const Weights weights{c.bias->key_first, c.bias->key_end, {c.bias->value}};
        const Buffer buffer = upload_weights(gpu, weights, c.key_tokens);
        const KeyWeights view = key_weights(buffer, weights, c.key_tokens);
        const std::vector<_Float16> rectangle = attend(gpu, attention, c, in, &*c.bias);
        const std::vector<_Float16> weighted = attend(gpu, attention, c, in, nullptr, &view);
        expect_within(std::string(c.name) + ", as the rectangle over every query", rectangle,
                      exact);
        expect_within(std::string(c.name) + ", as key weights", weighted, exact);
        std::size_t differing = 0;
        for (std::size_t i = 0; i < weighted.size(); ++i) {
            differing += std::bit_cast<std::uint16_t>(weighted[i]) !=
                                 std::bit_cast<std::uint16_t>(rectangle[i])
                             ? 1
                             : 0;
        }
        std::print("{}: {:d} of {:d} elements differ from the rectangle's\n", c.name, differing,
                   weighted.size());
    }
}

void check_refusals(runtime::Gpu& gpu) {
    const DenseAttention attention(gpu, 2, 64);
    Buffer storage = gpu.new_buffer(4096, Storage::gpu_only, Residency::activations,
                                    "attention refusal storage");
    const std::array<std::size_t, 4> offsets{8, 520, 1032, 1544};
    const std::array names{"queries", "keys", "values", "output"};
    std::array<runtime::TensorView, 4> valid;
    for (std::size_t i = 0; i < valid.size(); ++i) {
        valid[i] = runtime::view(storage, DType::f16, {1, 128}, offsets[i]);
    }
    // Why `views` are refused, or nothing when they are admitted. No submission, even if a
    // missing check admits a malformed view.
    const auto refusal = [&](const auto& views) -> std::string {
        runtime::CommandBuffer commands = gpu.begin("attention refusal");
        try {
            attention.encode(commands, views[0], views[1], views[2], views[3]);
        } catch (const Error& error) {
            return error.what();
        }
        return {};
    };
    const auto refused = [&](const auto& views) { return !refusal(views).empty(); };
    KINOMTL_EXPECT(!refused(valid), "eight-byte aligned attention views are admitted");
    for (std::size_t i = 0; i < valid.size(); ++i) {
        auto bad = valid;
        bad[i] = runtime::view(storage, DType::f16, {1, 128}, offsets[i] + 4);
        KINOMTL_EXPECT(refused(bad), std::string(names[i]) + " need half4 alignment");
    }
    // Attention's own refusals, each for its reason: a type, a width, rows that do not match the
    // others', no tokens, and more elements than its 31-bit offsets reach. Only metadata is large.
    const auto with = [&](std::size_t at, const runtime::TensorView& view) {
        auto views = valid;
        views[at] = view;
        return views;
    };
    const auto rows = [&](std::size_t at, std::int64_t count, std::int64_t width = 128,
                          DType dtype = DType::f16) {
        return runtime::TensorView::dense(dtype, std::array<std::int64_t, 2>{count, width},
                                          storage.gpu_address() + offsets[at], {});
    };
    KINOMTL_EXPECT(refusal(with(0, rows(0, 1, 128, DType::f32)))
                       .contains("the queries must be dense, 8-byte aligned F16"),
                   "F32 queries are refused");
    KINOMTL_EXPECT(refusal(with(1, rows(1, 1, 64))).contains("F16 [tokens, 128]"),
                   "keys narrower than two heads of 64 are refused");
    KINOMTL_EXPECT(refusal(with(2, rows(2, 2))).contains("the values must have the keys' 1 tokens"),
                   "values with other than the keys' tokens are refused");
    KINOMTL_EXPECT(
        refusal(with(3, rows(3, 2))).contains("the output must have the queries' 1 tokens"),
        "an output with other than the queries' tokens is refused");
    KINOMTL_EXPECT(refusal(with(0, rows(0, 0))).contains("with at least one token"),
                   "no queries are refused");
    constexpr std::int64_t past = (std::int64_t{1} << 31) / 128 + 1;
    auto large = with(0, rows(0, past));
    large[3] = rows(3, past);
    KINOMTL_EXPECT(refusal(large).contains("31-bit offsets"),
                   "queries past 31-bit element offsets are refused");
    // The kernel's two head widths, and at least one head: others are refused when the
    // attention is made, before any pipeline is built.
    for (const auto& [heads, width] : {std::pair{2, 96}, std::pair{0, 64}}) {
        std::string message;
        try {
            const DenseAttention unsupported(gpu, heads, width);
        } catch (const Error& error) {
            message = error.what();
        }
        KINOMTL_EXPECT(message.contains("heads must be positive and 64 or 128 wide, not " +
                                        std::to_string(heads) + " of " + std::to_string(width)),
                       std::to_string(heads) + " heads of " + std::to_string(width) +
                           " are refused: " + message);
    }

    // A key bias needs an attention built with key bias, ranges [first, end) within the one query
    // and the one key, empty ones included, and a finite value at most kMaxKeyBias in magnitude.
    const DenseAttention biased(gpu, 2, 64, true);
    KINOMTL_EXPECT(!attention.key_bias() && biased.key_bias(),
                   "an attention takes a key bias only when built with key bias");
    const auto bias_refusal = [&](const DenseAttention& to, const KeyBias& bias) -> std::string {
        runtime::CommandBuffer commands = gpu.begin("attention bias refusal");
        try {
            to.encode(commands, valid[0], valid[1], valid[2], valid[3], &bias);
        } catch (const Error& error) {
            return error.what();
        }
        return {};
    };
    KINOMTL_EXPECT(bias_refusal(attention, {0, 1, 0, 1, 3.0f})
                       .contains("a key bias needs an attention built with key bias"),
                   "an attention built without key bias refuses a bias");
    const KeyBias admitted[] = {
        {0, 1, 0, 1, 3.0f},        {0, 0, 1, 1, 3.0f},         {1, 1, 0, 1, 0.0f},
        {0, 1, 0, 1, kMaxKeyBias}, {0, 1, 0, 1, -kMaxKeyBias},
    };
    for (const KeyBias& bias : admitted) {
        KINOMTL_EXPECT(bias_refusal(biased, bias).empty(),
                       "a bias with ranges within the tokens and a value of at most " +
                           std::to_string(kMaxKeyBias) +
                           " in magnitude is admitted: " + bias_refusal(biased, bias));
    }
    for (const auto& [first, end] :
         {std::pair<std::int64_t, std::int64_t>{-1, 1}, {1, 0}, {0, 2}}) {
        const std::string range = "[" + std::to_string(first) + ", " + std::to_string(end) + ")";
        KINOMTL_EXPECT(bias_refusal(biased, {first, end, 0, 1, 3.0f})
                           .contains("the key bias's queries must be a range [first, end) with 0 "
                                     "<= first <= end <= 1, not " +
                                     range),
                       "a bias's query range " + range + " is refused");
        KINOMTL_EXPECT(bias_refusal(biased, {0, 1, first, end, 3.0f})
                           .contains("the key bias's keys must be a range [first, end) with 0 <= "
                                     "first <= end <= 1, not " +
                                     range),
                       "a bias's key range " + range + " is refused");
    }
    const float infinity = std::numeric_limits<float>::infinity();
    for (const float value :
         {infinity, -infinity, std::numeric_limits<float>::quiet_NaN(),
          std::nextafter(kMaxKeyBias, infinity), -std::nextafter(kMaxKeyBias, infinity)}) {
        const std::string message = bias_refusal(biased, {0, 1, 0, 1, value});
        KINOMTL_EXPECT(message.contains("the key bias must be finite and at most 128 in magnitude"),
                       "a bias of " + std::to_string(value) + " is refused: " + message);
    }

    // Key weights need an attention built with key weights, no bias beside them, a dense F32 view
    // of one weight a key, 4-byte aligned, and a range [first, end) within the keys, empty ones
    // included.
    const DenseAttention weighted(gpu, 2, 64, false, true);
    const DenseAttention both(gpu, 2, 64, true, true);
    KINOMTL_EXPECT(!attention.key_weights() && !biased.key_weights() && weighted.key_weights() &&
                       !weighted.key_bias() && both.key_weights() && both.key_bias(),
                   "an attention takes key weights only when built with key weights");
    // Why `weights`, with `bias` beside them when given, are refused to `views` of one query and
    // `keys` keys, or nothing when they are admitted.
    const auto weights_refusal = [&](const DenseAttention& to, const KeyWeights& weights,
                                     const KeyBias* bias = nullptr,
                                     const std::array<runtime::TensorView, 4>* views = nullptr) {
        const std::array<runtime::TensorView, 4>& call = views != nullptr ? *views : valid;
        runtime::CommandBuffer commands = gpu.begin("attention weights refusal");
        try {
            to.encode(commands, call[0], call[1], call[2], call[3], bias, &weights);
        } catch (const Error& error) {
            return std::string(error.what());
        }
        return std::string();
    };
    const auto weights_at = [&](std::size_t offset, std::initializer_list<std::int64_t> shape,
                                DType dtype = DType::f32) {
        return runtime::view(storage, dtype, shape, offset);
    };
    const KeyWeights admitted_weights[] = {
        {weights_at(2048, {1}), 0, 1},
        {weights_at(2052, {1}), 0, 1},
        {weights_at(2048, {1}), 0, 0},
        {weights_at(2048, {1}), 1, 1},
    };
    for (const KeyWeights& weights : admitted_weights) {
        const std::string message = weights_refusal(weighted, weights);
        KINOMTL_EXPECT(message.empty(),
                       "4-byte aligned F32 weights of the one key with a range within it are "
                       "admitted: " +
                           message);
    }
    KINOMTL_EXPECT(weights_refusal(attention, {weights_at(2048, {1}), 0, 1})
                       .contains("key weights need an attention built with key weights"),
                   "an attention built without key weights refuses them");
    KINOMTL_EXPECT(weights_refusal(biased, {weights_at(2048, {1}), 0, 1})
                       .contains("key weights need an attention built with key weights"),
                   "an attention built with key bias alone refuses key weights");
    const KeyBias bias{0, 1, 0, 1, 3.0f};
    KINOMTL_EXPECT(weights_refusal(both, {weights_at(2048, {1}), 0, 1}, &bias)
                       .contains("a call takes a key bias or key weights, not both"),
                   "a key bias and key weights together are refused");
    const std::string not_one_a_key =
        "the key weights must be dense, 4-byte aligned F32 [1], one "
        "for each key, not ";
    const std::pair<runtime::TensorView, std::string> not_weights[] = {
        {weights_at(2048, {1}, DType::f16), "F16 [1]"},
        {weights_at(2048, {2}), "F32 [2]"},
        {weights_at(2048, {1, 1}), "F32 [1, 1]"},
        {weights_at(2050, {1}), "F32 [1]"},
    };
    for (const auto& [view, shown] : not_weights) {
        const std::string message = weights_refusal(weighted, {view, 0, 1});
        KINOMTL_EXPECT(message.contains(not_one_a_key + shown),
                       shown + " weights at byte " + std::to_string(view.address % 8) +
                           " of 8 are refused for one key: " + message);
    }
    // A view of every other float holds two weights, but not densely: two keys refuse it.
    std::array<runtime::TensorView, 4> two_keys = valid;
    two_keys[1] = runtime::view(storage, DType::f16, {2, 128}, offsets[1]);
    two_keys[2] = runtime::view(storage, DType::f16, {2, 128}, offsets[2]);
    runtime::TensorView strided = weights_at(2048, {2});
    strided.strides[0] = 2;
    KINOMTL_EXPECT(
        weights_refusal(weighted, {weights_at(2048, {2}), 0, 2}, nullptr, &two_keys).empty(),
        "dense weights of two keys are admitted");
    KINOMTL_EXPECT(weights_refusal(weighted, {strided, 0, 2}, nullptr, &two_keys)
                       .contains("the key weights must be dense, 4-byte aligned F32 [2], one for "
                                 "each key, not F32 [2]"),
                   "weights of two keys, every other float, are refused");
    for (const auto& [first, end] :
         {std::pair<std::int64_t, std::int64_t>{-1, 1}, {1, 0}, {0, 2}}) {
        const std::string range = "[" + std::to_string(first) + ", " + std::to_string(end) + ")";
        KINOMTL_EXPECT(weights_refusal(weighted, {weights_at(2048, {1}), first, end})
                           .contains("the key weights' keys must be a range [first, end) with 0 "
                                     "<= first <= end <= 1, not " +
                                     range),
                       "a weights range " + range + " is refused");
    }
}

}  // namespace

int main() {
    return kinomtl::test::run("attention", [] {
        runtime::Gpu gpu;
        // 32-query tiles: the last of three holds 6 queries; 37 keys leave a tail of 5.
        check(gpu, {"128 wide, partial query and key tiles", 3, 128, 70, 37, 1.0f, 71});
        // 64-query tiles, the last holding 2; 48 keys are three whole tiles.
        check(gpu, {"64 wide, whole key tiles", 2, 64, 130, 48, 1.0f, 72});
        // Fewer keys than one tile: the tail is the only tile.
        check(gpu, {"128 wide, fewer keys than a tile", 2, 128, 33, 9, 1.0f, 73});
        // 64 keys are four whole tiles.
        check(gpu, {"128 wide, whole key tiles", 2, 128, 50, 64, 1.0f, 75});
        // Hundreds of keys whose scores spread widely, so rows rescale as their maxima move.
        check(gpu, {"64 wide, 700 keys, wide scores", 2, 64, 40, 700, 2.0f, 74});
        // At 128 wide the key tail is folded in before the whole tiles: 700 keys leave a tail of
        // 12, whose weights the later tiles' larger maxima rescale.
        check(gpu, {"128 wide, 700 keys, wide scores", 2, 128, 40, 700, 2.0f, 76});

        // Queries 13 to 44 start inside SIMD group 1's fragment of the first 32-query tile and end
        // inside SIMD group 1's of the second; keys 9 to 29 cut both whole 16-key tiles, and the
        // tail of 5 keys is unbiased.
        check(gpu, {"128 wide, bias 3 cutting query and key tiles", 3, 128, 70, 37, 1.0f, 77,
                    KeyBias{13, 45, 9, 30, 3.0f}});
        // Queries 50 to 128 start inside SIMD group 3's first fragment of the first 64-query
        // tile and end after the first of the last tile's two queries; keys 5 to 39 cut the first
        // and last of three whole tiles.
        check(gpu, {"64 wide, bias -2 cutting query and key tiles", 2, 64, 130, 48, 1.0f, 78,
                    KeyBias{50, 129, 5, 40, -2.0f}});
        // Keys 650 to 699 cut tile 40 and hold two whole tiles and the tail of 12, which the
        // kernel folds in first at 128 wide.
        check(gpu, {"128 wide, bias 3 over the key tail, wide scores", 2, 128, 40, 700, 2.0f, 79,
                    KeyBias{3, 37, 650, 700, 3.0f}});
        // Keys 680 to 699 cut tile 42 and hold the tail, which the kernel folds in last at 64
        // wide, so the biased rows' maxima move at the last tile.
        check(gpu, {"64 wide, bias 3 over the key tail, wide scores", 2, 64, 70, 700, 2.0f, 80,
                    KeyBias{10, 70, 680, 700, 3.0f}});
        // The tail is the only tile.
        check(gpu, {"128 wide, bias -2 on fewer keys than a tile", 2, 128, 33, 9, 1.0f, 81,
                    KeyBias{0, 33, 2, 7, -2.0f}});
        // The largest bias on three keys, whose weights then take nearly all; and the most
        // negative one on every key of every query, which leaves softmax's result as it was,
        // within its rounding.
        check(gpu, {"64 wide, the largest bias on three keys", 2, 64, 50, 37, 1.0f, 82,
                    KeyBias{0, 25, 20, 23, kMaxKeyBias}});
        check(gpu, {"128 wide, the most negative bias on every key", 2, 128, 40, 48, 1.0f, 83,
                    KeyBias{0, 40, 0, 48, -kMaxKeyBias}});

        // Weights that differ from key to key, a cycle of seven, so that no two of a thread's
        // columns, and no column and its neighbor, share one. Keys 9 to 29 cut both whole 16-key
        // tiles at 128 wide, and the tail of 5 keys is unweighted.
        const std::vector<float> mixed{3.0f, -2.0f, 1.5f, -0.75f, 2.25f, -1.25f, 0.5f};
        check(gpu, {"128 wide, weights cutting key tiles", 3, 128, 70, 37, 1.0f, 84, std::nullopt,
                    Weights{9, 30, mixed}});
        // Keys 5 to 39 cut the first and last of three whole tiles at 64 wide.
        check(gpu, {"64 wide, weights cutting key tiles", 2, 64, 130, 48, 1.0f, 85, std::nullopt,
                    Weights{5, 40, mixed}});
        // Keys 650 to 699 cut tile 40 and hold two whole tiles and the tail of 12, which the
        // kernel folds in first at 128 wide.
        check(gpu, {"128 wide, weights over the key tail, wide scores", 2, 128, 40, 700, 2.0f, 86,
                    std::nullopt, Weights{650, 700, mixed}});
        // Keys 680 to 699 cut tile 42 and hold the tail, which the kernel folds in last at 64
        // wide.
        check(gpu, {"64 wide, weights over the key tail, wide scores", 2, 64, 70, 700, 2.0f, 87,
                    std::nullopt, Weights{680, 700, mixed}});
        // The tail is the only tile.
        check(gpu, {"128 wide, weights on fewer keys than a tile", 2, 128, 33, 9, 1.0f, 88,
                    std::nullopt, Weights{2, 7, mixed}});
        // Weights of the largest magnitude: every other key from 17 to 29 takes one of the three
        // largest, which share nearly all the weight by their differences, and the keys between
        // them the most negative, none.
        check(gpu,
              {"64 wide, weights of the largest magnitude", 2, 64, 50, 37, 1.0f, 89, std::nullopt,
               Weights{17,
                       31,
                       {kMaxKeyBias, -kMaxKeyBias, kMaxKeyBias - 1.0f, -kMaxKeyBias,
                        kMaxKeyBias - 2.5f, -kMaxKeyBias}}});
        // The most negative weight on every other key, which takes those keys out of the softmax.
        check(gpu, {"128 wide, the most negative weight on every other key", 2, 128, 40, 48, 1.0f,
                    90, std::nullopt, Weights{0, 48, {-kMaxKeyBias, 0.0f}}});
        // Text cross-attention's 1,024 keys with weights on a few near the start, as a prompt's
        // weighted phrase: 126 queries of 64-wide heads, as the audio's, and 70 of 128-wide heads,
        // a slice of the video's 4,368.
        check(gpu, {"64 wide, 1024 keys, weights on keys 3 to 8", 2, 64, 126, 1024, 1.5f, 95,
                    std::nullopt, Weights{3, 9, {3.0f, -2.0f, 1.5f}}});
        check(gpu, {"128 wide, 1024 keys, weights on keys 5 to 7", 2, 128, 70, 1024, 1.5f, 96,
                    std::nullopt, Weights{5, 8, {2.5f, -3.0f, 4.0f}}});
        check_biases_that_change_nothing(gpu);
        check_weights_as_rectangle(gpu);
        check_query_key_biases(gpu);
        check_refusals(gpu);
    });
}
