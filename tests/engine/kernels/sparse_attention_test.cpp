// Routed sparse attention against references in double, on 2 heads of 128. The Morton order
// against 3-D Morton codes sorted on the CPU, on grids whose sides are and are not powers of two,
// with tokens after the grid. The preparation's routing-order copies and block means. The
// threshold routing against one in double from the kernels' own block means, at taus that route
// every block, some, and only each block's own and both neighbors; the selection's ties and rows
// of many words. The attention on its own routing against its exact routed blocks plus every other
// block's length-weighted mean key and mean value, with a partial last block and a partial last
// query tile; and, routing every block, against dense attention. Calls the kernels cannot run are
// refused, each for its reason.
#include "engine/kernels/sparse_attention.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <print>
#include <random>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "engine/kernels/sparse_attention.h"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/parallel.hpp"

namespace {

using namespace kinomtl;
using kernels::SparseAttention;
using kernels::SparseAttentionCall;
using kernels::SparseAttentionScratch;
using runtime::Buffer;
using runtime::DType;
using runtime::TensorView;
using test::upload;
namespace s = kernels::sparse_attention;

constexpr int kHeads = 2;
constexpr std::int64_t kDim = 128;
constexpr std::int64_t kWidth = kHeads * kDim;
constexpr std::int64_t kBlock = 64;
constexpr double kTolerance = 1e-3;  // relative L2 of an FP16 output

std::int64_t blocks_of(std::int64_t tokens) { return (tokens + kBlock - 1) / kBlock; }

std::size_t at(std::int64_t index) { return static_cast<std::size_t>(index); }

// A frames x height x width grid's raster indices sorted by their 3-D Morton codes, bit i of the
// frame, row and column at bits 3 i, 3 i + 1 and 3 i + 2; then the tokens after the grid in order.
std::vector<std::uint32_t> morton_reference(std::int64_t frames, std::int64_t height,
                                            std::int64_t width, std::int64_t tokens) {
    const int bits = std::bit_width(static_cast<std::uint64_t>(std::max({frames, height, width})));
    const auto spread = [bits](std::int64_t value) {
        std::uint64_t code = 0;
        for (int bit = 0; bit < bits; ++bit) {
            code |= ((static_cast<std::uint64_t>(value) >> bit) & 1u) << (3 * bit);
        }
        return code;
    };
    const std::int64_t grid = frames * height * width;
    std::vector<std::uint64_t> codes(at(grid));
    for (std::int64_t f = 0; f < frames; ++f) {
        for (std::int64_t h = 0; h < height; ++h) {
            for (std::int64_t w = 0; w < width; ++w) {
                codes[at((f * height + h) * width + w)] =
                    spread(f) | spread(h) << 1 | spread(w) << 2;
            }
        }
    }
    std::vector<std::uint32_t> order(at(grid));
    std::iota(order.begin(), order.end(), 0u);
    std::ranges::sort(order, {}, [&codes](std::uint32_t t) { return codes[t]; });
    for (std::int64_t t = grid; t < tokens; ++t) {
        order.push_back(static_cast<std::uint32_t>(t));
    }
    return order;
}

std::vector<std::uint32_t> gpu_order(runtime::Gpu& gpu, const SparseAttention& attention,
                                     std::int64_t frames, std::int64_t height, std::int64_t width,
                                     std::int64_t tokens) {
    Buffer buffer = test::shared(gpu, at(tokens) * 4, "sparse attention test order");
    for (std::int64_t t = 0; t < tokens; ++t) {
        buffer.bytes().store<std::uint32_t>(at(t), 0xFFFFFFFFu);
    }
    runtime::CommandBuffer commands = gpu.begin("sparse attention test: order");
    attention.encode_order(commands, runtime::view(buffer, DType::u32, {tokens}), frames, height,
                           width);
    gpu.wait(gpu.commit(commands));
    std::vector<std::uint32_t> order = test::snapshot<std::uint32_t>(buffer);
    order.resize(at(tokens));
    return order;
}

void check_order(runtime::Gpu& gpu, const SparseAttention& attention) {
    struct Grid {
        std::int64_t frames, height, width, tokens;
    };
    for (const Grid& g :
         {Grid{5, 3, 7, 105}, Grid{4, 4, 4, 64}, Grid{1, 6, 9, 54}, Grid{16, 14, 24, 5376},
          Grid{91, 14, 24, 30576}, Grid{2, 3, 4, 30}, Grid{4, 8, 12, 417}}) {
        const std::string name = std::to_string(g.frames) + "x" + std::to_string(g.height) + "x" +
                                 std::to_string(g.width) + " in " + std::to_string(g.tokens);
        KINOMTL_EXPECT(gpu_order(gpu, attention, g.frames, g.height, g.width, g.tokens) ==
                           morton_reference(g.frames, g.height, g.width, g.tokens),
                       "the Morton order of " + name + " sorts the grid by its codes");
    }
    // On sides that are multiples of 4, every 64 tokens are a 4x4x4 cube.
    const std::vector<std::uint32_t> cube = gpu_order(gpu, attention, 8, 8, 8, 512);
    std::vector<std::uint32_t> first(cube.begin(), cube.begin() + 64);
    std::ranges::sort(first);
    std::vector<std::uint32_t> expected;
    for (std::uint32_t f = 0; f < 4; ++f) {
        for (std::uint32_t h = 0; h < 4; ++h) {
            for (std::uint32_t w = 0; w < 4; ++w) {
                expected.push_back((f * 8 + h) * 8 + w);
            }
        }
    }
    KINOMTL_EXPECT(first == expected, "the first 64 tokens of an 8x8x8 grid are a 4x4x4 cube");
}

struct Inputs {
    std::vector<_Float16> q, k, v;
};

// Queries, keys and values [tokens, 2 * 128]. A smooth component the queries and keys share gives
// the blocks distinct means, so routing has choices to make; small queries flatten the softmax,
// so unrouted blocks carry a good part of each output and a missing centroid pass shows.
Inputs inputs(std::int64_t tokens, std::uint64_t seed) {
    std::mt19937_64 generator(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    Inputs x;
    x.q.resize(at(tokens * kWidth));
    x.k.resize(x.q.size());
    x.v.resize(x.q.size());
    for (std::int64_t t = 0; t < tokens; ++t) {
        for (std::int64_t c = 0; c < kWidth; ++c) {
            const double shared =
                2.0 * std::sin(0.05 * static_cast<double>(t) + 0.3 * static_cast<double>(c));
            const std::size_t i = at(t * kWidth + c);
            x.q[i] = static_cast<_Float16>(0.15 * (normal(generator) + shared));
            x.k[i] = static_cast<_Float16>(normal(generator) + shared);
            x.v[i] = static_cast<_Float16>(normal(generator));
        }
    }
    return x;
}

// One call's output and what its scratch held after it.
struct Call {
    std::vector<std::uint32_t> order;
    std::vector<_Float16> out;
    std::vector<_Float16> routed_q;
    std::vector<float> query_means;
    std::vector<_Float16> key_means;
    std::vector<_Float16> value_means;
    std::vector<std::uint32_t> counts;
    std::vector<std::uint16_t> lists;
    std::vector<std::uint32_t> words;
    // With error routing:
    std::vector<_Float16> key_variances;
    std::vector<float> scores;
    // With the first-order term:
    std::vector<float> first_order;
    std::vector<float> query_first_order;
};

template <class T>
std::vector<T> host_values(const TensorView& view) {
    std::vector<T> values(at(view.numel()));
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = view.host.load<T>(i);
    }
    return values;
}

Call run(runtime::Gpu& gpu, const SparseAttention& attention, const Inputs& x, std::int64_t tokens,
         std::int64_t frames, std::int64_t height, std::int64_t width,
         const SparseAttentionCall& request) {
    Buffer q = upload(gpu, x.q, "sparse attention test q");
    Buffer k = upload(gpu, x.k, "sparse attention test k");
    Buffer v = upload(gpu, x.v, "sparse attention test v");
    Buffer order = test::shared(gpu, at(tokens) * 4, "sparse attention test order");
    Buffer out = test::nan_buffer(gpu, at(tokens * kWidth), "sparse attention test out");
    SparseAttentionScratch scratch(gpu, tokens, kHeads, request.first_order);
    runtime::CommandBuffer commands = gpu.begin("sparse attention test: call");
    const TensorView order_view = runtime::view(order, DType::u32, {tokens});
    attention.encode_order(commands, order_view, frames, height, width);
    attention.encode(commands, runtime::view(q, DType::f16, {tokens, kWidth}),
                     runtime::view(k, DType::f16, {tokens, kWidth}),
                     runtime::view(v, DType::f16, {tokens, kWidth}), order_view,
                     runtime::view(out, DType::f16, {tokens, kWidth}), request, scratch);
    gpu.wait(gpu.commit(commands));
    Call call;
    call.order = host_values<std::uint32_t>(order_view);
    call.out = host_values<_Float16>(runtime::view(out, DType::f16, {tokens, kWidth}));
    call.routed_q = host_values<_Float16>(scratch.routed_queries(tokens));
    call.query_means = host_values<float>(scratch.query_means(tokens));
    call.key_means = host_values<_Float16>(scratch.key_means(tokens));
    call.value_means = host_values<_Float16>(scratch.value_means(tokens));
    call.counts = host_values<std::uint32_t>(scratch.counts(tokens));
    call.lists = host_values<std::uint16_t>(scratch.lists(tokens));
    call.words = host_values<std::uint32_t>(scratch.words(tokens));
    if (request.error_routing) {
        call.key_variances = host_values<_Float16>(scratch.key_variances(tokens));
        call.scores = host_values<float>(scratch.scores(tokens));
    }
    if (request.first_order) {
        call.first_order = host_values<float>(scratch.first_order_matrices());
        call.query_first_order = host_values<float>(scratch.query_first_order(tokens));
    }
    return call;
}

// The preparation copies each routing row from its input row and takes each block's means: FP32
// for the queries and FP16 for the keys and values, each within its rounding of the exact mean.
void check_preparation(const Inputs& x, const Call& call, std::int64_t tokens) {
    bool copied = true;
    for (std::int64_t t = 0; t < tokens; ++t) {
        for (std::int64_t c = 0; c < kWidth; ++c) {
            copied = copied && std::bit_cast<std::uint16_t>(call.routed_q[at(t * kWidth + c)]) ==
                                   std::bit_cast<std::uint16_t>(
                                       x.q[at(std::int64_t{call.order[at(t)]} * kWidth + c)]);
        }
    }
    KINOMTL_EXPECT(copied, "each routing row is its input row");
    const std::int64_t blocks = blocks_of(tokens);
    double worst_query = 0.0, worst_key = 0.0;
    for (int h = 0; h < kHeads; ++h) {
        for (std::int64_t b = 0; b < blocks; ++b) {
            const std::int64_t length = std::min(kBlock, tokens - b * kBlock);
            for (std::int64_t d = 0; d < kDim; ++d) {
                double query = 0.0, key = 0.0, value = 0.0;
                for (std::int64_t r = 0; r < length; ++r) {
                    const std::size_t i =
                        at(std::int64_t{call.order[at(b * kBlock + r)]} * kWidth + h * kDim + d);
                    query += static_cast<double>(x.q[i]);
                    key += static_cast<double>(x.k[i]);
                    value += static_cast<double>(x.v[i]);
                }
                const auto n = static_cast<double>(length);
                const std::size_t o = at((h * blocks + b) * kDim + d);
                worst_query = std::max(worst_query, std::fabs(call.query_means[o] - query / n) /
                                                        std::max(std::fabs(query / n), 1e-3));
                // An FP16 mean within its rounding, and a little of the FP32 sum's.
                for (const auto& [mean, exact] :
                     {std::pair{static_cast<double>(call.key_means[o]), key / n},
                      std::pair{static_cast<double>(call.value_means[o]), value / n}}) {
                    worst_key = std::max(
                        worst_key, std::fabs(mean - exact) / (std::fabs(exact) * 0x1p-11 + 1e-6));
                }
            }
        }
    }
    KINOMTL_EXPECT(worst_query < 1e-5, "each block's mean query is its FP32 mean, not off by " +
                                           std::to_string(worst_query));
    KINOMTL_EXPECT(worst_key <= 1.01,
                   "each block's mean key and value round the exact mean to FP16, not off by " +
                       std::to_string(worst_key) + " of a rounding");
}

struct Routing {
    std::vector<std::vector<bool>> routes;
    // Blocks within 1e-4 of their row's limit, relative to it, which FP32's rounding of a score or
    // a limit could route either way.
    std::vector<std::vector<bool>> close;
};

// The threshold routing in double from the call's own block means: each row's blocks scoring
// above mean + tau std of its scores, with its own block and both neighbors.
Routing threshold_reference(const Call& call, std::int64_t tokens, double tau) {
    const std::int64_t blocks = blocks_of(tokens);
    const double log2_scale = std::pow(static_cast<double>(kDim), -0.5) * 1.4426950408889634;
    Routing routing{
        std::vector<std::vector<bool>>(at(kHeads * blocks), std::vector<bool>(at(blocks))),
        std::vector<std::vector<bool>>(at(kHeads * blocks), std::vector<bool>(at(blocks)))};
    for (int h = 0; h < kHeads; ++h) {
        std::vector<double> center(at(kDim)), variance(at(kDim));
        for (std::int64_t d = 0; d < kDim; ++d) {
            for (std::int64_t b = 0; b < blocks; ++b) {
                center[at(d)] +=
                    static_cast<double>(call.key_means[at((h * blocks + b) * kDim + d)]);
            }
            center[at(d)] /= static_cast<double>(blocks);
            for (std::int64_t b = 0; b < blocks; ++b) {
                const double offset =
                    static_cast<double>(call.key_means[at((h * blocks + b) * kDim + d)]) -
                    center[at(d)];
                variance[at(d)] += offset * offset;
            }
            variance[at(d)] /= static_cast<double>(blocks);
        }
        for (std::int64_t row = 0; row < blocks; ++row) {
            const std::span<const float> query =
                std::span(call.query_means).subspan(at((h * blocks + row) * kDim), at(kDim));
            double mean = 0.0, spread = 0.0;
            for (std::int64_t d = 0; d < kDim; ++d) {
                mean += query[at(d)] * center[at(d)];
                spread += static_cast<double>(query[at(d)]) * query[at(d)] * variance[at(d)];
            }
            const double limit =
                mean * log2_scale +
                tau * std::sqrt(std::max(spread, 0.0) * log2_scale * log2_scale + 1e-6);
            for (std::int64_t b = 0; b < blocks; ++b) {
                double dot = 0.0;
                for (std::int64_t d = 0; d < kDim; ++d) {
                    dot += query[at(d)] *
                           static_cast<double>(call.key_means[at((h * blocks + b) * kDim + d)]);
                }
                const double score = dot * log2_scale;
                const bool neighbor = std::abs(row - b) <= 1;
                routing.routes[at(h * blocks + row)][at(b)] = neighbor || score > limit;
                routing.close[at(h * blocks + row)][at(b)] =
                    !neighbor && std::fabs(score - limit) < 1e-4 * std::max(1.0, std::fabs(limit));
            }
        }
    }
    return routing;
}

// The call's routing as each row's routed blocks: the first count of its list, which must hold
// them in ascending order and then the rest in ascending order, its words marking the same.
std::vector<std::vector<bool>> routing_of(const Call& call, std::int64_t tokens) {
    const std::int64_t blocks = blocks_of(tokens);
    const std::int64_t words = (blocks + 31) / 32;
    std::vector<std::vector<bool>> routes(at(kHeads * blocks), std::vector<bool>(at(blocks)));
    bool ordered = true, marked = true;
    for (std::int64_t row = 0; row < kHeads * blocks; ++row) {
        const std::uint32_t count = call.counts[at(row)];
        const std::span<const std::uint16_t> list =
            std::span(call.lists).subspan(at(row * blocks), at(blocks));
        const std::vector<std::uint16_t> routed(list.first(count).begin(), list.first(count).end());
        const std::vector<std::uint16_t> rest(list.subspan(count).begin(),
                                              list.subspan(count).end());
        ordered = ordered && std::ranges::is_sorted(routed) && std::ranges::is_sorted(rest);
        for (const std::uint16_t b : routed) {
            routes[at(row)][b] = true;
        }
        for (std::int64_t b = 0; b < blocks; ++b) {
            const bool bit = ((call.words[at(row * words + b / 32)] >> (b % 32)) & 1u) != 0u;
            marked = marked && bit == routes[at(row)][at(b)];
        }
    }
    KINOMTL_EXPECT(ordered, "each list holds its routed blocks ascending, then the rest");
    KINOMTL_EXPECT(marked, "each row's words mark exactly its routed blocks");
    return routes;
}

double relative_error(const std::vector<_Float16>& actual, const std::vector<double>& exact) {
    double difference = 0.0, reference = 0.0;
    for (std::size_t i = 0; i < exact.size(); ++i) {
        const double d = static_cast<double>(actual[i]) - exact[i];
        difference += d * d;
        reference += exact[i] * exact[i];
    }
    return std::sqrt(difference / reference);
}

// Sol-Attn in double on a routing, per head, in input order: each query's routed blocks exactly,
// and, with `proxies`, every other block through its mean key, plus its log length, and its mean
// value, from the call's own block means. With `first_order`, each head's first-order matrix G
// [heads, 128, 128], every unrouted block also adds its mean-key weight over its length times q G.
// Every sum runs in the order of one query and one key at a time: each dot product over the
// dimensions in order, each output over the keys in order. The inputs are converted to double
// once, each block's keys transposed so that its dot products advance together, and the queries
// run in parallel.
std::vector<double> attention_reference(const Inputs& x, const Call& call,
                                        const std::vector<std::vector<bool>>& routes,
                                        std::int64_t tokens, bool proxies,
                                        const std::vector<double>* first_order = nullptr) {
    const std::int64_t blocks = blocks_of(tokens);
    const double scale = 1.0 / std::sqrt(static_cast<double>(kDim));
    // Each head's keys block by block in routing order, transposed, [head][block][dim][row]; its
    // values in routing order, [head][position][dim].
    std::vector<double> keys(at(kHeads * blocks * kDim * kBlock));
    std::vector<double> values(at(kHeads * tokens * kDim));
    for (int h = 0; h < kHeads; ++h) {
        for (std::int64_t p = 0; p < tokens; ++p) {
            const std::int64_t source = call.order[at(p)];
            for (std::int64_t d = 0; d < kDim; ++d) {
                const std::size_t from = at(source * kWidth + h * kDim + d);
                keys[at(((h * blocks + p / kBlock) * kDim + d) * kBlock + p % kBlock)] = x.k[from];
                values[at((h * tokens + p) * kDim + d)] = x.v[from];
            }
        }
    }
    const std::vector<double> queries(x.q.begin(), x.q.end());
    const std::vector<double> key_means(call.key_means.begin(), call.key_means.end());
    const std::vector<double> value_means(call.value_means.begin(), call.value_means.end());
    std::vector<double> out(at(tokens * kWidth));
    const auto query_output = [&](std::size_t index) {
        const int h = static_cast<int>(index / at(tokens));
        const std::int64_t t = static_cast<std::int64_t>(index % at(tokens));
        const std::int64_t row = h * blocks + t / kBlock;
        const std::int64_t input = call.order[at(t)];
        const std::span<const double> query =
            std::span(queries).subspan(at(input * kWidth + h * kDim), at(kDim));
        std::vector<double> logits;
        std::vector<double> proxy_lengths;  // 0 for a routed key
        std::vector<std::span<const double>> rows;
        std::array<double, kBlock> dots{};
        for (std::int64_t b = 0; b < blocks; ++b) {
            const std::int64_t length = std::min(kBlock, tokens - b * kBlock);
            if (routes[at(row)][at(b)]) {
                const std::span<const double> block = std::span(keys).subspan(
                    at((h * blocks + b) * kDim * kBlock), at(kDim * kBlock));
                dots.fill(0.0);
                for (std::int64_t d = 0; d < kDim; ++d) {
                    const double q = query[at(d)];
                    const std::span<const double> column =
                        block.subspan(at(d * kBlock), at(kBlock));
                    for (std::int64_t r = 0; r < length; ++r) {
                        dots[at(r)] += q * column[at(r)];
                    }
                }
                for (std::int64_t r = 0; r < length; ++r) {
                    logits.push_back(dots[at(r)] * scale);
                    rows.push_back(std::span(values).subspan(
                        at((h * tokens + b * kBlock + r) * kDim), at(kDim)));
                    proxy_lengths.push_back(0.0);
                }
            } else if (proxies) {
                const std::span<const double> key =
                    std::span(key_means).subspan(at((h * blocks + b) * kDim), at(kDim));
                double dot = 0.0;
                for (std::int64_t d = 0; d < kDim; ++d) {
                    dot += query[at(d)] * key[at(d)];
                }
                logits.push_back(dot * scale + std::log(static_cast<double>(length)));
                rows.push_back(
                    std::span(value_means).subspan(at((h * blocks + b) * kDim), at(kDim)));
                proxy_lengths.push_back(static_cast<double>(length));
            }
        }
        const double peak = *std::ranges::max_element(logits);
        std::vector<double> weights(logits.size());
        double total = 0.0;
        for (std::size_t j = 0; j < logits.size(); ++j) {
            weights[j] = std::exp(logits[j] - peak);
            total += weights[j];
        }
        double unrouted = 0.0;
        for (std::size_t j = 0; j < logits.size(); ++j) {
            unrouted += proxy_lengths[j] > 0.0 ? weights[j] / proxy_lengths[j] : 0.0;
        }
        std::array<double, kDim> sums{};
        for (std::size_t j = 0; j < rows.size(); ++j) {
            for (std::int64_t d = 0; d < kDim; ++d) {
                sums[at(d)] += weights[j] * rows[j][at(d)];
            }
        }
        for (std::int64_t d = 0; d < kDim; ++d) {
            double sum = sums[at(d)];
            if (first_order != nullptr) {
                double product = 0.0;
                for (std::int64_t c = 0; c < kDim; ++c) {
                    product += query[at(c)] * (*first_order)[at((h * kDim + c) * kDim + d)];
                }
                sum += unrouted * product;
            }
            out[at(input * kWidth + h * kDim + d)] = sum / total;
        }
    };
    test::parallel_for(at(kHeads * tokens), query_output);
    return out;
}

struct Case {
    const char* name;
    std::int64_t frames, height, width, tokens;
    double tau;
    std::uint64_t seed;
};

void check_call(runtime::Gpu& gpu, const SparseAttention& attention, const Case& c) {
    const Inputs x = inputs(c.tokens, c.seed);
    const Call call =
        run(gpu, attention, x, c.tokens, c.frames, c.height, c.width, SparseAttentionCall{c.tau});
    const std::string name = c.name;
    check_preparation(x, call, c.tokens);
    const std::vector<std::vector<bool>> routes = routing_of(call, c.tokens);
    const Routing threshold = threshold_reference(call, c.tokens, c.tau);
    std::size_t differ = 0, close = 0;
    for (std::size_t row = 0; row < routes.size(); ++row) {
        for (std::size_t b = 0; b < routes[row].size(); ++b) {
            close += threshold.close[row][b] ? 1u : 0u;
            differ += !threshold.close[row][b] && routes[row][b] != threshold.routes[row][b];
        }
    }
    KINOMTL_EXPECT(differ == 0, name +
                                    ": the routing is the threshold's, from the blocks' means, "
                                    "but for " +
                                    std::to_string(differ) + " blocks");
    KINOMTL_EXPECT(close * 20 <= routes.size() * routes.front().size(),
                   name + ": at most one block in 20 is too close to its limit to check, not " +
                       std::to_string(close));
    const std::vector<double> exact = attention_reference(x, call, routes, c.tokens, true);
    const double error = relative_error(call.out, exact);
    std::size_t routed = 0;
    for (const auto& row : routes) {
        routed += static_cast<std::size_t>(std::ranges::count(row, true));
    }
    std::print(
        "{}: {:d} of {:d} block pairs routed ({:d} too close to their limit to check), "
        "relative error {:.2e}\n",
        name, routed, routes.size() * routes.front().size(), close, error);
    KINOMTL_EXPECT(error < kTolerance, name + ": the output is Sol-Attn on its routing, not " +
                                           std::to_string(error) + " from it");
    if (routed < routes.size() * routes.front().size()) {
        // A kernel that dropped the centroid pass would miss by far more than the tolerance.
        const double dropped =
            relative_error(call.out, attention_reference(x, call, routes, c.tokens, false));
        KINOMTL_EXPECT(dropped > 30 * kTolerance,
                       name + ": the unrouted blocks carry enough of the output to see, " +
                           std::to_string(dropped));
    }
}

// Routing every block is dense attention: at 417 tokens on every row; at 4,160, 65 blocks, whose
// one run spans a whole routing word, on every 31st row.
void check_every_block(runtime::Gpu& gpu, const SparseAttention& attention) {
    struct Shape {
        std::int64_t frames, height, width, tokens, stride;
        std::uint64_t seed;
    };
    const double scale = 1.0 / std::sqrt(static_cast<double>(kDim));
    for (const auto& [frames, height, width, kTokens, stride, seed] :
         {Shape{4, 8, 12, 417, 1, 31}, Shape{5, 32, 26, 4160, 31, 35}}) {
        const Inputs x = inputs(kTokens, seed);
        const Call call =
            run(gpu, attention, x, kTokens, frames, height, width, SparseAttentionCall{-1e6});
        double difference = 0.0, reference = 0.0;
        std::vector<double> logits(at(kTokens));
        for (int h = 0; h < kHeads; ++h) {
            for (std::int64_t t = 0; t < kTokens; t += stride) {
                double peak = -std::numeric_limits<double>::infinity();
                for (std::int64_t j = 0; j < kTokens; ++j) {
                    double dot = 0.0;
                    for (std::int64_t d = 0; d < kDim; ++d) {
                        dot += static_cast<double>(x.q[at(t * kWidth + h * kDim + d)]) *
                               static_cast<double>(x.k[at(j * kWidth + h * kDim + d)]);
                    }
                    logits[at(j)] = dot * scale;
                    peak = std::max(peak, logits[at(j)]);
                }
                double total = 0.0;
                for (double& logit : logits) {
                    logit = std::exp(logit - peak);
                    total += logit;
                }
                for (std::int64_t d = 0; d < kDim; ++d) {
                    double sum = 0.0;
                    for (std::int64_t j = 0; j < kTokens; ++j) {
                        sum +=
                            logits[at(j)] * static_cast<double>(x.v[at(j * kWidth + h * kDim + d)]);
                    }
                    const double exact = sum / total;
                    const double e =
                        static_cast<double>(call.out[at(t * kWidth + h * kDim + d)]) - exact;
                    difference += e * e;
                    reference += exact * exact;
                }
            }
        }
        const double error = std::sqrt(difference / reference);
        std::print("every block routed, {} tokens: relative error {:.2e} from dense attention\n",
                   kTokens, error);
        KINOMTL_EXPECT(error < kTolerance, "routing every block of " + std::to_string(kTokens) +
                                               " tokens is dense attention, not " +
                                               std::to_string(error) + " from it");
    }
}

// A large tau routes each block's own block and both neighbors only; at 2,240 tokens, 35 blocks,
// block 32's run crosses a routing word's end and block 34's starts past a word with none, and
// the output is Sol-Attn on that routing.
void check_neighbors(runtime::Gpu& gpu, const SparseAttention& attention) {
    constexpr std::int64_t kTokens = 417;
    const Call call =
        run(gpu, attention, inputs(kTokens, 32), kTokens, 4, 8, 12, SparseAttentionCall{1e6});
    const std::int64_t blocks = blocks_of(kTokens);
    std::vector<std::uint32_t> expected(at(blocks), 3u);
    expected.front() = expected.back() = 2u;
    for (int h = 0; h < kHeads; ++h) {
        KINOMTL_EXPECT(
            std::vector<std::uint32_t>(call.counts.begin() + h * blocks,
                                       call.counts.begin() + (h + 1) * blocks) == expected,
            "a large tau routes each block's own and both neighbors");
    }
    KINOMTL_EXPECT(call.lists[at(3 * blocks)] == 2 && call.lists[at(3 * blocks + 1)] == 3 &&
                       call.lists[at(3 * blocks + 2)] == 4 && call.words[3] == 0b11100u,
                   "block 3 routes blocks 2, 3 and 4");

    constexpr std::int64_t kWide = 2240;
    const Inputs wide = inputs(kWide, 34);
    const Call wide_call = run(gpu, attention, wide, kWide, 5, 16, 28, SparseAttentionCall{1e6});
    const std::vector<std::vector<bool>> routes = routing_of(wide_call, kWide);
    const double error =
        relative_error(wide_call.out, attention_reference(wide, wide_call, routes, kWide, true));
    std::print("neighbors only, 2,240 tokens: relative error {:.2e}\n", error);
    KINOMTL_EXPECT(error < kTolerance, "neighbors only at 2,240 tokens is Sol-Attn on them, not " +
                                           std::to_string(error) + " from it");
}

// A routing row's selection: its own block and both neighbors, then the highest scores, the lower
// block on ties, `count` in all; listed ascending, then the rest ascending.
std::vector<std::int64_t> selection_reference(std::span<const float> scores, std::int64_t row,
                                              std::uint32_t count) {
    const auto blocks = static_cast<std::int64_t>(scores.size());
    std::vector<std::int64_t> ranked(at(blocks));
    std::iota(ranked.begin(), ranked.end(), 0);
    const auto key = [&](std::int64_t b) {
        const bool neighbor = std::abs(b - row) <= 1;
        return std::tuple(!neighbor, neighbor ? 0.0f : -scores[at(b)], b);
    };
    std::ranges::sort(ranked, {}, key);
    std::vector<std::int64_t> list(ranked.begin(), ranked.begin() + count);
    std::ranges::sort(list);
    const std::vector<std::int64_t> chosen = list;
    for (std::int64_t b = 0; b < blocks; ++b) {
        if (!std::ranges::binary_search(chosen, b)) {
            list.push_back(b);
        }
    }
    return list;
}

// The selection alone on synthetic scores: 600 blocks, so each thread owns three and a row has 19
// words; scores on a coarse grid, so they tie often; counts from three to every block.
void check_selection(runtime::Gpu& gpu) {
    constexpr std::int64_t kBlocks = 600;
    constexpr std::int64_t kWords = 19;
    std::mt19937_64 generator(33);
    std::uniform_int_distribution<int> grid(0, 7);
    std::uniform_int_distribution<std::uint32_t> pick(3, kBlocks);
    std::vector<float> scores(at(kBlocks * kBlocks));
    for (float& score : scores) {
        score = static_cast<float>(grid(generator) - 4);
    }
    std::vector<std::uint32_t> counts(at(kBlocks));
    for (std::int64_t row = 0; row < kBlocks; ++row) {
        counts[at(row)] = row % 50 == 0 ? std::uint32_t{kBlocks} : pick(generator);
    }
    Buffer score_buffer = upload(gpu, scores, "sparse attention test scores");
    Buffer count_buffer = upload(gpu, counts, "sparse attention test counts");
    Buffer list_buffer =
        test::shared(gpu, at(kBlocks * kBlocks) * 2, "sparse attention test lists");
    Buffer word_buffer = test::shared(gpu, at(kBlocks * kWords) * 4, "sparse attention test words");
    const runtime::Pipeline select =
        gpu.library("sparse_attention").pipeline("sparse_attention_select", {}, s::kRoutingThreads);
    s::Params params{};
    params.tokens = static_cast<std::uint32_t>(kBlocks * kBlock);
    params.blocks = static_cast<std::uint32_t>(kBlocks);
    params.words = static_cast<std::uint32_t>(kWords);
    runtime::CommandBuffer commands = gpu.begin("sparse attention test: selection");
    commands.bind(s::kScores, score_buffer.gpu_address());
    commands.bind(s::kCounts, count_buffer.gpu_address());
    commands.bind(s::kLists, list_buffer.gpu_address());
    commands.bind(s::kWords, word_buffer.gpu_address());
    commands.bind_constant(s::kParams, params);
    commands.dispatch(select, {static_cast<std::uint32_t>(kBlocks), 1, 1},
                      {s::kRoutingThreads, 1, 1});
    gpu.wait(gpu.commit(commands));
    const std::vector<std::uint16_t> lists = test::snapshot<std::uint16_t>(list_buffer);
    const std::vector<std::uint32_t> words = test::snapshot<std::uint32_t>(word_buffer);
    bool same_lists = true, same_words = true;
    for (std::int64_t row = 0; row < kBlocks; ++row) {
        const std::vector<std::int64_t> expected = selection_reference(
            std::span(scores).subspan(at(row * kBlocks), at(kBlocks)), row, counts[at(row)]);
        std::vector<std::uint32_t> expected_words(at(kWords));
        for (std::uint32_t i = 0; i < counts[at(row)]; ++i) {
            expected_words[at(expected[i] / 32)] |= 1u << (expected[i] % 32);
        }
        for (std::int64_t i = 0; i < kBlocks; ++i) {
            same_lists = same_lists && lists[at(row * kBlocks + i)] == expected[at(i)];
        }
        for (std::int64_t w = 0; w < kWords; ++w) {
            same_words = same_words && words[at(row * kWords + w)] == expected_words[at(w)];
        }
    }
    KINOMTL_EXPECT(same_lists,
                   "the selection takes the own block and neighbors, then the highest scores, "
                   "the lower block on ties, and lists them ascending before the rest");
    KINOMTL_EXPECT(same_words, "the selection's words mark the chosen blocks");
}

// With error routing, the preparation takes each block's per-dimension key variance: against a
// two-pass population variance in double, and with keys near 1000, where E[k^2] - E[k]^2 in FP32
// would lose most of it.
void check_variances(runtime::Gpu& gpu, const SparseAttention& attention) {
    constexpr std::int64_t kTokens = 417;
    const std::int64_t blocks = blocks_of(kTokens);
    for (const double offset : {0.0, 1000.0}) {
        Inputs x = inputs(kTokens, 41);
        for (_Float16& key : x.k) {
            key = static_cast<_Float16>(static_cast<double>(key) + offset);
        }
        SparseAttentionCall request{1.0};
        request.error_routing = true;
        const Call call = run(gpu, attention, x, kTokens, 4, 8, 12, request);
        double worst = 0.0;
        for (int h = 0; h < kHeads; ++h) {
            for (std::int64_t b = 0; b < blocks; ++b) {
                const std::int64_t length = std::min(kBlock, kTokens - b * kBlock);
                for (std::int64_t d = 0; d < kDim; ++d) {
                    const auto key_at = [&](std::int64_t r) {
                        const std::int64_t row = call.order[at(b * kBlock + r)];
                        return static_cast<double>(x.k[at(row * kWidth + h * kDim + d)]);
                    };
                    double mean = 0.0;
                    for (std::int64_t r = 0; r < length; ++r) {
                        mean += key_at(r);
                    }
                    mean /= static_cast<double>(length);
                    double variance = 0.0;
                    for (std::int64_t r = 0; r < length; ++r) {
                        variance += (key_at(r) - mean) * (key_at(r) - mean);
                    }
                    variance /= static_cast<double>(length);
                    const double actual =
                        static_cast<double>(call.key_variances[at((h * blocks + b) * kDim + d)]);
                    worst = std::max(worst, std::fabs(actual - variance) /
                                                (2e-3 * variance + (offset == 0.0 ? 1e-4 : 1e-3)));
                }
            }
        }
        KINOMTL_EXPECT(worst <= 1.0, "each block's key variance with keys " +
                                         std::to_string(offset) + " off zero, not " +
                                         std::to_string(worst) + " of its tolerance off");
    }
}

double log_sum_exp(const std::vector<double>& values) {
    const double peak = *std::ranges::max_element(values);
    double sum = 0.0;
    for (const double value : values) {
        sum += std::exp(value - peak);
    }
    return peak + std::log(sum);
}

// The error scores against the estimate in double: for every fourth query of a block, each key
// block's log weight error n e^(z + s2 / 2) erf(sqrt(s2 / 2)) over the query's row mass, summed
// over the block's scored queries. A query scale of 1 keeps erf's argument below 0.5, its series,
// 6 takes it above, and 40 puts the scores in the hundreds, where unshifted exponentials would
// overflow FP32. The kernel reads key blocks eight at a time: 417 tokens are seven blocks, one
// partial read; 1,000 are two whole reads, the last block 40 tokens long; 1,600 are four reads, the
// row masses carried across them, the last read holding one block.
void check_error_scores(runtime::Gpu& gpu, const SparseAttention& attention) {
    struct Shape {
        std::int64_t frames, height, width, tokens;
    };
    const double scale = 1.0 / std::sqrt(static_cast<double>(kDim));
    for (const auto& [frames, height, width, kTokens] :
         {Shape{4, 8, 12, 417}, Shape{5, 8, 25, 1000}, Shape{8, 12, 16, 1600}}) {
        const std::int64_t blocks = blocks_of(kTokens);
        for (const double query_scale : {1.0, 6.0, 40.0}) {
            Inputs x = inputs(kTokens, 42);
            for (_Float16& query : x.q) {
                query = static_cast<_Float16>(static_cast<double>(query) * query_scale);
            }
            SparseAttentionCall request{1.0};
            request.error_routing = true;
            const Call call = run(gpu, attention, x, kTokens, frames, height, width, request);
            double worst = 0.0;
            bool finite = true;
            for (int h = 0; h < kHeads; ++h) {
                for (std::int64_t row = 0; row < blocks; ++row) {
                    std::vector<std::vector<double>> relative(at(blocks));
                    for (std::int64_t t = row * kBlock; t < std::min(kTokens, (row + 1) * kBlock);
                         t += 4) {
                        const std::span<const _Float16> query =
                            std::span(call.routed_q).subspan(at(t * kWidth + h * kDim), at(kDim));
                        std::vector<double> mass(at(blocks)), spread(at(blocks));
                        for (std::int64_t b = 0; b < blocks; ++b) {
                            double z = 0.0, s2 = 0.0;
                            for (std::int64_t d = 0; d < kDim; ++d) {
                                const double qd = static_cast<double>(query[at(d)]);
                                const std::size_t i = at((h * blocks + b) * kDim + d);
                                z += qd * static_cast<double>(call.key_means[i]);
                                s2 += qd * qd * static_cast<double>(call.key_variances[i]);
                            }
                            z *= scale;
                            s2 = std::max(s2, 0.0) * scale * scale;
                            const double length =
                                static_cast<double>(std::min(kBlock, kTokens - b * kBlock));
                            mass[at(b)] = std::log(length) + z + 0.5 * s2;
                            spread[at(b)] =
                                std::log(std::max(std::erf(std::sqrt(0.5 * s2)), 1e-30));
                        }
                        const double row_mass = log_sum_exp(mass);
                        for (std::int64_t b = 0; b < blocks; ++b) {
                            relative[at(b)].push_back(mass[at(b)] + spread[at(b)] - row_mass);
                        }
                    }
                    for (std::int64_t b = 0; b < blocks; ++b) {
                        const double expected = log_sum_exp(relative[at(b)]);
                        const double actual = call.scores[at((h * blocks + row) * blocks + b)];
                        finite = finite && std::isfinite(actual);
                        worst = std::max(worst, std::fabs(actual - expected) /
                                                    (1e-4 + 1e-5 * std::fabs(expected)));
                    }
                }
            }
            std::print("error scores, {} tokens, query scale {}: worst {:.3f} of the tolerance\n",
                       kTokens, query_scale, worst);
            KINOMTL_EXPECT(finite && worst <= 1.0,
                           "the error scores, " + std::to_string(kTokens) +
                               " tokens, query scale " + std::to_string(query_scale) +
                               ", are the estimate's, not " + std::to_string(worst) +
                               " of the tolerance off");
        }
    }
}

// Error routing keeps the threshold's count in every row and fills it with the selection of the
// call's own error scores; it routes differently from the threshold, and the output is Sol-Attn on
// its routing.
void check_error_routing(runtime::Gpu& gpu, const SparseAttention& attention) {
    for (const Case& c : {Case{"error routing, 417 tokens, tau 1", 4, 8, 12, 417, 1.0, 43},
                          Case{"error routing, 1,600 tokens, tau 1", 8, 12, 16, 1600, 1.0, 44}}) {
        const Inputs x = inputs(c.tokens, c.seed);
        SparseAttentionCall request{c.tau};
        request.error_routing = true;
        const Call call = run(gpu, attention, x, c.tokens, c.frames, c.height, c.width, request);
        const std::string name = c.name;
        const std::vector<std::vector<bool>> routes = routing_of(call, c.tokens);
        const Routing threshold = threshold_reference(call, c.tokens, c.tau);
        const std::int64_t blocks = blocks_of(c.tokens);
        bool counts_kept = true, selected = true, differs = false;
        for (std::int64_t row = 0; row < kHeads * blocks; ++row) {
            if (std::ranges::count(threshold.close[at(row)], true) == 0) {
                counts_kept = counts_kept &&
                              call.counts[at(row)] == static_cast<std::uint32_t>(std::ranges::count(
                                                          threshold.routes[at(row)], true));
            }
            const std::vector<std::int64_t> list =
                selection_reference(std::span(call.scores).subspan(at(row * blocks), at(blocks)),
                                    row % blocks, call.counts[at(row)]);
            for (std::int64_t i = 0; i < blocks; ++i) {
                selected = selected && call.lists[at(row * blocks + i)] == list[at(i)];
            }
            differs = differs || routes[at(row)] != threshold.routes[at(row)];
        }
        KINOMTL_EXPECT(counts_kept, name + ": each row keeps the threshold's count");
        KINOMTL_EXPECT(selected, name + ": each row routes the selection of its error scores");
        KINOMTL_EXPECT(differs, name + ": error routing routes differently from the threshold");
        const double error =
            relative_error(call.out, attention_reference(x, call, routes, c.tokens, true));
        std::print("{}: relative error {:.2e}\n", name, error);
        KINOMTL_EXPECT(error < kTolerance, name + ": the output is Sol-Attn on its routing, not " +
                                               std::to_string(error) + " from it");
    }
}

// Each head's first-order matrix in double: G[d][e] = (1 / sqrt(128)) (1 / blocks) sum_t (k_t[d] -
// kmean_b(t)[d]) v_t[e] over the routing-order keys and values, centered on the call's own key
// means.
std::vector<double> first_order_reference(const Inputs& x, const Call& call, std::int64_t tokens) {
    const std::int64_t blocks = blocks_of(tokens);
    std::vector<double> matrix(at(kHeads * kDim * kDim));
    const double factor = 1.0 / std::sqrt(static_cast<double>(kDim)) / static_cast<double>(blocks);
    for (int h = 0; h < kHeads; ++h) {
        for (std::int64_t t = 0; t < tokens; ++t) {
            const std::int64_t row = call.order[at(t)];
            const std::int64_t b = t / kBlock;
            for (std::int64_t d = 0; d < kDim; ++d) {
                const double key =
                    static_cast<double>(x.k[at(row * kWidth + h * kDim + d)]) -
                    static_cast<double>(call.key_means[at((h * blocks + b) * kDim + d)]);
                for (std::int64_t e = 0; e < kDim; ++e) {
                    matrix[at((h * kDim + d) * kDim + e)] +=
                        factor * key * static_cast<double>(x.v[at(row * kWidth + h * kDim + e)]);
                }
            }
        }
    }
    return matrix;
}

// The first-order term at two taus, and over 25 blocks, whose centroid pass takes two tiles, so
// the running maximum moves after a row's unrouted weight has started to accumulate; its last
// block shorter than a full one, both where the blocks leave their last tile partial (417 tokens)
// and where they fill it (1,000 tokens, 16 blocks, the last of 40 tokens): each head's
// matrix G against first_order_reference, q G for every routing-order query against the product
// with the call's own G, which the kernel rounds to FP16, and the output against Sol-Attn with the
// term in double.
// The term moves the output by several tolerances, so the last check sees it.
void check_first_order(runtime::Gpu& gpu, const SparseAttention& attention) {
    for (const Case& c :
         {Case{"the first-order term, 417 tokens, tau 0.5", 4, 8, 12, 417, 0.5, 51},
          Case{"the first-order term, 417 tokens, tau 1.5", 4, 8, 12, 417, 1.5, 51},
          Case{"the first-order term, 1,600 tokens, tau 1", 8, 12, 16, 1600, 1.0, 54},
          Case{"the first-order term, 1,000 tokens, tau 1", 5, 8, 25, 1000, 1.0, 55}}) {
        const std::int64_t kTokens = c.tokens;
        const Inputs x = inputs(kTokens, c.seed);
        SparseAttentionCall request{c.tau};
        request.first_order = true;
        const Call call = run(gpu, attention, x, kTokens, c.frames, c.height, c.width, request);
        const std::string name = c.name;
        const std::vector<double> matrix = first_order_reference(x, call, kTokens);
        double worst = 0.0, largest = 0.0;
        for (std::size_t i = 0; i < matrix.size(); ++i) {
            worst = std::max(worst, std::fabs(call.first_order[i] - matrix[i]));
            largest = std::max(largest, std::fabs(matrix[i]));
        }
        KINOMTL_EXPECT(worst < 1e-5 * largest,
                       name + ": each G is the blocks' mean (k - kmean)^T v");
        double worst_product = 0.0, largest_product = 0.0;
        for (std::int64_t t = 0; t < kTokens; ++t) {
            for (int h = 0; h < kHeads; ++h) {
                for (std::int64_t e = 0; e < kDim; ++e) {
                    double product = 0.0;
                    for (std::int64_t d = 0; d < kDim; ++d) {
                        product +=
                            static_cast<double>(call.routed_q[at(t * kWidth + h * kDim + d)]) *
                            call.first_order[at((h * kDim + d) * kDim + e)];
                    }
                    const double actual = call.query_first_order[at(t * kWidth + h * kDim + e)];
                    worst_product = std::max(worst_product, std::fabs(actual - product));
                    largest_product = std::max(largest_product, std::fabs(product));
                }
            }
        }
        KINOMTL_EXPECT(worst_product < 1e-3 * largest_product,
                       name + ": q G is every query's product with its head's G");
        const std::vector<std::vector<bool>> routes = routing_of(call, kTokens);
        const double error =
            relative_error(call.out, attention_reference(x, call, routes, kTokens, true, &matrix));
        const double without =
            relative_error(call.out, attention_reference(x, call, routes, kTokens, true));
        std::print("{}: relative error {:.2e}, {:.2e} from Sol-Attn without it\n", name, error,
                   without);
        KINOMTL_EXPECT(error < kTolerance, name + ": the output is Sol-Attn with the term, not " +
                                               std::to_string(error) + " from it");
        KINOMTL_EXPECT(without > 3 * kTolerance, name + ": the term moves the output to see");
    }
}

// Both refinements, as `all` runs them: error routing and the first-order term together.
void check_all_refinements(runtime::Gpu& gpu, const SparseAttention& attention) {
    constexpr std::int64_t kTokens = 417;
    const Inputs x = inputs(kTokens, 52);
    SparseAttentionCall request{1.0};
    request.error_routing = true;
    request.first_order = true;
    const Call call = run(gpu, attention, x, kTokens, 4, 8, 12, request);
    const std::vector<double> matrix = first_order_reference(x, call, kTokens);
    const std::vector<std::vector<bool>> routes = routing_of(call, kTokens);
    const double error =
        relative_error(call.out, attention_reference(x, call, routes, kTokens, true, &matrix));
    std::print("both refinements: relative error {:.2e}\n", error);
    KINOMTL_EXPECT(error < kTolerance,
                   "both refinements give Sol-Attn with the term on the "
                   "error routing, not " +
                       std::to_string(error) + " from it");
}

// The term restores what a block's mean value misses when values follow the key offsets: every
// block's keys sit at its own center plus the same 64 offsets, and values follow the offsets
// through one map, so each full block's first-order matrix is the shared one. Routing only each
// block's own and its neighbors, the term takes most of the error to dense attention away.
void check_first_order_recovers_linear_values(runtime::Gpu& gpu, const SparseAttention& attention) {
    constexpr std::int64_t kTokens = 417;
    const std::int64_t blocks = blocks_of(kTokens);
    std::mt19937_64 generator(53);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<double> centers(at(blocks * kWidth)), offsets(at(kBlock * kWidth));
    std::vector<double> mixing(at(kDim * kDim));
    for (double& value : centers) {
        value = 3.0 * normal(generator);
    }
    for (double& value : offsets) {
        value = normal(generator);
    }
    for (double& value : mixing) {
        value = normal(generator) / std::sqrt(static_cast<double>(kDim));
    }
    const std::vector<std::uint32_t> order = gpu_order(gpu, attention, 4, 8, 12, kTokens);
    // Built in routing order and stored at each routing row's input row.
    Inputs x;
    x.q.resize(at(kTokens * kWidth));
    x.k.resize(x.q.size());
    x.v.resize(x.q.size());
    for (std::int64_t t = 0; t < kTokens; ++t) {
        const std::int64_t input = order[at(t)];
        for (int h = 0; h < kHeads; ++h) {
            for (std::int64_t c = 0; c < kDim; ++c) {
                const std::int64_t column = h * kDim + c;
                const double offset = offsets[at((t % kBlock) * kWidth + column)];
                double value = 0.1 * normal(generator);
                for (std::int64_t d = 0; d < kDim; ++d) {
                    value += offsets[at((t % kBlock) * kWidth + h * kDim + d)] *
                             mixing[at(c * kDim + d)];
                }
                const std::size_t i = at(input * kWidth + column);
                x.k[i] = static_cast<_Float16>(centers[at((t / kBlock) * kWidth + column)] +
                                               0.3 * offset);
                x.v[i] = static_cast<_Float16>(value);
                x.q[i] = static_cast<_Float16>(0.5 * normal(generator));
            }
        }
    }
    // Dense attention in double.
    const double scale = 1.0 / std::sqrt(static_cast<double>(kDim));
    std::vector<double> dense(at(kTokens * kWidth)), logits(at(kTokens));
    for (int h = 0; h < kHeads; ++h) {
        for (std::int64_t t = 0; t < kTokens; ++t) {
            double peak = -std::numeric_limits<double>::infinity();
            for (std::int64_t j = 0; j < kTokens; ++j) {
                double dot = 0.0;
                for (std::int64_t d = 0; d < kDim; ++d) {
                    dot += static_cast<double>(x.q[at(t * kWidth + h * kDim + d)]) *
                           static_cast<double>(x.k[at(j * kWidth + h * kDim + d)]);
                }
                logits[at(j)] = dot * scale;
                peak = std::max(peak, logits[at(j)]);
            }
            double total = 0.0;
            for (double& logit : logits) {
                logit = std::exp(logit - peak);
                total += logit;
            }
            for (std::int64_t d = 0; d < kDim; ++d) {
                double sum = 0.0;
                for (std::int64_t j = 0; j < kTokens; ++j) {
                    sum += logits[at(j)] * static_cast<double>(x.v[at(j * kWidth + h * kDim + d)]);
                }
                dense[at(t * kWidth + h * kDim + d)] = sum / total;
            }
        }
    }
    std::array<double, 2> errors{};
    for (const bool first_order : {false, true}) {
        SparseAttentionCall request{1e6};
        request.first_order = first_order;
        errors[first_order ? 1 : 0] =
            relative_error(run(gpu, attention, x, kTokens, 4, 8, 12, request).out, dense);
    }
    std::print(
        "values linear in the key offsets: {:.3f} from dense without the term, {:.3f} "
        "with it\n",
        errors[0], errors[1]);
    KINOMTL_EXPECT(errors[1] < 0.35 * errors[0],
                   "the first-order term takes most of the error to dense attention away");
}

void check_refusals(runtime::Gpu& gpu, const SparseAttention& attention) {
    constexpr std::int64_t kTokens = 100;
    Buffer rows = test::shared(gpu, at(kTokens * kWidth) * 2, "sparse attention refusal rows");
    Buffer wide = test::shared(gpu, at(kTokens * kWidth) * 4, "sparse attention refusal wide");
    Buffer order = test::shared(gpu, at(kTokens) * 4, "sparse attention refusal order");
    SparseAttentionScratch scratch(gpu, kTokens, kHeads);
    SparseAttentionScratch small(gpu, kTokens - 1, kHeads);
    const TensorView f16 = runtime::view(rows, DType::f16, {kTokens, kWidth});
    const TensorView ordered = runtime::view(order, DType::u32, {kTokens});
    const auto encode = [&](const TensorView& queries, const TensorView& routing, double tau,
                            SparseAttentionScratch& with) {
        // No submission: refusals come before anything is encoded.
        runtime::CommandBuffer commands = gpu.begin("sparse attention refusal");
        attention.encode(commands, queries, f16, f16, routing, f16, SparseAttentionCall{tau}, with);
    };
    test::expect_refused(
        [&] { encode(runtime::view(wide, DType::f32, {kTokens, kWidth}), ordered, 1.0, scratch); },
        "F32 queries", "F16");
    test::expect_refused(
        [&] {
            encode(runtime::view(wide, DType::f16, {kTokens, 3 * kDim}), ordered, 1.0, scratch);
        },
        "queries of 3 heads to an attention of 2", "F16 [tokens, 256]");
    test::expect_refused(
        [&] { encode(f16, runtime::view(order, DType::u32, {kTokens - 1}), 1.0, scratch); },
        "an order of one index short", "one index a token");
    test::expect_refused(
        [&] { encode(f16, ordered, std::numeric_limits<double>::infinity(), scratch); },
        "an infinite tau", "tau must be finite");
    test::expect_refused([&] { encode(f16, ordered, 1.0, small); }, "a scratch a token short",
                         "the scratch holds");
    test::expect_refused(
        [&] {
            runtime::CommandBuffer commands = gpu.begin("sparse attention refusal");
            SparseAttentionCall request{1.0};
            request.first_order = true;
            attention.encode(commands, f16, f16, f16, ordered, f16, request, scratch);
        },
        "the first-order term on a scratch made without it", "a scratch made for it");
    const auto order_of = [&](std::int64_t frames, std::int64_t height, std::int64_t width) {
        runtime::CommandBuffer commands = gpu.begin("sparse attention refusal");
        attention.encode_order(commands, ordered, frames, height, width);
    };
    test::expect_refused([&] { order_of(5, 5, 5); }, "a grid larger than its tokens",
                         "cannot hold");
    test::expect_refused([&] { order_of(0, 5, 5); }, "a grid with an empty side", "positive");
    test::expect_refused([&] { order_of(1, 1, 65536); }, "a grid side of 65,536", "below 65,536");
    test::expect_refused([&] { SparseAttentionScratch none(gpu, 0, kHeads); },
                         "a scratch of no tokens", "a scratch needs");
    test::expect_refused([&] { SparseAttention headless(gpu, 0); }, "an attention of no heads",
                         "heads must be positive");
    test::expect_refused([&] { attention.build_for(0); }, "a pipeline for no tokens",
                         "a call routes from 1");
}

}  // namespace

int main() {
    return test::run("sparse_attention", [] {
        runtime::Gpu gpu;
        const SparseAttention attention(gpu, kHeads);
        check_order(gpu, attention);
        // 384 grid tokens and 33 after it: seven blocks, the last of two whole 16-key tiles and a
        // remainder of one key, and a last query tile of one query.
        for (const Case& c : {Case{"417 tokens, tau -1", 4, 8, 12, 417, -1.0, 11},
                              Case{"417 tokens, tau 0.5", 4, 8, 12, 417, 0.5, 12},
                              Case{"417 tokens, tau 1", 4, 8, 12, 417, 1.0, 13},
                              Case{"417 tokens, tau 1.5", 4, 8, 12, 417, 1.5, 14},
                              // 25 blocks: a whole centroid tile of 16 and a partial one, and
                              // routing rows over four threshold threadgroups.
                              Case{"1,600 tokens, tau 1", 8, 12, 16, 1600, 1.0, 15},
                              // 16 blocks, the last of 48 keys: three whole tiles, no remainder.
                              Case{"1,008 tokens, tau 1", 7, 9, 16, 1008, 1.0, 16}}) {
            check_call(gpu, attention, c);
        }
        check_every_block(gpu, attention);
        check_neighbors(gpu, attention);
        check_selection(gpu);
        check_variances(gpu, attention);
        check_error_scores(gpu, attention);
        check_error_routing(gpu, attention);
        check_first_order(gpu, attention);
        check_all_refinements(gpu, attention);
        check_first_order_recovers_linear_values(gpu, attention);
        check_refusals(gpu, attention);
    });
}
