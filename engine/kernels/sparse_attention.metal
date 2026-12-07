// Routed sparse attention, Sol-Attn, over token-major FP16 queries, keys and values [tokens,
// heads * 128] (sparse_attention.hpp). Tokens are taken in a routing order given per call, such as
// the Morton order below, and form 64-token blocks. Each query block scores every key block by its
// mean query against the block's mean key and routes the blocks above mean + tau std of its row,
// from a diagonal key covariance, plus its own block and both neighbors. Routed blocks are
// computed exactly; every other block contributes through its mean key, scored against each real
// query and weighted by the block's length, with its mean value. Both feed one online softmax.
//
// Sol-Attn is NVlabs' Sana Sol-Engine's training-free sparse attention (Apache-2.0), an algorithmic
// reference: no Sol-Engine source is copied. The attention kernel is derived from Apple MLX's
// STEEL attention sources (MLX 2165dc08d7b33258260aa849d39f087d50e62962; MIT, Copyright (c)
// 2024-25 Apple Inc.; see THIRD_PARTY_LICENSES.md), on the dense kernel's tiles and trimmed online
// softmax
// (attention.metal). CMake builds this file's metallib with MLX's default fast math (FLAGS
// -ffast-math).
#include <metal_stdlib>

#include "engine/kernels/attention_tiles.h"
#include "engine/kernels/sparse_attention.h"

using namespace metal;
using namespace kinomtl::kernels::sparse_attention;

constant uint HEADS [[function_constant(kHeadsConstant)]];
constant uint SCORES [[function_constant(kScoresConstant)]];
constant uint VARIANCE [[function_constant(kVarianceConstant)]];
constant uint FIRST_ORDER [[function_constant(kFirstOrderConstant)]];
// The attention compiles its token count in: one pipeline per count, and 1.5%
// faster at 30,576 tokens than reading it at run time. The other kernels read it.
constant uint TOKENS [[function_constant(kTokensConstant)]];

namespace {

// The selection key of key block b, scored `score`, in routing row `row`: an unsigned integer in
// the order of the score's float value, with the row's own block and both neighbors above every
// score.
inline uint routing_key(float score, int row, int b) {
    if (abs(row - b) <= 1) {
        return 0xFFFFFFFFu;
    }
    const uint bits = as_type<uint>(score);
    return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}

// erf(x) for x >= 0, which Metal does not provide, to about 3e-7 relative error: its Taylor series
// below 0.5, where 1 - (something near 1) would cancel, and Abramowitz and Stegun 7.1.26
// (absolute error 1.5e-7) above.
inline float erf_nonnegative(float x) {
    if (x < 0.5f) {
        const float x2 = x * x;
        const float series =
            1.0f +
            x2 * (-1.0f / 3.0f +
                  x2 * (1.0f / 10.0f + x2 * (-1.0f / 42.0f + x2 * (1.0f / 216.0f - x2 / 1320.0f))));
        return 1.1283791670955126f * x * series;
    }
    const float t = 1.0f / (1.0f + 0.3275911f * x);
    const float poly =
        t * (0.254829592f +
             t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return 1.0f - poly * metal::exp(-x * x);
}

}  // namespace

// One thread per token of a frames x height x width raster grid and the tokens after it: the
// routing order along a 3-D Morton curve. Bit i of a token's frame, row and column lands at bits
// 3 i, 3 i + 1 and 3 i + 2 of its code, so on a grid whose sides are multiples of 4 each run of 64
// tokens is a 4x4x4 cube. A grid token's position is the count of grid tokens with lower codes:
// for each 1-bit of its code, those sharing the code above that bit with a 0 at it fill a box,
// counted as the product of the box's overlap with the grid along each axis. The token writes its
// raster index there; a token after the grid keeps its place.
[[kernel]] void morton_order(device uint* order [[buffer(kOrder)]],
                             constant OrderParams& p [[buffer(kParams)]],
                             uint t [[thread_position_in_grid]]) {
    if (t >= p.tokens) {
        return;
    }
    const uint plane = p.height * p.width;
    if (t >= p.frames * plane) {
        order[t] = t;
        return;
    }
    const uint size[3] = {p.frames, p.height, p.width};
    const uint cell[3] = {t / plane, (t / p.width) % p.height, t % p.width};
    const uint code_bits = 3u * min(p.bits, uint(kMaxGridBits));
    uint position = 0u;
    for (uint j = 0u; j < code_bits; j++) {
        const uint axis = j % 3u;
        const uint bit = j / 3u;
        if (((cell[axis] >> bit) & 1u) == 0u) {
            continue;
        }
        uint count = 1u;
        for (uint a = 0u; a < 3u; a++) {
            // Axis a's coordinate bits below code bit j are free; the ones above it are the
            // token's, and the bit at it, on its own axis, is 0.
            const uint free_bits = (j + 2u - a) / 3u;
            const uint fixed = a == axis ? free_bits + 1u : free_bits;
            const uint low = (cell[a] >> fixed) << fixed;
            const uint high = min(low + (1u << free_bits), size[a]);
            count *= high > low ? high - low : 0u;
        }
        position += count;
    }
    order[position] = t;
}

// One thread per (8 columns, block, tensor) of q, k or v: the block's routing rows read from their
// input rows and copied in routing order, and each column summed in FP32 in row order for the
// block's mean, kept in FP32 for the queries and rounded once to FP16 for the keys and values.
// Reads coalesce across a row's columns. With VARIANCE, the keys also give each column's population
// variance within the block, for the error-ranked routing, from sums of differences to the block's
// first key: they stay small, so the variance does not cancel. It is stored in FP16, saturating: a
// key column spread past FP16's range only ever ranks its block higher.
[[kernel]] void sparse_attention_prepare(
    const device half* q [[buffer(kQueries)]], const device half* k [[buffer(kKeys)]],
    const device half* v [[buffer(kValues)]], const device uint* order [[buffer(kOrder)]],
    device half* routed_q [[buffer(kRoutedQueries)]], device half* routed_k [[buffer(kRoutedKeys)]],
    device half* routed_v [[buffer(kRoutedValues)]],
    device float* query_means [[buffer(kQueryMeans)]], device half* key_means [[buffer(kKeyMeans)]],
    device half* value_means [[buffer(kValueMeans)]],
    device half* key_variances [[buffer(kKeyVariances)]], constant Params& p [[buffer(kParams)]],
    uint3 gid [[thread_position_in_grid]]) {
    constexpr int D = kHeadDim;
    const int LDT = int(HEADS) * D;
    const int NB = min(int(p.blocks), int(kMaxBlocks));
    const int c0 = int(gid.x) * int(kPrepareColumns);
    const int b = int(gid.y);
    const uint w = gid.z;
    if (c0 >= LDT || b >= NB || w > 2u) {
        return;
    }
    const device half* src = w == 0u ? q : (w == 1u ? k : v);
    device half* dst = w == 0u ? routed_q : (w == 1u ? routed_k : routed_v);
    const int tokens = int(p.tokens);
    const int start = b * int(kBlock);
    const int len = min(int(kBlock), tokens - start);
    const bool spread = VARIANCE != 0u && w == 1u;
    float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float shift[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float d1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float d2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (spread) {
        const device half* first = src + min(int(order[start]), tokens - 1) * LDT + c0;
        for (int i = 0; i < 8; i++) {
            shift[i] = float(first[i]);
        }
    }
    for (int r = 0; r < len; r++) {
        const int t = start + r;
        const device half* row = src + min(int(order[t]), tokens - 1) * LDT + c0;
        const half4 lo = *reinterpret_cast<const device half4*>(row);
        const half4 hi = *reinterpret_cast<const device half4*>(row + 4);
        for (int i = 0; i < 4; i++) {
            s[i] += float(lo[i]);
            s[i + 4] += float(hi[i]);
        }
        if (spread) {
            for (int i = 0; i < 4; i++) {
                const float a = float(lo[i]) - shift[i];
                const float c = float(hi[i]) - shift[i + 4];
                d1[i] += a;
                d2[i] += a * a;
                d1[i + 4] += c;
                d2[i + 4] += c * c;
            }
        }
        device half* d = dst + t * LDT + c0;
        *reinterpret_cast<device half4*>(d) = lo;
        *reinterpret_cast<device half4*>(d + 4) = hi;
    }
    const int o = ((c0 / D) * NB + b) * D + (c0 % D);
    for (int i = 0; i < 8; i++) {
        const float mean = s[i] / float(len);
        if (w == 0u) {
            query_means[o + i] = mean;
        } else if (w == 1u) {
            key_means[o + i] = half(mean);
            if (spread) {
                const float offset = d1[i] / float(len);
                const float variance = max(d2[i] / float(len) - offset * offset, 0.0f);
                key_variances[o + i] = half(min(variance, 65504.0f));
            }
        } else {
            value_means[o + i] = half(mean);
        }
    }
}

// One threadgroup of 128 threads per head, one per dimension: the key means' center over the
// blocks and their population variance about it, in FP32, from which the threshold takes each
// row's score mean and variance.
[[kernel]] void sparse_attention_key_statistics(const device half* key_means [[buffer(kKeyMeans)]],
                                                device float* statistics [[buffer(kKeyStatistics)]],
                                                constant Params& p [[buffer(kParams)]],
                                                uint d [[thread_position_in_threadgroup]],
                                                uint head [[threadgroup_position_in_grid]]) {
    constexpr int D = kHeadDim;
    const int NB = min(int(p.blocks), int(kMaxBlocks));
    const device half* means = key_means + int(head) * NB * D + int(d);
    float sum = 0.0f;
    for (int b = 0; b < NB; b++) {
        sum += float(means[b * D]);
    }
    const float center = sum * p.inverse_blocks;
    float squares = 0.0f;
    for (int b = 0; b < NB; b++) {
        const float offset = float(means[b * D]) - center;
        squares += offset * offset;
    }
    statistics[int(head) * 2 * D + int(d)] = center;
    statistics[(int(head) * 2 + 1) * D + int(d)] = squares * p.inverse_blocks;
}

// One threadgroup of eight SIMD groups per (8 routing rows, head). Each row's score of every key
// block is its mean query times the block's mean key in FP32, in log2 units; its limit is mean +
// tau std of its scores, with the mean and the variance from the key statistics' center and
// per-dimension variance, a diagonal covariance; and its count is the blocks above the limit with
// its own block and both neighbors. With SCORES it writes the scores, on which the selection
// routes exactly those blocks.
[[kernel]] void sparse_attention_threshold(
    const device float* query_means [[buffer(kQueryMeans)]],
    const device half* key_means [[buffer(kKeyMeans)]],
    const device float* statistics [[buffer(kKeyStatistics)]],
    device uint* counts [[buffer(kCounts)]], device float* scores [[buffer(kScores)]],
    constant Params& p [[buffer(kParams)]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    constexpr int D = kHeadDim;
    constexpr int R = kThresholdRows;
    constexpr int THREADS = kRoutingThreads;
    constexpr int SIMD_GROUPS = THREADS / 32;
    static_assert(SIMD_GROUPS == R, "one SIMD group forms each row's limit");
    const int NB = min(int(p.blocks), int(kMaxBlocks));
    const int head = int(group.y);
    const int row0 = int(group.x) * R;

    threadgroup float queries[R][D];
    threadgroup float limits[R];
    threadgroup uint group_counts[R][SIMD_GROUPS];

    for (int i = int(tid); i < R * D; i += THREADS) {
        const int row = min(row0 + i / D, NB - 1);
        queries[i / D][i % D] = query_means[(head * NB + row) * D + i % D];
    }
    {
        const int row = min(row0 + int(sg), NB - 1);
        const device float* query = query_means + (head * NB + row) * D;
        const device float* center = statistics + head * 2 * D;
        const device float* spread = center + D;
        float mean_term = 0.0f;
        float variance_term = 0.0f;
        for (int d = int(lane); d < D; d += 32) {
            const float x = query[d];
            mean_term += x * center[d];
            variance_term += x * x * spread[d];
        }
        const float raw_mean = simd_sum(mean_term);
        const float raw_variance = simd_sum(variance_term);
        if (lane == 0u) {
            const float variance = max(raw_variance, 0.0f) * p.log2_scale_squared;
            limits[sg] = raw_mean * p.log2_scale + p.tau * sqrt(variance + p.variance_epsilon);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint routed[R];
    for (int r = 0; r < R; r++) {
        routed[r] = 0u;
    }
    for (int b = int(tid); b < NB; b += THREADS) {
        const device half4* key =
            reinterpret_cast<const device half4*>(key_means + (head * NB + b) * D);
        float dot[R];
        for (int r = 0; r < R; r++) {
            dot[r] = 0.0f;
        }
        for (int d4 = 0; d4 < D / 4; d4++) {
            const float4 kv = float4(key[d4]);
            for (int r = 0; r < R; r++) {
                const float4 qv = *reinterpret_cast<const threadgroup float4*>(&queries[r][4 * d4]);
                dot[r] += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            }
        }
        for (int r = 0; r < R; r++) {
            const int row = row0 + r;
            if (row >= NB) {
                continue;
            }
            const float score = dot[r] * p.log2_scale;
            routed[r] += (abs(row - b) <= 1 || score > limits[r]) ? 1u : 0u;
            if (SCORES != 0u) {
                scores[(head * NB + row) * NB + b] = score;
            }
        }
    }
    for (int r = 0; r < R; r++) {
        const uint total = simd_sum(routed[r]);
        if (lane == 0u) {
            group_counts[r][sg] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(R) && row0 + int(tid) < NB) {
        uint total = 0u;
        for (int s = 0; s < SIMD_GROUPS; s++) {
            total += group_counts[tid][s];
        }
        counts[head * NB + row0 + int(tid)] = total;
    }
}

// One SIMD group per (query block, head), four to a threadgroup, scoring every fourth query of
// the block: tokens 0, 4, ..., 60. For each scored query q and every key block b it estimates the
// weight error that b's mean key and mean value leave as b's stand-in (OpenAttention's Gaussian
// estimate, arXiv 2610.30951),
//
//   e_qb = n_b exp(z + s2 / 2) erf(sqrt(s2 / 2)),
//   z = q . kmean_b / sqrt(128),  s2 = sum_d q_d^2 kvar_bd / 128,
//
// with kvar the block's per-dimension key variance, divides it by the query's estimated row mass
// m_q = sum_b n_b exp(z + s2 / 2), and writes log sum_q (e_qb / m_q) over the block's scored
// queries as block b's score in the query block's row. A first pass over the key blocks
// accumulates each query's row mass; a second recomputes the two products and sums the ratios per
// key block. Every ratio is at most 1, so a block's sum over its 16 scored queries cannot overflow
// and is taken directly, without a running maximum. A block whose 16 ratios all underflow FP32,
// under e^-87 of the row, ties at the lowest score. A quarter of the queries ranks the key blocks
// nearly as well as all of them at a quarter of the cost.
//
// The products run transposed, eight key blocks by eight queries a fragment. A SIMD group holds its
// 16 queries in registers and reads each block's mean key and key variance straight from device
// memory, 32 consecutive dimensions a thread, the contraction's dimensions permuted alike in both
// operands: no threadgroup memory, no barrier, and a block's sum over the 16 queries in two
// shuffles. At 30,576 tokens, staging the means and variances in threadgroup memory for two SIMD
// groups of eight queries each took 30% longer (38 waits against 10), and 16 blocks a chunk
// instead of 8 spilled 64 bytes and took 13% longer.
[[kernel]] void sparse_attention_error_scores(
    const device half* q [[buffer(kRoutedQueries)]], const device half* kmean [[buffer(kKeyMeans)]],
    const device half* kvar [[buffer(kKeyVariances)]], device float* scores [[buffer(kScores)]],
    constant Params& p [[buffer(kParams)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    using namespace kinomtl::kernels::attention_tiles;
    constexpr int BLOCK = kBlock;
    constexpr int STRIDE = 4;
    constexpr short D = kHeadDim;
    constexpr short TD = D / 8;
    const int LDT = int(HEADS) * D;
    const int tokens = int(p.tokens);
    const int NB = min(int(p.blocks), int(kMaxBlocks));

    const ushort lane = ushort(thread_index_in_simdgroup);
    const int row_block =
        int(threadgroup_position_in_grid.x) * kScoreBlocks + int(simdgroup_index_in_threadgroup);
    const int head = int(threadgroup_position_in_grid.y);
    if (row_block >= NB) {
        return;
    }

    const short qid = short(lane / 4);
    const short sm = (qid & 4) + ((lane / 2) % 4);
    const short sn = (qid & 2) * 2 + (lane % 2) * 2;

    // k-step dd's column c is dimension 32 (c / 2) + 2 dd + c % 2 in both operands. A thread holds
    // block row sm's dimensions 32 (sn / 2) + 2 dd and the next, and of the query operand, row sm
    // of k-step dd for queries 8 t + sn and the next: tile t's queries are the block's scored
    // queries 8 t to 8 t + 7. A query past the end reads the first query, inside the input, and
    // adds nothing.
    half2 qt[2][TD];
    bool q_valid[2][2];
    {
        const int d_base = 32 * (sm / 2) + (sm % 2);
        STEEL_PRAGMA_UNROLL
        for (short t = 0; t < 2; t++) {
            const device half* rows[2];
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < 2; jj++) {
                const int token = row_block * BLOCK + STRIDE * (8 * t + sn + jj);
                q_valid[t][jj] = token < tokens;
                rows[jj] = q + (q_valid[t][jj] ? token : 0) * LDT + head * D + d_base;
            }
            STEEL_PRAGMA_UNROLL
            for (short dd = 0; dd < TD; dd++) {
                qt[t][dd] = half2(rows[0][2 * dd], rows[1][2 * dd]);
            }
        }
    }

    const float scale = metal::rsqrt(float(D));
    const float scale2 = 1.0f / float(D);
    const float log_full = metal::log(float(BLOCK));
    const float log_last = metal::log(float(p.last_length));
    // A finite stand-in for minus infinity: exp of it minus any score is 0.
    constexpr float lowest = -3.4028234663852886e+38F;

    // This thread's part of each of its four queries' row mass, as a running maximum and the sum
    // against it; after the first pass, the log of the whole row mass.
    float row_max[2][2], row_sum[2][2], row_lse[2][2];
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < 2; t++) {
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < 2; jj++) {
            row_max[t][jj] = lowest;
            row_sum[t][jj] = 0.0f;
            row_lse[t][jj] = 0.0f;
        }
    }

    for (int pass = 0; pass < 2; pass++) {
        // Eight key blocks a chunk: z and s2 for block c0 + sm against the thread's four queries.
        // A block past the end reads the last block and counts for nothing.
        for (int c0 = 0; c0 < NB; c0 += 8) {
            const int b = c0 + sm;
            const int b_read = min(b, NB - 1);
            const device half* mean_row = kmean + (head * NB + b_read) * D + 32 * (sn / 2);
            const device half* var_row = kvar + (head * NB + b_read) * D + 32 * (sn / 2);
            mma_frag_t z[2], v[2];
            STEEL_PRAGMA_UNROLL
            for (short t = 0; t < 2; t++) {
                z[t] = mma_frag_t(0);
                v[t] = mma_frag_t(0);
            }
            STEEL_PRAGMA_UNROLL
            for (short g = 0; g < 4; g++) {
                const uint4 means = *reinterpret_cast<const device uint4*>(mean_row + 8 * g);
                const uint4 vars = *reinterpret_cast<const device uint4*>(var_row + 8 * g);
                STEEL_PRAGMA_UNROLL
                for (short s = 0; s < 4; s++) {
                    mma_frag_t mean = float2(as_type<half2>(means[s]));
                    mma_frag_t var = float2(as_type<half2>(vars[s]));
                    STEEL_PRAGMA_UNROLL
                    for (short t = 0; t < 2; t++) {
                        mma_frag_t qf = float2(qt[t][4 * g + s]);
                        mma_frag_t q2 = qf * qf;
                        mma_fragment(z[t], mean, qf, z[t]);
                        mma_fragment(v[t], var, q2, v[t]);
                    }
                }
            }

            const float log_n = b == NB - 1 ? log_last : log_full;
            if (pass == 0) {
                STEEL_PRAGMA_UNROLL
                for (short t = 0; t < 2; t++) {
                    STEEL_PRAGMA_UNROLL
                    for (short jj = 0; jj < 2; jj++) {
                        const bool live = q_valid[t][jj] && b < NB;
                        const float s2 = metal::max(v[t][jj], 0.0f) * scale2;
                        const float mass = live ? log_n + z[t][jj] * scale + 0.5f * s2 : lowest;
                        const float m = metal::max(row_max[t][jj], mass);
                        const float added = live ? fast::exp(mass - m) : 0.0f;
                        row_sum[t][jj] = row_sum[t][jj] * fast::exp(row_max[t][jj] - m) + added;
                        row_max[t][jj] = m;
                    }
                }
            } else {
                // e_qb / m_q summed over the thread's four queries, then over the block's 16: the
                // threads holding block row sm differ in lane bits 0 and 3.
                float e = 0.0f;
                STEEL_PRAGMA_UNROLL
                for (short t = 0; t < 2; t++) {
                    STEEL_PRAGMA_UNROLL
                    for (short jj = 0; jj < 2; jj++) {
                        const float s2 = metal::max(v[t][jj], 0.0f) * scale2;
                        const float mass = log_n + z[t][jj] * scale + 0.5f * s2;
                        const float spread =
                            metal::max(erf_nonnegative(metal::sqrt(0.5f * s2)), 1.0e-30f);
                        e += q_valid[t][jj] ? fast::exp(mass - row_lse[t][jj]) * spread : 0.0f;
                    }
                }
                e += simd_shuffle_xor(e, ushort(1));
                e += simd_shuffle_xor(e, ushort(8));
                if (sn == 0 && b < NB) {
                    scores[(head * NB + row_block) * NB + b] = e > 0.0f ? fast::log(e) : lowest;
                }
            }
        }

        if (pass == 0) {
            // Merge the eight threads that hold one query's row: lane bits 1, 2 and 4.
            STEEL_PRAGMA_UNROLL
            for (short t = 0; t < 2; t++) {
                STEEL_PRAGMA_UNROLL
                for (short jj = 0; jj < 2; jj++) {
                    float row_m = row_max[t][jj];
                    float row_s = row_sum[t][jj];
                    STEEL_PRAGMA_UNROLL
                    for (short step = 0; step < 3; step++) {
                        const ushort bit =
                            step == 0 ? ushort(2) : (step == 1 ? ushort(4) : ushort(16));
                        const float other_m = simd_shuffle_xor(row_m, bit);
                        const float other_s = simd_shuffle_xor(row_s, bit);
                        const float m = metal::max(row_m, other_m);
                        row_s = row_s * fast::exp(row_m - m) + other_s * fast::exp(other_m - m);
                        row_m = m;
                    }
                    row_lse[t][jj] = row_s > 0.0f ? row_m + fast::log(row_s) : 0.0f;
                }
            }
        }
    }
}

// One threadgroup of four SIMD groups per (32 key dimensions, head): the head's shared first-order
// matrix in FP32 (PISA's shared H, arXiv 2602.01077),
//
//   G[d][e] = (1 / sqrt(128)) (1 / blocks) sum_t (k_t[d] - kmean_b(t)[d]) v_t[e],
//
// the mean over key blocks of each block's sum of (k - kmean)^T v, with the attention scores'
// 1 / sqrt(128) folded in. Keys are centered on the stored block means that stand in for unrouted
// blocks. Each SIMD group accumulates eight rows d of G over every token in a fixed order, so the
// result does not depend on scheduling. A threadgroup stages its 32 key dimensions, centered, and
// all 128 value dimensions of every 16 tokens; at 30,576 tokens that took 4% less time than
// staging 32 value dimensions and all 128 key dimensions, which centered every key dimension in
// each of a head's four threadgroups. Reading the next tile's inputs before the multiplies took
// 112 registers and 37% longer, or under a 512-thread cap 104 registers and 3% longer.
[[kernel]] void sparse_attention_first_order_matrix(
    const device half* k [[buffer(kRoutedKeys)]], const device half* v [[buffer(kRoutedValues)]],
    const device half* kmean [[buffer(kKeyMeans)]], device float* gmat [[buffer(kFirstOrder)]],
    constant Params& p [[buffer(kParams)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    using namespace kinomtl::kernels::attention_tiles;
    constexpr int BLOCK = kBlock;
    constexpr int BT = 16;
    constexpr int SLAB = kMatrixSlab;
    constexpr short D = kHeadDim;
    constexpr short LDK = BT + 4;
    constexpr short LDV = D + 4;
    constexpr short TD = D / 8;
    static_assert(BLOCK % BT == 0, "a token tile stays in one block");
    const int LDT = int(HEADS) * D;
    const int tokens = int(p.tokens);
    const int NB = min(int(p.blocks), int(kMaxBlocks));

    const ushort lane = ushort(thread_index_in_simdgroup);
    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const uint tid = thread_index_in_threadgroup;
    const int d0 = int(threadgroup_position_in_grid.x) * SLAB;
    const int head = int(threadgroup_position_in_grid.y);

    // Centered key tile transposed (32 dimensions by 16 tokens) and value tile (16 tokens by 128
    // dimensions), both in FP32.
    threadgroup float kt[SLAB * LDK];
    threadgroup float vs[BT * LDV];

    const short qid = short(lane / 4);
    const short sm = (qid & 4) + ((lane / 2) % 4);
    const short sn = (qid & 2) * 2 + (lane % 2) * 2;
    const short tm = 8 * short(sg);

    // Staging: thread i moves 4 key dimensions of token i % 16, with their block mean, and 16
    // value dimensions of token i / 8, in half4 loads; a token past the end reads nothing, from an
    // address inside the input.
    const int k_token = int(tid % BT);
    const int k_dim = int(tid / BT) * 4;
    const int v_token = int(tid / 8);
    const int v_dim = int(tid % 8) * 16;

    RowTile<1> Atile;
    RowTile<TD> Btile;
    RowTile<TD> Gtile;
    Gtile.clear();

    for (int t0 = 0; t0 < tokens; t0 += BT) {
        const int b = t0 / BLOCK;
        const int kt_row = t0 + k_token;
        const int vs_row = t0 + v_token;
        float4 k_regs;
        {
            const bool live = kt_row < tokens;
            const float4 key = float4(*reinterpret_cast<const device half4*>(
                k + (live ? kt_row : 0) * LDT + head * D + d0 + k_dim));
            const float4 mean = float4(
                *reinterpret_cast<const device half4*>(kmean + (head * NB + b) * D + d0 + k_dim));
            k_regs = live ? key - mean : float4(0.0f);
        }
        float v_regs[16];
        {
            const bool live = vs_row < tokens;
            const device half* value_row = v + (live ? vs_row : 0) * LDT + head * D + v_dim;
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 4; i++) {
                const float4 value =
                    float4(*reinterpret_cast<const device half4*>(value_row + 4 * i));
                const float4 kept = live ? value : float4(0.0f);
                STEEL_PRAGMA_UNROLL
                for (short c = 0; c < 4; c++) {
                    v_regs[4 * i + c] = kept[c];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 4; i++) {
            kt[(k_dim + i) * LDK + k_token] = k_regs[i];
        }
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 16; i++) {
            vs[v_token * LDV + v_dim + i] = v_regs[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        STEEL_PRAGMA_UNROLL
        for (short tk = 0; tk < BT / 8; tk++) {
            simdgroup_barrier(mem_flags::mem_none);
            Atile.load(&kt[(tm + sm) * LDK + tk * 8 + sn]);
            Btile.load(&vs[(tk * 8 + sm) * LDV + sn]);
            simdgroup_barrier(mem_flags::mem_none);
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < TD; j++) {
                mma_fragment(Gtile.frag_at(j), Atile.frag_at(0), Btile.frag_at(j),
                             Gtile.frag_at(j));
            }
        }
    }

    // A thread holds row d = d0 + tm + sm, columns e = 8 j + sn and the next.
    const float factor = metal::rsqrt(float(D)) / float(NB);
    const int d = d0 + tm + sm;
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < TD; j++) {
        *reinterpret_cast<device float2*>(gmat + (head * D + d) * D + j * 8 + sn) =
            Gtile.frag_at(j) * factor;
    }
}

// One threadgroup of eight SIMD groups per (128 routing-order queries, head): qg = q G in FP32 for
// each query, with G the head's shared first-order matrix (rows over the contraction dimension);
// the attention adds qg times each row's unrouted weight. Each SIMD group holds 16 columns of G in
// registers, rounded to FP16 and saturating, and multiplies every
// query of the threadgroup against them, two 8-query tiles at a time, reading the queries straight
// from device memory: no threadgroup memory and no barriers. At 30,576 tokens that takes a third
// of the time staging G in threadgroup memory for every 64 queries took (it spilled 400 bytes).
// Measured at 64 queries a threadgroup, G in FP32 registers spilled 224 bytes and took 2.9 times
// as long, and four tiles at a time spilled 80 bytes and took 1.7 times as long; 64 queries a
// threadgroup took 5% longer than 128, and 256 no less. The attention could form q G itself, from
// its own staged queries, but such an epilogue measured 7% slower at 30,576 tokens, where
// adding a precomputed q G costs nothing measurable.
[[kernel]] void sparse_attention_first_order_product(
    const device half* q [[buffer(kRoutedQueries)]],
    const device float* gmat [[buffer(kFirstOrder)]], device float* qg [[buffer(kQueryFirstOrder)]],
    constant Params& p [[buffer(kParams)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    using namespace kinomtl::kernels::attention_tiles;
    constexpr int BQ = kProductQueries;
    constexpr short D = kHeadDim;
    constexpr short TD = D / 8;
    constexpr short TILES = 2;
    const int LDT = int(HEADS) * D;
    const int tokens = int(p.tokens);

    const ushort lane = ushort(thread_index_in_simdgroup);
    const int q_start = int(threadgroup_position_in_grid.x) * BQ;
    const int head = int(threadgroup_position_in_grid.y);

    const short qid = short(lane / 4);
    const short sm = (qid & 4) + ((lane / 2) % 4);
    const short sn = (qid & 2) * 2 + (lane % 2) * 2;
    // A thread holds columns e = e0 + 8 j + sn and the next, of G's rows d = 8 ik + sm and of the
    // queries' q G.
    const int e0 = 16 * int(simdgroup_index_in_threadgroup);

    half2 g_frags[TD][2];
    {
        const device float* g_src = gmat + head * D * D + sm * D + e0 + sn;
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TD; ik++) {
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < 2; j++) {
                const float2 g =
                    *reinterpret_cast<const device float2*>(g_src + 8 * ik * D + 8 * j);
                g_frags[ik][j] = half2(metal::clamp(g, -65504.0f, 65504.0f));
            }
        }
    }

    // A query past the end reads the first query, inside the input, and stores nothing.
    for (short t0 = 0; t0 < BQ / 8; t0 += TILES) {
        if (q_start + 8 * t0 >= tokens) {
            break;
        }
        mma_frag_t u[TILES][2];
        const device half* q_rows[TILES];
        STEEL_PRAGMA_UNROLL
        for (short t = 0; t < TILES; t++) {
            const int row = q_start + 8 * (t0 + t) + sm;
            q_rows[t] = q + (row < tokens ? row : 0) * LDT + head * D + sn;
            u[t][0] = mma_frag_t(0);
            u[t][1] = mma_frag_t(0);
        }
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TD; ik++) {
            STEEL_PRAGMA_UNROLL
            for (short t = 0; t < TILES; t++) {
                mma_frag_t a = float2(*reinterpret_cast<const device half2*>(q_rows[t] + 8 * ik));
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < 2; j++) {
                    mma_frag_t b = float2(g_frags[ik][j]);
                    mma_fragment(u[t][j], a, b, u[t][j]);
                }
            }
        }
        STEEL_PRAGMA_UNROLL
        for (short t = 0; t < TILES; t++) {
            const int row = q_start + 8 * (t0 + t) + sm;
            if (row < tokens) {
                device float* dst = qg + row * LDT + head * D + e0 + sn;
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < 2; j++) {
                    *reinterpret_cast<device float2*>(dst + 8 * j) = u[t][j];
                }
            }
        }
    }
}

// One threadgroup of 256 threads per routing row (query block, head). It keeps the row's count and
// chooses which key blocks fill it: the query block's own block and both neighbors, then the
// highest scores, equal scores going to the lower block. A radix select over the scores' order-
// preserving integer keys finds the count-th largest key 8 bits at a time; every thread then counts
// its contiguous range's keys above and equal to it, and an exclusive scan of those counts places
// each block. The row's list holds its routed blocks in ascending order, then the rest in
// ascending order, and its bit words mark the routed blocks.
[[kernel]] void sparse_attention_select(
    const device float* scores [[buffer(kScores)]], const device uint* counts [[buffer(kCounts)]],
    device ushort* lists [[buffer(kLists)]], device uint* routed_bits [[buffer(kWords)]],
    constant Params& p [[buffer(kParams)]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    constexpr int THREADS = kRoutingThreads;
    constexpr int SIMD_GROUPS = THREADS / 32;
    constexpr int RADIX = 256;
    static_assert(THREADS == RADIX, "one histogram bin a thread");
    const int NB = min(int(p.blocks), int(kMaxBlocks));
    const int NW = (NB + int(kWordBits) - 1) / int(kWordBits);
    const int SPAN = (NB + THREADS - 1) / THREADS;
    const int row = int(group.x);
    const int head = int(group.y);
    const int route_row = head * NB + row;
    const device float* row_scores = scores + route_row * NB;
    const int first = min(int(tid) * SPAN, NB);
    const int last = min(first + SPAN, NB);
    const uint count = clamp(counts[route_row], 1u, uint(NB));

    threadgroup atomic_uint histogram[RADIX];
    threadgroup atomic_uint words[kMaxWords];
    threadgroup uint group_above[SIMD_GROUPS];
    threadgroup uint group_equal[SIMD_GROUPS];
    threadgroup uint chosen_digit;
    threadgroup uint chosen_need;

    for (int w = int(tid); w < NW; w += THREADS) {
        atomic_store_explicit(&words[w], 0u, memory_order_relaxed);
    }

    // The count-th largest key: each round fixes 8 more bits of its prefix and how many keys with
    // that prefix are still to be taken.
    uint prefix = 0u;
    uint mask = 0u;
    uint need = count;
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&histogram[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int b = first; b < last; b++) {
            const uint key = routing_key(row_scores[b], row, b);
            if ((key & mask) == prefix) {
                atomic_fetch_add_explicit(&histogram[(key >> uint(shift)) & 0xFFu], 1u,
                                          memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            // Lane l holds digits 8 l to 8 l + 7; the keys above a lane's digits are the sums of
            // the lanes above it.
            uint bins[8];
            uint lane_total = 0u;
            for (int i = 0; i < 8; i++) {
                bins[i] =
                    atomic_load_explicit(&histogram[8 * lane + uint(i)], memory_order_relaxed);
                lane_total += bins[i];
            }
            const uint reversed = simd_shuffle(lane_total, ushort(31u - lane));
            const uint below_reversed = simd_prefix_exclusive_sum(reversed);
            uint above = simd_shuffle(below_reversed, ushort(31u - lane));
            if (above < need && above + lane_total >= need) {
                for (int i = 7; i >= 0; i--) {
                    if (above + bins[i] >= need) {
                        chosen_digit = 8u * lane + uint(i);
                        chosen_need = need - above;
                        break;
                    }
                    above += bins[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= chosen_digit << uint(shift);
        mask |= 0xFFu << uint(shift);
        need = chosen_need;
    }
    const uint threshold = prefix;

    // Keys above the threshold are all taken, and the first `need` equal to it.
    uint above = 0u;
    uint equal = 0u;
    for (int b = first; b < last; b++) {
        const uint key = routing_key(row_scores[b], row, b);
        above += key > threshold ? 1u : 0u;
        equal += key == threshold ? 1u : 0u;
    }
    const uint above_in_group = simd_prefix_exclusive_sum(above);
    const uint equal_in_group = simd_prefix_exclusive_sum(equal);
    if (lane == 31u) {
        group_above[sg] = above_in_group + above;
        group_equal[sg] = equal_in_group + equal;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint above_before = above_in_group;
    uint equal_before = equal_in_group;
    for (int s = 0; s < int(sg); s++) {
        above_before += group_above[s];
        equal_before += group_equal[s];
    }

    device ushort* row_list = lists + route_row * NB;
    uint routed_before = above_before + min(equal_before, need);
    uint equal_seen = equal_before;
    for (int b = first; b < last; b++) {
        const uint key = routing_key(row_scores[b], row, b);
        bool routed = key > threshold;
        if (key == threshold) {
            routed = equal_seen < need;
            equal_seen++;
        }
        if (routed) {
            row_list[routed_before] = ushort(b);
            routed_before++;
            atomic_fetch_or_explicit(&words[b / 32], 1u << uint(b % 32), memory_order_relaxed);
        } else {
            row_list[count + uint(b) - routed_before] = ushort(b);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int w = int(tid); w < NW; w += THREADS) {
        routed_bits[route_row * NW + w] = atomic_load_explicit(&words[w], memory_order_relaxed);
    }
}

// One threadgroup of four SIMD groups per (32-query tile, head). Inputs are in routing order; row t
// of the output is stored at input row order[t]. The exact pass walks the query block's runs of
// consecutive routed key blocks, ascending, from its routing words; the centroid pass then scores
// every block's mean key with the routed blocks masked out, adds the block's log length, and uses
// the block's mean value. Both feed one
// online softmax, the dense kernel's trimmed one: scores stay unscaled until the exponent, so the
// centroid pass adds each log length in dot units, ln(n) sqrt(128). The exact pass runs first: it
// always holds the query's own block, so no row meets a fully masked tile before its running
// maximum is finite. The exact and centroid stages, full and partial, repeat one sequence on
// purpose: stage K and V with two barriers, Q K^T, a fix-up, the guarded online-softmax update,
// and P V, the steps from attention_tiles.h; each copy compiles to its own unrolled loop.
template <bool kMergedChunks>
[[kernel, max_total_threads_per_threadgroup(512)]] void sparse_attention(
    const device half* q [[buffer(kRoutedQueries)]], const device half* k [[buffer(kRoutedKeys)]],
    const device half* v [[buffer(kRoutedValues)]], const device half* kmean [[buffer(kKeyMeans)]],
    const device half* vmean [[buffer(kValueMeans)]],
    const device uint* routed_bits [[buffer(kWords)]], const device uint* order [[buffer(kOrder)]],
    const device float* qg [[buffer(kQueryFirstOrder)]], device half* out [[buffer(kOutput)]],
    constant Params& p [[buffer(kParams)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    using namespace kinomtl::kernels::attention_tiles;
    using T = half;
    constexpr int BQ = kQueryTile;
    constexpr short BK = 16;
    constexpr int WM = 4;
    constexpr int THREADS = WM * 32;
    constexpr int BLOCK = kBlock;
    constexpr short D = kHeadDim;
    constexpr short LDQ = D + 8;
    constexpr short LDK = BK + 8;
    constexpr short LDV = D + 8;
    constexpr int K_OFF = 0;
    constexpr int V_OFF = D * LDK;
    constexpr short TK = BK / 8;
    constexpr short TD = D / 8;
    constexpr short TILES_PER_BLOCK = BLOCK / BK;
    static_assert(BQ * LDQ <= V_OFF + BK * LDV, "the K and V tiles' memory holds the Q tile");
    const int LDT = int(HEADS) * D;
    const int tokens = int(TOKENS);
    const int NB = min((tokens + BLOCK - 1) / BLOCK, int(kMaxBlocks));
    const int NW = (NB + int(kWordBits) - 1) / int(kWordBits);
    const int NCHUNK = (NB + BK - 1) / BK;

    const ushort lane = ushort(thread_index_in_simdgroup);
    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const int qt = int(threadgroup_position_in_grid.x);
    const int head = int(threadgroup_position_in_grid.y);

    // Q is staged once and read into registers; the same memory then holds the K tile
    // (transposed) followed by the V tile.
    threadgroup T smem[V_OFF + BK * LDV];

    using QLoader = BlockLoader<T, BQ, D, LDQ, 1, THREADS>;
    // Two-add staging pointers, so each K store rebuilds its address. The one-add form (kOneAdd)
    // takes 15 instructions off a tile and the kernel 1.4 to 1.8% longer at 13,104 and 30,576
    // tokens: the wait moves to the Q K^T fragment loads after the tile's second barrier.
    using KLoader = SpreadKLoader<T, D, BK, LDK>;
    using VLoader = RowVLoader<T, D, BK, LDV>;

    const int q_start = qt * BQ;
    const short q_valid = short(min(BQ, tokens - q_start));
    const int route_row = head * NB + q_start / BLOCK;
    QLoader loader_q(q + q_start * LDT + head * D, LDT, &smem[0], sg, lane);
    if (q_valid < BQ) {
        loader_q.load_rows(q_valid);
    } else {
        loader_q.load_unsafe();
    }

    const short qid = short(lane / 4);
    const short sm = (qid & 4) + ((lane / 2) % 4);
    const short sn = (qid & 2) * 2 + (lane % 2) * 2;
    const short tm = 8 * short(sg);
    const short Qs_offset = (tm + sm) * LDQ + sn;
    const short Ks_offset = sm * LDK + sn;
    const short Vs_offset = sm * LDV + sn;

    vec<T, 2> q_frags[1][TD];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for (short dd = 0; dd < TD; dd++) {
        q_frags[0][dd] = vec<T, 2>(smem[Qs_offset + dd * 8], smem[Qs_offset + dd * 8 + 1]);
    }

    const float scale = M_LOG2E_F / sqrt(float(D));
    constexpr float neg_inf = -3.4028234663852886e+38F;

    OperandTiles<1, TK> operands;
    RowTile<TK> Stile[1];
    RowTile<TD> Otile[1];
    Otile[0].clear();
    float max_score[1] = {neg_inf};
    float sum_score[1] = {0.0f};
    // With FIRST_ORDER, this thread's part of its row's sum of e^(q . kmean_b / sqrt(128)) over the
    // unrouted blocks, each block's weight over its length, against the same running maximum.
    float first_order_weight = 0.0f;

    // Centroid pass over every block's mean key, 16 blocks per tile. It runs before the exact
    // pass, so the exact pass's tile loop is the last tile code before the epilogue: after the
    // exact pass it took 7,644 tokens 1.2 to 1.7% longer and the other sizes up to 0.2%. The
    // exact pass then rescales the first-order term's weight as the running maximum moves.
    //
    // The whole and partial chunks take one sequence after their two stagings (kMergedChunks) or
    // a copy each. The form sets how many spill reloads the register allocator leaves in the exact
    // pass's tile loop, where the call spends most of its time, a few tenths of a percent to 1.5%
    // each: with the first-order term, merged leaves one where two copies leave two at 1,344,
    // 5,376 and 30,576 tokens (one each at 7,644), 1.2 to 1.7% faster at 5,376 and 30,576 and
    // level at the other two; without it, two copies leave none and merged one at 7,644, 1.2 to
    // 1.4% slower there. So each pipeline takes its faster form, through two entry points: a
    // function constant choosing between both forms in one function reached neither allocation.
    {
        KLoader loader_k(kmean + head * NB * D, D, &smem[K_OFF], sg, lane);
        VLoader loader_v(vmean + head * NB * D, D, &smem[V_OFF], sg, lane);
        const device uint* words = routed_bits + route_row * NW;
        for (int c = 0; c < NCHUNK; c++) {
            const int c0 = c * BK;
            const short valid = short(min(int(BK), NB - c0));
            const uint word = words[c0 / 32] >> uint(c0 % 32);
            if (kMergedChunks) {
                if (valid == BK) {
                    loader_k.fetch();
                    loader_v.fetch();
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    loader_k.commit();
                    loader_v.commit();
                } else {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    loader_k.load_rows(valid);
                    loader_v.load_rows(valid);
                }
                Stile[0].clear();
                threadgroup_barrier(mem_flags::mem_threadgroup);

                score_tile<1, TD, TK, LDK>(Stile, q_frags, StagedAt<T>{smem, K_OFF + Ks_offset},
                                           operands);

                // Routed blocks were computed exactly, and a partial chunk lacks the blocks past
                // its end; every other mean key stands in for its whole block.
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < TK; j++) {
                    STEEL_PRAGMA_UNROLL
                    for (short jj = 0; jj < 2; jj++) {
                        const short col = sn + j * 8 + jj;
                        const bool skip = col >= valid || ((word >> uint(col)) & 1u) != 0u;
                        const float bias = (c0 + col == NB - 1) ? p.last_bias : p.full_bias;
                        Stile[0].frag_at(j)[jj] = skip ? neg_inf : Stile[0].frag_at(j)[jj] + bias;
                    }
                }

                fold_scores<false>(Stile[0], Otile[0], max_score[0], sum_score[0], scale,
                                   first_order_weight);

                if (FIRST_ORDER != 0u) {
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < TK; j++) {
                        STEEL_PRAGMA_UNROLL
                        for (short jj = 0; jj < 2; jj++) {
                            const bool last_block = c0 + sn + j * 8 + jj == NB - 1;
                            first_order_weight += Stile[0].frag_at(j)[jj] *
                                                  (last_block ? p.last_weight : p.full_weight);
                        }
                    }
                }

                accumulate_values<1, TD, TK, LDV>(Otile, Stile,
                                                  StagedAt<T>{smem, V_OFF + Vs_offset}, operands);
            } else {
                if (valid == BK) {
                    loader_k.fetch();
                    loader_v.fetch();
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    loader_k.commit();
                    loader_v.commit();
                    Stile[0].clear();
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    score_tile<1, TD, TK, LDK>(Stile, q_frags, StagedAt<T>{smem, K_OFF + Ks_offset},
                                               operands);

                    // Routed blocks were computed exactly; every other mean key stands in for its
                    // whole block.
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < TK; j++) {
                        STEEL_PRAGMA_UNROLL
                        for (short jj = 0; jj < 2; jj++) {
                            const short col = sn + j * 8 + jj;
                            const bool skip = ((word >> uint(col)) & 1u) != 0u;
                            const float bias = (c0 + col == NB - 1) ? p.last_bias : p.full_bias;
                            Stile[0].frag_at(j)[jj] =
                                skip ? neg_inf : Stile[0].frag_at(j)[jj] + bias;
                        }
                    }

                    fold_scores<false>(Stile[0], Otile[0], max_score[0], sum_score[0], scale,
                                       first_order_weight);

                    if (FIRST_ORDER != 0u) {
                        STEEL_PRAGMA_UNROLL
                        for (short j = 0; j < TK; j++) {
                            STEEL_PRAGMA_UNROLL
                            for (short jj = 0; jj < 2; jj++) {
                                const bool last_block = c0 + sn + j * 8 + jj == NB - 1;
                                first_order_weight += Stile[0].frag_at(j)[jj] *
                                                      (last_block ? p.last_weight : p.full_weight);
                            }
                        }
                    }

                    accumulate_values<1, TD, TK, LDV>(
                        Otile, Stile, StagedAt<T>{smem, V_OFF + Vs_offset}, operands);
                } else {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    loader_k.load_rows(valid);
                    loader_v.load_rows(valid);
                    Stile[0].clear();
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    score_tile<1, TD, TK, LDK>(Stile, q_frags, StagedAt<T>{smem, K_OFF + Ks_offset},
                                               operands);

                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < TK; j++) {
                        STEEL_PRAGMA_UNROLL
                        for (short jj = 0; jj < 2; jj++) {
                            const short col = sn + j * 8 + jj;
                            const bool skip = col >= valid || ((word >> uint(col)) & 1u) != 0u;
                            const float bias = (c0 + col == NB - 1) ? p.last_bias : p.full_bias;
                            Stile[0].frag_at(j)[jj] =
                                skip ? neg_inf : Stile[0].frag_at(j)[jj] + bias;
                        }
                    }

                    fold_scores<false>(Stile[0], Otile[0], max_score[0], sum_score[0], scale,
                                       first_order_weight);

                    if (FIRST_ORDER != 0u) {
                        STEEL_PRAGMA_UNROLL
                        for (short j = 0; j < TK; j++) {
                            STEEL_PRAGMA_UNROLL
                            for (short jj = 0; jj < 2; jj++) {
                                const bool last_block = c0 + sn + j * 8 + jj == NB - 1;
                                first_order_weight += Stile[0].frag_at(j)[jj] *
                                                      (last_block ? p.last_weight : p.full_weight);
                            }
                        }
                    }

                    accumulate_values<1, TD, TK, LDV>(
                        Otile, Stile, StagedAt<T>{smem, V_OFF + Vs_offset}, operands);
                }
            }
            loader_k.next();
            loader_v.next();
        }
    }

    // Exact pass over the routed key blocks, in whole 16-key tiles: every block's four, and a last
    // block shorter than a full one its own whole tiles. A remainder of fewer than 16 keys, when
    // the tokens leave one, is the last block's and is folded in before the loop, staged as the
    // dense kernel stages its tail: after the loop it left three spill reloads in the loop and 19
    // stack spill instructions in the kernel, and 7,644 tokens 1.1 to 1.4% slower than first, where
    // the output changes by rounding only. Masked tiles inside the loop crowded its registers: the
    // builds that carried them reloaded spilled query fragments inside the Q K^T multiplies every
    // key tile, about 5% of the call. The pass streams each run of consecutive routed blocks as one
    // stretch of tiles, found by bit scans of the row's routing words, a device read per 32 blocks:
    // each re-entry of the tile loop cost about 4% of the pass, measured against the dense kernel
    // with every block routed, and at tau 1 a run averages about two blocks. A run list from the
    // selection, read from device memory, spilled into the multiply runs; staged in threadgroup
    // memory, it cost a threadgroup a core and 9%: a core's 64 KB of threadgroup memory holds four
    // of this kernel's with 768 bytes each to spare, counting the 40 bytes a thread it spills
    // there.
    {
        const device uint* row_words = routed_bits + route_row * NW;
        const short last_tiles = short((tokens - (NB - 1) * BLOCK) / BK);
        if (tokens % BK != 0 && ((row_words[(NB - 1) / 32] >> uint((NB - 1) % 32)) & 1u) != 0u) {
            const int k_start = (NB - 1) * BLOCK + last_tiles * BK;
            const short valid = short(tokens % BK);
            KLoader loader_k(k + k_start * LDT + head * D, LDT, &smem[K_OFF], sg, lane);
            VLoader loader_v(v + k_start * LDT + head * D, LDT, &smem[V_OFF], sg, lane);
            loader_k.fetch_rows(valid);
            loader_v.fetch_rows(valid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            loader_k.commit();
            loader_v.commit();
            Stile[0].clear();
            threadgroup_barrier(mem_flags::mem_threadgroup);

            score_tile<1, TD, TK, LDK>(Stile, q_frags, StagedAt<T>{smem, K_OFF + Ks_offset},
                                       operands);

            // Keys past the end of the sequence take no weight.
            Stile[0].mask_past(sn, valid);

            fold_scores<false>(Stile[0], Otile[0], max_score[0], sum_score[0], scale,
                               first_order_weight);

            accumulate_values<1, TD, TK, LDV>(Otile, Stile, StagedAt<T>{smem, V_OFF + Vs_offset},
                                              operands);
        }
        int word_index = 0;
        uint word = row_words[0];
        for (;;) {
            while (word == 0u && word_index + 1 < NW) {
                word = row_words[++word_index];
            }
            if (word == 0u) {
                break;
            }
            // The run starts at the word's lowest set bit and ends at the first clear bit after
            // it, possibly some words on.
            const uint low = ctz(word);
            const int kb = 32 * word_index + int(low);
            const uint ones = ctz(~(word >> low));
            word = low + ones >= 32u ? 0u : word & (~0u << (low + ones));
            int end = kb + int(ones);
            while (end % 32 == 0 && end < NB) {
                const uint next = row_words[end / 32];
                const uint more = ctz(~next);
                word_index = end / 32;
                word = more >= 32u ? 0u : next & (~0u << more);
                end += int(more);
                if (more < 32u) {
                    break;
                }
            }
            const int k_start = kb * BLOCK;
            const short tiles = short((end - kb) * TILES_PER_BLOCK -
                                      (end >= NB ? TILES_PER_BLOCK - last_tiles : 0));
            KLoader loader_k(k + k_start * LDT + head * D, LDT, &smem[K_OFF], sg, lane);
            VLoader loader_v(v + k_start * LDT + head * D, LDT, &smem[V_OFF], sg, lane);
            // Counted down to zero, the loop holds no bound in a register. Counted up, its bound
            // took the register P V's V address needed at 13,104 tokens and up, and the address
            // was spilled and reloaded every tile. Splitting P V in two halves with a data
            // dependency freed a register too, but stalled every tile: with this loop it cost
            // 0.6 to 1.0% from 5,376 to 52,416 tokens.
            for (short t = tiles; t > 0; t--) {
                loader_k.fetch();
                loader_v.fetch();
                threadgroup_barrier(mem_flags::mem_threadgroup);
                loader_k.commit();
                loader_v.commit();
                Stile[0].clear();
                threadgroup_barrier(mem_flags::mem_threadgroup);

                score_tile<1, TD, TK, LDK>(Stile, q_frags, StagedAt<T>{smem, K_OFF + Ks_offset},
                                           operands);

                fold_scores<false>(Stile[0], Otile[0], max_score[0], sum_score[0], scale,
                                   first_order_weight);

                accumulate_values<1, TD, TK, LDV>(Otile, Stile,
                                                  StagedAt<T>{smem, V_OFF + Vs_offset}, operands);

                loader_k.next();
                loader_v.next();
            }
        }
    }

    if (FIRST_ORDER != 0u) {
        // PISA's first-order term: the row's unrouted weight, from the four threads that hold its
        // columns, times its query's q G, before the division; the denominator keeps no term of
        // its own, since a block's keys centered on their mean sum to zero.
        float weight = first_order_weight + simd_shuffle_xor(first_order_weight, ushort(1));
        weight += simd_shuffle_xor(weight, ushort(8));
        const device float* qg_row =
            qg + (q_start + min(int(tm + sm), int(q_valid) - 1)) * LDT + head * D + sn;
        STEEL_PRAGMA_UNROLL
        for (short id = 0; id < TD; id++) {
            Otile[0].frag_at(id) +=
                weight * *reinterpret_cast<const device float2*>(qg_row + id * 8);
        }
    }

    Otile[0].div_by(sum_score);
    const short out_row = tm + sm;
    if (out_row < q_valid) {
        const int input_row = min(int(order[q_start + out_row]), tokens - 1);
        Otile[0].store(out + input_row * LDT + head * D + sn);
    }
}

// The two forms of the centroid pass's chunks, one entry point each; the host builds the merged
// form for the first-order term's pipelines and the two-copy form for the others.
template [[host_name("sparse_attention")]] [[kernel]]
void sparse_attention<false>(const device half* q, const device half* k, const device half* v,
                             const device half* kmean, const device half* vmean,
                             const device uint* routed_bits, const device uint* order,
                             const device float* qg, device half* out, constant Params& p,
                             uint3 threadgroup_position_in_grid, uint thread_index_in_simdgroup,
                             uint simdgroup_index_in_threadgroup);
template [[host_name("sparse_attention_merged_centroids")]] [[kernel]]
void sparse_attention<true>(const device half* q, const device half* k, const device half* v,
                            const device half* kmean, const device half* vmean,
                            const device uint* routed_bits, const device uint* order,
                            const device float* qg, device half* out, constant Params& p,
                            uint3 threadgroup_position_in_grid, uint thread_index_in_simdgroup,
                            uint simdgroup_index_in_threadgroup);
