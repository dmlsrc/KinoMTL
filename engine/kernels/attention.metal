// FP16 dense attention for unmasked attention calls, calls with an additive bias on the logits of
// one rectangle of (query, key) pairs, or calls with an additive bias per key on the logits of
// every query, one threadgroup of four SIMD groups per (query tile, head) over token-major queries
// [query tokens, heads * D] and keys and values [key tokens, heads * D], D 64 or 128: Q held in
// registers after one load, K and V staged 16 keys at a time behind two barriers, an FP32 online
// softmax that skips the output rescale for SIMD groups whose running maxima held, and FP32
// accumulation throughout. Each SIMD group owns one 8-row query fragment at 128 wide (32-query
// tiles) and two at 64 wide (64-query tiles).
//
// Derived from Apple MLX's STEEL attention sources (MLX 2165dc08d7b33258260aa849d39f087d50e62962;
// MIT, Copyright (c) 2024-25 Apple Inc.; see THIRD_PARTY_LICENSES.md). The softmax is trimmed: the
// row maximum and sum reduce each thread's columns before one exchange across the row's lanes, and
// each score is scaled inside its exponent, so the issue cycles of a key tile drop and results
// change by rounding only. The body's constants are function constants or arguments: the heads a
// function constant, the token counts read at run time, and whether the key count leaves a partial
// tile a function constant, so two pipelines cover every shape. Measured on the M1 Max, the pair
// runs as fast as pipelines with the counts compiled in, where both counts read at run time with
// the tail found at run time cost 3% on the large calls. A third function constant is the key bias
// mode, each mode a pair of pipelines: 0 none, 1 the rectangle, 2 key weights. The code of the
// modes not built compiles away: the first pair's machine code is the same as with none of it
// written, and the rectangle's the same as before the weights were written. The biased pair took
// 2.3% longer at 6,720 tokens of 32 heads, whatever its rectangle, an empty one included. At text
// cross-attention's 4,368 x 1,024 tokens of 32 heads of 128, the weighted pair took 2.2% longer
// with weights on one key tile, 2.5% on 13 of the 64 and 3.6% on every tile, where the rectangle
// took 2.2%; the weights were 0, so that the softmax rescaled as without them. CMake builds this
// file's metallib with MLX's default fast math (FLAGS -ffast-math).
#include <metal_stdlib>

#include "engine/kernels/attention.h"
#include "engine/kernels/attention_tiles.h"

using namespace metal;
using namespace kinomtl::kernels::attention;

constant uint HEADS [[function_constant(kHeadsConstant)]];
constant uint KEY_TAIL [[function_constant(kKeyTailConstant)]];
constant uint KEY_BIAS [[function_constant(kKeyBiasConstant)]];

// One threadgroup of four SIMD groups per (query tile, head). Each SIMD group owns QF 8-row query
// fragments (1 or 2), so a query tile is 32 * QF rows. Every BK-key tile is staged with two
// barriers, scored, biased where the key bias or the key weights cover it, and folded into one
// online softmax per row, then the partial tail tile with its missing keys masked. The first tile
// is a full one unless there are fewer keys than a tile, so no row meets a masked tile before its
// running maximum is finite. The full and partial tile stages each call attention_tiles.h's
// steps, so each compiles to its own unrolled code, the form register allocation was measured
// on: the same machine code as with the steps written out.
template <short D, short QF, bool QUERY_KEY_BIASES = false>
[[kernel, max_total_threads_per_threadgroup(512)]] void dense_attention(
    const device half* q [[buffer(kQueries)]], const device half* k [[buffer(kKeys)]],
    const device half* v [[buffer(kValues)]], device half* out [[buffer(kOutput)]],
    const constant Params& p [[buffer(kParams)]],
    const device float* key_weights [[buffer(kKeyWeights)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    using namespace kinomtl::kernels::attention_tiles;
    using T = half;
    constexpr short BK = kKeyTile;
    constexpr int WM = kSimdGroups;
    constexpr int BQ = WM * 8 * QF;
    constexpr int THREADS = WM * 32;
    constexpr short LDQ = D + 8;
    constexpr short LDK = BK + 8;
    constexpr short LDV = D + 8;
    constexpr int K_OFF = 0;
    constexpr int V_OFF = D * LDK;
    constexpr int KV_SIZE = V_OFF + BK * LDV;
    constexpr int SMEM = BQ * LDQ > KV_SIZE ? BQ * LDQ : KV_SIZE;
    constexpr short TK = BK / 8;
    constexpr short TD = D / 8;
    static_assert(D == 64 || D == 128, "head dimension 64 or 128");
    static_assert(QF == 1 || QF == 2, "one or two query fragments per SIMD group");
    const int LDT = int(HEADS) * D;
    const int TOKENS_Q = int(p.query_tokens);
    const int TOKENS_K = int(p.key_tokens);
    const int FULL_TILES = TOKENS_K / BK;
    const int TAIL = TOKENS_K % BK;
    const bool HAS_TAIL = KEY_TAIL != 0u;
    const bool HAS_BIAS = KEY_BIAS == kRectangleBias;
    const bool HAS_WEIGHTS = KEY_BIAS == kKeyWeightsBias;

    const ushort lane = ushort(thread_index_in_simdgroup);
    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const int qt = int(threadgroup_position_in_grid.x);
    const int head = int(threadgroup_position_in_grid.y);

    // Q is staged once and read into registers; the same memory then holds the
    // K tile (transposed) followed by the V tile.
    threadgroup T smem[SMEM];

    using QLoader = BlockLoader<T, BQ, D, LDQ, 1, THREADS>;
    // At 128 wide the staging pointers are formed in one add, so every K and V store carries its
    // offset as an immediate: 0.3 to 0.8% faster from 5,376 to 30,576 tokens with whole key tiles,
    // and level to 0.2% faster with a key tail. At 64 wide the same took whole key tiles 0.16%
    // longer.
    using KLoader = SpreadKLoader<T, D, BK, LDK, D == 128>;
    using VLoader = RowVLoader<T, D, BK, LDV, D == 128>;

    const int q_start = qt * BQ;
    const short q_valid = short(min(BQ, TOKENS_Q - q_start));
    QLoader loader_q(q + q_start * LDT + head * D, LDT, &smem[0], sg, lane);
    if (q_valid < BQ) {
        loader_q.load_rows(q_valid);
    } else {
        loader_q.load_unsafe();
    }
    // Fragment row i of this SIMD group is query row tm + 8 i + sm.
    const short qid = short(lane / 4);
    const short sm = (qid & 4) + ((lane / 2) % 4);
    const short sn = (qid & 2) * 2 + (lane % 2) * 2;
    const short tm = 8 * QF * short(sg);
    const short Qs_offset = (tm + sm) * LDQ + sn;
    const short Ks_offset = sm * LDK + sn;
    const short Vs_offset = sm * LDV + sn;

    vec<T, 2> q_frags[QF][TD];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < QF; i++) {
        STEEL_PRAGMA_UNROLL
        for (short dd = 0; dd < TD; dd++) {
            const short at = Qs_offset + i * 8 * LDQ + dd * 8;
            q_frags[i][dd] = vec<T, 2>(smem[at], smem[at + 1]);
        }
    }

    const float scale = M_LOG2E_F / sqrt(float(D));
    constexpr float neg_inf = -3.4028234663852886e+38F;

    OperandTiles<QF, TK> operands;
    RowTile<TK> Stile[QF];
    RowTile<TD> Otile[QF];
    float max_score[QF];
    float sum_score[QF];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < QF; i++) {
        Otile[i].clear();
        max_score[i] = neg_inf;
        sum_score[i] = 0.0f;
    }

    // The key bias joins a tile's unscaled scores before its softmax step, so each row's running
    // maximum is taken over the biased scores and its weights follow from the same values; a
    // masked score is set after it, so it stays the lowest value. Each fragment row holds its
    // bias: the score bias for a query in the biased range, 0 for the others. A SIMD group with
    // no row in that range, and a key tile with no key in the biased key range, skip the step.
    const int bias_query_first = int(p.bias_query_first);
    const int bias_query_end = int(p.bias_query_end);
    const int bias_key_first = int(p.bias_key_first);
    const int bias_key_end = int(p.bias_key_end);
    float row_bias[QF];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < QF; i++) {
        const int query = q_start + tm + 8 * i + sm;
        row_bias[i] = query >= bias_query_first && query < bias_query_end ? p.score_bias : 0.0f;
    }
    const bool rows_biased =
        HAS_BIAS && q_start + tm < bias_query_end && q_start + tm + 8 * QF > bias_query_first;
    const auto add_bias = [&](int first_key) {
        if (rows_biased && first_key < bias_key_end && first_key + BK > bias_key_first) {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < QF; i++) {
                Stile[i].add_in_range(first_key + sn - bias_key_first,
                                      bias_key_end - bias_key_first, row_bias[i]);
            }
        }
    };
    // Key weights join at the same point: every query's score with a key k in the weighted range
    // [bias_key_first, bias_key_end) gains the weight of k times the score bias, sqrt(D). A
    // thread holds the same columns in each of its fragment rows, so it loads their weights once
    // a key tile, 0 for the keys outside the range, whose reads it clamps into the range: the key
    // tail reads nothing past the weights. A key tile with no key in the range skips the step, so
    // a tile that takes it holds one, which the clamp needs (attention.h's Params). It is a step
    // of its own: written into add_bias, it grew that step past what the front end inlines, and
    // the rectangle's key-tail pipelines compiled to other machine code.
    RowTile<TK> column_bias;
    const auto add_weights = [&](int first_key) {
        if (HAS_WEIGHTS && first_key < bias_key_end && first_key + BK > bias_key_first) {
            column_bias.load_in_range(key_weights + bias_key_first, first_key + sn - bias_key_first,
                                      bias_key_end - bias_key_first, p.score_bias);
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < QF; i++) {
                Stile[i].add_columns(column_bias);
            }
        }
    };

    // Compute the query predicate once per SIMD group and its per-row multiplier once per lane.
    // Only intersecting key tiles load the pre-scaled biases, each column loaded once even when
    // the thread owns two row fragments. This code is instantiated only for the new entry points.
    float row_multiplier[QF];
    if constexpr (QUERY_KEY_BIASES) {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < QF; i++) {
            const int query = q_start + tm + 8 * i + sm;
            row_multiplier[i] = query >= bias_query_first && query < bias_query_end ? 1.0f : 0.0f;
        }
    }
    const bool query_rows_biased =
        q_start + tm < bias_query_end && q_start + tm + 8 * QF > bias_query_first;
    const auto add_query_key_biases = [&](int first_key) {
        if constexpr (QUERY_KEY_BIASES) {
            if (query_rows_biased && first_key < bias_key_end && first_key + BK > bias_key_first) {
                RowTile<TK> columns;
                columns.load_in_range(key_weights + bias_key_first, first_key + sn - bias_key_first,
                                      bias_key_end - bias_key_first, 1.0f);
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < QF; i++) {
                    Stile[i].add_scaled_columns(columns, row_multiplier[i]);
                }
            }
        }
    };

    // The key tail, the last TAIL keys, folds in as one tile with its missing rows zero and
    // their scores masked; it holds at least one key, so every row's maximum over it is a real
    // score. At 128 wide it goes first: folded in after the loop, it led the compiler to route
    // every P V pair in the loop through one shared temporary register, a chain that took the
    // tail build 3.8% longer than the whole-tile build, where first it costs nothing. At 64
    // wide it stays after the loop, 0.5% faster there than first.
    const auto fold_tail = [&](thread KLoader& tail_k, thread VLoader& tail_v) {
        const short valid = short(TAIL);
        tail_k.fetch_rows(valid);
        tail_v.fetch_rows(valid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tail_k.commit();
        tail_v.commit();
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < QF; i++) {
            Stile[i].clear();
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        score_tile<QF, TD, TK, LDK>(Stile, q_frags, StagedAt<T>{smem, K_OFF + Ks_offset}, operands);
        add_bias(FULL_TILES * BK);
        add_weights(FULL_TILES * BK);
        if constexpr (QUERY_KEY_BIASES) {
            add_query_key_biases(FULL_TILES * BK);
        }

        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < QF; i++) {
            // Keys past the end of the sequence take no weight: their raw scores become the
            // lowest value, which every row's valid keys exceed, and scaled inside the exponent
            // it still gives zero.
            Stile[i].mask_past(sn, valid);

            fold_scores<false>(Stile[i], Otile[i], max_score[i], sum_score[i], scale);
        }

        accumulate_values<QF, TD, TK, LDV>(Otile, Stile, StagedAt<T>{smem, V_OFF + Vs_offset},
                                           operands);
    };
    if (HAS_TAIL && D == 128) {
        KLoader tail_k(k + FULL_TILES * BK * LDT + head * D, LDT, &smem[K_OFF], sg, lane);
        VLoader tail_v(v + FULL_TILES * BK * LDT + head * D, LDT, &smem[V_OFF], sg, lane);
        fold_tail(tail_k, tail_v);
    }

    {
        KLoader loader_k(k + head * D, LDT, &smem[K_OFF], sg, lane);
        VLoader loader_v(v + head * D, LDT, &smem[V_OFF], sg, lane);
        for (int t = 0; t < FULL_TILES; t++) {
            loader_k.fetch();
            loader_v.fetch();
            threadgroup_barrier(mem_flags::mem_threadgroup);
            loader_k.commit();
            loader_v.commit();
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < QF; i++) {
                Stile[i].clear();
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            score_tile<QF, TD, TK, LDK>(Stile, q_frags, StagedAt<T>{smem, K_OFF + Ks_offset},
                                        operands);
            add_bias(t * BK);
            add_weights(t * BK);
            if constexpr (QUERY_KEY_BIASES) {
                add_query_key_biases(t * BK);
            }

            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < QF; i++) {
                fold_scores<false>(Stile[i], Otile[i], max_score[i], sum_score[i], scale);
            }

            accumulate_values<QF, TD, TK, LDV>(Otile, Stile, StagedAt<T>{smem, V_OFF + Vs_offset},
                                               operands);

            loader_k.next();
            loader_v.next();
        }
        if (HAS_TAIL && D == 64) {
            fold_tail(loader_k, loader_v);
        }
    }

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < QF; i++) {
        Otile[i].div_by(&sum_score[i]);
        const short out_row = tm + 8 * i + sm;
        if (out_row < q_valid) {
            Otile[i].store(out + (q_start + out_row) * LDT + head * D + sn);
        }
    }
}

template [[host_name("dense_attention_64")]] [[kernel]]
void dense_attention<64, 2>(const device half* q, const device half* k, const device half* v,
                            device half* out, const constant Params& p,
                            const device float* key_weights, uint3 threadgroup_position_in_grid,
                            uint thread_index_in_simdgroup, uint simdgroup_index_in_threadgroup);
template [[host_name("dense_attention_128")]] [[kernel]]
void dense_attention<128, 1>(const device half* q, const device half* k, const device half* v,
                             device half* out, const constant Params& p,
                             const device float* key_weights, uint3 threadgroup_position_in_grid,
                             uint thread_index_in_simdgroup, uint simdgroup_index_in_threadgroup);
template [[host_name("dense_attention_query_key_biases_64")]] [[kernel]]
void dense_attention<64, 2, true>(const device half* q, const device half* k, const device half* v,
                                  device half* out, const constant Params& p,
                                  const device float* key_weights,
                                  uint3 threadgroup_position_in_grid,
                                  uint thread_index_in_simdgroup,
                                  uint simdgroup_index_in_threadgroup);
template [[host_name("dense_attention_query_key_biases_128")]] [[kernel]]
void dense_attention<128, 1, true>(const device half* q, const device half* k, const device half* v,
                                   device half* out, const constant Params& p,
                                   const device float* key_weights,
                                   uint3 threadgroup_position_in_grid,
                                   uint thread_index_in_simdgroup,
                                   uint simdgroup_index_in_threadgroup);

// Runs once before a stage's dense attention. The range table is small and ordered by key.
kernel void dense_attention_expand_key_biases(device float* scores [[buffer(kExpandKeyBiasOutput)]],
                                              const constant ScaledKeyBiasRange* ranges
                                              [[buffer(kExpandKeyBiasRanges)]],
                                              const constant ExpandKeyBiasParams& p
                                              [[buffer(kExpandKeyBiasParams)]],
                                              uint key [[thread_position_in_grid]]) {
    if (key >= p.keys) {
        return;
    }
    float score = 0.0f;
    for (uint r = 0; r < p.ranges; r++) {
        const ScaledKeyBiasRange range = ranges[r];
        if (key < range.end) {
            score = key >= range.first ? range.score_bias : 0.0f;
            break;
        }
    }
    scores[key] = score;
}
