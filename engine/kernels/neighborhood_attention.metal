// Exact 3-D neighborhood attention (neighborhood_attention.hpp) over token-major FP16 queries,
// keys and values on a frames x height x width grid, heads of 64 channels. Every query attends to
// the keys of its window, which keeps its full size at the grid's edges by shifting inward: on an
// axis of length L the window of position i is [s, s + K) with s = clamp(i - K / 2, 0, L - K).
// The queries come scaled, so a score is a plain dot product.
//
// Each kernel runs one threadgroup of four SIMD groups per (32-query block, head). It stages the
// block's queries once, then walks keys that cover the union of the block's windows, 16 at a time
// behind two barriers, as the dense kernel stages a key tile (attention.metal): FP32 scores, each
// masked to its query's window, the trimmed online softmax, and FP32 output sums.
//
// - neighborhood_attention_runs takes a block of BLOCK_FRAMES x BLOCK_HEIGHT x BLOCK_WIDTH queries
//   and walks a key box of BLOCK_FRAMES + WINDOW_FRAMES - 1 planes by BLOCK_HEIGHT +
//   WINDOW_HEIGHT - 1 rows by one 16-key run along the width, a run of consecutive tokens. The
//   width part of a query's window is the same in every run, so a thread decides once which of
//   its columns it sees; the plane and row parts are a compare each per run. On a grid narrower
//   than a run, the run's keys past the row's end stage as zeros and are never read.
// - neighborhood_attention_patches takes the 11 x 11 x 11 window: each SIMD group two frames by a
//   2 x 2 patch of queries, four stacked along time, an 8 x 2 x 2 block. A patch's windows' union
//   is 12 x 12 per plane, which 4 x 4 key patches tile exactly, nine runs a plane, where 16-key
//   runs along the width would waste 5 of every 16 columns. Which of a thread's four columns its
//   row sees in each run is the same on every plane, so it is decided once, as four bits per run,
//   and a SIMD group skips the planes neither of its frames sees.
//
// A SIMD group none of whose rows sees a run skips its products. A masked score is the lowest
// finite float, and a row that has seen no visible key yet takes its exponents against 0, so a
// masked key weighs exactly 0: the skip is exact, and the first visible key's rescale factor, 0
// too, wipes nothing but zeros.
//
// A threadgroup reads only its own block's query rows (a row past the grid's edge reads the edge
// query, inside the block), all of them before the first barrier, and writes its outputs after
// the last, so the output may be the queries themselves.
//
// Addresses: each token's row starts at a 64-bit offset, token times its row stride, formed once
// per threadgroup or thread, and the key walk advances 64-bit pointers by steps formed once; token
// indices are 32-bit, which the host's checks keep in range. The row strides are compiled in, one
// pipeline per layout: the walk's steps and second loads then fold into immediates. On the M1 Max
// that took the decoder's last-stage call (121 x 112 x 192 queries, 4 heads) 2.9% less time and
// its earlier stages' calls 2.2%, where its grid compiled in saved nothing.
//
// Derived from Apple MLX's STEEL attention sources (MLX 2165dc08d7b33258260aa849d39f087d50e62962;
// MIT, Copyright (c) 2024-25 Apple Inc.; see THIRD_PARTY_LICENSES.md), on the attention kernels'
// tiles (attention_tiles.h). CMake builds this file's metallib with MLX's default fast math
// (FLAGS -ffast-math).
#include <metal_stdlib>

#include "engine/kernels/attention_tiles.h"
#include "engine/kernels/neighborhood_attention.h"

using namespace metal;
using namespace kinomtl::kernels::neighborhood_attention;

constant uint WINDOW_FRAMES [[function_constant(kWindowFramesConstant)]];
constant uint WINDOW_HEIGHT [[function_constant(kWindowHeightConstant)]];
constant uint WINDOW_WIDTH [[function_constant(kWindowWidthConstant)]];
constant uint BLOCK_FRAMES [[function_constant(kBlockFramesConstant)]];
constant uint BLOCK_HEIGHT [[function_constant(kBlockHeightConstant)]];
constant uint BLOCK_WIDTH [[function_constant(kBlockWidthConstant)]];
constant uint NARROW [[function_constant(kNarrowConstant)]];
constant uint QUERY_STRIDE [[function_constant(kQueryStrideConstant)]];
constant uint KEY_STRIDE [[function_constant(kKeyStrideConstant)]];
constant uint VALUE_STRIDE [[function_constant(kValueStrideConstant)]];
constant uint OUTPUT_STRIDE [[function_constant(kOutputStrideConstant)]];

// The staged tiles: the block's 32 query rows, then the same memory as one run's 16 keys,
// transposed, and its 16 values, every row padded by 8 elements.
constant constexpr short kD = kHeadDim;
constant constexpr short kRun = kKeyRun;
constant constexpr short kQueryRowStride = kD + 8;
constant constexpr short kKeyRowStride = kRun + 8;
constant constexpr short kValueRowStride = kD + 8;
constant constexpr int kKeysAt = 0;
constant constexpr int kValuesAt = kD * kKeyRowStride;
constant constexpr int kStagedQueries = kQueryBlock * kQueryRowStride;
constant constexpr int kStagedKeys = kValuesAt + kRun * kValueRowStride;
constant constexpr int kStaged = kStagedQueries > kStagedKeys ? kStagedQueries : kStagedKeys;
constant constexpr short kKeyFragments = kRun / 8;
constant constexpr short kDimFragments = kD / 8;

// The start of the window of `size` around position `i` on an axis of `length`.
inline int window_start(int i, int size, int length) {
    return clamp(i - size / 2, 0, length - size);
}

// Stages this thread's quarter of a query row: the block's row `index` / 4, 16 of the head's 64
// channels. Four threads a row, so the 128 threads stage the 32 rows and every write lands inside
// them.
inline void stage_query(threadgroup half* staged, const device half* queries, ulong row_offset,
                        ushort index) {
    const ushort row = index / 4;
    const ushort column = 16 * (index % 4);
    const device half* source = queries + row_offset + column;
    threadgroup half* destination = staged + row * kQueryRowStride + column;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 16; i += 4) {
        *reinterpret_cast<threadgroup half4*>(destination + i) =
            *reinterpret_cast<const device half4*>(source + i);
    }
}

// The lane layout of an 8x8 fragment (attention_tiles.h): lane l holds row (l / 4 & 4) +
// (l / 2) % 4 and columns (l / 4 & 2) * 2 + (l % 2) * 2 and the next.
inline short fragment_row(ushort lane) { return short(((lane / 4) & 4) + (lane / 2) % 4); }
inline short fragment_column(ushort lane) { return short(((lane / 4) & 2) * 2 + (lane % 2) * 2); }

// This thread's fragment row of the staged queries, read into registers once the staging barrier
// has passed.
inline void read_query_fragments(thread vec<half, 2> (&fragments)[1][kDimFragments],
                                 const threadgroup half* row) {
    STEEL_PRAGMA_UNROLL
    for (short dd = 0; dd < kDimFragments; dd++) {
        fragments[0][dd] = vec<half, 2>(row[dd * 8], row[dd * 8 + 1]);
    }
}

[[kernel, max_total_threads_per_threadgroup(kRunsThreadCap)]] void neighborhood_attention_runs(
    const device half* q [[buffer(kQueries)]], const device half* k [[buffer(kKeys)]],
    const device half* v [[buffer(kValues)]], device half* out [[buffer(kOutput)]],
    const constant Params& p [[buffer(kParams)]], uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    using namespace kinomtl::kernels::attention_tiles;
    const int kt = int(WINDOW_FRAMES);
    const int kh = int(WINDOW_HEIGHT);
    const int kw = int(WINDOW_WIDTH);
    const int qt = int(BLOCK_FRAMES);
    const int qh = int(BLOCK_HEIGHT);
    const int qw = int(BLOCK_WIDTH);
    const int gt = int(p.frames);
    const int gh = int(p.height);
    const int gw = int(p.width);
    const uint head = group.z / p.frame_blocks;
    const int t0 = int(group.z - head * p.frame_blocks) * qt;
    const int h0 = int(group.y) * qh;
    const int w0 = int(group.x) * qw;
    const ushort index = ushort(sg * 32 + lane);

    threadgroup half staged[kStaged];

    // Query row r of the block is frame r / (qh qw), row (r / qw) % qh and column r % qw of it; a
    // row past the grid's edge reads the edge query and is never stored.
    {
        const int r = index / 4;
        const int t = min(t0 + r / (qh * qw), gt - 1);
        const int h = min(h0 + (r / qw) % qh, gh - 1);
        const int w = min(w0 + r % qw, gw - 1);
        stage_query(staged, q, ulong((t * gh + h) * gw + w) * QUERY_STRIDE + head * kD, index);
    }

    // SIMD group sg owns the block's rows 8 sg to 8 sg + 7; this thread's is 8 sg + sm.
    const short sm = fragment_row(lane);
    const short sn = fragment_column(lane);
    vec<half, 2> q_frags[1][kDimFragments];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    read_query_fragments(q_frags, &staged[(8 * sg + sm) * kQueryRowStride + sn]);

    // The key box, inside the grid: planes tu0 .. tu0 + planes, rows hu0 .. hu0 + rows, and the
    // run of 16 keys from wu0, or from 0 on a narrow grid, whose keys past the width stage as
    // zeros.
    const int tu0 = max(min(window_start(t0, kt, gt), gt - (qt + kt - 1)), 0);
    const int hu0 = max(min(window_start(h0, kh, gh), gh - (qh + kh - 1)), 0);
    const int wu0 = NARROW != 0u ? 0 : min(window_start(w0, kw, gw), gw - kRun);
    const int planes = min(qt + kt - 1, gt);
    const int rows = min(qh + kh - 1, gh);

    // This thread's row, its window, and which of its score columns the window's width part
    // takes: the same in every run. A column past a narrow grid's width is outside every window.
    const int r = 8 * int(sg) + sm;
    const int rt = t0 + r / (qh * qw);
    const int rh = h0 + (r / qw) % qh;
    const int rw = w0 + r % qw;
    const bool row_valid = rt < gt && rh < gh && rw < gw;
    const int t_c = min(rt, gt - 1);
    const int h_c = min(rh, gh - 1);
    const int w_c = min(rw, gw - 1);
    const int ts = window_start(t_c, kt, gt);
    const int hs = window_start(h_c, kh, gh);
    const int ws = window_start(w_c, kw, gw);
    bool wvis[kKeyFragments][2];
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < kKeyFragments; j++) {
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < 2; jj++) {
            wvis[j][jj] = uint(wu0 + sn + 8 * j + jj - ws) < uint(kw);
        }
    }

    OperandTiles<1, kKeyFragments> operands;
    RowTile<kKeyFragments> Stile[1];
    RowTile<kDimFragments> Otile[1];
    Otile[0].clear();
    float max_score = kMaskedScore;
    float sum_score = 0.0f;

    using KLoader = SpreadKLoader<half, kD, kRun, kKeyRowStride>;
    using VLoader = RowVLoader<half, kD, kRun, kValueRowStride>;
    const ulong plane = ulong(gh) * ulong(gw);
    const device half* kbox = k + ulong(tu0) * plane * KEY_STRIDE + head * kD;
    const device half* vbox = v + ulong(tu0) * plane * VALUE_STRIDE + head * kD;
    for (int ti = 0; ti < planes; ti++) {
        const bool tvis = uint(tu0 + ti - ts) < uint(kt);
        for (int hi = 0; hi < rows; hi++) {
            const int run = (ti * gh + hu0 + hi) * gw + wu0;
            KLoader loader_k(kbox + ulong(run) * KEY_STRIDE, int(KEY_STRIDE), &staged[kKeysAt], sg,
                             lane);
            VLoader loader_v(vbox + ulong(run) * VALUE_STRIDE, int(VALUE_STRIDE),
                             &staged[kValuesAt], sg, lane);
            if (NARROW != 0u) {
                loader_k.fetch_rows(short(gw));
                loader_v.fetch_rows(short(gw));
            } else {
                loader_k.fetch();
                loader_v.fetch();
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            loader_k.commit();
            loader_v.commit();
            Stile[0].clear();
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const bool row_seen = tvis && uint(hu0 + hi - hs) < uint(kh);
            // The barrier keeps the skipped region a real branch.
            if (simd_any(row_seen)) {
                simdgroup_barrier(mem_flags::mem_none);
                score_tile<1, kDimFragments, kKeyFragments, kKeyRowStride>(
                    Stile, q_frags, &staged[kKeysAt + sm * kKeyRowStride + sn], operands);
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < kKeyFragments; j++) {
                    STEEL_PRAGMA_UNROLL
                    for (short jj = 0; jj < 2; jj++) {
                        if (!(row_seen && wvis[j][jj])) {
                            Stile[0].frag_at(j)[jj] = kMaskedScore;
                        }
                    }
                }
                fold_scores<true>(Stile[0], Otile[0], max_score, sum_score, M_LOG2E_F);
                accumulate_values<1, kDimFragments, kKeyFragments, kValueRowStride>(
                    Otile, Stile, &staged[kValuesAt + sm * kValueRowStride + sn], operands);
            }
        }
    }

    Otile[0].div_by(&sum_score);
    if (row_valid) {
        Otile[0].store(out + ulong((t_c * gh + h_c) * gw + w_c) * OUTPUT_STRIDE + head * kD + sn);
    }
}

[[kernel, max_total_threads_per_threadgroup(kPatchesThreadCap)]] void
neighborhood_attention_patches(
    const device half* q [[buffer(kQueries)]], const device half* k [[buffer(kKeys)]],
    const device half* v [[buffer(kValues)]], device half* out [[buffer(kOutput)]],
    const constant Params& p [[buffer(kParams)]], uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    using namespace kinomtl::kernels::attention_tiles;
    constexpr int kWindow = kPatchWindow;
    // Key patch rows and columns a plane's union takes: 3 x 3 runs of 4 x 4 keys.
    constexpr int kPatchRows = (kWindow + 1 + 3) / 4;
    constexpr int kPatchColumns = (kWindow + 1 + 3) / 4;
    static_assert(kPatchRows * kPatchColumns <= 16, "a plane's run bits fit two words");
    static_assert(4 * kPatchRows == kPatchMinSide, "the key box is the smallest grid side");
    const int gt = int(p.frames);
    const int gh = int(p.height);
    const int gw = int(p.width);
    const uint head = group.z / p.frame_blocks;
    const int t0 = int(group.z - head * p.frame_blocks) * int(kPatchFrames);
    const int h0 = int(group.y) * int(kPatchSide);
    const int w0 = int(group.x) * int(kPatchSide);
    const ushort index = ushort(sg * 32 + lane);

    threadgroup half staged[kStaged];

    // Query row r of the block is SIMD group r / 8's fragment row f = r % 8: frame t0 + 2 (r / 8)
    // + f / 4, row (f / 2) % 2 and column f % 2 of the patch; a row past the grid's edge reads the
    // edge query and is never stored.
    {
        const int r = index / 4;
        const int f = r % 8;
        const int t = min(t0 + 2 * (r / 8) + f / 4, gt - 1);
        const int h = min(h0 + (f / 2) % 2, gh - 1);
        const int w = min(w0 + f % 2, gw - 1);
        stage_query(staged, q, ulong((t * gh + h) * gw + w) * QUERY_STRIDE + head * kD, index);
    }

    const short sm = fragment_row(lane);
    const short sn = fragment_column(lane);
    vec<half, 2> q_frags[1][kDimFragments];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    read_query_fragments(q_frags, &staged[(8 * sg + sm) * kQueryRowStride + sn]);

    // The key box: rows hu0 .. hu0 + 12 and columns wu0 .. wu0 + 12 of each plane.
    const int hu0 = min(window_start(h0, kWindow, gh), gh - 4 * kPatchRows);
    const int wu0 = min(window_start(w0, kWindow, gw), gw - 4 * kPatchColumns);

    // This thread's fragment row and its window.
    const int rt = t0 + 2 * int(sg) + sm / 4;
    const int rh = h0 + (sm / 2) % 2;
    const int rw = w0 + sm % 2;
    const bool row_valid = rt < gt && rh < gh && rw < gw;
    const int t_c = min(rt, gt - 1);
    const int h_c = min(rh, gh - 1);
    const int w_c = min(rw, gw - 1);
    const int ts = window_start(t_c, kWindow, gt);
    const int hs = window_start(h_c, kWindow, gh);
    const int ws = window_start(w_c, kWindow, gw);
    // Column (j, jj) of a run is key 8 j + sn + jj of its 4 x 4 patch: row 2 j + (sn + jj) / 4,
    // column (sn + jj) % 4. Which of the four this row sees in each run of a plane, four bits a
    // run, runs 0 to 7 in the low word and 8 in the high one.
    uint vis_lo = 0u;
    uint vis_hi = 0u;
    for (int pr = 0; pr < kPatchRows; pr++) {
        for (int pc = 0; pc < kPatchColumns; pc++) {
            const int run = pr * kPatchColumns + pc;
            uint bits = 0u;
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < kKeyFragments; j++) {
                STEEL_PRAGMA_UNROLL
                for (short jj = 0; jj < 2; jj++) {
                    const int dh = hu0 + 4 * pr + 2 * j + (sn + jj) / 4 - hs;
                    const int dw = wu0 + 4 * pc + (sn + jj) % 4 - ws;
                    const bool seen = uint(dh) < uint(kWindow) && uint(dw) < uint(kWindow);
                    bits |= uint(seen) << (2 * j + jj);
                }
            }
            if (run < 8) {
                vis_lo |= bits << (4 * run);
            } else {
                vis_hi |= bits << (4 * (run - 8));
            }
        }
    }

    // Staging lanes. K lane l takes key l % 16 of the patch, row (l % 16) / 4 and column l % 4,
    // and the dimensions from 16 sg + 4 (l / 16) and 8 past them, as SpreadKLoader stages a tile.
    // V's SIMD group sg takes the patch's row sg, keys 4 sg to 4 sg + 3, consecutive tokens; lane
    // l takes keys 4 sg + l / 16 and two past it, four dimensions from 4 (l % 16), so each half of
    // the SIMD group writes one padded row. Their stores go through threadgroup pointers made
    // once: indexed from a run-invariant offset, the compiler rebuilt every store address in
    // every run.
    const int k_key = lane % 16;
    const int k_d0 = 16 * int(sg) + 4 * int(lane / 16);
    threadgroup half* k_store = &staged[kKeysAt + k_key + k_d0 * kKeyRowStride];
    threadgroup half* v_store =
        &staged[kValuesAt + (4 * int(sg) + int(lane / 16)) * kValueRowStride + 4 * (lane % 16)];
    const ulong v_second = 2ul * VALUE_STRIDE;

    OperandTiles<1, kKeyFragments> operands;
    RowTile<kKeyFragments> Stile[1];
    RowTile<kDimFragments> Otile[1];
    Otile[0].clear();
    float max_score = kMaskedScore;
    float sum_score = 0.0f;

    // Only the planes some valid row of the block sees: its frames t0 .. t_last are valid, and
    // their windows span ts(t0) .. ts(t_last) + 11. A row past the grid sees nothing, so a SIMD
    // group whose rows all lie past it skips every product.
    const int t_last = min(t0 + int(kPatchFrames) - 1, gt - 1);
    const int plane_lo = window_start(t0, kWindow, gt);
    const int plane_hi = window_start(t_last, kWindow, gt) + kWindow;
    // This lane's keys and values in the current run, advanced in place: four tokens a run, a
    // row of patches after every third, a plane after every ninth.
    const ulong first = ulong(plane_lo) * ulong(gh) * ulong(gw) + ulong(hu0 * gw + wu0);
    const device half* k_run =
        k + (first + ulong((k_key / 4) * gw + k_key % 4)) * KEY_STRIDE + head * kD + k_d0;
    const device half* v_run = v + (first + ulong(int(sg) * gw + int(lane / 16))) * VALUE_STRIDE +
                               head * kD + 4 * (lane % 16);
    const long run_tokens = 4;
    const long row_tokens = 4l * gw - 4l * kPatchColumns;
    const long plane_tokens = long(gh) * gw - 4l * kPatchRows * gw;
    const long k_run_step = run_tokens * KEY_STRIDE;
    const long k_row_step = row_tokens * KEY_STRIDE;
    const long k_plane_step = plane_tokens * KEY_STRIDE;
    const long v_run_step = run_tokens * VALUE_STRIDE;
    const long v_row_step = row_tokens * VALUE_STRIDE;
    const long v_plane_step = plane_tokens * VALUE_STRIDE;
    for (int t = plane_lo; t < plane_hi; t++) {
        const bool tvis = row_valid && uint(t - ts) < uint(kWindow);
        const bool plane_seen = simd_any(tvis);
        uint pending_lo = tvis ? vis_lo : 0u;
        uint pending_hi = tvis ? vis_hi : 0u;
        for (int pr = 0; pr < kPatchRows; pr++) {
            for (int pc = 0; pc < kPatchColumns; pc++) {
                const uint bits = pending_lo & 0xfu;
                pending_lo = (pending_lo >> 4) | (pending_hi << 28);
                pending_hi >>= 4;
                vec<half, 4> k_regs[2];
                vec<half, 4> v_regs[2];
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < 2; i++) {
                    k_regs[i] = *reinterpret_cast<const device vec<half, 4>*>(k_run + 8 * i);
                }
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < 2; i++) {
                    v_regs[i] = *reinterpret_cast<const device vec<half, 4>*>(v_run + i * v_second);
                }
                k_run += k_run_step;
                v_run += v_run_step;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < 2; i++) {
                    STEEL_PRAGMA_UNROLL
                    for (short e = 0; e < 4; e++) {
                        k_store[(8 * i + e) * kKeyRowStride] = k_regs[i][e];
                    }
                }
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < 2; i++) {
                    *reinterpret_cast<threadgroup vec<half, 4>*>(
                        v_store + 2 * i * kValueRowStride) = v_regs[i];
                }
                Stile[0].clear();
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (plane_seen) {
                    simdgroup_barrier(mem_flags::mem_none);
                    score_tile<1, kDimFragments, kKeyFragments, kKeyRowStride>(
                        Stile, q_frags, &staged[kKeysAt + sm * kKeyRowStride + sn], operands);
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < kKeyFragments; j++) {
                        STEEL_PRAGMA_UNROLL
                        for (short jj = 0; jj < 2; jj++) {
                            if ((bits & (1u << (2 * j + jj))) == 0u) {
                                Stile[0].frag_at(j)[jj] = kMaskedScore;
                            }
                        }
                    }
                    fold_scores<true>(Stile[0], Otile[0], max_score, sum_score, M_LOG2E_F);
                    accumulate_values<1, kDimFragments, kKeyFragments, kValueRowStride>(
                        Otile, Stile, &staged[kValuesAt + sm * kValueRowStride + sn], operands);
                }
            }
            k_run += k_row_step;
            v_run += v_row_step;
        }
        k_run += k_plane_step;
        v_run += v_plane_step;
    }

    Otile[0].div_by(&sum_score);
    if (row_valid) {
        Otile[0].store(out + ulong((t_c * gh + h_c) * gw + w_c) * OUTPUT_STRIDE + head * kD + sn);
    }
}
