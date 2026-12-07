// The tiles of the attention kernels' FP16 matrix loops: loaders that stage Q, K and V tiles in
// threadgroup memory, the 8x8 FP32 fragment product, a SIMD group's 8-row stripe of fragments
// with the online softmax's row steps, and the steps of one staged key tile. MSL only.
//
// Derived from Apple MLX's STEEL attention sources (MLX 2165dc08d7b33258260aa849d39f087d50e62962;
// MIT, Copyright (c) 2024-25 Apple Inc.; see THIRD_PARTY_LICENSES.md).
#pragma once

#ifdef __METAL_VERSION__
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>

#define STEEL_CONST static constant constexpr const
#define STEEL_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")

#pragma METAL internals : enable

namespace kinomtl {
namespace kernels {
namespace attention_tiles {

using namespace metal;

// Copies a kRows x kCols tile from device rows (stride src_ld) into threadgroup
// memory at (row * kDstStrRow + col * kDstStrCol). Each thread moves one
// contiguous chunk of one row.
template <typename T, short kRows, short kCols, short kDstStrRow, short kDstStrCol, short kThreads>
struct BlockLoader {
    STEEL_CONST short vec_size = (kRows * kCols) / kThreads;
    STEEL_CONST short kThreadCols = kCols / vec_size;
    static_assert((kRows * kCols) == (kThreads * vec_size), "exact work partition");
    static_assert((kThreadCols * vec_size) == kCols, "row-aligned contiguous chunks");
    static_assert((kThreads / kThreadCols) == kRows, "one row stripe");

    const int tile_stride;
    const short row;
    const short col;
    threadgroup T* dst;
    const device T* src;

    METAL_FUNC BlockLoader(const device T* src_, const int src_ld_, threadgroup T* dst_,
                           ushort simd_group_id, ushort simd_lane_id) thread
        : tile_stride(kRows* src_ld_),
          row(short((simd_group_id * 32 + simd_lane_id) / kThreadCols)),
          col(short(vec_size*((simd_group_id * 32 + simd_lane_id) % kThreadCols))),
          dst(dst_ + row * kDstStrRow + col * kDstStrCol),
          src(src_ + row * src_ld_ + col) {}

    METAL_FUNC void load_unsafe() const thread {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < vec_size; j++) {
            dst[j * kDstStrCol] = src[j];
        }
    }

    // Rows at or past `valid_rows` are filled with zeros and never read from
    // device memory.
    METAL_FUNC void load_rows(short valid_rows) const thread {
        const bool row_valid = row < valid_rows;
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < vec_size; j++) {
            dst[j * kDstStrCol] = row_valid ? src[j] : T(0);
        }
    }

    METAL_FUNC void next() thread { src += tile_stride; }
};

// Staging for kBK-key K tiles (16 or 32) of kD = 64 or 128 dimensions with four
// SIMD groups, stored transposed with row stride kLdk. Lane l of SIMD group s
// takes key l % kBK and the 4-element chunks at (kD / 4) s + 4 (l / kBK) +
// kStride i, so each store spreads over more threadgroup-memory banks than a
// row-stripe loader. fetch() reads the lane's device elements into registers
// and commit() stores them, so the reads can be issued before the barrier that
// guards the tile.
//
// kOneAdd forms the threadgroup pointer as one add of the lane's offset,
// dst_ + (key + d0 * kLdk), and the compiler folds each store's constant offset
// into the store. The default, dst_ + key + d0 * kLdk, is two pointer adds,
// which it does not fold: each store then rebuilds its own address, unless the
// adds are merged before code generation, as they are in some kernels and not
// in others. Fewer instructions are not always faster, so each kernel measures
// which it takes.
template <typename T, short kD, short kBK, short kLdk, bool kOneAdd = false>
struct SpreadKLoader {
    static_assert(kD == 64 || kD == 128, "head dimension 64 or 128");
    static_assert(kBK == 16 || kBK == 32, "16- or 32-key tiles");
    STEEL_CONST short kDims = kD / 4;
    STEEL_CONST short kStride = 4 * (32 / kBK);
    STEEL_CONST short kChunks = kDims / kStride;
    const int tile_stride;
    const short key;
    const short d0;
    threadgroup T* dst;
    const device T* src;
    vec<T, 4> regs[kChunks];

    METAL_FUNC SpreadKLoader(const device T* src_, const int src_ld_, threadgroup T* dst_,
                             ushort simd_group_id, ushort simd_lane_id) thread
        : tile_stride(kBK* src_ld_),
          key(short(simd_lane_id % kBK)),
          d0(short(kDims* simd_group_id + 4 * (simd_lane_id / kBK))),
          dst(kOneAdd ? dst_ + (key + d0 * kLdk) : dst_ + key + d0 * kLdk),
          src(src_ + key * src_ld_ + d0) {}

    METAL_FUNC void fetch() thread {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kChunks; i++) {
            regs[i] = *reinterpret_cast<const device vec<T, 4>*>(src + kStride * i);
        }
    }

    METAL_FUNC void commit() const thread {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kChunks; i++) {
            STEEL_PRAGMA_UNROLL
            for (short e = 0; e < 4; e++) {
                dst[(kStride * i + e) * kLdk] = regs[i][e];
            }
        }
    }

    // fetch() for a partial tile: keys at or past `valid_rows` are staged as
    // zeros and never read from device memory.
    METAL_FUNC void fetch_rows(short valid_rows) thread {
        if (key < valid_rows) {
            fetch();
        } else {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kChunks; i++) {
                regs[i] = vec<T, 4>(0);
            }
        }
    }

    // Element-wise staging of a partial tile, as the Sol-Attn kernels stage their
    // last, partial chunk of block means. Sol-Attn's exact pass stages its
    // remainder tile with fetch_rows() instead, after its loop, as the dense
    // kernel stages its tail.
    METAL_FUNC void load_rows(short valid_rows) const thread {
        const bool row_valid = key < valid_rows;
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kChunks; i++) {
            STEEL_PRAGMA_UNROLL
            for (short e = 0; e < 4; e++) {
                dst[(kStride * i + e) * kLdk] = row_valid ? src[kStride * i + e] : T(0);
            }
        }
    }

    METAL_FUNC void next() thread { src += tile_stride; }
};

// V tiles of kBK rows (16 or 32) by whole rows: SIMD group s stages the kBK / 4
// rows from (kBK / 4) s and lane l the kD / 32 elements at (kD / 32) l, so one
// SIMD group's stores cover one whole row. kOneAdd as SpreadKLoader's.
template <typename T, short kD, short kBK, short kLdv, bool kOneAdd = false>
struct RowVLoader {
    static_assert(kD == 64 || kD == 128, "head dimension 64 or 128");
    static_assert(kBK == 16 || kBK == 32, "16- or 32-key tiles");
    STEEL_CONST short kRows = kBK / 4;
    STEEL_CONST short kVec = kD / 32;
    const int tile_stride;
    const int src_ld;
    const short row0;
    const short col;
    threadgroup T* dst;
    const device T* src;
    vec<T, kVec> regs[kRows];

    METAL_FUNC RowVLoader(const device T* src_, const int src_ld_, threadgroup T* dst_,
                          ushort simd_group_id, ushort simd_lane_id) thread
        : tile_stride(kBK* src_ld_),
          src_ld(src_ld_),
          row0(short(kRows* simd_group_id)),
          col(short(kVec* simd_lane_id)),
          dst(kOneAdd ? dst_ + (row0 * kLdv + col) : dst_ + row0 * kLdv + col),
          src(src_ + row0 * src_ld_ + col) {}

    METAL_FUNC void fetch() thread {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kRows; i++) {
            regs[i] = *reinterpret_cast<const device vec<T, kVec>*>(src + i * src_ld);
        }
    }

    METAL_FUNC void commit() const thread {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kRows; i++) {
            *reinterpret_cast<threadgroup vec<T, kVec>*>(dst + i * kLdv) = regs[i];
        }
    }

    // fetch() for a partial tile: rows at or past `valid_rows` are staged as
    // zeros and never read from device memory.
    METAL_FUNC void fetch_rows(short valid_rows) thread {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kRows; i++) {
            if (row0 + i < valid_rows) {
                regs[i] = *reinterpret_cast<const device vec<T, kVec>*>(src + i * src_ld);
            } else {
                regs[i] = vec<T, kVec>(0);
            }
        }
    }

    // Element-wise staging of a partial tile; see SpreadKLoader::load_rows.
    METAL_FUNC void load_rows(short valid_rows) const thread {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kRows; i++) {
            const bool row_valid = (row0 + i) < valid_rows;
            STEEL_PRAGMA_UNROLL
            for (short e = 0; e < kVec; e++) {
                dst[i * kLdv + e] = row_valid ? src[i * src_ld + e] : T(0);
            }
        }
    }

    METAL_FUNC void next() thread { src += tile_stride; }
};

typedef metal::vec<float, 2> mma_frag_t;
typedef metal::simdgroup_matrix<float, 8, 8> mma_mat_t;

// The lowest finite float: a masked score. Every real score exceeds it, and scaled by more than 1
// inside its exponent it weighs exactly 0.
STEEL_CONST float kMaskedScore = -3.4028234663852886e+38F;

METAL_FUNC static void mma_fragment(thread mma_frag_t& D, thread mma_frag_t& A,
                                    thread mma_frag_t& B, thread mma_frag_t& C) {
    mma_mat_t D_mat;
    mma_mat_t A_mat;
    mma_mat_t B_mat;
    mma_mat_t C_mat;

    reinterpret_cast<thread mma_frag_t&>(A_mat.thread_elements()) = A;
    reinterpret_cast<thread mma_frag_t&>(B_mat.thread_elements()) = B;
    reinterpret_cast<thread mma_frag_t&>(C_mat.thread_elements()) = C;

    simdgroup_multiply_accumulate(D_mat, A_mat, B_mat, C_mat);
    D = reinterpret_cast<thread mma_frag_t&>(D_mat.thread_elements());
}

// One SIMD group's 8-row stripe of COLS 8x8 fragments. A thread holds two
// adjacent columns of one row of each fragment.
template <int COLS>
struct RowTile {
    STEEL_CONST int kFragCols = 8;

    mma_frag_t val_frags[COLS];

    METAL_FUNC constexpr void clear() thread {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < COLS; ++j) {
            val_frags[j] = mma_frag_t(0);
        }
    }

    METAL_FUNC constexpr thread mma_frag_t& frag_at(const short j) thread { return val_frags[j]; }

    // The row reductions take the thread's own columns first, then one exchange across the four
    // lanes that hold the row.
    METAL_FUNC void row_max(thread float* vals) const thread {
        float thr_reduce = metal::max(val_frags[0].x, val_frags[0].y);
        STEEL_PRAGMA_UNROLL
        for (short j = 1; j < COLS; ++j) {
            thr_reduce = metal::max(thr_reduce, metal::max(val_frags[j].x, val_frags[j].y));
        }
        float qgr_reduce = simd_shuffle_xor(thr_reduce, ushort(1));
        qgr_reduce = metal::max(thr_reduce, qgr_reduce);
        float sgr_reduce = simd_shuffle_xor(qgr_reduce, ushort(8));
        sgr_reduce = metal::max(qgr_reduce, sgr_reduce);
        vals[0] = metal::max(vals[0], sgr_reduce);
    }

    METAL_FUNC void row_sum(thread float* vals) const thread {
        float thr_reduce = val_frags[0].x + val_frags[0].y;
        STEEL_PRAGMA_UNROLL
        for (short j = 1; j < COLS; ++j) {
            thr_reduce += val_frags[j].x + val_frags[j].y;
        }
        float qgr_reduce = simd_shuffle_xor(thr_reduce, ushort(1));
        qgr_reduce = thr_reduce + qgr_reduce;
        float sgr_reduce = simd_shuffle_xor(qgr_reduce, ushort(8));
        sgr_reduce = qgr_reduce + sgr_reduce;
        vals[0] += sgr_reduce;
    }

    // exp2(v * scale - vals[0]) for unscaled scores v, the product and difference in one fused
    // multiply-add.
    METAL_FUNC void exp2_sub_scaled(thread float* vals, float scale) thread {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < COLS; ++j) {
            val_frags[j][0] = fast::exp2(metal::fma(val_frags[j][0], scale, -vals[0]));
            val_frags[j][1] = fast::exp2(metal::fma(val_frags[j][1], scale, -vals[0]));
        }
    }

    // Adds `bias` to the scores of a range of `count` columns: this thread holds the columns
    // `first` + 8 j and the next of fragment j, counted from the range's first column. A column
    // before the range counts negative, which the unsigned comparison takes as past its end.
    METAL_FUNC void add_in_range(int first, int count, float bias) thread {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < COLS; ++j) {
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < 2; jj++) {
                if (uint(first + j * kFragCols + jj) < uint(count)) {
                    val_frags[j][jj] += bias;
                }
            }
        }
    }

    // Loads a bias per column: `factor` times weights[c] for each of this thread's columns c in a
    // range of `count` columns, at least one, and 0 for its columns outside the range. This thread
    // holds the columns `first` + 8 j and the next of fragment j, counted from the range's first
    // column, at which `weights` points; a column before the range counts negative, which the
    // unsigned comparison takes as past its end. Every column reads the weight of its nearest
    // column in the range, so that no weight outside it is read, and the loads take no branch:
    // with a branch around each instead, dense attention with weights on every key took 11.0%
    // longer than without weights at 4,368 x 1,024 tokens of 32 heads of 128, where it takes 3.6%
    // longer. Every row of the stripe then holds the same values, which add_columns adds to a
    // stripe of scores.
    METAL_FUNC void load_in_range(const device float* weights, int first, int count,
                                  float factor) thread {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < COLS; ++j) {
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < 2; jj++) {
                const int column = first + j * kFragCols + jj;
                const float weight = weights[clamp(column, 0, count - 1)];
                val_frags[j][jj] = uint(column) < uint(count) ? weight * factor : 0.0f;
            }
        }
    }

    // Adds a bias per column, as load_in_range loads it, to the scores of every row.
    METAL_FUNC void add_columns(const thread RowTile& columns) thread {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < COLS; ++j) {
            val_frags[j] += columns.val_frags[j];
        }
    }

    // Adds pre-scaled column biases to a row selected by a scale of 1, or leaves it as it is
    // with a scale of 0.
    METAL_FUNC void add_scaled_columns(const thread RowTile& columns, float scale) thread {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < COLS; ++j) {
            val_frags[j] = metal::fma(columns.val_frags[j], float2(scale), val_frags[j]);
        }
    }

    // Masks a partial tile's scores of the keys it lacks, those at or past `valid`: this thread
    // holds the columns `first` + 8 j and the next of fragment j.
    METAL_FUNC void mask_past(short first, short valid) thread {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < COLS; ++j) {
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < 2; jj++) {
                if (first + j * kFragCols + jj >= valid) {
                    val_frags[j][jj] = kMaskedScore;
                }
            }
        }
    }

    METAL_FUNC void mul_by(thread float* vals) thread {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < COLS; ++j) {
            val_frags[j][0] *= vals[0];
            val_frags[j][1] *= vals[0];
        }
    }

    METAL_FUNC void div_by(thread float* vals) thread {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < COLS; ++j) {
            val_frags[j][0] /= vals[0];
            val_frags[j][1] /= vals[0];
        }
    }

    template <typename T>
    METAL_FUNC void load(const threadgroup T* src) thread {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < COLS; ++j) {
            const short off = j * kFragCols;
            val_frags[j][0] = static_cast<float>(src[off]);
            val_frags[j][1] = static_cast<float>(src[off + 1]);
        }
    }

    template <typename T>
    METAL_FUNC void store(device T* dst) const thread {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < COLS; ++j) {
            const short off = j * kFragCols;
            dst[off] = static_cast<T>(val_frags[j][0]);
            dst[off + 1] = static_cast<T>(val_frags[j][1]);
        }
    }
};

// The steps of one staged key tile, in a SIMD group's 8-row stripes of QF query fragments: scores,
// the online softmax, then the values, called in that order between the tile's staging barriers,
// each call compiling to its own unrolled code. Two parts of their form keep each kernel's code
// what it is with the steps written out in it. The score and value steps address the staged tile as
// the caller does: the dense and sparse kernels by the staging array and this thread's offset into
// it (StagedAt), the neighborhood kernels by a pointer to the thread's first element. Each kernel
// compiled through the other form took 1 to 3 more or fewer instructions in some pipelines, and
// the neighborhood patches kernel 0.5% longer at its 11x11x11 stage. And they load their operands
// into tiles the kernel keeps for all its key tiles: with tiles of their own, the two-fragment
// dense kernel's code changed.

// A staged tile addressed as the staging array and this thread's offset into it.
template <typename T>
struct StagedAt {
    const threadgroup T* array;
    int offset;
};

// The address of element `i` past this thread's first element of a staged tile.
template <typename T>
METAL_FUNC const threadgroup T* staged_element(const threadgroup T* first, int i) {
    return &first[i];
}

template <typename T>
METAL_FUNC const threadgroup T* staged_element(StagedAt<T> staged, int i) {
    return &staged.array[staged.offset + i];
}

// The tiles the score and value steps load their operands into: the query fragments as FP32, the
// staged keys, and a staged value fragment.
template <short QF, short TK>
struct OperandTiles {
    RowTile<1> query[QF];
    RowTile<TK> key;
    RowTile<1> value;
};

// scores[i] += Q[i] K^T over D = 8 TD dimensions: Q as FP16 pairs held in registers, TD a row, K
// staged transposed at `keys` (a pointer to this thread's first element, or a StagedAt) with row
// stride kLdk, TK fragments of 8 keys.
template <short QF, short TD, short TK, short kLdk, typename T, typename Staged>
METAL_FUNC void score_tile(thread RowTile<TK> (&scores)[QF],
                           const thread vec<T, 2> (&queries)[QF][TD], Staged keys,
                           thread OperandTiles<QF, TK>& operands) {
    STEEL_PRAGMA_UNROLL
    for (short dd = 0; dd < TD; dd++) {
        simdgroup_barrier(mem_flags::mem_none);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < QF; i++) {
            operands.query[i].frag_at(0) = float2(float(queries[i][dd].x), float(queries[i][dd].y));
        }
        operands.key.load(staged_element(keys, dd * 8 * kLdk));
        simdgroup_barrier(mem_flags::mem_none);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < QF; i++) {
            STEEL_PRAGMA_UNROLL
            for (short ik = 0; ik < TK; ik++) {
                mma_fragment(scores[i].frag_at(ik), operands.query[i].frag_at(0),
                             operands.key.frag_at(ik), scores[i].frag_at(ik));
            }
        }
    }
}

// One step of the online softmax over a stripe's unscaled scores, the trimmed form: each row's
// new running maximum is its raw maximum scaled once, which keeps the order, and each score is
// scaled inside its exponent, weights exp2(score * scale - maximum) summed into `sum`. When any
// row's maximum moved, the output and the sum are rescaled first, and with them any `rescaled`
// sums a kernel keeps against the same maximum. With kMasked, scores may be kMaskedScore: a row
// that has seen no other keeps it as its maximum and takes its exponents against 0, so its masked
// weights are exactly 0 whatever the scale.
template <bool kMasked, int COLS, int OCOLS, typename... Rescaled>
METAL_FUNC void fold_scores(thread RowTile<COLS>& scores, thread RowTile<OCOLS>& output,
                            thread float& maximum, thread float& sum, float scale,
                            thread Rescaled&... rescaled) {
    float raw_max[1] = {kMaskedScore};
    scores.row_max(raw_max);
    float new_max[1] = {metal::max(maximum, raw_max[0] * scale)};
    if (kMasked) {
        float shift[1] = {new_max[0] == kMaskedScore ? 0.0f : new_max[0]};
        scores.exp2_sub_scaled(shift, scale);
    } else {
        scores.exp2_sub_scaled(new_max, scale);
    }
    float tile_sum[1] = {0.0f};
    scores.row_sum(tile_sum);
    if (simd_any(new_max[0] != maximum)) {
        simdgroup_barrier(mem_flags::mem_none);
        float factor[1] = {fast::exp2(maximum - new_max[0])};
        sum = sum * factor[0] + tile_sum[0];
        output.mul_by(factor);
        ((rescaled *= factor[0]), ...);
    } else {
        sum = sum + tile_sum[0];
    }
    maximum = new_max[0];
}

// output[i] += weights[i] V: V staged by rows at `values` (a pointer to this thread's first
// element, or a StagedAt) with row stride kLdv, TK fragments of 8 keys by TD of 8 dimensions.
template <short QF, short TD, short TK, short kLdv, typename Staged>
METAL_FUNC void accumulate_values(thread RowTile<TD> (&output)[QF],
                                  thread RowTile<TK> (&weights)[QF], Staged values,
                                  thread OperandTiles<QF, TK>& operands) {
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TD; id++) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            operands.value.load(staged_element(values, ik * 8 * kLdv + id * 8));
            simdgroup_barrier(mem_flags::mem_none);
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < QF; i++) {
                mma_fragment(output[i].frag_at(id), weights[i].frag_at(ik),
                             operands.value.frag_at(0), output[i].frag_at(id));
            }
        }
    }
}

}  // namespace attention_tiles
}  // namespace kernels
}  // namespace kinomtl

#pragma METAL internals : disable
#endif
