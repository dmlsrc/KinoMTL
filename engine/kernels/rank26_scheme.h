// AlphaTensor's rank-26 scheme, in the coefficient tables that rank-26 kernels and their host code
// share with MSL. The scheme computes a product A B with A split into 2 x 4 blocks and B into
// 4 x 4 as 26 block products where the blocks' own products number 32: product p multiplies a
// signed sum of A's blocks, the form U_p, by a signed sum of B's, V_p, and signed sums of the 26
// products give the output's 2 x 4 blocks. Every coefficient is -1, 0 or 1.
//
// Coefficients: the rank-26 factorization of the 2x4x4 matrix multiplication tensor found by
// AlphaTensor (A. Fawzi et al., "Discovering faster matrix multiplication algorithms with
// reinforcement learning", Nature 610, 47-53, 2022), Copyright 2022 DeepMind Technologies Limited,
// licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The tables are the
// integer entry 2x4x4-r26-alphatensor_Z of the Matrix Multiplication Catalog
// (https://github.com/solven-eu/matmulcatalog, revision de268107), which re-encodes AlphaTensor's
// factorizations_r.npz, used unchanged. See THIRD_PARTY_LICENSES.md.
//
// Layout "abc" gives axis a of the 2 x 4 x 4 product the role of m, axis b of k and axis c of n:
// A is m x k blocks, B k x n, the output m x n. A layout's U[p][i * k + j] is A's block (i, j) in
// form p, its V[p][i * n + j] B's block (i, j), and its W[p][j * m + i] product p's coefficient in
// the output's block (i, j), column-major. Layout 012 is the catalog's own tables, kU, kV and kW;
// 102 and 120 are the same 26 products re-indexed edge by edge, derived here at compile time. Each
// table is one edge of the tensor: kU joins axes 0 and 1, kV axes 1 and 2, and kW axes 2 and 0, so
// 120 takes the catalog's tables in other roles and 102 takes each edge reversed.
#pragma once

#ifdef __METAL_VERSION__
#define KINOMTL_RANK26_TABLE constexpr constant
#define KINOMTL_RANK26_CONSTANT constant
#define KINOMTL_RANK26_VIEW(value) (value)
#else
#include <span>
#define KINOMTL_RANK26_VIEW(value) (std::span(value))
#define KINOMTL_RANK26_TABLE inline constexpr
#define KINOMTL_RANK26_CONSTANT
#endif

namespace kinomtl {
namespace kernels {
namespace rank26_scheme {

enum Size : int {
    kRank = 26,
    kLeftBlocks = 8,    // A's 2 x 4 blocks
    kRightBlocks = 16,  // B's 4 x 4 blocks
    kOutputBlocks = 8,  // the output's 2 x 4 blocks
};

// clang-format off: one product's coefficients per row
// kU[p][i * 4 + j]: A's block (i, j) in form U_p.
KINOMTL_RANK26_TABLE int kU[kRank][kLeftBlocks] = {
    { 0,  0,  1,  0,  0,  0,  0,  0},
    { 0,  1, -1,  0,  0,  0,  0,  0},
    { 0,  0,  1,  0,  0, -1,  0,  0},
    { 0,  0,  1,  0,  0,  0, -1,  0},
    { 0,  0,  1,  0,  0,  0, -1, -1},
    { 0,  0,  0,  0,  0,  0,  1,  1},
    { 0,  0,  0,  0,  0,  1, -1,  0},
    { 0,  0,  0,  0,  1,  0,  1,  1},
    { 1,  0,  0,  0,  0,  0,  1,  1},
    { 0,  0,  0,  0,  0,  1,  0,  0},
    { 1,  0,  0,  0,  0, -1,  0,  0},
    { 0,  1,  0,  0,  0, -1,  0,  0},
    { 0,  1,  0, -1,  0, -1,  0,  0},
    { 0,  1,  0, -1,  0, -1,  0,  1},
    { 0,  1,  0, -1,  0,  0,  0,  0},
    { 1, -1,  0,  0,  0,  0,  0,  0},
    { 0,  0,  0,  0,  1, -1,  0,  0},
    { 0,  0,  1,  1,  0,  0, -1, -1},
    { 1,  0,  0,  0,  0,  0,  0,  0},
    { 1,  0,  1,  1,  0,  0,  0,  0},
    { 1,  0,  0,  0, -1,  0,  0,  0},
    { 1,  0,  0,  0, -1,  0,  0,  1},
    { 0,  0,  0,  0,  1,  0,  0, -1},
    { 1,  0,  0, -1, -1,  0,  0,  1},
    { 0,  0,  0,  0,  0,  0,  0,  1},
    { 0,  0,  0,  1,  0,  0,  0,  0},
};

// kV[p][i * 4 + j]: B's block (i, j) in form V_p.
KINOMTL_RANK26_TABLE int kV[kRank][kRightBlocks] = {
    { 0,  0,  0,  0,  0,  0,  0,  1, -1,  0,  0,  1,  0,  0,  0,  0},
    { 0,  0,  0,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  0,  0},
    { 0,  0,  0,  0,  0,  0,  0,  1,  0,  1,  0,  0,  0,  0,  0,  0},
    { 0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0, -1,  0,  0,  0,  1},
    { 0,  0,  0,  0,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0,  0, -1},
    { 0,  0,  0,  1,  0,  0,  0,  0, -1,  0,  0,  0,  0,  0,  0,  0},
    { 0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0,  0},
    { 0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0},
    { 0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0},
    { 0,  1,  0,  0,  1,  1,  0,  0,  0,  1,  0,  0,  0,  0,  0,  0},
    { 0,  1,  0,  0,  0,  0, -1,  0,  0,  0,  0,  0,  0,  0,  0,  0},
    { 0,  0,  0,  0,  0,  1,  1, -1,  0,  0,  0,  0,  0,  1,  0,  0},
    { 0,  0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  0,  0, -1,  0,  0},
    { 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0,  0},
    { 0,  0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0},
    { 0,  0,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0},
    { 0,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0},
    { 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0,  0,  0,  0,  1},
    { 1,  0, -1, -1,  0,  0, -1,  0,  0,  0,  1,  0,  0,  0,  0,  0},
    { 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0},
    { 0,  1,  1,  1,  0,  0,  0,  0,  0,  0, -1,  0,  0,  0,  1,  0},
    { 1,  0,  0, -1,  0,  0,  0,  0,  0,  0, -1,  0,  0,  0,  1,  0},
    { 1,  0,  0, -1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0},
    { 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0,  0,  0, -1,  0},
    { 1,  0,  0, -1,  0,  0,  0,  0, -1,  0,  0,  0,  1,  1,  0,  0},
    { 0,  0,  0,  0,  1,  0,  0,  0,  0,  0,  1,  0,  1,  0, -1, -1},
};

// kW[p][j * 2 + i]: product p in the output's block (i, j), column-major as the catalog orders it.
KINOMTL_RANK26_TABLE int kW[kRank][kOutputBlocks] = {
    { 0,  0,  0,  0,  0,  0,  1,  1},
    { 0,  0,  1,  0,  0,  0,  1,  0},
    { 0,  0,  1,  0,  0,  0,  0, -1},
    { 0,  0,  0,  0,  0,  0,  0,  1},
    { 1,  0,  0,  0,  0,  0,  1,  1},
    {-1, -1,  0,  0,  0,  0, -1, -1},
    { 0,  0,  0, -1,  0,  0,  0, -1},
    { 0,  1,  0,  0,  0, -1,  0,  1},
    { 1,  0,  0,  0,  0,  1,  1,  0},
    { 0,  0,  1,  1,  0,  0,  0,  0},
    { 0,  0,  1,  0,  0,  1,  0,  0},
    { 0,  0,  1,  0,  0,  0,  0,  0},
    { 0, -1,  1,  1,  0,  0,  0,  0},
    { 0, -1,  0,  1,  0,  0,  0,  0},
    { 1,  1, -1, -1,  0,  0,  0,  0},
    { 0,  0,  1,  0, -1,  0,  0,  0},
    { 0,  0,  0,  1,  0, -1,  0,  0},
    { 1,  0,  0,  0,  0,  0,  1,  0},
    { 0,  0,  0,  0, -1, -1,  0,  0},
    {-1,  0,  0,  0,  1,  0, -1,  0},
    { 0,  0,  0,  0,  0, -1,  0,  0},
    { 1,  0,  0,  0,  1,  1,  0,  0},
    { 1,  1,  0,  0,  1,  1,  0,  0},
    { 1,  0,  0,  0,  1,  0,  0,  0},
    { 0,  1,  0,  0,  0,  0,  0,  0},
    { 1,  0,  0,  0,  0,  0,  0,  0},
};
// clang-format on

// The 26 products' coefficients over a grid of `Blocks` blocks, rows[p][block].
template <int Blocks>
struct Table {
    int rows[kRank][Blocks];
};

// The reverse of the edge `stored` holds, a grid of `Rows` x `Columns` blocks row-major: block
// (j, i) of the result is block (i, j) of `stored`.
template <int Rows, int Columns>
constexpr Table<Rows * Columns> reversed(
    KINOMTL_RANK26_CONSTANT const int (&stored)[kRank][Rows * Columns]) {
    Table<Rows * Columns> table{};
    // The host uses fixed-extent spans over the same arrays that Metal compiles.
    for (int p = 0; p < kRank; ++p) {
        auto& row = KINOMTL_RANK26_VIEW(table.rows)[p];
        const auto& source = KINOMTL_RANK26_VIEW(stored)[p];
        for (int i = 0; i < Rows; ++i) {
            for (int j = 0; j < Columns; ++j) {
                KINOMTL_RANK26_VIEW(row)
                [j * Rows + i] = KINOMTL_RANK26_VIEW(source)[i * Columns + j];
            }
        }
    }
    return table;
}

// Layout 102: A 4 x 2 blocks, B 2 x 4, the output 4 x 4. Its U is kU reversed (axes 1, 0), its V
// is kW reversed (axes 0, 2), its W is kV reversed (axes 2, 1).
enum : int { kM102 = 4, kK102 = 2, kN102 = 4 };
KINOMTL_RANK26_TABLE Table<8> kU102 = reversed<2, 4>(kU);
KINOMTL_RANK26_TABLE Table<8> kV102 = reversed<4, 2>(kW);
KINOMTL_RANK26_TABLE Table<16> kW102 = reversed<4, 4>(kV);

// Layout 120: A 4 x 4 blocks, B 4 x 2, the output 4 x 2. Its U is kV (axes 1, 2), its V is kW
// (axes 2, 0), its W is kU (axes 0, 1).
enum : int { kM120 = 4, kK120 = 4, kN120 = 2 };

#undef KINOMTL_RANK26_VIEW

#ifdef __METAL_VERSION__
// The kernels' shared code: the sums over a table, the left forms and the combines' sums.

// The FP32 sum of values[i] times coefficients[i], each -1, 0 or 1, term by term in index order
// from the first nonzero term. Unrolled, the table's zeros drop out at compile time.
template <int Count>
inline float4 signed_sum(constant const int* coefficients, thread const float4* values) {
    float4 sum = 0.0f;
    bool started = false;
#pragma clang loop unroll(full)
    for (int i = 0; i < Count; ++i) {
        const int coefficient = coefficients[i];
        if (coefficient != 0) {
            const float4 term = coefficient > 0 ? values[i] : -values[i];
            sum = started ? sum + term : term;
            started = true;
        }
    }
    return sum;
}

// The 26 forms of `values`, rounded to FP16, at `out` plus each form's `count` elements.
template <int Count>
inline void store_forms(constant const int (*table)[Count], thread const float4* values,
                        device half* out, ulong count) {
#pragma clang loop unroll(full)
    for (int f = 0; f < kRank; ++f) {
        *(device half4*)(out + ulong(f) * count) = half4(signed_sum<Count>(table[f], values));
    }
}

// One thread per four columns of one row of A's M x K blocks: the 26 left forms there. Element
// (r, c) of A's block (i, j) is in row i * p.block_rows + r of `source`, rows p.row_stride apart,
// at column j * p.block_columns + c, rows at or past p.rows reading zero; form f's element (r, c)
// is at forms[(f * p.block_rows + r) * p.block_columns + c].
template <int M, int K, typename Params>
inline void left_forms(constant const int (*u)[M * K], const device half* source,
                       device half* forms, constant Params& p, uint2 position) {
    const uint c = position.x * 4;
    const uint r = position.y;
    if (c >= p.block_columns || r >= p.block_rows) {
        return;
    }
    float4 blocks[M * K];
#pragma clang loop unroll(full)
    for (uint i = 0; i < M; ++i) {
        const uint row = i * p.block_rows + r;
#pragma clang loop unroll(full)
        for (uint j = 0; j < K; ++j) {
            blocks[i * K + j] =
                row < p.rows ? float4(*(const device half4*)(source + ulong(row) * p.row_stride +
                                                             j * p.block_columns + c))
                             : float4(0.0f);
        }
    }
    store_forms<M * K>(u, blocks, forms + ulong(r) * p.block_columns + c,
                       ulong(p.block_rows) * p.block_columns);
}

// The output's `Blocks` blocks at one position of the 26 products, `products` plus each product's
// `count` elements: block o summed from w[p][o] term by term in product order from the first
// nonzero term.
template <int Blocks>
inline void combine_products(constant const int (*w)[Blocks], const device float* products,
                             ulong count, thread float4* blocks) {
    bool started[Blocks];
#pragma clang loop unroll(full)
    for (int o = 0; o < Blocks; ++o) {
        blocks[o] = 0.0f;
        started[o] = false;
    }
#pragma clang loop unroll(full)
    for (int f = 0; f < kRank; ++f) {
        const float4 product = *(const device float4*)(products + ulong(f) * count);
#pragma clang loop unroll(full)
        for (int o = 0; o < Blocks; ++o) {
            const int coefficient = w[f][o];
            if (coefficient != 0) {
                const float4 term = coefficient > 0 ? product : -product;
                blocks[o] = started[o] ? blocks[o] + term : term;
                started[o] = true;
            }
        }
    }
}
#endif

}  // namespace rank26_scheme
}  // namespace kernels
}  // namespace kinomtl
