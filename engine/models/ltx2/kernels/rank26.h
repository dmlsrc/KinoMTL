// The rank-26 feed-forward kernels' shared header: the argument-table slots, function constants
// and parameter blocks that rank26.metal and its host code both use. Every parameter field is a
// 4-byte scalar, so the layouts agree in MSL and C++.
//
// The kernels run AlphaTensor's rank-26 scheme (engine/kernels/rank26_scheme.h) in its catalog's
// layout, 012: A in 2 x 4 blocks and B in 4 x 4, as 26 block products. Forms are summed in FP32
// and rounded to FP16.
#pragma once

namespace kinomtl {
namespace ltx2 {
namespace rank26 {

enum Size : int {
    kThreadgroup = 256,  // threads per threadgroup of every kernel
};

// Argument-table slots.
enum Slot : unsigned int {
    kSource = 0,    // FP16: rows for left forms, a weight for weight forms
    kForms = 1,     // FP16 forms, [26][rows][columns]
    kProducts = 2,  // F32 products, [26][rows][columns]
    kOutput = 3,    // FP16 rows
    kBias = 4,      // F32 [columns of the whole output]
    kGate = 5,      // F32 rows of factors, gate_row_stride apart (0: one row for all)
    kResidual = 6,  // FP16 rows laid out as the output, which may be the output itself
    kParams = 7,
};

// Function constant indices of the combine kernels; each uint 0 or 1.
enum FunctionConstant : unsigned int {
    kBiasConstant = 0,      // add Bias[n]
    kGateConstant = 1,      // multiply by Gate[u * gate_row_stride + n]
    kResidualConstant = 2,  // add Residual[u][n]
};

// Left forms: form p, row r < block_rows, column c < block_columns, is the signed sum of
// A[i * block_rows + r][j * block_columns + c] over A's blocks (i, j), rows at or past `rows`
// reading zero, at forms[(p * block_rows + r) * block_columns + c].
struct LeftFormsParams {
    unsigned int rows;           // A's rows
    unsigned int block_rows;     // rows of a block: rows / 2 rounded up
    unsigned int block_columns;  // columns of a block: A's columns / 4
    unsigned int row_stride;     // elements from one row of A to the next
};

// Weight forms of B = W^T for a weight W stored [N][K]: B's block (i, j) element (k, n) is
// W[(j * block_columns + n) * row_stride + i * block_stride + k], and form p, element (n, k), is
// the signed sum of the blocks at forms[(p * block_columns + n) * block_rows + k]: each form
// stored [N][K] again, for a product that reads B transposed.
struct WeightFormsParams {
    unsigned int block_rows;     // K of a block: B's rows / 4
    unsigned int block_columns;  // N of a block: B's columns / 4
    unsigned int block_stride;   // elements from one of B's block rows to the next
    unsigned int row_stride;     // elements from one row n of W to the next
};

// Combines: output block (i, j), row r < block_rows, column c < block_columns, is the signed sum of
// the 26 products at products[(p * block_rows + r) * block_columns + c]; its row is
// i * block_rows + r, its column j * block_columns + c.
struct CombineParams {
    unsigned int rows;  // output rows; the rest of the last block are not written
    unsigned int block_rows;
    unsigned int block_columns;
    unsigned int row_stride;       // elements from one output row to the next
    unsigned int gate_row_stride;  // floats from one row of gates to the next, 0: one row for all
};

}  // namespace rank26
}  // namespace ltx2
}  // namespace kinomtl
