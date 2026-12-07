// The rank-26 projection kernels' shared header: the argument-table slots, function constants and
// parameter blocks that rank26_projection.metal and its host code both use. Every parameter field
// is a 4-byte scalar, so the layouts agree in MSL and C++.
//
// A projection y = x W^T + b runs as 26 block products of one tensor-axis layout of the rank-26
// scheme (rank26_scheme.h): A, the input rows, in m x k blocks; B = W^T, the kn
// weight [K][N] that Linear prepares for the attention projections, in k x n; the output in m x n.
#pragma once

namespace kinomtl {
namespace ltx2 {
namespace rank26_projection {

enum Size : int {
    kThreadgroup = 256,  // threads per threadgroup of every kernel
};

// Argument-table slots.
enum Slot : unsigned int {
    kSource = 0,    // FP16: rows for left forms, the kn weight [K][N] for weight forms
    kForms = 1,     // FP16 forms, [26][block rows][block columns]
    kProducts = 2,  // F32 products, [26][block rows][block columns]
    kOutput = 3,    // FP16 or F32 rows
    kBias = 4,      // F32 [N]
    kGate = 5,      // F32 [N], one row of factors for every output row
    kResidual = 6,  // rows laid out as the output, which may be the output itself
    kParams = 7,
};

// Function constant indices of the combine kernels; each uint 0 or 1.
enum FunctionConstant : unsigned int {
    kBiasConstant = 0,        // add Bias[n]
    kAccumulateConstant = 1,  // multiply by Gate[n], then add Residual[u][n]
};

// Left forms: A's block (i, j), i < m, j < k, holds input rows i * block_rows + r, those at or past
// `rows` reading zero, and columns j * block_columns + c; form p, element (r, c), is at
// forms[(p * block_rows + r) * block_columns + c].
struct LeftParams {
    unsigned int rows;           // the chunk's rows
    unsigned int block_rows;     // rows / m, rounded up
    unsigned int block_columns;  // K / k
    unsigned int row_stride;     // elements from one input row to the next
};

// Weight forms: B's block (i, j), i < k, j < n, element (r, c) is the kn weight's
// W[(i * block_rows + r) * row_stride + j * block_columns + c]; form p, element (r, c), is at
// forms[(p * block_rows + r) * block_columns + c], each form [K / k][N / n] for products that read
// B as [K][N].
struct WeightParams {
    unsigned int block_rows;     // K / k
    unsigned int block_columns;  // N / n
    unsigned int row_stride;     // elements from one weight row to the next: N
};

// Combine: output block (i, j), i < m, j < n, row r < block_rows, column c < block_columns, is the
// signed sum of the 26 products at products[(p * block_rows + r) * block_columns + c]; it is output
// row i * block_rows + r, column j * block_columns + c. Rows at or past `rows` are not written.
struct CombineParams {
    unsigned int rows;
    unsigned int block_rows;
    unsigned int block_columns;  // N / n
    unsigned int row_stride;     // elements from one output row to the next
};

}  // namespace rank26_projection
}  // namespace ltx2
}  // namespace kinomtl
