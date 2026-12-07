// The LTX modulation kernel family's shared header, the transformer's and the diffusion
// decoder's: the argument-table slots, function constants, launch limits and parameter blocks that
// modulation.metal and its host code both use. Every field is a 4-byte scalar, so the layouts
// agree.
#pragma once

namespace kinomtl {
namespace ltx2 {
namespace modulation {

// Argument-table slots.
enum Slot : unsigned int {
    kInput = 0,      // FP16 rows
    kOutput = 1,     // FP16 rows
    kScale = 2,      // F32 modulation row, or rows a token row index picks
    kShift = 3,      // F32 modulation row, likewise
    kTokenRows = 4,  // uint per token: its modulation row (kIndexedConstant)
    kParams = 5,
    kTable = 6,      // F32 table rows, for the modulation rows kernel
    kEmbedding = 7,  // the timestep embedding's rows, F16 or F32
    kLogits = 8,     // FP16 head gate logits
    kWeight = 9,     // FP16 norm weight, one per feature (kWeightedRmsNorm)
};

// Function constant indices.
enum FunctionConstant : unsigned int {
    kFeatureDimConstant = 0,  // uint: a row's features
    kNormalizeConstant = 1,   // uint: a Norm, applied before modulating
    kIndexedConstant = 2,     // uint: 1 to read each token's modulation row from kTokenRows
    kVectorsConstant = 3,     // uint: 4-element vectors each thread holds of its row
    // uint: rows a threadgroup takes, one a simdgroup, whose lanes hold the row and sum it with
    // simd_sum alone; 1 for one row across the threadgroup, summed through threadgroup memory.
    kRowsConstant = 4,
};

// What a row is normalized with before it is modulated.
enum Norm : unsigned int {
    kNoNorm = 0,
    kRmsNorm = 1,    // x * rsqrt(mean(x^2) + eps)
    kLayerNorm = 2,  // (x - mean(x)) * rsqrt(var(x) + eps), no affine parameters
    // x * rsqrt(mean(x^2) + eps) * weight, rounded to FP16, then modulated in FP16 steps: times
    // 1 + scale, then plus shift, with the scale, 1 + scale, the shift and each result rounded to
    // FP16, as the diffusion decoder's AdaLN computes it.
    kWeightedRmsNorm = 3,
};

enum Launch : int {
    kMaxVectors = 8,  // per thread, so a row of up to kMaxVectors * 4 * 256 features
    kMaxThreadgroupSize = 256,
    kSimdRows = 8,  // rows a threadgroup takes when a row fits one simdgroup
};

// AdaLN and modulation: out = norm(x) * (1 + scale) + shift.
struct ModulateParams {
    unsigned int rows;
    unsigned int row_stride;  // floats between a token's modulation rows and the next row's
    float eps;
};

// out[r][k][n] = table[k][n] + embedding[r][first + k * step][n] for k below count.
struct RowsParams {
    unsigned int width;            // features, n
    unsigned int count;            // table rows, k
    unsigned int rows;             // embedding rows, r
    unsigned int embedding_count;  // rows each embedding row r holds
    unsigned int first;            // the first of them this table adds to
    unsigned int step;             // 1: table row k takes embedding row first + k; 0: all first
};

// Head gate: out[t][h * head_dim + i] = x[t][h * head_dim + i] * 2 * sigmoid(logits[t][h]).
struct GateParams {
    unsigned int rows;
    unsigned int heads;
    unsigned int head_dim;
    unsigned int logit_row_stride;  // elements between a token's logits and the next token's
};

// Keyframe marker: x[row][n] += embedding[n] for the rows of [first_a, first_a + count_a), then
// of [first_b, first_b + count_b).
struct MarkerParams {
    unsigned int width;  // features, a multiple of 4
    unsigned int first_a;
    unsigned int count_a;
    unsigned int first_b;
    unsigned int count_b;
};

}  // namespace modulation
}  // namespace ltx2
}  // namespace kinomtl
