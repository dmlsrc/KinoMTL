// The fused query/key norm and split RoPE kernel family's shared header: the argument-table
// slots, function constants, launch limits and parameter block that rope.metal and its host code
// both use. Every field is a 4-byte scalar, so the layouts agree.
#pragma once

namespace kinomtl {
namespace kernels {
namespace rope {

// Argument-table slots.
enum Slot : unsigned int {
    kInput = 0,      // FP16 rows of heads * head_dim
    kOutput = 1,     // FP16 rows, which may be the input
    kWeight = 2,     // FP16 RMSNorm weight, one per feature
    kPositions = 3,  // F32 scaled positions, axes per token
    kGrid = 4,       // F32 frequencies
    kParams = 5,
};

// Function constant indices.
enum FunctionConstant : unsigned int {
    kFeatureDimConstant = 0,   // uint: heads * head_dim
    kHalfConstant = 1,         // uint: head_dim / 2, a multiple of 4
    kAxesConstant = 2,         // uint: position axes
    kPairVectorsConstant = 3,  // uint: 4-pair vectors each thread holds of its row
};

enum Launch : int {
    kMaxPairVectors = 4,  // per thread, so a row of up to kMaxPairVectors * 8 * 256 features
    kMaxThreadgroupSize = 256,
};

struct Params {
    unsigned int rows;
    unsigned int padding;          // unrotated pairs at the front of a row's pairs
    unsigned int position_stride;  // floats between one token's positions and the next one's
    float eps;
};

}  // namespace rope
}  // namespace kernels
}  // namespace kinomtl
