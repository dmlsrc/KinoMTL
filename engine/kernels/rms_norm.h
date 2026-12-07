// The weighted RMSNorm kernel family's shared header: the argument-table slots, the function
// constant and the launch constants that rms_norm.metal and its host code both use.
#pragma once

namespace kinomtl {
namespace kernels {
namespace rms_norm {

// Argument-table slots, the kernels' [[buffer(n)]] indices.
enum Slot : unsigned int {
    kInputSlot = 0,
    kWeightSlot = 1,
    kEpsSlot = 2,
    kWeightOffsetSlot = 3,
    kOutputSlot = 4,
    kRowsSlot = 5,  // uint: the rows, for the simdgroup-row kernel
};

// Function constant indices.
enum FunctionConstant : unsigned int {
    kFeatureDimConstant = 0,
    kVectorsConstant = 1,  // uint: 4-element vectors a lane holds, in the simdgroup-row kernel
};

// Elements each thread reads per loop step, and the largest threadgroup the host launches; for
// the simdgroup-row kernel, the vectors a lane holds at most, so rows of up to 1,024 features,
// and the rows a threadgroup takes.
enum Launch : int {
    kReadsPerThread = 4,
    kMaxThreadgroupSize = 256,
    kMaxVectors = 8,
    kSimdRows = 8,
};

}  // namespace rms_norm
}  // namespace kernels
}  // namespace kinomtl
