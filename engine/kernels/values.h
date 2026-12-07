// The value kernel family's shared header: the argument-table slots, launch shapes and parameter
// blocks that values.metal and its host code both use. Every field is a 4-byte scalar, so the
// layouts agree in MSL and C++.
#pragma once

namespace kinomtl {
namespace kernels {
namespace values {

// Slots of kinomtl_values_fill_zero: words [0, count) of a buffer set to zero.
enum FillSlot : unsigned int {
    kFillOutput = 0,  // U32
    kFillCount = 1,
};

// Slots of kinomtl_values_first_nonfinite_*: the lowest index among `count` values of one that is
// not finite. The result word, zero before the scan, ends as 0xFFFFFFFF less that index, or zero
// when every value is finite.
enum ScanSlot : unsigned int {
    kScanValues = 0,  // F16 or F32
    kScanResult = 1,  // U32, updated atomically
    kScanCount = 2,
};

enum ScanLaunch : unsigned int {
    kScanPerThread = 8,  // values a thread reads, a grid's width apart
    kScanThreadgroupSize = 256,
};

// Slots of kinomtl_values_map_*: rows of a matrix converted into another's, each value through
// one operation in FP32, then rounded once.
enum MapSlot : unsigned int {
    kMapSource = 0,  // TS: value n of source row r at r * row_stride + n
    kMapRows = 1,    // U32 [rows]: the source row of each output row, with `gather`
    kMapOutput = 2,  // TD [rows][columns]
    kMapParams = 3,
};

enum MapOperation : unsigned int {
    kMapCopy = 0,    // the value
    kMapAdd = 1,     // the value plus `addend`
    kMapExpAdd = 2,  // exp of the value, plus `addend`
};

enum MapLaunch : unsigned int {
    kMapThreadgroupSize = 64,
};

// Slots of kinomtl_values_silu_mul_f16: SiLU of a row's first `hidden` values times its next
// `hidden`, a gate/up product's rows into the hidden units, four a thread.
enum SiluMulSlot : unsigned int {
    kSiluMulInput = 0,   // F16 [rows][2 * hidden]: the gate's values, then the up's
    kSiluMulOutput = 1,  // F16 [rows][hidden]
    kSiluMulParams = 2,
};

enum SiluMulLaunch : unsigned int {
    kSiluMulThreadgroupSize = 256,
};

struct SiluMulParams {
    unsigned int rows;
    unsigned int vectors;  // hidden / 4
};

struct MapParams {
    unsigned int rows;        // output rows
    unsigned int columns;     // values in a row
    unsigned int row_stride;  // source values from one row to the next
    unsigned int operation;   // MapOperation
    unsigned int gather;      // 1: output row k reads source row rows[k]; 0: row k
    float addend;
};

}  // namespace values
}  // namespace kernels
}  // namespace kinomtl
