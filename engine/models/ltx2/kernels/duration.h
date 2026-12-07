// The duration head kernel family's shared header: argument-table slots, launch constants and
// parameter structs that duration.metal and its host code both use. Every field is a 4-byte
// scalar, so the layouts agree in MSL and C++.
#pragma once

namespace kinomtl {
namespace ltx2 {
namespace duration {

// The threads of each threadgroup the family launches, and the most tokens the pooling takes.
// Enumerators, because MSL keeps program-scope variables in the constant address space.
enum Launch : unsigned int {
    kThreads = 256,
    kMaxTokens = 4096,
};

// Slots of kinomtl_duration_add_rows: one vector added to each row of a run of rows, in place.
enum AddRowsSlot : unsigned int {
    kAddRowsMatrix = 0,  // F32 [rows][width]
    kAddRowsVector = 1,  // F32 [width]
    kAddRowsParams = 2,
};

struct AddRowsParams {
    unsigned int first;  // the run's first row
    unsigned int rows;   // its rows
    unsigned int width;
};

// Slots of kinomtl_duration_pool: one learned query attending to every token, a threadgroup for
// each head.
enum PoolSlot : unsigned int {
    kPoolQuery = 0,        // F32 [width]: the learned query token
    kPoolQueryWeight = 1,  // F32 [width][width]: the attention's query projection, [out][in]
    kPoolQueryBias = 2,    // F32 [width]
    kPoolKeysValues = 3,   // F32 [tokens][2 width]: each token's key, then its value
    kPoolOutput = 4,       // F32 [width]: each head's attended value in its columns
    kPoolParams = 5,
};

struct PoolParams {
    unsigned int width;       // heads x head_width
    unsigned int head_width;  // dividing kThreads
    unsigned int tokens;      // 1 to kMaxTokens
    float scale;              // of the scores, 1 / sqrt(head_width)
};

// Slots of kinomtl_duration_tail: the attention's output projection, the hidden layer with tanh
// GELU and the output with its exponential, in one threadgroup.
enum TailSlot : unsigned int {
    kTailPooled = 0,        // F32 [width]
    kTailOutWeight = 1,     // F32 [width][width], [out][in]
    kTailOutBias = 2,       // F32 [width]
    kTailHiddenWeight = 3,  // F32 [hidden][width]
    kTailHiddenBias = 4,    // F32 [hidden]
    kTailLastWeight = 5,    // F32 [hidden]
    kTailLastBias = 6,      // F32 [1]
    kTailResult = 7,        // F32 [2]: the log of the seconds, then the seconds
    kTailParams = 8,
};

struct TailParams {
    unsigned int width;   // 1 to kThreads
    unsigned int hidden;  // 1 to kThreads
};

}  // namespace duration
}  // namespace ltx2
}  // namespace kinomtl
