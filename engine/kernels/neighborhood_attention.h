// The neighborhood attention kernel family's shared header: the argument-table slots, function
// constants, shapes and parameter block that neighborhood_attention.metal and its host code both
// use. Every field is a 4-byte scalar, so the layouts agree in MSL and C++.
#pragma once

namespace kinomtl {
namespace kernels {
namespace neighborhood_attention {

// Argument-table slots. Every tensor holds a row of heads * 64 channels per token, head-major,
// at its own row stride.
enum Slot : unsigned int {
    kQueries = 0,  // FP16 [tokens, QUERY_STRIDE]
    kKeys = 1,     // FP16 [tokens, KEY_STRIDE]
    kValues = 2,   // FP16 [tokens, VALUE_STRIDE]
    kOutput = 3,   // FP16 [tokens, OUTPUT_STRIDE], which may be the queries
    kParams = 4,
};

// Function constant indices: the runs kernel's window and query block, and both kernels' row
// strides.
enum FunctionConstant : unsigned int {
    kWindowFramesConstant = 0,  // uint: the window, odd on each axis
    kWindowHeightConstant = 1,
    kWindowWidthConstant = 2,
    kBlockFramesConstant = 3,  // uint: the query block, 32 queries
    kBlockHeightConstant = 4,
    kBlockWidthConstant = 5,
    kNarrowConstant = 6,       // uint: 1 if the grid is narrower than a key run
    kQueryStrideConstant = 7,  // uint: elements from one token's row to the next
    kKeyStrideConstant = 8,
    kValueStrideConstant = 9,
    kOutputStrideConstant = 10,
};

enum Shape : unsigned int {
    kHeadDim = 64,            // the one head width
    kKeyRun = 16,             // keys a run stages at once
    kQueryBlock = 32,         // queries a threadgroup computes, of one head
    kThreads = 128,           // four SIMD groups of 8 query rows
    kRunsThreadCap = 512,     // threads the runs kernel is built for
    kPatchesThreadCap = 768,  // and the patches kernel
    kPatchWindow = 11,        // the patches kernel's window on every axis
    kPatchFrames = 8,         // its query block: 8 frames by a 2 x 2 patch
    kPatchSide = 2,           // its patch's rows and columns
    kPatchMinFrames = 18,     // the grid it takes: a block's frames and a window less one
    kPatchMinSide = 12,       // a patch's windows' union, 4 x 4 key patches three to a side
    kMaxWindow = 11,          // the largest window on any axis
};

struct Params {
    unsigned int frames;  // the grid
    unsigned int height;
    unsigned int width;
    unsigned int frame_blocks;  // query blocks along frames: grid z is head * frame_blocks + block
};

}  // namespace neighborhood_attention
}  // namespace kernels
}  // namespace kinomtl
