// The LTX diffusion video decoder's kernel family's shared header: the argument-table slots,
// function constants and parameter blocks that diffusion_decoder.metal and its host code both
// use. Every field is a 4-byte scalar, so the layouts agree.
#pragma once

namespace kinomtl {
namespace ltx2 {
namespace diffusion_decoder {

// Every stage's attention heads are 64 wide; their rotary channels are [0, 16) by the token's
// frame, [16, 40) by its row and [40, 64) by its column, in adjacent pairs.
enum Head : unsigned int {
    kHeadDim = 64,
    kRotaryFrames = 16,
    kRotaryRows = 24,
    kRotaryColumns = 24,
};

// Slots of ltx_qk_norm_rope.
enum QkSlot : unsigned int {
    kQkInput = 0,      // F16 rows of `width` values, input_row_stride apart
    kQkWeight = 1,     // F16: the prepared weight of Q's `width` outputs, then K's
    kQkBias = 2,       // F32 [2 * width]: Q's biases, then K's
    kQkQueryNorm = 3,  // F16 [64]
    kQkKeyNorm = 4,    // F16 [64]
    kQkRotary = 5,     // F32 (cos, sin) pairs: the frames' table, then the rows', then the columns'
    kQkQuery = 6,      // F16 rows of `width`, query_row_stride apart
    kQkKey = 7,        // F16 rows of `width`, key_row_stride apart
    kQkParams = 8,
};

// Function constants of ltx_qk_norm_rope.
enum QkConstant : unsigned int {
    // uint 0 or 1: the weight is [2 * width][width] (the checkpoint's layout), read transposed,
    // or else [width][2 * width].
    kQkTransposedConstant = 0,
    // uint: the width and the row strides of the input and of both outputs compiled in, or 0 to
    // read them from QkParams. At the stage-5 shape compiled-in widths ran 75.4 ms against 78.7 to
    // 84.3 read at run time.
    kQkWidthConstant = 1,
    kQkInputStrideConstant = 2,
    kQkOutputStrideConstant = 3,
};

struct QkParams {
    unsigned int rows;
    unsigned int width;
    unsigned int
        grid_height;  // the call grid's rows and columns; its tokens are (t, h, w) in order
    unsigned int grid_width;
    unsigned int input_row_stride;
    unsigned int query_row_stride;
    unsigned int key_row_stride;
    unsigned int rotary_rows;     // the rows' table's first pair, in pairs
    unsigned int rotary_columns;  // the columns' table's first pair
    float eps;
};

// Slots of ltx_context_sharpen.
enum SharpenSlot : unsigned int {
    kSharpenInput = 0,   // F16 [frames][height][width][channels]
    kSharpenOutput = 1,  // F16, laid out as the input
    kSharpenParams = 2,
};

// Function constants of ltx_context_sharpen; the family's constants share one index space.
enum SharpenConstant : unsigned int {
    kSharpenRadiusConstant = 4,  // uint: the taps reach this many cells, 1 to kMaxSharpenRadius
};

enum SharpenLaunch : unsigned int {
    kMaxSharpenRadius = 6,
    kSharpenThreadgroupSize = 256,
};

struct SharpenParams {
    unsigned int frames;
    unsigned int height;
    unsigned int width;
    unsigned int quads;         // channels / 4
    unsigned int segment_rows;  // the rows a thread walks
    float amount;
    float taps[2 * kMaxSharpenRadius + 1];  // the first 2 radius + 1 used
};

}  // namespace diffusion_decoder
}  // namespace ltx2
}  // namespace kinomtl
