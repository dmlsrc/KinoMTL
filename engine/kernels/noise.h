// The normal-noise kernel family's shared header, torch-mps's and MLX's streams: the
// argument-table slots and the parameter structs that noise.metal and its host code both use.
// Every field is a 4-byte scalar, so the layouts agree in MSL and C++; 64-bit values travel as two
// halves.
#pragma once

namespace kinomtl {
namespace kernels {
namespace noise {

// Slots of kinomtl_torch_mps_normal_*.
enum NormalSlot : unsigned int {
    kNormalOutput = 0,  // [count], F32 or F16, in order or as Placement places it
    kNormalParams = 1,
    kNormalPlacement = 2,
};

// Normals per Philox block: one block's four 32-bit words make two Box-Muller pairs.
enum : unsigned int { kBlockWidth = 4 };

// `count` normals from Philox blocks offset, offset + 1, ... of the stream `seed`.
struct NormalParams {
    unsigned int seed_low;
    unsigned int seed_high;
    unsigned int offset_low;
    unsigned int offset_high;
    unsigned int count;
};

// Slots of kinomtl_mlx_normal_*.
enum MlxSlot : unsigned int {
    kMlxOutput = 0,  // [count], F32 or F16, in order or as Placement places it
    kMlxParams = 1,
    kMlxPlacement = 2,
};

// Function constants of both streams' kernels.
enum FunctionConstant : unsigned int {
    // uint 0 or 1: write each normal where Placement places it, or else in order; the pipelines
    // that write in order carry none of the placement's arithmetic.
    kPlacedConstant = 0,
};

// Normals the keyed kernel draws a thread when it places them, stepping from the first one's
// place to the next ones'.
enum : unsigned int { kMlxPlacedPerThread = 4 };

// Where the normals of a placed draw go: the draw is a [channels, frames, height, width] tensor
// in that element order, and element (c, f, y, x) goes to row (f * height / patch + y / patch) *
// width / patch + x / patch of rows of channels * patch^2, channel c * patch^2 +
// (x % patch) * patch + y % patch: LTX's space-to-depth order. The patch is a power of two.
struct Placement {
    unsigned int patch_shift;  // log2 of the patch
    unsigned int channels;
    unsigned int frames;
    unsigned int height;  // a multiple of the patch
    unsigned int width;   // a multiple of the patch
};

// `count` normals of MLX's key (key_0, key_1). MLX's random bits for `count` words run threefry
// over `rows` counter pairs (j, j + rows), half of count rounded up: word j is pair j's first
// output and word rows + j its second; with an odd count the last pair's second counter is 0 and
// its second output unused.
struct MlxParams {
    unsigned int key_0;
    unsigned int key_1;
    unsigned int count;
    unsigned int rows;
};

}  // namespace noise
}  // namespace kernels
}  // namespace kinomtl
