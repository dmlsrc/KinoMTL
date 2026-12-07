// The temporal coherence kernel family's shared header: the launch constants, argument-table slots
// and parameter structs that coherence.metal and its host code both use. Every field is a 4-byte
// scalar, so the layouts agree in MSL and C++.
#pragma once

namespace kinomtl {
namespace ltx2 {
namespace coherence {

// The threads of the partial sums' threadgroups, four SIMD groups, and of the finalize's one
// threadgroup; and the head width the kernels take, 32 lanes of 4 features. Enumerators, because
// MSL keeps program-scope variables in the constant address space.
enum Launch : unsigned int {
    kThreads = 128,
    kFinalizeThreads = 256,
    kHeadDim = 128,
};

// Slots of ltx_coherence_partials.
enum PartialsSlot : unsigned int {
    kPartialsQueries = 0,  // F16 [tokens][heads x kHeadDim], after their norm and RoPE
    kPartialsKeys = 1,     // the same
    kPartialsOutput = 2,   // F32 [positions][heads]
    kPartialsParams = 3,
};

// One threadgroup per head (x) and grid position (y), over the grid's frame-major tokens, frame
// f's at position s being token f x positions + s: SIMD group g takes query frames g, g + 4, ...,
// lane l the key frames l, l + 32, ... of each one's window. Every window holds n = span frames,
// low to low + n - 1, low = min(max(0, i - n / 2), frames - n): centered on query frame i, or the
// clip's first or last n near its ends. Each query frame's softmax over its window, its logits
// q . k / sqrt(kHeadDim) in FP32 from the F16 rows, gives (1 - A_ii) / (n - 1), the mean weight it
// puts on another frame; the threadgroup writes their sum over the query frames.
struct PartialsParams {
    unsigned int frames;
    unsigned int positions;  // the grid's rows x columns
    unsigned int heads;
    unsigned int row;   // halves per token: heads x kHeadDim
    unsigned int span;  // n, 2 to frames: the window's frames, or the clip's when it has fewer
    float scale;        // 1 / sqrt(kHeadDim)
};

// Slots of ltx_coherence_finalize.
enum FinalizeSlot : unsigned int {
    kFinalizePartials = 0,  // F32 [count]
    kFinalizeGate = 1,      // F32: timestep t's gate row at t x gate_stride floats
    kFinalizeScaled = 2,    // F32 [timesteps][width]: each gate row times the gain
    kFinalizeRecord = 3,    // F32 [2]: the cross-frame intensity and the gain
    kFinalizeParams = 4,
};

// One threadgroup: the partials summed in a fixed order, each thread in order over the ones it
// strides over, then the threads' sums in pairs; the cross-frame intensity (CFI) their sum over
// count x frames, the gain max(1, factor x CFI); then every timestep's gate row times the gain.
struct FinalizeParams {
    unsigned int count;  // positions x heads
    unsigned int timesteps;
    unsigned int width;        // floats in a gate row
    unsigned int gate_stride;  // floats from one gate row to the next, at least width
    float divisor;             // count x frames
    float factor;              // tau + n, the frames each query frame measures over
};

}  // namespace coherence
}  // namespace ltx2
}  // namespace kinomtl
