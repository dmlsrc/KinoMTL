// The product kernel family's shared header: argument-table slots, function constants and
// parameter structs that product.metal and its host code both use. Every field is a 4-byte scalar,
// so the layouts agree in MSL and C++.
//
// The family computes sums of products over shifted windows of rows, which is what a 1D
// convolution, a transposed convolution's phases, a 1x1 convolution, a short-time Fourier
// transform and a projection all are when their data is laid out time-major (rows of samples,
// channels contiguous):
//
//   C[g.c_offset + u * c_row_stride + n] = epilogue(sum over taps t of group g, over k < K, of
//       A[t.a_offset + u * a_row_stride + k] * B[t.b_offset + k * N + n])
//
// for output rows u < M, columns n < N and groups g along the grid's third axis. With B
// transposed, each tap's matrix is [N][K] instead, element (k, n) at t.b_offset + n * K + k, as a
// linear layer's checkpoint stores its (out, in) weight.
#pragma once

namespace kinomtl {
namespace kernels {
namespace product {

// Function constant indices. The epilogue runs in the order listed.
enum FunctionConstant : unsigned int {
    kBiasConstant = 0,       // uint 0 or 1: add Bias[n]
    kResidualsConstant = 1,  // uint, 0 to 2: add that many residual tensors, laid out as C
    kScaleConstant = 2,      // uint 0 or 1: then multiply by Params::scale
    kClipConstant = 3,       // uint 0 or 1: then clamp a finite value to [-1, 1]
    kLogConstant = 4,        // uint 0 or 1: then take log(max(value, Params::log_floor))
    kTransposeConstant = 5,  // uint 0 or 1: B is [N][K] (above), its tiles walked in row stripes
    kGeluConstant = 6,       // uint 0 or 1: after the bias, tanh GELU
    kGateConstant = 7,       // uint 0 or 1: after GELU, multiply by
                             //   Gate[u * gate_row_stride + n], before the residuals
    kSiluConstant = 8,       // uint 0 or 1: after the bias, SiLU, x / (1 + exp(-x)); not with GELU
    // A product's widths compiled in, or 0 to read them from Params at run time: N, K, and the
    // row strides of A and C. The row count is always read at run time.
    kColumnsConstant = 9,
    kDepthConstant = 10,
    kARowStrideConstant = 11,
    kCRowStrideConstant = 12,
    // uint 0 or 1: store each output element where Placement puts it (below), not in rows; with
    // one group at offset 0 and no residual or gate.
    kPlacedConstant = 13,
};

// Slots of kinomtl_product_*.
enum Slot : unsigned int {
    kA = 0,          // TA: each tap's rows, a_row_stride elements apart, K contiguous
    kB = 1,          // TB: each tap's [K][N] matrix, packed
    kOutput = 2,     // TC
    kBias = 3,       // F32 [N]
    kResidual = 4,   // TC, laid out as the output
    kResidual2 = 5,  // TC, laid out as the output
    kGroups = 6,     // Group [groups]
    kTaps = 7,       // Tap [taps]
    kParams = 8,
    kGate = 9,  // F32: a row of N factors, gate_row_stride elements from one output row's to the
                // next (0: one row for all)
    kPlacement = 10,  // Placement, read with kPlacedConstant
};

// One tap: where its A rows and its B matrix start, in elements from A's and B's bound
// addresses. a_offset may be negative, reaching into rows before the first.
struct Tap {
    int a_offset;
    unsigned int b_offset;
};

// One group of taps summed into one block of output: taps [first_tap, first_tap + taps) of the
// tap table, written c_offset elements from the output's bound address.
struct Group {
    unsigned int first_tap;
    unsigned int taps;
    unsigned int c_offset;
    unsigned int reserved;
};

struct Params {
    unsigned int rows;          // M
    unsigned int columns;       // N
    unsigned int depth;         // K
    unsigned int a_row_stride;  // elements from one output row's A window to the next's
    unsigned int c_row_stride;  // elements from one output row to the next, in C and residuals
    float scale;
    float log_floor;
    unsigned int gate_row_stride;  // elements from one output row's gate row to the next
};

// Where a placed product stores its outputs: as a depth-to-space upsampling or an unpatchify
// places a layer's output channels, the Winograd convolution's ChannelPlacement. Output row u is
// the token (f * height + y) * width + x of the input's grid. Output column k = sub * channels + c,
// sub = (dt * stride_h + dh) * stride_w + dw, lands at element
// (((f * stride_t + dt - drop_frames) * out_height + y * stride_h + dh) * out_width + x *
// stride_w + dw) * channels + c of C; one whose frame is negative is not stored.
struct Placement {
    unsigned int height;
    unsigned int width;
    unsigned int stride_t;
    unsigned int stride_h;
    unsigned int stride_w;
    unsigned int channels;
    unsigned int drop_frames;  // 0 or 1
    unsigned int out_height;   // height * stride_h
    unsigned int out_width;    // width * stride_w
};

// Slots of kinomtl_product_weights_*: a weight rearranged into the B layout above, each slot's
// [K][N] matrix gathered from one tap of the source, or zeros.
enum WeightSlot : unsigned int {
    kWeightSource = 0,       // TS: element (n, k, j) at n * stride_n + k * stride_k + j * stride_j
    kWeightTaps = 1,         // I32 [slots]: the source tap of each slot, or -1 for zeros
    kWeightPermutation = 2,  // U32 [K]: the source input channel of each row k
    kWeightOutput = 3,       // TD [slots][K][N]
    kWeightParams = 4,
};

struct WeightParams {
    unsigned int depth;    // K
    unsigned int columns;  // N
    unsigned int slots;
    unsigned int stride_n;
    unsigned int stride_k;
    unsigned int stride_j;
    float scale;  // an F8 source's: each value decoded, then multiplied by it in FP32
};

}  // namespace product
}  // namespace kernels
}  // namespace kinomtl
