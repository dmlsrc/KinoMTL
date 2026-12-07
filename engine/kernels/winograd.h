// The Winograd convolution family's shared header: argument-table slots, function constants and
// parameter structs that winograd.metal and its host code both use. Every field is a 4-byte
// scalar, so the layouts agree in MSL and C++. Its convolutions are 3x3x3, or 3x3 run with one
// temporal tap, causal along height or not.
#pragma once

namespace kinomtl {
namespace kernels {
namespace winograd {

// Function constant indices.
enum FunctionConstant : unsigned int {
    // Bool: the Winograd output transform adds a residual tensor before rounding.
    kResidualConstant = 0,
    // Uint, 1 or 3: the temporal taps the MPP tap sum adds, 3 for a 3x3x3 convolution and 1 for
    // a 3x3 one.
    kTapsConstant = 1,
};

// Slots of pixel_norm_silu.
enum PixelNormSiluSlot : unsigned int {
    kPixelNormSiluInput = 0,   // F16 [F][H][W][C]
    kPixelNormSiluOutput = 1,  // F16 [pixels][C]: SiLU(x / sqrt(mean(x^2) + eps))
    kPixelNormSiluParams = 2,
};

// The grid's second axis counts runs, one per frame: output pixel r * band_pixels + i normalizes
// source pixel r * frame_pixels + first_pixel + i, so a run of rows of every frame is stored
// densely.
struct PixelNormSiluParams {
    unsigned int channels;
    float eps;
    unsigned int band_pixels;   // rows times W
    unsigned int frame_pixels;  // H times W
    unsigned int first_pixel;   // the first row times W
};

// Slots of winograd_filter_transform_*.
enum FilterSlot : unsigned int {
    kFilterWeight = 0,       // [COUT][CIN][taps][3][3], PyTorch's layout, BF16, F16 or F32
    kFilterPermutation = 1,  // U32 [COUT]: the source channel of each stored output channel
    kFilterOutput = 2,       // F16 [taps][64][CIN][N]: each temporal tap's 64 planes
    kFilterParams = 3,
};

struct FilterParams {
    unsigned int in_channels;
    unsigned int slab_start;     // the first stored output channel this call transforms
    unsigned int slab_channels;  // N
    unsigned int taps;           // temporal taps transformed: 3, or 1 for a 3x3 convolution
    // The weight's temporal taps: taps, or 3 summed in FP32 into the one transformed tap, for a
    // 3x3x3 convolution that sees one frame in every tap.
    unsigned int weight_taps;
};

// Slots of winograd_input_transform.
enum InputSlot : unsigned int {
    kInputSource = 0,       // F16 [F][source rows][W][C]
    kInputTransformed = 1,  // F16 [64][(F + 2 time_pad) * TH * TW][C]
    kInputParams = 2,
};

// One band of tile rows. The transform covers F + 2 time_pad frames: with time_pad 1 the input's
// first and last frames repeated once, the video decoder's temporal padding, or with
// zero_time_edges frames of zeros, a plain Conv3d's padding. A tile of output
// rows [6 r, 6 r + 6) reads input rows [6 r - pad_top, 6 r - pad_top + 8): pad_top 1 pads one row
// on each side, pad_top 2 two rows above and none below, a causal convolution along height.
// Columns are always padded one on each side. The source holds rows [source_row0, source_row0 +
// source_rows) of each frame: all H of a whole activation, or the rows a band reads, normalized
// into scratch.
struct InputParams {
    unsigned int channels;         // C
    unsigned int frames;           // F
    unsigned int height;           // H
    unsigned int width;            // W
    unsigned int band_rows;        // TH: tile rows in this band
    unsigned int band_start;       // the band's first tile row
    unsigned int tile_cols;        // TW = ceil(W / 6)
    unsigned int source_row0;      // the first row the source holds
    unsigned int source_rows;      // rows per frame in the source
    unsigned int pad_top;          // 1, or 2 for a causal convolution
    unsigned int time_pad;         // padding frames before the first: 1, 2 or 3 causal, 0 for 3x3
    unsigned int zero_time_edges;  // 1: the padding frames are zeros, not repeats
    unsigned int padded_frames;    // frames the transform covers, the padding's included
};

// Slots of winograd_tap_sum.
enum TapSumSlot : unsigned int {
    kTapSumTransformed = 0,  // F16 [64][ROWS][K]
    kTapSumFilters = 1,      // F16 [taps][64][K][N]
    kTapSumProduct = 2,      // F32 [64][M][N]
    kTapSumParams = 3,
};

struct TapSumParams {
    unsigned int rows;         // M = F * TH * TW, the kept frames' tiles
    unsigned int columns;      // N
    unsigned int depth;        // K = CIN
    unsigned int padded_rows;  // (F + 2 time_pad) * TH * TW
    unsigned int shift;        // TH * TW, one frame's tiles
};

// Slots of winograd_output_transform.
enum OutputSlot : unsigned int {
    kOutputProduct = 0,   // F32 [64][F * TH * TW][N]
    kOutputBias = 1,      // F32 [COUT], in stored order
    kOutputTarget = 2,    // F16 destination
    kOutputResidual = 3,  // F16, same layout as the destination, with kResidualConstant
    kOutputParams = 4,
};

// Stored output channel k = sub * group_channels + c, with sub = (dt * stride_h + dh) * stride_w
// + dw, lands at destination frame f * stride_t + dt - drop_frames, row y * stride_h + dh -
// drop_rows, column x * stride_w + dw, channel c; outputs before the first frame or row are not
// stored. A plain convolution has unit strides and group_channels equal to its output channels.
//
// With space_to_depth, the strides divide instead, for a convolution of one frame: output channel
// k of row y, column x lands at row y / stride_h, column x / stride_w, channel
// (k * stride_t + dt) * stride_h * stride_w + (y % stride_h) * stride_w + x % stride_w, for every
// dt below stride_t, the one frame standing for the stride_t frames a causal encoder pads it to;
// and group_channels is the destination's channels.
//
// With subsample, only the outputs of row y with y % stride_h == row_phase and column x with
// x % stride_w == column_phase are stored, at row y / stride_h, column x / stride_w, channel k:
// a strided convolution taken from the unstrided one; group_channels is the output channels.
struct OutputParams {
    unsigned int slab_channels;  // N
    unsigned int slab_start;     // the slab's first stored output channel
    unsigned int frames;         // F
    unsigned int height;         // H
    unsigned int width;          // W
    unsigned int band_rows;
    unsigned int band_start;
    unsigned int tile_cols;
    unsigned int group_channels;
    unsigned int stride_t;
    unsigned int stride_h;
    unsigned int stride_w;
    unsigned int drop_frames;
    unsigned int out_height;
    unsigned int out_width;
    unsigned int drop_rows;
    unsigned int space_to_depth;  // 1: one frame, stored in every time slot; 2: frame f to f / t
    unsigned int subsample;       // 1: only rows and columns of the phases below are stored
    unsigned int row_phase;
    unsigned int column_phase;
};

}  // namespace winograd
}  // namespace kernels
}  // namespace kinomtl
