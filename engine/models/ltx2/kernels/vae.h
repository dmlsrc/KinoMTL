// LTX's VAE kernel family's shared header: argument-table slots and parameter structs that
// vae.metal and its host code both use. Every field is a 4-byte scalar, so the layouts agree in MSL
// and C++.
#pragma once

namespace kinomtl {
namespace ltx2 {
namespace vae {

// Slots of ltx_vae_latent_in_*.
enum LatentInSlot : unsigned int {
    kLatentInSource = 0,      // [C, source frames, H, W], F32, BF16 or F16, strided (below)
    kLatentInStatistics = 1,  // F32 [2][C]: the per-channel std, then the mean
    kLatentInOutput = 2,      // F16 [F][H][W][C]
    kLatentInParams = 3,
};

// Frames [frame_start, frame_start + frames) of a latent with source_frames frames, whose element
// (c, f, y, x) is at c * channel_stride + ((f * H + y) * W + x) * pixel_stride: channels first
// (pixel_stride 1), or token-major as the transformer's latents are (channel_stride 1).
struct LatentInParams {
    unsigned int channels;
    unsigned int frames;
    unsigned int height;
    unsigned int width;
    unsigned int source_frames;
    unsigned int frame_start;
    unsigned int channel_stride;
    unsigned int pixel_stride;
};

// Slots of ltx_vae_latent_out.
enum LatentOutSlot : unsigned int {
    kLatentOutInput = 0,       // F16 [pixels][C]
    kLatentOutStatistics = 1,  // F32 [2][C]: the per-channel std, then the mean
    kLatentOutOutput = 2,      // F16 [pixels][C]; may be the input
    kLatentOutParams = 3,
};

struct LatentOutParams {
    unsigned int pixels;
    unsigned int channels;  // a multiple of 4
};

// Slots of ltx_audio_latent_in_*.
enum AudioLatentInSlot : unsigned int {
    kAudioLatentInSource = 0,      // [C, T, M], F32, BF16 or F16, strided (below)
    kAudioLatentInStatistics = 1,  // F32 [2][C * M]: each feature's std, then its mean
    kAudioLatentInOutput = 2,      // F16 [T][M][C]
    kAudioLatentInParams = 3,
};

// Element (c, t, m) is at c * channel_stride + t * frame_stride + m: [C][T][M] dense, or
// token-major [T][C][M] as the transformer's latents are.
struct AudioLatentInParams {
    unsigned int channels;  // C
    unsigned int frames;    // T
    unsigned int bins;      // M
    unsigned int channel_stride;
    unsigned int frame_stride;
};

// Slots of ltx_audio_latent_out.
enum AudioLatentOutSlot : unsigned int {
    kAudioLatentOutInput = 0,       // F32 [T][M][C]: the audio encoder's means, channels last
    kAudioLatentOutStatistics = 1,  // F32 [2][C * M]: each feature's std, then its mean
    kAudioLatentOutOutput = 2,      // F16 [T][C * M], token-major
    kAudioLatentOutParams = 3,
};

// Feature c * M + m of token t is (x[t][m][c] - mean) / std of that feature: the inverse of
// ltx_audio_latent_in.
struct AudioLatentOutParams {
    unsigned int channels;  // C
    unsigned int frames;    // T
    unsigned int bins;      // M
};

// Slots of ltx_vae_space_to_depth_mean.
enum SpaceToDepthMeanSlot : unsigned int {
    kSpaceToDepthMeanInput = 0,   // F16 [1][H][W][C]
    kSpaceToDepthMeanOutput = 1,  // F16 [1][H / stride_h][W / stride_w][D]
    kSpaceToDepthMeanParams = 2,
};

// The residual of LTX's space-to-depth downsampling for one frame: output channel d is the mean,
// in FP32, of channels [d * group, (d + 1) * group) of the input rearranged as the output
// transform's space_to_depth places a convolution's output, the frame standing for stride_t
// frames, so D * group = C * stride_t * stride_h * stride_w.
struct SpaceToDepthMeanParams {
    unsigned int channels;  // C
    unsigned int height;    // H
    unsigned int width;     // W
    unsigned int stride_t;
    unsigned int stride_h;
    unsigned int stride_w;
    unsigned int group;
    unsigned int out_channels;  // D
    unsigned int frames;        // F, the input's
    unsigned int out_frames;    // (F + 1) / 2 when time halves, F otherwise
};

// Slots of ltx_vae_blend_frames.
enum BlendSlot : unsigned int {
    kBlendFirst = 0,    // F16 [n][E]
    kBlendSecond = 1,   // F16 [n][E]
    kBlendWeights = 2,  // F32 [2][n]: each frame's weight in the first, then in the second
    kBlendOutput = 3,   // F16 [n][E]
    kBlendParams = 4,
};

struct BlendParams {
    unsigned int frame_elements;  // E
    unsigned int frames;          // n
};

// Slots of ltx_vae_place_tile: one spatial tile of a decode's frames placed into the frames of
// its temporal group, blended first with the tile above, then with the tile to its left.
enum PlaceSlot : unsigned int {
    kPlaceTile = 0,    // F16 [F][tile_height][tile_width][3], the tile as decoded
    kPlaceAbove = 1,   // F16 [F][above_rows][tile_width][3], the last rows of the tile above
    kPlaceLeft = 2,    // F16 [F][tile_height][left_width][3], the tile to the left as decoded
    kPlaceOutput = 3,  // F16 [F][out_height][out_width][3]
    kPlaceParams = 4,
};

// The tile's pixel (f, y, x), y < rows and x < columns, lands at (f, out_row + y, out_col + x)
// when that lies in the output. Its value, in FP32 and rounded to FP16 after each blend: within
// above_extent rows of the top, the tile above's row above_rows - above_extent + y weighted
// 1 - y / above_extent and the tile's y / above_extent; then within left_extent columns of the
// left, the left tile's column left_width - left_extent + x weighted 1 - x / left_extent and that
// value x / left_extent. An extent of 0 blends nothing.
struct PlaceParams {
    unsigned int frames;
    unsigned int rows;
    unsigned int columns;
    unsigned int tile_height;
    unsigned int tile_width;
    unsigned int above_rows;
    unsigned int above_extent;
    unsigned int left_width;
    unsigned int left_extent;
    int out_row;
    int out_col;
    unsigned int out_height;
    unsigned int out_width;
};

// Slots of ltx_upsample_phases_*: the audio decoder's upsampler weight as four phase filters on
// its input grid (encode_causal_upsample_phases).
enum PhasesSlot : unsigned int {
    kPhasesWeight = 0,  // T [COUT][CIN][3][3]
    kPhasesOutput = 1,  // F32 [4 COUT][CIN][3][3]
    kPhasesParams = 2,
};

struct PhasesParams {
    unsigned int out_channels;  // COUT
    unsigned int in_channels;   // CIN
};

}  // namespace vae
}  // namespace ltx2
}  // namespace kinomtl
