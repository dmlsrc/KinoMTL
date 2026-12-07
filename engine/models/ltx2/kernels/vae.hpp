// LTX's VAE kernels (vae.metal) on the host: a latent's denormalization into the video decoder's
// activations and an audio latent's into the audio decoder's, the upscaler's output and the audio
// encoder's means normalized into the latent space, the blend of overlapping temporal tiles, the
// residual of the video encoder's space-to-depth downsampling, and the audio decoder's upsampler as
// phase filters for a Winograd convolution (engine/kernels/winograd.hpp).
//
// Every encode function puts a barrier before each of its dispatches, so a sequence of them runs
// in order and each sees the writes of the ones before.
#pragma once

#include <cstdint>

#include "engine/kernels/winograd.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

// LTX's VAE pipelines, and the Winograd convolution's that its conv VAEs run, built once before any
// timed work.
class VaeKernels {
   public:
    // Without `convolutions`, winograd holds its value kernels alone (WinogradKernels), for a
    // decoder that runs no convolution.
    explicit VaeKernels(runtime::Gpu& gpu, bool convolutions = true);

    kernels::WinogradKernels winograd;
    runtime::Pipeline latent_in_f32;
    runtime::Pipeline latent_in_bf16;
    runtime::Pipeline latent_in_f16;
    runtime::Pipeline audio_latent_in_f32;
    runtime::Pipeline audio_latent_in_bf16;
    runtime::Pipeline audio_latent_in_f16;
    runtime::Pipeline audio_latent_out;
    runtime::Pipeline blend;
    runtime::Pipeline place_tile;
    runtime::Pipeline latent_out;
    runtime::Pipeline space_to_depth_mean;
    runtime::Pipeline space_to_depth_mean_f32;
    runtime::Pipeline upsample_phases_bf16;
    runtime::Pipeline upsample_phases_f16;
    runtime::Pipeline upsample_phases_f32;
};

// Denormalizes frames [frame_start, frame_start + n) of a [C, F, H, W] latent (F32, BF16 or F16)
// into `output`, FHWC FP16 [n, H, W, C]: x * std + mean per channel, with `statistics` F32 [2, C]
// holding the std, then the mean. The latent is dense, or a token-major [F * H * W, C] buffer seen
// as [C, F, H, W] (channels_first_view), as the transformer leaves its latents.
void encode_latent_in(const VaeKernels& kernels, runtime::CommandBuffer& commands,
                      const runtime::TensorView& latent, std::int64_t frame_start,
                      const runtime::TensorView& statistics, const runtime::TensorView& output);

// Normalizes `input`, F16 [..., C] channels last, into the model's latent space: (x - mean) / std
// per channel into `output`, of the same shape and possibly the input, with `statistics` as for
// encode_latent_in. C must be a multiple of 4.
void encode_latent_out(const VaeKernels& kernels, runtime::CommandBuffer& commands,
                       const runtime::TensorView& input, const runtime::TensorView& statistics,
                       const runtime::TensorView& output);

// Whether encode_latent_in reads `latent`: [C, F, H, W], dense or token-major.
bool readable_latent(const runtime::TensorView& latent) noexcept;

// A token-major latent [tokens, C], tokens running over frames, rows and columns, seen as the
// channels-first [C, F, H, W] the decoders take, without a copy.
runtime::TensorView channels_first_view(const runtime::TensorView& tokens, std::int64_t frames,
                                        std::int64_t height, std::int64_t width);

// Denormalizes an audio latent `latent` [C, T, M] (F32, BF16 or F16) into `output`, F16
// [1, T, M, C]: x * std + mean per feature c * M + m, with `statistics` F32 [2, C * M] holding the
// stds, then the means. The latent is dense, or a token-major [T, C * M] buffer seen as [C, T, M]
// (audio_channels_first_view).
void encode_audio_latent_in(const VaeKernels& kernels, runtime::CommandBuffer& commands,
                            const runtime::TensorView& latent,
                            const runtime::TensorView& statistics,
                            const runtime::TensorView& output);

// Normalizes the audio encoder's means `means`, dense F32 [1, T, M, C] (channels last, as its
// output convolution leaves them), into `latent`, dense F16 [T, C * M] token-major, as the
// transformer's audio stream holds it: feature c * M + m of token t is (x - mean) / std with
// `statistics` as for encode_audio_latent_in, in FP32 and one rounding. Its inverse is
// encode_audio_latent_in of the latent seen through audio_channels_first_view. Throws
// kinomtl::Error, before encoding anything, for views that do not fit.
void encode_audio_latent_out(const VaeKernels& kernels, runtime::CommandBuffer& commands,
                             const runtime::TensorView& means,
                             const runtime::TensorView& statistics,
                             const runtime::TensorView& latent);

// Whether encode_audio_latent_in reads `latent`: [C, T, M], dense or token-major.
bool readable_audio_latent(const runtime::TensorView& latent) noexcept;

// A token-major audio latent [T, C * M] seen as [C, T, M], without a copy.
runtime::TensorView audio_channels_first_view(const runtime::TensorView& tokens,
                                              std::int64_t channels, std::int64_t bins);

// Blends two runs of frames, [n, E] FP16 each, with per-frame weights (F32 [2, n]: the first
// run's, then the second's): (a * wa + b * wb) / max(wa + wb, 1e-8), in FP32.
void encode_blend_frames(const VaeKernels& kernels, runtime::CommandBuffer& commands,
                         const runtime::TensorView& first, const runtime::TensorView& second,
                         const runtime::TensorView& weights, const runtime::TensorView& output);

// A spatial tile's blend with a neighbor: the neighbor's frames, F16 [F, H, W, 3], and how many
// of its last rows (from above) or columns (from the left) the tile's first ones blend with.
struct TileNeighbor {
    runtime::TensorView frames;
    std::int64_t extent = 0;
};

// Places rows [0, rows) and columns [0, columns) of `tile`, F16 [F, H, W, 3] frames as a spatial
// tile of a diffusion decode left them, into `output`, F16 [F, H', W', 3], at row `out_row` and
// column `out_col` (either may be negative, and what falls outside is not stored): blended first,
// within its first `above.extent` rows, with the last rows of `above` (as wide as the tile)
// linearly from the neighbor's weight 1 to the tile's, in FP32 and rounded to FP16; then within
// its first `left.extent` columns with the last columns of `left` (as tall as the tile) the same
// way. A neighbor of extent 0 is not read. Throws kinomtl::Error, before encoding anything, for
// views that do not fit.
void encode_place_tile(const VaeKernels& kernels, runtime::CommandBuffer& commands,
                       const runtime::TensorView& tile, std::int64_t rows, std::int64_t columns,
                       const TileNeighbor& above, const TileNeighbor& left,
                       const runtime::TensorView& output, std::int64_t out_row,
                       std::int64_t out_col);

// The audio decoder's upsampler (LTX's Upsample2d) as one convolution on its input grid: a nearest
// 2x upsample in both directions, a 3x3 convolution causal along height (two rows of zeros above,
// one column on each side), and the first output row dropped. Each output pixel's phase (row and
// column parity) sees a 3x3 filter with summed taps on the input grid, so `weight`, dense BF16,
// F16 or F32 [COUT, CIN, 3, 3] in PyTorch's layout, becomes `phases`, dense F32 [4 COUT, CIN, 3,
// 3]: output channel c * 4 + 2 dh + dw holds phase (dh, dw) of channel c, each tap the exact sum
// of the weight's taps that land on it, rounded once to nearest, ties to even. Run causal, with
// ChannelPlacement::depth_to_space(1, 2, 2, 1), they give the upsampler's output exactly. Encodes
// their derivation on the GPU; throws kinomtl::Error, before encoding anything, for other views.
void encode_causal_upsample_phases(const VaeKernels& kernels, runtime::CommandBuffer& commands,
                                   const runtime::TensorView& weight,
                                   const runtime::TensorView& phases);

// The residual of LTX's space-to-depth downsampling: `input`, dense F16 [F, H, W, C], its first
// frame taken once more when time halves (as the encoder does), rearranged as `placement`
// (ChannelPlacement::space_to_depth) places a convolution's output, then each group of
// consecutive channels averaged in FP32 into `output`, dense F16 or F32 [F', H / h, W / w, D],
// F' = (F + 1) / 2 when time halves and F otherwise, groups of C t h w / D channels. One frame
// halves to one, both slots its own.
void encode_space_to_depth_mean(const VaeKernels& kernels, runtime::CommandBuffer& commands,
                                const runtime::TensorView& input,
                                const kernels::ChannelPlacement& placement,
                                const runtime::TensorView& output);

}  // namespace kinomtl::ltx2
