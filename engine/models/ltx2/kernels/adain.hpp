// The latent AdaIN kernels (adain.metal) on the host: the per-channel mean and unbiased standard
// deviation of a token-major F16 latent, the per-channel mean of F16 or F32 values, the region
// levels of an upscaled latent against the stage-1 latent it was upscaled from, and the restyle
// of a latent in place from its own statistics and a reference's
// (engine/models/ltx2/latent_adain.hpp); and the anchored push's: the texture estimate of a
// stage-1 latent, its upsampling to the upscaled grid, each token's support, its persistence and
// its factor there, and the restyle at each token's factor.
//
// Every encode function puts a barrier before each of its dispatches, so a sequence of them runs
// in order and each sees the writes of the ones before.
#pragma once

#include <cstdint>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/ltx2/adain.hpp"

namespace kinomtl::ltx2 {

// The family's ten pipelines, built at once when it is made.
class AdainKernels {
   public:
    explicit AdainKernels(runtime::Gpu& gpu);

    runtime::Pipeline partials;
    runtime::Pipeline partials_f32;
    runtime::Pipeline finalize;
    runtime::Pipeline region_levels;
    runtime::Pipeline restyle;
    runtime::Pipeline texture_energy;
    runtime::Pipeline texture_upsample;
    runtime::Pipeline texture_support;
    runtime::Pipeline texture_map;
    runtime::Pipeline restyle_map;
};

// Whether the kernels take a latent of `channels` channels: a multiple of 4 whose quarter is a
// power of two up to 256 (LTX's 128 among them).
bool adain_channels(std::int64_t channels) noexcept;

// The rows of F32 partial sums the statistics of `tokens` tokens of `channels` channels need,
// [rows, channels]: a row per chunk of 32768 / channels tokens (256 at 128 channels).
std::int64_t adain_partial_rows(std::int64_t tokens, std::int64_t channels);

// Each channel's statistics over every token of `latent`, dense F16 [tokens, channels], into
// `statistics`, dense F32 [2, channels]: the unbiased standard deviation (divisor tokens - 1),
// then the mean. `partials` is dense F32 [adain_partial_rows(tokens, channels), channels] scratch.
// From 2 to 2^24 tokens, tokens x channels below 2^31. Throws kinomtl::Error, before encoding
// anything, for anything else.
//
// The sums run in FP32: in order over 32 tokens per thread, then pairwise over a chunk's
// threads, then in order over up to tokens x channels / 2^23 chunks per thread, then pairwise
// again. With 128 channels and up to 2^20 tokens, that is at most 57 roundings deep, so a
// channel's mean is within 2^-18 of its mean absolute value of the exact mean of its F16 values,
// and its standard deviation within 2^-19 of itself, plus half the square of the mean's error over
// the standard deviation.
void encode_channel_statistics(const AdainKernels& kernels, runtime::CommandBuffer& commands,
                               const runtime::TensorView& latent,
                               const runtime::TensorView& partials,
                               const runtime::TensorView& statistics);

// Each channel's mean over every token of `values`, dense F16 or F32 [tokens, channels], into row
// 1 of `statistics`, dense F32 [2, channels], whose row 0 it leaves as it was; summed as
// encode_channel_statistics sums, within the same bound. `partials` as there. From 1 to 2^24
// tokens. Throws kinomtl::Error, before encoding anything, for anything else.
void encode_channel_means(const AdainKernels& kernels, runtime::CommandBuffer& commands,
                          const runtime::TensorView& values, const runtime::TensorView& partials,
                          const runtime::TensorView& statistics);

// The region levels of `latent`, dense F16 [frames x height x width, channels] on its frames'
// grid, against `reference`, dense F16 [frames x height/2 x width/2, channels], into `levels`,
// dense F32 in the latent's shape: for each token, the mean of the reference's values over the
// token's window, each reference token copied 2 x 2 onto the latent's grid, less the mean of the
// latent's own over the same window; the window `window` tokens square, odd from 3 to 15, within
// the token's frame, its coordinates held to the frame's edges, the sums in FP32. Both sides even.
// Throws kinomtl::Error, before encoding anything, for anything else.
void encode_region_levels(const AdainKernels& kernels, runtime::CommandBuffer& commands,
                          const runtime::TensorView& latent, const runtime::TensorView& reference,
                          std::int64_t frames, std::int64_t height, std::int64_t width,
                          std::int64_t window, const runtime::TensorView& levels);

// How a restyle blends: `factor` the level's, its shift toward the reference's means, and
// `spread` the spread's; at match, the spread follows the factor through torch.lerp, as AdaIN
// blends. `region` times region levels less their means is added: 0 for none.
struct RestyleBlend {
    float factor = 1.0f;
    bool match = true;
    float spread = 1.0f;
    float region = 0.0f;
};

// Restyles `latent`, dense F16 [tokens, channels], in place, from its own `statistics` and the
// reference's, each dense F32 [2, channels] as encode_channel_statistics writes them, in FP32 with
// one rounding to F16. At match each value x of channel c becomes torch.lerp(x, (x - mean_c)
// (r_std_c / std_c) + r_mean_c, factor); otherwise mean_c + factor (r_mean_c - mean_c) + (x -
// mean_c) (1 + spread (r_std_c / std_c - 1)). With a region strength, `region` holds the region
// levels, dense F32 [tokens, channels] (encode_region_levels), and `region_means` their means in
// row 1, dense F32 [2, channels] (encode_channel_means), and each value gains region (levels -
// their channel's mean); without one, neither is read and both may be empty. Factors from 0 to
// 4, the region strength too. Throws kinomtl::Error, before encoding anything, for anything else.
void encode_restyle(const AdainKernels& kernels, runtime::CommandBuffer& commands,
                    const runtime::TensorView& latent, const runtime::TensorView& statistics,
                    const runtime::TensorView& reference, const RestyleBlend& blend,
                    const runtime::TensorView& region = {},
                    const runtime::TensorView& region_means = {});

// The texture estimate of each token of `reference`, the stage-1 latent, dense F16 [frames x
// height x width, 128] on its frames' grid, into `energy`, dense F32 [frames x height x width]:
// per channel the features x, square_scale x min(x^2, square_cap) and |x - the mean of x over the
// box_window square around the token within its frame, its coordinates held to the frame's edges|,
// against the coefficients (128 of each feature, in that order), summed with the bias into a logit
// clamped to [logit_low, logit_high]; the energy exp(logit) - floor, clamped to [0, 1]. FP32: the
// box's sum in order and one division, each lane's 12 products added in dot()'s order, the 32
// lanes' sums added by the SIMD group, and the exponential precise. Throws kinomtl::Error, before
// encoding anything, for anything else (adain_texture_problem among it).
void encode_texture_energy(const AdainKernels& kernels, runtime::CommandBuffer& commands,
                           const runtime::TensorView& reference, std::int64_t frames,
                           std::int64_t height, std::int64_t width, const AdainTexture& texture,
                           const runtime::TensorView& energy);

// `energy`, dense F32 [frames x height/2 x width/2], upsampled to the frames' grid of `height` x
// `width`, both even, into `upsampled`, dense F32 [frames x height x width]: bilinear at 2x with
// half-pixel centers and the edges held, as OpenCV's INTER_LINEAR resizes: output 2k is
// 0.75 e[k] + 0.25 e[k - 1] and 2k + 1 is 0.75 e[k] + 0.25 e[k + 1], indices held to the frame,
// along each row, then between rows, each as fma(0.25, other - own, own) in FP32. Throws
// kinomtl::Error, before encoding anything, for anything else.
void encode_texture_upsample(const AdainKernels& kernels, runtime::CommandBuffer& commands,
                             const runtime::TensorView& energy, std::int64_t frames,
                             std::int64_t height, std::int64_t width,
                             const runtime::TensorView& upsampled);

// Each token's spatial support from `upsampled`, dense F32 [frames x height x width], into
// `support`, the same: q = smoothstep(luma_scale x energy, ramp_low, ramp_high), times
// smoothstep(the mean of q over the support_window square around it within its frame, its
// coordinates held to the frame's edges, support_low, support_high), smoothstep(x, a, b) being
// v^2 (3 - 2 v) for v = (x - a) / (b - a) held to [0, 1]; in FP32, the box's sum in order and one
// division. Throws kinomtl::Error, before encoding anything, for anything else.
void encode_texture_support(const AdainKernels& kernels, runtime::CommandBuffer& commands,
                            const runtime::TensorView& upsampled, std::int64_t frames,
                            std::int64_t height, std::int64_t width, const AdainTexture& texture,
                            const runtime::TensorView& support);

// The frames of a texture support beside a map's own, which the map's persistence reads, as for a
// chunk of a longer clip: `before` frames ahead of the map's and `after` behind them, each 0 or 1,
// the one frame on either side the persistence reads.
struct MapContext {
    std::int64_t before = 0;
    std::int64_t after = 0;
    bool operator==(const MapContext&) const = default;
};

// The anchored push's map from `support`, dense F32 [(frames + context's) x height x width], the
// context's frames before and after the map's own, into `map`, dense F32 [frames x height x width,
// 4]: each token's gate, its support at most the largest support over the persistence_window
// square around it, in bounds, in the support's frame before and frame after where each exists (a
// one-frame clip keeps its support); 1 where the gate is above 0, else 0; its factor,
// fma(gate, texture - background, background) in FP32, the background's exactly at a gate of 0;
// and 1 where the gate is 1, full weight, else 0. A map of some of a clip's frames, its support
// with the clip's frame on either side where the clip has one, so gives the clip's map at those
// frames. Factors from 0 to 4, the texture's at least the background's. Throws kinomtl::Error,
// before encoding anything, for anything else.
void encode_texture_map(const AdainKernels& kernels, runtime::CommandBuffer& commands,
                        const runtime::TensorView& support, std::int64_t frames,
                        std::int64_t height, std::int64_t width, std::int64_t persistence_window,
                        float background, float texture, const runtime::TensorView& map,
                        MapContext context = {});

// encode_restyle at match, each token at its own factor, column 2 of `map`, dense F32 [tokens, 4]
// (encode_texture_map), in place of one: the same FP32 arithmetic and the lerp's switch at 0.5 per
// token, so a map of one factor F gives encode_restyle's bits at F; `region` and its views as
// there. The result goes to `output`, dense F16 in the latent's shape, which may be the latent
// itself, and an empty view stands for it. Throws kinomtl::Error, before encoding anything, for
// anything else.
void encode_restyle_map(const AdainKernels& kernels, runtime::CommandBuffer& commands,
                        const runtime::TensorView& latent, const runtime::TensorView& statistics,
                        const runtime::TensorView& reference, const runtime::TensorView& map,
                        const runtime::TensorView& output = {}, float region = 0.0f,
                        const runtime::TensorView& region_levels = {},
                        const runtime::TensorView& region_means = {});

}  // namespace kinomtl::ltx2
