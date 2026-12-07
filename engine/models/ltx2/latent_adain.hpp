// Adaptive instance normalization (AdaIN) of a video latent, as NVIDIA's SoL one-step refiner
// applies it between the spatial upscaler and its refine step, after Diffusers'
// LTX2LatentUpsamplePipeline.adain_filter_latent: each channel of the latent is restyled to the
// mean and unbiased standard deviation of the same channel of a reference latent, over all of
// each channel's values (every frame, row and column), and the result blended with the latent:
//
//     styled[c] = (latent[c] - mean(latent[c])) / std(latent[c]) * std(ref[c]) + mean(ref[c])
//     result    = torch.lerp(latent, styled, factor)
//
// with no epsilon. The level and the spread can also each take a factor of their own (the level's
// moves each channel's mean, the spread's scales its deviation), and the region levels can be
// added: each window's mean of the reference, every reference token covering 2 x 2 of the
// latent's, less the latent's own mean there, less that difference's mean over the latent, times
// a strength (kernels/adain.hpp). The operation commutes with any per-channel affine map applied
// to both latents (each channel's mean and standard deviation move with it, and so does each
// window's mean), so it gives the same result on the normalized latents KinoMTL keeps as on the
// denormalized ones Diffusers restyles, and needs no VAE statistics.
//
// Latents are token-major F16 [tokens, channels], as the transformer reads and writes them; the
// reference may have any number of tokens, such as stage 1's quarter of the upscaled latent's,
// and the region levels need the two latents' grids. The statistics and the restyle run on the
// GPU, in FP32, the restyle rounded once to F16. With 128 channels and up to 2^20 tokens on each
// side, each mean is within 2^-18 of its channel's mean absolute value of the exact mean of its
// F16 values and each standard deviation within 2^-19 of itself (plus half the square of the
// mean's error over it), so the restyled value is within a few FP32 roundings of the exact one
// before its F16 rounding.
//
// Anchored AdaIN (kinomtl/ltx2/adain.hpp) restyles each token at a factor of its own: factor_map
// builds the map from the stage-1 latent's texture estimate on the GPU, and the restyle at each
// token's factor runs the same arithmetic, so a map of one factor gives the restyle at it.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "engine/models/ltx2/kernels/adain.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

// What a restyle did, for the run's record. Shifts and scales are those the statistics ask of a
// restyle at factor 1, whatever the factors.
struct LatentAdainReport {
    std::int64_t reference_tokens = 0;
    std::int64_t latent_tokens = 0;
    std::int64_t channels = 0;
    float factor = 1.0f;
    // |mean(ref[c]) - mean(latent[c])| over the channels: the largest, the channel it is in, and
    // the mean.
    double largest_mean_shift = 0.0;
    std::int64_t largest_mean_shift_channel = 0;
    double mean_mean_shift = 0.0;
    // std(ref[c]) / std(latent[c]) over the channels: the smallest and the largest.
    double smallest_scale = 0.0;
    double largest_scale = 0.0;
    // Each channel's mean, the latent's before the restyle and the reference's, from the
    // statistics.
    std::vector<double> latent_means;
    std::vector<double> reference_means;
};

// A restyle's parts: the level's factor, the shared push; the spread's, unset for the level's,
// AdaIN's lerp; and the region levels' strength, 0 for none, and window, an odd number of tokens
// from 3 to 15. Each factor and the strength from 0 to 4.
struct AdainParts {
    float level = 1.0f;
    std::optional<float> spread;
    float region = 0.0f;
    std::int64_t window = 5;
};

// The latent's token grid, frames x height x width, both sides even, the reference's being half
// each side, which the region levels and the anchored push's map read.
struct AdainGrid {
    std::int64_t frames = 0;
    std::int64_t height = 0;
    std::int64_t width = 0;
};

// The anchored push's factor map of one latent (LatentAdain::factor_map): F32 [tokens, 4] in
// `map`, each token's gate, 1 where the gate is above 0 and else 0, its factor, and 1 where the
// gate is 1 and else 0; their means over the tokens, the gate's, the shares of tokens whose gate
// is above 0 and is 1, and the factor's; and the GPU time of the commit that made it, 0 unless the
// Gpu collects commit timings.
struct FactorMap {
    runtime::Buffer map;
    std::int64_t tokens = 0;
    double gate_mean = 0.0;
    double gate_share = 0.0;
    double full_share = 0.0;
    double mean_factor = 0.0;
    double gpu_seconds = 0.0;

    // The map as a view, dense F32 [tokens, 4].
    runtime::TensorView view() const;
};

class LatentAdain {
   public:
    // Builds every pipeline a restyle runs (AdainKernels).
    explicit LatentAdain(runtime::Gpu& gpu);

    // The jobs that build every pipeline a restyle runs, for a run's early batch
    // (runtime::PipelineBatch): the construction's builds, on a worker thread, so that the
    // component made later finds them in Metal's cache.
    static std::vector<std::function<void()>> pipeline_builds(runtime::Gpu& gpu);

    // Both latents' statistics, measured on the GPU and read back, the latent's in rows 0 and 1
    // and the reference's in rows 2 and 3 of `statistics`, and checked: the report of a restyle
    // they ask for, its factor unset. Throws kinomtl::Error, before any GPU work, for views that
    // are not dense F16 rank 2, of different channels or fewer than two tokens; and after the
    // statistics, when a statistic is not finite or a channel of the latent has a standard
    // deviation of zero, naming the latent and the channel.
    struct Measured {
        runtime::Buffer statistics;
        LatentAdainReport report;
    };
    Measured measure(const runtime::TensorView& latent, const runtime::TensorView& reference);

    // Both latents' channel means alone (channel_means), for a reading that restyles nothing:
    // the report of their means and mean shifts, its scales, which the means do not give, left at
    // 0. One token and a channel of one value measure, since no deviation is matched. Throws
    // kinomtl::Error, before any GPU work, for views channel_means refuses and latents of
    // different channels; and after, for a mean that is not finite.
    LatentAdainReport measure_means(const runtime::TensorView& latent,
                                    const runtime::TensorView& reference);

    // Restyles `latent` in place toward `reference` from their `measured` statistics, with
    // `parts`; the region levels read the latents on `grid`, which a region strength needs. One
    // commit, waited for. Throws kinomtl::Error, before any GPU work, for parts outside their
    // ranges, a region strength without a grid or with a grid the latents are not on, or latents
    // other than the measured ones.
    LatentAdainReport restyle(const runtime::TensorView& latent,
                              const runtime::TensorView& reference, const Measured& measured,
                              const AdainParts& parts, const AdainGrid* grid = nullptr);

    // Restyles `latent` in place to the per-channel statistics of `reference` at `factor` (0 to
    // 4; 1 as the refiner runs it), the spread following it: measure, then restyle.
    LatentAdainReport restyle(const runtime::TensorView& latent,
                              const runtime::TensorView& reference, float factor = 1.0f);

    // Restyles `latent` as restyle with `parts` does, each token at its own factor from `map`
    // (encode_restyle_map) in place of the level's, the spread following it, which `parts` must
    // leave unset; the report's factor is the map's mean factor. A map of one factor F gives the
    // restyle at F bit for bit. The result goes to `output`, dense F16 in the latent's shape, when
    // given, the latent left as it was; else in place. Throws as restyle does, and for a spread,
    // a map of other tokens or another destination.
    LatentAdainReport restyle(const runtime::TensorView& latent,
                              const runtime::TensorView& reference, const Measured& measured,
                              const AdainParts& parts, const AdainGrid* grid, const FactorMap& map,
                              const runtime::TensorView* output = nullptr);

    // The channel means of `latent` restyled as restyle with `map` restyles it, the latent left as
    // it was: that restyle into a buffer of its own, then its means (channel_means). Throws as
    // those do.
    std::vector<double> map_start_means(const runtime::TensorView& latent,
                                        const runtime::TensorView& reference,
                                        const Measured& measured, const AdainParts& parts,
                                        const AdainGrid* grid, const FactorMap& map);

    // The anchored push's factor map of the latent on `grid` whose stage-1 latent is `reference`,
    // dense F16 [frames x height/2 x width/2, 128]: the texture estimate of `reference`, upsampled
    // to `grid`, each token's support and gate there, and its factor, background + gate x
    // (texture_factor - background) (kernels/adain.hpp), with the means of the map's columns, in
    // one commit, waited for. With a `context`, `reference` also holds the frames beside the
    // latent's that the gate's persistence reads, `before` ahead of them and `after` behind them,
    // as a chunk's stage-1 latent with the clip's frame on either side: the map, its means and
    // its tokens are the latent's frames' alone, and equal the clip's map there. Throws
    // kinomtl::Error, before any GPU work, for anything those kernels refuse; and after, for a
    // mean that is not finite.
    FactorMap factor_map(const runtime::TensorView& reference, const AdainGrid& grid,
                         const AdainTexture& texture, float background, float texture_factor,
                         MapContext context = {});

    // Each channel's mean over every token of `latent`, dense F16 [tokens, channels], measured on
    // the GPU (encode_channel_means) and read back. Throws kinomtl::Error for any other view and
    // for a mean that is not finite.
    std::vector<double> channel_means(const runtime::TensorView& latent);

   private:
    // The restyle of either public form: at the level's factor, or at each token's from `map`.
    LatentAdainReport restyle_with(const runtime::TensorView& latent,
                                   const runtime::TensorView& reference, const Measured& measured,
                                   const AdainParts& parts, const AdainGrid* grid,
                                   const FactorMap* map, const runtime::TensorView* output);

    runtime::Gpu& gpu_;
    AdainKernels kernels_;
};

}  // namespace kinomtl::ltx2
