#include "engine/models/ltx2/kernels/adain.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>

#include "engine/kernels/counts.hpp"
#include "engine/models/ltx2/kernels/adain.h"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using kernels::groups;
using kernels::u32;
using runtime::CommandBuffer;
using runtime::DType;
using runtime::TensorView;

constexpr Require require("latent AdaIN kernels: ");

constexpr std::int64_t kMaxTokens = std::int64_t{1} << 24;

bool is_f32(const TensorView& view, std::int64_t rows, std::int64_t columns) {
    return view.dtype == DType::f32 && view.rank == 2 && view.is_dense() && view.dim(0) == rows &&
           view.dim(1) == columns && view.address != 0 && view.address % 16 == 0;
}

// Refuses values the kernels cannot read, F16 by default; returns their channels.
std::int64_t latent_channels(const TensorView& latent, DType dtype = DType::f16) {
    const std::int64_t alignment = dtype == DType::f16 ? 8 : 16;
    require(latent.dtype == dtype && latent.rank == 2 && latent.is_dense() &&
                adain_channels(latent.dim(1)) && latent.address != 0 &&
                latent.address % alignment == 0,
            std::string("the latent must be dense ") + (dtype == DType::f16 ? "F16" : "F32") +
                " [tokens, channels], " + std::to_string(alignment) +
                "-byte aligned, with a multiple of 4 channels whose quarter is a power of two up "
                "to 256, not " +
                latent.describe());
    require(latent.numel() > 0 && latent.numel() < (std::int64_t{1} << 31),
            latent.describe() + " has more elements than the kernels' 32-bit indexing reaches");
    return latent.dim(1);
}

std::string f32_shape(std::int64_t rows, std::int64_t columns) {
    return "F32 [" + std::to_string(rows) + ", " + std::to_string(columns) + "]";
}

// One pass of the statistics' sums over `values`, F16 or F32: its chunks' partial sums, then each
// channel's total, the mean at pass 0 and the standard deviation about the mean at pass 1.
void encode_pass(const AdainKernels& kernels, CommandBuffer& commands, const TensorView& values,
                 const TensorView& partials, const TensorView& statistics, std::uint32_t pass) {
    const std::int64_t channels = values.dim(1);
    const std::int64_t tokens = values.dim(0);
    const std::int64_t rows = adain_partial_rows(tokens, channels);
    const auto vectors = static_cast<std::uint32_t>(channels / 4);
    const std::uint32_t lanes = adain::kThreads / vectors;
    commands.bind(adain::kPartialsInput, values.address);
    commands.bind(adain::kPartialsStatistics, statistics.address);
    commands.bind(adain::kPartialsOutput, partials.address);
    commands.bind_constant(adain::kPartialsParams,
                           adain::PartialsParams{u32(tokens, "tokens"), vectors, lanes, pass});
    commands.barrier();
    commands.dispatch(values.dtype == DType::f16 ? kernels.partials : kernels.partials_f32,
                      {u32(rows, "partial rows"), 1, 1}, {adain::kThreads, 1, 1});
    commands.bind(adain::kFinalizePartials, partials.address);
    commands.bind(adain::kFinalizeStatistics, statistics.address);
    commands.bind_constant(
        adain::kFinalizeParams,
        adain::FinalizeParams{u32(rows, "partial rows"), static_cast<std::uint32_t>(channels),
                              static_cast<float>(tokens), pass});
    commands.barrier();
    commands.dispatch(kernels.finalize, {vectors, 1, 1}, {adain::kThreads, 1, 1});
}

// Refuses partials and statistics that do not fit `values`.
void require_scratch(const TensorView& values, const TensorView& partials,
                     const TensorView& statistics) {
    const std::int64_t channels = values.dim(1);
    const std::int64_t rows = adain_partial_rows(values.dim(0), channels);
    require(is_f32(partials, rows, channels), "the partials must be dense " +
                                                  f32_shape(rows, channels) +
                                                  ", 16-byte aligned, not " + partials.describe());
    require(is_f32(statistics, 2, channels), "the statistics must be dense " +
                                                 f32_shape(2, channels) +
                                                 ", 16-byte aligned, not " + statistics.describe());
}

}  // namespace

AdainKernels::AdainKernels(runtime::Gpu& gpu) {
    const runtime::PipelineRequest requests[] = {
        {&partials, "ltx_adain_partials", {}, adain::kThreads},
        {&partials_f32, "ltx_adain_partials_f32", {}, adain::kThreads},
        {&finalize, "ltx_adain_finalize", {}, adain::kThreads},
        {&region_levels, "ltx_adain_region_levels", {}, adain::kThreads},
        {&restyle, "ltx_adain_restyle", {}, adain::kThreads},
        {&texture_energy, "ltx_adain_texture_energy", {}, adain::kThreads},
        {&texture_upsample, "ltx_adain_texture_upsample", {}, adain::kThreads},
        {&texture_support, "ltx_adain_texture_support", {}, adain::kThreads},
        {&texture_map, "ltx_adain_texture_map", {}, adain::kThreads},
        {&restyle_map, "ltx_adain_restyle_map", {}, adain::kThreads},
    };
    gpu.library("ltx2_adain").build(requests);
}

bool adain_channels(std::int64_t channels) noexcept {
    return channels >= 4 && channels % 4 == 0 && channels / 4 <= adain::kThreads &&
           std::has_single_bit(static_cast<std::uint64_t>(channels / 4));
}

std::int64_t adain_partial_rows(std::int64_t tokens, std::int64_t channels) {
    require(tokens >= 0 && adain_channels(channels),
            std::to_string(tokens) + " tokens of " + std::to_string(channels) +
                " channels are not a latent the kernels take");
    const std::int64_t chunk =
        std::int64_t{adain::kThreads} * 4 / channels * adain::kTokensPerThread;
    return tokens / chunk + (tokens % chunk != 0);
}

void encode_channel_statistics(const AdainKernels& kernels, CommandBuffer& commands,
                               const TensorView& latent, const TensorView& partials,
                               const TensorView& statistics) {
    latent_channels(latent);
    const std::int64_t tokens = latent.dim(0);
    require(tokens >= 2 && tokens <= kMaxTokens,
            "the statistics take 2 to 2^24 tokens, not " + std::to_string(tokens));
    require_scratch(latent, partials, statistics);
    // Two passes, each summing chunks then their partials: the means, then the deviations about
    // them.
    for (std::uint32_t pass = 0; pass < 2; ++pass) {
        encode_pass(kernels, commands, latent, partials, statistics, pass);
    }
}

void encode_channel_means(const AdainKernels& kernels, CommandBuffer& commands,
                          const TensorView& values, const TensorView& partials,
                          const TensorView& statistics) {
    latent_channels(values, values.dtype == DType::f32 ? DType::f32 : DType::f16);
    const std::int64_t tokens = values.dim(0);
    require(tokens >= 1 && tokens <= kMaxTokens,
            "the means take 1 to 2^24 tokens, not " + std::to_string(tokens));
    require_scratch(values, partials, statistics);
    encode_pass(kernels, commands, values, partials, statistics, 0);
}

void encode_region_levels(const AdainKernels& kernels, CommandBuffer& commands,
                          const TensorView& latent, const TensorView& reference,
                          std::int64_t frames, std::int64_t height, std::int64_t width,
                          std::int64_t window, const TensorView& levels) {
    const std::int64_t channels = latent_channels(latent);
    require(latent_channels(reference) == channels, "the latent has " + std::to_string(channels) +
                                                        " channels and the reference " +
                                                        std::to_string(reference.dim(1)));
    require(frames >= 1 && height >= 2 && width >= 2 && height % 2 == 0 && width % 2 == 0,
            "the region levels take frames of even sides, each reference token covering 2 x 2 of "
            "the latent's, not " +
                std::to_string(frames) + " frames of " + std::to_string(height) + " x " +
                std::to_string(width));
    require(latent.dim(0) == frames * height * width,
            latent.describe() + " is not " + std::to_string(frames) + " frames of " +
                std::to_string(height) + " x " + std::to_string(width) + " tokens");
    require(reference.dim(0) == frames * (height / 2) * (width / 2),
            reference.describe() + " is not " + std::to_string(frames) + " frames of " +
                std::to_string(height / 2) + " x " + std::to_string(width / 2) + " tokens");
    require(
        window >= 3 && window <= 2 * std::int64_t{adain::kMaxRegionRadius} + 1 && window % 2 == 1,
        "the region window is an odd number of tokens from 3 to 15, not " + std::to_string(window));
    require(is_f32(levels, latent.dim(0), channels),
            "the region levels must be dense " + f32_shape(latent.dim(0), channels) +
                ", 16-byte aligned, not " + levels.describe());
    const std::int64_t quads = latent.numel() / 4;
    commands.bind(adain::kRegionLatent, latent.address);
    commands.bind(adain::kRegionReference, reference.address);
    commands.bind(adain::kRegionOutput, levels.address);
    commands.bind_constant(
        adain::kRegionParams,
        adain::RegionParams{u32(quads, "latent quads"), static_cast<std::uint32_t>(channels / 4),
                            u32(height, "height"), u32(width, "width"),
                            static_cast<std::uint32_t>(window / 2)});
    commands.barrier();
    commands.dispatch(kernels.region_levels, {groups(quads, adain::kThreads), 1, 1},
                      {adain::kThreads, 1, 1});
}

void encode_restyle(const AdainKernels& kernels, CommandBuffer& commands, const TensorView& latent,
                    const TensorView& statistics, const TensorView& reference,
                    const RestyleBlend& blend, const TensorView& region,
                    const TensorView& region_means) {
    const std::int64_t channels = latent_channels(latent);
    require(is_f32(statistics, 2, channels) && is_f32(reference, 2, channels),
            "both statistics must be dense " + f32_shape(2, channels) + ", 16-byte aligned, not " +
                statistics.describe() + " and " + reference.describe());
    const auto within = [](float value) {
        return std::isfinite(value) && value >= 0.0f && value <= 4.0f;
    };
    require(within(blend.factor), "the factor must be 0 to 4, not " + std::to_string(blend.factor));
    require(blend.match || within(blend.spread),
            "the spread's factor must be 0 to 4, not " + std::to_string(blend.spread));
    require(within(blend.region),
            "the region strength must be 0 to 4, not " + std::to_string(blend.region));
    if (blend.region != 0.0f) {
        require(is_f32(region, latent.dim(0), channels) && is_f32(region_means, 2, channels),
                "the region levels must be dense " + f32_shape(latent.dim(0), channels) +
                    " and their means " + f32_shape(2, channels) + ", 16-byte aligned, not " +
                    region.describe() + " and " + region_means.describe());
    }
    const std::int64_t quads = latent.numel() / 4;
    commands.bind(adain::kRestyleLatent, latent.address);
    commands.bind(adain::kRestyleReference, reference.address);
    commands.bind(adain::kRestyleOwn, statistics.address);
    // Without a region strength the kernel reads neither region slot; the statistics' address
    // stands in for them.
    commands.bind(adain::kRestyleRegion,
                  blend.region != 0.0f ? region.address : statistics.address);
    commands.bind(adain::kRestyleRegionMean,
                  blend.region != 0.0f ? region_means.address : statistics.address);
    commands.bind_constant(
        adain::kRestyleParams,
        adain::RestyleParams{u32(quads, "latent quads"), static_cast<std::uint32_t>(channels / 4),
                             blend.factor, blend.match ? blend.factor : blend.spread,
                             blend.match ? 0u : 1u, blend.region});
    commands.barrier();
    commands.dispatch(kernels.restyle, {groups(quads, adain::kThreads), 1, 1},
                      {adain::kThreads, 1, 1});
}

namespace {

// Whether `view` is dense F32 [count], 16-byte aligned.
bool is_f32_tokens(const TensorView& view, std::int64_t count) {
    return view.dtype == DType::f32 && view.rank == 1 && view.is_dense() && view.dim(0) == count &&
           view.address != 0 && view.address % 16 == 0;
}

// Refuses a frames' grid the anchored kernels cannot take, both sides even when `even`; returns
// its tokens.
std::int64_t grid_tokens(std::int64_t frames, std::int64_t height, std::int64_t width, bool even) {
    require(frames >= 1 && height >= 1 && width >= 1 &&
                (!even || (height >= 2 && width >= 2 && height % 2 == 0 && width % 2 == 0)),
            std::string(even ? "the upscaled grid's frames have even sides" : "a grid has frames") +
                ", not " + std::to_string(frames) + " frames of " + std::to_string(height) + " x " +
                std::to_string(width));
    return kernels::checked_product({frames, height, width}, "grid tokens");
}

// Whether a window is odd from 1 to 2 kMaxTextureRadius + 1 tokens.
bool texture_window(std::int64_t window) {
    return window >= 1 && window <= 2 * std::int64_t{adain::kMaxTextureRadius} + 1 &&
           window % 2 == 1;
}

std::string f32_tokens(std::int64_t count) { return "F32 [" + std::to_string(count) + "]"; }

}  // namespace

void encode_texture_energy(const AdainKernels& kernels, CommandBuffer& commands,
                           const TensorView& reference, std::int64_t frames, std::int64_t height,
                           std::int64_t width, const AdainTexture& texture,
                           const TensorView& energy) {
    const std::int64_t channels = latent_channels(reference);
    require(channels == adain::kTextureChannels,
            "the texture estimate reads 128 channels, not " + std::to_string(channels));
    const std::string problem = adain_texture_problem(texture);
    require(problem.empty(), "the texture estimate is not one the kernels take: " + problem);
    const std::int64_t tokens = grid_tokens(frames, height, width, false);
    require(reference.dim(0) == tokens, reference.describe() + " is not " + std::to_string(frames) +
                                            " frames of " + std::to_string(height) + " x " +
                                            std::to_string(width) + " tokens");
    require(is_f32_tokens(energy, tokens), "the energy must be dense " + f32_tokens(tokens) +
                                               ", 16-byte aligned, not " + energy.describe());
    commands.bind(adain::kEnergyLatent, reference.address);
    commands.bind_array(adain::kEnergyCoefficients, std::span<const float>(texture.coefficients));
    commands.bind(adain::kEnergyOutput, energy.address);
    commands.bind_constant(
        adain::kEnergyParams,
        adain::EnergyParams{u32(tokens, "texture tokens"), u32(height, "height"),
                            u32(width, "width"), static_cast<std::uint32_t>(texture.box_window / 2),
                            texture.bias, texture.square_scale, texture.square_cap,
                            texture.logit_low, texture.logit_high, texture.floor});
    commands.barrier();
    commands.dispatch(kernels.texture_energy,
                      {groups(tokens, std::uint32_t{adain::kThreads} / adain::kTextureLanes), 1, 1},
                      {adain::kThreads, 1, 1});
}

void encode_texture_upsample(const AdainKernels& kernels, CommandBuffer& commands,
                             const TensorView& energy, std::int64_t frames, std::int64_t height,
                             std::int64_t width, const TensorView& upsampled) {
    const std::int64_t tokens = grid_tokens(frames, height, width, true);
    const std::int64_t source = tokens / 4;
    require(is_f32_tokens(energy, source), "the energy must be dense " + f32_tokens(source) +
                                               ", 16-byte aligned, not " + energy.describe());
    require(is_f32_tokens(upsampled, tokens), "the upsampled energy must be dense " +
                                                  f32_tokens(tokens) + ", 16-byte aligned, not " +
                                                  upsampled.describe());
    commands.bind(adain::kUpsampleEnergy, energy.address);
    commands.bind(adain::kUpsampleOutput, upsampled.address);
    commands.bind_constant(adain::kUpsampleParams,
                           adain::UpsampleParams{u32(tokens, "upscaled tokens"),
                                                 u32(height, "height"), u32(width, "width")});
    commands.barrier();
    commands.dispatch(kernels.texture_upsample, {groups(tokens, adain::kThreads), 1, 1},
                      {adain::kThreads, 1, 1});
}

void encode_texture_support(const AdainKernels& kernels, CommandBuffer& commands,
                            const TensorView& upsampled, std::int64_t frames, std::int64_t height,
                            std::int64_t width, const AdainTexture& texture,
                            const TensorView& support) {
    const std::string problem = adain_texture_problem(texture);
    require(problem.empty(), "the texture estimate is not one the kernels take: " + problem);
    const std::int64_t tokens = grid_tokens(frames, height, width, false);
    require(is_f32_tokens(upsampled, tokens) && is_f32_tokens(support, tokens),
            "the upsampled energy and the support must be dense " + f32_tokens(tokens) +
                ", 16-byte aligned, not " + upsampled.describe() + " and " + support.describe());
    commands.bind(adain::kSupportEnergy, upsampled.address);
    commands.bind(adain::kSupportOutput, support.address);
    commands.bind_constant(
        adain::kSupportParams,
        adain::SupportParams{
            u32(tokens, "upscaled tokens"), u32(height, "height"), u32(width, "width"),
            static_cast<std::uint32_t>(texture.support_window / 2), texture.luma_scale,
            texture.ramp_low, texture.ramp_high, texture.support_low, texture.support_high});
    commands.barrier();
    commands.dispatch(kernels.texture_support, {groups(tokens, adain::kThreads), 1, 1},
                      {adain::kThreads, 1, 1});
}

void encode_texture_map(const AdainKernels& kernels, CommandBuffer& commands,
                        const TensorView& support, std::int64_t frames, std::int64_t height,
                        std::int64_t width, std::int64_t persistence_window, float background,
                        float texture, const TensorView& map, MapContext context) {
    const std::int64_t tokens = grid_tokens(frames, height, width, false);
    require(context.before >= 0 && context.before <= 1 && context.after >= 0 && context.after <= 1,
            "the map's support holds 0 or 1 frames before the map's and after them, not " +
                std::to_string(context.before) + " and " + std::to_string(context.after));
    const std::int64_t support_frames = frames + context.before + context.after;
    const std::int64_t support_tokens = grid_tokens(support_frames, height, width, false);
    require(texture_window(persistence_window),
            "the persistence window is an odd number of tokens from 1 to 7, not " +
                std::to_string(persistence_window));
    require(std::isfinite(background) && std::isfinite(texture) && background >= 0.0f &&
                texture >= background && texture <= 4.0f,
            "the background's and the texture's factors must be from 0 to 4, the texture's at "
            "least the background's, not " +
                std::to_string(background) + " and " + std::to_string(texture));
    require(is_f32_tokens(support, support_tokens),
            "the support must be dense " + f32_tokens(support_tokens) + ", 16-byte aligned, not " +
                support.describe());
    require(is_f32(map, tokens, 4), "the map must be dense " + f32_shape(tokens, 4) +
                                        ", 16-byte aligned, not " + map.describe());
    commands.bind(adain::kMapSupport, support.address);
    commands.bind(adain::kMapOutput, map.address);
    commands.bind_constant(
        adain::kMapParams,
        adain::MapParams{u32(tokens, "upscaled tokens"), u32(support_frames, "support frames"),
                         static_cast<std::uint32_t>(context.before), u32(height, "height"),
                         u32(width, "width"), static_cast<std::uint32_t>(persistence_window / 2),
                         background, texture - background});
    commands.barrier();
    commands.dispatch(kernels.texture_map, {groups(tokens, adain::kThreads), 1, 1},
                      {adain::kThreads, 1, 1});
}

void encode_restyle_map(const AdainKernels& kernels, CommandBuffer& commands,
                        const TensorView& latent, const TensorView& statistics,
                        const TensorView& reference, const TensorView& map,
                        const TensorView& output, float region, const TensorView& region_levels,
                        const TensorView& region_means) {
    const std::int64_t channels = latent_channels(latent);
    const TensorView& into = output.address != 0 ? output : latent;
    require(into.dtype == DType::f16 && into.rank == 2 && into.is_dense() &&
                into.dim(0) == latent.dim(0) && into.dim(1) == channels && into.address % 8 == 0,
            "the restyle's destination must be dense F16 in the latent's shape, 8-byte aligned, "
            "not " +
                into.describe());
    require(is_f32(statistics, 2, channels) && is_f32(reference, 2, channels),
            "both statistics must be dense " + f32_shape(2, channels) + ", 16-byte aligned, not " +
                statistics.describe() + " and " + reference.describe());
    require(is_f32(map, latent.dim(0), 4), "the map must be dense " + f32_shape(latent.dim(0), 4) +
                                               ", 16-byte aligned, not " + map.describe());
    require(std::isfinite(region) && region >= 0.0f && region <= 4.0f,
            "the region strength must be 0 to 4, not " + std::to_string(region));
    if (region != 0.0f) {
        require(is_f32(region_levels, latent.dim(0), channels) && is_f32(region_means, 2, channels),
                "the region levels must be dense " + f32_shape(latent.dim(0), channels) +
                    " and their means " + f32_shape(2, channels) + ", 16-byte aligned, not " +
                    region_levels.describe() + " and " + region_means.describe());
    }
    const std::int64_t quads = latent.numel() / 4;
    commands.bind(adain::kRestyleLatent, latent.address);
    commands.bind(adain::kRestyleReference, reference.address);
    commands.bind(adain::kRestyleOwn, statistics.address);
    // Without a region strength the kernel reads neither region slot; the statistics' address
    // stands in for them.
    commands.bind(adain::kRestyleRegion,
                  region != 0.0f ? region_levels.address : statistics.address);
    commands.bind(adain::kRestyleRegionMean,
                  region != 0.0f ? region_means.address : statistics.address);
    commands.bind(adain::kMapRestyleFactors, map.address);
    commands.bind(adain::kMapRestyleOutput, into.address);
    commands.bind_constant(
        adain::kRestyleParams,
        adain::RestyleParams{u32(quads, "latent quads"), static_cast<std::uint32_t>(channels / 4),
                             0.0f, 0.0f, 0u, region});
    commands.barrier();
    commands.dispatch(kernels.restyle_map, {groups(quads, adain::kThreads), 1, 1},
                      {adain::kThreads, 1, 1});
}

}  // namespace kinomtl::ltx2
