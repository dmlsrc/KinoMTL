#include "engine/models/ltx2/latent_adain.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <string_view>

#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Storage;
using runtime::TensorView;

constexpr Require require("latent AdaIN: ");

void require_latent(const TensorView& view, const char* what) {
    require(view.dtype == DType::f16 && view.rank == 2 && view.is_dense() && view.address % 8 == 0,
            std::string(what) + " must be dense F16 [tokens, channels], 8-byte aligned, not " +
                view.describe());
    require(view.dim(0) >= 2, std::string(what) + " has " + std::to_string(view.dim(0)) +
                                  " tokens; an unbiased standard deviation needs two");
    require(adain_channels(view.dim(1)),
            std::string(what) + " has " + std::to_string(view.dim(1)) +
                " channels; the kernels take a multiple of 4 whose quarter is a power of two up "
                "to 256");
}

bool within(float value) { return std::isfinite(value) && value >= 0.0f && value <= 4.0f; }

// A view the channel means take: dense F16 [tokens, channels] of one token or more.
void require_means_view(const TensorView& view, const char* what) {
    require(view.dtype == DType::f16 && view.rank == 2 && view.is_dense() &&
                view.address % 8 == 0 && view.dim(0) >= 1 && adain_channels(view.dim(1)),
            std::string(what) + " must be dense F16 [tokens, channels], 8-byte aligned, not " +
                view.describe());
}

// The mean shifts a restyle at factor 1 asks of `report`'s channel means: |reference - latent| in
// each channel, the largest, the channel it is in, and their mean.
void fill_mean_shifts(LatentAdainReport& report) {
    double shifts = 0.0;
    for (std::size_t k = 0; k < report.latent_means.size(); ++k) {
        const double shift = std::fabs(report.reference_means[k] - report.latent_means[k]);
        if (shift > report.largest_mean_shift) {
            report.largest_mean_shift = shift;
            report.largest_mean_shift_channel = static_cast<std::int64_t>(k);
        }
        shifts += shift;
    }
    report.mean_mean_shift = shifts / static_cast<double>(report.latent_means.size());
}

}  // namespace

LatentAdain::LatentAdain(runtime::Gpu& gpu) : gpu_(gpu), kernels_(gpu) {}

std::vector<std::function<void()>> LatentAdain::pipeline_builds(runtime::Gpu& gpu) {
    return {[&gpu] { const AdainKernels kernels(gpu); }};
}

LatentAdain::Measured LatentAdain::measure(const TensorView& latent, const TensorView& reference) {
    require_latent(latent, "the latent");
    require_latent(reference, "the reference");
    const std::int64_t channels = latent.dim(1);
    require(reference.dim(1) == channels, "the latent has " + std::to_string(channels) +
                                              " channels and the reference " +
                                              std::to_string(reference.dim(1)));

    // Both sides' statistics, CPU-visible for the checks: the latent's in rows 0 and 1, the
    // reference's in rows 2 and 3. One partials buffer serves both, one after the other.
    const auto stat_bytes = static_cast<std::size_t>(channels) * 2 * sizeof(float);
    Measured measured{gpu_.new_buffer(2 * stat_bytes, Storage::shared, Residency::activations,
                                      "latent AdaIN statistics"),
                      {}};
    const std::int64_t rows = std::max(adain_partial_rows(latent.dim(0), channels),
                                       adain_partial_rows(reference.dim(0), channels));
    Buffer partials =
        gpu_.new_buffer(static_cast<std::size_t>(rows * channels) * sizeof(float),
                        Storage::gpu_only, Residency::activations, "latent AdaIN partials");
    const TensorView own = runtime::view(measured.statistics, DType::f32, {2, channels});
    const TensorView styled_by =
        runtime::view(measured.statistics, DType::f32, {2, channels}, stat_bytes);
    const auto partials_of = [&](const TensorView& view) {
        return runtime::view(partials, DType::f32,
                             {adain_partial_rows(view.dim(0), channels), channels});
    };
    {
        runtime::CommandBuffer commands = gpu_.begin("latent AdaIN: statistics");
        encode_channel_statistics(kernels_, commands, latent, partials_of(latent), own);
        encode_channel_statistics(kernels_, commands, reference, partials_of(reference), styled_by);
        gpu_.wait(gpu_.commit(commands));
    }

    const auto values = measured.statistics.bytes().values<float>();
    const auto c = static_cast<std::size_t>(channels);
    LatentAdainReport& report = measured.report;
    report.reference_tokens = reference.dim(0);
    report.latent_tokens = latent.dim(0);
    report.channels = channels;
    report.smallest_scale = std::numeric_limits<double>::infinity();
    report.latent_means.resize(c);
    report.reference_means.resize(c);
    for (std::size_t k = 0; k < c; ++k) {
        const double std_own = values[k], mean_own = values[c + k];
        const double std_ref = values[2 * c + k], mean_ref = values[3 * c + k];
        const std::string channel = "channel " + std::to_string(k);
        require(std::isfinite(std_own) && std::isfinite(mean_own),
                "the latent's " + channel + " has a statistic that is not finite (std " +
                    std::to_string(std_own) + ", mean " + std::to_string(mean_own) + ")");
        require(std::isfinite(std_ref) && std::isfinite(mean_ref),
                "the reference's " + channel + " has a statistic that is not finite (std " +
                    std::to_string(std_ref) + ", mean " + std::to_string(mean_ref) + ")");
        require(std_own > 0.0, "the latent's " + channel +
                                   " has a standard deviation of zero: every value is " +
                                   std::to_string(mean_own) + ", and it cannot be restyled");
        report.latent_means[k] = mean_own;
        report.reference_means[k] = mean_ref;
        const double scale = std_ref / std_own;
        report.smallest_scale = std::min(report.smallest_scale, scale);
        report.largest_scale = std::max(report.largest_scale, scale);
    }
    fill_mean_shifts(report);
    return measured;
}

LatentAdainReport LatentAdain::measure_means(const TensorView& latent,
                                             const TensorView& reference) {
    require_means_view(latent, "the latent");
    require_means_view(reference, "the reference");
    require(reference.dim(1) == latent.dim(1), "the latent has " + std::to_string(latent.dim(1)) +
                                                   " channels and the reference " +
                                                   std::to_string(reference.dim(1)));
    LatentAdainReport report;
    report.reference_tokens = reference.dim(0);
    report.latent_tokens = latent.dim(0);
    report.channels = latent.dim(1);
    report.latent_means = channel_means(latent);
    report.reference_means = channel_means(reference);
    fill_mean_shifts(report);
    return report;
}

LatentAdainReport LatentAdain::restyle(const TensorView& latent, const TensorView& reference,
                                       const Measured& measured, const AdainParts& parts,
                                       const AdainGrid* grid) {
    return restyle_with(latent, reference, measured, parts, grid, nullptr, nullptr);
}

LatentAdainReport LatentAdain::restyle(const TensorView& latent, const TensorView& reference,
                                       const Measured& measured, const AdainParts& parts,
                                       const AdainGrid* grid, const FactorMap& map,
                                       const TensorView* output) {
    return restyle_with(latent, reference, measured, parts, grid, &map, output);
}

LatentAdainReport LatentAdain::restyle_with(const TensorView& latent, const TensorView& reference,
                                            const Measured& measured, const AdainParts& parts,
                                            const AdainGrid* grid, const FactorMap* map,
                                            const TensorView* output) {
    require_latent(latent, "the latent");
    require_latent(reference, "the reference");
    const std::int64_t channels = latent.dim(1);
    require(measured.report.channels == channels && reference.dim(1) == channels &&
                measured.report.latent_tokens == latent.dim(0) &&
                measured.report.reference_tokens == reference.dim(0),
            "the statistics were measured for " + std::to_string(measured.report.latent_tokens) +
                " and " + std::to_string(measured.report.reference_tokens) + " tokens of " +
                std::to_string(measured.report.channels) + " channels, not these latents");
    require(within(parts.level), "the factor must be 0 to 4, not " + std::to_string(parts.level));
    require(
        !parts.spread || within(*parts.spread),
        "the spread's factor must be 0 to 4, not " + std::to_string(parts.spread.value_or(0.0f)));
    require(within(parts.region),
            "the region strength must be 0 to 4, not " + std::to_string(parts.region));
    const bool region = parts.region > 0.0f;
    require(!region || grid != nullptr, "the region levels need the latents' grid");
    if (map != nullptr) {
        require(!parts.spread,
                "a restyle at each token's factor takes no spread of its own: the spread follows "
                "each token's factor");
        require(map->tokens == latent.dim(0), "the factor map holds " +
                                                  std::to_string(map->tokens) + " tokens, not " +
                                                  std::to_string(latent.dim(0)));
    }

    const auto stat_bytes = static_cast<std::size_t>(channels) * 2 * sizeof(float);
    const TensorView own = runtime::view(measured.statistics, DType::f32, {2, channels});
    const TensorView styled_by =
        runtime::view(measured.statistics, DType::f32, {2, channels}, stat_bytes);
    // The region levels and their means, in buffers of their own, made only for a region
    // strength.
    Buffer levels, partials, level_means;
    TensorView levels_view, means_view;
    if (region) {
        const std::int64_t tokens = latent.dim(0);
        levels = gpu_.new_buffer(static_cast<std::size_t>(tokens * channels) * sizeof(float),
                                 Storage::gpu_only, Residency::activations,
                                 "latent AdaIN region levels");
        const std::int64_t rows = adain_partial_rows(tokens, channels);
        partials = gpu_.new_buffer(static_cast<std::size_t>(rows * channels) * sizeof(float),
                                   Storage::gpu_only, Residency::activations,
                                   "latent AdaIN region partials");
        level_means = gpu_.new_buffer(stat_bytes, Storage::gpu_only, Residency::activations,
                                      "latent AdaIN region means");
        levels_view = runtime::view(levels, DType::f32, {tokens, channels});
        means_view = runtime::view(level_means, DType::f32, {2, channels});
        runtime::CommandBuffer commands = gpu_.begin("latent AdaIN: region levels and restyle");
        encode_region_levels(kernels_, commands, latent, reference, grid->frames, grid->height,
                             grid->width, parts.window, levels_view);
        encode_channel_means(kernels_, commands, levels_view,
                             runtime::view(partials, DType::f32, {rows, channels}), means_view);
        if (map != nullptr) {
            encode_restyle_map(kernels_, commands, latent, own, styled_by, map->view(),
                               output != nullptr ? *output : TensorView{}, parts.region,
                               levels_view, means_view);
        } else {
            encode_restyle(kernels_, commands, latent, own, styled_by,
                           {.factor = parts.level,
                            .match = !parts.spread,
                            .spread = parts.spread.value_or(parts.level),
                            .region = parts.region},
                           levels_view, means_view);
        }
        gpu_.wait(gpu_.commit(commands));
    } else if (map != nullptr) {
        runtime::CommandBuffer commands =
            gpu_.begin("latent AdaIN: restyle at each token's factor");
        encode_restyle_map(kernels_, commands, latent, own, styled_by, map->view(),
                           output != nullptr ? *output : TensorView{});
        gpu_.wait(gpu_.commit(commands));
    } else {
        runtime::CommandBuffer commands = gpu_.begin("latent AdaIN: restyle");
        encode_restyle(kernels_, commands, latent, own, styled_by,
                       {.factor = parts.level,
                        .match = !parts.spread,
                        .spread = parts.spread.value_or(parts.level)});
        gpu_.wait(gpu_.commit(commands));
    }
    LatentAdainReport report = measured.report;
    report.factor = map != nullptr ? static_cast<float>(map->mean_factor) : parts.level;
    return report;
}

TensorView FactorMap::view() const { return runtime::view(map, DType::f32, {tokens, 4}); }

std::vector<double> LatentAdain::map_start_means(const TensorView& latent,
                                                 const TensorView& reference,
                                                 const Measured& measured, const AdainParts& parts,
                                                 const AdainGrid* grid, const FactorMap& map) {
    require_latent(latent, "the latent");
    Buffer start =
        gpu_.new_buffer(static_cast<std::size_t>(latent.numel()) * sizeof(_Float16),
                        Storage::gpu_only, Residency::activations, "latent AdaIN anchored start");
    const TensorView start_view = runtime::view(start, DType::f16, {latent.dim(0), latent.dim(1)});
    restyle_with(latent, reference, measured, parts, grid, &map, &start_view);
    return channel_means(start_view);
}

FactorMap LatentAdain::factor_map(const TensorView& reference, const AdainGrid& grid,
                                  const AdainTexture& texture, float background,
                                  float texture_factor, MapContext context) {
    require_means_view(reference, "the reference");
    require(grid.frames >= 1 && grid.height >= 2 && grid.width >= 2 && grid.height % 2 == 0 &&
                grid.width % 2 == 0,
            "the factor map's grid has frames of even sides, not " + std::to_string(grid.frames) +
                " frames of " + std::to_string(grid.height) + " x " + std::to_string(grid.width));
    require(context.before >= 0 && context.before <= 1 && context.after >= 0 && context.after <= 1,
            "the factor map reads 0 or 1 frames before the latent's and after them, not " +
                std::to_string(context.before) + " and " + std::to_string(context.after));
    const std::int64_t frame = grid.height * grid.width;
    const std::int64_t tokens = grid.frames * frame;
    // The support's frames: the latent's and the context's beside them.
    const std::int64_t frames = grid.frames + context.before + context.after;
    const std::int64_t support_tokens = frames * frame;
    const std::int64_t source = support_tokens / 4;
    const auto scratch = [&](std::int64_t count, const char* label) {
        return gpu_.new_buffer(static_cast<std::size_t>(count) * sizeof(float), Storage::gpu_only,
                               Residency::activations, label);
    };
    Buffer energy = scratch(source, "latent AdaIN texture energy");
    Buffer upsampled = scratch(support_tokens, "latent AdaIN upsampled texture energy");
    Buffer support = scratch(support_tokens, "latent AdaIN texture support");
    FactorMap out{.map = scratch(4 * tokens, "latent AdaIN factor map"), .tokens = tokens};
    const std::int64_t rows = adain_partial_rows(tokens, 4);
    Buffer partials = scratch(4 * rows, "latent AdaIN factor map partials");
    Buffer means = gpu_.new_buffer(8 * sizeof(float), Storage::shared, Residency::activations,
                                   "latent AdaIN factor map means");
    const TensorView energy_view = runtime::view(energy, DType::f32, {source});
    const TensorView upsampled_view = runtime::view(upsampled, DType::f32, {support_tokens});
    const TensorView support_view = runtime::view(support, DType::f32, {support_tokens});
    constexpr std::string_view label = "latent AdaIN: texture map";
    runtime::CommandBuffer commands = gpu_.begin(label);
    encode_texture_energy(kernels_, commands, reference, frames, grid.height / 2, grid.width / 2,
                          texture, energy_view);
    encode_texture_upsample(kernels_, commands, energy_view, frames, grid.height, grid.width,
                            upsampled_view);
    encode_texture_support(kernels_, commands, upsampled_view, frames, grid.height, grid.width,
                           texture, support_view);
    encode_texture_map(kernels_, commands, support_view, grid.frames, grid.height, grid.width,
                       texture.persistence_window, background, texture_factor, out.view(), context);
    encode_channel_means(kernels_, commands, out.view(),
                         runtime::view(partials, DType::f32, {rows, 4}),
                         runtime::view(means, DType::f32, {2, 4}));
    // The commits earlier work left, set aside, so that the map's own remain.
    (void)gpu_.take_timings();
    gpu_.wait(gpu_.commit(commands));
    for (const runtime::CommitTiming& timing : gpu_.take_timings()) {
        if (timing.label == label) {
            out.gpu_seconds += timing.gpu_end - timing.gpu_start;
        }
    }
    const auto values = means.bytes().values<float>();
    out.gate_mean = values[4];
    out.gate_share = values[5];
    out.mean_factor = values[6];
    out.full_share = values[7];
    require(std::isfinite(out.gate_mean) && std::isfinite(out.gate_share) &&
                std::isfinite(out.mean_factor) && std::isfinite(out.full_share),
            "the factor map has a mean that is not finite");
    return out;
}

LatentAdainReport LatentAdain::restyle(const TensorView& latent, const TensorView& reference,
                                       float factor) {
    // The factor first, so that one outside is refused before any GPU work.
    require(within(factor), "the factor must be 0 to 4, not " + std::to_string(factor));
    const Measured measured = measure(latent, reference);
    return restyle(latent, reference, measured, AdainParts{.level = factor});
}

std::vector<double> LatentAdain::channel_means(const TensorView& latent) {
    require_means_view(latent, "the latent");
    const std::int64_t channels = latent.dim(1);
    Buffer statistics =
        gpu_.new_buffer(static_cast<std::size_t>(channels) * 2 * sizeof(float), Storage::shared,
                        Residency::activations, "latent AdaIN means");
    const std::int64_t rows = adain_partial_rows(latent.dim(0), channels);
    Buffer partials =
        gpu_.new_buffer(static_cast<std::size_t>(rows * channels) * sizeof(float),
                        Storage::gpu_only, Residency::activations, "latent AdaIN mean partials");
    {
        runtime::CommandBuffer commands = gpu_.begin("latent AdaIN: channel means");
        encode_channel_means(kernels_, commands, latent,
                             runtime::view(partials, DType::f32, {rows, channels}),
                             runtime::view(statistics, DType::f32, {2, channels}));
        gpu_.wait(gpu_.commit(commands));
    }
    const auto values = statistics.bytes().values<float>();
    std::vector<double> means(static_cast<std::size_t>(channels));
    for (std::size_t k = 0; k < means.size(); ++k) {
        means[k] = values[means.size() + k];
        require(std::isfinite(means[k]),
                "the latent's channel " + std::to_string(k) + " has a mean that is not finite");
    }
    return means;
}

}  // namespace kinomtl::ltx2
