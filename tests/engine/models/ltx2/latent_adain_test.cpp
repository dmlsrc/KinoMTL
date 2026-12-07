// Latent AdaIN (latent_adain.hpp, kernels/adain.hpp) on the GPU against CPU loops in double.
// The statistics: each channel's mean and unbiased standard deviation over two tokens (where a
// biased divisor is off by a factor of sqrt 2), over token counts that are not whole chunks or
// lane runs of the reduction, one frame and several, at 32, 128 and 1024 channels, and over values
// far from zero with a small spread, whose deviation only survives FP32 when it is taken about
// the mean; each within the bound the header states. The same bound over 2^18 tokens, about the
// most a long run's upscaled latent holds. The channel means alone, of F16 and of F32 values,
// within the same bound, from one token up. The restyle, in place, from a reference of a quarter
// of the latent's tokens, at factor 1, on both sides of torch.lerp's switch at 0.5 and past 1,
// with the level and the spread each at a factor of its own (the spread at 0 too), and with the
// region levels added: each window's mean of the reference copied 2 x 2 onto the latent's grid
// less the latent's own, less its mean over the latent, in windows of 3, 5 and 15 tokens whose
// coordinates the frames' edges hold, at 32 and 128 channels; each value within 0.5625 of an FP16
// spacing of the exact result plus what the stated FP32 statistics and sums allow. The report's
// channel means. Refusals before any GPU work, a channel of zero deviation and statistics that
// are not finite refused after the statistics with the latent left as it was, where the means
// alone, a reading's, take that channel and a one-token reference, and a first restyle
// after the early batch's builds that builds no pipeline.
#include "engine/models/ltx2/latent_adain.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "engine/models/ltx2/kernels/adain.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/fp16_tolerance.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Storage;
using runtime::TensorView;

// The header's bounds: 2^-18 of a channel's mean absolute value for its mean, 2^-19 of the
// standard deviation for it, plus half the square of the mean's error over it.
const double kMeanBound = std::ldexp(1.0, -18);
const double kStdBound = std::ldexp(1.0, -19);

// The next of a splitmix64 sequence, as a uniform value in [-1, 1).
double uniform(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    return std::ldexp(static_cast<double>(z >> 11), -52) - 1.0;
}

// A token-major F16 latent [tokens, channels], channel c spread uniformly about its own center
// with its own spread, so that every channel has statistics of its own. A cheap generator: the
// largest case draws 2^25 values.
std::vector<_Float16> latent_values(std::int64_t tokens, std::int64_t channels, double center,
                                    double spread, std::uint64_t seed) {
    std::uint64_t state = seed;
    std::vector<double> centers(static_cast<std::size_t>(channels));
    std::vector<double> spreads(centers.size());
    for (std::size_t c = 0; c < centers.size(); ++c) {
        centers[c] = center + spread * uniform(state);
        spreads[c] = spread * std::sqrt(3.0) * (0.5 + static_cast<double>(c % 7) / 6.0);
    }
    std::vector<_Float16> values(static_cast<std::size_t>(tokens * channels));
    for (std::size_t i = 0; i < values.size(); ++i) {
        const std::size_t c = i % centers.size();
        values[i] = static_cast<_Float16>(centers[c] + spreads[c] * uniform(state));
    }
    return values;
}

// Each channel's exact statistics of its F16 values.
struct Exact {
    std::vector<double> mean, std, mean_abs;
};

Exact exact_statistics(const std::vector<_Float16>& values, std::int64_t channels) {
    const auto c = static_cast<std::size_t>(channels);
    const std::size_t tokens = values.size() / c;
    Exact out{std::vector<double>(c, 0.0), std::vector<double>(c, 0.0),
              std::vector<double>(c, 0.0)};
    for (std::size_t i = 0; i < values.size(); ++i) {
        out.mean[i % c] += static_cast<double>(values[i]);
        out.mean_abs[i % c] += std::fabs(static_cast<double>(values[i]));
    }
    for (std::size_t k = 0; k < c; ++k) {
        out.mean[k] /= static_cast<double>(tokens);
        out.mean_abs[k] /= static_cast<double>(tokens);
    }
    for (std::size_t i = 0; i < values.size(); ++i) {
        const double d = static_cast<double>(values[i]) - out.mean[i % c];
        out.std[i % c] += d * d;
    }
    for (std::size_t k = 0; k < c; ++k) {
        out.std[k] = std::sqrt(out.std[k] / static_cast<double>(tokens - 1));
    }
    return out;
}

// The GPU's statistics of `values`, F32 [2, channels] read back: the stds, then the means.
std::vector<float> gpu_statistics(runtime::Gpu& gpu, const ltx2::AdainKernels& kernels,
                                  const std::vector<_Float16>& values, std::int64_t channels) {
    const auto tokens = static_cast<std::int64_t>(values.size()) / channels;
    Buffer latent = test::upload(gpu, values, "adain test latent");
    const std::int64_t rows = ltx2::adain_partial_rows(tokens, channels);
    Buffer partials =
        test::shared(gpu, static_cast<std::size_t>(rows * channels) * 4, "adain test partials");
    Buffer statistics =
        test::nan_buffer(gpu, static_cast<std::size_t>(channels) * 4, "adain test statistics");
    runtime::CommandBuffer commands = gpu.begin("adain test: statistics");
    ltx2::encode_channel_statistics(kernels, commands,
                                    runtime::view(latent, DType::f16, {tokens, channels}),
                                    runtime::view(partials, DType::f32, {rows, channels}),
                                    runtime::view(statistics, DType::f32, {2, channels}));
    gpu.wait(gpu.commit(commands));
    return test::snapshot<float>(statistics);
}

struct StatisticsCase {
    const char* name;
    std::int64_t tokens;
    std::int64_t channels;
    double center;
    double spread;
};

// Every channel's mean and standard deviation within the stated bounds of the exact ones.
void check_statistics(runtime::Gpu& gpu, const ltx2::AdainKernels& kernels, const StatisticsCase& s,
                      std::uint64_t seed) {
    const std::vector<_Float16> values =
        latent_values(s.tokens, s.channels, s.center, s.spread, seed);
    const Exact exact = exact_statistics(values, s.channels);
    const std::vector<float> got = gpu_statistics(gpu, kernels, values, s.channels);
    const auto c = static_cast<std::size_t>(s.channels);
    double worst = 0.0;
    std::size_t worst_channel = 0;
    for (std::size_t k = 0; k < c; ++k) {
        const double mean_error = static_cast<double>(got[c + k]) - exact.mean[k];
        const double std_error = static_cast<double>(got[k]) - exact.std[k];
        const double mean_excess = std::fabs(mean_error) / (kMeanBound * exact.mean_abs[k]);
        const double std_excess =
            std::fabs(std_error) /
            (kStdBound * exact.std[k] + 0.5 * mean_error * mean_error / exact.std[k]);
        const double excess = std::max(mean_excess, std_excess);
        if (!(excess <= worst)) {
            worst = excess;
            worst_channel = k;
        }
    }
    KINOMTL_EXPECT(worst <= 1.0, std::string(s.name) + ": channel " +
                                     std::to_string(worst_channel) + " has mean " +
                                     std::to_string(got[c + worst_channel]) + " and std " +
                                     std::to_string(got[worst_channel]) + " against " +
                                     std::to_string(exact.mean[worst_channel]) + " and " +
                                     std::to_string(exact.std[worst_channel]) + ", " +
                                     std::to_string(worst) + " times the stated bound");
}

// The exact restyle of `latent` toward `reference`'s statistics with `parts`, and the FP32
// arithmetic's allowance for each value: the stated statistics bounds carried through the restyle,
// the region sums' roundings, and a few FP32 roundings of its terms. Without a spread of its own,
// the lerp at the level's factor, as torch.lerp blends; with one, the level's and the spread's
// factors apart. The region levels read the latents on `grid`, the reference half each side.
struct Restyled {
    std::vector<double> values;
    std::vector<double> allowance;
};

Restyled exact_restyle(const std::vector<_Float16>& latent, const std::vector<_Float16>& reference,
                       std::int64_t channels, const ltx2::AdainParts& parts,
                       const ltx2::AdainGrid& grid = {}) {
    const Exact own = exact_statistics(latent, channels);
    const Exact ref = exact_statistics(reference, channels);
    const auto c = static_cast<std::size_t>(channels);
    Restyled out{std::vector<double>(latent.size()), std::vector<double>(latent.size())};
    const double u = std::ldexp(1.0, -24);
    const double factor = parts.level;
    for (std::size_t i = 0; i < latent.size(); ++i) {
        const std::size_t k = i % c;
        const double x = static_cast<double>(latent[i]);
        const double scale = ref.std[k] / own.std[k];
        const double styled = (x - own.mean[k]) * scale + ref.mean[k];
        const double mean_error = kMeanBound * own.mean_abs[k];
        const double scale_error = scale * (2.0 * kStdBound + 3.0 * u);
        if (!parts.spread) {
            out.values[i] =
                factor < 0.5 ? x + factor * (styled - x) : styled - (1.0 - factor) * (styled - x);
            const double styled_error = scale * mean_error +
                                        std::fabs(x - own.mean[k]) * scale_error +
                                        kMeanBound * ref.mean_abs[k] + 2.0 * u * std::fabs(styled);
            out.allowance[i] =
                styled_error * std::max({factor, 1.0 - factor, factor - 1.0}) +
                4.0 * u * (std::fabs(x) + std::fabs(styled) + std::fabs(out.values[i]));
        } else {
            const double spread = *parts.spread;
            const double level = own.mean[k] + factor * (ref.mean[k] - own.mean[k]);
            const double gain = 1.0 + spread * (scale - 1.0);
            out.values[i] = level + (x - own.mean[k]) * gain;
            out.allowance[i] = (1.0 + factor + std::fabs(gain)) * mean_error +
                               factor * kMeanBound * ref.mean_abs[k] +
                               spread * std::fabs(x - own.mean[k]) * scale_error +
                               4.0 * u *
                                   (std::fabs(x) + std::fabs(level) + std::fabs(out.values[i]) +
                                    std::fabs(own.mean[k]) * (1.0 + std::fabs(gain)));
        }
    }
    if (parts.region == 0.0f) {
        return out;
    }
    // The region levels: each token's window means, then their mean over the latent per channel.
    const std::int64_t frame = grid.height * grid.width;
    const std::int64_t half_width = grid.width / 2, half_frame = (grid.height / 2) * half_width;
    const std::int64_t radius = parts.window / 2;
    const double taps = static_cast<double>(parts.window * parts.window);
    std::vector<double> levels(latent.size()), window_abs(latent.size());
    std::vector<double> level_means(c, 0.0), level_abs(c, 0.0);
    const std::int64_t tokens = static_cast<std::int64_t>(latent.size() / c);
    for (std::int64_t t = 0; t < tokens; ++t) {
        const std::int64_t f = t / frame, y = (t % frame) / grid.width, x = t % grid.width;
        for (std::size_t k = 0; k < c; ++k) {
            double own_sum = 0.0, ref_sum = 0.0, magnitude = 0.0;
            for (std::int64_t dy = -radius; dy <= radius; ++dy) {
                const std::int64_t row = std::clamp(y + dy, std::int64_t{0}, grid.height - 1);
                for (std::int64_t dx = -radius; dx <= radius; ++dx) {
                    const std::int64_t column = std::clamp(x + dx, std::int64_t{0}, grid.width - 1);
                    const double a = static_cast<double>(
                        latent[static_cast<std::size_t>(f * frame + row * grid.width + column) * c +
                               k]);
                    const double b = static_cast<double>(
                        reference[static_cast<std::size_t>(f * half_frame + (row / 2) * half_width +
                                                           column / 2) *
                                      c +
                                  k]);
                    own_sum += a;
                    ref_sum += b;
                    magnitude += std::fabs(a) + std::fabs(b);
                }
            }
            const std::size_t i = static_cast<std::size_t>(t) * c + k;
            levels[i] = (ref_sum - own_sum) / taps;
            window_abs[i] = magnitude / taps;
            level_means[k] += levels[i];
            level_abs[k] += std::fabs(levels[i]);
        }
    }
    for (std::size_t k = 0; k < c; ++k) {
        level_means[k] /= static_cast<double>(tokens);
        level_abs[k] /= static_cast<double>(tokens);
    }
    const double region = parts.region;
    for (std::size_t i = 0; i < latent.size(); ++i) {
        const std::size_t k = i % c;
        const double centered = levels[i] - level_means[k];
        out.values[i] += region * centered;
        // Each window sum's roundings, at most one per tap, the means' stated bound, and the
        // difference's and the product's roundings.
        out.allowance[i] += region * ((taps + 2.0) * u * window_abs[i] + kMeanBound * level_abs[k] +
                                      2.0 * u * std::fabs(centered)) +
                            2.0 * u * std::fabs(out.values[i]);
    }
    return out;
}

// The latent restyled in place toward the reference's statistics with `parts`, and the report's
// numbers: both latents on a grid of 3 frames, the reference's 4 x 5 tokens against the latent's
// 8 x 10.
void check_restyle(runtime::Gpu& gpu, ltx2::LatentAdain& adain, const ltx2::AdainParts& parts,
                   std::uint64_t seed, std::int64_t channels = 128) {
    const std::int64_t reference_tokens = 3 * 4 * 5, latent_tokens = 3 * 8 * 10;
    const ltx2::AdainGrid grid{3, 8, 10};
    const std::vector<_Float16> reference =
        latent_values(reference_tokens, channels, 0.2, 1.1, seed);
    const std::vector<_Float16> latent =
        latent_values(latent_tokens, channels, -0.4, 0.6, seed + 1);
    Buffer latent_buffer = test::upload(gpu, latent, "adain test latent");
    Buffer reference_buffer = test::upload(gpu, reference, "adain test reference");
    const TensorView latent_view =
        runtime::view(latent_buffer, DType::f16, {latent_tokens, channels});
    const TensorView reference_view =
        runtime::view(reference_buffer, DType::f16, {reference_tokens, channels});
    const ltx2::LatentAdainReport report =
        parts.spread || parts.region != 0.0f
            ? adain.restyle(latent_view, reference_view, adain.measure(latent_view, reference_view),
                            parts, &grid)
            : adain.restyle(latent_view, reference_view, parts.level);

    const Restyled exact = exact_restyle(latent, reference, channels, parts, grid);
    const auto out = latent_buffer.bytes().values<_Float16>();
    double worst = 0.0;
    std::size_t worst_index = 0;
    for (std::size_t i = 0; i < latent.size(); ++i) {
        const double value = static_cast<double>(out[i]);
        const double excess =
            std::fabs(value - exact.values[i]) /
            (1.125 * test::fp16_half_spacing(exact.values[i]) + exact.allowance[i]);
        if (!(excess <= worst)) {
            worst = excess;
            worst_index = i;
        }
    }
    const std::string name =
        "factor " + std::to_string(parts.level) +
        (parts.spread ? ", spread " + std::to_string(*parts.spread) : std::string()) +
        (parts.region != 0.0f ? ", region " + std::to_string(parts.region) + " in " +
                                    std::to_string(parts.window) + "-token windows"
                              : std::string()) +
        ", " + std::to_string(channels) + " channels";
    KINOMTL_EXPECT(worst <= 1.0, name + ": value " + std::to_string(worst_index) + " is " +
                                     std::to_string(static_cast<double>(out[worst_index])) +
                                     " against " + std::to_string(exact.values[worst_index]) +
                                     ", " + std::to_string(worst) + " times the bound");
    const Exact own = exact_statistics(latent, channels);
    const Exact ref = exact_statistics(reference, channels);
    double largest = 0.0, sum = 0.0, smallest_scale = 1e300, largest_scale = 0.0;
    std::int64_t largest_channel = 0;
    bool means = report.latent_means.size() == static_cast<std::size_t>(channels) &&
                 report.reference_means.size() == static_cast<std::size_t>(channels);
    for (std::int64_t k = 0; k < channels; ++k) {
        const auto j = static_cast<std::size_t>(k);
        const double shift = std::fabs(ref.mean[j] - own.mean[j]);
        if (shift > largest) {
            largest = shift;
            largest_channel = k;
        }
        sum += shift;
        smallest_scale = std::min(smallest_scale, ref.std[j] / own.std[j]);
        largest_scale = std::max(largest_scale, ref.std[j] / own.std[j]);
        means = means &&
                std::fabs(report.latent_means[j] - own.mean[j]) <= kMeanBound * own.mean_abs[j] &&
                std::fabs(report.reference_means[j] - ref.mean[j]) <= kMeanBound * ref.mean_abs[j];
    }
    const auto near = [](double a, double b) { return std::fabs(a - b) <= 1e-5 * (1.0 + b); };
    KINOMTL_EXPECT(report.reference_tokens == reference_tokens &&
                       report.latent_tokens == latent_tokens && report.channels == channels &&
                       report.factor == parts.level &&
                       report.largest_mean_shift_channel == largest_channel &&
                       near(report.largest_mean_shift, largest) &&
                       near(report.mean_mean_shift, sum / static_cast<double>(channels)) &&
                       near(report.smallest_scale, smallest_scale) &&
                       near(report.largest_scale, largest_scale) && means,
                   name +
                       ": the report gives both sides' tokens, the factor, the shifts and scales "
                       "the statistics ask for, and both sides' channel means");
}

// Each channel's mean alone, of F16 values through LatentAdain and of F32 values through the
// kernels, from one token up, within the statistics' bound.
void check_means(runtime::Gpu& gpu, const ltx2::AdainKernels& kernels, ltx2::LatentAdain& adain) {
    for (const std::int64_t tokens : {std::int64_t{1}, std::int64_t{777}}) {
        const std::vector<_Float16> values = latent_values(tokens, 128, 0.7, 1.2, 90 + tokens);
        Buffer buffer = test::upload(gpu, values, "adain means latent");
        const std::vector<double> got =
            adain.channel_means(runtime::view(buffer, DType::f16, {tokens, 128}));
        std::vector<double> exact(128, 0.0), magnitude(128, 0.0);
        for (std::size_t i = 0; i < values.size(); ++i) {
            exact[i % 128] += static_cast<double>(values[i]) / static_cast<double>(tokens);
            magnitude[i % 128] +=
                std::fabs(static_cast<double>(values[i])) / static_cast<double>(tokens);
        }
        bool within = got.size() == 128;
        for (std::size_t k = 0; within && k < 128; ++k) {
            within = std::fabs(got[k] - exact[k]) <= kMeanBound * magnitude[k];
        }
        KINOMTL_EXPECT(within, "the F16 channel means of " + std::to_string(tokens) +
                                   " tokens, within the bound");
    }
    constexpr std::int64_t kTokens = 1500, kChannels = 32;
    std::vector<float> values(static_cast<std::size_t>(kTokens * kChannels));
    std::uint64_t state = 95;
    for (float& value : values) {
        value = static_cast<float>(2.0 + 1.5 * uniform(state));
    }
    Buffer buffer = test::upload(gpu, values, "adain means f32");
    const std::int64_t rows = ltx2::adain_partial_rows(kTokens, kChannels);
    Buffer partials = test::shared(gpu, static_cast<std::size_t>(rows * kChannels) * 4, "partials");
    Buffer statistics = test::nan_buffer(gpu, static_cast<std::size_t>(kChannels) * 4, "means");
    const std::vector<std::uint32_t> before = test::snapshot<std::uint32_t>(statistics);
    runtime::CommandBuffer commands = gpu.begin("adain test: f32 means");
    ltx2::encode_channel_means(kernels, commands,
                               runtime::view(buffer, DType::f32, {kTokens, kChannels}),
                               runtime::view(partials, DType::f32, {rows, kChannels}),
                               runtime::view(statistics, DType::f32, {2, kChannels}));
    gpu.wait(gpu.commit(commands));
    const std::vector<float> got = test::snapshot<float>(statistics);
    const std::vector<std::uint32_t> after = test::snapshot<std::uint32_t>(statistics);
    bool within = true, untouched = true;
    for (std::int64_t k = 0; k < kChannels; ++k) {
        double exact = 0.0, magnitude = 0.0;
        for (std::int64_t t = 0; t < kTokens; ++t) {
            const double value =
                static_cast<double>(values[static_cast<std::size_t>(t * kChannels + k)]);
            exact += value / static_cast<double>(kTokens);
            magnitude += std::fabs(value) / static_cast<double>(kTokens);
        }
        within =
            within && std::fabs(static_cast<double>(got[static_cast<std::size_t>(kChannels + k)]) -
                                exact) <= kMeanBound * magnitude;
        untouched =
            untouched && after[static_cast<std::size_t>(k)] == before[static_cast<std::size_t>(k)];
    }
    KINOMTL_EXPECT(within && untouched,
                   "the F32 channel means in row 1, within the bound, row 0 left as it was");
}

void check_refusals(runtime::Gpu& gpu, ltx2::LatentAdain& adain) {
    Buffer storage = test::shared(gpu, 4096, "adain refusal storage");
    const TensorView good = runtime::view(storage, DType::f16, {8, 128});
    const auto restyle = [&](const TensorView& latent, const TensorView& reference,
                             float factor = 1.0f) {
        return [&adain, latent, reference, factor] { adain.restyle(latent, reference, factor); };
    };
    test::expect_refused(restyle(runtime::view(storage, DType::f32, {8, 128}), good),
                         "an F32 latent", "the latent must be dense F16");
    test::expect_refused(restyle(good, runtime::view(storage, DType::bf16, {8, 128})),
                         "a BF16 reference", "the reference must be dense F16");
    test::expect_refused(restyle(runtime::view(storage, DType::f16, {2, 4, 128}), good),
                         "a rank-3 latent", "the latent must be dense F16 [tokens, channels]");
    test::expect_refused(restyle(good, runtime::view(storage, DType::f16, {16, 64})),
                         "a reference of other channels",
                         "the latent has 128 channels and the reference 64");
    test::expect_refused(restyle(runtime::view(storage, DType::f16, {1, 128}), good),
                         "a latent of one token", "the latent has 1 tokens");
    test::expect_refused(restyle(good, runtime::view(storage, DType::f16, {1, 128})),
                         "a reference of one token", "the reference has 1 tokens");
    test::expect_refused(restyle(runtime::view(storage, DType::f16, {8, 12}),
                                 runtime::view(storage, DType::f16, {8, 12})),
                         "12 channels, whose quarter is not a power of two", "12 channels");
    test::expect_refused(restyle(runtime::view(storage, DType::f16, {8, 128}, 2), good),
                         "a latent off 8-byte alignment", "8-byte aligned");
    test::expect_refused(restyle(good, good, 4.5f), "a factor above 4",
                         "the factor must be 0 to 4");
    test::expect_refused(restyle(good, good, std::numeric_limits<float>::quiet_NaN()),
                         "a NaN factor", "the factor must be 0 to 4");
    // Parts outside their ranges, on latents of 1 frame of 2 x 4 tokens and of 1 x 2 that measure.
    Buffer latent = test::upload(gpu, latent_values(8, 128, 0.0, 1.0, 60), "adain parts latent");
    Buffer reference =
        test::upload(gpu, latent_values(2, 128, 0.0, 1.0, 61), "adain parts reference");
    const TensorView latent_view = runtime::view(latent, DType::f16, {8, 128});
    const TensorView reference_view = runtime::view(reference, DType::f16, {2, 128});
    const ltx2::LatentAdain::Measured measured = adain.measure(latent_view, reference_view);
    const auto parts = [&](const ltx2::AdainParts& p, const ltx2::AdainGrid* grid) {
        return [&adain, &measured, latent_view, reference_view, p, grid] {
            adain.restyle(latent_view, reference_view, measured, p, grid);
        };
    };
    test::expect_refused(parts({.level = 1.0f, .spread = 5.0f}, nullptr), "a spread above 4",
                         "the spread's factor must be 0 to 4");
    test::expect_refused(parts({.level = 1.0f, .region = 1.0f}, nullptr),
                         "region levels without a grid",
                         "the region levels need the latents' grid");
    const ltx2::AdainGrid odd{1, 2, 4};
    test::expect_refused(parts({.level = 1.0f, .region = 1.0f, .window = 4}, &odd),
                         "an even window", "an odd number of tokens from 3 to 15");
    const ltx2::AdainGrid wrong{1, 2, 6};
    test::expect_refused(parts({.level = 1.0f, .region = 1.0f}, &wrong),
                         "a grid the latent is not on", "is not 1 frames of 2 x 6 tokens");
    test::expect_refused(
        [&] { adain.restyle(latent_view, latent_view, measured, {.level = 1.0f}); },
        "statistics measured for other latents", "the statistics were measured for 8 and 2");
}

// A channel the restyle cannot divide by, and statistics that are not finite: refused, naming the
// side and the channel, with the latent's bits as they were.
void check_degenerate(runtime::Gpu& gpu, ltx2::LatentAdain& adain) {
    constexpr std::int64_t kTokens = 40, kChannels = 128;
    const std::vector<_Float16> reference = latent_values(kTokens, kChannels, 0.0, 1.0, 70);
    const auto attempt = [&](std::vector<_Float16> latent, std::vector<_Float16> ref,
                             const std::string& what, const std::string& saying) {
        Buffer latent_buffer = test::upload(gpu, latent, "adain degenerate latent");
        Buffer reference_buffer = test::upload(gpu, ref, "adain degenerate reference");
        test::expect_refused(
            [&] {
                adain.restyle(runtime::view(latent_buffer, DType::f16, {kTokens, kChannels}),
                              runtime::view(reference_buffer, DType::f16, {kTokens, kChannels}));
            },
            what, saying);
        const auto after = latent_buffer.bytes().values<std::uint16_t>();
        bool same = true;
        for (std::size_t i = 0; i < latent.size(); ++i) {
            same = same && after[i] == std::bit_cast<std::uint16_t>(latent[i]);
        }
        KINOMTL_EXPECT(same, what + ": the latent is left as it was");
    };
    std::vector<_Float16> flat = latent_values(kTokens, kChannels, 0.0, 1.0, 71);
    for (std::int64_t t = 0; t < kTokens; ++t) {
        flat[static_cast<std::size_t>(t * kChannels + 5)] = static_cast<_Float16>(0.75f);
    }
    attempt(flat, reference, "a latent channel of one value",
            "the latent's channel 5 has a standard deviation of zero");
    // The means alone, which a reading takes, measure that channel, and a reference of one token.
    {
        Buffer latent_buffer = test::upload(gpu, flat, "adain flat means latent");
        const std::vector<_Float16> one = latent_values(1, kChannels, 0.0, 1.0, 75);
        Buffer reference_buffer = test::upload(gpu, one, "adain one-token reference");
        const ltx2::LatentAdainReport means =
            adain.measure_means(runtime::view(latent_buffer, DType::f16, {kTokens, kChannels}),
                                runtime::view(reference_buffer, DType::f16, {1, kChannels}));
        bool exact = means.reference_tokens == 1 && means.latent_means[5] == 0.75;
        for (std::size_t k = 0; k < static_cast<std::size_t>(kChannels); ++k) {
            exact = exact && means.reference_means[k] == static_cast<double>(one[k]);
        }
        const double shift = std::fabs(static_cast<double>(one[5]) - 0.75);
        KINOMTL_EXPECT(exact && means.largest_mean_shift >= shift,
                       "the means alone take a flat channel and a one-token reference");
    }
    std::vector<_Float16> broken = latent_values(kTokens, kChannels, 0.0, 1.0, 72);
    broken[static_cast<std::size_t>(17 * kChannels + 3)] = test::fp16_nan();
    attempt(broken, reference, "a NaN in the latent", "the latent's channel 3 has a statistic");
    std::vector<_Float16> infinite = reference;
    infinite[static_cast<std::size_t>(30 * kChannels + 9)] =
        static_cast<_Float16>(std::numeric_limits<float>::infinity());
    attempt(latent_values(kTokens, kChannels, 0.0, 1.0, 73), infinite,
            "an infinity in the reference", "the reference's channel 9 has a statistic");
    // A flat reference channel is a valid style: that channel restyles to its one value.
    std::vector<_Float16> flat_reference = reference;
    for (std::int64_t t = 0; t < kTokens; ++t) {
        flat_reference[static_cast<std::size_t>(t * kChannels + 7)] = static_cast<_Float16>(-2.0f);
    }
    Buffer latent_buffer =
        test::upload(gpu, latent_values(kTokens, kChannels, 0.0, 1.0, 74), "adain flat style");
    Buffer reference_buffer = test::upload(gpu, flat_reference, "adain flat reference");
    const ltx2::LatentAdainReport report =
        adain.restyle(runtime::view(latent_buffer, DType::f16, {kTokens, kChannels}),
                      runtime::view(reference_buffer, DType::f16, {kTokens, kChannels}));
    const auto out = latent_buffer.bytes().values<_Float16>();
    bool flat_out = report.smallest_scale == 0.0;
    for (std::int64_t t = 0; t < kTokens; ++t) {
        flat_out = flat_out && out[static_cast<std::size_t>(t * kChannels + 7)] == -2.0f;
    }
    KINOMTL_EXPECT(flat_out, "a reference channel of one value restyles the latent's to it");
}

// The early batch's jobs, then a first restyle that builds nothing.
void check_builds_ahead(runtime::Gpu& gpu) {
    const std::uint64_t before = runtime::pipeline_builds("ltx2_adain");
    runtime::run_concurrently(ltx2::LatentAdain::pipeline_builds(gpu));
    KINOMTL_EXPECT(runtime::pipeline_builds("ltx2_adain") - before == 10,
                   "the early batch's jobs build the family's ten pipelines");
    ltx2::LatentAdain adain(gpu);
    const std::vector<_Float16> values = latent_values(64, 128, 0.0, 1.0, 80);
    Buffer latent = test::upload(gpu, values, "adain build latent");
    Buffer reference = test::upload(gpu, values, "adain build reference");
    const std::uint64_t built = runtime::pipeline_builds();
    adain.restyle(runtime::view(latent, DType::f16, {64, 128}),
                  runtime::view(reference, DType::f16, {64, 128}), 0.5f);
    KINOMTL_EXPECT(runtime::pipeline_builds() == built,
                   "a first restyle builds no pipeline, " +
                       std::to_string(runtime::pipeline_builds() - built) + " built");
}

}  // namespace

int main() {
    return test::run("latent_adain", [] {
        runtime::Gpu gpu;
        check_builds_ahead(gpu);
        const ltx2::AdainKernels kernels(gpu);
        const StatisticsCase cases[] = {
            {"two tokens, the unbiased divisor 1", 2, 128, 0.0, 1.0},
            {"one frame of 5 x 7 tokens", 35, 128, 0.3, 0.8},
            {"three frames of 10 x 18 tokens", 540, 128, -0.2, 1.3},
            {"2 x 20 x 36 tokens, not whole chunks", 1440, 128, 0.0, 1.0},
            {"32 channels, 32 lanes", 1500, 32, 0.1, 0.9},
            {"1024 channels, one lane", 77, 1024, 0.0, 1.0},
            {"far from zero, small spread", 3001, 128, 8.0, 0.02},
            {"2^18 tokens", std::int64_t{1} << 18, 128, 3.0, 0.5},
        };
        std::uint64_t seed = 10;
        for (const StatisticsCase& s : cases) {
            check_statistics(gpu, kernels, s, seed);
            seed += 10;
        }
        ltx2::LatentAdain adain(gpu);
        check_means(gpu, kernels, adain);
        check_restyle(gpu, adain, {.level = 1.0f}, 200);
        check_restyle(gpu, adain, {.level = 0.3f}, 210);
        check_restyle(gpu, adain, {.level = 0.75f}, 220);
        check_restyle(gpu, adain, {.level = 3.0f}, 230);
        check_restyle(gpu, adain, {.level = 3.0f, .spread = 1.0f}, 240);
        check_restyle(gpu, adain, {.level = 0.0f, .spread = 2.0f}, 250);
        check_restyle(gpu, adain, {.level = 2.0f, .spread = 0.0f}, 260);
        check_restyle(gpu, adain, {.level = 2.0f, .region = 2.0f, .window = 5}, 270);
        check_restyle(gpu, adain, {.level = 1.0f, .spread = 0.5f, .region = 4.0f, .window = 3}, 280,
                      32);
        check_restyle(gpu, adain, {.level = 0.0f, .region = 1.0f, .window = 15}, 290);
        check_refusals(gpu, adain);
        check_degenerate(gpu, adain);
    });
}
