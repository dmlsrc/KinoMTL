// Anchored AdaIN (kinomtl/ltx2/adain.hpp) on the GPU against CPU loops in double: its kernels
// (kernels/adain.hpp), its factor map and restyle (latent_adain.hpp) and its stage
// (adain_stage.hpp).
//
// The texture estimate of a stage-1 latent of 3 frames of 5 x 7 tokens at 128 channels, its values
// reaching past the square's cap, with coefficients that put logits below the clamp, within it and
// above it, each energy within what the FP32 box mean, products and sums and the precise
// exponential allow; and of frames of one token, whose box is the token itself. The upsampling at
// 2x each side, each value OpenCV's INTER_LINEAR weights, 0.75 and 0.25 toward the neighbor on its
// side with the indices held to the frame, within a few FP32 roundings, the corners the source's
// own. The support and the gate from upsampled energies on 4 frames of 6 x 8, within 128 FP32
// roundings of the exact ones: the ramps, the box's held edges and the persistence over both
// neighboring frames in bounds; on one frame, the gate is the support itself; the map's indicators,
// above 0 and full, and its factor, fma(gate, rise, background), bit for bit; and a chunk's map of
// some of the frames, its support with the clip's frame on either side, the clip's map there bit
// for bit, where without them its first frame's gate opens. The restyle at each token's factor: a
// map of one factor gives the global restyle's bits at that factor, below and above the lerp's
// switch at 0.5 and with region levels; a varying map within the global restyle's bound of the
// exact restyle, in place and into another buffer, which leaves the latent as it was.
//
// The stage, on latents whose gauge reading is their channel 0 mean: a gate of 0 everywhere
// restyles as the background's factor does, bit for bit, whether a warning level is there to
// forecast against or not; auto held at its floor falls back to auto's restyle bit for bit, with a
// notice, and with the fallback off applies the map; a map whose start forecasts a final past the
// warning level falls back to auto's restyle bit for bit, recording its start and forecast, and
// with no warning level, or with the fallback off, applies it; a background just below the
// texture's factor (a map) and just above it (one uniform factor) both forecast past the level and
// fall back to auto's restyle bit for bit, and factor 3 with the fallback off applies, saying so; a
// stage-1 latent that reads no higher than the upscaled one restyles at the background's factor; a
// map's recorded start is its restyled latent's reading, a uniform start's the statistics' (the
// restyled latent's to its F16 rounding) with no map built, and a map's GPU time is recorded; and a
// chunk whose map reads the clip's frame before it, on a gauge that reads channel 1, has the clip's
// gate on its first frame. The request's refusals, and the guard's advice by what the restyle
// applied.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "engine/models/ltx2/adain_stage.hpp"
#include "engine/models/ltx2/kernels/adain.hpp"
#include "engine/models/ltx2/latent_adain.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/adain.hpp"
#include "kinomtl/ltx2/report.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/fp16_tolerance.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using runtime::Buffer;
using runtime::DType;
using runtime::TensorView;

constexpr std::int64_t kChannels = 128;

// FP32's unit roundoff, and the statistics' bounds the latent AdaIN header states.
const double kUnit = std::ldexp(1.0, -24);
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
// with its own spread.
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

// The shipped estimate's form and gate with random coefficients of size `scale` and `bias`.
ltx2::AdainTexture random_texture(double scale, float bias, std::uint64_t seed) {
    ltx2::AdainTexture texture;
    std::uint64_t state = seed;
    texture.coefficients.resize(3 * kChannels);
    for (float& coefficient : texture.coefficients) {
        coefficient = static_cast<float>(scale * uniform(state));
    }
    texture.bias = bias;
    return texture;
}

// A token's (frame, row, column) on frames of `height` x `width`.
struct At {
    std::int64_t frame, row, column;
};
At at_of(std::int64_t token, std::int64_t height, std::int64_t width) {
    const std::int64_t frame_tokens = height * width;
    return {token / frame_tokens, (token % frame_tokens) / width, token % width};
}

std::size_t index_of(std::int64_t frame, std::int64_t row, std::int64_t column, std::int64_t height,
                     std::int64_t width) {
    return static_cast<std::size_t>((frame * height + row) * width + column);
}

// smoothstep from `low` to `high` in double.
double ramp(double x, double low, double high) {
    const double v = std::clamp((x - low) / (high - low), 0.0, 1.0);
    return v * v * (3.0 - 2.0 * v);
}

// The exact energy of each token of `latent` on frames of `height` x `width`, and the bound its
// FP32 arithmetic keeps within: the box's sum of F16 values in order and its division, at most
// taps + 1 roundings of the window's magnitude, and the distance's rounding, through the third
// coefficients; each lane's 12 products added by dot() and its two sums, the SIMD group's five
// levels and the bias, at most 12 roundings of the terms' magnitude; and the precise exponential
// within 16 roundings of itself, and the floor's subtraction.
struct Energies {
    std::vector<double> value;
    std::vector<double> bound;
};
Energies exact_energy(const std::vector<_Float16>& latent, std::int64_t height, std::int64_t width,
                      const ltx2::AdainTexture& t) {
    const std::int64_t tokens = static_cast<std::int64_t>(latent.size()) / kChannels;
    const std::int64_t radius = t.box_window / 2;
    const double taps = static_cast<double>((2 * radius + 1) * (2 * radius + 1));
    Energies out{std::vector<double>(static_cast<std::size_t>(tokens)),
                 std::vector<double>(static_cast<std::size_t>(tokens))};
    for (std::int64_t token = 0; token < tokens; ++token) {
        const At a = at_of(token, height, width);
        double logit = t.bias, magnitude = std::fabs(t.bias), distance_error = 0.0;
        for (std::int64_t k = 0; k < kChannels; ++k) {
            double sum = 0.0, window = 0.0;
            for (std::int64_t dy = -radius; dy <= radius; ++dy) {
                const std::int64_t row = std::clamp(a.row + dy, std::int64_t{0}, height - 1);
                for (std::int64_t dx = -radius; dx <= radius; ++dx) {
                    const std::int64_t column =
                        std::clamp(a.column + dx, std::int64_t{0}, width - 1);
                    const double v = static_cast<double>(
                        latent[index_of(a.frame, row, column, height, width) * kChannels +
                               static_cast<std::size_t>(k)]);
                    sum += v;
                    window += std::fabs(v);
                }
            }
            const double x =
                static_cast<double>(latent[static_cast<std::size_t>(token * kChannels + k)]);
            const std::array<double, 3> features = {
                x,
                static_cast<double>(t.square_scale) *
                    std::min(x * x, static_cast<double>(t.square_cap)),
                std::fabs(x - sum / taps)};
            for (std::size_t f = 0; f < 3; ++f) {
                const double c = t.coefficients[f * kChannels + static_cast<std::size_t>(k)];
                logit += c * features[f];
                magnitude += std::fabs(c * features[f]);
            }
            distance_error +=
                std::fabs(t.coefficients[2 * kChannels + static_cast<std::size_t>(k)]) *
                ((taps + 1.0) * kUnit * window / taps + kUnit * features[2]);
        }
        const double clamped =
            std::clamp(logit, static_cast<double>(t.logit_low), static_cast<double>(t.logit_high));
        const double e = std::exp(clamped);
        const auto i = static_cast<std::size_t>(token);
        out.value[i] = std::clamp(e - static_cast<double>(t.floor), 0.0, 1.0);
        out.bound[i] =
            e * (1.01 * (12.0 * kUnit * magnitude + distance_error) + 16.0 * kUnit) + 2.0 * kUnit;
    }
    return out;
}

// The GPU's energies of `latent` on `frames` of `height` x `width`.
std::vector<float> gpu_energy(runtime::Gpu& gpu, const ltx2::AdainKernels& kernels,
                              const std::vector<_Float16>& latent, std::int64_t frames,
                              std::int64_t height, std::int64_t width,
                              const ltx2::AdainTexture& texture) {
    const std::int64_t tokens = frames * height * width;
    Buffer input = test::upload(gpu, latent, "anchored test stage-1 latent");
    Buffer energy = test::upload(gpu,
                                 std::vector<float>(static_cast<std::size_t>(tokens),
                                                    std::numeric_limits<float>::quiet_NaN()),
                                 "anchored test energy");
    runtime::CommandBuffer commands = gpu.begin("anchored test: energy");
    ltx2::encode_texture_energy(
        kernels, commands, runtime::view(input, DType::f16, {tokens, kChannels}), frames, height,
        width, texture, runtime::view(energy, DType::f32, {tokens}));
    gpu.wait(gpu.commit(commands));
    return test::snapshot<float>(energy);
}

void check_energy(runtime::Gpu& gpu, const ltx2::AdainKernels& kernels) {
    struct Case {
        const char* name;
        std::int64_t frames, height, width;
        double scale;
        float bias;
    };
    const Case cases[] = {{"3 frames of 5 x 7, logits across the clamp", 3, 5, 7, 0.25, -4.0f},
                          {"2 frames of one token, the box the token itself", 2, 1, 1, 0.1, -2.0f}};
    std::uint64_t seed = 300;
    for (const Case& c : cases) {
        const std::int64_t tokens = c.frames * c.height * c.width;
        const std::vector<_Float16> latent = latent_values(tokens, kChannels, 0.0, 2.5, seed);
        const ltx2::AdainTexture texture = random_texture(c.scale, c.bias, seed + 1);
        const Energies exact = exact_energy(latent, c.height, c.width, texture);
        const std::vector<float> got =
            gpu_energy(gpu, kernels, latent, c.frames, c.height, c.width, texture);
        double worst = 0.0;
        std::size_t worst_token = 0;
        int floor = 0, inside = 0, top = 0;
        // The buffer holds at least 16 bytes, so its copy may run past the tokens.
        for (std::size_t i = 0; i < exact.value.size(); ++i) {
            const double excess = std::fabs(got[i] - exact.value[i]) / exact.bound[i];
            if (!(excess <= worst)) {
                worst = excess;
                worst_token = i;
            }
            floor += exact.value[i] == 0.0;
            top += exact.value[i] >= 1.0 - static_cast<double>(texture.floor) - 1e-12;
            inside += exact.value[i] > 0.0 && exact.value[i] < 0.99;
        }
        KINOMTL_EXPECT(worst <= 1.0, std::string(c.name) + ": token " +
                                         std::to_string(worst_token) + "'s energy is " +
                                         std::to_string(got[worst_token]) + " against " +
                                         std::to_string(exact.value[worst_token]) + ", " +
                                         std::to_string(worst) + " times the bound");
        if (c.frames == 3) {
            KINOMTL_EXPECT(floor > 0 && inside > 0 && top > 0,
                           "the energies reach the floor, the clamp's top and between: " +
                               std::to_string(floor) + ", " + std::to_string(top) + ", " +
                               std::to_string(inside));
        }
        seed += 10;
    }
}

// OpenCV's INTER_LINEAR at 2x of `energy` on frames of `height` x `width`, the upscaled grid's.
double exact_upsample(const std::vector<float>& energy, std::int64_t frame, std::int64_t row,
                      std::int64_t column, std::int64_t height, std::int64_t width) {
    const std::int64_t h = height / 2, w = width / 2;
    const std::int64_t y = row / 2, x = column / 2;
    const std::int64_t ny = std::clamp(y + (row % 2 == 1 ? 1 : -1), std::int64_t{0}, h - 1);
    const std::int64_t nx = std::clamp(x + (column % 2 == 1 ? 1 : -1), std::int64_t{0}, w - 1);
    const auto e = [&](std::int64_t r, std::int64_t c) {
        return static_cast<double>(energy[index_of(frame, r, c, h, w)]);
    };
    const auto along = [&](std::int64_t r) { return 0.75 * e(r, x) + 0.25 * e(r, nx); };
    return 0.75 * along(y) + 0.25 * along(ny);
}

void check_upsample(runtime::Gpu& gpu, const ltx2::AdainKernels& kernels) {
    constexpr std::int64_t kFrames = 2, kHeight = 6, kWidth = 8;
    constexpr std::int64_t kTokens = kFrames * kHeight * kWidth;
    std::vector<float> energy(static_cast<std::size_t>(kTokens / 4));
    std::uint64_t state = 400;
    for (float& value : energy) {
        value = static_cast<float>(0.5 + 0.5 * uniform(state));
    }
    Buffer source = test::upload(gpu, energy, "anchored test energy");
    Buffer upsampled = test::upload(
        gpu, std::vector<float>(kTokens, std::numeric_limits<float>::quiet_NaN()), "upsampled");
    runtime::CommandBuffer commands = gpu.begin("anchored test: upsample");
    ltx2::encode_texture_upsample(kernels, commands,
                                  runtime::view(source, DType::f32, {kTokens / 4}), kFrames,
                                  kHeight, kWidth, runtime::view(upsampled, DType::f32, {kTokens}));
    gpu.wait(gpu.commit(commands));
    const std::vector<float> got = test::snapshot<float>(upsampled);
    bool within = true, corners = true;
    for (std::int64_t token = 0; token < kTokens; ++token) {
        const At a = at_of(token, kHeight, kWidth);
        const double exact = exact_upsample(energy, a.frame, a.row, a.column, kHeight, kWidth);
        within = within && std::fabs(got[static_cast<std::size_t>(token)] - exact) <= 6.0 * kUnit;
        const bool corner =
            (a.row == 0 || a.row == kHeight - 1) && (a.column == 0 || a.column == kWidth - 1);
        if (corner) {
            const std::int64_t y = a.row / 2, x = a.column / 2;
            corners = corners && got[static_cast<std::size_t>(token)] ==
                                     energy[index_of(a.frame, y, x, kHeight / 2, kWidth / 2)];
        }
    }
    KINOMTL_EXPECT(within, "the upsampling is OpenCV's 2x bilinear within 6 FP32 roundings");
    KINOMTL_EXPECT(corners, "each frame's corners hold the source's corner values exactly");
}

// The exact support and gate of upsampled energies on `frames` of `height` x `width`.
struct Gates {
    std::vector<double> support, gate;
};
Gates exact_gate(const std::vector<float>& energy, std::int64_t frames, std::int64_t height,
                 std::int64_t width, const ltx2::AdainTexture& t) {
    const std::size_t count = energy.size();
    Gates out{std::vector<double>(count), std::vector<double>(count)};
    const auto q = [&](std::size_t i) {
        return ramp(static_cast<double>(t.luma_scale) * static_cast<double>(energy[i]), t.ramp_low,
                    t.ramp_high);
    };
    const std::int64_t support_radius = t.support_window / 2;
    const std::int64_t persistence_radius = t.persistence_window / 2;
    for (std::size_t i = 0; i < count; ++i) {
        const At a = at_of(static_cast<std::int64_t>(i), height, width);
        double sum = 0.0, taps = 0.0;
        for (std::int64_t dy = -support_radius; dy <= support_radius; ++dy) {
            for (std::int64_t dx = -support_radius; dx <= support_radius; ++dx) {
                sum += q(index_of(a.frame, std::clamp(a.row + dy, std::int64_t{0}, height - 1),
                                  std::clamp(a.column + dx, std::int64_t{0}, width - 1), height,
                                  width));
                taps += 1.0;
            }
        }
        out.support[i] = q(i) * ramp(sum / taps, t.support_low, t.support_high);
    }
    for (std::size_t i = 0; i < count; ++i) {
        const At a = at_of(static_cast<std::int64_t>(i), height, width);
        double gate = out.support[i];
        for (const std::int64_t other : {a.frame - 1, a.frame + 1}) {
            if (other < 0 || other >= frames) {
                continue;
            }
            double largest = 0.0;
            for (std::int64_t dy = -persistence_radius; dy <= persistence_radius; ++dy) {
                for (std::int64_t dx = -persistence_radius; dx <= persistence_radius; ++dx) {
                    const std::int64_t row = a.row + dy, column = a.column + dx;
                    if (row >= 0 && row < height && column >= 0 && column < width) {
                        largest = std::max(
                            largest, out.support[index_of(other, row, column, height, width)]);
                    }
                }
            }
            gate = std::min(gate, largest);
        }
        out.gate[i] = gate;
    }
    return out;
}

void check_gate(runtime::Gpu& gpu, const ltx2::AdainKernels& kernels) {
    const ltx2::AdainTexture texture = random_texture(0.1, 0.0f, 500);
    const float background = 1.25f, factor = 2.5f;
    for (const std::int64_t frames : {std::int64_t{4}, std::int64_t{1}}) {
        constexpr std::int64_t kHeight = 6, kWidth = 8;
        const std::int64_t tokens = frames * kHeight * kWidth;
        // Energies whose luma spans the ramp and past it, a quarter of them none, and none in the
        // first frame's top left 4 x 4, which shuts the gate on the second frame's corner.
        std::vector<float> energy(static_cast<std::size_t>(tokens));
        std::uint64_t state = 510 + static_cast<std::uint64_t>(frames);
        for (std::size_t i = 0; i < energy.size(); ++i) {
            const double u = uniform(state);
            const At a = at_of(static_cast<std::int64_t>(i), kHeight, kWidth);
            const bool shut = frames > 1 && a.frame == 0 && a.row < 4 && a.column < 4;
            energy[i] = u < -0.5 || shut ? 0.0f : static_cast<float>((12.0 + 12.0 * u) / 255.0);
        }
        Buffer upsampled = test::upload(gpu, energy, "anchored test upsampled");
        Buffer support = test::upload(gpu, std::vector<float>(static_cast<std::size_t>(tokens)),
                                      "anchored test support");
        Buffer map = test::upload(gpu,
                                  std::vector<float>(static_cast<std::size_t>(4 * tokens),
                                                     std::numeric_limits<float>::quiet_NaN()),
                                  "anchored test map");
        runtime::CommandBuffer commands = gpu.begin("anchored test: support and map");
        ltx2::encode_texture_support(
            kernels, commands, runtime::view(upsampled, DType::f32, {tokens}), frames, kHeight,
            kWidth, texture, runtime::view(support, DType::f32, {tokens}));
        ltx2::encode_texture_map(kernels, commands, runtime::view(support, DType::f32, {tokens}),
                                 frames, kHeight, kWidth, texture.persistence_window, background,
                                 factor, runtime::view(map, DType::f32, {tokens, 4}));
        gpu.wait(gpu.commit(commands));
        const std::vector<float> supports = test::snapshot<float>(support);
        const std::vector<float> rows = test::snapshot<float>(map);
        const Gates exact = exact_gate(energy, frames, kHeight, kWidth, texture);
        bool within = true, columns = true, kept = true;
        int open = 0, full = 0, shut = 0;
        for (std::size_t i = 0; i < static_cast<std::size_t>(tokens); ++i) {
            const float gate = rows[4 * i];
            within = within && std::fabs(supports[i] - exact.support[i]) <= 128.0 * kUnit &&
                     std::fabs(gate - exact.gate[i]) <= 128.0 * kUnit;
            columns =
                columns && rows[4 * i + 1] == (gate > 0.0f ? 1.0f : 0.0f) &&
                std::bit_cast<std::uint32_t>(rows[4 * i + 2]) ==
                    std::bit_cast<std::uint32_t>(std::fma(gate, factor - background, background)) &&
                rows[4 * i + 3] == (gate >= 1.0f ? 1.0f : 0.0f);
            kept = kept && (frames > 1 || gate == supports[i]);
            open += exact.gate[i] > 0.5;
            full += rows[4 * i + 3] == 1.0f;
            shut += exact.gate[i] == 0.0 && exact.support[i] > 0.0;
        }
        const std::string name = std::to_string(frames) + " frames: ";
        KINOMTL_EXPECT(within, name + "the support and the gate within 128 FP32 roundings");
        KINOMTL_EXPECT(columns && full > 0,
                       name +
                           "each row holds the gate, 1 where it is above 0, the factor "
                           "fma(gate, rise, background) bit for bit, and 1 where it is "
                           "1, some tokens full");
        KINOMTL_EXPECT(kept, name + "one frame's gate is its support");
        KINOMTL_EXPECT(open > 0 && (frames == 1 || shut > 0),
                       name +
                           "some tokens' gates open, and some supports shut by a neighboring "
                           "frame: " +
                           std::to_string(open) + ", " + std::to_string(shut));
        if (frames == 1) {
            continue;
        }
        // A map of some of the frames, as a chunk's, from the support with the clip's frame on
        // either side where the clip has one: the clip's map at those frames, bit for bit.
        // Without the frame before it, a chunk's first frame reads one neighbor fewer, and the
        // second frame's corner, which the first frame shuts, opens.
        const std::int64_t frame_tokens = kHeight * kWidth;
        const auto chunk_rows = [&](std::int64_t first, std::int64_t count,
                                    ltx2::MapContext context) {
            const std::int64_t support_frames = count + context.before + context.after;
            Buffer out =
                test::upload(gpu,
                             std::vector<float>(static_cast<std::size_t>(4 * count * frame_tokens),
                                                std::numeric_limits<float>::quiet_NaN()),
                             "anchored test chunk map");
            runtime::CommandBuffer chunk = gpu.begin("anchored test: a chunk's map");
            ltx2::encode_texture_map(
                kernels, chunk,
                runtime::view(support, DType::f32, {support_frames * frame_tokens},
                              static_cast<std::size_t>((first - context.before) * frame_tokens) *
                                  sizeof(float)),
                count, kHeight, kWidth, texture.persistence_window, background, factor,
                runtime::view(out, DType::f32, {count * frame_tokens, 4}), context);
            gpu.wait(gpu.commit(chunk));
            return test::snapshot<std::uint32_t>(out);
        };
        const std::vector<std::uint32_t> clip = test::snapshot<std::uint32_t>(map);
        const auto clip_rows = [&](std::int64_t first, std::int64_t count) {
            const auto begin = clip.begin() + 4 * first * frame_tokens;
            return std::vector<std::uint32_t>(begin, begin + 4 * count * frame_tokens);
        };
        KINOMTL_EXPECT(chunk_rows(0, 2, {.before = 0, .after = 1}) == clip_rows(0, 2) &&
                           chunk_rows(1, 2, {.before = 1, .after = 1}) == clip_rows(1, 2) &&
                           chunk_rows(1, 3, {.before = 1, .after = 0}) == clip_rows(1, 3) &&
                           chunk_rows(3, 1, {.before = 1, .after = 0}) == clip_rows(3, 1),
                       "a chunk's map, its support with the clip's frame on either side, is the "
                       "clip's map at its frames, bit for bit");
        KINOMTL_EXPECT(chunk_rows(1, 3, {}) != clip_rows(1, 3),
                       "without the frame before it, a chunk's first frame reads one neighbor "
                       "fewer, and its gate opens where the clip's is shut");
        test::expect_refused(
            [&] {
                runtime::CommandBuffer refused = gpu.begin("anchored test: refused context");
                ltx2::encode_texture_map(
                    kernels, refused, runtime::view(support, DType::f32, {tokens}), frames - 2,
                    kHeight, kWidth, texture.persistence_window, background, factor,
                    runtime::view(map, DType::f32, {tokens / 2, 4}), {.before = 2, .after = 0});
            },
            "a context of two frames", "0 or 1 frames before the map's and after them");
    }
}

// A latent and its stage-1 reference on 3 frames of 8 x 10, the reference 4 x 5, with their
// statistics.
struct Pair {
    std::vector<_Float16> latent, reference;
    ltx2::AdainGrid grid{3, 8, 10};
    std::int64_t tokens() const { return grid.frames * grid.height * grid.width; }
    std::int64_t reference_tokens() const { return tokens() / 4; }
};
Pair pair_of(std::uint64_t seed) {
    Pair p;
    p.reference = latent_values(p.reference_tokens(), kChannels, 0.2, 1.1, seed);
    p.latent = latent_values(p.tokens(), kChannels, -0.4, 0.6, seed + 1);
    return p;
}

// Each channel's exact mean and unbiased standard deviation of F16 values, with the mean of their
// magnitudes.
struct Exact {
    std::vector<double> mean, std, mean_abs;
};
Exact exact_statistics(const std::vector<_Float16>& values) {
    const auto c = static_cast<std::size_t>(kChannels);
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

// A factor map of `factors`, one per token, in the shape the kernels read.
ltx2::FactorMap map_of(runtime::Gpu& gpu, const std::vector<float>& factors) {
    std::vector<float> rows(4 * factors.size(), 0.0f);
    for (std::size_t i = 0; i < factors.size(); ++i) {
        rows[4 * i + 2] = factors[i];
    }
    ltx2::FactorMap map;
    map.map = test::upload(gpu, rows, "anchored test factors");
    map.tokens = static_cast<std::int64_t>(factors.size());
    return map;
}

std::vector<std::uint16_t> bits_of(const Buffer& buffer) {
    return test::snapshot<std::uint16_t>(buffer);
}

void check_restyle_map(runtime::Gpu& gpu, ltx2::LatentAdain& adain) {
    const Pair p = pair_of(600);
    const auto restyled = [&](const ltx2::AdainParts& parts, const ltx2::FactorMap* map,
                              Buffer* into = nullptr) {
        Buffer latent = test::upload(gpu, p.latent, "anchored test latent");
        Buffer reference = test::upload(gpu, p.reference, "anchored test reference");
        const TensorView latent_view = runtime::view(latent, DType::f16, {p.tokens(), kChannels});
        const TensorView reference_view =
            runtime::view(reference, DType::f16, {p.reference_tokens(), kChannels});
        const ltx2::LatentAdain::Measured measured = adain.measure(latent_view, reference_view);
        if (map == nullptr) {
            adain.restyle(latent_view, reference_view, measured, parts, &p.grid);
        } else if (into == nullptr) {
            adain.restyle(latent_view, reference_view, measured, parts, &p.grid, *map);
        } else {
            const TensorView output = runtime::view(*into, DType::f16, {p.tokens(), kChannels});
            adain.restyle(latent_view, reference_view, measured, parts, &p.grid, *map, &output);
        }
        return latent;
    };
    // A map of one factor gives the global restyle's bits, on both sides of the switch at 0.5 and
    // with region levels.
    for (const ltx2::AdainParts parts :
         {ltx2::AdainParts{.level = 0.3f}, ltx2::AdainParts{.level = 1.7f},
          ltx2::AdainParts{.level = 2.0f, .region = 2.0f, .window = 5}}) {
        const ltx2::FactorMap map =
            map_of(gpu, std::vector<float>(static_cast<std::size_t>(p.tokens()), parts.level));
        KINOMTL_EXPECT(bits_of(restyled(parts, &map)) == bits_of(restyled(parts, nullptr)),
                       "a map of factor " + std::to_string(parts.level) +
                           (parts.region != 0.0f ? " with region levels" : "") +
                           " gives the global restyle's bits");
    }
    // A varying map against the exact restyle, each token at its own factor.
    std::vector<float> factors(static_cast<std::size_t>(p.tokens()));
    std::uint64_t state = 610;
    for (float& factor : factors) {
        factor = static_cast<float>(2.0 + 2.0 * uniform(state));
    }
    const ltx2::FactorMap map = map_of(gpu, factors);
    const Buffer in_place = restyled({}, &map);
    Buffer elsewhere = test::nan_buffer(gpu, p.latent.size(), "anchored test elsewhere");
    const Buffer untouched = restyled({}, &map, &elsewhere);
    const Exact own = exact_statistics(p.latent);
    const Exact ref = exact_statistics(p.reference);
    const auto out = in_place.bytes().values<_Float16>();
    double worst = 0.0;
    for (std::size_t i = 0; i < p.latent.size(); ++i) {
        const std::size_t k = i % static_cast<std::size_t>(kChannels);
        const double f = factors[i / static_cast<std::size_t>(kChannels)];
        const double x = static_cast<double>(p.latent[i]);
        const double scale = ref.std[k] / own.std[k];
        const double styled = (x - own.mean[k]) * scale + ref.mean[k];
        const double exact = f < 0.5 ? x + f * (styled - x) : styled - (1.0 - f) * (styled - x);
        const double styled_error =
            scale * kMeanBound * own.mean_abs[k] +
            std::fabs(x - own.mean[k]) * scale * (2.0 * kStdBound + 3.0 * kUnit) +
            kMeanBound * ref.mean_abs[k] + 2.0 * kUnit * std::fabs(styled);
        const double allowance =
            styled_error * std::max({f, 1.0 - f, f - 1.0}) +
            4.0 * kUnit * (std::fabs(x) + std::fabs(styled) + std::fabs(exact));
        worst = std::max(worst, std::fabs(static_cast<double>(out[i]) - exact) /
                                    (1.125 * test::fp16_half_spacing(exact) + allowance));
    }
    KINOMTL_EXPECT(worst <= 1.0, "a varying map restyles each token at its own factor, " +
                                     std::to_string(worst) + " times the bound");
    std::vector<std::uint16_t> original(p.latent.size());
    for (std::size_t i = 0; i < p.latent.size(); ++i) {
        original[i] = std::bit_cast<std::uint16_t>(p.latent[i]);
    }
    KINOMTL_EXPECT(bits_of(elsewhere) == bits_of(in_place) && bits_of(untouched) == original,
                   "into another buffer, the same bits, the latent left as it was");
}

// A latent pair whose gauge reads `upscaled` and `stage1`: channel 0 shifted so that its mean is
// about each, the gauge reading channel 0's mean.
struct StageCase {
    std::vector<_Float16> upscaled, stage1;
    ltx2::AdainGrid grid{3, 8, 10};
};
StageCase stage_case(double upscaled, double stage1, std::uint64_t seed) {
    StageCase s;
    const std::int64_t tokens = s.grid.frames * s.grid.height * s.grid.width;
    s.upscaled = latent_values(tokens, kChannels, -0.1, 0.6, seed);
    s.stage1 = latent_values(tokens / 4, kChannels, 0.1, 0.9, seed + 1);
    const auto shift = [](std::vector<_Float16>& values, double target) {
        const std::size_t tokens = values.size() / static_cast<std::size_t>(kChannels);
        double mean = 0.0;
        for (std::size_t t = 0; t < tokens; ++t) {
            mean += static_cast<double>(values[t * kChannels]) / static_cast<double>(tokens);
        }
        for (std::size_t t = 0; t < tokens; ++t) {
            values[t * kChannels] =
                static_cast<_Float16>(static_cast<double>(values[t * kChannels]) + target - mean);
        }
    };
    shift(s.upscaled, upscaled);
    shift(s.stage1, stage1);
    return s;
}

// The gauge whose reading is channel 0's mean.
ltx2::DetailGauge channel_gauge() {
    ltx2::DetailGauge gauge{std::vector<double>(kChannels, 0.0), std::vector<double>(kChannels)};
    gauge.half[0] = 1.0;
    return gauge;
}

// An anchored request on that gauge, sol25-adapter's calibration with its warning level, a gate of
// 0 everywhere (`gate` 0: the logit at the clamp's bottom puts every energy at 0) or of 1
// everywhere (`gate` 1: the logit at its top puts every energy at 0.997, past the ramp).
ltx2::AdainRequest anchored_request(int gate) {
    ltx2::AdainRequest request;
    request.gauge = channel_gauge();
    request.guard = ltx2::AdainGuard::warn;
    request.calibration = {.target = 0.6,
                           .slope = 0.68,
                           .offset = 0.10,
                           .floor = 1.0,
                           .cap = 4.0,
                           .warning_level = 0.85};
    ltx2::AdainAnchored anchored;
    anchored.texture.coefficients.assign(3 * kChannels, 0.0f);
    anchored.texture.bias = gate == 0 ? -20.0f : 5.0f;
    request.anchored = anchored;
    return request;
}

// A stage run on a fresh copy of `s`: the restyled latent's bits, the report and the notices.
struct StageRun {
    std::vector<std::uint16_t> bits;
    ltx2::AdainReport report;
    std::vector<std::string> notices;
    double start = 0.0;  // the restyled latent's reading, measured apart
};
StageRun run_stage(runtime::Gpu& gpu, const StageCase& s, const ltx2::AdainRequest& request) {
    const std::int64_t tokens = s.grid.frames * s.grid.height * s.grid.width;
    Buffer upscaled = test::upload(gpu, s.upscaled, "anchored stage upscaled");
    Buffer stage1 = test::upload(gpu, s.stage1, "anchored stage stage-1");
    const ltx2::AdainStage::Chunk chunk{runtime::view(upscaled, DType::f16, {tokens, kChannels}),
                                        runtime::view(stage1, DType::f16, {tokens / 4, kChannels}),
                                        s.grid};
    ltx2::AdainStage stage(gpu, request);
    StageRun run;
    run.notices = stage.restyle({&chunk, 1}, std::nullopt, request.calibration.offset, run.report);
    run.bits = bits_of(upscaled);
    ltx2::LatentAdain adain(gpu);
    run.start = ltx2::gauge_reading(channel_gauge(), adain.channel_means(chunk.upscaled));
    return run;
}

// A uniform restyle of a fresh copy of `s` at `factor`, the way --adain F restyles it.
std::vector<std::uint16_t> uniform_bits(runtime::Gpu& gpu, const StageCase& s, double factor) {
    ltx2::AdainRequest request;
    request.factor = factor;
    return run_stage(gpu, s, request).bits;
}

// The same run as --adain auto: the request's calibration and gauge, auto's factor.
std::vector<std::uint16_t> auto_bits(runtime::Gpu& gpu, const StageCase& s,
                                     const ltx2::AdainRequest& anchored) {
    ltx2::AdainRequest request = anchored;
    request.anchored.reset();
    request.automatic = true;
    return run_stage(gpu, s, request).bits;
}

bool near(double a, double b) { return std::fabs(a - b) <= 1e-9 * (1.0 + std::fabs(b)); }

// A uniform start at `factor`, as the statistics give it: the upscaled latent's reading moved by
// the factor toward the stage-1 latent's, the way auto's start is read.
double uniform_start(const ltx2::AdainReport& report, double factor) {
    const ltx2::AdainReport::Gauge& g = *report.gauge;
    return g.upscaled + factor * (g.stage1 - g.upscaled);
}

// Whether a start read from the statistics is the restyled latent's own, measured apart, to its
// F16 rounding.
bool restyled_reading(double start, double measured) { return std::fabs(start - measured) <= 1e-3; }

void check_stage(runtime::Gpu& gpu) {
    gpu.set_timing(true);
    // A gate of 0 everywhere: every token at the background's factor, the global restyle's bits,
    // with a warning level to forecast against (the start restyled apart, then in place) and
    // without one.
    {
        const StageCase s = stage_case(0.0, 0.3, 700);
        for (const double background : {1.0, 1.5}) {
            for (const bool level : {true, false}) {
                ltx2::AdainRequest request = anchored_request(0);
                if (background != 1.0) {
                    request.anchored->background = ltx2::AdainBackground::factor;
                    request.anchored->background_factor = background;
                }
                if (!level) {
                    request.calibration.warning_level.reset();
                }
                const StageRun run = run_stage(gpu, s, request);
                const ltx2::AdainReport::Anchored& a = *run.report.anchored;
                KINOMTL_EXPECT(
                    run.bits == uniform_bits(gpu, s, background) && a.decision == "pushed" &&
                        a.gate_mean == 0.0 && a.gate_share == 0.0 && a.mean_factor == background &&
                        run.report.factor == background && a.texture_factor > background &&
                        a.forecast && near(*a.forecast, 0.10 + 0.68 * *a.anchored_start) &&
                        near(run.report.gauge->start, run.start) &&
                        near(*a.anchored_start, run.start) && run.notices.empty(),
                    "a gate of 0 restyles at the background's factor " +
                        std::to_string(background) +
                        (level ? ", forecast against the level" : ", no level") +
                        ", recording the restyled start");
            }
        }
    }
    // Auto held at its floor: the fallback restyles as auto does; off, the map applies.
    {
        const StageCase s = stage_case(0.0, 1.5, 710);
        const ltx2::AdainRequest request = anchored_request(1);
        const StageRun fallback = run_stage(gpu, s, request);
        const ltx2::AdainReport::Anchored& a = *fallback.report.anchored;
        KINOMTL_EXPECT(fallback.bits == auto_bits(gpu, s, request) && a.decision == "fallback" &&
                           a.fallback_reason == "floor" && a.auto_limit == "floor" &&
                           a.auto_factor == 1.0 && fallback.report.factor == 1.0 &&
                           !a.texture_factor && !a.gate_mean && !a.anchored_start &&
                           a.map_gpu_seconds == 0.0 && fallback.notices.size() == 1 &&
                           fallback.notices[0].contains("falls back to auto, at its floor"),
                       "auto at its floor: auto's restyle, bit for bit, with a notice");
        ltx2::AdainRequest off = request;
        off.anchored->fallback = ltx2::AdainFallback::off;
        const StageRun pushed = run_stage(gpu, s, off);
        KINOMTL_EXPECT(
            pushed.bits != fallback.bits && pushed.report.anchored->decision == "pushed" &&
                pushed.report.anchored->gate_share == 1.0 &&
                pushed.report.anchored->map_gpu_seconds > 0.0 && !pushed.notices.empty() &&
                pushed.notices[0].contains("although auto stays at its floor"),
            "with the fallback off, the map applies past auto's floor, its GPU time "
            "recorded");
    }
    // A map whose start forecasts a final past the warning level: the fallback restyles as auto
    // does; with no warning level, or with the fallback off, the map applies.
    {
        const StageCase s = stage_case(0.0, 0.5, 720);
        const ltx2::AdainRequest request = anchored_request(1);
        const StageRun fallback = run_stage(gpu, s, request);
        const ltx2::AdainReport::Anchored& a = *fallback.report.anchored;
        KINOMTL_EXPECT(fallback.bits == auto_bits(gpu, s, request) && a.decision == "fallback" &&
                           a.fallback_reason == "forecast" && a.auto_limit.empty() &&
                           a.forecast > 0.85 &&
                           near(*a.forecast, 0.10 + 0.68 * *a.anchored_start) &&
                           a.gate_share == 1.0 && fallback.report.factor == a.auto_factor &&
                           near(fallback.report.gauge->start, fallback.start) &&
                           fallback.notices.size() == 1 &&
                           fallback.notices[0].contains("past the refine's warning level 0.85"),
                       "a start forecast past the warning level: auto's restyle, bit for bit, "
                       "with its forecast recorded");
        ltx2::AdainRequest unleveled = request;
        unleveled.calibration.warning_level.reset();
        ltx2::AdainRequest off = request;
        off.anchored->fallback = ltx2::AdainFallback::off;
        const StageRun no_level = run_stage(gpu, s, unleveled);
        const StageRun pushed = run_stage(gpu, s, off);
        KINOMTL_EXPECT(no_level.bits != fallback.bits && pushed.bits == no_level.bits &&
                           no_level.report.anchored->decision == "pushed" &&
                           pushed.report.anchored->decision == "pushed" &&
                           near(*pushed.report.anchored->forecast, *a.forecast) &&
                           no_level.notices.empty() && pushed.notices.size() == 1 &&
                           pushed.notices[0].contains("--adain-fallback off") &&
                           near(pushed.report.gauge->start, pushed.start),
                       "with no warning level, or with the fallback off, the map applies");
    }
    // A stage-1 latent that reads no higher than the upscaled one: the background's factor, its
    // start, read from the statistics without a map, forecast too.
    {
        const StageCase s = stage_case(0.4, 0.2, 730);
        const StageRun flat = run_stage(gpu, s, anchored_request(1));
        const ltx2::AdainReport::Anchored& a = *flat.report.anchored;
        KINOMTL_EXPECT(flat.bits == uniform_bits(gpu, s, 1.0) && a.decision == "flat" &&
                           !a.texture_factor && a.map_gpu_seconds == 0.0 &&
                           near(*a.anchored_start, uniform_start(flat.report, 1.0)) &&
                           restyled_reading(*a.anchored_start, flat.start) &&
                           near(flat.report.gauge->start, *a.anchored_start) &&
                           near(*a.forecast, 0.10 + 0.68 * *a.anchored_start) &&
                           a.forecast < 0.85 && flat.notices.size() == 1 &&
                           flat.notices[0].contains("pushes no texture"),
                       "a flat stage-1 latent restyles at the background's factor");
    }
    // One factor of anchored's own, either side of the texture's: a background just below it
    // leaves a map, one just above it a uniform start, and both forecast past the warning level,
    // so both fall back to auto's restyle, bit for bit; factor 3 with the fallback off applies,
    // saying its forecast, and with no warning level applies quietly.
    {
        const StageCase s = stage_case(0.0, 0.5, 740);
        const StageRun plain = run_stage(gpu, s, anchored_request(1));
        const double endpoint = *plain.report.anchored->texture_factor;
        const auto at = [&](double background, bool off = false, bool level = true) {
            ltx2::AdainRequest request = anchored_request(1);
            request.anchored->background = ltx2::AdainBackground::factor;
            request.anchored->background_factor = background;
            if (off) {
                request.anchored->fallback = ltx2::AdainFallback::off;
            }
            if (!level) {
                request.calibration.warning_level.reset();
            }
            return run_stage(gpu, s, request);
        };
        const std::vector<std::uint16_t> automatic = auto_bits(gpu, s, anchored_request(1));
        const StageRun below = at(endpoint - 0.01);
        const StageRun above = at(endpoint + 0.01);
        KINOMTL_EXPECT(
            below.bits == automatic && above.bits == automatic &&
                below.report.anchored->fallback_reason == "forecast" &&
                above.report.anchored->fallback_reason == "forecast" &&
                below.report.anchored->forecast > 0.85 && above.report.anchored->forecast > 0.85 &&
                below.report.anchored->gate_share == 1.0 && !above.report.anchored->gate_share &&
                below.report.anchored->map_gpu_seconds > 0.0 &&
                above.report.anchored->map_gpu_seconds == 0.0 &&
                near(*above.report.anchored->anchored_start,
                     uniform_start(above.report, endpoint + 0.01)) &&
                above.notices.size() == 1 && above.notices[0].contains("falls back to auto") &&
                above.notices[0].contains("its start at factor"),
            "backgrounds either side of the texture's factor, " + std::to_string(endpoint) +
                ", forecast past the level and fall back to auto's restyle, the uniform start "
                "read from the statistics without a map");
        const StageRun applied = at(3.0, true);
        const StageRun quiet = at(3.0, false, false);
        KINOMTL_EXPECT(
            applied.bits == uniform_bits(gpu, s, 3.0) && quiet.bits == applied.bits &&
                applied.report.anchored->decision == "background" && applied.report.factor == 3.0 &&
                applied.report.anchored->forecast > 0.85 &&
                applied.report.anchored->map_gpu_seconds == 0.0 &&
                near(*applied.report.anchored->anchored_start,
                     uniform_start(applied.report, 3.0)) &&
                restyled_reading(*applied.report.anchored->anchored_start, applied.start) &&
                applied.notices.size() == 2 &&
                applied.notices[1].contains("applies factor 3 although its start") &&
                quiet.notices.size() == 1 && quiet.report.anchored->forecast,
            "factor 3 with the fallback off applies, saying its forecast; with no level, quietly");
    }
    gpu.set_timing(false);
}

// The stage on a chunk of frames 1 to 3 of a 4-frame clip whose texture estimate reads channel 0
// alone: the clip's frame 0 holds no texture and frames 1 to 3 are full of it, so the clip's gate
// is shut on frame 1, which frame 0 neighbors, and open on frames 2 and 3. The gauge reads channel
// 1, the upscaled latent's mean 0 and the chunk's stage-1 latent's 0.3, so the plan pushes
// texture. With the clip's frame 0 as the chunk map's context, the chunk's gate is the clip's, open
// on two of its three frames; without it, open on all three.
void check_stage_context(runtime::Gpu& gpu) {
    const ltx2::AdainGrid grid{3, 8, 10};
    const std::int64_t frame = grid.height * grid.width / 4;  // a stage-1 frame's tokens
    const std::int64_t tokens = grid.frames * grid.height * grid.width;
    std::vector<_Float16> clip = latent_values(4 * frame, kChannels, 0.1, 0.9, 900);
    std::vector<_Float16> upscaled = latent_values(tokens, kChannels, -0.1, 0.6, 901);
    for (std::int64_t t = 0; t < 4 * frame; ++t) {
        clip[static_cast<std::size_t>(t * kChannels)] =
            static_cast<_Float16>(t < frame ? -16.0 : 0.0);
    }
    // Channel 1's mean over `count` tokens from `first` moved to `target`.
    const auto shift = [](std::vector<_Float16>& values, std::int64_t first, std::int64_t count,
                          double target) {
        double mean = 0.0;
        for (std::int64_t t = first; t < first + count; ++t) {
            mean += static_cast<double>(values[static_cast<std::size_t>(t * kChannels + 1)]) /
                    static_cast<double>(count);
        }
        for (std::int64_t t = first; t < first + count; ++t) {
            _Float16& value = values[static_cast<std::size_t>(t * kChannels + 1)];
            value = static_cast<_Float16>(static_cast<double>(value) + target - mean);
        }
    };
    shift(clip, frame, 3 * frame, 0.3);
    shift(upscaled, 0, tokens, 0.0);
    ltx2::AdainRequest request = anchored_request(0);
    request.gauge->half.assign(kChannels, 0.0);
    request.gauge->half[1] = 1.0;
    request.anchored->texture.coefficients.assign(3 * kChannels, 0.0f);
    request.anchored->texture.coefficients[0] = 1.0f;  // channel 0's value
    request.anchored->texture.bias = 0.0f;
    struct Run {
        ltx2::AdainReport report;
        std::vector<std::uint16_t> bits;
    };
    const auto run = [&](bool context) {
        Buffer latent = test::upload(gpu, upscaled, "anchored context upscaled");
        Buffer stage1 = test::upload(gpu, clip, "anchored context clip stage-1");
        ltx2::AdainStage::Chunk chunk{
            runtime::view(latent, DType::f16, {tokens, kChannels}),
            runtime::view(stage1, DType::f16, {3 * frame, kChannels},
                          static_cast<std::size_t>(frame * kChannels) * sizeof(_Float16)),
            grid};
        if (context) {
            chunk.context_stage1 = runtime::view(stage1, DType::f16, {4 * frame, kChannels});
            chunk.context = {.before = 1, .after = 0};
        }
        ltx2::AdainStage stage(gpu, request);
        Run out;
        (void)stage.restyle({&chunk, 1}, std::nullopt, request.calibration.offset, out.report);
        out.bits = bits_of(latent);
        return out;
    };
    const Run with = run(true);
    const Run without = run(false);
    const ltx2::AdainReport::Anchored& a = *with.report.anchored;
    const ltx2::AdainReport::Anchored& b = *without.report.anchored;
    KINOMTL_EXPECT(a.decision == "pushed" && b.decision == "pushed" &&
                       std::fabs(*a.gate_mean - 2.0 / 3.0) <= 1e-6 &&
                       std::fabs(*a.gate_full_share - 2.0 / 3.0) <= 1e-6 && b.gate_mean == 1.0 &&
                       with.bits != without.bits,
                   "a chunk's map reads the clip's frame before it, which shuts the chunk's "
                   "first frame as it shuts the clip's: gate means " +
                       std::to_string(a.gate_mean.value_or(-1.0)) + " and " +
                       std::to_string(b.gate_mean.value_or(-1.0)));
}

// The guard's advice after an anchored restyle, by what it applied: after a fallback, ordinary
// auto, at its floor for the floor's, and no anchored option; after a map, the detail or the
// background; after one factor of its own, the background.
void check_guard_advice() {
    const auto anchored = [](const char* decision, const char* reason = "") {
        ltx2::AdainReport::Anchored a;
        a.decision = decision;
        a.fallback_reason = reason;
        return a;
    };
    const std::string floor = ltx2::anchored_guard_advice(anchored("fallback", "floor"), 1.0);
    const std::string forecast =
        ltx2::anchored_guard_advice(anchored("fallback", "forecast"), 1.4888);
    const std::string pushed = ltx2::anchored_guard_advice(anchored("pushed"), 1.63);
    const std::string background = ltx2::anchored_guard_advice(anchored("background"), 3.0);
    KINOMTL_EXPECT(floor.contains("restyled as ordinary auto at its floor, factor 1") &&
                       !floor.contains("--adain-detail") && !floor.contains("--adain-background") &&
                       forecast.contains("restyled as ordinary auto, factor 1.49") &&
                       forecast.contains("--adain-target") &&
                       !forecast.contains("--adain-detail") &&
                       pushed.contains("--adain-detail or --adain-background") &&
                       background.contains("--adain-background lowers its one factor, 3") &&
                       !background.contains("--adain-detail"),
                   "the guard's advice follows what the anchored restyle applied: " + floor +
                       " / " + forecast);
}

void check_refusals() {
    const ltx2::AdainRequest good = anchored_request(0);
    const auto refused = [&](auto change, const char* what, const char* saying) {
        ltx2::AdainRequest request = good;
        change(request);
        test::expect_refused([&] { ltx2::check_adain_request(request); }, what, saying);
    };
    refused([](ltx2::AdainRequest& r) { r.spread = 1.5; }, "anchored beside a spread",
            "a spread of its own would split it");
    refused([](ltx2::AdainRequest& r) { r.guard = ltx2::AdainGuard::retry; },
            "anchored beside a guard that retries", "a retry re-picks one shared push");
    refused([](ltx2::AdainRequest& r) { r.automatic = true; }, "anchored beside auto",
            "a request asks for one of them");
    refused(
        [](ltx2::AdainRequest& r) {
            r.gauge.reset();
            r.guard = ltx2::AdainGuard::off;
        },
        "anchored without a gauge", "anchored reads the gauge");
    refused([](ltx2::AdainRequest& r) { r.anchored->detail = 2.5; }, "a detail past 2",
            "detail must be 0 to 2");
    refused([](ltx2::AdainRequest& r) { r.anchored->background_factor = 4.5; },
            "a background factor past 4", "background factor must be 0 to 4");
    refused([](ltx2::AdainRequest& r) { r.anchored->texture.coefficients.pop_back(); },
            "an estimate of 383 coefficients", "383 coefficients, not 384");
    refused([](ltx2::AdainRequest& r) { r.anchored->texture.support_window = 4; }, "an even window",
            "an odd number of tokens from 1 to 7");
}

}  // namespace

int main() {
    return test::run("anchored_adain", [] {
        runtime::Gpu gpu;
        const ltx2::AdainKernels kernels(gpu);
        check_energy(gpu, kernels);
        check_upsample(gpu, kernels);
        check_gate(gpu, kernels);
        ltx2::LatentAdain adain(gpu);
        check_restyle_map(gpu, adain);
        check_stage(gpu);
        check_stage_context(gpu);
        check_refusals();
        check_guard_advice();
    });
}
