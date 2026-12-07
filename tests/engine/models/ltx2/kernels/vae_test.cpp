// LTX's VAE kernels (vae.hpp) on the GPU against CPU loops in double: the audio decoder's
// upsampler run as four phase filters of a causal Winograd convolution placed by depth-to-space;
// latent denormalization from channels-first and from token-major latents; normalization into the
// latent space, the audio encoder's into a token-major latent included; and the tile blend, each
// against the exact result.
#include "engine/models/ltx2/kernels/vae.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/engine/kernels/winograd_reference.hpp"
#include "tests/engine/models/ltx2/upsampler_reference.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/fp16_tolerance.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace {

using namespace kinomtl;
using kernels::ChannelPlacement;
using kernels::VolumeShape;
using kernels::WinogradConv3d;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Storage;
using runtime::TensorView;
using test::Deviation;
using test::from_bf16;
using test::nan_buffer;
using test::normal_values;
using test::Stored;
using test::to_bf16;
using test::upload;

using ltx2::VaeKernels;
using test::kWinogradMaxRelative;
using test::kWinogradRmsRelative;

// The audio decoder's upsampler: a nearest 2x upsample, a causal 3x3 convolution and the first
// row dropped, run as one causal convolution of the input with the four phase filters that
// encode_causal_upsample_phases() derives on the GPU, bit for bit the CPU's derivation, placed by
// depth-to-space (1, 2, 2) less a row. Against the upsampler written out step by step, in two
// bands and in one; a phase filter or placement that is wrong misplaces or misweights whole rows
// and columns.
void check_causal_upsample(runtime::Gpu& gpu, const VaeKernels& kernels, std::uint64_t seed) {
    const VolumeShape shape{1, 13, 5, 16};
    constexpr int kOut = 16;
    const Stored x =
        normal_values(static_cast<std::size_t>(shape.elements()), 1.0f, DType::f16, seed);
    const Stored weight = normal_values(static_cast<std::size_t>(kOut * shape.channels * 9),
                                        static_cast<float>(1.0 / std::sqrt(9.0 * shape.channels)),
                                        DType::bf16, seed + 1);
    const Stored bias = normal_values(kOut, 0.1f, DType::bf16, seed + 2);
    const std::vector<float> weight_f32(weight.values.begin(), weight.values.end());
    const std::vector<float> phases =
        test::causal_upsample_phases(weight_f32, kOut, static_cast<int>(shape.channels));
    const Buffer weight_buffer = upload(gpu, weight.bits, "upsample weight", Residency::weights);
    Buffer w_buffer = gpu.new_buffer(phases.size() * sizeof(float), Storage::shared,
                                     Residency::weights, "upsample phases");
    {
        runtime::CommandBuffer commands = gpu.begin("upsample phases");
        ltx2::encode_causal_upsample_phases(
            kernels, commands,
            runtime::view(weight_buffer, DType::bf16, {kOut, shape.channels, 3, 3}),
            runtime::view(w_buffer, DType::f32, {4 * kOut, shape.channels, 3, 3}));
        gpu.wait(gpu.commit(commands));
    }
    const auto derived = w_buffer.bytes().values<std::uint32_t>();
    bool same = true;
    for (std::size_t i = 0; i < phases.size(); ++i) {
        same = same && derived[i] == std::bit_cast<std::uint32_t>(phases[i]);
    }
    KINOMTL_EXPECT(same, "causal upsample: the GPU's phase filters are the CPU's, bit for bit");
    std::vector<std::uint16_t> phase_bias(4 * kOut);
    for (int o = 0; o < kOut; ++o) {
        for (int sub = 0; sub < 4; ++sub) {
            phase_bias[static_cast<std::size_t>(o * 4 + sub)] =
                bias.bits[static_cast<std::size_t>(o)];
        }
    }
    Buffer x_buffer = upload(gpu, x.bits, "upsample input");
    Buffer b_buffer = upload(gpu, phase_bias, "upsample bias", Residency::weights);
    const WinogradConv3d conv(
        gpu, kernels.winograd,
        runtime::view(w_buffer, DType::f32, {4 * kOut, shape.channels, 3, 3}),
        runtime::view(b_buffer, DType::bf16, {4 * kOut}),
        {ChannelPlacement::depth_to_space(1, 2, 2, 1), 0, false, std::nullopt, true},
        "causal upsample");
    const VolumeShape out_shape = conv.output_shape(shape);
    KINOMTL_EXPECT((out_shape == VolumeShape{1, 25, 10, kOut}),
                   "causal upsample: the output is " + out_shape.describe());
    const std::vector<double> exact =
        test::causal_upsample_exact(x.values, shape, weight.values, bias.values, kOut);
    std::array<std::vector<std::uint16_t>, 2> outputs;
    for (int band_rows : {1, 3}) {
        const WinogradConv3d::Bands one_row = conv.bands(shape, 0);
        kernels::WinogradScratch scratch;
        scratch.transformed =
            gpu.new_buffer(one_row.transformed_bytes * band_rows, Storage::gpu_only,
                           Residency::activations, "transformed input");
        scratch.product = gpu.new_buffer(one_row.product_bytes * band_rows, Storage::gpu_only,
                                         Residency::activations, "product");
        Buffer out_buffer =
            nan_buffer(gpu, static_cast<std::size_t>(out_shape.elements()), "upsample output");
        runtime::CommandBuffer prep = gpu.begin("prepare upsample filters");
        conv.prepare(prep);
        gpu.commit(prep);
        runtime::CommandBuffer commands = gpu.begin("causal upsample");
        conv.encode(commands, runtime::view(x_buffer, DType::f16, shape.extents()),
                    runtime::view(out_buffer, DType::f16, out_shape.extents()), nullptr, scratch,
                    band_rows);
        gpu.wait(gpu.commit(commands));
        const auto bits = out_buffer.bytes().values<std::uint16_t>();
        outputs[band_rows == 1 ? 0 : 1].assign(bits.begin(), bits.begin() + exact.size());
    }
    const Deviation error =
        test::measure(runtime::HostBytes(std::as_bytes(std::span(outputs[0]))), exact);
    std::print(
        "causal upsample: {} -> {}: max |error| {:.3g} of max |exact| {:.3g} ({:.3g}), rms error "
        "{:.3g} of rms {:.3g} ({:.3g})\n",
        shape.describe().c_str(), out_shape.describe().c_str(), error.max_abs, error.max_ref,
        error.max_abs / error.max_ref, error.rms, error.ref_rms, error.rms / error.ref_rms);
    KINOMTL_EXPECT(error.finite, "causal upsample: an output is not finite");
    KINOMTL_EXPECT(error.max_abs <= kWinogradMaxRelative * error.max_ref,
                   "causal upsample: the largest error is too large");
    KINOMTL_EXPECT(error.rms <= kWinogradRmsRelative * error.ref_rms,
                   "causal upsample: the RMS error is too large");
    KINOMTL_EXPECT(outputs[0] == outputs[1],
                   "causal upsample: two bands and one give different outputs");
}

// Latent denormalization of frames 1 and 2 of three: each element rounded to FP16, then
// x * std + mean in FP32 and one rounding, at the transposed position. Every element must be
// within the store's rounding (and an eighth for the FP32 arithmetic) of the exact value; a
// misplaced element is not.
// A value of `dtype` from its bits, as a float.
float value_of(DType dtype, std::uint32_t word) {
    switch (dtype) {
        case DType::bf16:
            return std::bit_cast<float>(word << 16);
        case DType::f16:
            return static_cast<float>(std::bit_cast<_Float16>(static_cast<std::uint16_t>(word)));
        default:
            return std::bit_cast<float>(word);
    }
}

// The phase filters derived on the GPU from `words`, a [COUT, CIN, 3, 3] weight of `dtype`, as
// float bits.
std::vector<std::uint32_t> gpu_phases(runtime::Gpu& gpu, const VaeKernels& kernels, DType dtype,
                                      const std::vector<std::uint32_t>& words, int out, int in) {
    Buffer weight = gpu.new_buffer(words.size() * runtime::dtype_size(dtype), Storage::shared,
                                   Residency::weights, "phase weight");
    for (std::size_t i = 0; i < words.size(); ++i) {
        if (dtype == DType::f32) {
            weight.bytes().store<std::uint32_t>(i, words[i]);
        } else {
            weight.bytes().store<std::uint16_t>(i, static_cast<std::uint16_t>(words[i]));
        }
    }
    const std::size_t count = static_cast<std::size_t>(36 * out * in);
    Buffer phases =
        gpu.new_buffer(count * sizeof(float), Storage::shared, Residency::weights, "phase filters");
    runtime::CommandBuffer commands = gpu.begin("phase filters");
    ltx2::encode_causal_upsample_phases(kernels, commands,
                                        runtime::view(weight, dtype, {out, in, 3, 3}),
                                        runtime::view(phases, DType::f32, {4 * out, in, 3, 3}));
    gpu.wait(gpu.commit(commands));
    const auto bits = phases.bytes().values<std::uint32_t>();
    return {bits.begin(), bits.begin() + static_cast<std::ptrdiff_t>(count)};
}

// The CPU's derivation of the same weight, as float bits.
std::vector<std::uint32_t> cpu_phases(DType dtype, const std::vector<std::uint32_t>& words, int out,
                                      int in) {
    std::vector<float> weight;
    for (const std::uint32_t word : words) {
        weight.push_back(value_of(dtype, word));
    }
    std::vector<std::uint32_t> bits;
    for (const float value : test::causal_upsample_phases(weight, out, in)) {
        bits.push_back(std::bit_cast<std::uint32_t>(value));
    }
    return bits;
}

// The phase filters, each tap the exact sum of up to four of the weight's taps rounded once, bit
// for bit as the CPU's derivation in double gives them wherever the double holds the sum: random
// weights of each type whose taps within a filter span up to 40 bits, subnormals, zeros of both
// signs and taps that cancel; sums halfway between two floats, which round to even; a sum past
// the largest float; and taps that span more than 60 bits, which take the compensated sum.
void check_upsample_phases(runtime::Gpu& gpu, const VaeKernels& kernels) {
    constexpr int kOut = 6;
    constexpr int kIn = 7;
    std::mt19937_64 random(20261101);
    for (const DType dtype : {DType::bf16, DType::f16, DType::f32}) {
        // Exponent fields, spread within a filter so that a double holds every sum.
        const int top_field = dtype == DType::f16 ? 30 : 254;
        const int spread = dtype == DType::bf16 ? 40 : dtype == DType::f16 ? 30 : 26;
        const int fraction_bits = dtype == DType::bf16 ? 7 : dtype == DType::f16 ? 10 : 23;
        const int field_shift = dtype == DType::bf16 ? 7 : dtype == DType::f16 ? 10 : 23;
        const std::uint32_t sign_bit = dtype == DType::f32 ? 0x80000000u : 0x8000u;
        std::vector<std::uint32_t> words;
        for (int filter = 0; filter < kOut * kIn; ++filter) {
            const int lead = static_cast<int>(random() % static_cast<std::uint64_t>(top_field + 1));
            for (int tap = 0; tap < 9; ++tap) {
                std::uint32_t word = 0;
                if (random() % 8 != 0) {
                    const int field = std::max(
                        0,
                        lead - static_cast<int>(random() % static_cast<std::uint64_t>(spread + 1)));
                    const auto fraction =
                        static_cast<std::uint32_t>(random() & ((1u << fraction_bits) - 1));
                    word = (static_cast<std::uint32_t>(field) << field_shift) | fraction;
                }
                words.push_back(random() % 2 != 0 ? word | sign_bit : word);
            }
            // Taps 1 and 2 both land on tap (1, 1) of phase (0, 0): every third filter cancels
            // them.
            if (filter % 3 == 0) {
                words[words.size() - 7] = words[words.size() - 8] ^ sign_bit;
            }
        }
        KINOMTL_EXPECT(gpu_phases(gpu, kernels, dtype, words, kOut, kIn) ==
                           cpu_phases(dtype, words, kOut, kIn),
                       "upsample phases from " + std::string(runtime::dtype_name(dtype)) +
                           ": a tap differs from the CPU's exact sum");
    }
    // Taps 1, 2, 4 and 5 land on tap (1, 1) of phase (0, 0), the phases' fifth value.
    const auto tap = [&](std::array<float, 4> terms) {
        std::vector<std::uint32_t> words(9, 0);
        for (std::size_t t = 0; t < 4; ++t) {
            words[std::array<std::size_t, 4>{1, 2, 4, 5}[t]] =
                std::bit_cast<std::uint32_t>(terms[t]);
        }
        const std::vector<std::uint32_t> on_gpu = gpu_phases(gpu, kernels, DType::f32, words, 1, 1);
        const std::vector<std::uint32_t> on_cpu = cpu_phases(DType::f32, words, 1, 1);
        return std::pair{std::bit_cast<float>(on_gpu[4]), on_gpu == on_cpu};
    };
    const float ulp = std::ldexp(1.0f, -23);
    const float half_ulp = std::ldexp(1.0f, -24);
    const auto [tie_even, tie_even_same] = tap({1.0f, half_ulp, 0.0f, 0.0f});
    KINOMTL_EXPECT(tie_even == 1.0f && tie_even_same, "a tie rounds to the even float below");
    const auto [tie_odd, tie_odd_same] = tap({1.0f + ulp, half_ulp, 0.0f, 0.0f});
    KINOMTL_EXPECT(tie_odd == 1.0f + 2 * ulp && tie_odd_same,
                   "a tie rounds to the even float above");
    const auto [above, above_same] = tap({1.0f, half_ulp, std::ldexp(1.0f, -50), 0.0f});
    KINOMTL_EXPECT(above == 1.0f + ulp && above_same, "a sum just past a tie rounds up");
    const auto [huge, huge_same] = tap({std::ldexp(1.5f, 127), std::ldexp(1.5f, 127), 0.0f, 0.0f});
    KINOMTL_EXPECT(std::isinf(huge) && huge > 0 && huge_same,
                   "a sum past the largest float is infinite");
    const float smallest = std::ldexp(1.0f, -149);
    const auto [tiny, tiny_same] = tap({smallest, smallest, smallest, 0.0f});
    KINOMTL_EXPECT(tiny == 3 * smallest && tiny_same, "subnormal taps add exactly");
    const auto [spread, spread_same] = tap({1.0f, -1.0f, std::ldexp(1.0f, -70), 0.0f});
    KINOMTL_EXPECT(spread == std::ldexp(1.0f, -70) && spread_same,
                   "taps spread past 60 bits take the compensated sum");
}

void check_latent_in(runtime::Gpu& gpu, const VaeKernels& kernels, DType dtype, bool token_major,
                     std::uint64_t seed) {
    constexpr std::int64_t C = 8, F = 3, H = 4, W = 5, kFirst = 1, kFrames = 2;
    std::mt19937_64 generator(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> uniform(0.5f, 2.0f);
    std::vector<float> source(static_cast<std::size_t>(C * F * H * W));
    for (float& value : source) {
        value = 1.7f * normal(generator);
    }
    std::vector<float> statistics(2 * C);
    for (std::int64_t c = 0; c < C; ++c) {
        statistics[static_cast<std::size_t>(c)] = uniform(generator);
        statistics[static_cast<std::size_t>(C + c)] = 0.5f * normal(generator);
    }
    // The source's channels-first values, stored channels first or token-major.
    std::vector<float> stored = source;
    if (token_major) {
        for (std::int64_t c = 0; c < C; ++c) {
            for (std::int64_t fhw = 0; fhw < F * H * W; ++fhw) {
                stored[static_cast<std::size_t>(fhw * C + c)] =
                    source[static_cast<std::size_t>(c * F * H * W + fhw)];
            }
        }
    }
    Buffer latent_buffer;
    std::vector<double> rounded(source.size());
    if (dtype == DType::bf16) {
        std::vector<std::uint16_t> bits(source.size());
        for (std::size_t i = 0; i < source.size(); ++i) {
            bits[i] = to_bf16(stored[i]);
            rounded[i] = static_cast<double>(static_cast<_Float16>(from_bf16(to_bf16(source[i]))));
        }
        latent_buffer = upload(gpu, bits, "latent");
    } else if (dtype == DType::f16) {
        std::vector<_Float16> halves(source.size());
        for (std::size_t i = 0; i < source.size(); ++i) {
            halves[i] = static_cast<_Float16>(stored[i]);
            rounded[i] = static_cast<double>(static_cast<_Float16>(source[i]));
        }
        latent_buffer = upload(gpu, halves, "latent");
    } else {
        for (std::size_t i = 0; i < source.size(); ++i) {
            rounded[i] = static_cast<double>(static_cast<_Float16>(source[i]));
        }
        latent_buffer = upload(gpu, stored, "latent");
    }
    Buffer statistics_buffer = upload(gpu, statistics, "statistics");
    const auto out_count = static_cast<std::size_t>(kFrames * H * W * C);
    Buffer out_buffer = nan_buffer(gpu, out_count, "latent out");
    runtime::CommandBuffer commands = gpu.begin("latent in");
    const TensorView latent_view =
        token_major ? ltx2::channels_first_view(runtime::view(latent_buffer, dtype, {F * H * W, C}),
                                                F, H, W)
                    : runtime::view(latent_buffer, dtype, {C, F, H, W});
    ltx2::encode_latent_in(kernels, commands, latent_view, kFirst,
                           runtime::view(statistics_buffer, DType::f32, {2, C}),
                           runtime::view(out_buffer, DType::f16, {kFrames, H, W, C}));
    gpu.wait(gpu.commit(commands));

    std::vector<double> exact(out_count);
    for (std::int64_t c = 0; c < C; ++c) {
        for (std::int64_t fhw = 0; fhw < kFrames * H * W; ++fhw) {
            exact[static_cast<std::size_t>(fhw * C + c)] =
                rounded[static_cast<std::size_t>(c * F * H * W + kFirst * H * W + fhw)] *
                    static_cast<double>(statistics[static_cast<std::size_t>(c)]) +
                static_cast<double>(statistics[static_cast<std::size_t>(C + c)]);
        }
    }
    const test::Fp16Agreement agreement = test::compare_fp16(
        out_buffer.bytes().subspan(0, (out_count) * sizeof(_Float16)).values<_Float16>(), exact);
    const std::string name = std::string("latent in, ") + std::string(runtime::dtype_name(dtype)) +
                             (token_major ? ", token-major" : "");
    std::print("{}: worst error {:.3f} of the tolerance\n", name.c_str(), agreement.worst);
    KINOMTL_EXPECT(agreement.all_finite && agreement.worst <= 1.0,
                   name + ": element " + std::to_string(agreement.worst_index) + " is wrong");
}

// Normalization into the latent space: (x - mean) / std per channel, over 37 pixels of 128
// channels, into another buffer and in place; within the store's rounding of the exact value.
void check_latent_out(runtime::Gpu& gpu, const VaeKernels& kernels, std::uint64_t seed) {
    constexpr std::int64_t kPixels = 37, C = 128;
    const Stored x = normal_values(kPixels * C, 2.0f, DType::f16, seed);
    std::mt19937_64 generator(seed + 1);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> uniform(0.5f, 2.0f);
    std::vector<float> statistics(2 * C);
    for (std::int64_t c = 0; c < C; ++c) {
        statistics[static_cast<std::size_t>(c)] = uniform(generator);
        statistics[static_cast<std::size_t>(C + c)] = 0.5f * normal(generator);
    }
    Buffer x_buffer = upload(gpu, x.bits, "latent out input");
    Buffer statistics_buffer = upload(gpu, statistics, "statistics");
    Buffer out_buffer = nan_buffer(gpu, static_cast<std::size_t>(kPixels * C), "latent out");
    runtime::CommandBuffer commands = gpu.begin("latent out");
    const TensorView stats = runtime::view(statistics_buffer, DType::f32, {2, C});
    ltx2::encode_latent_out(kernels, commands, runtime::view(x_buffer, DType::f16, {kPixels, C}),
                            stats, runtime::view(out_buffer, DType::f16, {kPixels, C}));
    ltx2::encode_latent_out(kernels, commands, runtime::view(x_buffer, DType::f16, {kPixels, C}),
                            stats, runtime::view(x_buffer, DType::f16, {kPixels, C}));
    gpu.wait(gpu.commit(commands));
    std::vector<double> exact(x.values.size());
    for (std::size_t i = 0; i < exact.size(); ++i) {
        const std::size_t c = i % C;
        exact[i] = (x.values[i] - static_cast<double>(statistics[C + c])) /
                   static_cast<double>(statistics[c]);
    }
    for (const Buffer* out : {&out_buffer, &x_buffer}) {
        const test::Fp16Agreement agreement = test::compare_fp16(
            out->bytes().subspan(0, (exact.size()) * sizeof(_Float16)).values<_Float16>(), exact);
        KINOMTL_EXPECT(agreement.all_finite && agreement.worst <= 1.0,
                       std::string("latent out") + (out == &x_buffer ? ", in place" : "") +
                           ": element " + std::to_string(agreement.worst_index) + " is wrong");
    }
}

// The tile blend: a frame wholly from the first run, the decoder's 8/9 and 1/9, and weights that
// do not sum to 1, which the normalization must divide out. Within the store's rounding of the
// exact value, as above.
void check_blend(runtime::Gpu& gpu, const VaeKernels& kernels) {
    constexpr std::int64_t kFrames = 3, kElements = 1000;
    const Stored a = normal_values(kFrames * kElements, 1.0f, DType::f16, 31);
    const Stored b = normal_values(kFrames * kElements, 1.0f, DType::f16, 32);
    const std::vector<float> weights = {1.0f, 8.0f / 9.0f, 0.25f, 0.0f, 1.0f / 9.0f, 0.5f};
    Buffer a_buffer = upload(gpu, a.bits, "blend a");
    Buffer b_buffer = upload(gpu, b.bits, "blend b");
    Buffer w_buffer = upload(gpu, weights, "blend weights");
    Buffer out_buffer = nan_buffer(gpu, kFrames * kElements, "blend out");
    runtime::CommandBuffer commands = gpu.begin("blend");
    ltx2::encode_blend_frames(kernels, commands,
                              runtime::view(a_buffer, DType::f16, {kFrames, kElements}),
                              runtime::view(b_buffer, DType::f16, {kFrames, kElements}),
                              runtime::view(w_buffer, DType::f32, {2, kFrames}),
                              runtime::view(out_buffer, DType::f16, {kFrames, kElements}));
    gpu.wait(gpu.commit(commands));
    std::vector<double> exact(static_cast<std::size_t>(kFrames * kElements));
    for (std::int64_t f = 0; f < kFrames; ++f) {
        const double wa = weights[static_cast<std::size_t>(f)];
        const double wb = weights[static_cast<std::size_t>(kFrames + f)];
        for (std::int64_t e = 0; e < kElements; ++e) {
            const auto i = static_cast<std::size_t>(f * kElements + e);
            exact[i] = (a.values[i] * wa + b.values[i] * wb) / (wa + wb);
        }
    }
    const test::Fp16Agreement agreement = test::compare_fp16(
        out_buffer.bytes().subspan(0, (exact.size()) * sizeof(_Float16)).values<_Float16>(), exact);
    std::print("blend: worst error {:.3f} of the tolerance\n", agreement.worst);
    KINOMTL_EXPECT(agreement.all_finite && agreement.worst <= 1.0,
                   "blend: element " + std::to_string(agreement.worst_index) + " is wrong");
    KINOMTL_EXPECT(std::ranges::equal(out_buffer.bytes().read().first(kElements * 2),
                                      std::as_bytes(std::span(a.bits)).first(kElements * 2)),
                   "blend: a frame with weights 1 and 0 is not the first frame exactly");
}

// Audio keeps F32 samples at F32 precision until the final F16 store. The small channels-first
// reference has distinct statistics for every (channel, bin), and three channels exercise the
// partial eight-thread group. Values near one expose an unintended initial rounding to F16.
void check_audio_latent_in(runtime::Gpu& gpu, const VaeKernels& kernels, DType dtype,
                           bool token_major) {
    constexpr std::int64_t C = 3, T = 2, M = 5;
    std::vector<float> source(C * T * M);
    std::vector<float> statistics(2 * C * M);
    for (std::int64_t c = 0; c < C; ++c) {
        for (std::int64_t m = 0; m < M; ++m) {
            const auto feature = static_cast<std::size_t>(c * M + m);
            const float scale = static_cast<float>(1 << c);
            statistics[feature] = scale;
            statistics[C * M + feature] = -scale + static_cast<float>(m) / 16.0f;
            for (std::int64_t t = 0; t < T; ++t) {
                source[static_cast<std::size_t>((c * T + t) * M + m)] =
                    1.0003f + static_cast<float>(t) / 8.0f + static_cast<float>(c) / 32.0f +
                    static_cast<float>(m) / 128.0f;
            }
        }
    }
    std::vector<float> stored(source.size());
    std::vector<double> rounded(source.size());
    for (std::int64_t c = 0; c < C; ++c) {
        for (std::int64_t t = 0; t < T; ++t) {
            for (std::int64_t m = 0; m < M; ++m) {
                const auto index = static_cast<std::size_t>((c * T + t) * M + m);
                const auto destination =
                    token_major ? static_cast<std::size_t>((t * C + c) * M + m) : index;
                stored[destination] = source[index];
                rounded[index] = dtype == DType::bf16 ? from_bf16(to_bf16(source[index]))
                                 : dtype == DType::f16
                                     ? static_cast<float>(static_cast<_Float16>(source[index]))
                                     : source[index];
            }
        }
    }
    Buffer latent_buffer;
    if (dtype == DType::bf16) {
        std::vector<std::uint16_t> bits(stored.size());
        std::ranges::transform(stored, bits.begin(), to_bf16);
        latent_buffer = upload(gpu, bits, "audio latent");
    } else if (dtype == DType::f16) {
        std::vector<_Float16> halves(stored.size());
        std::ranges::transform(stored, halves.begin(),
                               [](float value) { return static_cast<_Float16>(value); });
        latent_buffer = upload(gpu, halves, "audio latent");
    } else {
        latent_buffer = upload(gpu, stored, "audio latent");
    }
    Buffer statistics_buffer = upload(gpu, statistics, "audio statistics");
    Buffer out_buffer = nan_buffer(gpu, source.size(), "audio latent output");
    const TensorView latent =
        token_major
            ? ltx2::audio_channels_first_view(runtime::view(latent_buffer, dtype, {T, C * M}), C, M)
            : runtime::view(latent_buffer, dtype, {C, T, M});
    runtime::CommandBuffer commands = gpu.begin("audio latent in");
    ltx2::encode_audio_latent_in(kernels, commands, latent,
                                 runtime::view(statistics_buffer, DType::f32, {2, C * M}),
                                 runtime::view(out_buffer, DType::f16, {1, T, M, C}));
    gpu.wait(gpu.commit(commands));

    std::vector<double> exact(source.size());
    for (std::int64_t t = 0; t < T; ++t) {
        for (std::int64_t m = 0; m < M; ++m) {
            for (std::int64_t c = 0; c < C; ++c) {
                const auto feature = static_cast<std::size_t>(c * M + m);
                exact[static_cast<std::size_t>((t * M + m) * C + c)] =
                    rounded[static_cast<std::size_t>((c * T + t) * M + m)] *
                        static_cast<double>(statistics[feature]) +
                    static_cast<double>(statistics[C * M + feature]);
            }
        }
    }
    const test::Fp16Agreement agreement = test::compare_fp16(
        out_buffer.bytes().subspan(0, exact.size() * sizeof(_Float16)).values<_Float16>(), exact);
    const std::string name = std::string("audio latent in, ") +
                             std::string(runtime::dtype_name(dtype)) +
                             (token_major ? ", token-major" : ", channels-first");
    std::print("{}: worst error {:.3f} of the tolerance\n", name, agreement.worst);
    KINOMTL_EXPECT(agreement.all_finite && agreement.worst <= 1.0,
                   name + ": element " + std::to_string(agreement.worst_index) + " is wrong");
}

// The audio encoder's means, [1, T, M, C] FP32, normalized into a token-major latent [T, C * M]:
// each element (x - mean) / std of its feature c * M + m, within one FP16 rounding of the exact
// value; then the latent denormalized again by encode_audio_latent_in, read through
// audio_channels_first_view, gives back each mean within the rounding of the latent, so the two
// order the features alike. Statistics far from zero and one, so a swapped std and mean shows.
void check_audio_latent_out(runtime::Gpu& gpu, const VaeKernels& kernels) {
    constexpr std::int64_t C = 3, T = 4, M = 5;
    std::mt19937_64 generator(41);
    std::normal_distribution<float> normal(0.0f, 2.0f);
    std::vector<float> means(T * M * C);
    for (float& value : means) {
        value = normal(generator);
    }
    std::vector<float> statistics(2 * C * M);
    for (std::int64_t feature = 0; feature < C * M; ++feature) {
        statistics[static_cast<std::size_t>(feature)] =
            0.25f + 0.125f * static_cast<float>(feature);
        statistics[static_cast<std::size_t>(C * M + feature)] =
            3.0f - 0.375f * static_cast<float>(feature);
    }
    Buffer means_buffer = upload(gpu, means, "audio means");
    Buffer statistics_buffer = upload(gpu, statistics, "audio statistics");
    // A row to spare, for a latent of the wrong frames below.
    Buffer latent_buffer =
        nan_buffer(gpu, static_cast<std::size_t>((T + 1) * C * M), "audio latent");
    Buffer back_buffer = nan_buffer(gpu, means.size(), "audio means again");
    const TensorView stats = runtime::view(statistics_buffer, DType::f32, {2, C * M});
    const TensorView latent = runtime::view(latent_buffer, DType::f16, {T, C * M});
    runtime::CommandBuffer commands = gpu.begin("audio latent out");
    ltx2::encode_audio_latent_out(
        kernels, commands, runtime::view(means_buffer, DType::f32, {1, T, M, C}), stats, latent);
    ltx2::encode_audio_latent_in(kernels, commands, ltx2::audio_channels_first_view(latent, C, M),
                                 stats, runtime::view(back_buffer, DType::f16, {1, T, M, C}));
    gpu.wait(gpu.commit(commands));
    const auto tokens = latent_buffer.bytes().values<_Float16>();
    std::vector<double> exact(static_cast<std::size_t>(T * C * M));
    std::vector<double> back(means.size());
    for (std::int64_t t = 0; t < T; ++t) {
        for (std::int64_t c = 0; c < C; ++c) {
            for (std::int64_t m = 0; m < M; ++m) {
                const auto feature = static_cast<std::size_t>(c * M + m);
                const auto token = static_cast<std::size_t>(t * C * M) + feature;
                const auto pixel = static_cast<std::size_t>((t * M + m) * C + c);
                exact[token] = (static_cast<double>(means[pixel]) - statistics[C * M + feature]) /
                               statistics[feature];
                back[pixel] = static_cast<double>(tokens[token]) * statistics[feature] +
                              statistics[C * M + feature];
            }
        }
    }
    const test::Fp16Agreement agreement = test::compare_fp16(
        latent_buffer.bytes().subspan(0, exact.size() * 2).values<_Float16>(), exact);
    const test::Fp16Agreement again = test::compare_fp16(
        back_buffer.bytes().subspan(0, back.size() * 2).values<_Float16>(), back);
    std::print("audio latent out: worst error {:.3f} of the tolerance; back in, {:.3f}\n",
               agreement.worst, again.worst);
    KINOMTL_EXPECT(
        agreement.all_finite && agreement.worst <= 1.0,
        "audio latent out: element " + std::to_string(agreement.worst_index) + " is wrong");
    KINOMTL_EXPECT(again.all_finite && again.worst <= 1.0, "audio latent out, then in: element " +
                                                               std::to_string(again.worst_index) +
                                                               " is not its mean");
    const auto out = [&](const TensorView& in, const TensorView& to) {
        return test::refused([&] {
            runtime::CommandBuffer refused = gpu.begin("audio latent out admission");
            ltx2::encode_audio_latent_out(kernels, refused, in, stats, to);
        });
    };
    KINOMTL_EXPECT(out(runtime::view(means_buffer, DType::f32, {1, T, M, C}),
                       runtime::view(latent_buffer, DType::f16, {T + 1, C * M})) &&
                       out(runtime::view(means_buffer, DType::f32, {T, M, C, 1}), latent) &&
                       out(runtime::view(latent_buffer, DType::f16, {1, T, M, C}), latent),
                   "audio latent out: a latent of other frames, means of another shape or type "
                   "were accepted");
}

using test::refused;

// Admission tests never submit, even when a regressed guard accepts malformed metadata.
template <class Encode>
bool refused_encode(runtime::Gpu& gpu, const Encode& encode) {
    return refused([&] {
        runtime::CommandBuffer commands = gpu.begin("VAE admission");
        encode(commands);
    });
}

TensorView shifted(TensorView view, std::uint64_t bytes) {
    view.address += bytes;
    return view;
}

void check_layout_refusals(runtime::Gpu& gpu) {
    constexpr auto maximum = std::numeric_limits<std::int64_t>::max();
    Buffer buffer = gpu.new_buffer(256, Storage::gpu_only, Residency::activations, "VAE views");
    const TensorView video = runtime::view(buffer, DType::f16, {4, 2, 2, 3});
    const TensorView video_tokens = runtime::view(buffer, DType::f16, {12, 4});
    KINOMTL_EXPECT(ltx2::readable_latent(video) &&
                       ltx2::readable_latent(ltx2::channels_first_view(video_tokens, 2, 2, 3)),
                   "video: dense and token-major layouts must remain readable");
    for (const auto extent : {std::int64_t{0}, std::int64_t{-1}, maximum}) {
        TensorView bad = video;
        bad.shape[1] = extent;
        KINOMTL_EXPECT(!ltx2::readable_latent(bad),
                       "video: a nonpositive or overflowing frame extent was readable");
    }
    TensorView bad_video = video;
    bad_video.shape[0] = maximum;
    KINOMTL_EXPECT(!ltx2::readable_latent(bad_video),
                   "video: overflowing channels times pixels were readable");
    bad_video = video;
    ++bad_video.strides[2];
    KINOMTL_EXPECT(!ltx2::readable_latent(bad_video), "video: a gapped row was readable");
    KINOMTL_EXPECT(refused([&] { (void)ltx2::channels_first_view(video_tokens, maximum, 2, 1); }),
                   "video: an overflowing token count was accepted");
    const TensorView empty_tokens = runtime::view(buffer, DType::f16, {0, 2});
    KINOMTL_EXPECT(refused([&] { (void)ltx2::channels_first_view(empty_tokens, 0, maximum, 1); }),
                   "video: a zero-frame view still needs representable frame strides");

    const TensorView audio = runtime::view(buffer, DType::f16, {4, 2, 3});
    const TensorView audio_tokens = runtime::view(buffer, DType::f16, {2, 12});
    KINOMTL_EXPECT(
        ltx2::readable_audio_latent(audio) &&
            ltx2::readable_audio_latent(ltx2::audio_channels_first_view(audio_tokens, 4, 3)),
        "audio: dense and token-major layouts must remain readable");
    for (const auto extent : {std::int64_t{0}, std::int64_t{-1}, maximum}) {
        TensorView bad = audio;
        bad.shape[1] = extent;
        KINOMTL_EXPECT(!ltx2::readable_audio_latent(bad),
                       "audio: a nonpositive or overflowing frame extent was readable");
    }
    TensorView bad_audio = audio;
    bad_audio.shape[0] = maximum;
    KINOMTL_EXPECT(!ltx2::readable_audio_latent(bad_audio),
                   "audio: overflowing channels times bins were readable");
    bad_audio = audio;
    ++bad_audio.strides[1];
    KINOMTL_EXPECT(!ltx2::readable_audio_latent(bad_audio), "audio: a gapped frame was readable");
    KINOMTL_EXPECT(
        refused([&] { (void)ltx2::audio_channels_first_view(audio_tokens, maximum, 2); }),
        "audio: an overflowing feature count was accepted");
}

void check_encode_refusals(runtime::Gpu& gpu, const VaeKernels& kernels) {
    Buffer source = gpu.new_buffer(256, Storage::gpu_only, Residency::activations, "VAE source");
    Buffer statistics =
        gpu.new_buffer(256, Storage::gpu_only, Residency::activations, "VAE statistics");
    Buffer output = gpu.new_buffer(256, Storage::gpu_only, Residency::activations, "VAE output");
    const auto video = [&](const TensorView& input, std::int64_t first, const TensorView& stats,
                           const TensorView& out) {
        return refused_encode(gpu, [&](runtime::CommandBuffer& commands) {
            ltx2::encode_latent_in(kernels, commands, input, first, stats, out);
        });
    };
    const auto audio = [&](const TensorView& input, const TensorView& stats,
                           const TensorView& out) {
        return refused_encode(gpu, [&](runtime::CommandBuffer& commands) {
            ltx2::encode_audio_latent_in(kernels, commands, input, stats, out);
        });
    };
    const TensorView video_stats = runtime::view(statistics, DType::f32, {2, 4});
    const TensorView video_out = runtime::view(output, DType::f16, {1, 2, 3, 4});
    const TensorView audio_stats = runtime::view(statistics, DType::f32, {2, 12});
    const TensorView audio_out = runtime::view(output, DType::f16, {1, 2, 3, 4});
    for (const DType dtype : {DType::f16, DType::bf16, DType::f32}) {
        const TensorView video_in = runtime::view(source, dtype, {4, 2, 2, 3});
        const TensorView audio_in = runtime::view(source, dtype, {4, 2, 3});
        const auto alignment = runtime::dtype_size(dtype);
        KINOMTL_EXPECT(
            !video(shifted(video_in, alignment), 1, shifted(video_stats, 4), shifted(video_out, 2)),
            "video: scalar-aligned views at the last frame must be accepted");
        KINOMTL_EXPECT(video(shifted(video_in, alignment / 2), 0, video_stats, video_out),
                       "video: a misaligned latent was accepted");
        KINOMTL_EXPECT(
            !audio(shifted(audio_in, alignment), shifted(audio_stats, 4), shifted(audio_out, 2)),
            "audio: scalar-aligned views must be accepted");
        KINOMTL_EXPECT(audio(shifted(audio_in, alignment / 2), audio_stats, audio_out),
                       "audio: a misaligned latent was accepted");
    }
    const TensorView video_in = runtime::view(source, DType::f16, {4, 2, 2, 3});
    const TensorView audio_in = runtime::view(source, DType::f16, {4, 2, 3});
    KINOMTL_EXPECT(video(video_in, 0, shifted(video_stats, 2), video_out),
                   "video: misaligned statistics were accepted");
    KINOMTL_EXPECT(video(video_in, 0, video_stats, shifted(video_out, 1)),
                   "video: a misaligned output was accepted");
    KINOMTL_EXPECT(audio(audio_in, shifted(audio_stats, 2), audio_out),
                   "audio: misaligned statistics were accepted");
    KINOMTL_EXPECT(audio(audio_in, audio_stats, shifted(audio_out, 1)),
                   "audio: a misaligned output was accepted");
    for (const auto first :
         {std::int64_t{-1}, std::int64_t{2}, std::numeric_limits<std::int64_t>::max()}) {
        KINOMTL_EXPECT(video(video_in, first, video_stats, video_out),
                       "video: an invalid or overflowing frame range was accepted");
    }

    const auto normalize = [&](const TensorView& input, const TensorView& stats,
                               const TensorView& out) {
        return refused_encode(gpu, [&](runtime::CommandBuffer& commands) {
            ltx2::encode_latent_out(kernels, commands, input, stats, out);
        });
    };
    const TensorView rows = runtime::view(source, DType::f16, {2, 4});
    const TensorView out_rows = runtime::view(output, DType::f16, {2, 4});
    KINOMTL_EXPECT(!normalize(shifted(rows, 8), shifted(video_stats, 16), shifted(out_rows, 8)),
                   "normalization: half4/float4 alignment must be sufficient");
    KINOMTL_EXPECT(normalize(shifted(rows, 2), video_stats, out_rows),
                   "normalization: a scalar-aligned input without half4 alignment was accepted");
    KINOMTL_EXPECT(
        normalize(rows, shifted(video_stats, 4), out_rows),
        "normalization: scalar-aligned statistics without float4 alignment were accepted");
    KINOMTL_EXPECT(normalize(rows, video_stats, shifted(out_rows, 2)),
                   "normalization: a scalar-aligned output without half4 alignment was accepted");

    const auto blend = [&](const TensorView& first, const TensorView& second,
                           const TensorView& weights, const TensorView& out) {
        return refused_encode(gpu, [&](runtime::CommandBuffer& commands) {
            ltx2::encode_blend_frames(kernels, commands, first, second, weights, out);
        });
    };
    const TensorView weights = runtime::view(statistics, DType::f32, {2, 2});
    KINOMTL_EXPECT(
        !blend(shifted(rows, 2), shifted(rows, 18), shifted(weights, 4), shifted(out_rows, 2)),
        "blend: scalar alignment must be sufficient");
    KINOMTL_EXPECT(blend(shifted(rows, 1), rows, weights, out_rows),
                   "blend: a misaligned first input was accepted");
    KINOMTL_EXPECT(blend(rows, shifted(rows, 1), weights, out_rows),
                   "blend: a misaligned second input was accepted");
    KINOMTL_EXPECT(blend(rows, rows, shifted(weights, 2), out_rows),
                   "blend: misaligned float weights were accepted");
    KINOMTL_EXPECT(blend(rows, rows, weights, shifted(out_rows, 1)),
                   "blend: a misaligned output was accepted");

    const auto spatial = [&](const TensorView& input, const ChannelPlacement& placement,
                             const TensorView& out) {
        return refused_encode(gpu, [&](runtime::CommandBuffer& commands) {
            ltx2::encode_space_to_depth_mean(kernels, commands, input, placement, out);
        });
    };
    const ChannelPlacement placement = ChannelPlacement::space_to_depth(1, 2, 2);
    const TensorView spatial_in = runtime::view(source, DType::f16, {1, 2, 2, 4});
    for (const DType dtype : {DType::f16, DType::f32}) {
        const TensorView spatial_out = runtime::view(output, dtype, {1, 1, 1, 4});
        const auto alignment = runtime::dtype_size(dtype);
        KINOMTL_EXPECT(!spatial(shifted(spatial_in, 2), placement, shifted(spatial_out, alignment)),
                       "space-to-depth mean: scalar alignment must be sufficient");
        KINOMTL_EXPECT(spatial(shifted(spatial_in, 1), placement, spatial_out),
                       "space-to-depth mean: a misaligned input was accepted");
        KINOMTL_EXPECT(spatial(spatial_in, placement, shifted(spatial_out, alignment / 2)),
                       "space-to-depth mean: a misaligned output was accepted");
    }

    // These views describe huge counts over the same fixed 256-byte buffers. Only host admission
    // runs, and refused_encode never submits even if a count guard is accidentally removed.
    constexpr std::int64_t beyond_u32 = std::int64_t{1} << 32;
    const TensorView large_video = ltx2::channels_first_view(
        TensorView::dense(DType::f16, std::array<std::int64_t, 2>{beyond_u32, 1},
                          source.gpu_address(), {}),
        65536, 65536, 1);
    const TensorView large_video_out = TensorView::dense(
        DType::f16, std::array<std::int64_t, 4>{65536, 65536, 1, 1}, output.gpu_address(), {});
    const TensorView one_stat = runtime::view(statistics, DType::f32, {2, 1});
    KINOMTL_EXPECT(video(large_video, 0, one_stat, large_video_out),
                   "video: frames times rows must fit the dispatch's 32-bit extent");
    const TensorView large_audio = TensorView::dense(
        DType::f16, std::array<std::int64_t, 3>{2, 65536, 32768}, source.gpu_address(), {});
    const TensorView large_audio_stats = TensorView::dense(
        DType::f32, std::array<std::int64_t, 2>{2, 65536}, statistics.gpu_address(), {});
    const TensorView large_audio_out = TensorView::dense(
        DType::f16, std::array<std::int64_t, 4>{1, 65536, 32768, 2}, output.gpu_address(), {});
    KINOMTL_EXPECT(audio(large_audio, large_audio_stats, large_audio_out),
                   "audio: an element count above 32-bit indexing was accepted");
    const TensorView large_spatial = TensorView::dense(
        DType::f16, std::array<std::int64_t, 4>{1, beyond_u32 / 2, 2, 1}, source.gpu_address(), {});
    const TensorView large_spatial_out = TensorView::dense(
        DType::f16, std::array<std::int64_t, 4>{1, beyond_u32 / 4, 1, 4}, output.gpu_address(), {});
    KINOMTL_EXPECT(spatial(large_spatial, placement, large_spatial_out),
                   "space-to-depth mean: a frame above 32-bit offsets was accepted");

    const auto phases = [&](const TensorView& weight, const TensorView& out) {
        return refused_encode(gpu, [&](runtime::CommandBuffer& commands) {
            ltx2::encode_causal_upsample_phases(kernels, commands, weight, out);
        });
    };
    const TensorView phase_weight = runtime::view(source, DType::bf16, {1, 1, 3, 3});
    const TensorView phase_out = runtime::view(output, DType::f32, {4, 1, 3, 3});
    KINOMTL_EXPECT(!phases(phase_weight, phase_out), "upsample phases: a fitting pair was refused");
    KINOMTL_EXPECT(phases(runtime::view(source, DType::bf16, {1, 1, 3, 2}), phase_out),
                   "upsample phases: a weight that is not 3x3 was accepted");
    KINOMTL_EXPECT(phases(phase_weight, runtime::view(output, DType::f32, {3, 1, 3, 3})),
                   "upsample phases: phases of the wrong channels were accepted");
    KINOMTL_EXPECT(phases(phase_weight, runtime::view(output, DType::f16, {4, 1, 3, 3})),
                   "upsample phases: FP16 phases were accepted");
    KINOMTL_EXPECT(phases(shifted(runtime::view(source, DType::f32, {1, 1, 3, 3}), 2), phase_out),
                   "upsample phases: a misaligned weight was accepted");
}

}  // namespace

int main() {
    return kinomtl::test::run("vae", [] {
        runtime::Gpu gpu;
        const VaeKernels kernels(gpu);
        check_causal_upsample(gpu, kernels, 12);
        check_upsample_phases(gpu, kernels);
        check_latent_in(gpu, kernels, DType::bf16, false, 24);
        check_latent_in(gpu, kernels, DType::f32, false, 25);
        check_latent_in(gpu, kernels, DType::f16, true, 29);
        check_latent_in(gpu, kernels, DType::bf16, true, 30);
        check_latent_out(gpu, kernels, 32);
        check_blend(gpu, kernels);
        check_audio_latent_in(gpu, kernels, DType::f16, false);
        check_audio_latent_in(gpu, kernels, DType::f16, true);
        check_audio_latent_in(gpu, kernels, DType::f32, false);
        check_audio_latent_in(gpu, kernels, DType::f32, true);
        check_audio_latent_in(gpu, kernels, DType::bf16, false);
        check_audio_latent_in(gpu, kernels, DType::bf16, true);
        check_audio_latent_out(gpu, kernels);
        check_layout_refusals(gpu);
        check_encode_refusals(gpu, kernels);
    });
}
