// The vocoder kernels on the GPU against CPU loops in double: the alias-free SnakeBeta activation
// at the channel counts that fill, split and underfill a threadgroup, at lengths shorter than one
// threadgroup's rows and longer than several, in FP32 and FP16; the spectrum's magnitude; the
// deinterleave; and the final mix with the skip resampler, whose taps are checked against known
// values, and which writes a sum that is not finite as it is.
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <print>
#include <random>
#include <string>
#include <vector>

#include "engine/models/ltx2/kernels/vocoder.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/engine/models/ltx2/vocoder_reference.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using ltx2::VocoderKernels;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Signal;
using runtime::Storage;
using test::upload;

constexpr std::uint16_t kHalfNan = 0x7E00;
constexpr std::uint32_t kFloatNan = 0x7FC00000;

// A [L][C] signal with NaN guards (an output) or the given rows (an input), and its exact values.
struct HostSignal {
    Buffer buffer;
    Signal signal;
    std::vector<double> values;
};

HostSignal make_signal(runtime::Gpu& gpu, DType dtype, std::int64_t length, std::int64_t channels,
                       std::int64_t guard, const std::vector<float>* rows) {
    HostSignal host;
    host.buffer = gpu.new_buffer(Signal::bytes(dtype, length, channels, guard), Storage::shared,
                                 Residency::activations, "signal");
    host.signal = Signal::in(host.buffer, dtype, length, channels, guard);
    const auto total = static_cast<std::size_t>((length + 2 * guard) * channels);
    if (dtype == DType::f16) {
        for (std::size_t index = 0; index < total; ++index) {
            host.buffer.bytes().store<std::uint16_t>(index, kHalfNan);
        }
    } else {
        for (std::size_t index = 0; index < total; ++index) {
            host.buffer.bytes().store<std::uint32_t>(index, kFloatNan);
        }
    }
    if (rows != nullptr) {
        host.values.resize(rows->size());
        for (std::size_t index = 0; index < rows->size(); ++index) {
            if (dtype == DType::f16) {
                const auto half = static_cast<_Float16>((*rows)[index]);
                host.signal.host.store<_Float16>(index, half);
                host.values[index] = static_cast<double>(half);
            } else {
                host.signal.host.store<float>(index, (*rows)[index]);
                host.values[index] = static_cast<double>((*rows)[index]);
            }
        }
    }
    return host;
}

double value_at(const Signal& signal, std::size_t index) {
    return signal.dtype == DType::f16 ? static_cast<double>(signal.host.load<_Float16>(index))
                                      : static_cast<double>(signal.host.load<float>(index));
}

std::vector<float> normal(std::size_t count, float stddev, std::uint64_t seed) {
    std::mt19937_64 generator(seed);
    std::normal_distribution<float> distribution(0.0f, stddev);
    std::vector<float> values(count);
    for (float& value : values) {
        value = distribution(generator);
    }
    return values;
}

// The activation of a random [L][C] signal with random filters and log-parameters as BigVGAN's
// are, against snake_exact. FP32: within 2^-16 of the output's scale, which the activation's FP32
// arithmetic (a precise sine of values below about 20) stays far inside and a wrong tap,
// position or channel does not. FP16 adds the output's rounding.
void check_snake(runtime::Gpu& gpu, const VocoderKernels& kernels, std::int64_t length,
                 std::int64_t channels, DType in_dtype, DType out_dtype, std::uint64_t seed) {
    const std::vector<float> x = normal(static_cast<std::size_t>(length * channels), 1.0f, seed);
    std::array<double, 12> up{}, down{};
    std::vector<float> filters(24);
    {
        const std::vector<float> taps = normal(24, 0.25f, seed + 1);
        for (std::size_t k = 0; k < 12; ++k) {
            filters[k] = taps[k];
            filters[12 + k] = taps[12 + k];
            up[k] = taps[k];
            down[k] = taps[12 + k];
        }
    }
    const std::vector<float> log_alpha = normal(static_cast<std::size_t>(channels), 0.5f, seed + 2);
    const std::vector<float> log_beta = normal(static_cast<std::size_t>(channels), 0.5f, seed + 3);
    std::vector<float> alpha_exp(log_alpha.size()), beta_eps(log_beta.size());
    std::vector<double> alpha_values(alpha_exp.size()), beta_values(beta_eps.size());
    for (std::size_t c = 0; c < alpha_exp.size(); ++c) {
        alpha_exp[c] = std::exp(log_alpha[c]);
        beta_eps[c] = std::exp(log_beta[c]) + 1e-9f;
        alpha_values[c] = alpha_exp[c];
        beta_values[c] = beta_eps[c];
    }
    Buffer filter_buffer = upload(gpu, filters, "snake filters");
    Buffer alpha_buffer = upload(gpu, alpha_exp, "snake alpha");
    Buffer beta_buffer = upload(gpu, beta_eps, "snake beta");
    HostSignal input = make_signal(gpu, in_dtype, length, channels, 1, &x);
    HostSignal output = make_signal(gpu, out_dtype, length, channels, 1, nullptr);
    const ltx2::SnakeParameters parameters{filter_buffer.gpu_address(),
                                           filter_buffer.gpu_address() + 12 * sizeof(float),
                                           alpha_buffer.gpu_address(), beta_buffer.gpu_address()};
    runtime::CommandBuffer commands = gpu.begin("snake");
    ltx2::encode_snake(kernels, commands, input.signal, output.signal, parameters);
    gpu.wait(gpu.commit(commands));
    const std::vector<double> exact =
        test::snake_exact(input.values, length, channels, up, down, alpha_values, beta_values);
    double scale = 0.0;
    for (double value : exact) {
        scale = std::max(scale, std::fabs(value));
    }
    const double rounding = out_dtype == DType::f16 ? 1.0 / 2048.0 : 0.0;
    double worst = 0.0;
    std::size_t worst_index = 0;
    for (std::size_t index = 0; index < exact.size(); ++index) {
        const double value = value_at(output.signal, index);
        const double bound = scale / 65536.0 + rounding * std::fabs(exact[index]);
        const double ratio = std::fabs(value - exact[index]) / bound;
        if (!(ratio <= worst)) {
            worst = ratio;
            worst_index = index;
        }
    }
    const std::string name = "snake, " + std::to_string(length) + " x " + std::to_string(channels) +
                             ", " + std::string(runtime::dtype_name(in_dtype)) + " to " +
                             std::string(runtime::dtype_name(out_dtype));
    std::print("{}: worst error {:.3g} of the bound (element {:d})\n", name.c_str(), worst,
               worst_index);
    KINOMTL_EXPECT(worst <= 1.0, name + ": element " + std::to_string(worst_index) + " is " +
                                     std::to_string(value_at(output.signal, worst_index)) +
                                     ", not " + std::to_string(exact[worst_index]));
    // The output's guard rows are untouched.
    const std::size_t row = static_cast<std::size_t>(channels);
    bool untouched = true;
    for (std::size_t index = 0; index < row; ++index) {
        const std::size_t after = exact.size() + index;
        if (out_dtype == DType::f16) {
            const auto bits = output.buffer.bytes().values<std::uint16_t>();
            untouched =
                untouched && bits[row - index - 1] == kHalfNan && bits[row + after] == kHalfNan;
        } else {
            const auto bits = output.buffer.bytes().values<std::uint32_t>();
            untouched =
                untouched && bits[row - index - 1] == kFloatNan && bits[row + after] == kFloatNan;
        }
    }
    KINOMTL_EXPECT(untouched, name + ": a guard row of the output was written");
}

// |re + i im| per bin, within an FP32 rounding of the exact value.
void check_magnitude(runtime::Gpu& gpu, const VocoderKernels& kernels) {
    constexpr std::int64_t kRows = 37, kBins = 257;
    const std::vector<float> spectrum = normal(kRows * 2 * kBins, 3.0f, 51);
    Buffer in = upload(gpu, spectrum, "spectrum");
    std::vector<std::uint32_t> nans(kRows * kBins, kFloatNan);
    Buffer out = upload(gpu, nans, "magnitude");
    runtime::CommandBuffer commands = gpu.begin("magnitude");
    ltx2::encode_magnitude(kernels, commands, runtime::view(in, DType::f32, {kRows, 2 * kBins}),
                           runtime::view(out, DType::f32, {kRows, kBins}));
    gpu.wait(gpu.commit(commands));
    double worst = 0.0;
    const auto values = out.bytes().values<float>();
    for (std::int64_t r = 0; r < kRows; ++r) {
        for (std::int64_t b = 0; b < kBins; ++b) {
            const double re = spectrum[static_cast<std::size_t>(r * 2 * kBins + b)];
            const double im = spectrum[static_cast<std::size_t>(r * 2 * kBins + kBins + b)];
            const double exact = std::sqrt(re * re + im * im);
            const double error = std::fabs(static_cast<double>(values[r * kBins + b]) - exact);
            worst = std::max(worst, error / (exact * 2.0 / 8388608.0 + 1e-30));
        }
    }
    std::print("magnitude: worst error {:.3g} of two FP32 roundings\n", worst);
    KINOMTL_EXPECT(worst <= 1.0, "magnitude: an element is wrong");
}

// Each channel of an interleaved signal into its own row, exactly, and nothing past it.
void check_deinterleave(runtime::Gpu& gpu, const VocoderKernels& kernels) {
    constexpr std::int64_t kLength = 1001, kChannels = 2, kStride = 1100;
    const std::vector<float> x = normal(kLength * kChannels, 1.0f, 61);
    HostSignal input = make_signal(gpu, DType::f32, kLength, kChannels, 0, &x);
    std::vector<std::uint32_t> nans(kChannels * kStride, kFloatNan);
    Buffer out = upload(gpu, nans, "deinterleaved");
    runtime::CommandBuffer commands = gpu.begin("deinterleave");
    ltx2::encode_deinterleave(kernels, commands, input.signal, out.gpu_address(), kStride);
    gpu.wait(gpu.commit(commands));
    const auto values = out.bytes().values<float>();
    const auto bits = out.bytes().values<std::uint32_t>();
    bool exact = true;
    for (std::int64_t c = 0; c < kChannels; ++c) {
        for (std::int64_t s = 0; s < kStride; ++s) {
            exact = exact && (s < kLength ? values[c * kStride + s] == x[s * kChannels + c]
                                          : bits[c * kStride + s] == kFloatNan);
        }
    }
    std::print("deinterleave: {}\n", exact ? "exact" : "WRONG");
    KINOMTL_EXPECT(exact, "deinterleave: a sample is misplaced or a stray one written");
}

// The skip resampler's taps against known FP32 values.
void check_skip_taps() {
    const std::array<float, 43> taps = ltx2::skip_resampler_taps();
    struct Known {
        int index;
        float value;
    };
    // Index 21 is the center (sinc 1, window 1: 0.99 / 3); 0 and 42 lie where the window ends.
    constexpr Known kKnown[] = {
        {0, 0x1.07aa7p-116f},  {1, 0x1.2dc01p-114f},  {2, 0x1.f50a8p-115f}, {10, -0x1.262c72p-7f},
        {20, 0x1.16782cp-2f},  {21, 0x1.51eb86p-2f},  {22, 0x1.16782cp-2f}, {35, 0x1.5a335p-9f},
        {41, 0x1.2dc01p-114f}, {42, 0x1.07aa7p-116f},
    };
    bool equal = true;
    for (const Known& known : kKnown) {
        const float value = taps[static_cast<std::size_t>(known.index)];
        // Within one FP32 rounding: both compute in double and round once.
        const bool ok = std::fabs(value - known.value) <= std::fabs(known.value) * 0x1p-23f;
        if (!ok) {
            std::print(stderr, "skip tap {:d}: {:.9g}, not {:.9g}\n", known.index, value,
                       known.value);
        }
        equal = equal && ok;
    }
    std::print("skip resampler taps: {}\n", equal ? "within one rounding" : "WRONG");
    KINOMTL_EXPECT(equal, "the skip resampler's taps differ from the known values");
}

// How the final mix's samples agree with the exact ones: the worst error of a finite sample, in
// 2^-20 units, and whether each sample is finite where the exact one is, else NaN or the same
// infinity. A NaN error fails the class check, not just the comparison with the worst.
struct FinishAgreement {
    double worst = 0.0;
    bool classes = true;
    std::size_t clipped = 0;
    std::size_t not_finite = 0;
};

FinishAgreement compare_finish(const auto& values, const std::vector<double>& exact) {
    FinishAgreement agreement;
    for (std::size_t index = 0; index < exact.size(); ++index) {
        const double value = values[index];
        if (std::isnan(exact[index])) {
            agreement.classes = agreement.classes && std::isnan(value);
            ++agreement.not_finite;
        } else if (std::isinf(exact[index])) {
            agreement.classes = agreement.classes && value == exact[index];
            ++agreement.not_finite;
        } else {
            agreement.classes = agreement.classes && std::isfinite(value);
            const double error = std::fabs(value - exact[index]) * 1048576.0;
            if (!(error <= agreement.worst)) {
                agreement.worst = error;
            }
            agreement.clipped += std::fabs(exact[index]) == 1.0 ? 1 : 0;
        }
    }
    return agreement;
}

// The final mix: 3x resample of a channels-first base plus an interleaved residual, clipped,
// against finish_exact; FP32 within 2^-20 of the scale (43 FP32 products and sums), FP16 residuals
// as stored. Large values exercise the clip. With `not_finite`, three residual samples hold an
// infinity of each sign and a NaN, and the base's channel 1 a NaN at row 200: those three sums and
// the 43 that the NaN's taps reach, samples 579 to 621, are written as they are, for the vocoder's
// finite check.
void check_finish(runtime::Gpu& gpu, const VocoderKernels& kernels, DType residual_dtype,
                  bool not_finite) {
    constexpr std::int64_t kLength = 333, kChannels = 2, kStride = 360, kSamples = 3 * kLength - 7;
    const std::array<float, 43> taps = ltx2::skip_resampler_taps();
    std::vector<float> base = normal(kChannels * kLength, 0.7f, 71);
    std::vector<float> residual = normal(3 * kLength * kChannels, 0.4f, 72);
    if (not_finite) {
        constexpr float kInfinity = std::numeric_limits<float>::infinity();
        residual[10 * kChannels] = kInfinity;
        residual[20 * kChannels + 1] = -kInfinity;
        residual[30 * kChannels] = std::numeric_limits<float>::quiet_NaN();
        base[kLength + 200] = std::numeric_limits<float>::quiet_NaN();
    }
    std::vector<float> base_rows(kChannels * kStride, 0.0f);
    std::vector<double> base_values(base.begin(), base.end());
    for (std::int64_t c = 0; c < kChannels; ++c) {
        for (std::int64_t s = 0; s < kLength; ++s) {
            base_rows[static_cast<std::size_t>(c * kStride + s)] =
                base[static_cast<std::size_t>(c * kLength + s)];
        }
    }
    Buffer base_buffer = upload(gpu, base_rows, "base");
    const std::vector<float> filter(taps.begin(), taps.end());
    Buffer filter_buffer = upload(gpu, filter, "skip taps");
    HostSignal residual_signal =
        make_signal(gpu, residual_dtype, 3 * kLength, kChannels, 0, &residual);
    std::vector<std::uint32_t> nans((kSamples + 1) * kChannels, kFloatNan);
    Buffer out = upload(gpu, nans, "waveform");
    runtime::CommandBuffer commands = gpu.begin("finish");
    ltx2::encode_finish(kernels, commands, base_buffer.gpu_address(), kLength, kStride,
                        filter_buffer.gpu_address(), residual_signal.signal,
                        runtime::view(out, DType::f32, {kSamples, kChannels}));
    gpu.wait(gpu.commit(commands));
    const std::vector<double> exact =
        test::finish_exact(base_values, kLength, kChannels, taps, residual_signal.values, kSamples);
    const FinishAgreement agreement = compare_finish(out.bytes().values<float>(), exact);
    const auto bits = out.bytes().values<std::uint32_t>();
    const bool after =
        bits[kSamples * kChannels] == kFloatNan && bits[kSamples * kChannels + 1] == kFloatNan;
    const std::string name = std::string("finish, ") +
                             std::string(runtime::dtype_name(residual_dtype)) + " residual" +
                             (not_finite ? ", values that are not finite" : "");
    std::print("{}: worst error {:.3g} of 2^-20, {:d} of {:d} clipped, {:d} not finite\n",
               name.c_str(), agreement.worst, agreement.clipped, exact.size(),
               agreement.not_finite);
    KINOMTL_EXPECT(agreement.classes,
                   name + ": a sample is finite where the exact one is not, or the reverse");
    KINOMTL_EXPECT(agreement.worst <= 1.0, name + ": a sample is wrong");
    KINOMTL_EXPECT(agreement.clipped > 0, name + ": the test never clips");
    KINOMTL_EXPECT(agreement.not_finite == (not_finite ? 46u : 0u),
                   name + ": the exact samples that are not finite are not the ones expected");
    KINOMTL_EXPECT(after, name + ": a sample past the end was written");
}

void check_refusals(runtime::Gpu& gpu, const VocoderKernels& kernels) {
    Buffer storage =
        gpu.new_buffer(4096, Storage::shared, Residency::activations, "vocoder refusal storage");
    const auto address = storage.gpu_address();
    const auto signal = [&](DType dtype, std::int64_t length, std::size_t offset) {
        const auto rows = runtime::view(storage, dtype, {length, 2}, offset);
        return Signal{dtype, length, 2, 0, rows.address, rows.host};
    };
    const auto refused = [&](auto&& encode) {
        // Never submit a malformed call, even if a guard admits it.
        runtime::CommandBuffer commands = gpu.begin("vocoder refusal");
        try {
            encode(commands);
        } catch (const Error&) {
            return true;
        }
        return false;
    };
    const ltx2::SnakeParameters parameters{address + 132, address + 196, address + 260,
                                           address + 276};
    const auto snake_refused = [&](const Signal& input, const Signal& output,
                                   const ltx2::SnakeParameters& p) {
        return refused(
            [&](runtime::CommandBuffer& c) { ltx2::encode_snake(kernels, c, input, output, p); });
    };
    for (const DType in_type : {DType::f16, DType::f32}) {
        for (const DType out_type : {DType::f16, DType::f32}) {
            const std::size_t in_alignment = runtime::dtype_size(in_type);
            const std::size_t out_alignment = runtime::dtype_size(out_type);
            const Signal input = signal(in_type, 2, in_alignment);
            const Signal output = signal(out_type, 2, 64 + out_alignment);
            const std::string label = std::string(runtime::dtype_name(in_type)) + " to " +
                                      std::string(runtime::dtype_name(out_type));
            KINOMTL_EXPECT(!snake_refused(input, output, parameters),
                           label + ": scalar-aligned snake signals are admitted");
            KINOMTL_EXPECT(snake_refused(signal(in_type, 2, in_alignment + in_alignment / 2),
                                         output, parameters),
                           label + ": snake input needs scalar alignment");
            KINOMTL_EXPECT(
                snake_refused(input, signal(out_type, 2, 64 + out_alignment + out_alignment / 2),
                              parameters),
                label + ": snake output needs scalar alignment");
        }
    }
    const Signal input = signal(DType::f32, 2, 4);
    const Signal output = signal(DType::f32, 2, 68);
    const std::array members{&ltx2::SnakeParameters::up, &ltx2::SnakeParameters::down,
                             &ltx2::SnakeParameters::alpha, &ltx2::SnakeParameters::beta};
    const std::array names{"upsampler taps", "downsampler taps", "alpha", "beta"};
    for (std::size_t i = 0; i < members.size(); ++i) {
        auto bad = parameters;
        bad.*members[i] += 2;
        KINOMTL_EXPECT(snake_refused(input, output, bad),
                       std::string(names[i]) + " need F32 alignment");
    }
    for (const std::int64_t channels : {0, -1}) {
        Signal bad_input = input, bad_output = output;
        bad_input.channels = bad_output.channels = channels;
        KINOMTL_EXPECT(snake_refused(bad_input, bad_output, parameters),
                       "nonpositive snake channels are refused before lane division");
    }
    // Large cases change only metadata. The fixed allocation above never follows these counts.
    for (const std::int64_t channels : {std::int64_t{1} << 31, std::int64_t{1} << 62}) {
        Signal bad_input = input, bad_output = output;
        bad_input.channels = bad_output.channels = channels;
        KINOMTL_EXPECT(snake_refused(bad_input, bad_output, parameters),
                       "snake length times channels must fit its indexing without overflow");
    }
    Signal long_input = input, long_output = output;
    long_input.channels = long_output.channels = 1;
    long_input.length = long_output.length = std::numeric_limits<std::int32_t>::max() / 2;
    KINOMTL_EXPECT(snake_refused(long_input, long_output, parameters),
                   "doubled snake positions and filter reach must fit signed 32 bits");

    const auto spectrum = runtime::view(storage, DType::f32, {2, 4}, 4);
    const auto magnitude = runtime::view(storage, DType::f32, {2, 2}, 68);
    const auto magnitude_refused = [&](const runtime::TensorView& x, const runtime::TensorView& y) {
        return refused(
            [&](runtime::CommandBuffer& c) { ltx2::encode_magnitude(kernels, c, x, y); });
    };
    KINOMTL_EXPECT(!magnitude_refused(spectrum, magnitude),
                   "magnitude needs only scalar alignment");
    KINOMTL_EXPECT(magnitude_refused(runtime::view(storage, DType::f32, {2, 4}, 6), magnitude),
                   "the spectrum needs F32 alignment");
    KINOMTL_EXPECT(magnitude_refused(spectrum, runtime::view(storage, DType::f32, {2, 2}, 70)),
                   "the magnitude output needs F32 alignment");
    const auto deinterleave_refused = [&](const Signal& x, std::uint64_t out, std::int64_t stride) {
        return refused([&](runtime::CommandBuffer& c) {
            ltx2::encode_deinterleave(kernels, c, x, out, stride);
        });
    };
    KINOMTL_EXPECT(!deinterleave_refused(input, address + 68, 2),
                   "deinterleaving needs only scalar alignment");
    KINOMTL_EXPECT(deinterleave_refused(signal(DType::f32, 2, 6), address + 68, 2),
                   "the interleaved input needs F32 alignment");
    KINOMTL_EXPECT(deinterleave_refused(input, address + 70, 2),
                   "the deinterleaved output needs F32 alignment");
    for (const std::int64_t stride : {std::int64_t{1} << 31, std::int64_t{1} << 62}) {
        KINOMTL_EXPECT(deinterleave_refused(input, address + 68, stride),
                       "channel stride times channels must fit deinterleave indexing");
    }

    struct Finish {
        std::uint64_t base, filter;
        std::int64_t length, stride;
        Signal residual;
        runtime::TensorView output;
    };
    const auto finish_refused = [&](const Finish& f) {
        return refused([&](runtime::CommandBuffer& c) {
            ltx2::encode_finish(kernels, c, f.base, f.length, f.stride, f.filter, f.residual,
                                f.output);
        });
    };
    const Finish valid{address + 4,
                       address + 132,
                       2,
                       2,
                       signal(DType::f32, 6, 324),
                       runtime::view(storage, DType::f32, {5, 2}, 388)};
    for (const DType dtype : {DType::f16, DType::f32}) {
        const std::size_t alignment = runtime::dtype_size(dtype);
        Finish aligned = valid;
        aligned.residual = signal(dtype, 6, 320 + alignment);
        KINOMTL_EXPECT(!finish_refused(aligned), "the final mix needs only scalar alignment");
        Finish bad = aligned;
        bad.residual = signal(dtype, 6, 320 + alignment + alignment / 2);
        KINOMTL_EXPECT(finish_refused(bad), "the final mix residual needs scalar alignment");
    }
    Finish bad = valid;
    bad.base += 2;
    KINOMTL_EXPECT(finish_refused(bad), "the base waveform needs F32 alignment");
    bad = valid;
    bad.filter += 2;
    KINOMTL_EXPECT(finish_refused(bad), "the final mix filter needs F32 alignment");
    bad = valid;
    bad.output = runtime::view(storage, DType::f32, {5, 2}, 390);
    KINOMTL_EXPECT(finish_refused(bad), "the final waveform needs F32 alignment");
    for (const std::int64_t stride : {std::int64_t{1} << 31, std::int64_t{1} << 62}) {
        bad = valid;
        bad.stride = stride;
        KINOMTL_EXPECT(finish_refused(bad),
                       "base stride times channels must fit final mix indexing");
    }
    for (const std::int64_t length : {std::int64_t{1} << 30, std::int64_t{1} << 61}) {
        bad = valid;
        bad.length = bad.stride = length;
        bad.residual.length = 3 * length;  // fits int64; the channel product exceeds 32 or 64 bits
        KINOMTL_EXPECT(finish_refused(bad),
                       "residual length times channels must fit final mix indexing");
    }
    bad = valid;
    bad.length = bad.stride = std::numeric_limits<std::int64_t>::max() / 3 + 1;
    KINOMTL_EXPECT(finish_refused(bad), "three times the base length must not overflow");
}

}  // namespace

int main() {
    return kinomtl::test::run("vocoder_kernels", [] {
        runtime::Gpu gpu;
        const VocoderKernels kernels(gpu);
        // 40 channels: a full block of 32 and a partial one of 8. 24 and 16: one underfilled block
        // of 240 and 256 threads. 5 rows: shorter than the filters' reach on both sides. 300 rows:
        // several blocks of 64, the last partial.
        check_snake(gpu, kernels, 300, 40, DType::f32, DType::f32, 81);
        check_snake(gpu, kernels, 300, 24, DType::f32, DType::f32, 82);
        check_snake(gpu, kernels, 5, 16, DType::f32, DType::f32, 83);
        check_snake(gpu, kernels, 300, 16, DType::f16, DType::f16, 84);
        check_snake(gpu, kernels, 131, 48, DType::f32, DType::f16, 85);
        check_snake(gpu, kernels, 131, 48, DType::f16, DType::f32, 86);
        check_magnitude(gpu, kernels);
        check_deinterleave(gpu, kernels);
        check_skip_taps();
        for (const bool not_finite : {false, true}) {
            check_finish(gpu, kernels, DType::f32, not_finite);
            check_finish(gpu, kernels, DType::f16, not_finite);
        }
        check_refusals(gpu, kernels);
    });
}
