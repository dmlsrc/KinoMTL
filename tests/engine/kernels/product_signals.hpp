// Signals for the tests of the product kernels and the layers on them: a time-major signal of
// normal values on the GPU with the exact values it holds, an output filled with NaN whose guard
// rows must stay so, a BF16 weight as a checkpoint stores it with the values a product reads, the
// check of an output against exact values within an FP32 sum's tolerance.
#pragma once

#include <cmath>
#include <cstdint>
#include <print>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace kinomtl::test {

inline constexpr std::uint16_t kHalfNan = 0x7E00;
inline constexpr std::uint32_t kFloatNan = 0x7FC00000;

// The worst error an FP32 sum may make, relative to the sum of its terms' magnitudes: far above
// what any summation order of these few hundred terms reaches, far below a wrong tap, row or
// channel, which is off by a whole term.
inline constexpr double kSumTolerance = 1.0 / 65536.0;

// A signal on the GPU and the exact values it holds.
struct HostSignal {
    runtime::Buffer buffer;
    runtime::Signal signal;
    std::vector<double> values;
};

// Copies values into an existing signal's rows, as a residual the output starts from.
inline void fill_rows(HostSignal& host, float stddev, std::uint64_t seed) {
    std::mt19937_64 generator(seed);
    std::normal_distribution<float> normal(0.0f, stddev);
    const auto count = static_cast<std::size_t>(host.signal.length * host.signal.channels);
    host.values.resize(count);
    for (std::size_t index = 0; index < count; ++index) {
        const float value = normal(generator);
        if (host.signal.dtype == runtime::DType::f16) {
            const auto half = static_cast<_Float16>(value);
            host.signal.host.store<_Float16>(index, half);
            host.values[index] = static_cast<double>(half);
        } else {
            host.signal.host.store<float>(index, value);
            host.values[index] = static_cast<double>(value);
        }
    }
}

// A signal of `length` rows of normal values, stored in `dtype`, with zero guard rows; or, with
// `nan_fill`, every byte guards included NaN, for an output.
inline HostSignal make_signal(runtime::Gpu& gpu, runtime::DType dtype, std::int64_t length,
                              std::int64_t channels, std::int64_t guard, float stddev,
                              std::uint64_t seed, bool nan_fill = false) {
    HostSignal host;
    host.buffer =
        gpu.new_buffer(runtime::Signal::bytes(dtype, length, channels, guard),
                       runtime::Storage::shared, runtime::Residency::activations, "signal");
    host.signal = runtime::Signal::in(host.buffer, dtype, length, channels, guard);
    const auto total = static_cast<std::size_t>((length + 2 * guard) * channels);
    if (dtype == runtime::DType::f16) {
        for (std::size_t index = 0; index < total; ++index) {
            host.buffer.bytes().store<std::uint16_t>(index, nan_fill ? kHalfNan : std::uint16_t{0});
        }
    } else {
        for (std::size_t index = 0; index < total; ++index) {
            host.buffer.bytes().store<std::uint32_t>(index, nan_fill ? kFloatNan : 0u);
        }
    }
    if (nan_fill) {
        return host;
    }
    fill_rows(host, stddev, seed);
    return host;
}

inline double read_row_value(const runtime::Signal& signal, std::size_t index) {
    return signal.dtype == runtime::DType::f16
               ? static_cast<double>(signal.host.load<_Float16>(index))
               : static_cast<double>(signal.host.load<float>(index));
}

// Whether every guard element of an output still holds the NaN it was filled with.
inline bool guards_untouched(const runtime::Signal& signal, runtime::HostBytes storage) {
    const std::int64_t guard_elements = signal.guard * signal.channels;
    const std::int64_t row_elements = signal.length * signal.channels;
    if (signal.dtype == runtime::DType::f16) {
        const auto rows = storage.values<std::uint16_t>();
        for (std::int64_t i = 1; i <= guard_elements; ++i) {
            if (rows[guard_elements - i] != kHalfNan ||
                rows[guard_elements + row_elements + i - 1] != kHalfNan) {
                return false;
            }
        }
    } else {
        const auto rows = storage.values<std::uint32_t>();
        for (std::int64_t i = 1; i <= guard_elements; ++i) {
            if (rows[guard_elements - i] != kFloatNan ||
                rows[guard_elements + row_elements + i - 1] != kFloatNan) {
                return false;
            }
        }
    }
    return true;
}

// A BF16 weight as the checkpoint stores it, and the values the product reads: the same in F32,
// rounded to FP16 in F16.
struct Weight {
    runtime::Buffer buffer;
    Stored stored;
    std::vector<double> read;
};

inline Weight make_weight(runtime::Gpu& gpu, std::size_t count, float stddev, runtime::DType kept,
                          std::uint64_t seed) {
    Weight weight;
    weight.stored = normal_values(count, stddev, runtime::DType::bf16, seed);
    weight.buffer =
        gpu.new_buffer(count * 2, runtime::Storage::shared, runtime::Residency::weights, "weight");
    weight.buffer.bytes().copy_from(std::as_bytes(std::span(weight.stored.bits)).first(count * 2));
    weight.read = weight.stored.values;
    if (kept == runtime::DType::f16) {
        for (double& value : weight.read) {
            value = static_cast<double>(static_cast<_Float16>(value));
        }
    }
    return weight;
}

// Checks each output element against the exact value within the sum's tolerance, the epilogue's
// FP32 arithmetic and the output's rounding.
inline void expect_close(const std::string& name, const runtime::Signal& output,
                         const runtime::Buffer& storage, const std::vector<double>& exact,
                         const std::vector<double>& magnitude) {
    const double rounding = output.dtype == runtime::DType::f16 ? 1.0 / 2048.0 : 1.0 / 8388608.0;
    double worst = 0.0;
    std::size_t worst_index = 0;
    bool finite = true;
    for (std::size_t index = 0; index < exact.size(); ++index) {
        const double value = read_row_value(output, index);
        finite = finite && std::isfinite(value);
        const double bound =
            kSumTolerance * magnitude[index] + rounding * std::fabs(exact[index]) + 1e-30;
        const double ratio = std::fabs(value - exact[index]) / bound;
        if (!(ratio <= worst)) {
            worst = ratio;
            worst_index = index;
        }
    }
    std::print("{}: worst error {:.3g} of the bound (element {:d})\n", name.c_str(), worst,
               worst_index);
    KINOMTL_EXPECT(finite, name + ": an output is not finite");
    KINOMTL_EXPECT(worst <= 1.0, name + ": element " + std::to_string(worst_index) + " is " +
                                     std::to_string(read_row_value(output, worst_index)) +
                                     ", not " + std::to_string(exact[worst_index]));
    KINOMTL_EXPECT(guards_untouched(output, storage.bytes()),
                   name + ": a guard row of the output was written");
}

inline double silu_exact(double x) { return x / (1.0 + std::exp(-x)); }

}  // namespace kinomtl::test
