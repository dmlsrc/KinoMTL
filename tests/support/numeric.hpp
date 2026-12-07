// Generic numeric helpers for the tests: values stored as BF16 or F16 with their exact doubles,
// an F8 byte's exact value, seeded normal values, a double rounded to FP16, SiLU and GELU's tanh
// form in double, and the deviation of an FP16 result from exact values.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "engine/runtime/tensor.hpp"

namespace kinomtl::test {

using runtime::DType;

// float to BF16, rounding to nearest even.
inline std::uint16_t to_bf16(float value) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

inline double from_bf16(std::uint16_t bits) {
    return static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16));
}

// An F8 byte's exact value: E4M3FN (exponent bias 7, no infinities, the all-ones patterns NaN)
// or E5M2 (an FP16 value's top byte).
inline float f8_value(DType format, std::uint8_t bits) {
    if (format == DType::f8_e5m2) {
        return static_cast<float>(
            std::bit_cast<_Float16>(static_cast<std::uint16_t>(std::uint16_t{bits} << 8)));
    }
    const int exponent = (bits >> 3) & 0xF;
    const int mantissa = bits & 0x7;
    float magnitude = exponent == 0
                          ? std::ldexp(static_cast<float>(mantissa), -9)
                          : std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f, exponent - 7);
    if (exponent == 15 && mantissa == 7) {
        magnitude = std::numeric_limits<float>::quiet_NaN();
    }
    return (bits & 0x80) != 0 ? -magnitude : magnitude;
}

// Values stored in a 16-bit type (BF16 or F16) and their exact doubles.
struct Stored {
    std::vector<std::uint16_t> bits;
    std::vector<double> values;
};

inline Stored normal_values(std::size_t count, float stddev, DType dtype, std::uint64_t seed) {
    std::mt19937_64 generator(seed);
    std::normal_distribution<float> normal(0.0f, stddev);
    Stored stored;
    stored.bits.resize(count);
    stored.values.resize(count);
    for (std::size_t index = 0; index < count; ++index) {
        const float value = normal(generator);
        if (dtype == DType::bf16) {
            stored.bits[index] = to_bf16(value);
            stored.values[index] = from_bf16(stored.bits[index]);
        } else {
            const auto half = static_cast<_Float16>(value);
            stored.bits[index] = std::bit_cast<std::uint16_t>(half);
            stored.values[index] = static_cast<double>(half);
        }
    }
    return stored;
}

// Every one of `stored`'s values set to `value` rounded to BF16.
inline void fill_bf16(Stored& stored, float value) {
    for (std::size_t i = 0; i < stored.bits.size(); ++i) {
        stored.bits[i] = to_bf16(value);
        stored.values[i] = from_bf16(stored.bits[i]);
    }
}

// `value` rounded to FP16 and back, as a weight the bind keeps in FP16.
inline double fp16(double value) { return static_cast<double>(static_cast<_Float16>(value)); }

inline double silu(double value) { return value / (1.0 + std::exp(-value)); }

// GELU's tanh form in double: 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))).
inline double gelu_tanh(double x) {
    const double inner = std::sqrt(2.0 / M_PI) * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + std::tanh(inner));
}

struct Deviation {
    bool finite = true;
    double max_abs = 0.0;  // max |gpu - exact|
    double max_ref = 0.0;  // max |exact|
    double rms = 0.0;      // rms(gpu - exact)
    double ref_rms = 0.0;  // rms(exact)
};

inline Deviation measure(runtime::HostBytes gpu, const std::vector<double>& exact) {
    Deviation error;
    double squares = 0.0, ref_squares = 0.0;
    for (std::size_t index = 0; index < exact.size(); ++index) {
        const double value = static_cast<double>(gpu.load<_Float16>(index));
        if (!std::isfinite(value) || !std::isfinite(exact[index])) {
            error.finite = false;
            continue;
        }
        const double diff = value - exact[index];
        error.max_abs = std::max(error.max_abs, std::fabs(diff));
        error.max_ref = std::max(error.max_ref, std::fabs(exact[index]));
        squares += diff * diff;
        ref_squares += exact[index] * exact[index];
    }
    const auto count = static_cast<double>(exact.size());
    error.rms = std::sqrt(squares / count);
    error.ref_rms = std::sqrt(ref_squares / count);
    return error;
}

}  // namespace kinomtl::test
