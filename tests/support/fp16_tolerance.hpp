// The tolerance an FP16 result must meet against an exact one: half the spacing of FP16 values
// around each exact value, and the stated bound of 1.125 of them; an FP16 attention output's
// bounds; and the worst error of elements each held to a bound of its own.
#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <print>
#include <ranges>
#include <source_location>
#include <span>
#include <string>
#include <string_view>

#include "tests/support/harness.hpp"

namespace kinomtl::test {

// Half the spacing of FP16 values around `value`: the most that rounding `value` to FP16 moves it.
inline double fp16_half_spacing(double value) {
    const double magnitude = std::fabs(value);
    if (magnitude < std::ldexp(1.0, -14)) {
        return std::ldexp(1.0, -25);  // subnormals are 2^-24 apart
    }
    return std::ldexp(1.0, std::ilogb(magnitude) - 11);
}

struct Fp16Agreement {
    bool all_finite = true;
    double worst = 0.0;  // the largest error, in units of the tolerance
    std::size_t worst_index = 0;
    double relative_l2 = 0.0;
};

// The stated tolerance: every FP16 element lies within 1.125 half-spacings of the exact value,
// which is the store's rounding plus an eighth for the kernel's FP32 arithmetic. FP16 arithmetic
// anywhere in the kernel, or a dropped or mishandled term, exceeds it by orders of magnitude.
inline constexpr double kFp16Tolerance = 1.125;

template <std::ranges::random_access_range Actual>
    requires std::ranges::sized_range<Actual> &&
             std::same_as<std::ranges::range_value_t<Actual>, _Float16>
Fp16Agreement compare_fp16(const Actual& actual, std::span<const double> exact) {
    Fp16Agreement result;
    if (actual.size() != exact.size()) {
        result.all_finite = false;
        result.worst = std::numeric_limits<double>::infinity();
        return result;
    }
    double error_squares = 0.0;
    double exact_squares = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double value = static_cast<double>(actual[i]);
        if (!std::isfinite(value)) {
            result.all_finite = false;
            result.worst_index = i;
            continue;
        }
        const double error = std::fabs(value - exact[i]);
        const double ratio = error / (kFp16Tolerance * fp16_half_spacing(exact[i]));
        if (ratio > result.worst) {
            result.worst = ratio;
            result.worst_index = i;
        }
        error_squares += error * error;
        exact_squares += exact[i] * exact[i];
    }
    result.relative_l2 = exact_squares > 0.0 ? std::sqrt(error_squares / exact_squares) : 0.0;
    return result;
}

// The bounds of an FP16 attention kernel's output, which scores in FP32 and sums in FP32 with a
// fast exponential. A score, an FP32 dot product of `dims` terms scaled by `scale`, is within a
// generous few units of rounding per term, relative to the sum of the terms' magnitudes `terms`.
inline double attention_score_error(double terms, int dims, double scale) {
    return 8.0 * std::sqrt(static_cast<double>(dims)) * 0x1p-24 * terms * scale;
}

// An output `value` over `keys` keys is within 1.125 half-spacings of the exact value plus,
// relative to the weighted magnitude of the values, `magnitude`: twice the worst score error on the
// weights and twice again on their normalization, and what the fast exponential and the FP32 sums
// add.
inline double attention_bound(double value, double magnitude, double score_error,
                              std::int64_t keys) {
    const double relative =
        4.0 * score_error + 4e-6 + 8.0 * std::sqrt(static_cast<double>(keys)) * 0x1p-24;
    return kFp16Tolerance * fp16_half_spacing(value) + relative * magnitude;
}

// The worst error of elements each held to a bound of its own, in units of that bound, and where
// it falls.
struct BoundAgreement {
    double worst = 0.0;
    std::size_t index = 0;
    bool finite = true;

    void add(std::size_t i, double value, double exact, double bound) {
        finite = finite && std::isfinite(value);
        const double ratio = std::fabs(value - exact) / bound;
        if (!(ratio <= worst)) {
            worst = ratio;
            index = i;
        }
    }
};

// Prints `name`'s worst error and expects every element finite and within its bound, failing at
// the calling line.
inline void expect_agreement(const BoundAgreement& agreement, std::string_view name,
                             std::source_location where = std::source_location::current()) {
    const std::string label(name);
    std::print("{}: worst error {:.3f} of the bound (element {:d})\n", label.c_str(),
               agreement.worst, agreement.index);
    const auto line = static_cast<int>(where.line());
    expect(agreement.finite, label + ": an output is not finite", where.file_name(), line);
    expect(agreement.worst <= 1.0,
           label + ": element " + std::to_string(agreement.index) + " is off by " +
               std::to_string(agreement.worst) + " of its bound",
           where.file_name(), line);
}

}  // namespace kinomtl::test
