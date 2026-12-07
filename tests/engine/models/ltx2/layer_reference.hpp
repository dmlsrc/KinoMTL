// The layers the LTX model tests check ports against, in double precision: a linear layer whose
// weight is rounded to FP16 as the bind keeps it, and RMSNorm over rows. Each test states its own
// model's epsilon and weight rounding.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "tests/support/numeric.hpp"

namespace kinomtl::test {

// x W^T over `rows` rows of `x`, W [out, in] rounded to FP16, plus `bias` [out] when there is one,
// each sum begun at the bias and taken in order.
inline std::vector<double> linear_fp16(const std::vector<double>& x, std::int64_t rows,
                                       const std::vector<double>& weight,
                                       const std::vector<double>* bias = nullptr) {
    const auto in = static_cast<std::int64_t>(x.size()) / rows;
    const auto out = static_cast<std::int64_t>(weight.size()) / in;
    std::vector<double> y(static_cast<std::size_t>(rows * out));
    std::vector<double> column(static_cast<std::size_t>(in));
    for (std::int64_t n = 0; n < out; ++n) {
        for (std::int64_t k = 0; k < in; ++k) {
            column[static_cast<std::size_t>(k)] =
                fp16(weight[static_cast<std::size_t>(n * in + k)]);
        }
        const double b = bias == nullptr ? 0.0 : (*bias)[static_cast<std::size_t>(n)];
        for (std::int64_t r = 0; r < rows; ++r) {
            double sum = b;
            for (std::int64_t k = 0; k < in; ++k) {
                sum +=
                    x[static_cast<std::size_t>(r * in + k)] * column[static_cast<std::size_t>(k)];
            }
            y[static_cast<std::size_t>(r * out + n)] = sum;
        }
    }
    return y;
}

// RMSNorm over rows of `width` with `eps`, times the weight plus `offset` when there is one, that
// factor rounded to FP16 when `fp16_weight`.
inline std::vector<double> rms_rows(const std::vector<double>& x, std::int64_t width, double eps,
                                    const std::vector<double>* weight, double offset,
                                    bool fp16_weight) {
    const auto rows = static_cast<std::int64_t>(x.size()) / width;
    std::vector<double> y(x.size());
    for (std::int64_t r = 0; r < rows; ++r) {
        double squares = 0.0;
        for (std::int64_t n = 0; n < width; ++n) {
            const double value = x[static_cast<std::size_t>(r * width + n)];
            squares += value * value;
        }
        const double inverse = 1.0 / std::sqrt(squares / static_cast<double>(width) + eps);
        for (std::int64_t n = 0; n < width; ++n) {
            const auto i = static_cast<std::size_t>(r * width + n);
            double w = weight == nullptr ? 1.0 : (*weight)[static_cast<std::size_t>(n)] + offset;
            w = fp16_weight ? fp16(w) : w;
            y[i] = x[i] * inverse * w;
        }
    }
    return y;
}

}  // namespace kinomtl::test
