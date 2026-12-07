// CPU references for the 1D convolutions' tests, in double, on time-major signals
// ([rows][channels]): PyTorch's Conv1d and ConvTranspose1d, each value with the sum of the
// magnitudes of its terms, which bounds how far an FP32 sum of products may lie from it.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace kinomtl::test {

// A value and the sum of the magnitudes of the terms that made it, which bounds the rounding of
// any order of FP32 summation.
struct Exact {
    std::vector<double> value;
    std::vector<double> magnitude;
};

// PyTorch's Conv1d with stride 1 and zero padding (k - 1) / 2 * dilation on each side, on x
// [L][CIN] with weight [COUT][CIN][k] and an optional bias: output [L][COUT]. order[c] names the
// weight's input channel for x's column c (empty: the same).
inline Exact conv1d_exact(const std::vector<double>& x, std::int64_t length, std::int64_t in,
                          const std::vector<double>& weight, std::int64_t out, std::int64_t k,
                          int dilation, const std::vector<double>* bias,
                          const std::vector<std::uint32_t>& order = {}) {
    Exact result{std::vector<double>(static_cast<std::size_t>(length * out)),
                 std::vector<double>(static_cast<std::size_t>(length * out))};
    const std::int64_t half = (k - 1) / 2;
    for (std::int64_t u = 0; u < length; ++u) {
        for (std::int64_t n = 0; n < out; ++n) {
            double sum = bias != nullptr ? (*bias)[static_cast<std::size_t>(n)] : 0.0;
            double magnitude = std::fabs(sum);
            for (std::int64_t j = 0; j < k; ++j) {
                const std::int64_t row = u + (j - half) * dilation;
                if (row < 0 || row >= length) {
                    continue;
                }
                for (std::int64_t c = 0; c < in; ++c) {
                    const std::int64_t source =
                        order.empty()
                            ? c
                            : static_cast<std::int64_t>(order[static_cast<std::size_t>(c)]);
                    const double term = x[static_cast<std::size_t>(row * in + c)] *
                                        weight[static_cast<std::size_t>((n * in + source) * k + j)];
                    sum += term;
                    magnitude += std::fabs(term);
                }
            }
            result.value[static_cast<std::size_t>(u * out + n)] = sum;
            result.magnitude[static_cast<std::size_t>(u * out + n)] = magnitude;
        }
    }
    return result;
}

// PyTorch's ConvTranspose1d with stride s and padding p, on x [T][CIN] with weight [CIN][COUT][k]
// and an optional bias: output [(T - 1) s - 2 p + k][COUT], where output row r sums
// x[t] * weight[:, :, j] over t s + j - p = r.
inline Exact conv_transpose1d_exact(const std::vector<double>& x, std::int64_t length,
                                    std::int64_t in, const std::vector<double>& weight,
                                    std::int64_t out, std::int64_t k, int stride, int padding,
                                    const std::vector<double>* bias) {
    const std::int64_t rows = (length - 1) * stride - 2 * padding + k;
    Exact result{std::vector<double>(static_cast<std::size_t>(rows * out), 0.0),
                 std::vector<double>(static_cast<std::size_t>(rows * out), 0.0)};
    for (std::int64_t r = 0; r < rows; ++r) {
        for (std::int64_t n = 0; n < out; ++n) {
            const double b = bias != nullptr ? (*bias)[static_cast<std::size_t>(n)] : 0.0;
            result.value[static_cast<std::size_t>(r * out + n)] = b;
            result.magnitude[static_cast<std::size_t>(r * out + n)] = std::fabs(b);
        }
    }
    for (std::int64_t t = 0; t < length; ++t) {
        for (std::int64_t j = 0; j < k; ++j) {
            const std::int64_t r = t * stride + j - padding;
            if (r < 0 || r >= rows) {
                continue;
            }
            for (std::int64_t n = 0; n < out; ++n) {
                double sum = 0.0, magnitude = 0.0;
                for (std::int64_t c = 0; c < in; ++c) {
                    const double term = x[static_cast<std::size_t>(t * in + c)] *
                                        weight[static_cast<std::size_t>((c * out + n) * k + j)];
                    sum += term;
                    magnitude += std::fabs(term);
                }
                result.value[static_cast<std::size_t>(r * out + n)] += sum;
                result.magnitude[static_cast<std::size_t>(r * out + n)] += magnitude;
            }
        }
    }
    return result;
}

}  // namespace kinomtl::test
