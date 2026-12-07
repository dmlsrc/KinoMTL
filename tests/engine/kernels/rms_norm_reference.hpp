// The reference for rms_norm_weighted_fp32_opmath: the exact result in double.
#pragma once

#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

namespace kinomtl::test {

// y = x / sqrt(mean(x^2) + eps) * (w + weight_offset) over each row of `width` values, in double.
inline std::vector<double> rms_norm_exact(std::span<const _Float16> x, std::span<const _Float16> w,
                                          std::size_t width, float eps, float weight_offset) {
    std::vector<double> y(x.size());
    for (std::size_t row = 0; row * width < x.size(); ++row) {
        double sum_squares = 0.0;
        for (std::size_t i = 0; i < width; ++i) {
            const double value = static_cast<double>(x[row * width + i]);
            sum_squares += value * value;
        }
        const double inverse_rms =
            1.0 / std::sqrt(sum_squares / static_cast<double>(width) + static_cast<double>(eps));
        for (std::size_t i = 0; i < width; ++i) {
            y[row * width + i] = static_cast<double>(x[row * width + i]) * inverse_rms *
                                 (static_cast<double>(w[i]) + static_cast<double>(weight_offset));
        }
    }
    return y;
}

}  // namespace kinomtl::test
