// CPU references for the vocoder's tests, in double, on time-major signals ([rows][channels]):
// BigVGAN's alias-free SnakeBeta activation, and the bandwidth extension's skip resampler and final
// mix.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace kinomtl::test {

// BigVGAN's Activation1d, per channel of x [L][C]: replicate-pad by 5, a 12-tap transposed
// convolution at stride 2, times 2, cropped by 15 on each side (2L values); SnakeBeta
// u + sin(a u)^2 / b with a = alpha_exp[c], b = beta_eps[c]; replicate-pad by 5 and 6 and a 12-tap
// convolution at stride 2 (L values).
inline std::vector<double> snake_exact(const std::vector<double>& x, std::int64_t length,
                                       std::int64_t channels, const std::array<double, 12>& up,
                                       const std::array<double, 12>& down,
                                       const std::vector<double>& alpha_exp,
                                       const std::vector<double>& beta_eps) {
    std::vector<double> out(static_cast<std::size_t>(length * channels));
    std::vector<double> snake(static_cast<std::size_t>(2 * length));
    for (std::int64_t c = 0; c < channels; ++c) {
        const auto at = [&](std::int64_t row) {
            return x[static_cast<std::size_t>(
                std::clamp<std::int64_t>(row, 0, length - 1) * channels + c)];
        };
        // The transposed convolution over the padded input, full length 2 (L + 10) - 2 + 12.
        for (std::int64_t p = 0; p < 2 * length; ++p) {
            const std::int64_t m = p + 15;
            double acc = 0.0;
            for (std::int64_t t = 0; t < length + 10; ++t) {
                const std::int64_t j = m - 2 * t;
                if (j >= 0 && j < 12) {
                    acc += at(t - 5) * up[static_cast<std::size_t>(j)];
                }
            }
            const double u = 2.0 * acc;
            const double s = std::sin(alpha_exp[static_cast<std::size_t>(c)] * u);
            snake[static_cast<std::size_t>(p)] = u + s * s / beta_eps[static_cast<std::size_t>(c)];
        }
        for (std::int64_t n = 0; n < length; ++n) {
            double acc = 0.0;
            for (std::int64_t j = 0; j < 12; ++j) {
                const std::int64_t q = std::clamp<std::int64_t>(2 * n + j - 5, 0, 2 * length - 1);
                acc += snake[static_cast<std::size_t>(q)] * down[static_cast<std::size_t>(j)];
            }
            out[static_cast<std::size_t>(n * channels + c)] = acc;
        }
    }
    return out;
}

// The final mix: each channel of `base` (channels-first, [C][L]) resampled 3x (replicate-pad by 7,
// a 43-tap transposed convolution at stride 3, times 3, cropped by 42 before and 40 after), plus
// residual [3 L][C], clipped to [-1, 1]; the first `samples` rows, interleaved.
inline std::vector<double> finish_exact(const std::vector<double>& base, std::int64_t length,
                                        std::int64_t channels, const std::array<float, 43>& taps,
                                        const std::vector<double>& residual, std::int64_t samples) {
    std::vector<double> out(static_cast<std::size_t>(samples * channels));
    for (std::int64_t c = 0; c < channels; ++c) {
        for (std::int64_t s = 0; s < samples; ++s) {
            const std::int64_t m = s + 42;
            double acc = 0.0;
            for (std::int64_t t = 0; t < length + 14; ++t) {
                const std::int64_t j = m - 3 * t;
                if (j >= 0 && j < 43) {
                    const std::int64_t row = std::clamp<std::int64_t>(t - 7, 0, length - 1);
                    acc += base[static_cast<std::size_t>(c * length + row)] *
                           static_cast<double>(taps[static_cast<std::size_t>(j)]);
                }
            }
            const double value = 3.0 * acc + residual[static_cast<std::size_t>(s * channels + c)];
            // Clipped where finite; a sum that is not finite stays, for the finite check.
            out[static_cast<std::size_t>(s * channels + c)] =
                std::isfinite(value) ? std::clamp(value, -1.0, 1.0) : value;
        }
    }
    return out;
}

}  // namespace kinomtl::test
