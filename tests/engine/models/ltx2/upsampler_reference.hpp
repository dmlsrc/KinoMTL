// The audio decoder's upsampler, for its tests, in double.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "tests/engine/kernels/winograd_reference.hpp"

namespace kinomtl::test {

// The audio decoder's upsampler written out: each pixel repeated into a 2x2 block, the causal 3x3
// convolution, and the first row dropped: [F, 2H - 1, 2W, COUT].
inline std::vector<double> causal_upsample_exact(const std::vector<double>& x,
                                                 const VolumeShape& shape,
                                                 const std::vector<double>& weight,
                                                 const std::vector<double>& bias,
                                                 std::int64_t out_channels) {
    const VolumeShape up{shape.frames, 2 * shape.height, 2 * shape.width, shape.channels};
    std::vector<double> repeated(static_cast<std::size_t>(up.elements()));
    for (std::int64_t f = 0; f < up.frames; ++f) {
        for (std::int64_t y = 0; y < up.height; ++y) {
            for (std::int64_t xx = 0; xx < up.width; ++xx) {
                for (std::int64_t c = 0; c < up.channels; ++c) {
                    repeated[static_cast<std::size_t>(
                        ((f * up.height + y) * up.width + xx) * up.channels + c)] =
                        x[static_cast<std::size_t>(
                            ((f * shape.height + y / 2) * shape.width + xx / 2) * shape.channels +
                            c)];
                }
            }
        }
    }
    const std::vector<double> full = conv2d_exact(repeated, up, weight, bias, out_channels, true);
    const auto row = static_cast<std::size_t>(up.width * out_channels);
    std::vector<double> out;
    out.reserve(static_cast<std::size_t>(up.frames) * (up.height - 1) * row);
    for (std::int64_t f = 0; f < up.frames; ++f) {
        const auto first = full.begin() + static_cast<std::ptrdiff_t>((f * up.height + 1) * row);
        out.insert(out.end(), first, first + static_cast<std::ptrdiff_t>((up.height - 1) * row));
    }
    return out;
}

// The upsampler's four phase filters on its input grid, [4 COUT, CIN, 3, 3] from a [COUT, CIN, 3,
// 3] weight: output channel o * 4 + 2 dh + dw, tap (i, j), the sum in double of the weight's taps
// that land on it, taken in row-major order from zero, then rounded once to float. Wherever the
// double holds the sum exactly, that is the exact sum rounded once.
inline std::vector<float> causal_upsample_phases(std::span<const float> weight, int out_channels,
                                                 int in_channels) {
    constexpr std::array kRowTap = {std::array{1, 1, 2}, std::array{1, 2, 2}};
    constexpr std::array kColumnTap = {std::array{0, 1, 1}, std::array{1, 1, 2}};
    std::vector<float> phases(
        static_cast<std::size_t>(out_channels) * 4 * static_cast<std::size_t>(in_channels) * 9,
        0.0f);
    for (int o = 0; o < out_channels; ++o) {
        for (int phase = 0; phase < 4; ++phase) {
            const int dh = phase / 2;
            const int dw = phase % 2;
            for (int c = 0; c < in_channels; ++c) {
                std::array<std::array<double, 3>, 3> taps{};
                const std::size_t from = (static_cast<std::size_t>(o) * in_channels + c) * 9;
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        taps[kRowTap[dh][i]][kColumnTap[dw][j]] += weight[from + i * 3 + j];
                    }
                }
                const std::size_t to =
                    ((static_cast<std::size_t>(o) * 4 + phase) * in_channels + c) * 9;
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        phases[to + i * 3 + j] = static_cast<float>(taps[i][j]);
                    }
                }
            }
        }
    }
    return phases;
}

}  // namespace kinomtl::test
