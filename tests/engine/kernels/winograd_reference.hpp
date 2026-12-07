// CPU references for the Winograd convolutions' tests, in double: the input a convolution reads,
// the 3D convolution with its temporal and spatial padding, the 3x3 convolution of each frame,
// causal or not, and the channel placements, written out element by element; and the tolerance an
// FP16 Winograd convolution meets against them.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "engine/kernels/winograd.hpp"
#include "tests/support/numeric.hpp"
#include "tests/support/parallel.hpp"

namespace kinomtl::test {

using kernels::ChannelPlacement;

using kernels::VolumeShape;

// FP16 Winograd F(6x6, 3x3) rounds the transformed input and filters to FP16, and the output
// transform amplifies that rounding: on the Winograd and VAE tests' inputs the error measures up
// to 1.6% of the largest output and 0.6% RMS. A wrong transform coefficient, phase filter, tile,
// band, frame or channel placement is wrong by the size of the output itself. The tolerance: the
// largest error within 1/16 of the largest reference value, the RMS error within 1/64 of the
// reference's RMS.
inline constexpr double kWinogradMaxRelative = 0.0625;
inline constexpr double kWinogradRmsRelative = 0.015625;

// What the convolution reads: the input, or SiLU(PixelNorm(input)), PixelNorm's epsilon the video
// decoder's unless given.
inline std::vector<double> conv_input(const std::vector<double>& x, const VolumeShape& shape,
                                      bool normalize, double eps = 1e-8) {
    if (!normalize) {
        return x;
    }
    std::vector<double> y(x.size());
    const auto channels = static_cast<std::size_t>(shape.channels);
    for (std::size_t pixel = 0; pixel * channels < x.size(); ++pixel) {
        double squares = 0.0;
        for (std::size_t c = 0; c < channels; ++c) {
            squares += x[pixel * channels + c] * x[pixel * channels + c];
        }
        const double inverse = 1.0 / std::sqrt(squares / static_cast<double>(channels) + eps);
        for (std::size_t c = 0; c < channels; ++c) {
            y[pixel * channels + c] = silu(x[pixel * channels + c] * inverse);
        }
    }
    return y;
}

// What a convolution reads for the frames past its input's ends in time.
enum class TimeEdges {
    copies,  // repeats of the first and the last frame, as the video decoder pads
    zeros,   // zeros, as a plain Conv3d pads
    causal,  // two copies of the first frame before it and none after, as the video encoder pads
};

// The exact convolution, FHWC with PyTorch's output channel order: zero spatial padding, and the
// frames past the input's ends in time as `edges` reads them. Each output sums its bias, then its
// taps by frame, row and column, each over the input channels in order, as one output at a time
// would; the weight is transposed once so that each input value meets every output channel's
// weight in a row, and the output rows run in parallel.
inline std::vector<double> conv_exact(const std::vector<double>& x, const VolumeShape& shape,
                                      const std::vector<double>& weight,
                                      const std::vector<double>& bias, std::int64_t out_channels,
                                      TimeEdges edges = TimeEdges::copies) {
    const std::int64_t F = shape.frames, H = shape.height, W = shape.width, C = shape.channels;
    const std::int64_t O = out_channels;
    const auto at = [](std::int64_t index) { return static_cast<std::size_t>(index); };
    // [kt][kh][kw][input][output] from PyTorch's [output][input][kt][kh][kw].
    std::vector<double> taps(weight.size());
    for (std::int64_t o = 0; o < O; ++o) {
        for (std::int64_t i = 0; i < C; ++i) {
            for (std::int64_t k = 0; k < 27; ++k) {
                taps[at((k * C + i) * O + o)] = weight[at((o * C + i) * 27 + k)];
            }
        }
    }
    std::vector<double> out(at(F * H * W * O));
    parallel_for(at(F * H), [&](std::size_t index) {
        const std::int64_t f = static_cast<std::int64_t>(index) / H;
        const std::int64_t y = static_cast<std::int64_t>(index) % H;
        std::vector<double> sums(at(O));
        for (std::int64_t xx = 0; xx < W; ++xx) {
            for (std::int64_t o = 0; o < O; ++o) {
                sums[at(o)] = bias[at(o)];
            }
            for (std::int64_t kt = 0; kt < 3; ++kt) {
                if (edges == TimeEdges::zeros && (f + kt - 1 < 0 || f + kt - 1 >= F)) {
                    continue;
                }
                const std::int64_t frame = edges == TimeEdges::causal
                                               ? std::max<std::int64_t>(f + kt - 2, 0)
                                               : std::clamp<std::int64_t>(f + kt - 1, 0, F - 1);
                for (std::int64_t kh = 0; kh < 3; ++kh) {
                    const std::int64_t row = y + kh - 1;
                    if (row < 0 || row >= H) {
                        continue;
                    }
                    for (std::int64_t kw = 0; kw < 3; ++kw) {
                        const std::int64_t col = xx + kw - 1;
                        if (col < 0 || col >= W) {
                            continue;
                        }
                        const auto pixel =
                            std::span(x).subspan(at(((frame * H + row) * W + col) * C), at(C));
                        const auto tap = std::span(taps).subspan(
                            at(((kt * 3 + kh) * 3 + kw) * C * O), at(C * O));
                        for (std::int64_t i = 0; i < C; ++i) {
                            const double value = pixel[at(i)];
                            const auto weights = tap.subspan(at(i * O), at(O));
                            for (std::int64_t o = 0; o < O; ++o) {
                                sums[at(o)] += weights[at(o)] * value;
                            }
                        }
                    }
                }
            }
            for (std::int64_t o = 0; o < O; ++o) {
                out[at(((f * H + y) * W + xx) * O + o)] = sums[at(o)];
            }
        }
    });
    return out;
}

// A 3x3 convolution of each frame alone, FHWC with PyTorch's output channel order and its [COUT,
// CIN, 3, 3] weight: zero padding, two rows above and none below when `causal`, else one on each
// side, and one column on each side. Its sums run in conv_exact's order, its weight transposed and
// its output rows in parallel as there.
inline std::vector<double> conv2d_exact(const std::vector<double>& x, const VolumeShape& shape,
                                        const std::vector<double>& weight,
                                        const std::vector<double>& bias, std::int64_t out_channels,
                                        bool causal) {
    const std::int64_t F = shape.frames, H = shape.height, W = shape.width, C = shape.channels;
    const std::int64_t O = out_channels;
    const std::int64_t pad_top = causal ? 2 : 1;
    const auto at = [](std::int64_t index) { return static_cast<std::size_t>(index); };
    // [kh][kw][input][output] from PyTorch's [output][input][kh][kw].
    std::vector<double> taps(weight.size());
    for (std::int64_t o = 0; o < O; ++o) {
        for (std::int64_t i = 0; i < C; ++i) {
            for (std::int64_t k = 0; k < 9; ++k) {
                taps[at((k * C + i) * O + o)] = weight[at((o * C + i) * 9 + k)];
            }
        }
    }
    std::vector<double> out(at(F * H * W * O));
    parallel_for(at(F * H), [&](std::size_t index) {
        const std::int64_t f = static_cast<std::int64_t>(index) / H;
        const std::int64_t y = static_cast<std::int64_t>(index) % H;
        std::vector<double> sums(at(O));
        for (std::int64_t xx = 0; xx < W; ++xx) {
            for (std::int64_t o = 0; o < O; ++o) {
                sums[at(o)] = bias[at(o)];
            }
            for (std::int64_t kh = 0; kh < 3; ++kh) {
                const std::int64_t row = y + kh - pad_top;
                if (row < 0 || row >= H) {
                    continue;
                }
                for (std::int64_t kw = 0; kw < 3; ++kw) {
                    const std::int64_t col = xx + kw - 1;
                    if (col < 0 || col >= W) {
                        continue;
                    }
                    const auto pixel =
                        std::span(x).subspan(at(((f * H + row) * W + col) * C), at(C));
                    const auto tap = std::span(taps).subspan(at((kh * 3 + kw) * C * O), at(C * O));
                    for (std::int64_t i = 0; i < C; ++i) {
                        const double value = pixel[at(i)];
                        const auto weights = tap.subspan(at(i * O), at(O));
                        for (std::int64_t o = 0; o < O; ++o) {
                            sums[at(o)] += weights[at(o)] * value;
                        }
                    }
                }
            }
            for (std::int64_t o = 0; o < O; ++o) {
                out[at(((f * H + y) * W + xx) * O + o)] = sums[at(o)];
            }
        }
    });
    return out;
}

// The rearrangements: depth-to-space, unpatchify, space-to-depth and subsample, written out
// element by element.
inline std::vector<double> place_exact(const std::vector<double>& conv,
                                       const VolumeShape& conv_shape,
                                       const ChannelPlacement& placement, const VolumeShape& out) {
    std::vector<double> placed(static_cast<std::size_t>(out.elements()),
                               std::numeric_limits<double>::quiet_NaN());
    const std::int64_t S = placement.factor();
    for (std::int64_t f = 0; f < conv_shape.frames; ++f) {
        for (std::int64_t y = 0; y < conv_shape.height; ++y) {
            for (std::int64_t x = 0; x < conv_shape.width; ++x) {
                for (std::int64_t k = 0; k < conv_shape.channels; ++k) {
                    std::int64_t frame = f, row = y, col = x, channel = k;
                    if (placement.kind == ChannelPlacement::Kind::depth_to_space) {
                        const std::int64_t st = placement.stride_t, sh = placement.stride_h,
                                           sw = placement.stride_w;
                        channel = k / S;
                        const std::int64_t sub = k % S;
                        const std::int64_t dt = sub / (sh * sw), dh = (sub / sw) % sh,
                                           dw = sub % sw;
                        frame = f * st + dt - (placement.drops_first_frame() ? 1 : 0);
                        row = y * sh + dh - placement.drop_rows;
                        col = x * sw + dw;
                    } else if (placement.kind == ChannelPlacement::Kind::unpatchify) {
                        const std::int64_t p = placement.stride_h;
                        channel = k / (p * p);
                        const std::int64_t dw = (k % (p * p)) / p, dh = k % p;
                        row = y * p + dh;
                        col = x * p + dw;
                    } else if (placement.kind == ChannelPlacement::Kind::subsample) {
                        // Rows and columns of the kept phases alone, at their strides' fraction.
                        if (y % placement.stride_h != placement.row_phase ||
                            x % placement.stride_w != placement.column_phase) {
                            continue;
                        }
                        row = y / placement.stride_h;
                        col = x / placement.stride_w;
                    } else if (placement.kind == ChannelPlacement::Kind::space_to_depth) {
                        // Frame f to frame f / t, slot f % t; one frame to every slot.
                        const std::int64_t st = placement.stride_t, sh = placement.stride_h,
                                           sw = placement.stride_w;
                        const std::int64_t first = conv_shape.frames == 1 ? 0 : f % st;
                        const std::int64_t last = conv_shape.frames == 1 ? st : first + 1;
                        for (std::int64_t slot = first; slot < last; ++slot) {
                            placed[static_cast<std::size_t>(
                                (((f / st) * out.height + y / sh) * out.width + x / sw) *
                                    out.channels +
                                ((k * st + slot) * sh + y % sh) * sw + x % sw)] =
                                conv[static_cast<std::size_t>(
                                    ((f * conv_shape.height + y) * conv_shape.width + x) *
                                        conv_shape.channels +
                                    k)];
                        }
                        continue;
                    }
                    if (frame < 0 || row < 0) {
                        continue;
                    }
                    placed[static_cast<std::size_t>(
                        ((frame * out.height + row) * out.width + col) * out.channels + channel)] =
                        conv[static_cast<std::size_t>(
                            ((f * conv_shape.height + y) * conv_shape.width + x) *
                                conv_shape.channels +
                            k)];
                }
            }
        }
    }
    return placed;
}

}  // namespace kinomtl::test
