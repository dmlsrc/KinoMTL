// Neighborhood attention in double: one query's softmax over its inward-shifted window, and each
// output's bound for an FP16 kernel that scores and sums in FP32 (attention_bound).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "engine/kernels/neighborhood_attention.hpp"
#include "tests/support/fp16_tolerance.hpp"

namespace kinomtl::test {

inline constexpr std::int64_t kNeighborhoodHeadDim = 64;

// The start of the window of `size` around position `i` on an axis of `length`: centered, shifted
// inward to keep its full size.
inline std::int64_t window_start(std::int64_t i, std::int64_t size, std::int64_t length) {
    return std::clamp(i - size / 2, std::int64_t{0}, length - size);
}

// Query `token`'s head `head` attending over its window of `window` on `grid`, its 64 outputs in
// `exact` and their bounds in `bound`. q, k and v give a token's channel as a double: q(token, c),
// c from head * 64.
template <class Queries, class Keys, class Values>
void window_attention(kernels::Extents3 grid, kernels::Extents3 window, std::int64_t token,
                      std::int64_t head, const Queries& q, const Keys& k, const Values& v,
                      std::span<double> exact, std::span<double> bound) {
    constexpr std::int64_t kDim = kNeighborhoodHeadDim;
    constexpr std::size_t kMaxKeys = 11 * 11 * 11;
    const std::int64_t t = token / (grid.height * grid.width);
    const std::int64_t h = token / grid.width % grid.height;
    const std::int64_t w = token % grid.width;
    const std::int64_t ts = window_start(t, window.frames, grid.frames);
    const std::int64_t hs = window_start(h, window.height, grid.height);
    const std::int64_t ws = window_start(w, window.width, grid.width);
    std::array<std::int64_t, kMaxKeys> rows{};
    std::array<double, kMaxKeys> weights{};
    std::array<double, kDim> query{};
    std::size_t n = 0;
    for (std::int64_t dt = 0; dt < window.frames; ++dt) {
        for (std::int64_t dh = 0; dh < window.height; ++dh) {
            for (std::int64_t dw = 0; dw < window.width; ++dw) {
                rows.at(n++) = ((ts + dt) * grid.height + hs + dh) * grid.width + ws + dw;
            }
        }
    }
    const std::int64_t first = head * kDim;
    for (std::int64_t d = 0; d < kDim; ++d) {
        query[static_cast<std::size_t>(d)] = q(token, first + d);
    }
    double largest = -std::numeric_limits<double>::infinity();
    double score_error = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
        double dot = 0.0, terms = 0.0;
        for (std::int64_t d = 0; d < kDim; ++d) {
            const double product = query[static_cast<std::size_t>(d)] * k(rows[j], first + d);
            dot += product;
            terms += std::fabs(product);
        }
        weights[j] = dot;
        largest = std::max(largest, dot);
        score_error = std::max(score_error, attention_score_error(terms, kDim, 1.0));
    }
    double total = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
        weights[j] = std::exp(weights[j] - largest);
        total += weights[j];
    }
    for (std::int64_t d = 0; d < kDim; ++d) {
        double value = 0.0, magnitude = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            const double weight = weights[j] / total;
            const double element = v(rows[j], first + d);
            value += weight * element;
            magnitude += weight * std::fabs(element);
        }
        exact[static_cast<std::size_t>(d)] = value;
        bound[static_cast<std::size_t>(d)] =
            attention_bound(value, magnitude, score_error, window.count());
    }
}

}  // namespace kinomtl::test
