// Temporal coherence in double, the reference its kernels and the transformer's blocks are checked
// against: per head and grid position, the sum over the grid's frames i of (1 - A_ii) / (n - 1),
// A_i the softmax over the frames of i's window of q_i . k_j / sqrt(head width). W is `window`, or
// the clip's frames F for `window` 0; every window holds n = min(W, F) frames, from
// low = min(max(0, i - W / 2), F - n) to low + n - 1, so a frame near an end measures over the n on
// its inner side. Then the cross-frame intensity (CFI), the mean of those terms over positions,
// heads and frames, and the gain max(1, (tau + n) x CFI).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace kinomtl::test {

// The sums per position and head, [positions][heads], from rows of `heads` x `head_dim` values a
// token, the grid's frame-major tokens first: frame f's at position s is token f x positions + s.
template <class T>
std::vector<double> coherence_partials(std::span<const T> q, std::span<const T> k, int heads,
                                       int head_dim, std::int64_t frames, std::int64_t positions,
                                       std::int64_t window) {
    const std::int64_t row = std::int64_t{heads} * head_dim;
    const std::int64_t whole = window == 0 ? frames : window;
    const std::int64_t n = std::min(whole, frames);
    const std::int64_t half = whole / 2;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    std::vector<double> out(static_cast<std::size_t>(positions * heads), 0.0);
    std::vector<double> logits(static_cast<std::size_t>(frames));
    for (std::int64_t s = 0; s < positions; ++s) {
        for (int h = 0; h < heads; ++h) {
            double total = 0.0;
            for (std::int64_t i = 0; i < frames; ++i) {
                const std::int64_t low = std::min(std::max<std::int64_t>(0, i - half), frames - n);
                const std::int64_t high = low + n - 1;
                const auto qi = static_cast<std::size_t>((i * positions + s) * row + h * head_dim);
                double largest = -std::numeric_limits<double>::infinity();
                for (std::int64_t j = low; j <= high; ++j) {
                    const auto kj =
                        static_cast<std::size_t>((j * positions + s) * row + h * head_dim);
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += static_cast<double>(q[qi + static_cast<std::size_t>(d)]) *
                               static_cast<double>(k[kj + static_cast<std::size_t>(d)]);
                    }
                    logits[static_cast<std::size_t>(j)] = dot * scale;
                    largest = std::max(largest, dot * scale);
                }
                double off = 0.0;
                for (std::int64_t j = low; j <= high; ++j) {
                    off += j != i ? std::exp(logits[static_cast<std::size_t>(j)] - largest) : 0.0;
                }
                const double own = std::exp(logits[static_cast<std::size_t>(i)] - largest);
                total += off / (off + own) / static_cast<double>(high - low);
            }
            out[static_cast<std::size_t>(s * heads + h)] = total;
        }
    }
    return out;
}

// The CFI of a grid of `frames` frames from its partial sums.
inline double coherence_cfi(std::span<const double> partials, std::int64_t frames) {
    double total = 0.0;
    for (const double partial : partials) {
        total += partial;
    }
    return total / (static_cast<double>(partials.size()) * static_cast<double>(frames));
}

// The gain at `tau` of a window of `window` frames, 0 for the whole clip, over a clip of `frames`:
// n = min(W, F) in the factor.
inline double coherence_gain(double tau, std::int64_t window, std::int64_t frames, double cfi) {
    const std::int64_t n = std::min(window == 0 ? frames : window, frames);
    return std::max(1.0, (tau + static_cast<double>(n)) * cfi);
}

}  // namespace kinomtl::test
