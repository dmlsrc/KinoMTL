// Test data for the conv VAE components' tests, drawn from seeds taken in turn: a convolution's
// weights and biases, a latent's per-channel statistics, and the statistics' tensors as an LTX
// checkpoint names them.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "engine/runtime/safetensors.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace kinomtl::test {

struct ConvWeights {
    Stored weight;
    Stored bias;
};

// A convolution of `in` to `out` channels over `taps` taps: BF16 weights N(0, 1/sqrt(taps in)),
// then BF16 biases N(0, 0.1), each from the next seed.
inline ConvWeights conv_weights(int in, int out, int taps, std::uint64_t& seed) {
    ConvWeights w;
    w.weight = normal_values(static_cast<std::size_t>(in) * static_cast<std::size_t>(out) *
                                 static_cast<std::size_t>(taps),
                             static_cast<float>(1.0 / std::sqrt(static_cast<double>(taps) * in)),
                             DType::bf16, seed++);
    w.bias = normal_values(static_cast<std::size_t>(out), 0.1f, DType::bf16, seed++);
    return w;
}

struct LatentStatistics {
    Stored mean_of_means;
    Stored std_of_means;
};

// A latent's per-channel statistics over `features`: means N(0, 0.5), then spreads
// 1 + |N(0, 0.4)|, each in BF16 and from the next seed.
inline LatentStatistics latent_statistics(std::size_t features, std::uint64_t& seed) {
    LatentStatistics s;
    s.mean_of_means = normal_values(features, 0.5f, DType::bf16, seed++);
    s.std_of_means = normal_values(features, 0.4f, DType::bf16, seed++);
    for (std::size_t f = 0; f < features; ++f) {
        // A positive spread around 1.
        s.std_of_means.bits[f] =
            to_bf16(static_cast<float>(1.0 + std::fabs(s.std_of_means.values[f])));
        s.std_of_means.values[f] = from_bf16(s.std_of_means.bits[f]);
    }
    return s;
}

// The statistics' two tensors, BF16 [features], as an LTX checkpoint names them under `prefix`:
// PREFIXper_channel_statistics.mean-of-means and its std-of-means. They borrow the bits.
inline void add_statistics(std::vector<runtime::TensorData>& tensors, const std::string& prefix,
                           std::int64_t features, const Stored& mean_of_means,
                           const Stored& std_of_means) {
    tensors.push_back({prefix + "per_channel_statistics.mean-of-means",
                       DType::bf16,
                       {features},
                       as_bytes(mean_of_means.bits)});
    tensors.push_back({prefix + "per_channel_statistics.std-of-means",
                       DType::bf16,
                       {features},
                       as_bytes(std_of_means.bits)});
}

}  // namespace kinomtl::test
