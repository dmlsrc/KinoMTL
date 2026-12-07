// A small LTX spatial upscaler for the tests: 16 latent channels, 128 middle channels in
// GroupNorm's 32 groups, one residual block on each side of the upsampler, synthetic BF16 weights
// in a file keyed as LTX's, and the latent statistics in a VAE file of their own.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "engine/runtime/safetensors.hpp"
#include "tests/engine/models/ltx2/vae_fixture.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace kinomtl::test::upscaler {

using runtime::DType;

constexpr int kLatent = 16;
constexpr int kMid = 128;
constexpr int kGroups = 32;
constexpr std::int64_t kFrames = 2, kHeight = 3, kWidth = 4;

struct Conv {
    std::string key;
    int in, out;
    bool frames_alone;
    Stored weight, bias;
};

struct Norm {
    std::string key;
    Stored gamma, beta;
};

struct Model {
    int latent = kLatent;
    std::vector<Conv> convs;  // initial, before.conv1, before.conv2, upsampler, after..., final
    std::vector<Norm> norms;  // initial, before.norm1, before.norm2, after.norm1, after.norm2
    Stored mean, deviation;   // the VAE's statistics
};

inline Stored shifted(std::size_t count, float center, float spread, std::uint64_t seed) {
    Stored values = test::normal_values(count, spread, DType::bf16, seed);
    for (std::size_t i = 0; i < count; ++i) {
        values.bits[i] = test::to_bf16(static_cast<float>(values.values[i]) + center);
        values.values[i] = test::from_bf16(values.bits[i]);
    }
    return values;
}

inline Model make_model(std::uint64_t seed, int latent = kLatent) {
    Model model;
    model.latent = latent;
    const auto conv = [&](const std::string& key, int in, int out, bool frames_alone) {
        ConvWeights w = conv_weights(in, out, frames_alone ? 9 : 27, seed);
        model.convs.push_back({key, in, out, frames_alone, std::move(w.weight), std::move(w.bias)});
    };
    const auto norm = [&](const std::string& key) {
        model.norms.push_back({key, shifted(kMid, 1.0f, 0.2f, seed++),
                               test::normal_values(kMid, 0.2f, DType::bf16, seed++)});
    };
    conv("initial_conv", latent, kMid, false);
    norm("initial_norm");
    conv("res_blocks.0.conv1", kMid, kMid, false);
    conv("res_blocks.0.conv2", kMid, kMid, false);
    norm("res_blocks.0.norm1");
    norm("res_blocks.0.norm2");
    conv("upsampler.0", kMid, 4 * kMid, true);
    conv("post_upsample_res_blocks.0.conv1", kMid, kMid, false);
    conv("post_upsample_res_blocks.0.conv2", kMid, kMid, false);
    norm("post_upsample_res_blocks.0.norm1");
    norm("post_upsample_res_blocks.0.norm2");
    conv("final_conv", kMid, latent, false);
    model.mean = test::normal_values(latent, 0.5f, DType::bf16, seed++);
    model.deviation = shifted(latent, 1.2f, 0.3f, seed++);
    return model;
}

inline void write_files(const std::filesystem::path& upscaler, const std::filesystem::path& vae,
                        const Model& model, const std::string& extra = {}) {
    std::vector<runtime::TensorData> tensors;
    for (const Conv& conv : model.convs) {
        const std::vector<std::int64_t> shape =
            conv.frames_alone ? std::vector<std::int64_t>{conv.out, conv.in, 3, 3}
                              : std::vector<std::int64_t>{conv.out, conv.in, 3, 3, 3};
        tensors.push_back(
            {conv.key + ".weight", DType::bf16, shape, test::as_bytes(conv.weight.bits)});
        tensors.push_back(
            {conv.key + ".bias", DType::bf16, {conv.out}, test::as_bytes(conv.bias.bits)});
    }
    for (const Norm& norm : model.norms) {
        tensors.push_back(
            {norm.key + ".weight", DType::bf16, {kMid}, test::as_bytes(norm.gamma.bits)});
        tensors.push_back(
            {norm.key + ".bias", DType::bf16, {kMid}, test::as_bytes(norm.beta.bits)});
    }
    if (!extra.empty()) {
        tensors.push_back({extra, DType::bf16, {kMid}, test::as_bytes(model.norms[0].beta.bits)});
    }
    runtime::write_safetensors(upscaler, nullptr, tensors);
    const runtime::TensorData statistics[] = {
        {"per_channel_statistics.mean-of-means",
         DType::bf16,
         {model.latent},
         test::as_bytes(model.mean.bits)},
        {"per_channel_statistics.std-of-means",
         DType::bf16,
         {model.latent},
         test::as_bytes(model.deviation.bits)},
    };
    runtime::write_safetensors(vae, nullptr, statistics);
}

}  // namespace kinomtl::test::upscaler
