// A small LTX audio VAE encoder for tests: its graph in LTX's structure for a given configuration
// (conv_in; per level res_blocks residual blocks, the first changing width through a 1x1 shortcut,
// and a downsampling on every level but the last; two middle blocks; conv_out to twice the latent
// channels), synthetic BF16 weights drawn from seeds taken in turn, and its tensors as an LTX
// checkpoint keys them ("audio_vae.encoder.", a decoder tensor beside them, the patchified latent
// statistics).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "engine/models/ltx2/audio_encoder.hpp"
#include "engine/runtime/safetensors.hpp"
#include "tests/engine/models/ltx2/vae_fixture.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace kinomtl::test::audio_encoder {

struct Conv {
    std::string key;
    int in;
    int out;
    int size;  // 3, or 1 for a shortcut
    Stored weight;
    Stored bias;
};

// The encoder's graph: conv_in, then per level res_blocks blocks (the first may change width,
// with a 1x1 shortcut) and a downsampling on every level but the last, two middle blocks, then
// PixelNorm, SiLU and conv_out.
struct Model {
    struct Step {
        enum class Kind { block, downsample } kind;
        std::size_t conv;
        int shortcut = -1;
    };
    ltx2::AudioEncoderConfig config;
    std::vector<Conv> convs;
    std::vector<Step> steps;
    Stored mean_of_means;
    Stored std_of_means;
};

inline Model make_model(const ltx2::AudioEncoderConfig& config, std::uint64_t seed) {
    Model model;
    model.config = config;
    const auto add = [&](const std::string& key, int in, int out, int size) {
        ConvWeights w = conv_weights(in, out, size * size, seed);
        model.convs.push_back({key, in, out, size, std::move(w.weight), std::move(w.bias)});
        return model.convs.size() - 1;
    };
    const auto block = [&](const std::string& key, int in, int out) {
        Model::Step step{Model::Step::Kind::block, add(key + ".conv1.conv", in, out, 3)};
        add(key + ".conv2.conv", out, out, 3);
        if (in != out) {
            step.shortcut = static_cast<int>(add(key + ".nin_shortcut.conv", in, out, 1));
        }
        model.steps.push_back(step);
    };
    int channels = config.base_channels;
    add("conv_in.conv", config.in_channels, channels, 3);
    for (int level = 0; level < config.levels(); ++level) {
        const int out =
            config.base_channels * config.channel_multipliers[static_cast<std::size_t>(level)];
        for (int b = 0; b < config.res_blocks; ++b) {
            block("down." + std::to_string(level) + ".block." + std::to_string(b), channels, out);
            channels = out;
        }
        if (level + 1 < config.levels()) {
            model.steps.push_back(
                {Model::Step::Kind::downsample,
                 add("down." + std::to_string(level) + ".downsample.conv", channels, channels, 3)});
        }
    }
    block("mid.block_1", channels, channels);
    block("mid.block_2", channels, channels);
    add("conv_out.conv", channels, 2 * config.latent_channels, 3);
    auto [means, spreads] =
        latent_statistics(static_cast<std::size_t>(config.latent_features()), seed);
    model.mean_of_means = std::move(means);
    model.std_of_means = std::move(spreads);
    return model;
}

// The model's tensors as LTX keys them, with a decoder tensor beside them and, given, more.
inline std::vector<runtime::TensorData> checkpoint_tensors(
    const Model& model, const std::vector<runtime::TensorData>& extra = {}) {
    std::vector<runtime::TensorData> tensors = extra;
    for (const Conv& conv : model.convs) {
        tensors.push_back({"audio_vae.encoder." + conv.key + ".weight",
                           DType::bf16,
                           {conv.out, conv.in, conv.size, conv.size},
                           as_bytes(conv.weight.bits)});
        tensors.push_back({"audio_vae.encoder." + conv.key + ".bias",
                           DType::bf16,
                           {conv.out},
                           as_bytes(conv.bias.bits)});
    }
    static const std::vector<std::uint16_t> decoder(256, 0x3F80);
    tensors.push_back(
        {"audio_vae.decoder.conv_in.conv.weight", DType::bf16, {256}, as_bytes(decoder)});
    add_statistics(tensors, "audio_vae.", model.config.latent_features(), model.mean_of_means,
                   model.std_of_means);
    return tensors;
}

inline void write_checkpoint(const std::filesystem::path& path, const Model& model,
                             const std::vector<runtime::TensorData>& extra = {}) {
    runtime::write_safetensors(path, nullptr, checkpoint_tensors(model, extra));
}

}  // namespace kinomtl::test::audio_encoder
