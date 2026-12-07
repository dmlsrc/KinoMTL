// A narrow LTX video encoder in a conv VAE file, beside the latent statistics the spatial upscaler
// reads, for the runs that encode images or an HDR reference.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "engine/models/ltx2/conv_video_encoder.hpp"
#include "engine/runtime/safetensors.hpp"
#include "tests/engine/models/ltx2/upscaler_checkpoint.hpp"
#include "tests/engine/models/ltx2/vae_fixture.hpp"
#include "tests/support/numeric.hpp"

namespace kinomtl::test {

// A conv VAE file for runs that encode images or references: the upscaler model's latent
// statistics, which the upscaler and
// the encoder both read, and a narrow LTX encoder, LTX's blocks at 16 base channels, which
// ConvEncoderConfig::ltx(file) reads from conv_in, its BF16 weights drawn from `seed` on.
inline void write_encoder_vae(const std::filesystem::path& path, const upscaler::Model& statistics,
                              std::uint64_t seed) {
    std::deque<Stored> stored;
    std::vector<runtime::TensorData> tensors;
    const auto add = [&](const std::string& key, int in, int out) {
        ConvWeights w = conv_weights(in, out, 27, seed);
        const Stored& weight = stored.emplace_back(std::move(w.weight));
        const Stored& bias = stored.emplace_back(std::move(w.bias));
        tensors.push_back({"encoder." + key + ".weight",
                           runtime::DType::bf16,
                           {out, in, 3, 3, 3},
                           as_bytes(weight.bits)});
        tensors.push_back(
            {"encoder." + key + ".bias", runtime::DType::bf16, {out}, as_bytes(bias.bits)});
    };
    const ltx2::ConvEncoderConfig config = ltx2::ConvEncoderConfig::ltx();
    int channels = 16;
    add("conv_in.conv", config.in_channels * config.patch_size * config.patch_size, channels);
    for (std::size_t index = 0; index < config.blocks.size(); ++index) {
        using BlockKind = ltx2::ConvEncoderBlock::Kind;
        const ltx2::ConvEncoderBlock& block = config.blocks[index];
        const std::string prefix = "down_blocks." + std::to_string(index);
        if (block.kind == BlockKind::res) {
            for (int r = 0; r < block.count; ++r) {
                const std::string res = prefix + ".res_blocks." + std::to_string(r);
                add(res + ".conv1.conv", channels, channels);
                add(res + ".conv2.conv", channels, channels);
            }
            continue;
        }
        const int t = block.kind == BlockKind::compress_space ? 1 : 2;
        const int s = block.kind == BlockKind::compress_time ? 1 : 2;
        const int out = channels * block.count;
        add(prefix + ".conv.conv", channels, out / (t * s * s));
        channels = out;
    }
    add("conv_out.conv", channels, config.latent_channels + 1);
    tensors.push_back({"per_channel_statistics.mean-of-means",
                       runtime::DType::bf16,
                       {statistics.latent},
                       as_bytes(statistics.mean.bits)});
    tensors.push_back({"per_channel_statistics.std-of-means",
                       runtime::DType::bf16,
                       {statistics.latent},
                       as_bytes(statistics.deviation.bits)});
    runtime::write_safetensors(path, nullptr, tensors);
}

}  // namespace kinomtl::test
