// A small LTX-2.5 diffusion VAE file for tests: the real file's block order and strides, narrower
// and shallower, keyed as the real file ("decoder." tensors, a config in the header's metadata, an
// encoder tensor, the latent statistics and an unused type_emb beside them), with synthetic BF16
// weights, the norms' weights 1 + N(0, 0.25), every value kept for references. Its latents have 16
// channels unless asked for others.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "engine/models/ltx2/diffusion_video_decoder.hpp"
#include "engine/runtime/safetensors.hpp"
#include "tests/engine/models/ltx2/vae_fixture.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/numeric.hpp"

namespace kinomtl::test::diffusion_vae {

using ltx2::Extents;
using runtime::DType;

// The small configuration: the real file's stages and strides, narrower and shallower.
inline constexpr std::int64_t kLatentChannels = 16;
inline constexpr std::int64_t kEmbedding = 64;
inline constexpr std::int64_t kPatch = 4;
inline constexpr std::int64_t kPixels = 3 * kPatch * kPatch;
inline const std::vector<std::int64_t> kWidths = {128, 64, 64, 64, 64};
inline const std::vector<Extents> kWindows = {
    {3, 5, 5}, {3, 3, 3}, {3, 3, 3}, {3, 3, 3}, {3, 3, 3}};
inline const std::vector<Extents> kStrides = {{1, 2, 2}, {2, 1, 1}, {2, 2, 2}, {2, 2, 2}};
inline const std::vector<std::int64_t> kReductions = {2, 1, 1, 1};
inline constexpr std::size_t kStages = 4;

inline std::int64_t hidden(std::size_t stage) { return (kWidths[stage] * 4 + 15) / 16 * 16; }

inline std::string config_json(std::int64_t latent_channels = kLatentChannels) {
    const auto list = [](const std::vector<std::int64_t>& values) {
        std::string text = "[";
        for (std::size_t i = 0; i < values.size(); ++i) {
            text += (i ? ", " : "") + std::to_string(values[i]);
        }
        return text + "]";
    };
    const auto triple = [&](const Extents& e) { return list({e[0], e[1], e[2]}); };
    std::string windows = "[", upsamples = "[";
    for (std::size_t s = 0; s <= kStages; ++s) {
        windows += (s ? ", " : "") + triple(kWindows[s]);
        if (s < kStages) {
            upsamples += (s ? ", [" : "[") + triple(kStrides[s]) + ", " +
                         std::to_string(kReductions[s]) + "]";
        }
    }
    return R"({"vae": {"_class_name": "CausalDiffusionVAE", "model_output_type": "x0", "decoder": {)"
           R"("_class_name": "NADiffusionDecoder", "default_num_inference_steps": 1, )"
           R"("head_dim": 64, "in_channels": )" +
           std::to_string(latent_channels) +
           R"(, "out_channels": 3, "patch_size": 4, )"
           R"("resampler_kind": "linear", "spatial_padding_mode": "zeros", "t_emb_dim": 64, )"
           R"("timestep_scale_multiplier": 1000.0, "stage5_kernel": [3, 3, 3], "stage_channels": )" +
           list(kWidths) + R"(, "stage_depths": [1, 1, 1, 1, 1], "stage_kernels": )" + windows +
           "], \"upsamples\": " + upsamples + "]}}}";
}

inline std::string block_key(std::size_t stage) {
    return stage < kStages ? "det_stages." + std::to_string(stage) + ".0" : "diff_blocks.0";
}

// The decoder's tensors with random values, the norms' weights 1 + N(0, 0.25) beside them.
struct Model {
    test::Checkpoint checkpoint;
    std::map<std::string, Stored> norms;
    test::LatentStatistics statistics;

    const std::vector<double>& operator[](const std::string& name) const {
        const auto found = norms.find(name);
        return found != norms.end() ? found->second.values
                                    : checkpoint.values.at("decoder." + name);
    }
};

inline Model write_model(const std::filesystem::path& path, std::uint64_t seed,
                         const std::map<std::string, float>& fill = {},
                         std::int64_t latent_channels = kLatentChannels) {
    Model model;
    std::vector<test::Entry> entries;
    std::vector<runtime::TensorData> raw;
    std::uint64_t norm_seed = seed + 1000;
    const auto add = [&](const std::string& name, std::vector<std::int64_t> shape) {
        entries.push_back({"decoder." + name, DType::bf16, std::move(shape)});
    };
    const auto norm = [&](const std::string& name, std::int64_t n) {
        Stored values =
            test::normal_values(static_cast<std::size_t>(n), 0.25f, DType::bf16, norm_seed++);
        for (std::size_t i = 0; i < values.bits.size(); ++i) {
            values.bits[i] = test::to_bf16(static_cast<float>(1.0 + values.values[i]));
            values.values[i] = test::from_bf16(values.bits[i]);
        }
        model.norms[name] = std::move(values);
    };
    add("conv_in.weight", {kWidths[0], latent_channels});
    add("conv_in.bias", {kWidths[0]});
    for (std::size_t s = 0; s <= kStages; ++s) {
        const std::int64_t c = kWidths[s], h = hidden(s);
        const std::string key = block_key(s);
        add(key + ".attn.qkv.weight", {3 * c, c});
        add(key + ".attn.qkv.bias", {3 * c});
        add(key + ".attn.proj.weight", {c, c});
        add(key + ".attn.proj.bias", {c});
        add(key + ".mlp.w_gate.weight", {h, c});
        add(key + ".mlp.w_up.weight", {h, c});
        add(key + ".mlp.w_down.weight", {c, h});
        norm(key + ".norm1.weight", c);
        norm(key + ".norm2.weight", c);
        norm(key + ".attn.q_norm.weight", 64);
        norm(key + ".attn.k_norm.weight", 64);
        if (s < kStages) {
            const std::int64_t out =
                c / kReductions[s] * kStrides[s][0] * kStrides[s][1] * kStrides[s][2];
            add("upsamples." + std::to_string(s) + ".proj.weight", {out, c});
            add("upsamples." + std::to_string(s) + ".proj.bias", {out});
        } else {
            add(key + ".context_proj.weight", {c, c});
            add(key + ".context_proj.bias", {c});
            add(key + ".scale_shift_table", {7, c});
        }
    }
    add("t_embedder.mlp.0.weight", {kEmbedding, 256});
    add("t_embedder.mlp.0.bias", {kEmbedding});
    add("t_embedder.mlp.2.weight", {kEmbedding, kEmbedding});
    add("t_embedder.mlp.2.bias", {kEmbedding});
    add("shared_adaln.proj.weight", {7 * kWidths[kStages], kEmbedding});
    add("shared_adaln.proj.bias", {7 * kWidths[kStages]});
    add("conv_in_x_t.weight", {kWidths[kStages], kPixels});
    add("conv_in_x_t.bias", {kWidths[kStages]});
    norm("norm_out.weight", kWidths[kStages]);
    add("conv_out.weight", {kPixels, kWidths[kStages]});
    add("conv_out.bias", {kPixels});
    // Beside the decoder: what it ignores, an encoder tensor, and the statistics.
    add("type_emb", {latent_channels});
    entries.push_back({"encoder.conv_in.conv.weight", DType::bf16, {4}});
    for (const auto& [name, values] : model.norms) {
        raw.push_back({"decoder." + name,
                       DType::bf16,
                       {static_cast<std::int64_t>(values.bits.size())},
                       test::as_bytes(values.bits)});
    }
    std::uint64_t statistics_seed = seed + 2000;
    model.statistics =
        test::latent_statistics(static_cast<std::size_t>(latent_channels), statistics_seed);
    test::add_statistics(raw, "", latent_channels, model.statistics.mean_of_means,
                         model.statistics.std_of_means);
    std::map<std::string, float> filled;
    for (const auto& [name, value] : fill) {
        filled["decoder." + name] = value;
    }
    model.checkpoint = test::write_checkpoint(path, std::move(entries), seed, filled,
                                              {{"config", config_json(latent_channels)}}, raw);
    return model;
}

}  // namespace kinomtl::test::diffusion_vae
