// Small checkpoints of LTX's text conditioning after Gemma for the encoder and prompt tests: the
// feature projection, as LTX-2.5's Gemma 4 file holds it, and the two connectors with the config
// metadata of a transformer file. The video connector has 2 blocks of 2 heads of 128 and the
// audio's 3 blocks of 2 heads of 64, with 32 registers, and the metadata sets RoPE's theta and
// largest position off their defaults. Every query norm weight is 4, so that attention is sharp
// enough for RoPE to matter; the key norms stay random.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "engine/runtime/tensor.hpp"
#include "tests/support/checkpoint_writer.hpp"

namespace kinomtl::test {

struct ConnectorShape {
    int dim, heads, head_dim, blocks;
    std::string prefix;      // the connector's tensors
    std::string projection;  // its stream's feature projection
};

inline const ConnectorShape kVideoConnector{256,
                                            2,
                                            128,
                                            2,
                                            "model.diffusion_model.video_embeddings_connector.",
                                            "text_embedding_projection.video_aggregate_embed"};
inline const ConnectorShape kAudioConnector{128,
                                            2,
                                            64,
                                            3,
                                            "model.diffusion_model.audio_embeddings_connector.",
                                            "text_embedding_projection.audio_aggregate_embed"};
inline constexpr int kConnectorRegisters = 32;

// The transformer config's settings, each name's JSON text.
using ConnectorSettings = std::map<std::string, std::string>;

// The connectors' settings, for Gemma states of `caption_channels` features.
inline ConnectorSettings connector_settings(int caption_channels) {
    return {
        {"caption_channels", std::to_string(caption_channels)},
        {"cross_attention_dim", "256"},
        {"audio_cross_attention_dim", "128"},
        {"connector_num_attention_heads", "2"},
        {"connector_attention_head_dim", "128"},
        {"audio_connector_num_attention_heads", "2"},
        {"audio_connector_attention_head_dim", "64"},
        {"connector_num_layers", "2"},
        {"audio_connector_num_layers", "3"},
        {"connector_num_learnable_registers", "32"},
        {"positional_embedding_theta", "5000.0"},
        {"connector_positional_embedding_max_pos", "[128]"},
        {"norm_eps", "1e-05"},
        {"rope_type", "\"split\""},
        {"frequencies_precision", "\"float64\""},
        {"connector_apply_gated_attention", "true"},
        {"use_embeddings_connector", "true"},
        {"caption_proj_before_connector", "true"},
        {"connector_norm_output", "true"},
    };
}

inline std::string connector_config_json(const ConnectorSettings& settings) {
    std::string text = "{\"transformer\": {";
    for (const auto& [name, value] : settings) {
        text += (text.back() == '{' ? "\"" : ", \"") + name + "\": " + value;
    }
    return text + "}}";
}

inline std::string connector_block_name(const ConnectorShape& s, int block,
                                        const std::string& rest) {
    return s.prefix + "transformer_1d_blocks." + std::to_string(block) + "." + rest;
}

// A transformer file of the connectors, the audio's with `audio_blocks` blocks, and the config
// metadata of `settings`, or none; then the `extra` tensors.
inline Checkpoint write_connectors(const std::filesystem::path& path,
                                   const ConnectorSettings* settings, std::uint64_t seed,
                                   int audio_blocks = kAudioConnector.blocks,
                                   const std::vector<Entry>& extra = {}) {
    using runtime::DType;
    std::vector<Entry> entries;
    std::map<std::string, float> fill;
    for (const ConnectorShape* s : {&kVideoConnector, &kAudioConnector}) {
        const std::int64_t d = s->dim;
        entries.push_back(
            {s->prefix + "learnable_registers", DType::bf16, {kConnectorRegisters, d}});
        for (int b = 0; b < (s == &kAudioConnector ? audio_blocks : s->blocks); ++b) {
            const auto add = [&](const std::string& rest, std::vector<std::int64_t> shape) {
                entries.push_back(
                    {connector_block_name(*s, b, rest), DType::bf16, std::move(shape)});
            };
            for (const char* projection : {"to_q", "to_k", "to_v", "to_out.0"}) {
                add(std::string("attn1.") + projection + ".weight", {d, d});
                add(std::string("attn1.") + projection + ".bias", {d});
            }
            add("attn1.to_gate_logits.weight", {s->heads, d});
            add("attn1.to_gate_logits.bias", {s->heads});
            add("attn1.q_norm.weight", {d});
            add("attn1.k_norm.weight", {d});
            add("ff.net.0.proj.weight", {4 * d, d});
            add("ff.net.0.proj.bias", {4 * d});
            add("ff.net.2.weight", {d, 4 * d});
            add("ff.net.2.bias", {d});
            fill[connector_block_name(*s, b, "attn1.q_norm.weight")] = 4.0f;
        }
    }
    entries.insert(entries.end(), extra.begin(), extra.end());
    std::map<std::string, std::string, std::less<>> metadata;
    if (settings != nullptr) {
        metadata["config"] = connector_config_json(*settings);
    }
    return write_checkpoint(path, std::move(entries), seed, fill, metadata);
}

// The feature projection's tensors over `states` Gemma states of `hidden` features.
inline std::vector<Entry> projection_entries(int hidden, int states) {
    const std::int64_t width = std::int64_t{hidden} * states;
    std::vector<Entry> entries;
    for (const ConnectorShape* s : {&kVideoConnector, &kAudioConnector}) {
        entries.push_back({s->projection + ".weight", runtime::DType::bf16, {s->dim, width}});
        entries.push_back({s->projection + ".bias", runtime::DType::bf16, {s->dim}});
    }
    return entries;
}

}  // namespace kinomtl::test
