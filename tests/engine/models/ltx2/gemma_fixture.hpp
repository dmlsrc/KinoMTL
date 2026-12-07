// Small checkpoints of LTX's Gemma structures for the model and prompt tests, their tensors named
// as the files name them. LTX-2.5's Gemma 4: every sixth layer full attention with 512-wide heads
// and one key head that is also its values, and each layer's scalar set apart from 1. LTX-2.3's
// Gemma 3: every layer with its own values and the sliding layers' heads, under the language_model.
// prefix of Gemma 3's Hugging Face folders, beside a vision tensor the model does not read.
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "engine/runtime/tensor.hpp"
#include "tests/support/checkpoint_writer.hpp"

namespace kinomtl::test {

struct GemmaShape {
    bool gemma3 = false;
    int vocab = 40;
    int hidden = 128;
    int intermediate = 256;
    int layers = 7;  // layer 5 attends fully
    int heads = 4;
    int kv_heads = 2;
    int head_dim = 256;
    int global_head_dim = 512;
    int global_kv_heads = 1;

    std::string prefix() const { return gemma3 ? "language_model.model." : "model."; }
};

inline GemmaShape gemma3_shape() {
    GemmaShape s;
    s.gemma3 = true;
    s.global_head_dim = s.head_dim;
    s.global_kv_heads = s.kv_heads;
    return s;
}

inline std::string gemma_layer_name(const GemmaShape& s, int layer, const std::string& rest) {
    return s.prefix() + "layers." + std::to_string(layer) + "." + rest;
}

// The checkpoint's entries, the embedding and the final norm first, then layer by layer; `fill`
// gets each Gemma 4 layer's scalar.
inline std::vector<Entry> gemma_entries(const GemmaShape& s, std::map<std::string, float>& fill) {
    using runtime::DType;
    std::vector<Entry> entries = {
        {s.prefix() + "embed_tokens.weight", DType::bf16, {s.vocab, s.hidden}},
        {s.prefix() + "norm.weight", DType::bf16, {s.hidden}},
    };
    if (s.gemma3) {
        entries.push_back({"vision_tower.vision_model.post_layernorm.weight", DType::bf16, {16}});
    }
    for (int l = 0; l < s.layers; ++l) {
        const bool full = (l + 1) % 6 == 0;
        const std::int64_t dim = full ? s.global_head_dim : s.head_dim;
        const std::int64_t kv = full ? s.global_kv_heads : s.kv_heads;
        const auto add = [&](const std::string& rest, std::vector<std::int64_t> shape) {
            entries.push_back({gemma_layer_name(s, l, rest), DType::bf16, std::move(shape)});
        };
        add("self_attn.q_proj.weight", {s.heads * dim, s.hidden});
        add("self_attn.k_proj.weight", {kv * dim, s.hidden});
        if (s.gemma3 || !full) {
            add("self_attn.v_proj.weight", {kv * dim, s.hidden});
        }
        add("self_attn.o_proj.weight", {s.hidden, s.heads * dim});
        add("self_attn.q_norm.weight", {dim});
        add("self_attn.k_norm.weight", {dim});
        add("mlp.gate_proj.weight", {s.intermediate, s.hidden});
        add("mlp.up_proj.weight", {s.intermediate, s.hidden});
        add("mlp.down_proj.weight", {s.hidden, s.intermediate});
        for (const char* norm : {"input_layernorm", "post_attention_layernorm",
                                 "pre_feedforward_layernorm", "post_feedforward_layernorm"}) {
            add(std::string(norm) + ".weight", {s.hidden});
        }
        if (!s.gemma3) {
            add("layer_scalar", {1});
            fill[gemma_layer_name(s, l, "layer_scalar")] =
                0.75f + 0.125f * static_cast<float>(l % 3);
        }
    }
    return entries;
}

// Gemma 3 as its Hugging Face folder holds it, in two shards: the embedding, layers 0 to 2 and
// layer 3's attention in the first; the rest of layer 3, the later layers and the final norm in
// the second. Their values together.
inline Checkpoint write_gemma3_folder(const std::filesystem::path& folder, const GemmaShape& s,
                                      std::uint64_t seed) {
    std::filesystem::create_directories(folder);
    std::map<std::string, float> fill;
    std::vector<Entry> first, second;
    const std::string layers = s.prefix() + "layers.";
    for (Entry& entry : gemma_entries(s, fill)) {
        const int layer =
            entry.name.starts_with(layers) ? std::stoi(entry.name.substr(layers.size())) : -1;
        const bool later = entry.name == s.prefix() + "norm.weight" || layer > 3 ||
                           (layer == 3 && entry.name.find(".self_attn.") == std::string::npos);
        (later ? second : first).push_back(std::move(entry));
    }
    Checkpoint checkpoint =
        write_checkpoint(folder / "model-00001-of-00002.safetensors", std::move(first), seed, fill);
    Checkpoint rest = write_checkpoint(folder / "model-00002-of-00002.safetensors",
                                       std::move(second), seed + 1, fill);
    checkpoint.values.merge(rest.values);
    checkpoint.entries.insert(checkpoint.entries.end(), rest.entries.begin(), rest.entries.end());
    return checkpoint;
}

}  // namespace kinomtl::test
