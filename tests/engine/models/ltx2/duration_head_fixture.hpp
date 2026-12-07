// Synthetic LTX-2.5 duration heads for the tests: the 15 tensors of a head of given widths, BF16
// values of the deviations a trained head's have, with their exact doubles, written as a
// safetensors file under a prefix.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/runtime/safetensors.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace kinomtl::test {

struct DurationSizes {
    std::int64_t video_width;
    std::int64_t audio_width;
    std::int64_t width;
    std::int64_t heads;
    std::int64_t hidden;
};

// The head's tensors at `s`, by name under its prefix, with their shapes.
inline std::vector<std::pair<std::string, std::vector<std::int64_t>>> duration_head_shapes(
    const DurationSizes& s) {
    const std::int64_t w = s.width, h = s.hidden;
    return {{"video_input_proj.weight", {w, s.video_width}},
            {"video_input_proj.bias", {w}},
            {"video_modality_emb", {w}},
            {"audio_input_proj.weight", {w, s.audio_width}},
            {"audio_input_proj.bias", {w}},
            {"audio_modality_emb", {w}},
            {"attention_pooler.query_tokens", {1, w}},
            {"attention_pooler.cross_attn.in_proj_weight", {3 * w, w}},
            {"attention_pooler.cross_attn.in_proj_bias", {3 * w}},
            {"attention_pooler.cross_attn.out_proj.weight", {w, w}},
            {"attention_pooler.cross_attn.out_proj.bias", {w}},
            {"mlp_hidden.weight", {h, w}},
            {"mlp_hidden.bias", {h}},
            {"mlp_out.weight", {1, h}},
            {"mlp_out.bias", {1}}};
}

// A head's BF16 values and their exact doubles: weights of a deviation 1 / sqrt(in), biases 0.1,
// the modality embeddings 0.3 and the query 1.
struct DurationHeadFixture {
    DurationSizes sizes;
    std::map<std::string, Stored, std::less<>> values;
    std::map<std::string, std::vector<std::int64_t>, std::less<>> shapes;
};

inline DurationHeadFixture make_duration_head(const DurationSizes& s, std::uint64_t seed) {
    DurationHeadFixture head{s, {}, {}};
    for (const auto& [name, shape] : duration_head_shapes(s)) {
        std::size_t count = 1;
        for (const std::int64_t extent : shape) {
            count *= static_cast<std::size_t>(extent);
        }
        float deviation = 0.1f;
        if (name.ends_with("weight")) {
            deviation = 1.0f / std::sqrt(static_cast<float>(shape[1]));
        } else if (name.ends_with("emb")) {
            deviation = 0.3f;
        } else if (name.ends_with("query_tokens")) {
            deviation = 1.0f;
        }
        head.values.emplace(name, normal_values(count, deviation, runtime::DType::bf16, seed++));
        head.shapes.emplace(name, shape);
    }
    return head;
}

// The head's tensors under `prefix`, viewing its values.
inline std::vector<runtime::TensorData> duration_tensors(const DurationHeadFixture& head,
                                                         std::string_view prefix) {
    std::vector<runtime::TensorData> tensors;
    for (const auto& [name, stored] : head.values) {
        tensors.push_back({std::string(prefix) + name, runtime::DType::bf16, head.shapes.at(name),
                           std::as_bytes(std::span(stored.bits))});
    }
    return tensors;
}

inline std::filesystem::path write_duration_head(
    const TemporaryDirectory& directory, std::string_view name,
    std::span<const runtime::TensorData> tensors,
    const std::map<std::string, std::string, std::less<>>& metadata = {}) {
    const std::filesystem::path path = directory.path / name;
    runtime::write_safetensors(path, nullptr, tensors, metadata);
    return path;
}

}  // namespace kinomtl::test
