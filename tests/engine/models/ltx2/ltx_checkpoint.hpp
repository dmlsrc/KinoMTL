// The tensors of a small LTX transformer checkpoint, with LTX-2.3's and LTX-2.5's names and
// layout at widths a test chooses, for checkpoint_writer.hpp to write; and the same transformer
// written both as a native file and as a Diffusers transformer folder.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/support/checkpoint_writer.hpp"

namespace kinomtl::test {

struct LtxSizes {
    int video = 64, video_heads = 2, video_ff = 256;
    int audio = 32, audio_heads = 2, audio_ff = 128;
    int latent = 16, timestep = 8, blocks = 2;
};

inline const std::string kLtxPrefix = "model.diffusion_model.";

// The tensors of a small LTX checkpoint at sizes `s`: its blocks, the globals, and a connector
// tensor the transformer does not read.
inline std::vector<Entry> ltx_entries(const LtxSizes& s, bool video_ff_bias, bool keyframes) {
    std::vector<Entry> entries;
    const auto linear = [&](const std::string& name, std::int64_t out, std::int64_t in,
                            bool bias = true) {
        entries.push_back({name + ".weight", runtime::DType::bf16, {out, in}});
        if (bias) {
            entries.push_back({name + ".bias", runtime::DType::bf16, {out}});
        }
    };
    const auto attention = [&](const std::string& prefix, int query, int context, int heads,
                               int width) {
        linear(prefix + "to_q", width, query);
        linear(prefix + "to_k", width, context);
        linear(prefix + "to_v", width, context);
        linear(prefix + "to_out.0", query, width);
        linear(prefix + "to_gate_logits", heads, query);
        entries.push_back({prefix + "q_norm.weight", runtime::DType::bf16, {width}});
        entries.push_back({prefix + "k_norm.weight", runtime::DType::bf16, {width}});
    };
    for (int block = 0; block < s.blocks; ++block) {
        const std::string b = kLtxPrefix + "transformer_blocks." + std::to_string(block) + ".";
        attention(b + "attn1.", s.video, s.video, s.video_heads, s.video);
        attention(b + "attn2.", s.video, s.video, s.video_heads, s.video);
        attention(b + "audio_attn1.", s.audio, s.audio, s.audio_heads, s.audio);
        attention(b + "audio_attn2.", s.audio, s.audio, s.audio_heads, s.audio);
        attention(b + "audio_to_video_attn.", s.video, s.audio, s.audio_heads, s.audio);
        attention(b + "video_to_audio_attn.", s.audio, s.video, s.audio_heads, s.audio);
        linear(b + "ff.net.0.proj", s.video_ff, s.video, video_ff_bias);
        linear(b + "ff.net.2", s.video, s.video_ff, video_ff_bias);
        linear(b + "audio_ff.net.0.proj", s.audio_ff, s.audio);
        linear(b + "audio_ff.net.2", s.audio, s.audio_ff);
        for (const auto& [name, rows, width] : {std::tuple{"scale_shift_table", 9, s.video},
                                                {"prompt_scale_shift_table", 2, s.video},
                                                {"audio_scale_shift_table", 9, s.audio},
                                                {"audio_prompt_scale_shift_table", 2, s.audio},
                                                {"scale_shift_table_a2v_ca_audio", 5, s.audio},
                                                {"scale_shift_table_a2v_ca_video", 5, s.video}}) {
            entries.push_back({b + name, runtime::DType::f32, {rows, width}});
        }
    }
    linear(kLtxPrefix + "patchify_proj", s.video, s.latent);
    linear(kLtxPrefix + "audio_patchify_proj", s.audio, s.latent);
    for (const auto& [name, width, count] : {std::tuple{"adaln_single", s.video, 9},
                                             {"audio_adaln_single", s.audio, 9},
                                             {"prompt_adaln_single", s.video, 2},
                                             {"audio_prompt_adaln_single", s.audio, 2},
                                             {"av_ca_video_scale_shift_adaln_single", s.video, 4},
                                             {"av_ca_a2v_gate_adaln_single", s.video, 1},
                                             {"av_ca_audio_scale_shift_adaln_single", s.audio, 4},
                                             {"av_ca_v2a_gate_adaln_single", s.audio, 1}}) {
        const std::string a = kLtxPrefix + name;
        linear(a + ".emb.timestep_embedder.linear_1", width, s.timestep);
        linear(a + ".emb.timestep_embedder.linear_2", width, width);
        linear(a + ".linear", static_cast<std::int64_t>(count) * width, width);
    }
    linear(kLtxPrefix + "proj_out", s.latent, s.video);
    linear(kLtxPrefix + "audio_proj_out", s.latent, s.audio);
    entries.push_back({kLtxPrefix + "scale_shift_table", runtime::DType::f32, {2, s.video}});
    entries.push_back({kLtxPrefix + "audio_scale_shift_table", runtime::DType::f32, {2, s.audio}});
    if (keyframes) {
        entries.push_back(
            {kLtxPrefix + "keyframes_abs_pos_embedding", runtime::DType::bf16, {1, s.video}});
    }
    linear(kLtxPrefix + "video_embeddings_connector.proj", s.video, s.video);
    return entries;
}

// `entries` with the linear weights of `blocks` in F8, as an FP8 LTX checkpoint stores them while
// keeping its outer blocks BF16: E4M3, except the weight a block names `e5m2` in E5M2.
inline std::vector<Entry> with_f8_blocks(std::vector<Entry> entries,
                                         std::initializer_list<int> blocks,
                                         const std::string& e5m2 = {}) {
    for (const int block : blocks) {
        const std::string prefix = kLtxPrefix + "transformer_blocks." + std::to_string(block) + ".";
        for (Entry& entry : entries) {
            if (entry.name.starts_with(prefix) && entry.name.ends_with(".weight") &&
                entry.shape.size() == 2 && entry.dtype == runtime::DType::bf16) {
                entry.dtype =
                    entry.name == prefix + e5m2 ? runtime::DType::f8_e5m2 : runtime::DType::f8_e4m3;
            }
        }
    }
    return entries;
}

// The name Diffusers gives the native transformer tensor `native`, or "" for one a Diffusers
// transformer folder leaves out, the text connectors'.
inline std::string diffusers_name(std::string_view native) {
    static const std::map<std::string, std::string, std::less<>> kGlobals = {
        {"patchify_proj", "proj_in"},
        {"audio_patchify_proj", "audio_proj_in"},
        {"adaln_single", "time_embed"},
        {"audio_adaln_single", "audio_time_embed"},
        {"prompt_adaln_single", "prompt_adaln"},
        {"audio_prompt_adaln_single", "audio_prompt_adaln"},
        {"av_ca_video_scale_shift_adaln_single", "av_cross_attn_video_scale_shift"},
        {"av_ca_audio_scale_shift_adaln_single", "av_cross_attn_audio_scale_shift"},
        {"av_ca_a2v_gate_adaln_single", "av_cross_attn_video_a2v_gate"},
        {"av_ca_v2a_gate_adaln_single", "av_cross_attn_audio_v2a_gate"}};
    static const std::map<std::string, std::string, std::less<>> kBlockParts = {
        {"scale_shift_table_a2v_ca_video", "video_a2v_cross_attn_scale_shift_table"},
        {"scale_shift_table_a2v_ca_audio", "audio_a2v_cross_attn_scale_shift_table"},
        {"q_norm", "norm_q"},
        {"k_norm", "norm_k"}};
    std::string_view rest = native.substr(kLtxPrefix.size());
    if (rest.starts_with("video_embeddings_connector.") ||
        rest.starts_with("audio_embeddings_connector.")) {
        return {};
    }
    std::string out;
    for (std::size_t part = 0; !rest.empty(); ++part) {
        const std::size_t dot = rest.find('.');
        const std::string_view piece = rest.substr(0, dot);
        const auto& table = part == 0 ? kGlobals : kBlockParts;
        const auto found = table.find(piece);
        out += (part == 0 ? "" : ".") + (found == table.end() ? std::string(piece) : found->second);
        rest = dot == std::string_view::npos ? std::string_view() : rest.substr(dot + 1);
    }
    return out;
}

// One small LTX transformer written twice from the same values: as a native file at `native`, its
// modulation tables F32 as a native checkpoint holds them, and as a Diffusers transformer folder
// at `folder`, under Diffusers' names, its tables BF16 as Diffusers saves them. Every table value
// is a BF16 value, so the two hold the same transformer. The folder's tensors, in name order, are
// split into `shards` shards named diffusion_pytorch_model-0000N-of-0000M.safetensors and placed
// by an index, or with no shards written to diffusion_pytorch_model.safetensors alone without one.
// The text connector stays out of the folder, as do the native names in `omit`.
inline void write_native_and_diffusers(const std::filesystem::path& native,
                                       const std::filesystem::path& folder, const LtxSizes& s,
                                       bool video_ff_bias, bool keyframes, std::uint64_t seed,
                                       int shards, const std::set<std::string>& omit = {}) {
    std::vector<Entry> entries = ltx_entries(s, video_ff_bias, keyframes);
    std::set<std::string> tables;
    for (Entry& entry : entries) {
        if (entry.dtype == runtime::DType::f32) {
            tables.insert(entry.name);
            entry.dtype = runtime::DType::bf16;
        }
    }
    std::filesystem::create_directories(folder);
    const std::filesystem::path source_path = folder.string() + ".source.safetensors";
    write_checkpoint(source_path, entries, seed);
    const runtime::SafetensorsFile source(source_path);
    std::vector<std::vector<std::uint32_t>> widened;
    widened.reserve(tables.size());
    std::vector<runtime::TensorData> native_data;
    std::vector<runtime::TensorData> folder_data;
    for (const runtime::TensorInfo& tensor : source.tensors()) {
        const std::span<const std::byte> bytes = source.bytes(tensor);
        if (tables.contains(tensor.name)) {
            // A BF16 value is the upper half of the F32 that holds it exactly.
            std::vector<std::uint32_t>& wide = widened.emplace_back(bytes.size() / 2);
            for (std::size_t i = 0; i < wide.size(); ++i) {
                const auto low = std::to_integer<std::uint32_t>(bytes[2 * i]);
                const auto high = std::to_integer<std::uint32_t>(bytes[2 * i + 1]);
                wide[i] = (high << 24) | (low << 16);
            }
            native_data.push_back(
                {tensor.name, runtime::DType::f32, tensor.shape, std::as_bytes(std::span(wide))});
        } else {
            native_data.push_back({tensor.name, tensor.dtype, tensor.shape, bytes});
        }
        const std::string renamed = diffusers_name(tensor.name);
        if (!renamed.empty() && !omit.contains(tensor.name)) {
            folder_data.push_back({renamed, tensor.dtype, tensor.shape, bytes});
        }
    }
    runtime::write_safetensors(native, nullptr, native_data);
    std::ranges::sort(folder_data, {}, &runtime::TensorData::name);
    if (shards == 0) {
        runtime::write_safetensors(folder / "diffusion_pytorch_model.safetensors", nullptr,
                                   folder_data);
        return;
    }
    std::string weight_map;
    const std::size_t count = folder_data.size();
    for (int shard = 0; shard < shards; ++shard) {
        const std::string name =
            std::format("diffusion_pytorch_model-{:05}-of-{:05}.safetensors", shard + 1, shards);
        const std::size_t begin =
            count * static_cast<std::size_t>(shard) / static_cast<std::size_t>(shards);
        const std::size_t end =
            count * static_cast<std::size_t>(shard + 1) / static_cast<std::size_t>(shards);
        const std::span<const runtime::TensorData> part =
            std::span(folder_data).subspan(begin, end - begin);
        runtime::write_safetensors(folder / name, nullptr, part, {{"format", "pt"}});
        for (const runtime::TensorData& tensor : part) {
            weight_map +=
                (weight_map.empty() ? "" : ",") + std::format("\"{}\":\"{}\"", tensor.name, name);
        }
    }
    std::ofstream(folder / "diffusion_pytorch_model.safetensors.index.json")
        << "{\"metadata\":{\"total_size\":0},\"weight_map\":{" << weight_map << "}}";
}

}  // namespace kinomtl::test
