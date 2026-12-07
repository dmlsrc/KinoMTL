#include "engine/models/ltx2/adapter_keys.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/unicode.hpp"

namespace kinomtl::ltx2 {

namespace {

constexpr auto kPrefixes =
    std::to_array<std::string_view>({"model.diffusion_model.", "diffusion_model."});
constexpr auto kRoots = std::to_array<std::string_view>({
    "adaln_single.",
    "audio_adaln_single.",
    "audio_patchify_proj.",
    "audio_proj_out.",
    "audio_prompt_adaln_single.",
    "audio_scale_shift_table",
    "av_ca_a2v_gate_adaln_single.",
    "av_ca_audio_scale_shift_adaln_single.",
    "av_ca_v2a_gate_adaln_single.",
    "av_ca_video_scale_shift_adaln_single.",
    "keyframes_abs_pos_embedding",
    "norm_out.",
    "audio_norm_out.",
    "patchify_proj.",
    "proj_out.",
    "prompt_adaln_single.",
    "scale_shift_table",
    "transformer_blocks.",
});

std::optional<std::string_view> strip_wrapper(std::string_view key) {
    for (const auto prefix : kPrefixes) {
        if (key.starts_with(prefix)) {
            return key.substr(prefix.size());
        }
    }
    for (const auto prefix : kPrefixes) {
        const std::string marker = "." + std::string(prefix);
        if (const auto at = key.find(marker); at != std::string_view::npos) {
            return key.substr(at + marker.size());
        }
    }
    for (const auto root : kRoots) {
        if (key.starts_with(root)) {
            return key;
        }
    }
    for (const auto root : kRoots) {
        if (const auto at = key.find("." + std::string(root)); at != std::string_view::npos) {
            return key.substr(at + 1);
        }
    }
    return std::nullopt;
}

// Every `before` in `key` replaced by `after`, left to right, in one pass, so that a name holding
// many of them costs no more than its length.
void replace(std::string& key, std::string_view before, std::string_view after) {
    std::size_t at = key.find(before);
    if (at == std::string::npos) {
        return;
    }
    std::string replaced;
    std::size_t from = 0;
    for (; at != std::string::npos; at = key.find(before, from)) {
        replaced.append(key, from, at - from);
        replaced.append(after);
        from = at + before.size();
    }
    replaced.append(key, from);
    key = std::move(replaced);
}

std::vector<std::string_view> parts(std::string_view key) {
    std::vector<std::string_view> result;
    for (;;) {
        const auto dot = key.find('.');
        result.push_back(key.substr(0, dot));
        if (dot == std::string_view::npos) {
            return result;
        }
        key.remove_prefix(dot + 1);
    }
}

bool contains(std::span<const std::string_view> names, std::string_view name) {
    return std::find(names.begin(), names.end(), name) != names.end();
}

}  // namespace

std::optional<std::string> adapter_logical_base(std::string_view source, bool include_audio) {
    for (const auto prefix : kPrefixes) {
        if (source.starts_with(prefix)) {
            source.remove_prefix(prefix.size());
            break;
        }
    }
    const std::string weight = std::string(source) + ".weight";
    const auto stripped = strip_wrapper(weight);
    if (!stripped || stripped->contains("embeddings_connector.")) {
        return std::nullopt;
    }
    const std::string lower = text::ascii_lower(*stripped);
    if (!include_audio &&
        (lower.contains("audio") || lower.contains("av_ca") || lower.contains("a2v"))) {
        return std::nullopt;
    }
    // A leading dot lets the same token replacement cover root and nested modules.
    std::string key = "." + std::string(*stripped);
    replace(key, ".to_out.0.", ".to_out.");
    replace(key, ".ff.net.0.proj.", ".ff.project_in.proj.");
    replace(key, ".ff.net.2.", ".ff.project_out.");
    replace(key, ".audio_ff.net.0.proj.", ".audio_ff.project_in.proj.");
    replace(key, ".audio_ff.net.2.", ".audio_ff.project_out.");
    return key.substr(1, key.size() - 1 - std::string_view(".weight").size());
}

std::string adapter_checkpoint_base(std::string_view logical) {
    std::string key = "." + std::string(logical) + ".weight";
    replace(key, ".to_out.", ".to_out.0.");
    replace(key, ".ff.project_in.proj.", ".ff.net.0.proj.");
    replace(key, ".ff.project_out.", ".ff.net.2.");
    replace(key, ".audio_ff.project_in.proj.", ".audio_ff.net.0.proj.");
    replace(key, ".audio_ff.project_out.", ".audio_ff.net.2.");
    return key.substr(1, key.size() - 1 - std::string_view(".weight").size());
}

std::set<std::string> adapter_key_categories(std::string_view key) {
    std::set<std::string> categories;
    if (key.contains("video_to_audio") || key.contains("audio_to_video")) {
        categories.insert("cross");
    } else if (key.contains("audio_") || key.ends_with("_ca_audio")) {
        categories.insert("audio");
    } else {
        categories.insert("video");
    }
    if (key.contains("to_gate_logits")) {
        categories.insert("gate");
    } else if (key.contains("to_q") || key.contains("to_k") || key.contains("to_v") ||
               key.contains("to_out")) {
        categories.insert("attn");
    } else if (key.contains("ff")) {
        categories.insert("ff");
    }
    if (key.contains("av_ca") || key.contains("a2v") || key.contains("v2a")) {
        categories.insert("av_ca");
    }
    if (key.contains("adaln")) {
        categories.insert("adaln");
    }
    if (key.contains("prompt_adaln")) {
        categories.insert("prompt_adaln");
        categories.insert("prompt_scale_shift");
    }
    if (key.contains("scale_shift")) {
        categories.insert("scale_shift");
    }
    if (key.contains("prompt_scale_shift")) {
        categories.insert("prompt_scale_shift");
    }
    if (key.contains("gate_adaln")) {
        categories.insert("gate_adaln");
    }
    const auto segments = parts(key);
    // Where a target sits: in a transformer block, or outside them, where the input and output
    // projections have names of their own.
    categories.insert(adapter_key_block(key) ? "blocks" : "global");
    if (segments.front() == "patchify_proj" || segments.front() == "audio_patchify_proj") {
        categories.insert("patchify_proj");
    } else if (segments.front() == "proj_out" || segments.front() == "audio_proj_out") {
        categories.insert("proj_out");
    }
    const auto block = std::find(segments.begin(), segments.end(), "transformer_blocks");
    if (block != segments.end() && segments.end() - block > 2) {
        constexpr auto kModules = std::to_array<std::string_view>(
            {"attn1", "attn2", "audio_attn1", "audio_attn2", "video_to_audio_attn",
             "audio_to_video_attn", "ff", "audio_ff"});
        constexpr auto kProjections = std::to_array<std::string_view>(
            {"to_q", "to_k", "to_v", "to_out", "to_gate_logits", "project_in", "project_out"});
        const auto module = block + 2;
        if (contains(kModules, *module)) {
            categories.emplace(*module);
        }
        for (auto projection = module; projection != segments.end(); ++projection) {
            if (contains(kProjections, *projection)) {
                categories.emplace(*projection);
                break;
            }
        }
    }
    if (categories.contains("adaln") || categories.contains("attn2") ||
        categories.contains("audio_attn2") || categories.contains("cross")) {
        categories.insert("cross_control");
    }
    for (const std::string_view name : {"cross", "gate", "adaln", "prompt_adaln", "scale_shift",
                                        "prompt_scale_shift", "gate_adaln", "av_ca"}) {
        if (categories.contains(std::string(name))) {
            categories.insert("distill_control");
            break;
        }
    }
    return categories;
}

std::optional<std::int64_t> adapter_key_block(std::string_view key) {
    const auto segments = parts(key);
    const auto block = std::find(segments.begin(), segments.end(), "transformer_blocks");
    if (block == segments.end() || block + 1 == segments.end()) {
        return std::nullopt;
    }
    const std::optional<std::uint64_t> number = text::unsigned_text(*(block + 1));
    if (!number || *number > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        return std::nullopt;
    }
    return static_cast<std::int64_t>(*number);
}

}  // namespace kinomtl::ltx2
