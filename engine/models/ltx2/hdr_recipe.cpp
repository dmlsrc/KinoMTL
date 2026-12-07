#include "kinomtl/ltx2/hdr_recipe.hpp"

#include <algorithm>
#include <charconv>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

#include "engine/runtime/safetensors.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::ltx2 {

namespace {

// Lightricks ships the caption an IC-LoRA was trained with as precomputed contexts in a file named
// like ltx-2.3-22b-ic-lora-hdr-scene-emb.safetensors beside it.
constexpr std::string_view kSceneEmbeddingSuffix = "scene-emb.safetensors";
constexpr std::string_view kReferenceDownscaleFactor = "reference_downscale_factor";

// `text` without the ASCII whitespace at its ends, as Python's str.strip() takes it from these
// headers.
std::string stripped(std::string_view text) {
    constexpr std::string_view kSpace = " \t\n\r\f\v";
    const std::size_t first = text.find_first_not_of(kSpace);
    if (first == std::string_view::npos) {
        return {};
    }
    return std::string(text.substr(first, text.find_last_not_of(kSpace) - first + 1));
}

std::string lowered(std::string text) {
    std::ranges::transform(text, text.begin(), [](unsigned char c) {
        return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    });
    return text;
}

// A metadata value, stripped; `fallback` when the header has none.
std::string metadata_value(const runtime::SafetensorsFile& file, std::string_view key,
                           std::string_view fallback = {}) {
    const auto found = file.metadata().find(key);
    return stripped(found == file.metadata().end() ? fallback : std::string_view(found->second));
}

// A declared reference_downscale_factor, stripped, as Python's int() reads it: a sign, then digits
// with single underscores between them. One past int64 is no factor of 1 either, so it reads as the
// largest.
std::optional<std::int64_t> parse_reference_factor(std::string_view text) {
    const bool negative = text.starts_with('-');
    if (negative || text.starts_with('+')) {
        text.remove_prefix(1);
    }
    std::string digits;
    bool valid = !text.empty();
    for (std::size_t i = 0; valid && i < text.size(); ++i) {
        if (text[i] >= '0' && text[i] <= '9') {
            digits += text[i];
        } else {
            valid = text[i] == '_' && i > 0 && i + 1 < text.size() && text[i - 1] != '_' &&
                    text[i + 1] != '_';
        }
    }
    std::int64_t value = 0;
    if (valid) {
        const char* const end = std::to_address(digits.end());
        const auto [stop, error] = std::from_chars(digits.data(), end, value);
        if (error == std::errc::result_out_of_range) {
            value = std::numeric_limits<std::int64_t>::max();
        } else {
            valid = error == std::errc() && stop == end;
        }
    }
    if (!valid) {
        return std::nullopt;
    }
    return negative ? -value : value;
}

std::int64_t hdr_reference_factor(const AdapterSelection& selection, const std::string& raw) {
    if (const auto factor = parse_reference_factor(raw)) {
        return *factor;
    }
    throw Error("HDR adapter " + selection.path.string() +
                " has invalid reference_downscale_factor='" + raw + "'");
}

// The one scene embedding in the IC-LoRA's directory.
std::filesystem::path scene_embedding_beside(const std::filesystem::path& adapter) {
    const std::filesystem::path directory = adapter.parent_path();
    std::vector<std::filesystem::path> candidates;
    std::error_code error;
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(
             directory.empty() ? std::filesystem::path(".") : directory, error)) {
        if (entry.path().filename().string().ends_with(kSceneEmbeddingSuffix)) {
            candidates.push_back(entry.path());
        }
    }
    std::ranges::sort(candidates);
    if (candidates.size() == 1) {
        return candidates.front();
    }
    if (candidates.empty()) {
        throw Error(
            "the HDR IC-LoRA was trained with one fixed caption, which Lightricks ships as a "
            "scene-emb file beside the adapter, and " +
            directory.string() +
            " holds none; download it there or pass it with --text-conditioning (a --prompt "
            "replaces it)");
    }
    std::string names;
    for (const std::filesystem::path& candidate : candidates) {
        names += (names.empty() ? "" : ", ") + candidate.filename().string();
    }
    throw Error(directory.string() + " holds several scene embeddings (" + names +
                "); pass the HDR adapter's own with --text-conditioning");
}

}  // namespace

void check_reference_video_adapter(const std::filesystem::path& path, int stage) {
    try {
        const runtime::SafetensorsFile file(path);
        const auto declared = file.metadata().find(kReferenceDownscaleFactor);
        if (declared == file.metadata().end()) {
            return;
        }
        const std::string raw = stripped(declared->second);
        const auto factor = parse_reference_factor(raw);
        if (!factor) {
            throw Error(path.string() + " has invalid reference_downscale_factor=" +
                        text::shown_quoted(raw) + ". Expected an integer");
        }
        if (*factor != 1) {
            throw Error(path.string() + " declares reference_downscale_factor=" + text::shown(raw) +
                        ". SDR reference video requires reference_downscale_factor=1");
        }
    } catch (const Error& error) {
        throw Error("SDR reference video stage " + std::to_string(stage) + " adapter " +
                    error.what());
    }
}

int default_stages(ModelGeneration generation, bool conversion) noexcept {
    return conversion && generation == ModelGeneration::ltx25 ? 1 : 2;
}

HdrConversion resolve_hdr_conversion(const HdrConversionRun& run) {
    const bool ltx23 = run.generation == ModelGeneration::ltx23;
    const std::string generation(generation_name(run.generation));
    // The IC-LoRA among the adapters, by what each declares.
    // An adapter's reference_downscale_factor when it declares itself the IC-LoRA.
    const auto declared = [&](const AdapterSelection& selection) -> std::optional<std::int64_t> {
        // An entry without a file, a known adapter not found or not looked for, is not it.
        if (selection.path.empty()) {
            return std::nullopt;
        }
        const runtime::SafetensorsFile file(selection.path);
        const std::string transform = lowered(metadata_value(file, "hdr_transform"));
        if (ltx23) {
            if (transform.empty()) {
                return std::nullopt;
            }
            if (transform != "logc3") {
                throw Error("HDR adapter " + selection.path.string() +
                            " declares unsupported hdr_transform='" + transform + "'");
            }
            return hdr_reference_factor(selection,
                                        metadata_value(file, kReferenceDownscaleFactor, "1"));
        }
        if (!transform.empty() && transform != "acescct") {
            throw Error("HDR adapter " + selection.path.string() + " declares hdr_transform='" +
                        transform + "'; LTX-2.5 converts in ACEScct");
        }
        const std::string raw = metadata_value(file, kReferenceDownscaleFactor);
        return raw.empty() ? std::nullopt : std::optional(hdr_reference_factor(selection, raw));
    };
    struct Match {
        std::size_t index;
        std::int64_t factor;
    };
    std::vector<Match> matches;
    for (std::size_t i = 0; i < run.adapters.size(); ++i) {
        if (const std::optional<std::int64_t> factor = declared(run.adapters[i])) {
            matches.push_back({i, *factor});
        }
    }
    // The found IC-LoRA when the run names none, at Lightricks' fixed strength.
    AdapterSelection found;
    found.path = run.found;
    if (matches.empty() && !run.found.empty()) {
        if (const std::optional<std::int64_t> factor = declared(found)) {
            matches.push_back({run.adapters.size(), *factor});
        }
    }
    if (matches.empty()) {
        throw Error(std::string(ltx23 ? "LTX-2.3 HDR requires a LoRA that explicitly declares "
                                        "hdr_transform=logc3"
                                      : "LTX-2.5 SDR-to-HDR conversion requires its IC-LoRA, an "
                                        "adapter that declares reference_downscale_factor") +
                    "; " + hdr_adapter_hint(run.generation));
    }
    if (matches.size() != 1) {
        throw Error(ltx23 ? "LTX-2.3 HDR requires exactly one explicitly declared HDR adapter"
                          : "LTX-2.5 SDR-to-HDR conversion requires exactly one IC-LoRA adapter");
    }
    const bool taken = matches.front().index == run.adapters.size();
    const AdapterSelection& selection = taken ? found : run.adapters[matches.front().index];

    // The recipe's facts, checked in order.
    if (matches.front().factor != 1) {
        throw Error("the supported LTX-" + generation +
                    " HDR profile requires reference_downscale_factor=1");
    }
    if (!selection.exclude.empty()) {
        throw Error("the HDR adapter cannot use adapter target exclusions");
    }
    if (!selection.include.empty()) {
        throw Error("the HDR adapter cannot use adapter target inclusions");
    }
    if (selection.by_step(1) || selection.by_step(2)) {
        throw Error(
            "the HDR adapter cannot use a sigma window or a list of strengths by step: it "
            "converts at every step");
    }
    if (!run.reference) {
        throw Error("the LTX-" + generation +
                    " HDR IC-LoRA is a video-to-video SDR-to-HDR converter and requires an SDR "
                    "hdr_reference video; without a reference track it runs off-distribution, so "
                    "text-only HDR is not supported");
    }
    for (int stage = 1; stage <= run.stages; ++stage) {
        if (selection.strength_for_stage(stage) <= 0.0) {
            throw Error("the HDR adapter must have positive strength in every stage it runs");
        }
    }
    if (run.audio) {
        throw Error("the supported LTX-" + generation + " HDR IC-LoRA recipe is video-only");
    }
    if (run.generated_keyframes != 0) {
        throw Error("the LTX-" + generation +
                    " HDR IC-LoRA recipe does not support generated keyframes");
    }
    if (run.images) {
        throw Error("LTX-" + generation +
                    " HDR reference conditioning uses hdr_reference, not image/keyframe "
                    "conditioning");
    }
    HdrConversion conversion;
    conversion.producer = ltx23 ? kLtx23HdrProducer : kLtx25HdrProducer;
    conversion.adapter = matches.front().index;
    conversion.adapter_path = selection.path;
    conversion.found = taken;
    conversion.reference_downscale_factor = matches.front().factor;
    conversion.stage1_strength = selection.strength_for_stage(1);
    if (run.stages == 2) {
        conversion.stage2_strength = selection.strength_for_stage(2);
    }
    if (!run.text_given) {
        conversion.scene_embedding = scene_embedding_beside(selection.path);
    }
    conversion.stages = run.stages;
    if (!ltx23) {
        conversion.conditioning_fps_cap = kHdrConversionPositionFps;
    }
    return conversion;
}

void check_hdr_adapter_placement(std::span<const AdapterReceipt> receipts,
                                 const std::filesystem::path& adapter, int stage) {
    const std::filesystem::path target = adapter.lexically_normal();
    const AdapterReceipt* found = nullptr;
    std::size_t count = 0;
    for (const AdapterReceipt& receipt : receipts) {
        if (receipt.stage == stage && receipt.path.lexically_normal() == target) {
            found = &receipt;
            ++count;
        }
    }
    if (count != 1) {
        throw Error("HDR stage " + std::to_string(stage) + " expected one placement receipt for " +
                    adapter.string() + ", got " + std::to_string(count));
    }
    if (found->complete_targets == 0 || found->placed_targets != found->complete_targets) {
        throw Error("HDR stage " + std::to_string(stage) +
                    " adapter is not structurally complete: placed " +
                    std::to_string(found->placed_targets) + "/" +
                    std::to_string(found->complete_targets) + " targets");
    }
}

}  // namespace kinomtl::ltx2
