// An HDR conversion's recipe: from the run and the
// adapters' own metadata, never from a list of known files. Which adapter is the generation's
// SDR-to-HDR IC-LoRA, what the recipe refuses, the scene embedding Lightricks ships beside the
// adapter as the one caption it was trained with, and the layout the adapter was published with.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>

#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/model_files.hpp"

namespace kinomtl::ltx2 {

// The producers the run records name the two conversions by.
inline constexpr std::string_view kLtx23HdrProducer = "ltx23-hdr-ic-lora";
inline constexpr std::string_view kLtx25HdrProducer = "ltx25-sdr-to-hdr-ic-lora";

// The denoising stages a run takes when it names none: an LTX-2.5 conversion's 1, at the output
// size, the layout Lightricks published its IC-LoRA with; every other run's 2.
int default_stages(ModelGeneration generation, bool conversion) noexcept;

// What a conversion's recipe looks at in its run.
struct HdrConversionRun {
    ModelGeneration generation = ModelGeneration::ltx25;
    // The run's adapters as it takes them, the distilled one among them; one without a path, a
    // known adapter a resource-only run did not find or one no stage of the run takes, is never
    // the IC-LoRA.
    std::span<const AdapterSelection> adapters;
    bool reference = false;  // an SDR reference video, --hdr-reference
    int stages = 2;          // the run's, resolved
    bool audio = false;
    std::int64_t generated_keyframes = 0;
    bool images = false;
    // A prompt, a text station or the unconditional prompt, which keeps the scene embedding out.
    bool text_given = false;
    // The generation's IC-LoRA the model files found (ModelFiles::hdr_adapter), taken at strength 1
    // in every stage, as Lightricks fixes it, when no adapter of the run declares one; empty for
    // none.
    std::filesystem::path found;
};

// A conversion's recipe facts.
struct HdrConversion {
    std::string_view producer;
    // The IC-LoRA's place among the run's adapters; for a found one, after them, where the run
    // adds it.
    std::size_t adapter = 0;
    std::filesystem::path adapter_path;
    bool found = false;  // the run found the IC-LoRA rather than naming it
    std::int64_t reference_downscale_factor = 1;
    double stage1_strength = 1.0;
    std::optional<double> stage2_strength;  // a run of two stages'
    // The *scene-emb.safetensors beside the IC-LoRA, for a run that names no text; else empty.
    std::filesystem::path scene_embedding;
    int stages = 2;
    // The frame rate LTX-2.5's conversion counts its positions' time at most
    // (kHdrConversionPositionFps); none for LTX-2.3's.
    std::optional<double> conditioning_fps_cap;
};

// `run`'s recipe, in this order. The IC-LoRA: LTX-2.3's the one adapter declaring a nonempty
// hdr_transform (stripped, lowercase), which must be logc3, its reference_downscale_factor 1 when
// absent; LTX-2.5's the one declaring a reference_downscale_factor, every hdr_transform declared
// acescct; the found one, by the same rule, when no adapter is. Then the factor 1, no exclusions
// on the IC-LoRA, a reference, the IC-LoRA's strength above 0 in every stage, no audio, no
// generated keyframes and no images; then, for a run that names no text, its scene embedding, the
// one *scene-emb.safetensors in the IC-LoRA's directory. Reads the adapters' headers. Throws
// kinomtl::Error with the recipe's messages, a missing IC-LoRA's with where it was looked for.
HdrConversion resolve_hdr_conversion(const HdrConversionRun& run);

// That `stage`'s placements of the run's adapters hold the IC-LoRA at `adapter` once, complete:
// every target it has placed, and at least one. Throws kinomtl::Error.
void check_hdr_adapter_placement(std::span<const AdapterReceipt> receipts,
                                 const std::filesystem::path& adapter, int stage);

}  // namespace kinomtl::ltx2
