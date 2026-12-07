// A refiner: another transformer that runs stage 2 in place of the run's own. KinoMTL knows
// NVIDIA's two SoL refiners, each a fine-tune of a generation's distilled transformer that refines
// the upscaled draft in one deterministic Euler step: SoL-Refiner-LTX-2.3-One-Step
// (Efficient-Large-Model/SoL-Refiner-LTX-2.3-One-Step), LTX-2.3's, and
// SoL-Refiner-LTX-2.5-for-MiniMax-H3 (Efficient-Large-Model/SoL-Refiner-LTX-2.5-for-MiniMax-H3),
// LTX-2.5's. The configuration resolves its schedule and sampler into the request's stage-2 ones;
// this header names them and finds their transformers.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include "kinomtl/ltx2/model_files.hpp"

namespace kinomtl::ltx2 {

// The transformer that runs stage 2: the run's own (distilled), whatever adapters its stage-2
// profile adds, a refiner adapter's among them, or a SoL refiner's, LTX-2.3's or LTX-2.5's.
enum class RefinerKind : std::uint8_t { distilled, sol23, sol25 };

// "distilled", "sol23" or "sol25", as --refiner spells them.
std::string_view refiner_name(RefinerKind kind) noexcept;

// The generation a SoL refiner was made from, whose stock text conditioning is its recipe's:
// sol23's LTX-2.3, sol25's LTX-2.5. Throws kinomtl::Error for distilled, which is no refiner.
ModelGeneration refiner_generation(RefinerKind kind);

// What stage 2 does with the run's audio, whatever runs it, as --refiner-audio names it (the
// request's refiner_audio). frozen: stage 1's audio latent feeds the stage's audio branch beside
// the video, at sigma 0 for its tokens' timesteps, its prompt modulation and the video's A/V gate,
// and is never noised, drawn for or stepped, as LTX holds a modality fixed, so the video attends
// to the audio it plays with and the soundtrack stays stage 1's. refined: the audio noised to the
// stage's first level and denoised with the video, its noise drawn after the video's, the
// soundtrack stage 2's. isolated: the video alone, the audio branch neither bound nor run, the
// soundtrack stage 1's. A run without audio has nothing to freeze or refine, and its stage 2 runs
// the video alone.
enum class RefinerAudio : std::uint8_t { frozen, refined, isolated };

// "frozen", "refined" or "isolated".
std::string_view refiner_audio_name(RefinerAudio audio) noexcept;

// The Hugging Face repository of a SoL refiner, as refiner_repo gives it, and the folder in it
// that holds its transformer under Diffusers' names, sharded.
inline constexpr std::string_view kSol23RefinerRepo =
    "Efficient-Large-Model/SoL-Refiner-LTX-2.3-One-Step";
inline constexpr std::string_view kSol25RefinerRepo =
    "Efficient-Large-Model/SoL-Refiner-LTX-2.5-for-MiniMax-H3";
inline constexpr std::string_view kSolRefinerFolder = "transformer";

// The repository of `kind`'s refiner. Throws kinomtl::Error for distilled.
std::string_view refiner_repo(RefinerKind kind);

// A refiner's stage: another transformer runs stage 2 in place of the run's own, on the request's
// stage-2 schedule, sampler, adapters (its stage-2 profile, which the configuration keeps the
// distilled entry out of: the refiner replaces that distillation) and audio (refiner_audio), the
// audio with its own text's audio context. Image conditions condition it as they condition any
// stage 2. A draft and a decode restart ignore it.
struct RefinerStage {
    // The refiner's transformer: a native checkpoint or a Diffusers transformer folder.
    std::filesystem::path transformer;
    // The stage's prompt tensors, from the first of these that is given: a text station,
    // `text_conditioning`; `prompt` encoded with `text_encoder`, the refiner's generation's text
    // encoder (LTX-2.3's Gemma 3 folder, or LTX-2.5's Gemma 4 file), and the connectors, and for
    // LTX-2.3 the feature projection, of the checkpoint `text_connectors` (a stock file of the
    // refiner's generation, since SoL's transformer holds none), as its recipe encodes it; else
    // the run's own text conditioning, encoded or read for stage 1. The configuration gives the
    // second only to a run of the other generation; a run of the refiner's own generation's text
    // already is the recipe's.
    std::filesystem::path text_conditioning;
    std::optional<std::string> prompt;
    std::filesystem::path text_encoder;
    std::filesystem::path text_connectors;
};

// The refiner's transformer a run takes, found or named, and what it is.
struct RefinerFiles {
    std::filesystem::path transformer;  // a native file or a Diffusers transformer folder
    ModelGeneration generation = ModelGeneration::ltx23;
    // The cached snapshot it came from and that snapshot's revision; empty when it was named.
    std::filesystem::path snapshot;
    std::string revision;
};

// `kind`'s transformer: `named` when given, a file or a folder; else transformer/ of the cached
// main snapshot of its repository under `hf_home` (resolve_cached_snapshot). Either is opened as
// the transformer's files, so that a wrong one stops the run before it starts, and its generation
// read from them (transformer_generation), which must be the refiner's. Throws kinomtl::Error for
// distilled, for a named path that is not there or not a transformer, for a transformer of the
// other generation, naming the refiner made for it, and, saying where it looked and giving the
// download command for the transformer/ folder alone, when none is found.
RefinerFiles find_refiner(RefinerKind kind, const std::filesystem::path& named,
                          const std::filesystem::path& hf_home);

// A refiner's recipe text files, its generation's stock text, for a run of the other generation,
// whose own text is not that: for LTX-2.3, Gemma 3, the folder of `variant`'s cached main snapshot
// that holds config.json, and a stock LTX-2.3 checkpoint for the feature projection and
// connectors, ltx-2.3-22b-distilled-1.1, then 1.0, then ltx-2.3-22b-dev.safetensors in LTX-2.3's
// cached main snapshot; for LTX-2.5, its Gemma 4 file, which holds the feature projection, and its
// stock transformer file for the connectors, the distilled one, then the dev one, in LTX-2.5's
// cached main snapshot. Each with its snapshot's revision.
struct RefinerTextFiles {
    std::filesystem::path text_encoder;
    std::string text_encoder_revision;
    std::filesystem::path text_connectors;
    std::string text_connectors_revision;
};

// Finds both for `generation`'s refiner. Throws kinomtl::Error for a missing one, giving its
// download command and the two ways around it, --refiner-text run and --refiner-text-conditioning.
RefinerTextFiles find_refiner_text(ModelGeneration generation, GemmaVariant variant,
                                   const std::filesystem::path& hf_home);

// The download command of `kind`'s transformer folder alone, for errors and docs. Throws
// kinomtl::Error for distilled.
std::string refiner_download_command(RefinerKind kind);

}  // namespace kinomtl::ltx2
