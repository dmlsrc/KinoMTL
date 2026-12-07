// LTX's model files for a run: every file a person names is the one used, and the rest come from an
// LTX-2.5 pack directory, an LTX-2.3 checkpoint, or the Hugging Face cache's snapshot of the
// repository's main.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "kinomtl/ltx2/options.hpp"

namespace kinomtl::ltx2 {

enum class ModelGeneration { ltx23, ltx25 };

// "2.3" or "2.5", as --model-generation spells them.
std::string_view generation_name(ModelGeneration generation) noexcept;

// --gemma-variant, LTX-2.3's Gemma 3 source: the QAT-unquantized release LTX-2.3 pairs,
// Lightricks/gemma-3-12b-it-qat-q4_0-unquantized, or the plain instruction-tuned one,
// google/gemma-3-12b-it.
enum class GemmaVariant { qat, plain };

// "qat" or "plain".
std::string_view gemma_variant_name(GemmaVariant variant) noexcept;

// The model options, their paths as configuration gives them, a leading ~ already expanded. Each
// named file must exist.
struct ModelFileRequest {
    // --model-generation. Unset: the generation of --transformer-path's file or folder when it
    // names one and --weights-path does not, otherwise LTX-2.5, whose prompts KinoMTL encodes.
    std::optional<ModelGeneration> generation;
    // --weights-path: an LTX-2.5 pack directory, the official subdirectories kept or the files'
    // own names in its root; or an LTX-2.3 checkpoint, which holds the transformer and both VAEs.
    std::filesystem::path weights;
    // --transformer-path: a native transformer file or checkpoint, or a Diffusers transformer
    // folder (diffusion_pytorch_model.safetensors.index.json and its shards, or
    // diffusion_pytorch_model.safetensors).
    std::filesystem::path transformer;
    // --text-encoder-path: LTX-2.5's Gemma 4 file, or LTX-2.3's Gemma 3 folder, which holds
    // tokenizer.json and the model's safetensors.
    std::filesystem::path text_encoder;
    GemmaVariant gemma_variant = GemmaVariant::qat;  // --gemma-variant
    std::filesystem::path video_vae;                 // --video-vae-path: the video decoder's VAE
    // --video-vae: the video decoder, whose VAE file also serves the run's image and reference
    // encoding and the upscaler's latent statistics.
    VideoDecoderKind video_decoder = VideoDecoderKind::conv;
    std::filesystem::path audio_vae;         // --audio-vae-path: the audio VAE and vocoder
    std::filesystem::path spatial_upscaler;  // --spatial-upscaler-path
    std::filesystem::path duration_head;     // --duration-head-path: LTX-2.5's
    // --hf-home, whose hub/ holds the snapshots.
    std::filesystem::path hf_home;
    // An adapter entry marked distilled: the run pairs the generation's dev transformer with
    // Lightricks' distilled adapter, distilled_adapter when the entry names its file and the
    // official one otherwise.
    bool distilled = false;
    std::filesystem::path distilled_adapter;
    // --hdr, and --hdr-reference beside it: an HDR conversion, or any LTX-2.3 HDR run, whose only
    // HDR is one, looks for the generation's SDR-to-HDR IC-LoRA.
    bool hdr = false;
    bool hdr_reference = false;
};

// What a run's transformer is, as far as its file says: the generation's dev transformer or its
// distilled one, each recognized by its file name or as the file at its place beside the named
// model files or in the generation's cached main snapshot (LTX-2.3's FP8 files by their names);
// other for any other file, a Diffusers transformer folder among them, whose tensors do not say.
enum class TransformerKind : std::uint8_t { other, dev, distilled };

// The files a run reads; an empty path is one that was neither named nor found.
struct ModelFiles {
    ModelGeneration generation = ModelGeneration::ltx25;
    std::filesystem::path transformer;  // a native file, or a Diffusers transformer folder
    // The checkpoint whose text connectors, and for LTX-2.3 feature projection, encode the
    // transformer's prompts: the transformer file itself when it holds them; for a Diffusers
    // transformer folder, or a named transformer file without them, the generation's stock file,
    // found as the run's other files are (find_model_files); empty when none was found.
    std::filesystem::path connectors;
    // A Diffusers pipeline's own connectors folder beside a named transformer folder, which is not
    // read: the run uses `connectors` instead; empty when there is none.
    std::filesystem::path unread_connectors;
    std::filesystem::path text_encoder;  // LTX-2.5's Gemma 4 file, or LTX-2.3's Gemma 3 folder
    std::filesystem::path video_vae;
    std::filesystem::path audio_vae;
    std::filesystem::path spatial_upscaler;
    // LTX-2.5's duration head, named or found with the other files; LTX-2.3 has none.
    std::filesystem::path duration_head;
    // A distilled request's adapter file, named or found; empty for any other request.
    std::filesystem::path distilled_adapter;
    // What the transformer is (TransformerKind), which an adapter made for one of them is checked
    // against.
    TransformerKind transformer_kind = TransformerKind::other;
    // An HDR conversion's IC-LoRA, found (find_model_files); empty when it is not there, which the
    // recipe refuses unless the run names one, and for any other request.
    std::filesystem::path hdr_adapter;
    // The snapshot the files that were not named came from, and its revision; empty when none
    // did.
    std::filesystem::path snapshot;
    std::string revision;
    // The revision of the Gemma 3 snapshot the text encoder came from; empty when it was named or
    // is missing.
    std::string text_encoder_revision;
    // The revision of LTX-2.5's snapshot an LTX-2.3 run's diffusion video VAE came from; empty when
    // it was named, found beside the named files or is missing, and for any other run.
    std::string video_vae_revision;
};

// A cached snapshot: the repository, its main's revision and the snapshot's directory.
struct CachedSnapshot {
    std::string repo_id;
    std::string revision;
    std::filesystem::path path;
};

// The snapshot of the Hub repository `repo_id` ("owner/name") that its local main names, without
// the network: the revision in HF_HOME/hub/models--OWNER--NAME/refs/main, trimmed of ASCII's
// spaces and line breaks, 40 to 64 lowercase hex digits, whose snapshots/REVISION directory must
// exist; its path with symbolic links resolved. Throws kinomtl::Error, saying why, when there is no
// such ref, it holds no revision, or its snapshot is missing.
CachedSnapshot resolve_cached_snapshot(const std::filesystem::path& hf_home,
                                       std::string_view repo_id);

// The run's files. A pack directory must hold the transformer, the text encoder and the video
// decoder's VAE unless they are named, and gives the audio VAE and the upscaler when it holds
// them; it is refused for LTX-2.3. An LTX-2.3 checkpoint gives the transformer, the audio VAE and
// the conv decoder's video VAE that are not named, and the upscaler is the one beside it, version
// 1.1 before 1.0, or the one in LTX-2.3's main snapshot. Without --weights-path, LTX-2.3's files
// come from the distilled checkpoint in LTX-2.3's main snapshot, 1.1 before 1.0, unless every
// file it would give is named; LTX-2.5's from the first of the named transformer's pack (its
// directory, or the one above a diffusion_models directory) when that holds any LTX-2.5 file,
// then LTX-2.5's main snapshot, that holds every one of the transformer, the text encoder and the
// video decoder's VAE that is not named, and gives every other file it holds that is not.
// LTX-2.3's text encoder, unless named, is the main snapshot of the Gemma variant's repository
// when that holds config.json, and none otherwise. Throws kinomtl::Error for a named file that
// does not exist, a named text encoder that is not the generation's kind, a file for LTX-2.5 and
// a folder for LTX-2.3, a named video VAE that does not hold the request's decoder, a pack that
// lacks a required file, no usable main snapshot of the generation with files still to find
// (except LTX-2.5's with a named transformer), or a named generation that is not the
// transformer's.
//
// A named transformer may be a Diffusers transformer folder; a directory that holds neither its
// index nor its one file is refused. The text connectors (connectors) are the transformer file's
// own when it holds them. For a Diffusers transformer folder, which holds none, and a named
// transformer file without them, they are the generation's stock file's: LTX-2.3's checkpoint
// --weights-path names, else the distilled checkpoint in LTX-2.3's main snapshot, 1.1 before 1.0,
// then its dev checkpoint ltx-2.3-22b-dev.safetensors;
// LTX-2.5's distilled transformer file, then its dev one, beside --weights-path and the named
// transformer (at its place in the repository or by its own name), then in LTX-2.5's main
// snapshot. Not finding them is no error here. A Diffusers pipeline's connectors folder beside a
// named transformer folder is not read (unread_connectors).
//
// The conv decoder's VAE is LTX-2.5's vae/ltx-2.5-video-vae-conv-bf16.safetensors or LTX-2.3's
// checkpoint. The diffusion decoder's is LTX-2.5's vae/ltx-2.5-video-vae-bf16.safetensors for
// either generation, whose encoder and latent statistics are the conv VAE's. A named video VAE is
// read for the request's decoder here, so that a wrong file stops the run before it starts rather
// than at its decode: one that holds the other decoder, or none, is refused, saying which
// --video-vae decodes with it and where the decoder's VAE is. LTX-2.5 finds the diffusion
// decoder's as it finds the conv VAE; LTX-2.3 beside --weights-path (the checkpoint's folder),
// then beside a named transformer (its folder, or the pack above a diffusion_models folder), at
// its place in LTX-2.5's repository or by its own name; then in LTX-2.5's main snapshot, whose
// revision is kept apart. Not finding it is no error here.
//
// A distilled request takes the generation's dev transformer, unless one is named, in place of
// its distilled one: LTX-2.3's ltx-2.3-22b-dev.safetensors, LTX-2.5's
// diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors. Its adapter is the named file,
// else LTX-2.3's ltx-2.3-22b-distilled-lora-384-1.1.safetensors or LTX-2.5's
// loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors. Each is found beside --weights-path (the
// pack directory, or the checkpoint's folder), the adapter then beside a named transformer (its
// folder, or the pack above a diffusion_models folder), at its place in the repository or by its
// own name; then in the generation's main snapshot. The rest come as for that transformer. Throws
// kinomtl::Error, with the download command, when either is not found, and for a named
// transformer that is the generation's distilled one, which the adapter would distill again.
//
// Every run records what its transformer is (transformer_kind): with the distilled adapter, the dev
// transformer it takes, when its file is the dev one; else the generation's dev or distilled file,
// by its name or at its place beside the named model files or in the generation's main snapshot.
//
// An HDR conversion, and any LTX-2.3 HDR run, looks for Lightricks' SDR-to-HDR IC-LoRA of the
// generation: LTX-2.3's ltx-2.3-22b-ic-lora-hdr-0.9.safetensors from
// Lightricks/LTX-2.3-22b-IC-LoRA-HDR, LTX-2.5's ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors from
// Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR. It is found beside the named model files, by its own
// name or in a loras folder there, then in its repository's main snapshot; not finding it is no
// error here.
ModelFiles find_model_files(const ModelFileRequest& request);

// A file of a Hugging Face repository, found as a named adapter's file is (find_repository_file):
// its path, empty when it was not found; the cached snapshot's revision when it came from there;
// and, when the repository has no usable cached main snapshot, why, for a message.
struct RepositoryFile {
    std::filesystem::path path;
    std::string revision;
    std::string why_not_cached;
};

// One of `files`, paths in the Hugging Face repository `repo`, each the same file under another
// name after the first (a ComfyUI copy), the first found in this order: beside the named model
// files, --weights-path's folder and then a named transformer's (its folder, or the pack above a
// diffusion_models folder), each file at its path in the repository, then by its file name alone,
// directly in the folder or in a loras folder there; then each at its path in the repository's
// cached main snapshot under the request's hf_home. A PEFT export's adapter_model.safetensors,
// which every such export is named, is looked for at its path in the repository alone, with the
// adapter_config.json beside it. The path is kept as found: a cached file's is the snapshot's, not
// its blob's, so that a configuration beside it is read. The named paths are not checked here.
RepositoryFile find_repository_file(const ModelFileRequest& request, std::string_view repo,
                                    std::span<const std::string> files);

// "download it: `hf download REPO FILE` (or by hand from https://huggingface.co/REPO)", for a
// missing file's message; for a PEFT export's adapter_model.safetensors, with the
// adapter_config.json beside it, which gives the export's scale.
std::string download_hint(std::string_view repo, std::string_view file);

// Where a missing HDR IC-LoRA was looked for and how to get it, for the recipe's refusal: "it was
// not found beside the named model files or in the cached main snapshot of REPO; name its file
// with --adapter PATH, or download it with its scene embedding: `hf download REPO FILE SCENE`".
std::string hdr_adapter_hint(ModelGeneration generation);

// The strength Lightricks' workflows give `generation`'s distilled adapter on the dev transformer,
// in both stages: LTX-2.3's file holds twice the distillation, so 0.5, and LTX-2.5's the
// distillation itself, so 1.
double distilled_adapter_strength(ModelGeneration generation) noexcept;

// A file or folder found in a cached main snapshot: its path, the snapshot's revision, and why it
// was not found (path empty), for an error message.
struct CachedFile {
    std::filesystem::path path;
    std::string revision;
    std::string why_not;
};

// The stock checkpoint whose text connectors, and for LTX-2.3 feature projection, encode
// `generation`'s prompts, in the generation's cached main snapshot: LTX-2.3's distilled
// checkpoint, 1.1 before 1.0, then its dev checkpoint; LTX-2.5's distilled transformer file, then
// its dev one. Does not open them.
CachedFile cached_connectors(const std::filesystem::path& hf_home, ModelGeneration generation);

// LTX-2.3's Gemma 3 folder for `variant`: its repository's cached main snapshot when that holds
// config.json.
CachedFile cached_gemma3(const std::filesystem::path& hf_home, GemmaVariant variant);

// `generation`'s stock text encoder: LTX-2.3's Gemma 3 folder for `variant` (cached_gemma3), or
// LTX-2.5's Gemma 4 file, text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors in
// LTX-2.5's cached main snapshot.
CachedFile cached_text_encoder(const std::filesystem::path& hf_home, ModelGeneration generation,
                               GemmaVariant variant);

// How to download what cached_text_encoder finds: Gemma 3's whole repository
// (gemma3_download_hint), or LTX-2.5's Gemma 4 file, "download it: `hf download REPO FILE` (or
// by hand from https://huggingface.co/REPO)".
std::string text_encoder_download_hint(ModelGeneration generation, GemmaVariant variant);

// How to download what cached_connectors finds: "download it: `hf download REPO FILE` (or by hand
// from https://huggingface.co/REPO)".
std::string connectors_download_hint(ModelGeneration generation);

// How to download what cached_gemma3 finds, the variant's whole repository: "download it: `hf
// download REPO` (or by hand from https://huggingface.co/REPO)".
std::string gemma3_download_hint(GemmaVariant variant);

// Where the text connectors of a Diffusers transformer folder, or of a transformer file without
// them, come from and how to get them, for a run that encodes a prompt and has none: "they come
// from LTX-X's stock file: ...; set --weights-path to it, or download it: `hf download REPO
// FILE`".
std::string connectors_hint(ModelGeneration generation);

// What a missing file is called on the command line and where to download it, for errors:
// "name it with --FLAG, or download it: `hf download REPO FILE`"; LTX-2.3's text encoder is the
// Gemma variant's whole repository, and the diffusion decoder's video VAE LTX-2.5's file for
// either generation.
std::string missing_file_hint(ModelGeneration generation, std::string_view flag,
                              GemmaVariant variant = GemmaVariant::qat,
                              VideoDecoderKind decoder = VideoDecoderKind::conv);

}  // namespace kinomtl::ltx2
