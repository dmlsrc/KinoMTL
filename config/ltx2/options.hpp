// `kinomtl`'s options: what a run takes of the LTX-2 configuration, read from the command line and
// a --config file (generate_config.hpp), with the schema's defaults, except where KinoMTL's own
// differ, and its sidecar selection.
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "config/ltx2/adain_calibration.hpp"
#include "config/ltx2/adapter_records.hpp"
#include "config/ltx2/image_conditions.hpp"
#include "config/ltx2/known_adapters.hpp"
#include "config/ltx2/noise_levels.hpp"
#include "config/prompt_source.hpp"
#include "kinomtl/audio_file.hpp"
#include "kinomtl/frame_rate.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/coherence.hpp"
#include "kinomtl/ltx2/generate.hpp"
#include "kinomtl/ltx2/hdr_recipe.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/ltx2/refiner.hpp"
#include "kinomtl/onset.hpp"
#include "kinomtl/sampling.hpp"
#include "kinomtl/video_file.hpp"

namespace kinomtl::config::ltx2 {

// The stage samplers; automatic is the generation's own, deterministic (KinoMTL's Euler step) for
// LTX-2.3 and ancestral for LTX-2.5.
enum class StageSampler { automatic, deterministic, ancestral };
Sampler resolve_sampler(StageSampler sampler, kinomtl::ltx2::ModelGeneration generation) noexcept;
// The sampler a run's stage 1 or 2 asks for: the one it names; at auto, the one its recipe implies
// (the options' recipe samplers, recipe_sampler in refiner.hpp), else deterministic Euler in an
// HDR conversion, as Lightricks samples its HDR IC-LoRA conversions; else none, the generation's
// own (resolve_sampler).
struct GenerateOptions;
std::optional<Sampler> stage_sampler(const GenerateOptions& options, int stage,
                                     kinomtl::ltx2::ModelGeneration generation);
// A sampler's name: "deterministic" or "ancestral".
std::string_view sampler_name(Sampler sampler) noexcept;

// --refiner, --refiner-path, --refiner-text, --refiner-text-conditioning, --refiner-noise,
// --refiner-steps and --refiner-audio: what runs stage 2, its text, its steps, its noise and the
// run's audio in it. The path and the text are kept while no SoL refiner runs, which takes neither;
// the audio applies to any stage 2 (refiner_audio in refiner.hpp).
struct RefinerChoice {
    // The transformer stage 2 runs: a SoL refiner's, or the run's own (distilled), for the
    // distilled stage 2 and for a refiner adapter.
    kinomtl::ltx2::RefinerKind kind = kinomtl::ltx2::RefinerKind::distilled;
    // The adapter selected by the refine's recipe, direct selector, or shortcut.
    const KnownAdapter* adapter = nullptr;
    // The count selected by the recipe and refiner_steps, and the stage adapter's base strength.
    std::int64_t steps = 3;
    double strength = 1.0;
    std::filesystem::path path;  // ~ expanded; empty: found in the cache
    // --refiner-text: auto (true), the refiner's own text path as its recipe encodes it, or run,
    // the run's own text conditioning.
    bool recipe_text = true;
    std::filesystem::path text_conditioning;  // ~ expanded; empty: as recipe_text selects
    // The noise level that set stage 2's schedule (refiner_noise in refiner.hpp): a one-step
    // refine's; none for the distilled three steps or a given --stage2-sigmas.
    std::optional<NoiseLevel> noise;
    // --refiner-audio: frozen, refined or isolated as given; unset for auto (refiner_audio).
    std::optional<kinomtl::ltx2::RefinerAudio> audio;
    // The stage-owned refine adapter for a draft that stops before stage 2. The plan can evaluate
    // its timing without adding it to the adapters the runner resolves and loads.
    std::optional<kinomtl::ltx2::AdapterSelection> planned_adapter;
};

// The draft's recipe count and the adapter selected by its recipe, direct selector, or shortcut.
struct DraftChoice {
    std::int64_t steps = 8;
    const KnownAdapter* adapter = nullptr;
    NoiseLevel noise;  // The cutoff, with level 0 when none applies.
    double strength = 1.0;
};

// Where an adapter entry of the run came from, for one the run finds by keyword or adds from the
// draft's and the refiner's options (stage_adapters.hpp): its place among the adapters; the option
// that gives it, "adapters" for an explicit record named by keyword, otherwise the stage recipe,
// adapter selector, or step count; its keyword, empty for a stage adapter given by path;
// and, once its file is looked for (resolve_adapter_files), the size a keyword chose and the cached
// snapshot's revision when its file came from there, or that no stage the run denoises takes it,
// so that its file was not looked for.
struct AdapterOrigin {
    std::size_t index = 0;
    std::string source;
    std::string keyword;
    std::string size;
    std::string revision;
    bool unused = false;
};

// --adain and its sub-options (adain.hpp): stage 2's restyle as the options give it. Auto, or the
// shared push's factor, 1 unless given; auto's target, unset for the refine's own; whether auto
// re-aims a stage-2 restart from its saved run's measured final (--adain-offset measured), which
// only the restart's own options give, a saved run's being left out of it (restart_base), else
// it takes the offset the saved run used; the spread's factor, unset for match, the shared push's;
// the guard; the region levels' strength, 0 for none, and window; the first of the options given,
// which a run of one stage refuses, empty for none; and anchored (--adain anchored) with its
// detail, its background and that background's factor when one is given, and its fallback. The
// saturation restore takes only off.
struct AdainOptions {
    bool automatic = false;
    double factor = 1.0;
    std::optional<double> target;
    bool offset_measured = false;
    std::optional<double> spread;
    kinomtl::ltx2::AdainGuard guard = kinomtl::ltx2::AdainGuard::warn;
    double region = 0.0;
    std::int64_t region_window = 5;
    std::string given;
    bool anchored = false;
    double detail = 0.75;
    kinomtl::ltx2::AdainBackground background = kinomtl::ltx2::AdainBackground::draft;
    double background_factor = 1.0;
    kinomtl::ltx2::AdainFallback fallback = kinomtl::ltx2::AdainFallback::automatic;
};

// The VAE tiling options.
struct VaeTiling {
    std::optional<std::string> mode;             // --vae-tiling: auto, single or custom
    std::optional<std::int64_t> tile_frames;     // --vae-temporal-tile-frames
    std::optional<std::int64_t> overlap_frames;  // --vae-temporal-overlap-frames

    // The decoder's tiling: auto, the default, KinoMTL's plan, the longest tile whose buffers fit
    // the memory budget; single, one tile; custom, tiles of the given frames, 256 by default,
    // overlapping by the given frames, 24 by default. A tile size or an overlap without a mode
    // selects custom; a tile size beside auto or single is refused and an overlap there dropped.
    // Throws kinomtl::Error for a tile that is neither 0 nor a multiple of 8 from 16, and an
    // overlap that is not a multiple of 8 below the tile.
    void apply(kinomtl::ltx2::VideoDecodeOptions& options) const;
};

// --hdr-reference VIDEO with its strength and fit: the SDR video an HDR conversion converts.
struct HdrReferenceChoice {
    std::filesystem::path path;  // ~ expanded
    double strength = 1.0;
    kinomtl::ltx2::ReferenceFit fit = kinomtl::ltx2::ReferenceFit::pad;
};

// --frozen-video and its fit: a video file the run generates the audio for, its frames held as
// they are (kinomtl::ltx2::GenerateRequest::FrozenVideo), and whether the frames and the frame rate
// were given: the file's frames stand in for frames not given, and its rate is the run's, a rate
// given only checked against it (resolve_frozen_video).
struct FrozenVideoChoice {
    std::filesystem::path path;  // ~ expanded
    kinomtl::ltx2::ReferenceFit fit = kinomtl::ltx2::ReferenceFit::pad;
    bool frames_given = false;  // by frames or by duration
    // A duration given, whose frames are counted at the file's rate.
    std::optional<double> duration;
    bool fps_given = false;
    // The layer that gave the rate, as a refusal names it: the command line, the configuration
    // file, the environment's variable, --set or the saved configuration; empty when not known.
    std::string fps_source;
};

// --frozen-audio: an audio file the run generates a video to, its sound held as it is
// (kinomtl::ltx2::GenerateRequest::FrozenAudio), whether the frames were given, and, once
// resolve_frozen_audio has read the file, the frames of its sound the run holds from its start, at
// its rate and in its channels as read.
struct FrozenAudioChoice {
    std::filesystem::path path;  // ~ expanded
    bool frames_given = false;   // by frames or by duration
    std::int64_t samples = 0;
    int sample_rate = 0;
    int channels = 0;
};

// A sidecar choice: unset, it follows --save-all-sidecars.
struct SidecarChoice {
    std::optional<bool> value;
    bool selected(bool save_all) const noexcept { return value.value_or(save_all); }
};

// A restart from a saved run's stations: the stage it starts at, the latents it reads, and what its
// run log records of the parent run. A stage-2 restart's text station is
// GenerateOptions::text_conditioning, the parent's unless --text-conditioning names another.
// An adapter file a saved run read, with its size and modification time then, as its run log
// records them.
struct SavedAdapterFile {
    std::filesystem::path path;
    std::uint64_t size = 0;
    std::int64_t modified_ns = 0;
    std::optional<kinomtl::ltx2::StageAdapter> applied;
};

// A model component a saved run read, from its run log's generation receipts: its path as the run
// took it, empty when the receipt records none, and its source fingerprint (component_fingerprint
// in config/fingerprints.hpp).
struct SavedComponent {
    std::filesystem::path path;
    std::string fingerprint;
};

// A file a saved run found by keyword, from its run log's adapter_sources: the keyword, the file,
// and whether stage 1 ran it, so that the saved stage-1 latents hold its effect.
struct SavedKnownAdapter {
    std::string keyword;
    std::filesystem::path path;
    bool stage1 = false;
};

// A saved run's AdaIN calibration whole, as its run log records it: the refine's numbers and marks,
// its refiner, steps, generation, target, warning level, slope, offset and region share, each part
// measured or provisional there; whether its target was given (target_source "given") rather than
// auto's; and auto's floor and cap.
struct SavedCalibration {
    AdainRefineCalibration refine;
    bool target_given = false;
    double floor = 1.0;
    double cap = 4.0;
};

// A saved run's stage 2 as its run log records its AdaIN, for a stage-2 restart of the same draft
// (saved_adain in adain.hpp): the refine it ran, its refiner, steps (those its schedule ran; an
// older run log's, the recipe's nominal steps), strength and first level; its region levels'
// strength; the offset auto predicted its final from, which a restart replays; the calibration
// whole, which a restart that refines as it did replays, unset for a record without its numbers;
// and the gauge's readings of its start and its final, unset when its report has none.
struct SavedAdain {
    std::string refiner;
    std::int64_t steps = 0;
    double strength = 1.0;
    double refine_start = 0.0;
    double region = 0.0;
    double offset = 0.0;
    std::optional<SavedCalibration> calibration;
    std::optional<double> start;
    std::optional<double> final;
};

struct RestartPlan {
    std::string stage;         // "decode", "stage-2", "audio" or "video"
    std::string latent_stage;  // "stage-1" or "stage-2", the latter selecting final latents
    std::filesystem::path latents;
    // Whether the restart request named the latent stage, and the latents, rather than taking the
    // stage's own: the effective configuration records what the request holds.
    bool latent_stage_given = false;
    bool latents_given = false;
    std::filesystem::path stage2_start;  // empty to compute the start with the upscaler and AdaIN
    std::filesystem::path source_run;    // the run log, absolute
    std::optional<std::string> source_status;
    std::string source_model;
    std::string source_format;
    std::optional<std::string> source_model_generation;
    std::optional<std::filesystem::path> source_video;
    // The run log's output fingerprints, each sha256:HEX, the malformed ones left out.
    std::map<std::string, std::string> source_output_fingerprints;
    // The adapter files the saved run's stage 1 read, whose effect its stage-1 latents hold.
    std::vector<SavedAdapterFile> source_stage1_adapters;
    // The distilled adapter the saved run used, from its run log; empty when it used none.
    std::filesystem::path source_distilled_adapter;
    // The files the saved run found by keyword, from its run log's adapter_sources.
    std::vector<SavedKnownAdapter> source_known_adapters;
    // The saved run's denoising stages: one stage labels its one latent file stage 1 and final.
    std::int64_t source_stages = 2;
    // The saved run's AdaIN as its run log measured it; unset for a run without a stage 2 that
    // read the gauge, such as a draft, or a run log without the record.
    std::optional<SavedAdain> source_adain;
    // The saved run's chunked stage-2 exposure as its run log records it, "keep" or "off"
    // (chunk_exposure_name), as it ran or as a draft resolved it: in its configuration, which
    // every record holds, or an older run log's completed report. Unset for a run of one pass,
    // for an older run log's interrupted or failed record, and for a run log from before the
    // option, whose run kept none.
    std::optional<std::string> source_chunk_exposure;
    // The diffusion decoder's tiles as the saved run's decode of its video recorded them, and the
    // stage whose latents it decoded, "stage-1" or "stage-2", which a decode restart of the same
    // latents replays under automatic tiling (bind_options); unset when the saved run decoded with
    // the conv decoder or chunk by chunk, or its run log records no plan.
    std::optional<kinomtl::ltx2::DiffusionTiles> source_diffusion_tiles;
    std::string source_decoded_latent_stage;
    // At a stage-2 restart, the options it changes in stage 2 from the saved run's effective
    // values, by path, AdaIN's own aside (stage2_changes in stage_locks.hpp): a refine other than
    // the one whose final the saved run's AdaIN measured. Empty at other restarts.
    std::vector<std::string> refine_changes;
    // At a stage-2 restart, the options of stage 2's noise it gives otherwise than the saved run,
    // by path: the seed and the noise stream, which no restart locks (stage2_noise_changes in
    // stage_locks.hpp). Stage 2 draws its noise on from where the saved stage 1 left the stream,
    // under the run's seed and stream. Empty at other restarts.
    std::vector<std::string> noise_changes;
    // The adapter files the saved run's stage 2 read, from its receipts; and each model
    // component's path and source fingerprint it recorded, by its name in its generation receipts.
    std::vector<SavedAdapterFile> source_stage2_adapters;
    std::map<std::string, SavedComponent> source_components;
    // Differences in the applied adapter profile once a restart computing stage 2's start has
    // compared it with the saved run. An unset value means the comparison has not run.
    std::optional<std::vector<std::string>> stage2_adapter_changes;
    // Model components whose identities differ from what the saved run recorded. Unset until
    // compared, when no measured offset is taken from the saved run.
    std::optional<std::vector<std::string>> stage2_file_changes;
    // At a stage-2 restart, the saved inputs it reads, the stage-1 latents and the text station,
    // whose identity is not the one the saved run's log records for them (station_changes in
    // restart.hpp), once its restart block has read them; unset until then, when no measured
    // offset is taken from the saved run.
    std::optional<std::vector<std::string>> station_changes;
};

struct GenerateOptions {
    PromptSource prompt;  // --prompt, --prompt-file, --prompt-unconditional
    // --prompt-weights: (TEXT:WEIGHT) in the prompts read as weights
    // (kinomtl/ltx2/prompt_weights.hpp).
    bool prompt_weights = false;
    std::filesystem::path text_conditioning;  // --text-conditioning STATION
    std::int64_t width = 1024;
    std::int64_t height = 576;
    std::int64_t frames = 121;  // 0 for an automatic duration, until the duration head predicts
    FrameRate fps;              // 24
    // --auto-duration: LTX-2.5's duration head chooses the frames, its seconds clamped to
    // --auto-duration-min and --auto-duration-max.
    bool auto_duration = false;
    double auto_duration_min = 1.0;
    double auto_duration_max = 30.0;
    std::uint64_t seed = 42;
    // --seeds: several seeds, each its own run in turn (seed_runs), in order, a seed listed twice
    // run twice; empty for one, `seed`.
    std::vector<std::uint64_t> seeds;
    // --image records in author order, then the optional --reference-image shorthand.
    // resolve_frame_positions checks their positions. The run checks their files.
    std::vector<ImageCondition> images;
    std::vector<kinomtl::ltx2::AdapterSelection> adapters;
    // The entry marked distilled, at most one; its file and unset strengths come with the
    // model files (apply_distilled).
    std::optional<DistilledEntry> distilled;
    // The entries the run finds by keyword or adds from the draft's and the refiner's options, in
    // the adapters' order (AdapterOrigin); their files come once the model files are found
    // (resolve_adapter_files).
    std::vector<AdapterOrigin> origins;
    // The entry an HDR conversion adds after the rest, the IC-LoRA found with the model files
    // (resolve_conversion); unset without one. Every entry but it and the draft's and the
    // refiner's is the configuration's, shown by its place there (entry_label).
    std::optional<std::size_t> found_hdr_adapter;
    bool check_adapter_weights = true;
    FirstFrameMode first_frame_mode = FirstFrameMode::anchor;  // --first-frame-mode
    // --hdr: an HDR run, and what its EXR images and EXR frames hold; unset for SDR.
    std::optional<kinomtl::ltx2::HdrAuthoring> hdr;
    // --hdr-reference: with --hdr, an HDR conversion of this SDR video; unset otherwise.
    std::optional<HdrReferenceChoice> hdr_reference;
    std::optional<FrozenVideoChoice> frozen_video;
    std::optional<FrozenAudioChoice> frozen_audio;
    std::int64_t generated_keyframes = 0;  // --generated-keyframes, LTX-2.5's slots
    // --chunked, or a chunk layout option: the run's chunks, their decode and their prompts, the
    // prompt files read in (chunked_choice in chunks.hpp); unset for a run of one pass.
    std::optional<kinomtl::ltx2::GenerateRequest::Chunks> chunks;
    // --reference-video: the SDR clip and the stages it guides, with its path made absolute.
    std::optional<kinomtl::ltx2::GenerateRequest::ReferenceVideo> reference_video;
    // --first-frame-marker, KinoMTL's own: with-slots (false), or always, the Lightricks
    // reference's (true), LTX-2.5's keyframe marker on latent frame 0 in every run.
    bool mark_first_frame = false;
    // --noise-stream: mlx, KinoMTL's default, or torch-mps.
    NoiseBackend noise_backend = NoiseBackend::mlx;
    StageSampler stage1_sampler = StageSampler::automatic;
    StageSampler stage2_sampler = StageSampler::automatic;
    // The sampler each stage's recipe implies at auto (recipe_sampler): stage 1's where
    // lvladikov's two-step adapter drafts, stage 2's in a one-step refine; unset, the generation's
    // own.
    std::optional<Sampler> stage1_recipe_sampler;
    std::optional<Sampler> stage2_recipe_sampler;
    DraftChoice draft;
    RefinerChoice refiner;
    // --adain and its sub-options: stage 2's restyle of its upscaled latent (adain_options in
    // adain.hpp).
    AdainOptions adain;
    // --draft-coherence, --refiner-coherence and their sub-options: temporal coherence in each
    // stage's steps (coherence_request in coherence.hpp).
    kinomtl::ltx2::CoherenceRequest coherence;
    // --stage1-sigmas and --stage2-sigmas: each stage's schedule; empty for the distilled one.
    // Stage 1's is the draft's steps' when they imply one (stage1_sigmas), stage 2's the
    // refine's one step (stage2_sigmas); and where each came from, as the receipts' sigma sources
    // name it (sigma_source in refiner.hpp).
    std::vector<double> stage1_sigmas;
    std::vector<double> stage2_sigmas;
    std::string stage1_sigma_source;
    std::string stage2_sigma_source;
    bool rank26_feed_forward = true;  // --rank26 feed-forward or all
    bool rank26_projections = true;   // --rank26 projections or all; on by default
    bool stream_transformer = false;  // --stream-transformer
    // --layer-tap: the directory of a layer tape of the first step that denoises the video, and
    // --layer-tap-rows, the video tokens it samples; empty for none.
    std::filesystem::path layer_tap;
    std::int64_t layer_tap_rows = 2048;
    // --stage1-sparse-attention, --stage2-sparse-attention, their dense layers and the refinement:
    // each stage's sparse attention resolved against its steps (sparse_attention.hpp).
    kinomtl::ltx2::StageSparseAttention stage1_sparse_attention;
    kinomtl::ltx2::StageSparseAttention stage2_sparse_attention;
    bool generate_audio = true;  // --[no-]generate-audio; on by default, off for a conversion
    // --[no-]generate-video, KinoMTL's own: on by default; off, text to audio, the audio alone in
    // one stage on stage 1's schedule and sampler, into STEM.m4a (check_text_to_audio).
    bool generate_video = true;
    OnsetTrim onset;  // --audio-onset-trim
    // Its hf_home default_hf_home() unless --hf-home; its video_decoder --video-vae.
    kinomtl::ltx2::ModelFileRequest model;
    VaeTiling vae_tiling;
    // --vae-sharpen and --vae-sharpen-radius, the diffusion decoder's; a nonzero amount with the
    // conv decoder is refused (check_records).
    kinomtl::ltx2::DiffusionDecodeOptions diffusion_decode;
    std::filesystem::path output;          // --output
    std::filesystem::path output_dir;      // --output-dir
    std::string output_prefix;             // --output-prefix
    std::string output_suffix;             // --output-suffix, KinoMTL's own
    double encode_quality = 0.65;          // --encode-quality, the HEVC encoder's
    SidecarChoice save_latents;            // the latents after each stage
    SidecarChoice save_stage2_start;       // the upscaled latent and the start stage 2 refines
    SidecarChoice save_text_conditioning;  // the prompt's encoding, a text station
    SidecarChoice save_audio_sidecar;      // the audio as a WAV
    SidecarChoice save_run_log;            // the run's log, STEM_run.json
    SidecarChoice save_console_log;        // the progress lines as text
    SidecarChoice save_effective_config;   // the configuration the run used, as TOML
    // Each stage's encoded images; save-all selects it only for a run with images, and asked
    // for without one it is refused (media_conditioning_selected).
    SidecarChoice save_media_conditioning;
    kinomtl::ltx2::IntermediateDecode decode_intermediates = kinomtl::ltx2::IntermediateDecode::off;
    bool save_vae_frames = false;  // the frames as PNGs, which save-all leaves off
    // An HDR run's frames as 10-bit BT.2100 PQ HEIC stills, which save-all leaves off.
    bool save_hdr_heic_frames = false;
    bool save_frames = false;  // KinoMTL's own: the frames as F16, which save-all leaves off
    bool save_all_sidecars = false;
    // The console choices: --verbose adds the DEBUG lines, the report among them; --quiet shows
    // nothing, and wins over --verbose.
    bool verbose = false;
    bool quiet = false;
    // --dry-run: the plan and the model files, then stop before loading them.
    bool dry_run = false;
    // --stop-after stage-1: a draft, stage 1 alone, its latents decoded at half size; a stage-2
    // restart of them finishes it. A restart takes no such stop.
    bool stop_after_stage1 = false;
    // --stages: 2, or 1, stage 1 alone at the output size, its latents the final ones; a stage-2
    // restart of them refines them at twice that size. Unset until the runner resolves it against
    // the generation the model files hold (resolve_stages).
    std::optional<std::int64_t> stages;
    // --restart RUN: the saved run whose stations the run starts from.
    std::optional<RestartPlan> restart;
};

// Whether this stage denoises video with an active SDR reference.
bool uses_reference_video(const GenerateOptions& options, int stage);

// Throws ConfigError when halving either side would leave the VAE's 32-pixel grid.
void check_two_stage_size(std::int64_t width, std::int64_t height);

// `options.stages` resolved for `generation` when unset: kinomtl::ltx2::default_stages, an HDR
// conversion's when --hdr and --hdr-reference are given, and 1 for text to audio. Throws
// ConfigError, `options` unchanged, for one stage beside a draft (--stop-after stage-1), which
// would stop it at half size, and beside AdaIN or the refine's temporal coherence, which take a
// stage 2, or for a two-stage run whose half-size draft would miss the VAE's grid.
void resolve_stages(GenerateOptions& options, kinomtl::ltx2::ModelGeneration generation);

// A frozen video file's frames and frame rate, `file` being what kinomtl::video_file_info reads of
// it: the file's nominal rate, exactly, and all of its frames that make 8k + 1 unless frames or a
// duration were given, a duration counting its frames at that rate. A rate given must be the
// file's within 0.1%, since the MP4 keeps the file's frame times, and the file's then replaces it.
// Throws ConfigError, `options` unchanged, for an automatic duration, a file of fewer than 9
// frames, a rate given further from the file's, naming the layer that gave it, or frames past the
// file's. A run without a frozen video is left as it is.
void resolve_frozen_video(GenerateOptions& options, const kinomtl::VideoFileInfo& file);

// The seconds of a frozen audio file a run can hold: its frames, given or the default, at its
// frame rate, and a second more, which kinomtl::audio_file_info need read no further than.
double frozen_audio_seconds(const GenerateOptions& options);

// A frozen audio file's frames and the sound the run holds, `file` being what
// kinomtl::audio_file_info reads of it: frames given (by frames or a duration) when the sound
// covers their time at the run's frame rate, else as many as it covers, 8k + 1, up to the frames
// the run has; and that time of the file's sound from its start, its frames rounded at the file's
// rate. Stage 2 holds the sound too. Throws ConfigError, `options` unchanged, for an automatic
// duration, a frozen video beside it, a run without video or audio, chunks, HDR, stage 2's audio
// given as other than frozen, a sound shorter than 9 frames, or frames past it. A run without a
// frozen audio is left as it is.
void resolve_frozen_audio(GenerateOptions& options, const kinomtl::AudioFileInfo& file);

// An HDR conversion's recipe (kinomtl/ltx2/hdr_recipe.hpp), once `files` name the generation and
// the distilled adapter has its file: any LTX-2.3 HDR run's, which it refuses without a reference,
// and an LTX-2.5 HDR run's with one; none otherwise. Without an adapter that declares the IC-LoRA,
// the one `files` found joins the run's adapters, after them, at strength 1. A restart resolves the
// recipe as its run did, from the saved run's adapters. Text is a prompt, the saved one of a
// restart, or a text station; a run with none takes the recipe's scene embedding as its text
// station, and a prompt it encodes in its place adds a warning to `warnings`, but not at a
// restart. On LTX-2.5, a declaring adapter taken in place of the SDR-to-HDR file `files` found,
// unless it is that file by its path or its name, adds one in every run that denoises with it, a
// stage-2 restart's included, and not at a decode restart.
// Throws kinomtl::Error with the recipe's refusals.
std::optional<kinomtl::ltx2::HdrConversion> resolve_conversion(
    GenerateOptions& options, const kinomtl::ltx2::ModelFiles& files,
    std::vector<std::string>& warnings);

// Whether the run writes the media-conditioning sidecars: asked for, or under --save-all-sidecars
// with images or an active video guide. Throws kinomtl::Error when asked for with no such input.
bool media_conditioning_selected(const GenerateOptions& options);

// Where a generated name goes: --output-dir, else KINOMTL_OUTPUT_DIR, else "outputs".
std::filesystem::path output_directory(const GenerateOptions& options);

// Each run of `options`: `options` itself for one seed; for several, one run for each seed in
// turn, with that seed and no list, and the seed joined to a given output or prefix as _sSEED, as
// the default prefix already carries it (owner, 2026-11-01): scene.mp4 becomes scene_s42.mp4 and
// the prefix scene, scene_s42. Throws ConfigError for an output with a seed listed twice, which
// would name one file twice.
std::vector<GenerateOptions> seed_runs(const GenerateOptions& options);

// The output prefix without --output-prefix: ltxGG_WxHxF_sSEED, GG the generation without its
// point, such as ltx25_1024x576x121_s42 (owner, 2026-10-25).
std::string default_output_prefix(kinomtl::ltx2::ModelGeneration generation, std::int64_t width,
                                  std::int64_t height, std::int64_t frames, std::uint64_t seed);
// A text-to-audio run's, which has no size: ltxGG_audio_F_sSEED, such as ltx25_audio_121_s42.
std::string default_audio_prefix(kinomtl::ltx2::ModelGeneration generation, std::int64_t frames,
                                 std::uint64_t seed);

// A frame rate as --fps takes it, a number greater than 0, such as 24 or 23.976, or as a fraction,
// such as 24000/1001; exact either way. Throws kinomtl::Error naming `option`.
FrameRate parse_frame_rate(std::string_view option, std::string_view text);

}  // namespace kinomtl::config::ltx2
