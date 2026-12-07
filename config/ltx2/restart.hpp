// A restart from a saved run, as LTX-2's command reads one: the restart request's selection; the
// run log, which config/restart.hpp reads, and the stations the restart's stage reads found in it;
// the saved invocation as the layer under the file's; and the receipts of what the restart read,
// which its own run log records.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "config/generate_config.hpp"
#include "config/ltx2/options.hpp"
#include "config/model.hpp"
#include "config/restart.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/ltx2/refiner.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// The restart request: the run log, restart; the stage the restart starts at, restart_from,
// "decode", the default, or "stage-2"; and the latents it reads: those latent_stage wrote,
// "stage-1" or "stage-2", by default the latest stage before its own, or the file restart_latents
// names.
struct RestartSelection {
    std::filesystem::path run;
    std::string stage = "decode";
    std::optional<std::string> latent_stage;
    std::optional<std::filesystem::path> latents;

    std::string selected_latent_stage() const;
};

// The selection the restart request the layers merged holds (config/restart_selection.hpp), its
// run log given.
RestartSelection restart_selection_of(const text::Value& restart);

// Throws ConfigError "restart: STAGE restart cannot read latents written at LATENT_STAGE" for the
// latents of a stage that is not before the restart's.
void check_restart_selection(const RestartSelection& selection);

// What a restart takes from a run log, with what composition takes of it: the run's model, the
// stage, the saved layer and the warnings.
struct RestartManifest final : SavedRun {
    RestartSelection selection;  // its run and latents absolute, links and ".." kept
    std::optional<std::string> status;
    std::string format;
    // The configuration's resolved model generation.
    std::optional<std::string> model_generation;
    std::optional<std::array<std::int64_t, 5>> video_shape;  // generation.video_shape
    // The outputs that name a file, each absolute: as recorded when that is absolute; when it is
    // relative, the file of its name beside the run log, where the run's bundle lies, else the
    // recorded path from the current folder, and beside the run log when neither is there.
    std::optional<std::filesystem::path> video;
    std::optional<std::filesystem::path> stage_1_latents;
    std::optional<std::filesystem::path> supplied_start;  // the saved run's copy or original input
    std::optional<std::filesystem::path> final_latents;
    std::optional<std::filesystem::path> text_conditioning;
    std::map<std::string, std::string> output_fingerprints;  // each sha256:HEX
    text::Value generation;  // the generation receipts; null without a table of them
    // Adapter receipts for both stages, including the applied stage-2 profile when available.
    std::vector<SavedAdapterFile> stage1_adapters;
    std::vector<SavedAdapterFile> stage2_adapters;
    // Each model component's path and source fingerprint, by its name, from the generation
    // receipts.
    std::map<std::string, SavedComponent> components;
    // The distilled adapter the saved run used, from its run log's distilled_adapter; empty
    // without one, or with a malformed one, since it is advisory.
    std::filesystem::path distilled_adapter;
    // The files the saved run found by keyword, from its run log's adapter_sources; malformed
    // records left out, since they are advisory.
    std::vector<SavedKnownAdapter> known_adapters;
    // The saved run's AdaIN, its refine and the gauge's readings of its start and final, from its
    // run log (saved_adain); unset without them, since they are advisory.
    std::optional<SavedAdain> adain;
    // The saved run's chunked stage-2 exposure, from its run log's configuration, or an older run
    // log's report (RestartPlan).
    std::optional<std::string> chunk_exposure;
    // The diffusion decoder's tiles the saved run's decode of its video recorded in its generation
    // receipts, and the stage whose latents it decoded (RestartPlan).
    std::optional<kinomtl::ltx2::DiffusionTiles> diffusion_tiles;
    std::string decoded_latent_stage;
    // The saved run's stages, width and height, given or by default. One stage's one latent file
    // is both its stage-1 and its final latents, and its stage-2 restart doubles the size.
    std::int64_t stages = 2;
    std::int64_t width = 0;
    std::int64_t height = 0;

    // The latents the restart reads: the selection's file, else the output of its latent stage.
    // Throws ConfigError "restart run RUN has no completed ARTIFACT output" without one.
    std::filesystem::path selected_latents() const;
    RestartPlan plan() const;
};

// The run log read for `model` (config/restart.hpp, read_restart_run), its saved values admitted
// with `admit`, then what each output and receipt says. Throws ConfigError, which the caller places
// under restart.
RestartManifest load_restart_manifest(const Model& model, const RestartSelection& selection,
                                      const std::function<void(const text::Value&)>& admit);

// Prepare the already resolved saved settings for this restart: clear the old restart request
// and the saved run's frames file, set the selected stage's text station and writable sidecars,
// take the saved video's frame count, and name the new output after the source video. Refuses a
// saved shape other than one RGB video.
text::Value restart_base(const RestartManifest& manifest);

// LTX-2's restart (ModelConfiguration::read_restart): the selection the restart request holds, the
// manifest, and its saved layer. At an audio or a video restart, the saved text station gives way
// to the prompt that wins after composition (SavedRun::replaced_by).
std::shared_ptr<const SavedRun> read_restart(const Model& model, const text::Value& restart,
                                             const std::function<void(const text::Value&)>& admit);

// The run log's restart block: the parent's run log, status, schema, model and generation; the
// stage and latent stage; the seed the decoder runs with; and a receipt of each station read,
// `text_conditioning` too at stage 2: its path, SHA-256 and the parent's, whether they match, and
// its metadata against the metadata expected of it. A difference is a warning, added to `warnings`,
// never a refusal, as is, at stage 2, an adapter file the saved run's stage 1 read whose size or
// modification time has changed since. Throws ConfigError for a station that is not there, or a
// stage-2 restart without a text station.
text::Value restart_record(const RestartPlan& plan, const std::filesystem::path& text_conditioning,
                           std::uint64_t decoder_seed, std::vector<std::string>& warnings);

// At a stage-2 restart, a warning when the distilled adapter, which each run finds again, is
// `now` another file than the one the saved run used: its stage-1 latents hold that file's
// effect. None otherwise.
std::optional<std::string> distilled_adapter_change(const RestartPlan& plan,
                                                    const std::filesystem::path& now);

// At a stage-2 restart, a warning for each keyword `options` find another file for than the saved
// run took for the same keyword (its adapter_sources): a new size downloaded, or another snapshot,
// that `auto` or a keyword now takes. Once for each keyword; none otherwise.
std::vector<std::string> known_adapter_changes(const RestartPlan& plan,
                                               const GenerateOptions& options);

// For a restart computing its stage-2 start, compare its resolved active adapter entries to the
// saved engine receipts. Reads file metadata to compare identity and checks the applied strengths
// and target terms in order. Run after resolving the adapter paths.
void compare_restart_adapters(GenerateOptions& options);

// At a stage-2 restart, the files stage 2 runs on whose identity is not what the saved run
// recorded, each named by its path once: each of `components`, by its name in the run log's
// generation receipts (transformer, refiner_transformer, spatial_upscaler and the refiner's text
// files) and its path now, against the fingerprint recorded for it (component_fingerprint in
// config/fingerprints.hpp) and the Hugging Face snapshot it was read from, another revision of
// the same repository counting as another file (snapshot_changes). A component with no saved
// identity is marked "(no identity recorded)". Returns empty at other restarts.
std::vector<std::string> stage2_file_changes(
    const RestartPlan& plan,
    std::span<const std::pair<std::string, std::filesystem::path>> components);

// At a restart, a warning for each of `components`, by its name in the run log's generation
// receipts and its path now, that the restart reads from another snapshot of a Hugging Face
// repository's cache (models--OWNER--NAME/snapshots/REVISION) than the saved run recorded: a
// cache refresh that moved the repository to another revision, which a folder's fingerprint, its
// config.json's alone, may not tell. One for each repository and pair of revisions, naming both and
// the components read from them; none for a component the saved run recorded no path for, or one
// outside a snapshot.
std::vector<std::string> snapshot_changes(
    const RestartPlan& plan,
    std::span<const std::pair<std::string, std::filesystem::path>> components);

// The files a run's stage 2 uses, named as in the generation receipts. These include the
// spatial upscaler when it supplies the starting latent, the video VAE for the latent
// statistics, and the SDR clip when it guides stage 2. The refine takes either the run's
// transformer or the refiner's transformer and its text station or prompt encoders.
// `refiner` and `text` are the resolved files, null without a refiner or its own text encoders.
std::vector<std::pair<std::string, std::filesystem::path>> stage2_components(
    const GenerateOptions& options, const kinomtl::ltx2::ModelFiles& files,
    const kinomtl::ltx2::RefinerFiles* refiner, const kinomtl::ltx2::RefinerTextFiles* text);

// At a stage-2 restart, the saved inputs its restart block, `record` (restart_record), read whose
// SHA-256 is not the one the saved run's log records for them, by path: the stage-1 latents and
// the text station, "(no identity recorded)" after the path of one the log records none for and
// "(not read)" after one that could not be read. None at other restarts.
std::vector<std::string> station_changes(const RestartPlan& plan, const text::Value& record);

}  // namespace kinomtl::config::ltx2
