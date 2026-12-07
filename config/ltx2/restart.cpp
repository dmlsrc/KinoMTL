#include "config/ltx2/restart.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "config/fingerprints.hpp"
#include "config/ltx2/adain.hpp"
#include "config/ltx2/adapter_records.hpp"
#include "config/ltx2/binding.hpp"
#include "config/ltx2/chunks.hpp"
#include "config/ltx2/coherence.hpp"
#include "config/ltx2/draft.hpp"
#include "config/ltx2/field_rules.hpp"
#include "config/ltx2/reference_video.hpp"
#include "config/ltx2/resolved_config.hpp"
#include "config/restart_selection.hpp"
#include "config/user_paths.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/stations.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/unicode.hpp"

namespace kinomtl::config::ltx2 {

namespace {

text::Value input_receipt(const std::filesystem::path& path, std::string_view name,
                          const std::optional<std::string>& expected_sha256,
                          const std::map<std::string, std::string>& expected,
                          std::vector<std::string>& warnings) {
    const std::filesystem::path source = absolute_path(expand_user(path));
    std::error_code error;
    if (!std::filesystem::is_regular_file(source, error)) {
        throw ConfigError("restart " + std::string(name) +
                          " artifact does not exist: " + source.string());
    }
    std::optional<std::string> actual;
    std::optional<std::string> hash_error;
    try {
        actual = file_sha256(source);
    } catch (const Error& e) {
        hash_error = std::string("OSError: ") + e.what();
        warnings.push_back("Could not fingerprint restart input " + source.string() + ": " +
                           e.what() + "; continuing to structural loading");
    }
    text::Value matches = text::Value::make_null();
    if (expected_sha256 && actual) {
        matches = text::Value::from_bool(*actual == *expected_sha256);
        if (*actual != *expected_sha256) {
            warnings.push_back("Restart input " + source.string() +
                               " differs from the parent receipt (expected " + *expected_sha256 +
                               ", got " + *actual +
                               "); continuing because identity is observational");
        }
    }
    text::Value declared;
    text::Value mismatches;
    std::optional<std::string> metadata_error;
    try {
        const auto metadata = kinomtl::ltx2::station_metadata(source);
        std::vector<std::string> differing;
        for (const auto& [key, wanted] : expected) {
            const auto found = metadata.find(key);
            if (found != metadata.end()) {
                declared.set(key, text::Value::from_string(found->second));
            }
            if (found == metadata.end() || found->second != wanted) {
                text::Value difference;
                difference.set("expected", text::Value::from_string(wanted));
                difference.set("declared", found == metadata.end()
                                               ? text::Value::make_null()
                                               : text::Value::from_string(found->second));
                mismatches.set(key, std::move(difference));
                differing.push_back(key);
            }
        }
        if (!differing.empty()) {
            std::sort(differing.begin(), differing.end());
            warnings.push_back("Restart input " + source.string() +
                               " has advisory metadata differences " + text::join(differing, ", ") +
                               "; continuing to structural tensor validation");
        }
    } catch (const Error& e) {
        metadata_error = std::string("ValueError: ") + e.what();
    }
    text::Value out;
    out.set("path", text::Value::from_string(source.string()));
    out.set("sha256", text::Value::string_or_null(actual));
    out.set("parent_sha256", text::Value::string_or_null(expected_sha256));
    out.set("matches_parent", std::move(matches));
    out.set("hash_error", text::Value::string_or_null(hash_error));
    out.set("declared_metadata", std::move(declared));
    out.set("metadata_mismatches", std::move(mismatches));
    out.set("metadata_error", text::Value::string_or_null(metadata_error));
    return out;
}

using text::Value;
using VKind = text::Value::Kind;

constexpr char kStage1Latents[] = "stage_1_latents";
constexpr char kFinalLatents[] = "final_latents";
constexpr char kStage2Start[] = "stage_2_start";
constexpr char kTextConditioning[] = "text_conditioning";

// The latent product each denoising stage writes.
std::string latent_artifact(std::string_view stage) {
    return stage == "stage-1" ? kStage1Latents : kFinalLatents;
}

// A recorded output, absolute: as recorded when that is absolute. A relative one is a member of the
// run's bundle, which lies beside its run log: the file of its name there, else, for a run log
// kept apart from its bundle, the recorded path from the current folder; beside the run log when
// neither is there.
std::optional<std::filesystem::path> artifact_path(const text::Value* raw, std::string_view name,
                                                   const std::filesystem::path& source) {
    if (raw == nullptr || raw->is(VKind::null)) {
        return std::nullopt;
    }
    if (!raw->is(VKind::string) || text::ascii_trim(raw->as_string()).empty()) {
        throw ConfigError("restart run " + source.string() + ": outputs." + std::string(name) +
                          " must be a path string");
    }
    const std::filesystem::path path = expand_user(raw->as_string());
    if (path.is_absolute()) {
        return absolute_path(path);
    }
    const std::filesystem::path beside = source.parent_path() / path.filename();
    for (const std::filesystem::path& candidate : {beside, path}) {
        std::error_code error;
        if (std::filesystem::is_regular_file(candidate, error)) {
            return absolute_path(candidate);
        }
    }
    return absolute_path(beside);
}

// The advisory receipt, each a SHA-256 as sha256:HEX; what is malformed is ignored with a warning.
std::map<std::string, std::string> output_fingerprints(const text::Value* raw,
                                                       const std::filesystem::path& source,
                                                       std::vector<std::string>& warnings) {
    std::map<std::string, std::string> out;
    if (raw == nullptr || raw->is(VKind::null)) {
        return out;
    }
    if (!raw->is(VKind::table)) {
        warnings.push_back("Restart run " + source.string() +
                           " has an invalid advisory output_fingerprints receipt; ignoring it");
        return out;
    }
    const auto hex = [](std::string_view text) {
        return text.size() == 64 && std::all_of(text.begin(), text.end(), [](char c) {
                   return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
               });
    };
    for (const auto& [name, value] : raw->members()) {
        if (!value.is(VKind::string)) {
            warnings.push_back("Restart run " + source.string() +
                               " has a malformed advisory output fingerprint; ignoring it");
            continue;
        }
        // Lowercased in ASCII: only ASCII letters matter to a digest.
        std::string normalized = text::ascii_lower(value.as_string());
        if (hex(normalized)) {
            normalized = "sha256:" + normalized;
        }
        std::string_view digest = normalized;
        if (digest.starts_with("sha256:")) {
            digest.remove_prefix(7);
        }
        if (!hex(digest)) {
            warnings.push_back("Restart run " + source.string() +
                               " has an invalid advisory fingerprint for " + name +
                               "; ignoring it");
            continue;
        }
        out[name] = "sha256:" + std::string(digest);
    }
    return out;
}

// The files a saved run found by keyword, from its run log's adapter_sources. They are advisory,
// so a malformed record, and one whose file was not looked for, is left out.
std::vector<SavedKnownAdapter> saved_known_adapters(const text::Value* raw,
                                                    std::span<const SavedAdapterFile> stage1) {
    std::vector<SavedKnownAdapter> out;
    if (raw == nullptr || !raw->is(VKind::array)) {
        return out;
    }
    for (const text::Value& source : raw->items()) {
        if (!source.is(VKind::table)) {
            continue;
        }
        const text::Value* keyword = source.find("keyword");
        const text::Value* path = source.find("path");
        if (keyword == nullptr || !keyword->is(VKind::string) || path == nullptr ||
            !path->is(VKind::string) || path->as_string().empty()) {
            continue;
        }
        const std::filesystem::path file = path->as_string();
        out.push_back({.keyword = keyword->as_string(),
                       .path = file,
                       .stage1 = std::ranges::contains(stage1, file, &SavedAdapterFile::path)});
    }
    return out;
}

// Parse the applied profile in an engine adapter receipt with the ordinary record validation.
std::optional<kinomtl::ltx2::StageAdapter> saved_adapter_profile(const text::Value& receipt,
                                                                 const text::Value& path) {
    text::Value record;
    record.set("path", path);
    for (const std::string_view key : {"strength", "exclude", "include"}) {
        const text::Value* value = receipt.find(key);
        if (value == nullptr) {
            return std::nullopt;
        }
        record.set(key, *value);
    }
    if (const text::Value* steps = receipt.find("step_strengths")) {
        record.set("stage2_steps", *steps);
    }
    try {
        auto selection = adapter_selection(record);
        return kinomtl::ltx2::StageAdapter{.path = std::move(selection.path),
                                           .strength = selection.strength,
                                           .exclude = canonical_adapter_terms(selection.exclude),
                                           .include = canonical_adapter_terms(selection.include),
                                           .step_strengths = std::move(selection.stage2_steps)};
    } catch (const Error&) {
        return std::nullopt;
    }
}

// The files stage `stage_read` read, in engine receipt order. A malformed stage-2 receipt
// retains its place so a restart can tell that the applied profile was not verified.
std::vector<SavedAdapterFile> saved_adapters(const text::Value* raw, int stage_read) {
    std::vector<SavedAdapterFile> out;
    if (raw == nullptr || !raw->is(VKind::array)) {
        return out;
    }
    for (const text::Value& receipt : raw->items()) {
        if (!receipt.is(VKind::table)) {
            continue;
        }
        const text::Value* stage = receipt.find("stage");
        const text::Value* source = receipt.find("source");
        if (stage == nullptr || !stage->is(VKind::integer) || stage->as_integer() != stage_read) {
            continue;
        }
        const text::Value* path = source != nullptr ? source->find("path") : nullptr;
        const text::Value* size = source != nullptr ? source->find("size") : nullptr;
        const text::Value* modified = source != nullptr ? source->find("modified_ns") : nullptr;
        if (path == nullptr || !path->is(VKind::string) || path->as_string().empty() ||
            size == nullptr || !size->is(VKind::integer) || size->as_integer() < 0 ||
            modified == nullptr || !modified->is(VKind::integer)) {
            if (stage_read == 2) {
                out.emplace_back();
            }
            continue;
        }
        out.push_back({path->as_string(), static_cast<std::uint64_t>(size->as_integer()),
                       static_cast<std::int64_t>(modified->as_integer()),
                       stage_read == 2 ? saved_adapter_profile(receipt, *path) : std::nullopt});
    }
    return out;
}

// Each model component's path and source fingerprint, by its name, from the run log's generation
// receipts. They are advisory, so one without a fingerprint is left out, and a malformed path
// read as none.
std::map<std::string, SavedComponent> saved_components(const text::Value& generation) {
    std::map<std::string, SavedComponent> out;
    const text::Value* components =
        generation.is(VKind::table) ? generation.find("components") : nullptr;
    if (components == nullptr || !components->is(VKind::table)) {
        return out;
    }
    for (const auto& [kind, record] : components->members()) {
        const text::Value* fingerprint =
            record.is(VKind::table) ? record.find("source_fingerprint") : nullptr;
        if (fingerprint == nullptr || !fingerprint->is(VKind::string)) {
            continue;
        }
        const text::Value* path = record.find("source_path");
        out[kind] = {.path = path != nullptr && path->is(VKind::string)
                                 ? std::filesystem::path(path->as_string())
                                 : std::filesystem::path(),
                     .fingerprint = fingerprint->as_string()};
    }
    return out;
}

// Where `path` lies in a Hugging Face cache: its repository's cache folder, models--OWNER--NAME,
// and the revision of the snapshot under it, for a path in models--OWNER--NAME/snapshots/REVISION,
// the innermost; none for any other.
struct HubSnapshot {
    std::string folder;
    std::string revision;
};
std::optional<HubSnapshot> hub_snapshot(const std::filesystem::path& path) {
    const std::vector<std::filesystem::path> parts(path.begin(), path.end());
    for (std::size_t at = parts.size(); at-- > 0;) {
        if (at >= 1 && at + 1 < parts.size() && parts[at] == "snapshots" &&
            parts[at - 1].string().starts_with("models--")) {
            return HubSnapshot{parts[at - 1].string(), parts[at + 1].string()};
        }
    }
    return std::nullopt;
}

// The revisions `then` and `now` were read from when they lie in two snapshots of one repository's
// cache; none otherwise, for paths outside a snapshot or in one snapshot among them.
std::optional<std::pair<HubSnapshot, std::string>> moved_snapshot(
    const std::filesystem::path& then, const std::filesystem::path& now) {
    const std::optional<HubSnapshot> before = hub_snapshot(then);
    const std::optional<HubSnapshot> after = hub_snapshot(now);
    if (!before || !after || before->folder != after->folder ||
        before->revision == after->revision) {
        return std::nullopt;
    }
    return std::pair(*before, after->revision);
}

// The repository a cache folder holds, models--OWNER--NAME's OWNER/NAME.
std::string hub_repository(std::string_view folder) {
    std::string out(folder.substr(std::string_view("models--").size()));
    if (const std::size_t at = out.find("--"); at != std::string::npos) {
        out.replace(at, 2, "/");
    }
    return out;
}

// A file's size and modification time now, as an adapter receipt records them: nanoseconds since
// the epoch. None when either cannot be read.
std::optional<std::pair<std::uint64_t, std::int64_t>> file_identity(
    const std::filesystem::path& path) {
    std::error_code error;
    const std::uintmax_t size = std::filesystem::file_size(path, error);
    if (error) {
        return std::nullopt;
    }
    const auto written = std::filesystem::last_write_time(path, error);
    if (error) {
        return std::nullopt;
    }
    const std::int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::file_clock::to_sys(written).time_since_epoch())
                                .count();
    return std::pair{static_cast<std::uint64_t>(size), ns};
}

std::map<std::string, std::string> expected_metadata(std::string_view name, bool single_stage) {
    if (single_stage && (name == kStage1Latents || name == kFinalLatents)) {
        // One stage writes stage 1's latents as the final ones.
        return {{"pipeline", "distilled_two_stage"}, {"stage", "1"}, {"final", "true"}};
    }
    if (name == kStage1Latents) {
        return {{"pipeline", "distilled_two_stage"}, {"stage", "1"}, {"final", "false"}};
    }
    if (name == kFinalLatents) {
        return {{"pipeline", "distilled_two_stage"}, {"stage", "2"}, {"final", "true"}};
    }
    if (name == kTextConditioning) {
        return {{"artifact", "ltx2_text_conditioning"}};
    }
    return {};
}

// The tiles recorded by a whole-clip diffusion decode. A chunk-by-chunk decode reports only
// the last window's tiles, and a decode-only restart may have no report.chunks. Its saved layout
// and frame count still show whether it decoded a single window.
std::optional<kinomtl::ltx2::DiffusionTiles> saved_diffusion_tiles(
    const text::Value& generation, const text::Value& payload, const text::Value& values,
    std::optional<std::int64_t> frames) {
    const text::Value* decoder =
        generation.is(VKind::table) ? generation.find("video_decoder") : nullptr;
    const text::Value* kind =
        decoder != nullptr && decoder->is(VKind::table) ? decoder->find("kind") : nullptr;
    if (kind == nullptr || !kind->is(VKind::string) || kind->as_string() != "diffusion") {
        return std::nullopt;
    }
    const text::Value* plan = decoder->find("tile_plan");
    if (plan == nullptr || !plan->is(VKind::table)) {
        return std::nullopt;
    }
    const text::Value* decode = given(values, "chunk_decode"_option);
    if (decode == nullptr || decode->as_string() != "whole") {
        const text::Value* report = payload.find("report");
        const text::Value* chunks =
            report != nullptr && report->is(VKind::table) ? report->find("chunks") : nullptr;
        if (chunks != nullptr && chunks->is(VKind::array) && chunks->items().size() > 1) {
            return std::nullopt;
        }
        if (const auto layout = chunked_choice(values)) {
            const text::Value* configured = given(values, "frames"_option);
            const bool single_window =
                frames ? *frames <= layout->frames
                       : configured != nullptr && configured->as_integer() <= layout->frames;
            if (!single_window) {
                return std::nullopt;
            }
        }
    }
    std::array<std::int64_t, 4> sizes{};
    const std::array<std::string_view, 4> names = {"tile_frames", "overlap_frames", "tile_pixels",
                                                   "overlap_pixels"};
    for (std::size_t i = 0; i < names.size(); ++i) {
        const text::Value* size = plan->find(names[i]);
        if (size == nullptr || !size->is(VKind::integer) || size->as_integer() < 0 ||
            size->as_integer() > std::int64_t{1} << 30) {
            return std::nullopt;
        }
        sizes[i] = static_cast<std::int64_t>(size->as_integer());
    }
    const kinomtl::ltx2::DiffusionTiles tiles{.tile_frames = sizes[0],
                                              .overlap_frames = sizes[1],
                                              .tile_pixels = sizes[2],
                                              .overlap_pixels = sizes[3]};
    const bool temporal = tiles.tile_frames == 0
                              ? tiles.overlap_frames == 0
                              : tiles.tile_frames >= 16 && tiles.tile_frames % 8 == 0 &&
                                    tiles.overlap_frames % 8 == 0 &&
                                    tiles.overlap_frames < tiles.tile_frames;
    const bool spatial = tiles.tile_pixels == 0 ? tiles.overlap_pixels == 0
                                                : tiles.overlap_pixels < tiles.tile_pixels;
    if (!temporal || !spatial) {
        return std::nullopt;
    }
    return tiles;
}

}  // namespace

std::string RestartSelection::selected_latent_stage() const {
    if (latent_stage) {
        return *latent_stage;
    }
    // The latest denoising stage before the restart's own; an audio or a video restart's, the
    // final.
    return stage == "decode" || stage == "audio" || stage == "video" ? "stage-2" : "stage-1";
}

void check_restart_selection(const RestartSelection& selection) {
    // An audio restart holds the final latents' video, at the run's size; a video restart holds
    // the audio of either latents, which has no size.
    if (selection.stage == "audio" && selection.latent_stage &&
        *selection.latent_stage != "stage-2") {
        throw ConfigError("restart: an audio restart holds the final latents' video, not " +
                          *selection.latent_stage + "'s");
    }
    const bool holds = selection.stage == "audio" || selection.stage == "video";
    if (!holds && selection.latent_stage &&
        !(*selection.latent_stage == "stage-1" ||
          (*selection.latent_stage == "stage-2" && selection.stage == "decode"))) {
        throw ConfigError("restart: " + selection.stage +
                          " restart cannot read latents written at " + *selection.latent_stage);
    }
}

std::filesystem::path RestartManifest::selected_latents() const {
    if (selection.latents) {
        return *selection.latents;
    }
    const std::string stage = selection.selected_latent_stage();
    const std::optional<std::filesystem::path>& selected =
        stage == "stage-1" ? stage_1_latents : final_latents;
    if (!selected) {
        // A draft has no final latents; say how to finish it.
        const text::Value* stop = values.find("stop_after"_option);
        const bool draft = stage == "stage-2" && stage_1_latents && stop != nullptr &&
                           stop->is(VKind::string) && stop->as_string() == "stage-1";
        throw ConfigError("restart run " + selection.run.string() + " has no completed " +
                          latent_artifact(stage) + " output" +
                          (!draft ? ""
                           : selection.stage == "video"
                               ? "; it stopped after stage 1: --latent-stage stage-1 "
                                 "holds its stage-1 audio"
                               : "; it stopped after stage 1: --restart-from stage-2 "
                                 "finishes it, and --latent-stage stage-1 decodes its "
                                 "stage 1 again"));
    }
    return *selected;
}

RestartPlan RestartManifest::plan() const {
    RestartPlan plan;
    plan.stage = selection.stage;
    plan.latent_stage = selection.selected_latent_stage();
    plan.latents = selected_latents();
    plan.latent_stage_given = selection.latent_stage.has_value();
    plan.latents_given = selection.latents.has_value();
    plan.source_run = selection.run;
    plan.source_status = status;
    plan.source_model = model;
    plan.source_format = format;
    plan.source_model_generation = model_generation;
    plan.source_video = video;
    plan.source_output_fingerprints = output_fingerprints;
    plan.source_stage1_adapters = stage1_adapters;
    plan.source_distilled_adapter = distilled_adapter;
    plan.source_known_adapters = known_adapters;
    plan.source_stages = stages;
    plan.source_adain = adain;
    plan.source_chunk_exposure = chunk_exposure;
    plan.source_diffusion_tiles = diffusion_tiles;
    plan.source_decoded_latent_stage = decoded_latent_stage;
    plan.source_stage2_adapters = stage2_adapters;
    plan.source_components = components;
    return plan;
}

RestartSelection restart_selection_of(const text::Value& restart) {
    const auto text = [&](std::string_view name) -> std::optional<std::string> {
        const text::Value* value = restart.find(name);
        return value == nullptr || value->is(VKind::null) ? std::nullopt
                                                          : std::optional(value->as_string());
    };
    RestartSelection selection;
    selection.run = text("restart"_option).value_or("");
    selection.stage = text("restart_from"_option).value_or("decode");
    selection.latent_stage = text("latent_stage"_option);
    if (text("stage2_start"_option) && selection.stage != "stage-2") {
        throw ConfigError("--stage2-start requires --restart-from stage-2");
    }
    if (const std::optional<std::string> latents = text("restart_latents"_option)) {
        selection.latents = *latents;
    }
    return selection;
}

RestartManifest load_restart_manifest(const Model& model, const RestartSelection& selection,
                                      const std::function<void(const text::Value&)>& admit) {
    check_restart_selection(selection);
    RestartRunLog log = read_restart_run(selection.run, model, admit);
    const std::filesystem::path& source = log.source;
    const std::string where = source.string();
    const text::Value& payload = log.payload;
    const text::Value& outputs = log.outputs;
    RestartManifest m;
    m.values = std::move(log.values);

    for (const std::string_view option : kResolvedRestartOptions) {
        const text::Value* value = m.values.find(option);
        if (value == nullptr || value->is(VKind::null)) {
            throw ConfigError("restart run " + where + ": configuration needs resolved " +
                              std::string(option));
        }
    }
    if (m.values.find("model_generation"_option)->as_string() == "auto") {
        throw ConfigError("restart run " + where + ": model_generation must be resolved");
    }
    m.model = model.name();
    if (const text::Value* status = payload.find("status"); status && !status->is(VKind::null)) {
        if (!status->is(VKind::string)) {
            throw ConfigError("restart run " + where + ": status must be a string");
        }
        m.status = status->as_string();
    }
    m.format = payload.find("format")->as_string();
    m.selection = selection;
    m.selection.run = source;
    if (selection.latents) {
        m.selection.latents = absolute_path(expand_user(*selection.latents));
    }
    const text::Value* generation = payload.find("generation");
    m.generation = generation != nullptr && generation->is(VKind::table) ? *generation
                                                                         : text::Value::make_null();
    // The model generation was resolved before this configuration was saved.
    m.model_generation = m.values.find("model_generation"_option)->as_string();
    // The video shape: five positive integers.
    if (const text::Value* shape =
            m.generation.is(VKind::table) ? m.generation.find("video_shape") : nullptr;
        shape != nullptr && !shape->is(VKind::null)) {
        const bool valid =
            shape->is(VKind::array) && shape->items().size() == 5 &&
            std::all_of(shape->items().begin(), shape->items().end(), [](const text::Value& v) {
                return v.is(VKind::integer) && v.as_integer() >= 1 && v.as_integer() <= INT64_MAX;
            });
        if (!valid) {
            throw ConfigError("restart run " + where + ": generation.video_shape is invalid");
        }
        std::array<std::int64_t, 5> dims{};
        for (std::size_t i = 0; i < 5; ++i) {
            dims[i] = static_cast<std::int64_t>(shape->items()[i].as_integer());
        }
        m.video_shape = dims;
    }
    // The run's media: its MP4, or a text-to-audio run's M4A.
    m.video = artifact_path(outputs.find("video"), "video", source);
    if (!m.video) {
        m.video = artifact_path(outputs.find("audio"), "audio", source);
    }
    m.stage_1_latents = artifact_path(outputs.find(kStage1Latents), kStage1Latents, source);
    m.final_latents = artifact_path(outputs.find(kFinalLatents), kFinalLatents, source);
    m.text_conditioning = artifact_path(outputs.find(kTextConditioning), kTextConditioning, source);
    m.output_fingerprints =
        output_fingerprints(payload.find("output_fingerprints"), source, m.warnings);
    // Prefer the bundled copy of an input the parent actually consumed. Without that sidecar
    // its input receipt still identifies the original. A computed start is recomputed by default.
    if (const text::Value* record = payload.find("restart"); record && record->is(VKind::table)) {
        const text::Value* inputs = record->find("inputs");
        const text::Value* input =
            inputs && inputs->is(VKind::table) ? inputs->find(kStage2Start) : nullptr;
        if (input && input->is(VKind::table)) {
            m.supplied_start = artifact_path(outputs.find(kStage2Start), kStage2Start, source);
            if (!m.supplied_start) {
                m.supplied_start = artifact_path(input->find("path"), kStage2Start, source);
                if (const text::Value* hash = input->find("sha256");
                    hash && hash->is(VKind::string)) {
                    m.output_fingerprints.try_emplace(kStage2Start, hash->as_string());
                }
            }
        }
    }
    // The saved run's stages: those its configuration gave, else the default its generation, hdr
    // and hdr_reference resolve to.
    const std::optional<std::int64_t> stages = resolved_stages(m.values);
    if (!stages || (*stages != 1 && *stages != 2)) {
        throw ConfigError("restart run " + where + ": configuration's stages must be 1 or 2");
    }
    m.stages = *stages;
    m.width =
        static_cast<std::int64_t>(value_or_default(model, m.values, "width"_option).as_integer());
    m.height =
        static_cast<std::int64_t>(value_or_default(model, m.values, "height"_option).as_integer());
    if (m.stages == 1) {
        // One stage's one latent file is its stage-1 and its final latents at once.
        if (!m.stage_1_latents) {
            m.stage_1_latents = m.final_latents;
        }
        if (!m.final_latents) {
            m.final_latents = m.stage_1_latents;
        }
        for (const auto& [name, other] :
             {std::pair{kStage1Latents, kFinalLatents}, std::pair{kFinalLatents, kStage1Latents}}) {
            if (!m.output_fingerprints.contains(name) && m.output_fingerprints.contains(other)) {
                m.output_fingerprints[name] = m.output_fingerprints.at(other);
            }
        }
    }
    m.stage1_adapters = saved_adapters(payload.find("adapters"), 1);
    m.stage2_adapters = saved_adapters(payload.find("adapters"), 2);
    m.components = saved_components(m.generation);
    m.known_adapters = saved_known_adapters(payload.find("adapter_sources"), m.stage1_adapters);
    m.adain = saved_adain(payload);
    // What the saved run's chunked stage 2 did with each later chunk's exposure, or a draft or a
    // decode resolved: as its configuration records it, keep or off, which every record of the
    // run holds, an interrupted or failed run's too (run_configuration). A run log from before
    // that records it in a completed run's report alone, and one from before the option nowhere,
    // its run having kept none.
    if (const text::Value* exposure = m.values.find("chunk_exposure"_option);
        exposure != nullptr && exposure->is(VKind::string) && exposure->as_string() != "auto") {
        m.chunk_exposure = exposure->as_string();
    } else if (const text::Value* report = payload.find("report");
               report != nullptr && report->is(VKind::table)) {
        if (const text::Value* exposure = report->find("chunk_exposure");
            exposure != nullptr && exposure->is(VKind::string)) {
            m.chunk_exposure = exposure->as_string();
        }
    }
    // The diffusion decoder's tiles the saved run's decode recorded, with the stage whose latents
    // it decoded, which a decode restart of the same latents replays (bind_options).
    const text::Value* decoded =
        m.generation.is(VKind::table) ? m.generation.find("decoded_latent_stage") : nullptr;
    if (decoded != nullptr && decoded->is(VKind::string)) {
        const auto frames = m.video_shape ? std::optional{(*m.video_shape)[2]} : std::nullopt;
        m.diffusion_tiles = saved_diffusion_tiles(m.generation, payload, m.values, frames);
        m.decoded_latent_stage = decoded->as_string();
    }
    if (const text::Value* marked = payload.find("distilled_adapter");
        marked != nullptr && marked->is(VKind::table)) {
        if (const text::Value* path = marked->find("path");
            path != nullptr && path->is(VKind::string)) {
            m.distilled_adapter = path->as_string();
        }
    }
    // A draft has its stage-1 latents alone, whose audio its video restart holds unless told.
    if (m.selection.stage == "video" && !m.selection.latent_stage && !m.final_latents &&
        m.stage_1_latents) {
        const text::Value* stop = m.values.find("stop_after"_option);
        if (stop != nullptr && stop->is(VKind::string) && stop->as_string() == "stage-1") {
            m.selection.latent_stage = "stage-1";
        }
    }
    const std::filesystem::path selected = m.selected_latents();
    std::error_code ignored;
    if (!std::filesystem::is_regular_file(selected, ignored)) {
        throw ConfigError("restart latent artifact does not exist: " + selected.string());
    }
    return m;
}

text::Value restart_base(const RestartManifest& m) {
    const std::filesystem::path& run = m.selection.run;
    // A frozen video file's run writes the file's own track with its audio, and a frozen audio
    // file's its video with the file's own sound, which no restart decodes or holds again: the
    // file is run again.
    if (const text::Value* v = m.values.find("frozen_video"_option);
        v != nullptr && !v->is(VKind::null)) {
        throw ConfigError("restart run " + run.string() +
                          " is a run of a frozen video file, which is not restarted: run the file "
                          "again with --frozen-video");
    }
    if (const text::Value* v = m.values.find("frozen_audio"_option);
        v != nullptr && !v->is(VKind::null)) {
        throw ConfigError("restart run " + run.string() +
                          " is a run of a frozen audio file, which is not restarted: run the file "
                          "again with --frozen-audio");
    }
    // A text-to-audio run is its one audio stage, which no stage 2 refines.
    if (m.selection.stage == "stage-2" && text_to_audio(m.values)) {
        throw ConfigError("restart run " + run.string() +
                          " is text to audio (generate_video = false), one audio stage with no "
                          "stage 2 to restart: restart it from decode");
    }
    // An audio restart holds an SDR video's latents, made from a prompt or images.
    if (m.selection.stage == "audio") {
        if (text_to_audio(m.values)) {
            throw ConfigError("restart run " + run.string() +
                              " is text to audio (generate_video = false), with no video for an "
                              "audio restart to hold");
        }
        if (const text::Value* v = m.values.find("hdr"_option);
            v != nullptr && !v->is(VKind::null)) {
            throw ConfigError("restart run " + run.string() +
                              " is an HDR run, which an audio restart does not hold");
        }
    }
    // A video restart holds a run's audio, from a prompt, images or text alone, and generates an
    // SDR video to it.
    // A saved run records whether it made audio (kResolvedRestartOptions).
    if (m.selection.stage == "video") {
        if (!m.values.find("generate_audio"_option)->as_bool()) {
            throw ConfigError("restart run " + run.string() +
                              " made no audio (generate_audio = false), so a video restart has "
                              "none to hold");
        }
        if (const text::Value* v = m.values.find("hdr"_option);
            v != nullptr && !v->is(VKind::null)) {
            throw ConfigError("restart run " + run.string() +
                              " is an HDR run, which a video restart does not make again");
        }
    }
    text::Value base = m.values;
    // The saved layer uses the same window spelling and adapter ownership rules as live layers.
    adapter_window_spelling(base);
    stage_adapter_window_spelling(base);
    coherence_window_spelling(base);
    draft_and_refiner_selection(base, nullptr);
    // The saved run's own selection, and a draft's stop after stage 1, which the restart runs past;
    // and its choice of AdaIN's offset, which counts only for the restart that gives it, so that a
    // restart of a run that measured its offset replays that offset.
    for (const std::string_view name :
         {"restart"_option, "restart_from"_option, "latent_stage"_option, "restart_latents"_option,
          "stage2_start"_option, "stop_after"_option, "adain_offset"_option}) {
        base.erase(name);
    }
    base.set("dry_run"_option, text::Value::from_bool(false));

    if (m.selection.stage == "stage-2" && m.supplied_start) {
        base.set("stage2_start"_option, text::Value::from_string(m.supplied_start->string()));
    }
    if (m.selection.stage == "stage-2" && m.text_conditioning) {
        base.set("text_conditioning"_option,
                 text::Value::from_string(m.text_conditioning->string()));
    }
    if (m.video_shape) {
        const auto& [batch, channels, frames, height, width] = *m.video_shape;
        if (batch != 1 || channels != 3) {
            std::string shape;
            for (const std::int64_t dim : *m.video_shape) {
                shape += (shape.empty() ? "(" : ", ") + std::to_string(dim);
            }
            throw ConfigError("restart run " + run.string() + " has unsupported video shape " +
                              shape + ")");
        }
        // The frames the video holds. Its size is not the run's after a decode of stage-1 latents,
        // which holds half of it; the saved configuration has the run's own.
        base.set("frames"_option, text::Value::from_integer(frames));
        base.set("duration"_option, text::Value::make_null());
    }
    // A single-stage run's stage 2 refines its latents at twice its size, as the two-stage layout's
    // stage 2 refines its half-size stage 1.
    if (m.selection.stage == "stage-2" && m.stages == 1) {
        base.set("width"_option, text::Value::from_integer(2 * m.width));
        base.set("height"_option, text::Value::from_integer(2 * m.height));
        base.set("stages"_option, text::Value::from_integer(2));
    }

    // An audio restart is one stage at its video's size, which holds that video as it is: nothing
    // conditions, refines or steadies it, and the audio is generated.
    if (m.selection.stage == "audio") {
        base.erase("reference_video"_option);
        for (const std::string_view modifier : kReferenceVideoModifiers) {
            base.erase(modifier);
        }
        for (const std::string_view name : {"images"_option,
                                            "generated_keyframes"_option,
                                            "first_frame_mode"_option,
                                            "first_frame_marker"_option,
                                            "reference_image"_option,
                                            "reference_image_strength"_option,
                                            "reference_attention_bias"_option,
                                            "chunked"_option,
                                            "chunk_frames"_option,
                                            "chunk_carry_frames"_option,
                                            "chunk_blend_frames"_option,
                                            "chunk_decode"_option,
                                            "chunk_exposure"_option,
                                            "chunk_prompts"_option,
                                            "chunk_prompt_files"_option,
                                            "refiner"_option,
                                            "refiner_text"_option,
                                            "refiner_text_conditioning"_option,
                                            "refiner_noise"_option,
                                            "refiner_audio"_option,
                                            "refiner_path"_option,
                                            "refiner_adapter"_option,
                                            "refiner_steps"_option,
                                            "refiner_strength"_option,
                                            "refiner_adapter_sigma_window"_option,
                                            "refiner_adapter_step_strengths"_option,
                                            "stage2_sampler"_option,
                                            "stage2_sigmas"_option,
                                            "stage2_sparse_attention"_option,
                                            "stage2_dense_layers"_option,
                                            "adain"_option,
                                            "adain_target"_option,
                                            "adain_spread"_option,
                                            "adain_guard"_option,
                                            "adain_region"_option,
                                            "adain_region_window"_option,
                                            "adain_region_saturation"_option,
                                            "adain_detail"_option,
                                            "adain_background"_option,
                                            "adain_fallback"_option,
                                            "draft_coherence"_option,
                                            "refiner_coherence"_option,
                                            "draft_coherence_sigma_window"_option,
                                            "refiner_coherence_sigma_window"_option,
                                            "coherence_frames"_option,
                                            "coherence_conditions"_option}) {
            base.erase(name);
        }
        base.set("stages"_option, text::Value::from_integer(1));
        base.set("generate_audio"_option, text::Value::from_bool(true));
        base.set("save_media_conditioning"_option, text::Value::from_bool(false));
    }
    // A video restart generates the clip whole beside the audio it holds, which stage 2 holds too;
    // a text-to-audio run's one audio stage gives way to the stages a video takes.
    if (m.selection.stage == "video") {
        for (const std::string_view name :
             {"chunked"_option, "chunk_frames"_option, "chunk_carry_frames"_option,
              "chunk_blend_frames"_option, "chunk_decode"_option, "chunk_exposure"_option,
              "chunk_prompts"_option, "chunk_prompt_files"_option}) {
            base.erase(name);
        }
        if (text_to_audio(m.values)) {
            base.erase("stages"_option);
        }
        base.set("generate_video"_option, text::Value::from_bool(true));
        base.set("refiner_audio"_option, text::Value::from_string("frozen"));
    }
    // A stage does not inherit requests for sidecars it cannot write; decode writes no text station
    // and no media conditioning.
    if (m.selection.stage == "decode") {
        base.set("save_text_conditioning"_option, text::Value::from_bool(false));
        base.set("save_media_conditioning"_option, text::Value::from_bool(false));
    }

    std::string stem = run.stem().string();
    if (m.video) {
        stem = m.video->stem().string();
    } else if (stem.ends_with("_run")) {
        stem.resize(stem.size() - 4);
    }
    // A single-stage run's one latent file is stage 1's, whichever latent stage selects it.
    std::string latent = m.stages == 1 ? "stage-1" : m.selection.selected_latent_stage();
    latent.erase(std::remove(latent.begin(), latent.end(), '-'), latent.end());
    const std::string suffix = m.selection.stage == "stage-2" ? "stage2"
                               : m.selection.stage == "audio" ? "audio"
                               : m.selection.stage == "video" ? "video"
                                                              : latent + "_decode";
    base.set("output"_option, text::Value::make_null());
    // A restart tapes only when it asks to: the saved run's directory holds that run's tape.
    base.erase("layer_tap"_option);
    base.erase("layer_tap_rows"_option);
    base.set(
        "output_dir"_option,
        text::Value::from_string((m.video ? m.video->parent_path() : run.parent_path()).string()));
    base.set("output_prefix"_option, text::Value::from_string(stem + "_" + suffix));

    return base;
}

std::shared_ptr<const SavedRun> read_restart(const Model& model, const text::Value& restart,
                                             const std::function<void(const text::Value&)>& admit) {
    auto manifest = std::make_shared<RestartManifest>(
        load_restart_manifest(model, restart_selection_of(restart), admit));
    manifest->stage = manifest->selection.stage;
    manifest->values = restart_base(*manifest);
    // An audio or a video restart encodes the saved run's prompt or one given with the restart.
    // Keep the saved station until composition decides whether a prompt is still selected.
    if ((manifest->stage == "audio" || manifest->stage == "video") &&
        given(manifest->values, "text_conditioning"_option) != nullptr) {
        manifest->replaced_by.push_back(
            {std::string("text_conditioning"_option), {std::string("prompt"_option)}});
    }
    return manifest;
}

text::Value restart_record(const RestartPlan& plan, const std::filesystem::path& text_conditioning,
                           std::uint64_t decoder_seed, std::vector<std::string>& warnings) {
    const auto parent = [&](const std::string& name) -> std::optional<std::string> {
        const auto found = plan.source_output_fingerprints.find(name);
        return found == plan.source_output_fingerprints.end()
                   ? std::nullopt
                   : std::optional<std::string>(found->second);
    };
    const std::string latents = latent_artifact(plan.latent_stage);
    text::Value inputs;
    inputs.set(latents,
               input_receipt(plan.latents, latents, parent(latents),
                             expected_metadata(latents, plan.source_stages == 1), warnings));
    if (plan.stage == "stage-2") {
        if (!plan.stage2_start.empty()) {
            inputs.set(kStage2Start, input_receipt(plan.stage2_start, kStage2Start,
                                                   parent(kStage2Start), {}, warnings));
        }
        if (text_conditioning.empty()) {
            throw ConfigError(plan.stage + " restart requires a text-conditioning sidecar");
        }
        inputs.set(kTextConditioning,
                   input_receipt(text_conditioning, kTextConditioning, parent(kTextConditioning),
                                 expected_metadata(kTextConditioning, false), warnings));
    }
    // An adapter file stage 1 read that has changed since: the stage-1 latents hold its earlier
    // version, which stage 2 may now not match. One that cannot be read is left to the run, which
    // reads it again only where stage 2 uses it.
    if (plan.stage == "stage-2") {
        std::vector<std::filesystem::path> changed;
        for (const SavedAdapterFile& file : plan.source_stage1_adapters) {
            const auto now = file_identity(file.path);
            if (now && (now->first != file.size || now->second != file.modified_ns) &&
                std::ranges::find(changed, file.path) == changed.end()) {
                changed.push_back(file.path);
                warnings.push_back("Adapter " + text::display_bytes(file.path.string()) +
                                   " has changed since the saved run's stage 1 read it (its size "
                                   "or modification time differs); the stage-1 latents this "
                                   "restart reads hold the earlier version");
            }
        }
    }
    bool identity_mismatch = false;
    bool metadata_mismatch = false;
    for (const auto& [name, receipt] : inputs.members()) {
        const text::Value* matches = receipt.find("matches_parent");
        identity_mismatch =
            identity_mismatch || (matches->is(VKind::boolean) && !matches->as_bool());
        metadata_mismatch =
            metadata_mismatch || !receipt.find("metadata_mismatches")->members().empty();
    }
    text::Value out;
    out.set("source_run", text::Value::from_string(plan.source_run.string()));
    out.set("source_status", text::Value::string_or_null(plan.source_status));
    out.set("source_format", text::Value::from_string(plan.source_format));
    out.set("source_model", text::Value::from_string(plan.source_model));
    out.set("source_model_generation", text::Value::string_or_null(plan.source_model_generation));
    out.set("stage", text::Value::from_string(plan.stage));
    out.set("latent_stage", text::Value::from_string(plan.latent_stage));
    out.set("decoder_seed", text::Value::from_integer(static_cast<__int128>(decoder_seed)));
    out.set("inputs", std::move(inputs));
    out.set("identity_mismatch", text::Value::from_bool(identity_mismatch));
    out.set("metadata_mismatch", text::Value::from_bool(metadata_mismatch));
    return out;
}

namespace {

// At a stage-2 restart, the warning when `name`, which the saved run used as `saved`, is now
// another file.
std::optional<std::string> adapter_change(const RestartPlan& plan, std::string_view name,
                                          const std::filesystem::path& saved,
                                          const std::filesystem::path& now) {
    if (plan.stage != "stage-2" || saved.empty() || now.empty()) {
        return std::nullopt;
    }
    std::error_code error;
    if (std::filesystem::equivalent(saved, now, error)) {
        return std::nullopt;
    }
    return std::string(name) + " is now " + text::display_bytes(now.string()) + ", not " +
           text::display_bytes(saved.string()) +
           ", the file the saved run used; the stage-1 latents this restart reads hold that "
           "file's effect";
}

}  // namespace

std::optional<std::string> distilled_adapter_change(const RestartPlan& plan,
                                                    const std::filesystem::path& now) {
    return adapter_change(plan, "The distilled adapter", plan.source_distilled_adapter, now);
}

std::vector<std::string> known_adapter_changes(const RestartPlan& plan,
                                               const GenerateOptions& options) {
    std::vector<std::string> out;
    if (plan.stage != "stage-2") {
        return out;
    }
    const std::vector<float> sigmas = stage_schedule(options, 2);
    std::vector<std::string> warned;
    for (const AdapterOrigin& origin : options.origins) {
        const auto& entry = options.adapters.at(origin.index);
        const std::filesystem::path& now = entry.path;
        if (origin.keyword.empty() || now.empty() ||
            std::ranges::contains(warned, origin.keyword)) {
            continue;
        }
        if (std::ranges::none_of(entry.step_strengths(2, sigmas),
                                 [](double strength) { return strength != 0.0; })) {
            continue;
        }
        for (const SavedKnownAdapter& saved : plan.source_known_adapters) {
            std::error_code error;
            if (saved.keyword != origin.keyword ||
                std::filesystem::equivalent(saved.path, now, error)) {
                continue;
            }
            out.push_back("Adapter " + origin.keyword + " finds " +
                          text::display_bytes(now.string()) + " at this restart, not " +
                          text::display_bytes(saved.path.string()) +
                          ", which the saved run took for it" +
                          (saved.stage1 ? "; the stage-1 latents this restart reads hold that "
                                          "file's effect"
                                        : ""));
            warned.push_back(origin.keyword);
            break;
        }
    }
    return out;
}

void compare_restart_adapters(GenerateOptions& options) {
    if (!options.restart || options.restart->stage != "stage-2" ||
        !options.restart->stage2_start.empty()) {
        return;
    }
    auto& changes = options.restart->stage2_adapter_changes.emplace();
    const auto& saved = options.restart->source_stage2_adapters;
    const auto profile =
        kinomtl::ltx2::adapter_profile_for_stage(options.adapters, 2, stage_schedule(options, 2));
    if (saved.size() != profile.size()) {
        changes.push_back(std::format("adapter entries in stage 2: {} recorded, {} in this refine",
                                      saved.size(), profile.size()));
        return;
    }
    for (std::size_t i = 0; i < profile.size(); ++i) {
        const auto& now = profile[i];
        const auto& then = saved[i];
        const std::string label = std::format("stage-2 adapter entry {}", i + 1);
        if (now.path.empty()) {
            changes.push_back(label + " has no resolved file");
        } else if (!then.applied) {
            changes.push_back(label + " has an incomplete saved receipt");
        } else {
            std::error_code error;
            const auto identity = file_identity(now.path);
            if (now.path != then.path && !std::filesystem::equivalent(now.path, then.path, error)) {
                changes.push_back(label + " changed from " +
                                  text::display_bytes(then.path.string()) + " to " +
                                  text::display_bytes(now.path.string()));
            } else if (!identity || identity->first != then.size ||
                       identity->second != then.modified_ns) {
                changes.push_back(text::display_bytes(now.path.string()) +
                                  " (file size or modification time differs)");
            } else if (now.strength != then.applied->strength ||
                       now.step_strengths != then.applied->step_strengths ||
                       canonical_adapter_terms(now.exclude) != then.applied->exclude ||
                       canonical_adapter_terms(now.include) != then.applied->include) {
                changes.push_back(text::display_bytes(now.path.string()) +
                                  " (strengths or target filters differ)");
            }
        }
    }
}

std::vector<std::string> stage2_file_changes(
    const RestartPlan& plan,
    std::span<const std::pair<std::string, std::filesystem::path>> components) {
    std::vector<std::string> out;
    if (plan.stage != "stage-2") {
        return out;
    }
    const auto changed = [&](const std::filesystem::path& path, bool recorded) {
        std::string name = text::display_bytes(path.string());
        if (!recorded) {
            name += " (no identity recorded)";
        }
        if (!std::ranges::contains(out, name)) {
            out.push_back(std::move(name));
        }
    };
    for (const auto& [kind, path] : components) {
        const auto recorded = plan.source_components.find(kind);
        if (recorded == plan.source_components.end()) {
            changed(path, false);
            continue;
        }
        std::string now;
        try {
            now = component_fingerprint(path);
        } catch (const Error&) {
            // A file that cannot be read now matches nothing recorded.
        }
        // Another snapshot of the same repository is another file, whatever its fingerprint: a
        // folder's, its config.json's alone, can be the same over new weights.
        if (now != recorded->second.fingerprint || moved_snapshot(recorded->second.path, path)) {
            changed(path, true);
        }
    }
    return out;
}

std::vector<std::string> snapshot_changes(
    const RestartPlan& plan,
    std::span<const std::pair<std::string, std::filesystem::path>> components) {
    // Each repository and pair of revisions, with the components read from them, in the order
    // first found.
    struct Moved {
        HubSnapshot then;
        std::string now;
        std::vector<std::string> kinds;
    };
    std::vector<Moved> moved;
    for (const auto& [kind, path] : components) {
        const auto recorded = plan.source_components.find(kind);
        if (recorded == plan.source_components.end()) {
            continue;
        }
        const auto revisions = moved_snapshot(recorded->second.path, path);
        if (!revisions) {
            continue;
        }
        const auto& [then, now] = *revisions;
        auto same = std::ranges::find_if(moved, [&](const Moved& entry) {
            return entry.then.folder == then.folder && entry.then.revision == then.revision &&
                   entry.now == now;
        });
        if (same == moved.end()) {
            same = moved.insert(moved.end(), Moved{then, now, {}});
        }
        if (!std::ranges::contains(same->kinds, kind)) {
            same->kinds.push_back(kind);
        }
    }
    std::vector<std::string> out;
    for (const Moved& entry : moved) {
        out.push_back("This restart reads " + text::join(entry.kinds, ", ") + " from snapshot " +
                      entry.now + " of " + hub_repository(entry.then.folder) +
                      ", and the saved run read " + (entry.kinds.size() == 1 ? "it" : "them") +
                      " from snapshot " + entry.then.revision +
                      ": another revision, whose files may differ from the saved run's");
    }
    return out;
}

std::vector<std::pair<std::string, std::filesystem::path>> stage2_components(
    const GenerateOptions& options, const kinomtl::ltx2::ModelFiles& files,
    const kinomtl::ltx2::RefinerFiles* refiner, const kinomtl::ltx2::RefinerTextFiles* text) {
    std::vector<std::pair<std::string, std::filesystem::path>> out;
    if (!options.restart || options.restart->stage2_start.empty()) {
        out.emplace_back("spatial_upscaler", files.spatial_upscaler);
    }
    out.emplace_back("video_vae", files.video_vae.empty() ? files.transformer : files.video_vae);
    if (uses_reference_video(options, 2)) {
        out.emplace_back("reference_video", options.reference_video->path);
    }
    if (refiner == nullptr) {
        out.emplace_back("transformer", files.transformer);
        return out;
    }
    out.emplace_back("refiner_transformer", refiner->transformer);
    if (text != nullptr) {
        out.emplace_back("refiner_text_encoder", text->text_encoder);
        out.emplace_back("refiner_connector", text->text_connectors);
        out.emplace_back("refiner_text_projection", text->text_connectors);
    } else if (!options.refiner.text_conditioning.empty()) {
        out.emplace_back("refiner_text_conditioning", options.refiner.text_conditioning);
    }
    return out;
}

std::vector<std::string> station_changes(const RestartPlan& plan, const text::Value& record) {
    std::vector<std::string> out;
    const text::Value* inputs = record.is(VKind::table) ? record.find("inputs") : nullptr;
    if (plan.stage != "stage-2" || inputs == nullptr || !inputs->is(VKind::table)) {
        return out;
    }
    for (const auto& [name, receipt] : inputs->members()) {
        const text::Value* matches = receipt.find("matches_parent");
        if (matches != nullptr && matches->is(VKind::boolean) && matches->as_bool()) {
            continue;
        }
        std::string changed = text::display_bytes(receipt.find("path")->as_string());
        if (matches == nullptr || !matches->is(VKind::boolean)) {
            const text::Value* parent = receipt.find("parent_sha256");
            changed += parent == nullptr || parent->is(VKind::null) ? " (no identity recorded)"
                                                                    : " (not read)";
        }
        out.push_back(std::move(changed));
    }
    return out;
}

}  // namespace kinomtl::config::ltx2
