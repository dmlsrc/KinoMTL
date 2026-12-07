#include "config/ltx2/binding.hpp"

#include <utility>

#include "config/admission.hpp"
#include "config/defaults.hpp"
#include "config/generate_config.hpp"
#include "config/layer_rules.hpp"
#include "config/ltx2/adain.hpp"
#include "config/ltx2/adapter_records.hpp"
#include "config/ltx2/chunks.hpp"
#include "config/ltx2/coherence.hpp"
#include "config/ltx2/draft.hpp"
#include "config/ltx2/duration.hpp"
#include "config/ltx2/image_conditions.hpp"
#include "config/ltx2/reference_video.hpp"
#include "config/ltx2/refiner.hpp"
#include "config/ltx2/restart.hpp"
#include "config/ltx2/sparse_attention.hpp"
#include "config/ltx2/stage_adapters.hpp"
#include "config/ltx2/stage_locks.hpp"
#include "config/user_paths.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/frame_rate.hpp"
#include "kinomtl/ltx2/hdr_recipe.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/onset.hpp"
#include "kinomtl/sampling.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/write.hpp"

namespace kinomtl::config::ltx2 {

namespace {

// A path with its leading ~ expanded and its remaining bytes kept.
std::filesystem::path path_of(const text::Value& value) { return expand_user(value.as_string()); }

void read_attention_bias(ImageCondition& image, const text::Value* biases) {
    if (biases != nullptr) {
        for (const text::Value& bias : biases->items()) {
            image.attention_bias.push_back(bias.as_real());
        }
    }
}

}  // namespace

// A frame rate, exact: KinoMTL times its frames by a rational rate, which a decimal of up to 18
// digits or a fraction gives; a float whose shortest spelling has an exponent (from 1e16, or below
// 1e-4), such as 1e+300, has none.
FrameRate rate_of(const text::Value& value) {
    const std::string text = value.is(VKind::string)    ? value.as_string()
                             : value.is(VKind::integer) ? text::decimal(value.as_integer())
                                                        : text::toml_float(value.as_real());
    try {
        return parse_frame_rate("--fps", text);
    } catch (const ConfigError&) {
        throw;
    } catch (const Error&) {
        throw ConfigError("fps = " + text +
                          " is not implemented: KinoMTL takes a frame rate it holds exactly, a "
                          "decimal of up to 18 digits or a fraction");
    }
}

std::vector<ImageCondition> images_of(const text::Value& value) {
    std::vector<ImageCondition> out;
    const Admission none{};
    for (const text::Value& item : value.items()) {
        ImageCondition image;
        image.path = path_of(*item.find("path"));
        if (const text::Value* frame = item.find("frame_index")) {
            image.frame_index = frame_index_text(none, *frame, "");
        }
        if (const text::Value* s = item.find("strength")) {
            image.strength = s->as_real();
        }
        if (const text::Value* s = item.find("stage1_strength")) {
            image.stage1_strength = s->as_real();
        }
        if (const text::Value* s = item.find("stage2_strength")) {
            image.stage2_strength = s->as_real();
        }
        if (const text::Value* scope = item.find("each_chunk")) {
            image.each_chunk = scope->as_bool();
        }
        read_attention_bias(image, item.find("attention_bias"));
        out.push_back(std::move(image));
    }
    return out;
}

std::vector<ImageCondition> configured_images(const text::Value& values) {
    const text::Value* authored = given(values, "images"_option);
    auto images = authored != nullptr ? images_of(*authored) : std::vector<ImageCondition>();
    if (const text::Value* source = given(values, "reference_image"_option)) {
        ImageCondition legacy{.path = path_of(*source), .frame_index = "0", .each_chunk = true};
        if (const text::Value* strength = given(values, "reference_image_strength"_option)) {
            legacy.strength = strength->as_real();
        }
        read_attention_bias(legacy, given(values, "reference_attention_bias"_option));
        images.push_back(std::move(legacy));
    }
    return images;
}

namespace {

SidecarChoice choice_of(const text::Value& values, std::string_view path) {
    SidecarChoice choice;
    if (const text::Value* v = given(values, path)) {
        choice.value = v->as_bool();
    }
    return choice;
}

StageSampler sampler_of(const std::string& name) {
    if (name == "deterministic") {
        return StageSampler::deterministic;
    }
    return name == "ancestral" ? StageSampler::ancestral : StageSampler::automatic;
}

}  // namespace

GenerateOptions read_options(const text::Value& values) {
    GenerateOptions o;
    o.model.hf_home = default_hf_home();
    const auto get = [&](std::string_view path) { return given(values, path); };

    if (const text::Value* v = get("adapters"_option)) {
        for (const text::Value& record : v->items()) {
            o.adapters.push_back(adapter_selection(record));
            if (is_distilled(record)) {
                if (o.distilled) {
                    throw ConfigError("adapters[" + std::to_string(o.distilled->index) +
                                      "] and adapters[" + std::to_string(o.adapters.size() - 1) +
                                      "] are both distilled; only one entry can be");
                }
                o.distilled =
                    DistilledEntry{o.adapters.size() - 1, record.find("strength") != nullptr};
                o.model.distilled = true;
                o.model.distilled_adapter = o.adapters.back().path;
            }
            // An entry that names a known adapter, whose file comes with the model files.
            if (std::string keyword = keyword_of(record); !keyword.empty()) {
                o.origins.push_back({.index = o.adapters.size() - 1,
                                     .source = "adapters",
                                     .keyword = std::move(keyword)});
            }
        }
    }
    if (const text::Value* v = get("check_adapter_weights"_option)) {
        o.check_adapter_weights = v->as_bool();
    }

    if (const text::Value* v = get("prompt"_option); v && !v->as_string().empty()) {
        o.prompt.text = v->as_string();
    }
    if (const text::Value* v = get("prompt_unconditional"_option)) {
        o.prompt.unconditional = v->as_bool();
    }
    if (const text::Value* v = get("prompt_weights"_option)) {
        o.prompt_weights = v->as_bool();
    }
    if (const text::Value* v = get("width"_option)) {
        o.width = static_cast<std::int64_t>(v->as_integer());
    }
    if (const text::Value* v = get("height"_option)) {
        o.height = static_cast<std::int64_t>(v->as_integer());
    }
    if (const text::Value* v = get("fps"_option)) {
        o.fps = rate_of(*v);
    }
    if (const text::Value* v = get("frames"_option)) {
        o.frames = static_cast<std::int64_t>(v->as_integer());
    }
    if (const text::Value* v = get("duration"_option)) {
        o.frames = covering_frames(v->as_real(), o.fps);
    }
    // An automatic duration: frames and duration both cleared, the duration head's to choose.
    if (!resolved_frames(values)) {
        o.auto_duration = true;
        o.frames = 0;
    }
    if (const text::Value* v = get("auto_duration_min"_option)) {
        o.auto_duration_min = v->as_real();
    }
    if (const text::Value* v = get("auto_duration_max"_option)) {
        o.auto_duration_max = v->as_real();
    }
    if (const text::Value* v = get("seed"_option)) {
        o.seed = seed_of(*v);
    }
    if (const text::Value* v = get("seeds"_option)) {
        for (const text::Value& seed : v->items()) {
            o.seeds.push_back(seed_of(seed));
        }
    }
    if (const text::Value* v = get("noise_stream"_option)) {
        o.noise_backend = v->as_string() == "mlx" ? NoiseBackend::mlx : NoiseBackend::torch_mps;
    }
    if (const text::Value* v = get("stage1_sampler"_option)) {
        o.stage1_sampler = sampler_of(v->as_string());
    }
    if (const text::Value* v = get("stage2_sampler"_option)) {
        o.stage2_sampler = sampler_of(v->as_string());
    }
    // Each stage's schedule as given, or the one its recipe implies: stage 1's the draft's steps',
    // stage 2's a one-step refine's; where each came from; and the samplers the recipes imply at
    // auto.
    o.stage1_sigmas = stage1_sigmas(values);
    o.stage2_sigmas = stage2_sigmas(values);
    o.stage1_sigma_source = sigma_source(values, 1);
    o.stage2_sigma_source = sigma_source(values, 2);
    o.stage1_recipe_sampler = recipe_sampler(values, 1);
    o.stage2_recipe_sampler = recipe_sampler(values, 2);
    o.draft.steps = draft_steps(values);
    if ((o.draft.adapter = stage_adapter_choice(values, 1).adapter) != nullptr) {
        o.draft.noise = draft_adapter_noise(values).value_or(NoiseLevel{});
        o.draft.strength = draft_strength(values);
    }
    o.refiner.kind = refiner_of(values);
    o.refiner.adapter = stage_adapter_choice(values, 2).adapter;
    o.refiner.steps = refine_steps(values);
    o.refiner.strength = refiner_strength(values);
    if (const text::Value* v = get("refiner_path"_option)) {
        o.refiner.path = path_of(*v);
    }
    if (const text::Value* v = get("refiner_text"_option)) {
        o.refiner.recipe_text = v->as_string() != "run";
    }
    if (const text::Value* v = get("refiner_text_conditioning"_option)) {
        o.refiner.text_conditioning = path_of(*v);
    }
    o.refiner.noise = refiner_noise(values);
    o.refiner.audio = refiner_audio_given(values);
    o.adain = adain_options(values);
    o.coherence = coherence_request(values);
    // The refiner replaces the distilled entry's distillation in stage 2, so it takes no
    // strength there (check_refiner refuses one set to more).
    if (o.distilled && o.refiner.kind != kinomtl::ltx2::RefinerKind::distilled) {
        o.adapters[o.distilled->index].stage2_strength = 0.0;
    }
    // Unset, the audio is on, and off for an HDR conversion, which is video-only.
    o.generate_audio = get("hdr"_option) == nullptr || get("hdr_reference"_option) == nullptr;
    if (const text::Value* v = get("generate_audio"_option)) {
        o.generate_audio = v->as_bool();
    }
    // Unset, the video is on; off, text to audio.
    o.generate_video = !text_to_audio(values);
    if (const text::Value* v = get("generated_keyframes"_option)) {
        o.generated_keyframes = static_cast<std::int64_t>(v->as_integer());
    }
    o.chunks = chunked_choice(values);
    o.reference_video = reference_video_choice(values);
    if (const text::Value* v = get("text_conditioning"_option)) {
        o.text_conditioning = path_of(*v);
    }
    o.images = configured_images(values);
    if (const text::Value* v = get("first_frame_mode"_option)) {
        o.first_frame_mode = parse_first_frame_mode("--first-frame-mode", v->as_string());
    }
    if (const text::Value* v = get("first_frame_marker"_option)) {
        o.mark_first_frame = v->as_string() == "always";
    }
    if (const text::Value* v = get("vae_tiling"_option)) {
        o.vae_tiling.mode = v->as_string();
    }
    if (const text::Value* v = get("vae_temporal_tile_frames"_option)) {
        o.vae_tiling.tile_frames = static_cast<std::int64_t>(v->as_integer());
    }
    if (const text::Value* v = get("vae_temporal_overlap_frames"_option)) {
        o.vae_tiling.overlap_frames = static_cast<std::int64_t>(v->as_integer());
    }
    if (const text::Value* v = get("vae_sharpen"_option)) {
        o.diffusion_decode.sharpen = v->as_real();
    }
    if (const text::Value* v = get("vae_sharpen_radius"_option)) {
        o.diffusion_decode.sharpen_radius = v->as_real();
    }

    if (const text::Value* v = get("output"_option)) {
        o.output = path_of(*v);
    }
    if (const text::Value* v = get("output_dir"_option)) {
        o.output_dir = path_of(*v);
    }
    if (const text::Value* v = get("output_prefix"_option)) {
        o.output_prefix = v->as_string();
    }
    if (const text::Value* v = get("output_suffix"_option)) {
        o.output_suffix = v->as_string();
    }
    if (const text::Value* v = get("encode_quality"_option)) {
        o.encode_quality = v->as_real();
    }
    if (const text::Value* v = get("audio_onset_trim"_option)) {
        o.onset = OnsetTrim::parse(onset_text(Admission{}, *v, ""));
    }
    o.save_run_log = choice_of(values, "save_run_log"_option);
    o.save_console_log = choice_of(values, "save_console_log"_option);
    o.save_effective_config = choice_of(values, "save_effective_config"_option);
    o.save_audio_sidecar = choice_of(values, "save_audio_sidecar"_option);
    if (const text::Value* v = get("hdr"_option)) {
        using HdrAuthoring = kinomtl::ltx2::HdrAuthoring;
        const std::string mode = v->as_string();
        o.hdr = mode == "ACESCG"    ? HdrAuthoring::acescg
                : mode == "ACESCCT" ? HdrAuthoring::acescct
                                    : HdrAuthoring::srgb_linear;
    }
    // An HDR run looks for its IC-LoRA with the model files.
    o.model.hdr = get("hdr"_option) != nullptr;
    o.model.hdr_reference = get("hdr_reference"_option) != nullptr;
    if (const text::Value* v = get("hdr_reference"_option)) {
        HdrReferenceChoice& reference = o.hdr_reference.emplace();
        reference.path = path_of(*v);
        if (const text::Value* strength = get("hdr_reference_strength"_option)) {
            reference.strength = strength->as_real();
        }
        if (const text::Value* fit = get("hdr_reference_fit"_option)) {
            reference.fit = fit->as_string() == "crop" ? kinomtl::ltx2::ReferenceFit::crop
                                                       : kinomtl::ltx2::ReferenceFit::pad;
        }
    }
    if (const text::Value* v = get("frozen_video"_option)) {
        FrozenVideoChoice& frozen = o.frozen_video.emplace();
        frozen.path = path_of(*v);
        if (const text::Value* fit = get("frozen_video_fit"_option)) {
            frozen.fit = fit->as_string() == "crop" ? kinomtl::ltx2::ReferenceFit::crop
                                                    : kinomtl::ltx2::ReferenceFit::pad;
        }
        frozen.frames_given = get("frames"_option) != nullptr || get("duration"_option) != nullptr;
        if (const text::Value* duration = get("duration"_option)) {
            frozen.duration = duration->as_real();
        }
        frozen.fps_given = get("fps"_option) != nullptr;
    }
    if (const text::Value* v = get("frozen_audio"_option)) {
        FrozenAudioChoice& frozen = o.frozen_audio.emplace();
        frozen.path = path_of(*v);
        frozen.frames_given = get("frames"_option) != nullptr || get("duration"_option) != nullptr;
    }
    if (const text::Value* v = get("save_hdr_heic_frames"_option)) {
        o.save_hdr_heic_frames = v->as_bool();
    }
    if (const text::Value* v = get("decode_intermediates"_option)) {
        using kinomtl::ltx2::IntermediateDecode;
        const auto& mode = v->as_string();
        o.decode_intermediates = mode == "both"     ? IntermediateDecode::both
                                 : mode == "video"  ? IntermediateDecode::video
                                 : mode == "frames" ? IntermediateDecode::frames
                                                    : IntermediateDecode::off;
    }
    if (const text::Value* v = get("save_vae_frames"_option)) {
        o.save_vae_frames = v->as_bool();
    }
    if (const text::Value* v = get("save_frames"_option)) {
        o.save_frames = v->as_bool();
    }
    if (const text::Value* v = get("save_all_sidecars"_option)) {
        o.save_all_sidecars = v->as_bool();
    }

    if (const text::Value* v = get("hf_home"_option)) {
        o.model.hf_home = path_of(*v);
    }
    if (const text::Value* v = get("verbose"_option)) {
        o.verbose = v->as_bool();
    }
    if (const text::Value* v = get("quiet"_option)) {
        o.quiet = v->as_bool();
    }

    if (const text::Value* v = get("model_generation"_option)) {
        o.model.generation = v->as_string() == "2.3" ? kinomtl::ltx2::ModelGeneration::ltx23
                                                     : kinomtl::ltx2::ModelGeneration::ltx25;
    }
    if (const text::Value* v = get("video_vae"_option)) {
        o.model.video_decoder = v->as_string() == "diffusion"
                                    ? kinomtl::ltx2::VideoDecoderKind::diffusion
                                    : kinomtl::ltx2::VideoDecoderKind::conv;
    }
    const std::pair<std::string_view, std::filesystem::path kinomtl::ltx2::ModelFileRequest::*>
        paths[] = {
            {"weights_path"_option, &kinomtl::ltx2::ModelFileRequest::weights},
            {"transformer_path"_option, &kinomtl::ltx2::ModelFileRequest::transformer},
            {"text_encoder_path"_option, &kinomtl::ltx2::ModelFileRequest::text_encoder},
            {"video_vae_path"_option, &kinomtl::ltx2::ModelFileRequest::video_vae},
            {"audio_vae_path"_option, &kinomtl::ltx2::ModelFileRequest::audio_vae},
            {"spatial_upscaler_path"_option, &kinomtl::ltx2::ModelFileRequest::spatial_upscaler},
            {"duration_head_path"_option, &kinomtl::ltx2::ModelFileRequest::duration_head}};
    for (const auto& [path, member] : paths) {
        if (const text::Value* v = get(path)) {
            o.model.*member = path_of(*v);
        }
    }
    if (const text::Value* v = get("gemma_variant"_option)) {
        o.model.gemma_variant = v->as_string() == "plain" ? kinomtl::ltx2::GemmaVariant::plain
                                                          : kinomtl::ltx2::GemmaVariant::qat;
    }
    if (const text::Value* v = get("rank26"_option)) {
        const std::optional<kinomtl::ltx2::Rank26Products> products =
            kinomtl::ltx2::Rank26Products::parse(v->as_string());
        o.rank26_feed_forward = products->feed_forward;
        o.rank26_projections = products->projections;
    }
    if (const text::Value* v = get("stream_transformer"_option)) {
        o.stream_transformer = v->as_bool();
    }
    if (const text::Value* v = get("layer_tap"_option)) {
        o.layer_tap = path_of(*v);
    }
    if (const text::Value* v = get("layer_tap_rows"_option)) {
        o.layer_tap_rows = static_cast<std::int64_t>(v->as_integer());
    }

    o.save_latents = choice_of(values, "save_latents"_option);
    o.save_stage2_start = choice_of(values, "save_stage2_start"_option);
    o.save_media_conditioning = choice_of(values, "save_media_conditioning"_option);
    o.save_text_conditioning = choice_of(values, "save_text_conditioning"_option);
    if (const text::Value* v = get("dry_run"_option)) {
        o.dry_run = v->as_bool();
    }
    if (const text::Value* v = get("stop_after"_option)) {
        o.stop_after_stage1 = v->as_string() == "stage-1";
    }
    if (const text::Value* v = get("stages"_option)) {
        o.stages = static_cast<std::int64_t>(v->as_integer());
    }
    return o;
}

bool text_to_audio(const text::Value& values) {
    const text::Value* video = given(values, "generate_video"_option);
    return video != nullptr && video->is(VKind::boolean) && !video->as_bool();
}

std::optional<std::int64_t> resolved_stages(const text::Value& values) {
    if (const text::Value* stages = given(values, "stages"_option)) {
        return static_cast<std::int64_t>(stages->as_integer());
    }
    if (text_to_audio(values) || given(values, "frozen_video"_option) != nullptr) {
        return 1;
    }
    if (given(values, "hdr"_option) == nullptr ||
        given(values, "hdr_reference"_option) == nullptr) {
        return 2;
    }
    const text::Value* generation = given(values, "model_generation"_option);
    if (generation == nullptr || !generation->is(VKind::string)) {
        return std::nullopt;
    }
    return kinomtl::ltx2::default_stages(generation->as_string() == "2.3"
                                             ? kinomtl::ltx2::ModelGeneration::ltx23
                                             : kinomtl::ltx2::ModelGeneration::ltx25,
                                         true);
}

namespace {

// The layer that gave `path` its value, as messages name one: --set, when it changed what the
// layers under it give; else the highest of the command line, the configuration file, the saved
// configuration and the environment's variable that gives it.
std::string given_by(const GenerateConfiguration& c, std::string_view path) {
    const text::Value under_set =
        text::merged(text::merged(text::merged(c.environment, c.saved), c.file), c.command_line);
    const text::Value* top = value_at(c.intent, path);
    const text::Value* lower = value_at(under_set, path);
    if (top != nullptr && (lower == nullptr || !(*top == *lower))) {
        return "--set";
    }
    if (value_at(c.command_line, path) != nullptr) {
        return std::string(kCommandLine);
    }
    if (value_at(c.file, path) != nullptr) {
        return c.config_file.string();
    }
    if (value_at(c.saved, path) != nullptr) {
        return "saved configuration";
    }
    const auto variable = c.environment_variables.find(path);
    return variable != c.environment_variables.end() ? variable->second : "environment";
}

}  // namespace

GenerateOptions bind_options(const GenerateConfiguration& configuration) {
    GenerateOptions options = read_options(configuration.effective);
    // Where a frozen video's given rate came from, which a refusal of the rate names.
    if (options.frozen_video && options.frozen_video->fps_given) {
        options.frozen_video->fps_source = given_by(configuration, "fps"_option);
    }
    const auto sparse = stage_sparse_attention(*configuration.model, configuration.effective);
    options.stage1_sparse_attention = sparse[0];
    options.stage2_sparse_attention = sparse[1];
    if (configuration.restart) {
        const auto* manifest = dynamic_cast<const RestartManifest*>(configuration.restart.get());
        if (manifest == nullptr) {
            throw Error("an LTX-2 run cannot restart from a saved run another model read");
        }
        options.restart = manifest->plan();
        // What a stage-2 restart refines otherwise than the saved run, compared with the saved
        // values as the restart's locks compare them, and the noise it draws otherwise.
        if (options.restart->stage == "stage-2") {
            if (const text::Value* start = given(configuration.effective, "stage2_start"_option);
                start != nullptr && start->as_string() != "auto") {
                options.restart->stage2_start = absolute_path(expand_user(start->as_string()));
                // The saved upscaler path may no longer exist. This run never loads its weights.
                options.model.spatial_upscaler.clear();
            }
            const Model& model = *configuration.model;
            const text::Value saved = effective_values(model, configuration.saved);
            options.restart->refine_changes =
                stage2_changes(model, configuration.effective, saved, kAdainOptions);
            options.restart->noise_changes =
                stage2_noise_changes(model, configuration.effective, saved);
        }
        // A chunked restart's stage-2 exposure: auto replays the saved run's.
        if (options.chunks) {
            options.chunks->exposure = chunk_exposure(configuration.effective, &*options.restart);
        }
        // A decode restart under automatic tiling decodes with the diffusion decoder's tiles as
        // the saved run's decode recorded them, so that each tile draws the noise it drew there:
        // when it decodes the same latents with that decoder. The decode plans its own when they
        // no longer fit (DiffusionDecodeOptions::replay).
        const RestartPlan& restart = *options.restart;
        const VaeTiling& tiling = options.vae_tiling;
        const bool automatic =
            tiling.mode ? *tiling.mode == "auto" : !tiling.tile_frames && !tiling.overlap_frames;
        const std::string decoded = restart.source_stages == 1 ? "stage-1" : restart.latent_stage;
        if (restart.stage == "decode" && restart.source_diffusion_tiles && automatic &&
            options.model.video_decoder == kinomtl::ltx2::VideoDecoderKind::diffusion &&
            decoded == restart.source_decoded_latent_stage) {
            options.diffusion_decode.replay = restart.source_diffusion_tiles;
        }
    }
    return options;
}

}  // namespace kinomtl::config::ltx2
