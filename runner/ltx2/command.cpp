#include "runner/ltx2/command.hpp"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "cli/generate_arguments.hpp"
#include "cli/generate_help.hpp"
#include "cli/gpu_lock.hpp"
#include "cli/progress.hpp"
#include "config/generate_config.hpp"
#include "config/ltx2/adain.hpp"
#include "config/ltx2/adapter_records.hpp"
#include "config/ltx2/adapter_report.hpp"
#include "config/ltx2/binding.hpp"
#include "config/ltx2/coherence.hpp"
#include "config/ltx2/image_conditions.hpp"
#include "config/ltx2/known_adapters.hpp"
#include "config/ltx2/options.hpp"
#include "config/ltx2/refiner.hpp"
#include "config/ltx2/report.hpp"
#include "config/ltx2/resolved_config.hpp"
#include "config/ltx2/restart.hpp"
#include "config/ltx2/stage_adapters.hpp"
#include "config/model.hpp"
#include "config/output_paths.hpp"
#include "config/prompt_source.hpp"
#include "config/run_record.hpp"
#include "config/user_paths.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/generate.hpp"
#include "kinomtl/ltx2/hdr_recipe.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/ltx2/refiner.hpp"
#include "kinomtl/ltx2/report.hpp"
#include "kinomtl/ltx2/stations.hpp"
#include "kinomtl/staged_file.hpp"
#include "kinomtl/text/console.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/print.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/value.hpp"
#include "kinomtl/text/write.hpp"
#include "kinomtl/video_file.hpp"
#include "runner/ltx2/console.hpp"
#include "runner/ltx2/plan.hpp"
#include "runner/ltx2/request.hpp"
#include "runner/ltx2/run_log.hpp"
#include "runner/new_file.hpp"

namespace kinomtl::runner::ltx2 {

namespace {

using text::Value;

// The run's console: progress on stderr at the level its options choose.
cli::ProgressLog::Console console_level(const config::ltx2::GenerateOptions& options) {
    return options.quiet     ? cli::ProgressLog::Console::quiet
           : options.verbose ? cli::ProgressLog::Console::debug
                             : cli::ProgressLog::Console::info;
}

// The configuration's warnings, such as the keys unknown_keys = "warn" skipped, on `log`.
void show_warnings(cli::ProgressLog& log, const config::GenerateConfiguration& configuration) {
    for (const std::string& warning : configuration.warnings) {
        log.warning(warning);
    }
}

// The guide as executed. The saved configuration can also name a guide for a stage this run skips.
std::optional<kinomtl::ltx2::GenerateRequest::ReferenceVideo> selected_reference_video(
    const config::ltx2::GenerateOptions& options) {
    const bool draft = config::ltx2::uses_reference_video(options, 1);
    const bool refine = config::ltx2::uses_reference_video(options, 2);
    if (!draft && !refine) {
        return std::nullopt;
    }
    auto reference = *options.reference_video;
    reference.stage = draft && refine ? 0 : draft ? 1 : 2;
    return reference;
}

// What a run of the configuration resolves, as comments for the printed configuration: each
// stage's schedule and where it came from, and each adapter entry, as the run names it
// (entry_text), and the file it takes, a known adapter's found where it looks for it, or marked
// missing with what to download. The generation is the model files' when they are found, else the
// one named, else LTX-2.5. A refusal the run would give becomes a comment too, so that printing
// never refuses what the run accepts.
std::string resolved_comments(const config::GenerateConfiguration& configuration,
                              config::ltx2::GenerateOptions options) {
    std::string out =
        "\n# Resolved for a run of this configuration; these comments are not inputs.\n";
    std::optional<kinomtl::ltx2::ModelFiles> files;
    try {
        files = find_model_files(options.model);
    } catch (const Error&) {
        // Not found: the generation named, else LTX-2.5, and no distilled adapter's file.
    }
    const kinomtl::ltx2::ModelGeneration generation =
        files ? files->generation
              : options.model.generation.value_or(kinomtl::ltx2::ModelGeneration::ltx25);
    try {
        config::ltx2::resolve_stages(options, generation);
        if (files && options.distilled) {
            config::ltx2::apply_distilled(options.adapters, *options.distilled, *files);
        }
        config::ltx2::add_stage_adapters(options, configuration.effective);
        std::vector<std::string> unused;
        config::ltx2::check_adapter_steps(options, unused);
        config::ltx2::resolve_adapter_files(options, files ? &*files : nullptr, unused, false);
        config::ltx2::refuse_stacked_files(options);
        if (files && (config::ltx2::denoises_stage(options, 1) ||
                      config::ltx2::denoises_stage(options, 2))) {
            // The HDR recipe can add its IC-LoRA before a restart compares the applied profile.
            (void)config::ltx2::resolve_conversion(options, *files, unused);
        }
        config::ltx2::compare_restart_adapters(options);
    } catch (const Error& error) {
        std::string refused = error.what();
        for (std::size_t at = refused.find('\n'); at != std::string::npos;
             at = refused.find('\n', at + 3)) {
            refused.replace(at, 1, "\n# ");
        }
        return out + "# A run of this configuration is refused: " + refused + "\n";
    }
    const std::vector<float> stage1 = config::ltx2::stage_schedule(options, 1);
    const std::vector<float> stage2 = config::ltx2::stage_schedule(options, 2);
    const auto schedule = [&](int stage, std::span<const float> levels) {
        std::string spelled;
        for (const float level : levels) {
            spelled += (spelled.empty() ? "" : ", ") + text::shortest(level);
        }
        const std::string& source =
            stage == 1 ? options.stage1_sigma_source : options.stage2_sigma_source;
        return std::format("# stage {}: {} step{}, {} ({})\n", stage, levels.size() - 1,
                           levels.size() == 2 ? "" : "s", spelled, source);
    };
    out += schedule(1, stage1);
    // Temporal coherence in each stage the configuration runs, when either stage takes it.
    const bool coherent = options.generate_video && (options.coherence.stage1.strength > 0.0 ||
                                                     options.coherence.stage2.strength > 0.0);
    const auto coherence = [&](int stage, std::span<const float> levels) {
        return std::format("# {} coherence: {}\n", stage == 1 ? "draft" : "refine",
                           config::ltx2::coherence_stage_text(options.coherence, stage, levels));
    };
    if (coherent) {
        out += coherence(1, stage1);
    }
    if (options.stages.value_or(2) == 2) {
        out += schedule(2, stage2);
        if (coherent) {
            out += coherence(2, stage2);
        }
        // Stage 2's AdaIN, whose factor auto picks once the upscaled latent exists.
        if (options.restart && !options.restart->stage2_start.empty()) {
            out += "# stage 2 start: " + options.restart->stage2_start.string() + "\n";
        } else if (options.generate_video) {
            out += "# adain: " +
                   config::ltx2::adain_text(config::ltx2::adain_request(options, generation)) +
                   "\n";
        }
    }
    if (const auto reference = selected_reference_video(options)) {
        out += "# SDR reference video: " + reference_video_text(*reference) + "\n";
    }
    const std::span<const float> draft = config::ltx2::denoises_stage(options, 1)
                                             ? std::span<const float>(stage1)
                                             : std::span<const float>();
    const std::span<const float> refine = config::ltx2::denoises_stage(options, 2)
                                              ? std::span<const float>(stage2)
                                              : std::span<const float>();
    for (std::size_t i = 0; i < options.adapters.size(); ++i) {
        const kinomtl::ltx2::AdapterSelection& entry = options.adapters[i];
        std::string file = entry.path.string();
        for (const config::ltx2::AdapterOrigin& origin : options.origins) {
            if (origin.index != i) {
                continue;
            }
            if (origin.unused) {
                file = "not looked for, since no stage this run denoises takes it";
            } else if (file.empty() && !origin.keyword.empty()) {
                file = "missing: " + config::ltx2::known_download_hint(
                                         *config::ltx2::known_choice(origin.keyword));
            }
        }
        if (file.empty() && options.distilled && options.distilled->index == i) {
            file = "found with the model files";
        }
        const std::string strengths = config::ltx2::adapter_schedule_text(entry, draft, refine);
        if (!strengths.empty()) {
            file += " (" + strengths + ")";
        }
        out += std::format("# {}: {}\n", config::ltx2::entry_text(options, i), file);
    }
    return out;
}

// The configuration saved to a new file, then printed, its warnings first, and with what a run of
// it resolves; nothing runs.
int configuration_output(const config::GenerateConfiguration& configuration,
                         const config::ltx2::GenerateOptions& options, Leftovers* leftovers) {
    const std::string text = configuration_text(configuration);
    cli::ProgressLog log(
        stderr, {},
        options.quiet ? cli::ProgressLog::Console::quiet : cli::ProgressLog::Console::info);
    show_warnings(log, configuration);
    if (const auto& destination = configuration.save_config) {
        if (!write_new_file("config save", *destination, text, leftovers)) {
            return 2;
        }
        log.info("Saved ltx2 configuration to " + destination->string());
    }
    if (configuration.print_config) {
        std::string printed = text;
        while (!printed.empty() && printed.back() == '\n') {
            printed.pop_back();
        }
        printed += "\n" + resolved_comments(configuration, options);
        while (!printed.empty() && printed.back() == '\n') {
            printed.pop_back();
        }
        kinomtl::text::print(stdout, "{}", (printed + "\n").c_str());
    }
    return 0;
}

// An automatic duration runs LTX-2.5's duration head, which LTX-2.3 lacks.
void check_duration_generation(const config::ltx2::GenerateOptions& options,
                               const kinomtl::ltx2::ModelFiles& files) {
    if (options.auto_duration && files.generation == kinomtl::ltx2::ModelGeneration::ltx23) {
        throw config::ConfigError(
            "auto_duration runs LTX-2.5's duration head, and LTX-2.3 has none; give frames or "
            "duration");
    }
}

// The conv decoder's custom temporal tiles over the latents the run decodes, refused here once the
// run's frames are known, before it denoises, where the decoder would refuse them only after the
// denoising: a run that decodes its video with the conv decoder. A frozen video file's run decodes
// no frame, and text to audio has none.
void check_decode_tiles(const config::ltx2::GenerateOptions& options) {
    if (!options.generate_video || options.frozen_video ||
        options.model.video_decoder != kinomtl::ltx2::VideoDecoderKind::conv) {
        return;
    }
    kinomtl::ltx2::VideoDecodeOptions tiles;
    options.vae_tiling.apply(tiles);
    kinomtl::ltx2::check_conv_decode_tiles(options.frames, options.chunks, tiles);
}

// The prompt the refiner's recipe encodes again: the run's own, empty for an unconditional run;
// at a restart the saved run's; else the prompt its text station records; none without one.
std::optional<std::string> refiner_prompt(const config::ltx2::GenerateOptions& options,
                                          const std::optional<std::string>& encoded) {
    if (options.prompt.unconditional) {
        return std::string();
    }
    if (encoded) {
        return encoded;
    }
    if (options.restart && options.prompt.given()) {
        return config::resolve_prompt(options.prompt);
    }
    if (!options.text_conditioning.empty()) {
        const auto metadata =
            kinomtl::ltx2::station_metadata(config::expand_user(options.text_conditioning));
        if (const auto prompt = metadata.find("prompt"); prompt != metadata.end()) {
            return prompt->second;
        }
    }
    return std::nullopt;
}

// The refiner's files, for a run that runs the refiner's stage (config::ltx2::refiner_runs), once
// the adapters have their files: its transformer and, when its text is the recipe's encoding, the
// recipe's text files and, with `prompt`, the prompt to encode, refused when there is none; and
// the warnings of a run off its recipe, added to `warnings`. Any other run looks nothing up.
void admit_refiner(const config::ltx2::GenerateOptions& options,
                   const kinomtl::ltx2::ModelFiles& files,
                   const std::optional<std::string>& encoded, bool prompt,
                   RefinerAdmitted& admitted, std::vector<std::string>& warnings) {
    if (!config::ltx2::refiner_runs(options)) {
        return;
    }
    admitted.files = kinomtl::ltx2::find_refiner(options.refiner.kind, options.refiner.path,
                                                 options.model.hf_home);
    const kinomtl::ltx2::ModelGeneration generation = admitted.files->generation;
    if (config::ltx2::refiner_text_source(options, files.generation) ==
        config::ltx2::RefinerTextSource::encoded) {
        if (prompt) {
            admitted.prompt = refiner_prompt(options, encoded);
            if (!admitted.prompt) {
                throw config::ConfigError(
                    std::string("the refiner's recipe encodes the run's prompt with ") +
                    (generation == kinomtl::ltx2::ModelGeneration::ltx23 ? "Gemma 3" : "Gemma 4") +
                    ", and this run has none: its text station records no prompt; take the run's "
                    "own text with --refiner-text run, or a text station with "
                    "--refiner-text-conditioning");
            }
        }
        admitted.text = kinomtl::ltx2::find_refiner_text(generation, options.model.gemma_variant,
                                                         options.model.hf_home);
    }
    for (std::string& warning : config::ltx2::refiner_warnings(options, files, *admitted.files)) {
        warnings.push_back(std::move(warning));
    }
}

// The resource-only operation: the model files a run would take, nothing run, after the
// configuration's warnings; its configuration has refused one that also asks for a prompt, a text
// station or a restart. An HDR conversion's recipe resolves as the run's does, refused where the
// run's would be; it takes the IC-LoRA's scene embedding as its text, without the text encoder.
void show_resources_only(const config::GenerateConfiguration& configuration,
                         config::ltx2::GenerateOptions options) {
    const kinomtl::ltx2::ModelFiles files = find_model_files(options.model);
    check_duration_generation(options, files);
    config::ltx2::resolve_stages(options, files.generation);
    // The distilled entry before the stage adapters join after it, so that a refusal names each
    // entry by its place in the configuration.
    if (options.distilled) {
        config::ltx2::apply_distilled(options.adapters, *options.distilled, files);
    }
    config::ltx2::add_stage_adapters(options, configuration.effective);
    std::vector<std::string> warnings;
    if (std::optional<std::string> unread = unread_connectors_warning(files)) {
        warnings.push_back(*std::move(unread));
    }
    // Each adapter's timing against the resolved schedules.
    config::ltx2::check_adapter_steps(options, warnings);
    // The known adapters' files, with any missing ones marked in the preview.
    config::ltx2::resolve_adapter_files(options, &files, warnings, false);
    config::ltx2::refuse_stacked_files(options);
    for (const int stage : {1, 2}) {
        if (!config::ltx2::uses_reference_video(options, stage)) {
            continue;
        }
        const std::vector<float> sigmas = config::ltx2::stage_schedule(options, stage);
        for (const auto& adapter :
             kinomtl::ltx2::adapter_profile_for_stage(options.adapters, stage, sigmas)) {
            if (file_at(adapter.path)) {
                kinomtl::ltx2::check_reference_video_adapter(adapter.path, stage);
            }
        }
    }
    if (std::optional<std::string> hdr = config::ltx2::hdr_stage_adapters_warning(options)) {
        warnings.push_back(*std::move(hdr));
    }
    const std::optional<kinomtl::ltx2::HdrConversion> conversion =
        config::ltx2::resolve_conversion(options, files, warnings);
    RefinerAdmitted refiner;
    admit_refiner(options, files, std::nullopt, false, refiner, warnings);
    if (std::optional<std::string> audio = config::ltx2::refiner_audio_warning(options)) {
        warnings.push_back(*std::move(audio));
    }
    for (std::string& warning : config::ltx2::adain_warnings(options, files.generation)) {
        warnings.push_back(std::move(warning));
    }
    cli::ProgressLog log(stderr, {}, console_level(options));
    show_warnings(log, configuration);
    for (const std::string& warning : warnings) {
        log.warning(warning);
    }
    if (const auto reference = selected_reference_video(options)) {
        std::string guide = reference_video_text(*reference);
        if (!file_at(reference->path)) {
            guide += " (file missing)";
        }
        const std::pair<std::string, std::string> fields[] = {{"SDR reference video", guide}};
        log.section("Conditioning", fields);
    }
    const bool scene_text = conversion && !conversion->scene_embedding.empty();
    show_resources(log, options, files, !scene_text, options.generate_audio,
                   conversion ? &*conversion : nullptr, refiner.files ? &*refiner.files : nullptr,
                   refiner.text ? &*refiner.text : nullptr);
}

// A restart: the sidecars its stage cannot write refused when asked for, then a stage-2 restart's
// text station required. Its prompt is the saved run's, recorded and not encoded again: a decode
// restart reads no text, a stage-2 restart the saved run's text station or --text-conditioning.
// Then the image conditions' frames, each conditioned once, and their files, admitted before it
// starts; a decode restart encodes none. An automatic duration's frames, and so its images', are
// the duration head's, resolved once it has predicted them. Admit the SDR guide only for a stage
// that denoises with it. An HDR conversion needs no text: its recipe takes the scene embedding
// beside its adapter (config::ltx2::resolve_conversion).
Admitted admit(const config::ltx2::GenerateOptions& options) {
    Admitted admitted;
    const std::optional<config::ltx2::RestartPlan>& restart = options.restart;
    admitted.decode_restart = restart && restart->stage == "decode";
    admitted.stage2_restart = restart && restart->stage == "stage-2";
    admitted.audio_restart = restart && restart->stage == "audio";
    admitted.video_restart = restart && restart->stage == "video";
    if (admitted.decode_restart) {
        for (const auto& [choice, field] :
             {std::pair{&options.save_text_conditioning, "save_text_conditioning"},
              {&options.save_media_conditioning, "save_media_conditioning"}}) {
            if (choice->value == true) {
                throw config::ConfigError(std::string(field) +
                                          " is not produced by a decode restart");
            }
        }
    }
    const bool conversion = options.hdr && options.hdr_reference;
    if (admitted.stage2_restart && options.text_conditioning.empty() && !conversion) {
        throw config::ConfigError(
            "restart: stage-2 requires the parent text_conditioning output or "
            "--text-conditioning");
    }
    // A run encodes its prompt, as an audio or a video restart encodes the saved run's or the one
    // given.
    if (!restart || admitted.audio_restart || admitted.video_restart) {
        if (!options.text_conditioning.empty()) {
            if (options.prompt.text || !options.prompt.file.empty()) {
                throw Error(
                    "the prompt tensors come from --text-conditioning or a prompt, not both");
            }
        } else if (options.prompt.given()) {
            admitted.prompt = config::resolve_prompt(options.prompt);
        } else if (!options.hdr_reference) {
            throw config::ConfigError("prompt or text_conditioning is required");
        }
    }
    if (!admitted.decode_restart) {
        if (!options.auto_duration) {
            admitted.image_frames = resolve_frame_positions(options.images, options.frames);
        }
        for (const config::ltx2::ImageCondition& image : options.images) {
            if (!std::filesystem::is_regular_file(image.path)) {
                throw Error("image does not exist: " + image.path.string());
            }
        }
        if (options.hdr_reference &&
            !std::filesystem::is_regular_file(options.hdr_reference->path)) {
            throw Error("HDR reference video does not exist: " +
                        options.hdr_reference->path.string());
        }
    }
    if (const auto reference = selected_reference_video(options);
        reference && !file_at(reference->path)) {
        throw Error("SDR reference video does not exist: " + text::shown(reference->path.string()));
    }
    admitted.media_sidecars = !admitted.decode_restart && media_conditioning_selected(options);
    return admitted;
}

// That `files` hold those this run needs, its stages resolved.
void require_files(const config::ltx2::GenerateOptions& options, const Admitted& admitted,
                   const kinomtl::ltx2::ModelFiles& files) {
    const auto need = [&](const std::filesystem::path& file, const std::string& what,
                          std::string_view flag) {
        if (file.empty()) {
            throw Error("LTX-" + std::string(generation_name(files.generation)) + "'s " + what +
                        " was not found; " +
                        missing_file_hint(files.generation, flag, options.model.gemma_variant,
                                          options.model.video_decoder));
        }
    };
    need(files.transformer, "transformer", "--transformer-path");
    // Text to audio decodes no video.
    if (options.generate_video) {
        need(files.video_vae,
             std::string(video_decoder_name(options.model.video_decoder)) + " video VAE",
             "--video-vae-path");
    }
    // A decode restart reads no upscaler, and a draft or one stage ends before it.
    if (config::ltx2::upscales_stage2(options)) {
        need(files.spatial_upscaler, "spatial x2 upscaler", "--spatial-upscaler-path");
    }
    if (options.generate_audio) {
        need(files.audio_vae, "audio VAE", "--audio-vae-path");
    }
    if (options.auto_duration) {
        need(files.duration_head, "duration head", "--duration-head-path");
    }
    if (admitted.prompt && files.connectors.empty()) {
        throw Error("LTX-" + std::string(generation_name(files.generation)) +
                    "'s text connectors were not found: " +
                    kinomtl::ltx2::connectors_hint(files.generation));
    }
    if (admitted.prompt) {
        need(files.text_encoder,
             files.generation == kinomtl::ltx2::ModelGeneration::ltx23 ? "Gemma 3 text encoder"
                                                                       : "text encoder",
             "--text-encoder-path");
    }
}

}  // namespace

kinomtl::ltx2::GenerateRequest request_for(const config::ltx2::GenerateOptions& options,
                                           const kinomtl::ltx2::ModelFiles& files,
                                           const Admitted& admitted, Leftovers* leftovers) {
    const std::optional<config::ltx2::RestartPlan>& restart = options.restart;
    const std::optional<std::string>& prompt = admitted.prompt;
    kinomtl::ltx2::GenerateRequest request;
    request.leftovers = leftovers;
    request.video_decoder = options.model.video_decoder;
    options.vae_tiling.apply(request.decode_options);
    request.diffusion_decode = options.diffusion_decode;
    request.transformer = files.transformer;
    // The transformer file's own connectors are the request's default.
    if (files.connectors != files.transformer) {
        request.connectors = files.connectors;
    }
    request.video_vae = files.video_vae;
    request.audio_vae = files.audio_vae;
    if (config::ltx2::upscales_stage2(options)) {
        request.spatial_upscaler = files.spatial_upscaler;
    }
    if (!options.text_conditioning.empty() && !admitted.decode_restart) {
        request.text_conditioning = config::expand_user(options.text_conditioning);
    }
    if (restart) {
        request.restart = admitted.decode_restart  ? kinomtl::ltx2::GenerateRequest::Restart::decode
                          : admitted.audio_restart ? kinomtl::ltx2::GenerateRequest::Restart::audio
                          : admitted.video_restart
                              ? kinomtl::ltx2::GenerateRequest::Restart::video
                              : kinomtl::ltx2::GenerateRequest::Restart::stage2;
        request.restart_latents = restart->latents;
        request.stage2_start = restart->stage2_start;
        request.restart_latent_stage = restart->latent_stage == "stage-1" ? 1 : 2;
        request.source_generation = restart->source_model_generation;
    }
    request.prompt = prompt;
    // The prompt's encoder, which also encodes each chunk prompt a text station holds no encoding
    // of; the engine finds which, and refuses one it must encode without an encoder.
    const bool chunk_prompts = options.chunks && !options.chunks->prompts.empty();
    if (prompt || (chunk_prompts && !admitted.decode_restart)) {
        request.text_encoder = files.text_encoder;
    }
    request.unconditional = options.prompt.unconditional;
    request.prompt_weights = options.prompt_weights;
    if (options.frozen_video) {
        request.frozen_video = kinomtl::ltx2::GenerateRequest::FrozenVideo{
            .path = options.frozen_video->path, .fit = options.frozen_video->fit};
    }
    if (const auto& frozen = options.frozen_audio) {
        request.frozen_audio =
            kinomtl::ltx2::GenerateRequest::FrozenAudio{.path = frozen->path,
                                                        .samples = frozen->samples,
                                                        .sample_rate = frozen->sample_rate,
                                                        .channels = frozen->channels};
    }
    request.width = options.width;
    request.height = options.height;
    request.frames = options.frames;
    request.frame_rate = options.fps;
    request.seed = options.seed;
    request.stage1_sampler = config::ltx2::stage_sampler(options, 1, files.generation);
    request.stage2_sampler = config::ltx2::stage_sampler(options, 2, files.generation);
    // Each level at FP32, as LTX's sigma tensor holds it.
    request.stage1_sigmas.assign(options.stage1_sigmas.begin(), options.stage1_sigmas.end());
    request.stage2_sigmas.assign(options.stage2_sigmas.begin(), options.stage2_sigmas.end());
    request.rank26_feed_forward = options.rank26_feed_forward;
    request.rank26_projections = options.rank26_projections;
    request.stream_transformer = options.stream_transformer;
    request.layer_tap = options.layer_tap;
    request.layer_tap_rows = options.layer_tap_rows;
    request.stage1_sparse_attention = options.stage1_sparse_attention;
    request.stage2_sparse_attention = options.stage2_sparse_attention;
    // The refiner's stage, its text the run's own unless a station is named.
    if (admitted.refiner.files) {
        request.refiner =
            kinomtl::ltx2::RefinerStage{.transformer = admitted.refiner.files->transformer,
                                        .text_conditioning = options.refiner.text_conditioning};
        if (admitted.refiner.text) {
            request.refiner->prompt = admitted.refiner.prompt;
            request.refiner->text_encoder = admitted.refiner.text->text_encoder;
            request.refiner->text_connectors = admitted.refiner.text->text_connectors;
        }
    }
    // Stage 2's restyle and audio, for a run that runs stage 2.
    if (config::ltx2::upscales_stage2(options)) {
        request.adain = config::ltx2::adain_request(options, files.generation);
    }
    if (config::ltx2::stage2_runs(options)) {
        request.refiner_audio = config::ltx2::refiner_audio(options);
    }
    // Temporal coherence in the stages the run denoises, which the engine resolves over their
    // schedules.
    request.coherence = options.coherence;
    request.adapters = options.adapters;
    request.check_adapter_weights = options.check_adapter_weights;
    request.generate_audio = options.generate_audio;
    request.generate_video = options.generate_video;
    request.onset = options.onset;
    for (std::size_t i = 0; i < admitted.image_frames.size(); ++i) {
        const config::ltx2::ImageCondition& image = options.images[i];
        request.images.push_back({.path = image.path,
                                  .frame = admitted.image_frames[i],
                                  .stage1_strength = image.strength_for_stage(1),
                                  .stage2_strength = image.strength_for_stage(2),
                                  .each_chunk = image.each_chunk,
                                  .attention_bias = image.attention_bias,
                                  .last = image.each_chunk && config::ltx2::frame_position_key(
                                                                  image.frame_index) == "last"});
    }
    request.anchor_first_frame = options.first_frame_mode == config::ltx2::FirstFrameMode::anchor;
    request.hdr = options.hdr;
    if (options.hdr_reference) {
        request.hdr_reference = kinomtl::ltx2::GenerateRequest::HdrReference{
            .path = options.hdr_reference->path,
            .strength = options.hdr_reference->strength,
            .fit = options.hdr_reference->fit,
            .adapter =
                admitted.conversion ? admitted.conversion->adapter_path : std::filesystem::path()};
    }
    request.generated_keyframes = options.generated_keyframes;
    request.chunks = options.chunks;
    request.reference_video = selected_reference_video(options);
    request.mark_first_frame = options.mark_first_frame;
    request.noise_backend = options.noise_backend;
    request.encode_quality = options.encode_quality;
    request.stop_after_stage1 = options.stop_after_stage1;
    request.stages = static_cast<int>(*options.stages);
    return request;
}

namespace {

// The outputs, named and reserved, a restart's never its source video.
config::ReservedOutput reserve(const config::ltx2::GenerateOptions& options,
                               const kinomtl::ltx2::ModelFiles& files, Leftovers* leftovers) {
    const std::optional<config::ltx2::RestartPlan>& restart = options.restart;
    if (restart && restart->source_video && !options.output.empty() &&
        config::resolve_path(config::expand_user(options.output)) ==
            config::resolve_path(config::expand_user(*restart->source_video))) {
        throw config::ConfigError("output must not overwrite the restart source video");
    }
    return config::reserve_output(
        {options.output, output_directory(options), options.output_prefix,
         options.generate_video
             ? config::ltx2::default_output_prefix(files.generation, options.width, options.height,
                                                   options.frames, options.seed)
             : config::ltx2::default_audio_prefix(files.generation, options.frames, options.seed),
         options.output_suffix, options.save_vae_frames, options.save_frames,
         options.hdr.has_value(), options.hdr.has_value() && options.save_hdr_heic_frames,
         !options.generate_video,
         config::ltx2::stage2_runs(options) &&
             options.decode_intermediates != kinomtl::ltx2::IntermediateDecode::off},
        std::time(nullptr), leftovers);
}

// The run's media: its MP4, or a text-to-audio run's M4A.
const std::filesystem::path& media_of(const config::ltx2::GenerateOptions& options,
                                      const config::OutputBundle& bundle) {
    return options.generate_video ? bundle.video : bundle.audio;
}

}  // namespace

void select_sidecars(kinomtl::ltx2::GenerateRequest& request,
                     const config::ltx2::GenerateOptions& options,
                     const config::OutputBundle& bundle, const Admitted& admitted) {
    const bool all = options.save_all_sidecars;
    // A text-to-audio run writes its audio into an M4A in place of the MP4.
    if (options.generate_video) {
        request.video = bundle.video;
    } else {
        request.m4a = bundle.audio;
    }
    if (config::ltx2::stage2_runs(options) &&
        options.decode_intermediates != kinomtl::ltx2::IntermediateDecode::off) {
        request.decode_intermediates = options.decode_intermediates;
        request.intermediates = bundle.intermediates;
    }
    if (options.save_stage2_start.selected(all) && config::ltx2::stage2_runs(options)) {
        request.stage2_start_output = bundle.stage2_start;
        if (request.stage2_start.empty()) {
            request.stage2_upscaled_output = bundle.stage2_upscaled;
        }
    }
    if (options.save_latents.selected(all)) {
        if (request.stages == 1) {
            // One stage's latents are the final latents, and a decode restart of them writes
            // them again as such.
            request.final_latents = bundle.final_latents;
        } else {
            if (!admitted.decode_restart || request.restart_latent_stage == 1) {
                request.stage1_latents = bundle.stage1_latents;
            }
            // A draft writes no final latents: it runs no stage 2.
            if ((!admitted.decode_restart || request.restart_latent_stage == 2) &&
                !request.stop_after_stage1) {
                request.final_latents = bundle.final_latents;
            }
        }
    }
    if ((admitted.prompt || admitted.stage2_restart) &&
        options.save_text_conditioning.selected(all)) {
        request.text_conditioning_output = bundle.text_conditioning;
    }
    if (options.generate_audio && options.save_audio_sidecar.selected(all)) {
        request.wav = bundle.audio_waveform;
    }
    if (options.save_vae_frames) {
        request.vae_frames = bundle.vae_frames;
    }
    // An HDR run writes its frames as EXRs beside its MP4, and as HEIC stills on request.
    if (request.hdr && !request.video.empty()) {
        request.exr_frames = bundle.exr_frames;
        if (options.save_hdr_heic_frames) {
            request.heic_frames = bundle.heic_frames;
        }
    }
    if (options.save_frames) {
        request.frames_out = bundle.frames;
    }
    if (admitted.media_sidecars) {
        const bool images_or_hdr = !request.images.empty() || request.hdr_reference.has_value();
        const auto encodes_media = [&](int stage) {
            return config::ltx2::uses_reference_video(options, stage) ||
                   (images_or_hdr && config::ltx2::denoises_stage(options, stage));
        };
        if (encodes_media(1)) {
            request.stage1_conditioning = bundle.stage1_conditioning;
        }
        if (encodes_media(2)) {
            request.stage2_conditioning = bundle.stage2_conditioning;
        }
    }
}

namespace {

// The effective configuration, written at the start of the run, complete or not at all and never
// over a file that exists; a failure is a warning, and the run goes on.
void write_effective_config(const config::GenerateConfiguration& configuration,
                            const config::ltx2::GenerateOptions& options,
                            const config::OutputBundle& bundle,
                            kinomtl::ltx2::ModelGeneration generation, cli::ProgressLog& log,
                            std::vector<config::SidecarFailure>& sidecar_errors,
                            Leftovers* leftovers) {
    try {
        StagedFile staged(bundle.effective_config, leftovers);
        std::ofstream out(staged.temporary(), std::ios::binary);
        out << config::ltx2::effective_config(configuration, options, media_of(options, bundle),
                                              generation);
        out.close();
        if (!out) {
            throw Error("cannot write " + staged.temporary().string());
        }
        staged.publish();
    } catch (const std::exception& error) {
        sidecar_errors.push_back(
            {"effective_config", bundle.effective_config, config::failure_text(error)});
        log.warning("Could not write effective config " + bundle.effective_config.string() + ": " +
                    error.what());
    }
}

// What every seed's run takes from the invocation: its command line and configuration, its model
// files and admission, and the GPU lock taken for all of them.
struct Invocation {
    std::span<const std::string_view> arguments;
    const config::GenerateConfiguration& configuration;
    const kinomtl::ltx2::ModelFiles& files;
    const Admitted& admitted;
    const std::filesystem::path& lock_path;
    const std::optional<cli::GpuLock>& gpu_lock;
    Leftovers* leftovers;
    // An automatic duration's prediction, made before the first seed's run; null otherwise.
    const kinomtl::ltx2::DurationReport* duration;
    // The warnings of what the run resolved, an HDR conversion's recipe's.
    std::span<const std::string> warnings;
    // A stage-2 restart's restart block (restart_record) and the warnings it gave, made before the
    // run's AdaIN, whose measured offset rests on the saved inputs it reads; unset for any other
    // run, whose seed's run makes its own.
    const std::optional<text::Value>& restart_block;
    std::span<const std::string> restart_block_warnings;
};

// One seed's run into its reserved outputs: its plan and records, then the generation, with what
// `shared` holds for the seeds after the first. `place` names the seed among several, as "Seed 2
// of 3: 43", or is empty; the GPU lock's warnings show in the first run.
void run_seed(const Invocation& invocation, const config::ltx2::GenerateOptions& options,
              const config::ReservedOutput& output, kinomtl::ltx2::SharedConditioning* shared,
              const std::string& place, bool first, std::chrono::steady_clock::time_point started) {
    const config::GenerateConfiguration& configuration = invocation.configuration;
    const kinomtl::ltx2::ModelFiles& files = invocation.files;
    Leftovers* const leftovers = invocation.leftovers;
    kinomtl::ltx2::GenerateRequest request =
        request_for(options, files, invocation.admitted, leftovers);
    request.shared = shared;
    const config::OutputBundle& bundle = output.bundle;
    select_sidecars(request, options, bundle, invocation.admitted);
    // The configuration's warnings; a restart's run log records the saved run and a receipt of each
    // station it reads, with warnings where they differ from what the saved run recorded.
    std::vector<std::string> restart_warnings = configuration.warnings;
    restart_warnings.insert(restart_warnings.end(), invocation.warnings.begin(),
                            invocation.warnings.end());
    std::optional<text::Value> restart_block = invocation.restart_block;
    restart_warnings.insert(restart_warnings.end(), invocation.restart_block_warnings.begin(),
                            invocation.restart_block_warnings.end());
    if (options.restart) {
        if (!restart_block) {
            restart_block = config::ltx2::restart_record(
                *options.restart, request.text_conditioning, options.seed, restart_warnings);
        }
        if (options.distilled) {
            if (const std::optional<std::string> changed = config::ltx2::distilled_adapter_change(
                    *options.restart, options.adapters[options.distilled->index].path)) {
                restart_warnings.push_back(*changed);
            }
        }
        for (std::string& changed :
             config::ltx2::known_adapter_changes(*options.restart, options)) {
            restart_warnings.push_back(std::move(changed));
        }
    }
    const bool all = options.save_all_sidecars;
    const Sidecars sidecars{options.save_run_log.selected(all),
                            options.save_console_log.selected(all),
                            options.save_effective_config.selected(all)};
    const Named planned = planned_outputs(request, bundle, sidecars);

    cli::ProgressLog log(stderr, {}, console_level(options));
    if (sidecars.console_log) {
        std::vector<std::string> command = {"kinomtl"};
        for (const std::string_view argument : invocation.arguments) {
            command.emplace_back(argument);
        }
        log.open_file(bundle.console_log, command);
    }
    if (!place.empty()) {
        log.info(place);
    }
    const std::optional<cli::GpuLock>& gpu_lock = invocation.gpu_lock;
    if (first && gpu_lock && gpu_lock->holder() && !gpu_lock->holder()->started_us) {
        log.warning(cli::lock_held_warning(invocation.lock_path, *gpu_lock->holder()));
    }
    if (first && gpu_lock && gpu_lock->replaced()) {
        log.warning(cli::lock_replaced_warning(invocation.lock_path, *gpu_lock->replaced()));
    }
    for (const std::string& warning : restart_warnings) {
        log.warning(warning);
    }
    const kinomtl::ltx2::HdrConversion* const conversion =
        invocation.admitted.conversion ? &*invocation.admitted.conversion : nullptr;
    show_plan(log, options, request, files, planned, invocation.duration, conversion,
              invocation.admitted.refiner.files ? &*invocation.admitted.refiner.files : nullptr,
              invocation.admitted.refiner.text ? &*invocation.admitted.refiner.text : nullptr);
    std::vector<config::SidecarFailure> sidecar_errors;
    const text::Value resolved = config::ltx2::effective_record(
        configuration, options, media_of(options, bundle), files.generation);
    if (sidecars.effective_config) {
        write_effective_config(configuration, options, bundle, files.generation, log,
                               sidecar_errors, leftovers);
    }

    config::RunTimings timings;
    RunLog run_log(log, timings, request, bundle, planned, sidecar_errors);
    // The run's events: each a step of the run log's timings, and the console's line when it
    // prints one.
    request.events = [&log, &timings, &run_log](const kinomtl::ltx2::GenerateEvent& event) {
        switch (event.kind) {
            case kinomtl::ltx2::GenerateEvent::Kind::started:
                timings.start(event.name, event.total, event.unit);
                break;
            case kinomtl::ltx2::GenerateEvent::Kind::advanced:
                timings.advance(event.name, event.units);
                break;
            case kinomtl::ltx2::GenerateEvent::Kind::step:
                timings.advance(event.name, 1.0);
                break;
            case kinomtl::ltx2::GenerateEvent::Kind::ended:
                timings.end(event.name);
                break;
            case kinomtl::ltx2::GenerateEvent::Kind::adapter:
                if (event.adapter) {
                    run_log.record_adapter(*event.adapter);
                    for (const auto& warning : event.adapter->warnings) {
                        log.warning("Adapter " + text::display_bytes(event.adapter->path.string()) +
                                    ": " + warning);
                    }
                }
                break;
            case kinomtl::ltx2::GenerateEvent::Kind::warning:
                log.warning(event.message);
                break;
        }
        if (const std::optional<std::string> line = console_line(event)) {
            log.info(*line);
        }
    };
    if (sidecars.run_log) {
        text::Value start = started_values(
            invocation.arguments, config::ltx2::run_configuration(configuration, resolved, options),
            resolved, planned, restart_block);
        // The duration head's prediction, which chose the frames.
        if (invocation.duration != nullptr) {
            start.set("duration_head", config::ltx2::duration_report(*invocation.duration));
        }
        // The distilled adapter this run found, which a restart finds again and compares.
        if (options.distilled) {
            start.set("distilled_adapter",
                      config::ltx2::marked_entry_report(options.adapters[options.distilled->index],
                                                        options.distilled->index));
        }
        // Stage 2's AdaIN as it resolved: its options, auto's target and the calibration.
        if (config::ltx2::upscales_stage2(options)) {
            start.set("adain", config::ltx2::adain_record(options, request.adain));
        }
        // Temporal coherence as it resolved, with each denoised stage's taus by step.
        if (options.generate_video &&
            (options.coherence.stage1.strength > 0.0 || options.coherence.stage2.strength > 0.0)) {
            start.set("coherence", config::ltx2::coherence_record(options));
        }
        // The refiner this run found, and the warnings it raised before it started.
        if (invocation.admitted.refiner.files) {
            start.set("refiner",
                      config::ltx2::refiner_report(
                          options, *invocation.admitted.refiner.files, files.generation,
                          invocation.admitted.refiner.text ? &*invocation.admitted.refiner.text
                                                           : nullptr));
        }
        text::Value raised = text::Value::make_array();
        for (const std::string& warning : restart_warnings) {
            raised.items().push_back(text::Value::from_string(warning));
        }
        start.set("warnings", std::move(raised));
        // Each entry's selection, authored timing, and strengths on the resolved schedule.
        if (!options.adapters.empty()) {
            start.set("adapter_sources", config::ltx2::adapter_sources(options));
        }
        run_log.start(std::move(start), leftovers);
    }
    timings.on_change = [&run_log] { run_log.stage_aborted(); };

    timings.checkpoint("runner_start");
    kinomtl::ltx2::GenerateReport report;
    try {
        report = run_generate(request);
    } catch (const std::exception& failure) {
        timings.on_change = nullptr;
        timings.checkpoint("failure");
        run_log.failed(failure);
        log.error(failure.what());
        throw;
    }
    timings.on_change = nullptr;
    timings.checkpoint("output_complete");
    show_outputs(log, "Outputs",
                 run_log.completed(report, resolved, files.generation, conversion,
                                   options.restart ? &*options.restart : nullptr));
    log.info("Peak footprint: " + text::format_size(report.peak_footprint));
    log.info(
        "Total runtime: " +
        text::format_elapsed(
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()));
    log.debug("Report:\n" +
              text::dump_json(report_value(report, request), text::JsonLayout::indented));
}

// An automatic duration's frames: the prompt's encoding, or its station, kept in `shared` for the
// seeds' runs, and the duration head's prediction for it. The console shows the prediction's
// phases and warnings, including where the bounds changed its result.
kinomtl::ltx2::DurationReport predicted_duration(const config::ltx2::GenerateOptions& options,
                                                 const kinomtl::ltx2::ModelFiles& files,
                                                 const Admitted& admitted,
                                                 kinomtl::ltx2::SharedConditioning& shared,
                                                 Leftovers* leftovers) {
    kinomtl::ltx2::GenerateRequest request = request_for(options, files, admitted, leftovers);
    request.shared = &shared;
    cli::ProgressLog log(stderr, {}, console_level(options));
    request.events = [&log](const kinomtl::ltx2::GenerateEvent& event) {
        if (event.kind == kinomtl::ltx2::GenerateEvent::Kind::warning) {
            log.warning(event.message);
        } else if (const std::optional<std::string> line = console_line(event)) {
            log.info(*line);
        }
    };
    const kinomtl::ltx2::DurationReport report = kinomtl::ltx2::predict_duration(
        request, {files.duration_head, options.auto_duration_min, options.auto_duration_max});
    const std::string bounds = text::toml_float(report.min_seconds) + " to " +
                               text::toml_float(report.max_seconds) + " seconds";
    if (report.clamped) {
        log.warning(
            std::format("The duration head's {:.2f} s lies outside the bounds, {}: {} "
                        "frames",
                        report.seconds, bounds, report.frames));
    }
    if (report.outside) {
        log.warning(
            std::format("The bounds, {}, hold no 8k + 1 frame count at the frame rate: "
                        "{} frames, the nearer",
                        bounds, report.frames));
    }
    return report;
}

}  // namespace

int run(std::span<const std::string_view> arguments, Leftovers* leftovers) {
    const auto started = std::chrono::steady_clock::now();
    const config::GenerateConfiguration configuration = cli::compose_generate(arguments);
    config::ltx2::GenerateOptions options = config::ltx2::bind_options(configuration);
    if (configuration.print_config || configuration.save_config) {
        return configuration_output(configuration, options, leftovers);
    }
    if (options.dry_run) {
        show_resources_only(configuration, options);
        return 0;
    }
    // A frozen audio file's frames and sound, read from the file before anything runs and before
    // the images' frames are placed in them.
    if (options.frozen_audio) {
        config::ltx2::resolve_frozen_audio(
            options, kinomtl::audio_file_info(options.frozen_audio->path,
                                              config::ltx2::frozen_audio_seconds(options)));
    }
    Admitted admitted = admit(options);
    // The decode's tiles now, or once the duration head predicts an automatic duration's frames.
    if (!options.auto_duration) {
        check_decode_tiles(options);
    }
    const kinomtl::ltx2::ModelFiles files = find_model_files(options.model);
    check_duration_generation(options, files);
    // The layout and an HDR conversion's recipe follow the generation the model files hold.
    config::ltx2::resolve_stages(options, files.generation);
    // A frozen video file's frames and rate, read from the file before anything runs.
    if (options.frozen_video) {
        config::ltx2::resolve_frozen_video(options,
                                           kinomtl::video_file_info(options.frozen_video->path));
    }
    require_files(options, admitted, files);
    // The distilled entry before the stage adapters join after it, so that a refusal names each
    // entry by its place in the configuration.
    if (options.distilled) {
        config::ltx2::apply_distilled(options.adapters, *options.distilled, files);
    }
    // The adapters the draft and the refiner add to the stages the run denoises.
    config::ltx2::add_stage_adapters(options, configuration.effective);
    std::vector<std::string> warnings;
    if (std::optional<std::string> unread = unread_connectors_warning(files)) {
        warnings.push_back(*std::move(unread));
    }
    // Each adapter's timing against the resolved schedules, before anything loads.
    config::ltx2::check_adapter_steps(options, warnings);
    // The known adapters' files, each found before anything runs, and no file stacked on itself.
    config::ltx2::resolve_adapter_files(options, &files, warnings);
    config::ltx2::refuse_stacked_files(options);
    if (std::optional<std::string> hdr = config::ltx2::hdr_stage_adapters_warning(options)) {
        warnings.push_back(*std::move(hdr));
    }
    admitted.conversion = config::ltx2::resolve_conversion(options, files, warnings);
    admit_refiner(options, files, admitted.prompt, true, admitted.refiner, warnings);
    config::ltx2::compare_restart_adapters(options);
    // The model components a stage-2 restart uses, compared with the saved receipts for AdaIN's
    // measured offset, with a warning for components read from another snapshot.
    // Its restart block too, made once here, which compares the saved inputs it reads with the
    // identities the saved run's log records, for the measured offset and the run log alike.
    std::optional<text::Value> restart_block;
    std::vector<std::string> restart_block_warnings;
    if (options.restart && options.restart->stage == "stage-2") {
        const std::vector<std::pair<std::string, std::filesystem::path>> components =
            config::ltx2::stage2_components(
                options, files, admitted.refiner.files ? &*admitted.refiner.files : nullptr,
                admitted.refiner.text ? &*admitted.refiner.text : nullptr);
        options.restart->stage2_file_changes =
            config::ltx2::stage2_file_changes(*options.restart, components);
        for (std::string& moved : config::ltx2::snapshot_changes(*options.restart, components)) {
            warnings.push_back(std::move(moved));
        }
        restart_block = config::ltx2::restart_record(
            *options.restart,
            options.text_conditioning.empty() ? std::filesystem::path()
                                              : config::expand_user(options.text_conditioning),
            options.seed, restart_block_warnings);
        options.restart->station_changes =
            config::ltx2::station_changes(*options.restart, *restart_block);
    }
    if (std::optional<std::string> audio = config::ltx2::refiner_audio_warning(options)) {
        warnings.push_back(*std::move(audio));
    }
    for (std::string& warning : config::ltx2::adain_warnings(options, files.generation)) {
        warnings.push_back(std::move(warning));
    }

    // The workspace's GPU lock, held through every seed's run, unless the job that started it
    // holds it.
    const std::filesystem::path lock_path = cli::GpuLock::workspace_path();
    std::optional<cli::GpuLock> gpu_lock;
    if (!lock_path.empty()) {
        gpu_lock.emplace(
            cli::GpuLock::take(lock_path, leftovers, cli::lock_owner_lines(arguments)));
    }
    // The text conditioning, which no seed depends on: the first seed's, shared with the rest, or
    // an automatic duration's, which the duration head predicts the frames from before any seed
    // runs; then the frames the images and the keyframe slots lie among.
    kinomtl::ltx2::SharedConditioning shared;
    std::optional<kinomtl::ltx2::DurationReport> duration;
    if (options.auto_duration) {
        duration = predicted_duration(options, files, admitted, shared, leftovers);
        options.frames = duration->frames;
        check_decode_tiles(options);
        admitted.image_frames = resolve_frame_positions(options.images, options.frames);
        if (options.generated_keyframes > 0) {
            (void)kinomtl::ltx2::generated_keyframe_frames(options.frames,
                                                           options.generated_keyframes);
        }
    }
    // A run for each seed, its seed in its outputs' names when there are several.
    const std::vector<config::ltx2::GenerateOptions> runs = config::ltx2::seed_runs(options);
    // Every seed's outputs, reserved before the first seed runs, so that a name another run holds
    // stops the invocation before its GPU work.
    std::vector<config::ReservedOutput> outputs;
    outputs.reserve(runs.size());
    for (const config::ltx2::GenerateOptions& seed_options : runs) {
        outputs.push_back(reserve(seed_options, files, leftovers));
    }
    const Invocation invocation{arguments,
                                configuration,
                                files,
                                admitted,
                                lock_path,
                                gpu_lock,
                                leftovers,
                                duration ? &*duration : nullptr,
                                warnings,
                                restart_block,
                                restart_block_warnings};
    const bool several = runs.size() > 1;
    for (std::size_t i = 0; i < runs.size(); ++i) {
        const std::string place = several ? "Seed " + std::to_string(i + 1) + " of " +
                                                std::to_string(runs.size()) + ": " +
                                                std::to_string(runs[i].seed)
                                          : std::string();
        run_seed(invocation, runs[i], outputs[i], several || duration ? &shared : nullptr, place,
                 i == 0, i == 0 ? started : std::chrono::steady_clock::now());
    }
    if (several) {
        cli::ProgressLog log(stderr, {}, console_level(options));
        log.info(
            std::to_string(runs.size()) + " seeds in " +
            text::format_elapsed(
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()));
    }
    return 0;
}

void print_help(std::FILE* stream) {
    kinomtl::text::print(
        stream, "{}",
        "usage: kinomtl [--model ltx2] [options]\n"
        "\n"
        "Runs LTX's two-stage distilled recipe from a prompt (--prompt, --prompt-file or\n"
        "--prompt-unconditional) into an HEVC MP4 with an Apple Lossless track, or with\n"
        "--no-generate-video the audio alone into an M4A. The README covers the prompt's\n"
        "rules, the plan and report a run shows, and the GPU lock.\n"
        "\n");
    kinomtl::text::print(stream, "{}",
                         cli::generate_options_help(config::model_named("ltx2")).c_str());
}

}  // namespace kinomtl::runner::ltx2
