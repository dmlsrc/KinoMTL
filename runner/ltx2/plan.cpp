#include "runner/ltx2/plan.hpp"

#include <algorithm>
#include <cstdio>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <utility>

#include "config/ltx2/adain.hpp"
#include "config/ltx2/adapter_report.hpp"
#include "config/ltx2/coherence.hpp"
#include "config/ltx2/draft.hpp"
#include "config/ltx2/image_conditions.hpp"
#include "config/ltx2/known_adapters.hpp"
#include "config/ltx2/noise_levels.hpp"
#include "config/ltx2/refiner.hpp"
#include "config/ltx2/sparse_attention.hpp"
#include "config/ltx2/stage_adapters.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/frame_rate.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/prompt_weights.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/ltx2/stations.hpp"
#include "kinomtl/sampling.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::runner::ltx2 {

namespace {

using Fields = std::vector<std::pair<std::string, std::string>>;

// The run's audio in stage 2 as the plan describes it, for a run with audio.
std::string stage2_audio_text(kinomtl::ltx2::RefinerAudio audio) {
    switch (audio) {
        case kinomtl::ltx2::RefinerAudio::frozen:
            return "frozen: stage 1's audio held fixed beside the video; the soundtrack is stage "
                   "1's";
        case kinomtl::ltx2::RefinerAudio::isolated:
            return "isolated: the video alone; the soundtrack is stage 1's";
        case kinomtl::ltx2::RefinerAudio::refined:
            break;
    }
    return "refined with the video; the soundtrack is stage 2's";
}

std::string sigmas_text(std::span<const float> sigmas) {
    std::string text;
    for (const float sigma : sigmas) {
        text += (text.empty() ? "" : ", ") + std::format("{:.6g}", static_cast<double>(sigma));
    }
    return text;
}

std::string rate_text(const FrameRate& rate) {
    return rate.denominator == 1 ? std::to_string(rate.numerator)
                                 : std::format("{:.6g}", static_cast<double>(rate.numerator) /
                                                             static_cast<double>(rate.denominator));
}

// How many times the run binds its transformer in each stage it denoises, and the binds a retry of
// stage 2 by the AdaIN guard adds (kinomtl::ltx2::transformer_binds); none for a decode restart,
// which binds nothing, nor for a request the run refuses as it starts, such as a chunk layout it
// cannot lay out, which the run then names.
std::optional<std::string> binds_text(const kinomtl::ltx2::GenerateRequest& request) {
    kinomtl::ltx2::TransformerBinds binds;
    try {
        binds = kinomtl::ltx2::transformer_binds(request);
    } catch (const Error&) {
        return std::nullopt;
    }
    std::string text;
    for (const auto& [stage, count] : {std::pair{1, binds.stage1}, std::pair{2, binds.stage2}}) {
        if (count) {
            text += std::format("{}{} in stage {}", text.empty() ? "" : ", ", *count, stage);
        }
    }
    if (binds.retry > 0) {
        text += std::format(", {} more if the AdaIN guard retries stage 2", binds.retry);
    }
    return text.empty() ? std::nullopt : std::optional<std::string>(std::move(text));
}

std::string tiling_text(const kinomtl::ltx2::VideoDecodeOptions& options) {
    if (!options.tile_frames) {
        return "auto";
    }
    if (*options.tile_frames == 0) {
        return "single";
    }
    return "custom (temporal tile " + std::to_string(*options.tile_frames) + ", overlap " +
           std::to_string(options.overlap_frames) + ")";
}

std::string sampler_text(config::ltx2::StageSampler choice, std::optional<Sampler> chosen,
                         kinomtl::ltx2::ModelGeneration generation) {
    return std::string(
               config::ltx2::sampler_name(chosen.value_or(resolve_sampler(choice, generation)))) +
           (choice == config::ltx2::StageSampler::automatic ? " (auto)" : "");
}

// The steps a stage runs: its schedule's, the distilled one's for an empty one.
std::size_t stage_steps(const std::vector<double>& sigmas, std::span<const float> distilled) {
    return (sigmas.empty() ? distilled.size() : sigmas.size()) - 1;
}

// "N step" or "N steps".
std::string steps_text(std::size_t steps) {
    return std::format("{} step{}", steps, steps == 1 ? "" : "s");
}

bool added_from(const config::ltx2::GenerateOptions& options, std::string_view source) {
    return std::ranges::any_of(options.origins,
                               [source](const auto& origin) { return origin.source == source; });
}

// The draft's recipe and step count. The Adapters section shows the strengths by step.
std::string draft_text(const config::ltx2::GenerateOptions& options) {
    const config::ltx2::DraftChoice& draft = options.draft;
    std::string text =
        (draft.adapter != nullptr && added_from(options, "draft") ? draft.adapter->draft
                                                                  : std::string("distilled")) +
        ", " + steps_text(stage_steps(options.stage1_sigmas, kinomtl::ltx2::kStage1Sigmas));
    if (added_from(options, "draft_steps")) {
        text += " with " + std::string(config::ltx2::kTwoStepAdapter);
    }
    return text;
}

// The refine's recipe, step count, and starting noise for a one-step schedule.
std::string refine_text(const config::ltx2::GenerateOptions& options) {
    const config::ltx2::RefinerChoice& refiner = options.refiner;
    const bool named = refiner.adapter != nullptr && added_from(options, "refiner");
    const bool lv = added_from(options, "refiner_steps") ||
                    (named && config::ltx2::is_one_step_adapter(refiner.adapter));
    std::string text = named && !lv ? refiner.adapter->refiner
                                    : std::string(kinomtl::ltx2::refiner_name(refiner.kind));
    text += ", " + steps_text(stage_steps(options.stage2_sigmas, kinomtl::ltx2::kStage2Sigmas));
    if (lv) {
        text += " with " + std::string(config::ltx2::kOneStepAdapter);
    }
    if (refiner.noise) {
        text += " from " + config::ltx2::noise_level_text(*refiner.noise);
    }
    return text;
}

}  // namespace

std::string reference_video_text(const kinomtl::ltx2::GenerateRequest::ReferenceVideo& reference) {
    const std::string stages =
        reference.stage == 0 ? "stages 1 and 2" : std::format("stage {}", reference.stage);
    return std::format(
        "{} with strength {:g}, {} fit and {} filtering. Appends SDR video tokens in {}.",
        text::shown(reference.path.string()), reference.strength,
        reference.fit == kinomtl::ltx2::ReferenceFit::crop ? "crop" : "pad",
        kinomtl::ltx2::reference_filter_name(reference.filter), stages);
}

void show_resources(cli::ProgressLog& log, const config::ltx2::GenerateOptions& options,
                    const kinomtl::ltx2::ModelFiles& files, bool text_encoder, bool audio,
                    const kinomtl::ltx2::HdrConversion* conversion,
                    const kinomtl::ltx2::RefinerFiles* refiner,
                    const kinomtl::ltx2::RefinerTextFiles* refiner_text) {
    Fields resources{{"Model generation", std::string(generation_name(files.generation))}};
    if (!files.revision.empty()) {
        resources.emplace_back("Hugging Face main", files.revision);
    }
    if (text_encoder && !files.text_encoder_revision.empty()) {
        resources.emplace_back(
            "Gemma 3 main (" + std::string(gemma_variant_name(options.model.gemma_variant)) + ")",
            files.text_encoder_revision);
    }
    // LTX-2.3's diffusion VAE, from LTX-2.5's main snapshot.
    if (!files.video_vae_revision.empty()) {
        resources.emplace_back("LTX-2.5 main (diffusion video VAE)", files.video_vae_revision);
    }
    // Each known adapter's cached revision, once for each repository.
    std::vector<std::string> repositories;
    for (const config::ltx2::AdapterOrigin& origin : options.origins) {
        if (origin.keyword.empty() || origin.revision.empty()) {
            continue;
        }
        const std::string& repo = config::ltx2::known_choice(origin.keyword)->adapter->repo;
        if (!std::ranges::contains(repositories, repo)) {
            repositories.push_back(repo);
            resources.emplace_back(repo + " main", origin.revision);
        }
    }
    if (refiner != nullptr && !refiner->revision.empty()) {
        resources.emplace_back("SoL refiner main (" +
                                   std::string(kinomtl::ltx2::refiner_name(options.refiner.kind)) +
                                   ")",
                               refiner->revision);
    }
    // The refiner's stock text: LTX-2.3's Gemma 3 and checkpoint, or LTX-2.5's Gemma 4 and
    // transformer files, both from LTX-2.5's snapshot.
    if (refiner != nullptr && refiner_text != nullptr) {
        if (refiner->generation == kinomtl::ltx2::ModelGeneration::ltx23) {
            resources.emplace_back("Refiner text: Gemma 3 main",
                                   refiner_text->text_encoder_revision);
        }
        resources.emplace_back(
            "Refiner text: LTX-" + std::string(generation_name(refiner->generation)) + " main",
            refiner_text->text_connectors_revision);
    }
    log.section("Resources", resources);
    const auto named = [](const std::filesystem::path& path) {
        return path.empty() ? std::string("missing") : path.string();
    };
    Fields components{{"transformer", named(files.transformer)}};
    if (text_encoder) {
        components.emplace_back("text_encoder", named(files.text_encoder));
        // The text connectors, where they are not the transformer file's own.
        if (files.connectors != files.transformer) {
            components.emplace_back("connectors", named(files.connectors));
        }
    }
    // Text to audio decodes no video.
    if (options.generate_video) {
        components.emplace_back("video_vae", named(files.video_vae));
    }
    if (config::ltx2::uses_reference_video(options, 1) ||
        config::ltx2::uses_reference_video(options, 2)) {
        components.emplace_back("reference_video_encoder", "conv, " + named(files.video_vae));
    }
    if (audio) {
        components.emplace_back("audio_vae", named(files.audio_vae));
    }
    // A draft or one stage ends before the upscaler.
    if (config::ltx2::upscales_stage2(options)) {
        components.emplace_back("spatial_upscaler", named(files.spatial_upscaler));
    }
    if (!files.distilled_adapter.empty()) {
        components.emplace_back("distilled_adapter", files.distilled_adapter.string());
    }
    // The entries named by keyword or added by the draft and the refiner, a missing one marked,
    // and one no stage of the run takes, which is not looked for.
    for (const config::ltx2::AdapterOrigin& origin : options.origins) {
        const std::filesystem::path& path = options.adapters.at(origin.index).path;
        std::string shown = path.string();
        if (origin.unused) {
            shown = "not looked for: no stage this run denoises takes it";
        } else if (path.empty() && !origin.keyword.empty()) {
            shown = "missing; " +
                    config::ltx2::known_download_hint(*config::ltx2::known_choice(origin.keyword));
        }
        components.emplace_back(config::ltx2::entry_text(options, origin.index), std::move(shown));
    }
    if (conversion != nullptr && conversion->found) {
        components.emplace_back("hdr_adapter", conversion->adapter_path.string());
    }
    if (options.auto_duration) {
        components.emplace_back("duration_head", named(files.duration_head));
    }
    if (refiner != nullptr) {
        components.emplace_back("refiner_transformer", refiner->transformer.string());
    }
    if (refiner_text != nullptr) {
        components.emplace_back("refiner_text_encoder", refiner_text->text_encoder.string());
        components.emplace_back("refiner_text_connectors", refiner_text->text_connectors.string());
    }
    log.section("Components", components);
}

std::optional<std::string> unread_connectors_warning(const kinomtl::ltx2::ModelFiles& files) {
    if (files.unread_connectors.empty()) {
        return std::nullopt;
    }
    return "the Diffusers pipeline's own text connectors in " + files.unread_connectors.string() +
           " are not read; prompts are encoded with the connectors of " +
           (files.connectors.empty() ? "LTX-" + std::string(generation_name(files.generation)) +
                                           "'s stock file, which was not found"
                                     : files.connectors.string());
}

void show_plan(cli::ProgressLog& log, const config::ltx2::GenerateOptions& options,
               const kinomtl::ltx2::GenerateRequest& request,
               const kinomtl::ltx2::ModelFiles& files, const Named& planned_outputs,
               const kinomtl::ltx2::DurationReport* duration,
               const kinomtl::ltx2::HdrConversion* conversion,
               const kinomtl::ltx2::RefinerFiles* refiner,
               const kinomtl::ltx2::RefinerTextFiles* refiner_text) {
    const std::string model =
        "LTX-" + std::string(generation_name(files.generation)) +
        (options.distilled ? " dev + distilled adapter" : " Distilled") +
        (refiner != nullptr
             ? ", SoL refiner " + std::string(kinomtl::ltx2::refiner_name(options.refiner.kind)) +
                   " in stage 2"
             : "");
    // The stages the run denoises: stage 1 alone in one stage and in a draft, whose plan shows
    // nothing of stage 2.
    const int stages = request.stop_after_stage1 ? 1 : request.stages;
    const auto denoises = [&](int stage) {
        using Restart = kinomtl::ltx2::GenerateRequest::Restart;
        return stage <= stages && request.restart != Restart::decode &&
               (stage == 2 || request.restart != Restart::stage2);
    };
    Fields run{{"Model", model},
               {"Action", options.restart ? "restart" : "generate"},
               {"Resolution", std::to_string(request.width) + "x" + std::to_string(request.height)},
               {"Frames", duration == nullptr ? std::to_string(request.frames)
                                              : std::format("{}, the duration head's {:.2f} s",
                                                            request.frames, duration->seconds)},
               {"FPS", rate_text(request.frame_rate)},
               {"Seed", std::to_string(request.seed)}};
    // A draft's video is stage 1's, at half size; one stage's is stage 1's at the output size.
    // Text to audio has no video: its frames are its length.
    if (!request.generate_video) {
        run[2] = {"Text to audio", "the audio alone, in one stage, into an M4A"};
    } else if (request.stop_after_stage1) {
        run.emplace(run.begin() + 2, "Stop after",
                    "stage 1, its video at " + std::to_string(request.width / 2) + "x" +
                        std::to_string(request.height / 2));
    } else if (request.stages == 1) {
        run.emplace(run.begin() + 2, "Stages", "1, at the output size");
    }
    // The draft and the refine as the options chose them; the schedules are under Sampling.
    if (request.generate_video) {
        run.emplace_back("Draft", draft_text(options));
        if (stages == 2 || options.restart) {
            run.emplace_back("Refine", refine_text(options));
        }
    }
    log.section("Run", run);
    const char* const noise_stream =
        request.noise_backend == NoiseBackend::mlx ? kMlxBackend : kTorchMpsBackend;
    // The blocks a bind takes stay resident until the next bind, or stream through every step.
    const char* const blocks =
        request.stream_transformer ? "streamed every step" : "resident between binds";
    Fields compute{
        {"Rank-26 products", std::string(kinomtl::ltx2::Rank26Products{request.rank26_feed_forward,
                                                                       request.rank26_projections}
                                             .name())},
        {"Transformer blocks", blocks},
        {"Video VAE", std::string(video_decoder_name(request.video_decoder))},
        {"VAE tiling", tiling_text(request.decode_options)},
    };
    // Text to audio runs none of the video's products and decodes no video.
    if (!request.generate_video) {
        compute = {{"Transformer", "the audio half alone"}, {"Transformer blocks", blocks}};
    }
    // Each stage's binds of the whole transformer, after how a bind takes its blocks.
    if (std::optional<std::string> binds = binds_text(request)) {
        compute.insert(compute.begin() + 2, {"Transformer binds", *std::move(binds)});
    }
    // The diffusion decoder's own: its sharpening, and its noise, a fresh stream at the run's seed.
    if (request.generate_video &&
        request.video_decoder == kinomtl::ltx2::VideoDecoderKind::diffusion) {
        const kinomtl::ltx2::DiffusionDecodeOptions& diffusion = request.diffusion_decode;
        compute.emplace_back(
            "VAE sharpening",
            diffusion.sharpen == 0.0
                ? std::string("off")
                : std::format("{:g}, radius {:g} px", diffusion.sharpen, diffusion.sharpen_radius));
        compute.emplace_back("VAE noise", std::format("seed {}, {}", request.seed, noise_stream));
    }
    log.section("Compute", compute);
    Fields conditioning{{"Audio", request.generate_audio ? "enabled" : "disabled"}};
    if (request.generate_audio) {
        conditioning.emplace_back("Audio onset trim", request.onset.describe());
    }
    // What an HDR run's EXRs hold, and the signal it works in; text to audio has no video.
    if (request.generate_video) {
        conditioning.emplace_back(
            "HDR authoring",
            request.hdr ? std::string(kinomtl::ltx2::hdr_authoring_name(*request.hdr)) : "off");
    }
    if (request.hdr) {
        conditioning.emplace_back("HDR working signal",
                                  files.generation == kinomtl::ltx2::ModelGeneration::ltx23
                                      ? "LogC3 (ARRI EI 800), Rec.709 primaries"
                                      : "ACEScct, ACEScg primaries");
    }
    if (const auto& reference = request.hdr_reference) {
        conditioning.emplace_back(
            "HDR reference",
            std::format("{}; strength={:g}; fit={}", reference->path.string(), reference->strength,
                        reference->fit == kinomtl::ltx2::ReferenceFit::crop ? "crop" : "pad"));
    }
    if (const auto& reference = request.reference_video) {
        conditioning.emplace_back("SDR reference video", reference_video_text(*reference));
    }
    // The video a run holds as it is while it generates the audio.
    if (const auto& frozen = request.frozen_video) {
        conditioning.emplace_back(
            "Frozen video",
            std::format("{}; fit={}; its own video track in the MP4", frozen->path.string(),
                        frozen->fit == kinomtl::ltx2::ReferenceFit::crop ? "crop" : "pad"));
    } else if (request.restart == kinomtl::ltx2::GenerateRequest::Restart::audio) {
        conditioning.emplace_back("Frozen video", request.restart_latents.string() +
                                                      "; the saved run's video, its audio again");
    }
    // The audio a run holds as it is while it generates the video.
    if (const auto& frozen = request.frozen_audio) {
        conditioning.emplace_back(
            "Frozen audio", std::format("{}; {} samples at {} Hz, {}; its own sound in the MP4",
                                        frozen->path.string(), frozen->samples, frozen->sample_rate,
                                        frozen->channels == 1 ? "mono" : "stereo"));
    } else if (request.restart == kinomtl::ltx2::GenerateRequest::Restart::video) {
        conditioning.emplace_back("Frozen audio",
                                  request.restart_latents.string() +
                                      "; the saved run's audio, held in both stages, a new video");
    }
    if (conversion != nullptr) {
        conditioning.emplace_back("HDR recipe", std::string(conversion->producer) + ", adapter " +
                                                    std::to_string(conversion->adapter + 1));
        // LTX-2.5's IC-LoRA counts its positions' time at no more than the rate it was trained at.
        if (const std::optional<double> cap = conversion->conditioning_fps_cap) {
            const double fps = static_cast<double>(request.frame_rate.numerator) /
                               static_cast<double>(request.frame_rate.denominator);
            conditioning.emplace_back(
                "Position rate", std::format("{:g} fps, at most {:g}", std::min(fps, *cap), *cap));
        }
    }
    if (request.generate_video) {
        conditioning.emplace_back("First frame mode",
                                  std::string(first_frame_mode_name(options.first_frame_mode)));
    }
    if (request.generated_keyframes > 0) {
        conditioning.emplace_back("Generated keyframes",
                                  std::to_string(request.generated_keyframes));
    }
    if (request.mark_first_frame) {
        conditioning.emplace_back("First frame marker", "always");
    }
    for (std::size_t i = 0; i < request.images.size(); ++i) {
        conditioning.emplace_back(request.images.size() == 1
                                      ? std::string("Input image")
                                      : "Input image " + std::to_string(i + 1),
                                  describe_image(options.images[i], request.frames));
    }
    if (!request.text_conditioning.empty()) {
        const bool scene = conversion != nullptr && !conversion->scene_embedding.empty();
        conditioning.emplace_back(
            "Text conditioning",
            request.text_conditioning.string() +
                (scene ? std::string(" (the HDR IC-LoRA's scene embedding)") : std::string()));
    }
    log.section("Conditioning", conditioning);
    // Each entry and file, with its strengths on the same schedule the stage will denoise.
    Fields adapters;
    const std::span<const float> draft =
        denoises(1) ? kinomtl::ltx2::stage_sigmas(request, 1) : std::span<const float>();
    const std::span<const float> refine =
        denoises(2) ? kinomtl::ltx2::stage_sigmas(request, 2) : std::span<const float>();
    for (std::size_t i = 0; i < options.adapters.size(); ++i) {
        const auto& adapter = options.adapters[i];
        std::string value = adapter.path.empty() ? "not looked for" : adapter.path.string();
        const std::string strengths = config::ltx2::adapter_schedule_text(adapter, draft, refine);
        if (!strengths.empty()) {
            value += " (" + strengths + ")";
        }
        for (const auto& excluded : adapter.exclude) {
            value += ", exclude " + excluded;
        }
        if (conversion != nullptr && conversion->adapter == i) {
            value += conversion->found ? ", found with the model files" : ", the HDR IC-LoRA";
        }
        adapters.emplace_back(config::ltx2::entry_text(options, i), std::move(value));
    }
    if (!adapters.empty()) {
        log.section("Adapters", adapters);
    }
    if (const std::optional<config::ltx2::RestartPlan>& restart = options.restart) {
        log.section("Restart", Fields{{"Source run", restart->source_run.string()},
                                      {"Stage", restart->stage},
                                      {"Latent stage", restart->latent_stage},
                                      {"Latents", restart->latents.string()}});
    }
    // The prompt's text on lines of its own, to copy; a restart's, the saved run's, unless a text
    // station stands for it.
    const std::optional<std::string> shown =
        request.prompt ? request.prompt
        : options.restart && request.text_conditioning.empty()
            ? std::optional<std::string>(options.prompt.text.value_or(""))
            : std::nullopt;
    if (shown) {
        log.info("Prompt:\n" + (shown->empty() ? std::string("(empty user prompt)") : *shown));
    }
    // A chunked run's chunk prompts that its chunks take (chunk_prompts_taken, as the run reads
    // them), each on lines of its own as the prompt is: chunk prompt k is chunk k + 1's, the last
    // every later chunk's too. The rest, which no chunk reaches, are named as unused.
    std::optional<std::size_t> taken_prompts;
    if (request.chunks && !request.chunks->prompts.empty()) {
        try {
            taken_prompts = kinomtl::ltx2::chunk_prompts_taken(*request.chunks, request.frames);
        } catch (const Error&) {
            // The run refuses an invalid layout. Until then, leave its chunk prompts unevaluated.
        }
    }
    if (taken_prompts) {
        const std::vector<std::string>& prompts = request.chunks->prompts;
        for (std::size_t k = 0; k < *taken_prompts; ++k) {
            log.info(std::format("Chunk prompt {} (chunk {}{}):\n{}", k + 1, k + 2,
                                 k + 1 == prompts.size() ? " and every chunk after it" : "",
                                 prompts[k]));
        }
        if (*taken_prompts < prompts.size()) {
            log.info(
                *taken_prompts + 1 == prompts.size()
                    ? std::format("Chunk prompt {}: unused, as no chunk reaches it", prompts.size())
                    : std::format("Chunk prompts {} to {}: unused, as no chunk reaches them",
                                  *taken_prompts + 1, prompts.size()));
        }
    }
    // A run that reads prompt weights: each prompt's weighted phrases as they are read, which
    // refuses a malformed one before anything loads.
    if (request.prompt_weights) {
        bool any = false;
        const auto weights = [&](const std::string& label, const std::string& prompt) {
            const kinomtl::ltx2::WeightedPrompt read = kinomtl::ltx2::read_prompt_weights(prompt);
            std::string listed;
            for (const kinomtl::ltx2::WeightedPhrase& phrase : read.phrases) {
                listed += std::format(
                    "{}\"{}\" {:+g}{}", listed.empty() ? "" : ", ",
                    read.text.substr(phrase.first, phrase.end - phrase.first), phrase.weight,
                    phrase.streams == kinomtl::ltx2::WeightedStreams::both
                        ? std::string()
                        : std::format(" {} only",
                                      kinomtl::ltx2::weighted_streams_name(phrase.streams)));
            }
            if (!listed.empty()) {
                log.info(label + " weights: " + listed);
                any = true;
            }
        };
        if (shown) {
            weights("Prompt", *shown);
        } else if (!request.text_conditioning.empty()) {
            // A text station's prompt, as a run that read its weights wrote it: its weights
            // beside its encodings are what the run applies.
            const auto metadata = kinomtl::ltx2::station_metadata(request.text_conditioning);
            const auto prompt = metadata.find("prompt");
            const auto weighted = metadata.find(kinomtl::ltx2::kPromptWeightsMetadata);
            if (prompt != metadata.end() && weighted != metadata.end() &&
                weighted->second == "true") {
                weights("Text station prompt", prompt->second);
            }
        }
        // The chunk prompts the chunks take; the run reads no other.
        if (taken_prompts) {
            for (std::size_t k = 0; k < *taken_prompts; ++k) {
                weights(std::format("Chunk prompt {}", k + 1), request.chunks->prompts[k]);
            }
        }
        if (request.refiner && request.refiner->prompt && request.refiner->prompt != shown) {
            weights("Refiner prompt", *request.refiner->prompt);
        }
        if (!any) {
            log.info("Prompt weights: on, and no prompt weights a phrase");
        }
    }
    show_outputs(log, "Planned outputs", planned_outputs);
    show_resources(log, options, files, request.prompt.has_value(), request.generate_audio,
                   conversion, refiner, refiner_text);
    namespace ltx = kinomtl::ltx2;
    Fields sampling;
    // A line for each stage the run denoises.
    const auto each_stage = [&](std::string_view what, const auto& value) {
        for (int stage = 1; stage <= stages; ++stage) {
            sampling.emplace_back(std::format("Stage {} {}", stage, what), value(stage));
        }
    };
    each_stage("steps", [&](int stage) {
        return std::to_string(ltx::stage_sigmas(request, stage).size() - 1);
    });
    each_stage("sampler", [&](int stage) {
        return stage == 1
                   ? sampler_text(options.stage1_sampler, request.stage1_sampler, files.generation)
                   : sampler_text(options.stage2_sampler, request.stage2_sampler, files.generation);
    });
    sampling.emplace_back("Noise backend", noise_stream);
    each_stage("sigmas", [&](int stage) {
        const std::string& source =
            stage == 1 ? options.stage1_sigma_source : options.stage2_sigma_source;
        return sigmas_text(ltx::stage_sigmas(request, stage)) + " (" + source + ")";
    });
    for (const auto& [stage, sparse] : {std::pair{1, &request.stage1_sparse_attention},
                                        std::pair{2, &request.stage2_sparse_attention}}) {
        if (stage <= stages && sparse->active()) {
            sampling.emplace_back("Stage " + std::to_string(stage) + " sparse attention",
                                  config::ltx2::sparse_attention_text(*sparse));
        }
    }
    // Temporal coherence in each stage the run denoises with it.
    for (int stage = 1; stage <= stages; ++stage) {
        const bool denoised =
            request.restart == ltx::GenerateRequest::Restart::none ||
            request.restart == ltx::GenerateRequest::Restart::video ||
            (stage == 2 && request.restart == ltx::GenerateRequest::Restart::stage2);
        const std::string text = config::ltx2::coherence_stage_text(
            request.coherence, stage, ltx::stage_sigmas(request, stage));
        if (denoised && request.generate_video && text != "off") {
            sampling.emplace_back("Stage " + std::to_string(stage) + " coherence", text);
        }
    }
    // Stage 2's restyle of its upscaled latent, and the gauge's guard, when it has either.
    if (!request.stage2_start.empty()) {
        sampling.emplace_back("Stage 2 start", request.stage2_start.string());
    }
    if (stages == 2 && (request.adain.restyles() || request.adain.gauge)) {
        sampling.emplace_back("Stage 2 AdaIN", config::ltx2::adain_text(request.adain));
    }
    // A chunked run's layout and decode.
    if (request.chunks) {
        const kinomtl::ltx2::GenerateRequest::Chunks& chunks = *request.chunks;
        sampling.emplace_back(
            "Chunks",
            std::format("{} frames, each carrying {} into the next, {} blended where they meet; "
                        "decoded {}; stage 2 {} each later chunk's exposure{}",
                        chunks.frames, chunks.carry_frames, chunks.blend_frames,
                        chunks.decode == kinomtl::ltx2::ChunkDecode::whole ? "whole" : "as chunks",
                        chunks.exposure == kinomtl::ltx2::ChunkExposure::keep ? "keeps" : "frees",
                        chunks.prompts.empty()
                            ? ""
                            : std::format("; {} chunk prompt{}", chunks.prompts.size(),
                                          chunks.prompts.size() == 1 ? "" : "s")));
    }
    // The run's audio in stage 2, when the run runs one and has audio.
    if (stages == 2 && request.generate_audio &&
        request.restart != kinomtl::ltx2::GenerateRequest::Restart::decode) {
        sampling.emplace_back("Stage 2 audio", stage2_audio_text(request.refiner_audio));
    }
    log.section("Sampling", sampling);
    // The refiner's stage in place of the stock stage 2: its transformer, its one step, its stream
    // and its text.
    if (refiner != nullptr && request.refiner && stages == 2) {
        const kinomtl::ltx2::RefinerStage& stage = *request.refiner;
        const std::span<const float> sigmas = kinomtl::ltx2::stage_sigmas(request, 2);
        const std::size_t steps = sigmas.size() - 1;
        log.section(
            "Refiner",
            Fields{
                {"Refiner", std::string(kinomtl::ltx2::refiner_name(options.refiner.kind)) +
                                ", LTX-" +
                                std::string(kinomtl::ltx2::generation_name(refiner->generation)) +
                                ": " + refiner->transformer.string()},
                {"Stage 2",
                 std::format("{} step{} on {}{}", steps, steps == 1 ? "" : "s", sigmas_text(sigmas),
                             options.refiner.noise
                                 ? " (refiner noise " +
                                       (options.refiner.noise->name.empty()
                                            ? text::shortest(options.refiner.noise->level)
                                            : options.refiner.noise->name) +
                                       ")"
                                 : std::string())},
                {"Streams",
                 !request.generate_audio ||
                         request.refiner_audio == kinomtl::ltx2::RefinerAudio::isolated
                     ? "video only; the audio is stage 1's"
                 : request.refiner_audio == kinomtl::ltx2::RefinerAudio::frozen
                     ? "the video, with stage 1's audio frozen beside it; the audio is stage 1's"
                     : "the video and the audio, refined together; the audio is stage 2's"},
                {"Text",
                 !stage.text_conditioning.empty() ? stage.text_conditioning.string()
                 : stage.prompt
                     ? "the prompt encoded again as its recipe encodes it, " +
                           std::string(refiner->generation == kinomtl::ltx2::ModelGeneration::ltx23
                                           ? "Gemma 3 "
                                           : "Gemma 4 ") +
                           stage.text_encoder.string() + " with LTX-" +
                           std::string(kinomtl::ltx2::generation_name(refiner->generation)) +
                           "'s connectors from " + stage.text_connectors.string()
                     : std::string("the run's own text conditioning")}});
    }
}

void show_outputs(cli::ProgressLog& log, std::string_view heading, const Named& outputs) {
    Fields fields;
    for (const auto& [name, path] : outputs) {
        fields.emplace_back(name, path.string());
    }
    log.section(heading, fields);
}

Named stations_of(const kinomtl::ltx2::GenerateRequest& request) {
    Named out;
    for (const auto& [name, path] : {std::pair{"final_latents", &request.final_latents},
                                     {"stage_1_conditioning", &request.stage1_conditioning},
                                     {"stage_1_latents", &request.stage1_latents},
                                     {"stage_2_conditioning", &request.stage2_conditioning},
                                     {"stage_2_upscaled", &request.stage2_upscaled_output},
                                     {"stage_2_start", &request.stage2_start_output},
                                     {"text_conditioning", &request.text_conditioning_output}}) {
        if (!path->empty()) {
            out.emplace_back(name, *path);
        }
    }
    return out;
}

Named planned_outputs(const kinomtl::ltx2::GenerateRequest& request,
                      const config::OutputBundle& bundle, const Sidecars& sidecars) {
    // The MP4, or a text-to-audio run's M4A.
    Named planned = {request.generate_video ? std::pair{"video", bundle.video}
                                            : std::pair{"audio", bundle.audio}};
    for (const auto& station : stations_of(request)) {
        planned.push_back(station);
    }
    if (sidecars.run_log) {
        planned.emplace_back("run_log", bundle.run_log);
    }
    if (sidecars.console_log) {
        planned.emplace_back("console_log", bundle.console_log);
    }
    if (sidecars.effective_config) {
        planned.emplace_back("effective_config", bundle.effective_config);
    }
    if (!request.wav.empty()) {
        planned.emplace_back("audio_waveform", request.wav);
    }
    if (!request.vae_frames.empty()) {
        planned.emplace_back("vae_frames", request.vae_frames);
    }
    if (!request.exr_frames.empty()) {
        planned.emplace_back("exr_frames", request.exr_frames);
    }
    if (!request.heic_frames.empty()) {
        planned.emplace_back("heic_frames", request.heic_frames);
    }
    if (!request.frames_out.empty()) {
        planned.emplace_back("frames", request.frames_out);
    }
    if (!request.intermediates.empty()) {
        planned.emplace_back("intermediates", request.intermediates);
    }
    return planned;
}

bool file_at(const std::filesystem::path& path) {
    std::error_code ignored;
    return std::filesystem::is_regular_file(path, ignored);
}

}  // namespace kinomtl::runner::ltx2
