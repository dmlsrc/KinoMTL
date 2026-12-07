// An LTX run's console lines from its events (runner/ltx2/console.hpp): a phase's summary as it
// ends; a stage's header, each step and its result; the video decode's header and its result with
// one tile or several; the prompt's header and its tokens and times, the encoder's binds counted
// once, inside its time; a duration prediction's header and its seconds and frames; and nothing
// for an advance or for the start of a phase that only sums itself up. The plan's Conditioning
// section: every run's HDR authoring, off for SDR; an HDR run's working
// signal; a conversion's reference with its strength and fit, its recipe and its adapter, LTX-2.5's
// capped position rate, and its scene embedding named as the text; the IC-LoRA among its
// components when it was found, not when an adapter given to the run is it; stage 2's sampling
// lines and adapter strengths only when the run denoises stage 2, neither one stage nor a draft;
// the video decoder, and a diffusion run's sharpening, noise and the revision its VAE came from
// (check_plan). The Compute section's count of each stage's transformer binds, chunks, lists of
// strengths, a refiner and the AdaIN guard's retry among them (check_binds). The Run section's
// draft and refine, with the steps their schedules take, and each
// adapter entry by its place in the configuration or the option that added it (check_stages). A
// Diffusers folder's run names its connectors' file, and a pipeline's own connectors folder beside
// it is a warning (check_connectors). A chunked run's plan shows the chunk prompts its chunks take
// and names the rest unused, reading none of their weights (check_chunk_prompts).
#include <cstdio>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "cli/generate_arguments.hpp"
#include "cli/progress.hpp"
#include "config/ltx2/binding.hpp"
#include "config/ltx2/image_conditions.hpp"
#include "config/ltx2/options.hpp"
#include "config/ltx2/stage_adapters.hpp"
#include "kinomtl/ltx2/events.hpp"
#include "kinomtl/ltx2/generate.hpp"
#include "kinomtl/ltx2/hdr_recipe.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/ltx2/refiner.hpp"
#include "kinomtl/ltx2/report.hpp"
#include "kinomtl/sampling.hpp"
#include "runner/ltx2/console.hpp"
#include "runner/ltx2/plan.hpp"
#include "runner/ltx2/request.hpp"
#include "tests/support/files.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using ltx2::GenerateEvent;
using ltx2::Phase;
using Kind = ltx2::GenerateEvent::Kind;

std::string line_of(const GenerateEvent& event) {
    const std::optional<std::string> line = runner::ltx2::console_line(event);
    return line ? *line : "<none>";
}

void check_lines() {
    KINOMTL_EXPECT(
        line_of({.kind = Kind::ended,
                 .phase = Phase::upscale,
                 .name = "LTX-2: upscale video latent",
                 .seconds = 0.58}) == "LTX-2: upscale video latent: completed in 580.0ms",
        "a phase that sums itself up, as it ends");
    KINOMTL_EXPECT(line_of({.kind = Kind::started,
                            .phase = Phase::load_transformer,
                            .name = "LTX-2: load stage 1 transformer"}) == "<none>" &&
                       line_of({.kind = Kind::started,
                                .phase = Phase::encode_images,
                                .name = "LTX-2: encode stage 1 image",
                                .total = 1,
                                .unit = "image"}) == "<none>" &&
                       line_of({.kind = Kind::advanced,
                                .phase = Phase::decode_video,
                                .name = "LTX-2: VAE decode",
                                .units = 8.0}) == "<none>",
                   "nothing for the start of a phase that sums itself up, or for an advance");

    KINOMTL_EXPECT(line_of({.kind = Kind::started,
                            .phase = Phase::denoise,
                            .name = "LTX-2: distilled stage 1",
                            .stage = 1,
                            .total = 8,
                            .unit = "step"}) == "LTX-2: distilled stage 1",
                   "a stage's header");
    KINOMTL_EXPECT(
        line_of({.kind = Kind::step,
                 .phase = Phase::denoise,
                 .name = "LTX-2: distilled stage 1",
                 .stage = 1,
                 .total = 8,
                 .unit = "step",
                 .step = 2,
                 .timing = {.wall_seconds = 1.5, .gpu_seconds = 1.4}}) == "  step 3/8: 1.5s",
        "a step, counted from 1, with its wall time");
    ltx2::StepTiming coherent{.wall_seconds = 1.5};
    coherent.coherence =
        ltx2::CoherenceGains{.tau = 4.0, .cfi = {0.05, 0.1, 0.125}, .gains = {1.5, 1.0, 1.25}};
    KINOMTL_EXPECT(line_of({.kind = Kind::step,
                            .phase = Phase::denoise,
                            .name = "LTX-2: distilled stage 1",
                            .stage = 1,
                            .total = 8,
                            .unit = "step",
                            .step = 2,
                            .timing = coherent}) ==
                       "  step 3/8: 1.5s, coherence tau 4: gain 1.000 to 1.500, median 1.250",
                   "a step with temporal coherence, its gains' spread over the blocks");
    KINOMTL_EXPECT(line_of({.kind = Kind::ended,
                            .phase = Phase::denoise,
                            .name = "LTX-2: distilled stage 1",
                            .stage = 1,
                            .seconds = 37.33,
                            .count = 8}) == "  8 steps in 37.3s (4.666s/step)",
                   "a stage's result");

    // A restyle's factor and the gauge's readings, then the final's reading and the guard's
    // verdict.
    ltx2::AdainReport adain{.factor = 2.3};
    adain.automatic = true;
    adain.target = 0.6;
    adain.gauge = ltx2::AdainReport::Gauge{
        .upscaled = -0.61, .stage1 = 0.18, .start = 1.2117, .predicted = 0.6};
    KINOMTL_EXPECT(line_of({.kind = Kind::ended,
                            .phase = Phase::restyle_latent,
                            .name = "LTX-2: restyle upscaled latent",
                            .stage = 2,
                            .seconds = 0.012,
                            .adain = &adain}) ==
                       "LTX-2: restyle upscaled latent: completed in 12.0ms\n  AdaIN 2.3 (auto, "
                       "target 0.6): the gauge reads the upscaled latent -0.61, the stage-1 "
                       "latent 0.18, the start 1.21, the final predicted 0.60",
                   "a restyle's factor, auto's target and the gauge's readings");
    // Anchored: its map's texture factor, share and gate, the background and the start's forecast;
    // or why every token took one factor.
    ltx2::AdainReport anchored{.factor = 1.63};
    anchored.target = 0.6;
    anchored.gauge = ltx2::AdainReport::Gauge{
        .upscaled = -0.34, .stage1 = 0.35, .start = 0.79, .predicted = 0.64};
    anchored.anchored = ltx2::AdainReport::Anchored{.background_factor = 1.0,
                                                    .decision = "pushed",
                                                    .texture_factor = 2.0856,
                                                    .gate_mean = 0.58,
                                                    .gate_share = 0.69,
                                                    .gate_full_share = 0.45,
                                                    .forecast = 0.64};
    const auto restyled = [&](const ltx2::AdainReport& report) {
        return line_of({.kind = Kind::ended,
                        .phase = Phase::restyle_latent,
                        .name = "LTX-2: restyle upscaled latent",
                        .stage = 2,
                        .seconds = 0.012,
                        .adain = &report});
    };
    ltx2::AdainReport floor = anchored;
    floor.factor = 1.0;
    floor.anchored =
        ltx2::AdainReport::Anchored{.decision = "fallback", .fallback_reason = "floor"};
    ltx2::AdainReport forecast = anchored;
    forecast.factor = 1.49;
    forecast.anchored = ltx2::AdainReport::Anchored{
        .decision = "fallback", .fallback_reason = "forecast", .forecast = 0.9156};
    ltx2::AdainReport uniform = anchored;
    uniform.factor = 3.0;
    uniform.anchored = ltx2::AdainReport::Anchored{
        .decision = "background", .texture_factor = 2.6713, .forecast = 1.0611};
    KINOMTL_EXPECT(
        restyled(anchored) ==
                "LTX-2: restyle upscaled latent: completed in 12.0ms\n  AdaIN 1.63 (anchored, the "
                "tokens' mean): texture up to 2.09 on 69% of the tokens, full on 45%, gate mean "
                "0.58, the rest at 1, the start forecasting 0.64: the gauge reads the upscaled "
                "latent -0.34, the stage-1 latent 0.35, the start 0.79, the final predicted 0.64" &&
            restyled(floor).contains("AdaIN 1 (anchored, as auto at its floor):") &&
            restyled(forecast).contains("AdaIN 1.49 (anchored, as auto: its own start forecast "
                                        "0.92):") &&
            restyled(uniform).contains("AdaIN 3 (anchored, the background's: the texture's factor "
                                       "2.67 is no higher, the start forecasting 1.06):"),
        "an anchored restyle's map, up to its texture factor with its coverage and full share, "
        "or its one factor, or its fallback to auto");
    adain.gauge->final = 0.62;
    adain.warning_level = 0.85;
    adain.guard = "within";
    KINOMTL_EXPECT(line_of({.kind = Kind::ended,
                            .phase = Phase::read_gauge,
                            .name = "LTX-2: read the final latent's gauge",
                            .stage = 2,
                            .seconds = 0.002,
                            .adain = &adain}) ==
                       "LTX-2: read the final latent's gauge: completed in 2.0ms\n  final 0.62 "
                       "on the gauge, the guard's level 0.85: within",
                   "the final's reading and the guard's verdict");

    const GenerateEvent decoded{.kind = Kind::ended,
                                .phase = Phase::decode_video,
                                .name = "LTX-2: VAE decode and HEVC encode",
                                .seconds = 6.0,
                                .count = 3,
                                .tiles = 1};
    KINOMTL_EXPECT(line_of({.kind = Kind::started,
                            .phase = Phase::decode_video,
                            .name = "LTX-2: VAE decode and HEVC encode",
                            .total = 3,
                            .unit = "frame"}) == "LTX-2: VAE decode and HEVC encode",
                   "the decode's header");
    GenerateEvent tiled = decoded;
    tiled.tiles = 2;
    KINOMTL_EXPECT(line_of(decoded) == "  3 frames in 6.0s (2.000s/frame), 1 tile" &&
                       line_of(tiled) == "  3 frames in 6.0s (2.000s/frame), 2 tiles",
                   "the decode's result with its tiles");

    ltx2::PromptReport report;
    report.tokens = 9;
    report.seconds = 5.8;
    report.tokenize_seconds = 0.237;
    report.gemma_name = "Gemma 4";
    report.gemma.seconds = 3.7;
    report.encoder.bind_seconds = 1.3;  // within the encoding's time
    report.encoder.encode_seconds = 1.8;
    KINOMTL_EXPECT(line_of({.kind = Kind::started,
                            .phase = Phase::encode_prompt,
                            .name = "LTX-2: encode prompt"}) == "LTX-2: encode prompt" &&
                       line_of({.kind = Kind::ended,
                                .phase = Phase::encode_prompt,
                                .name = "LTX-2: encode prompt",
                                .seconds = 5.8,
                                .prompt = &report}) ==
                           "  9 tokens in 5.8s: tokenize 237.0ms, Gemma 4 3.7s, projection and "
                           "connectors 1.8s",
                   "the prompt's header, then its tokens and times");
    // A weighted prompt's phrases after its times, each with its context rows.
    ltx2::PromptReport weighted = report;
    weighted.weights = {{"small yellow bird", 3.0, ltx2::WeightedStreams::both, 4, 7},
                        {"pigeons", -1.5, ltx2::WeightedStreams::audio, 2, 3},
                        {"x", 2.0, ltx2::WeightedStreams::video, 0, 0}};
    KINOMTL_EXPECT(line_of({.kind = Kind::ended,
                            .phase = Phase::encode_prompt,
                            .name = "LTX-2: encode prompt",
                            .seconds = 5.8,
                            .prompt = &weighted}) ==
                       "  9 tokens in 5.8s: tokenize 237.0ms, Gemma 4 3.7s, projection and "
                       "connectors 1.8s\n"
                       "  \"small yellow bird\" +3: context rows 4 to 6\n"
                       "  \"pigeons\" -1.5 (audio only): context row 2\n"
                       "  \"x\" +2 (video only): no rows, cut with the tokens past the most",
                   "each weighted phrase's rows on a line of its own");

    ltx2::DurationReport duration;
    duration.seconds = 4.3847;
    duration.frames = 105;
    KINOMTL_EXPECT(line_of({.kind = Kind::started,
                            .phase = Phase::predict_duration,
                            .name = "LTX-2: predict duration"}) == "LTX-2: predict duration" &&
                       line_of({.kind = Kind::ended,
                                .phase = Phase::predict_duration,
                                .name = "LTX-2: predict duration",
                                .seconds = 0.021,
                                .count = 105,
                                .duration = &duration}) == "  4.38 s: 105 frames, in 21.0ms",
                   "the prediction's header, then its seconds, its frames and its time");
}

// The plan as `request` shows it, its lines' times fixed; the video VAE's revision, when given,
// as the model files found it in LTX-2.5's main snapshot.
std::string plan_of(const ltx2::GenerateRequest& request, ltx2::ModelGeneration generation,
                    const ltx2::HdrConversion* conversion,
                    const config::ltx2::GenerateOptions& options = {},
                    const std::string& video_vae_revision = {},
                    const ltx2::ModelFiles* given = nullptr) {
    std::FILE* console = std::tmpfile();
    {
        cli::ProgressLog log(console, test::fixed_local_time);
        ltx2::ModelFiles files = given != nullptr ? *given : ltx2::ModelFiles{};
        files.generation = generation;
        files.video_vae_revision = video_vae_revision;
        runner::ltx2::show_plan(log, options, request, files, {}, nullptr, conversion);
    }
    std::fflush(console);
    std::rewind(console);
    std::string text;
    for (int c = std::fgetc(console); c != EOF; c = std::fgetc(console)) {
        text.push_back(static_cast<char>(c));
    }
    std::fclose(console);
    return text;
}

void check_image_plan() {
    const std::vector<std::string_view> arguments{"--image",
                                                  "before.png@-1:0.5:0.25",
                                                  "--image-attention-bias",
                                                  "-2",
                                                  "--reference-image",
                                                  "guide.png",
                                                  "--reference-image-strength",
                                                  "0.75",
                                                  "--reference-attention-bias",
                                                  "1,-3"};
    config::ltx2::GenerateOptions options =
        config::ltx2::bind_options(cli::compose_generate(arguments));
    const ltx2::ModelFiles files;
    config::ltx2::resolve_stages(options, files.generation);
    const runner::ltx2::Admitted admitted{
        .image_frames = config::ltx2::resolve_frame_positions(options.images, options.frames)};
    const auto request = runner::ltx2::request_for(options, files, admitted, nullptr);
    const std::string plan = plan_of(request, files.generation, nullptr, options);
    KINOMTL_EXPECT(plan.contains("Input image 1: before.png; frame=-1; strength=0.5 (stage 1) / "
                                 "0.25 (stage 2); attention bias=-2\n") &&
                       plan.contains("Input image 2: guide.png; frame=0 (each chunk); "
                                     "strength=0.75; attention bias=1, -3\n"),
                   "the run shows clip-time images and shorthand guides together:\n" + plan);
}

void check_plan() {
    ltx2::GenerateRequest request;
    request.prompt = "a boat";
    const std::string sdr = plan_of(request, ltx2::ModelGeneration::ltx25, nullptr);
    KINOMTL_EXPECT(sdr.contains("  HDR authoring: off\n") && !sdr.contains("HDR working signal") &&
                       !sdr.contains("HDR reference"),
                   "an SDR run's plan: HDR authoring off, and nothing else of HDR");
    KINOMTL_EXPECT(
        sdr.contains("  Video VAE: conv\n") && !sdr.contains("VAE sharpening") &&
            !sdr.contains("VAE noise") && !sdr.contains("diffusion video VAE"),
        "a conv run's plan names its decoder, and nothing of the diffusion one's:\n" + sdr);
    {
        ltx2::GenerateRequest guided = request;
        guided.restart = ltx2::GenerateRequest::Restart::stage2;
        guided.stage2_start = "saved start.safetensors";
        guided.reference_video =
            ltx2::GenerateRequest::ReferenceVideo{.path = "guide clip.mp4",
                                                  .strength = 0.75,
                                                  .fit = ltx2::ReferenceFit::pad,
                                                  .stage = 2,
                                                  .filter = ltx2::ReferenceFilter::lanczos};
        config::ltx2::GenerateOptions options;
        options.restart = config::ltx2::RestartPlan{.stage = "stage-2"};
        options.reference_video = guided.reference_video;
        const std::string refine = plan_of(guided, ltx2::ModelGeneration::ltx25, nullptr, options);
        KINOMTL_EXPECT(
            refine.contains("  HDR authoring: off\n") && refine.contains("  Audio: enabled\n") &&
                refine.contains(
                    "  SDR reference video: guide clip.mp4 with strength "
                    "0.75, pad fit and lanczos filtering. Appends SDR video tokens in stage "
                    "2.\n") &&
                refine.contains("  Stage 2 start: saved start.safetensors\n"),
            "a stage-2 restart names the guide and its supplied start separately:\n" + refine);
    }
    // The diffusion decoder: its sharpening, off or its amount and radius, and its noise, the
    // run's seed on the run's stream; LTX-2.3's file found in LTX-2.5's main snapshot, with its
    // revision as the Gemma 3 one's.
    {
        ltx2::GenerateRequest diffusion = request;
        diffusion.video_decoder = ltx2::VideoDecoderKind::diffusion;
        diffusion.seed = 7;
        const std::string off = plan_of(diffusion, ltx2::ModelGeneration::ltx25, nullptr);
        KINOMTL_EXPECT(off.contains("  Video VAE: diffusion\n") &&
                           off.contains("  VAE sharpening: off\n") &&
                           off.contains("  VAE noise: seed 7, torch-mps\n"),
                       "a diffusion run's plan, unsharpened:\n" + off);
        diffusion.diffusion_decode = {.sharpen = 0.5, .sharpen_radius = 3.5};
        diffusion.noise_backend = NoiseBackend::mlx;
        const std::string sharpened =
            plan_of(diffusion, ltx2::ModelGeneration::ltx23, nullptr, {}, "abc123");
        KINOMTL_EXPECT(
            sharpened.contains("  VAE sharpening: 0.5, radius 3.5 px\n") &&
                sharpened.contains("  VAE noise: seed 7, mlx\n") &&
                sharpened.contains("  LTX-2.5 main (diffusion video VAE): abc123\n"),
            "an LTX-2.3 diffusion run's plan, sharpened, its VAE's revision shown:\n" + sharpened);
    }
    config::ltx2::GenerateOptions adapted;
    adapted.adapters.emplace_back().path = "style.safetensors";
    const std::string two = plan_of(request, ltx2::ModelGeneration::ltx25, nullptr, adapted);
    KINOMTL_EXPECT(two.contains("  Stage 2 steps: 3\n") && two.contains("  Stage 2 sampler: ") &&
                       two.contains("  Stage 2 sigmas: ") &&
                       two.contains("  adapters[0]: style.safetensors (stage 1 at 1, step "
                                    "strengths [1, 1, 1, 1, 1, 1, 1, 1], stage 2 at 1, step "
                                    "strengths [1, 1, 1])\n"),
                   "a two-stage plan shows stage 2's sampling and adapter strengths:\n" + two);
    request.stop_after_stage1 = true;
    const std::string draft = plan_of(request, ltx2::ModelGeneration::ltx25, nullptr, adapted);
    KINOMTL_EXPECT(draft.contains("  Stage 1 steps: 8\n") && !draft.contains("Stage 2") &&
                       !draft.contains("stage 2") &&
                       draft.contains("  adapters[0]: style.safetensors (stage 1 at 1, step "
                                      "strengths [1, 1, 1, 1, 1, 1, 1, 1])\n"),
                   "a draft's plan shows nothing of stage 2:\n" + draft);
    request.stop_after_stage1 = false;
    request.prompt.reset();
    request.hdr = ltx2::HdrAuthoring::srgb_linear;
    request.hdr_reference = ltx2::GenerateRequest::HdrReference{
        .path = "clip.mp4", .strength = 0.75, .fit = ltx2::ReferenceFit::crop, .adapter = {}};
    request.frame_rate = {60, 1};
    request.stages = 1;
    request.text_conditioning = "adapters/ic-scene-emb.safetensors";
    ltx2::HdrConversion conversion;
    conversion.producer = ltx2::kLtx25HdrProducer;
    conversion.scene_embedding = request.text_conditioning;
    conversion.conditioning_fps_cap = ltx2::kHdrConversionPositionFps;
    conversion.adapter_path = "loras/ic.safetensors";
    conversion.found = true;
    const std::string converted = plan_of(request, ltx2::ModelGeneration::ltx25, &conversion);
    KINOMTL_EXPECT(
        converted.contains("  hdr_adapter: loras/ic.safetensors\n") &&
            !converted.contains("  text_encoder: "),
        "a conversion's plan lists the IC-LoRA it found and no text encoder:\n" + converted);
    KINOMTL_EXPECT(!converted.contains("Stage 2") && converted.contains("  Stage 1 sigmas: "),
                   "a one-stage plan shows nothing of stage 2:\n" + converted);
    KINOMTL_EXPECT(converted.contains("  HDR authoring: SRGB_LINEAR\n") &&
                       converted.contains("  HDR working signal: ACEScct, ACEScg primaries\n") &&
                       converted.contains("  HDR reference: clip.mp4; strength=0.75; fit=crop\n") &&
                       converted.contains("  HDR recipe: ltx25-sdr-to-hdr-ic-lora, adapter 1\n") &&
                       converted.contains("  Position rate: 30 fps, at most 30\n") &&
                       converted.contains("  Text conditioning: adapters/ic-scene-emb.safetensors "
                                          "(the HDR IC-LoRA's scene embedding)\n"),
                   "an LTX-2.5 conversion's plan:\n" + converted);
    conversion.producer = ltx2::kLtx23HdrProducer;
    conversion.conditioning_fps_cap.reset();
    conversion.scene_embedding.clear();
    conversion.found = false;
    const std::string ltx23 = plan_of(request, ltx2::ModelGeneration::ltx23, &conversion);
    KINOMTL_EXPECT(!ltx23.contains("hdr_adapter"),
                   "a plan lists no IC-LoRA when an adapter given to the run is it:\n" + ltx23);
    KINOMTL_EXPECT(
        ltx23.contains("  HDR working signal: LogC3 (ARRI EI 800), Rec.709 primaries\n") &&
            !ltx23.contains("Position rate") &&
            ltx23.contains("  Text conditioning: adapters/ic-scene-emb.safetensors\n"),
        "an LTX-2.3 conversion's plan, its text given:\n" + ltx23);
}

// The Compute section's count of the run's transformer binds (kinomtl::ltx2::transformer_binds),
// `request`'s line or "<none>" without one.
std::string binds_of(const ltx2::GenerateRequest& request) {
    const std::string plan = plan_of(request, ltx2::ModelGeneration::ltx25, nullptr);
    const std::string field = "  Transformer binds: ";
    const std::size_t at = plan.find(field);
    if (at == std::string::npos) {
        return "<none>";
    }
    const std::size_t from = at + field.size();
    return plan.substr(from, plan.find('\n', from) - from);
}

// How many times each stage binds the transformer, as the plan shows it: a two-stage run binds
// stage 1's and keeps it for stage 2, a refiner binds its own, a draft binds stage 1 alone and a
// stage-2 restart stage 2 alone. A stage-1 list that turns an adapter on after two steps binds
// twice in each of three chunks; a stage-2 list that turns it off after one step binds again in
// stage 2, and once more for each change when the AdaIN guard may retry stage 2. A decode restart
// binds nothing, and a chunk layout the run refuses as it starts shows no count. Beside the count,
// the blocks stay resident between binds, or a streamed transformer's stream every step.
void check_binds() {
    ltx2::GenerateRequest request;
    request.prompt = "a boat";
    KINOMTL_EXPECT(
        binds_of(request) == "1 in stage 1, 0 in stage 2",
        "a two-stage run binds stage 1's transformer, which stage 2 keeps: " + binds_of(request));
    ltx2::GenerateRequest streamed = request;
    streamed.stream_transformer = true;
    KINOMTL_EXPECT(
        plan_of(request, ltx2::ModelGeneration::ltx25, nullptr)
                .contains("  Transformer blocks: resident between binds\n") &&
            plan_of(streamed, ltx2::ModelGeneration::ltx25, nullptr)
                .contains("  Transformer blocks: streamed every step\n"),
        "the blocks stay resident between the binds counted beside them, or stream every step");
    ltx2::GenerateRequest refined = request;
    refined.refiner = ltx2::RefinerStage{.transformer = "/hf/sol/transformer"};
    ltx2::GenerateRequest draft = request;
    draft.stop_after_stage1 = true;
    ltx2::GenerateRequest resumed = request;
    resumed.restart = ltx2::GenerateRequest::Restart::stage2;
    KINOMTL_EXPECT(binds_of(refined) == "1 in stage 1, 1 in stage 2" &&
                       binds_of(draft) == "1 in stage 1" && binds_of(resumed) == "1 in stage 2",
                   "a refiner binds its own, a draft binds stage 1 alone and a stage-2 restart "
                   "stage 2 alone");
    ltx2::GenerateRequest chunked = request;
    chunked.frames = 233;
    chunked.chunks = ltx2::GenerateRequest::Chunks{};
    chunked.adapters = {{.path = "late.safetensors", .stage1_steps = {0, 0, 1, 1, 1, 1, 1, 1}}};
    ltx2::GenerateRequest whole = chunked;
    whole.chunks.reset();
    KINOMTL_EXPECT(binds_of(chunked) == "6 in stage 1, 0 in stage 2" &&
                       binds_of(whole) == "2 in stage 1, 0 in stage 2",
                   "a stage-1 list binds again in each of three chunks: " + binds_of(chunked));
    ltx2::GenerateRequest guarded = whole;
    guarded.adapters[0].stage2_steps = {1, 0, 0};
    guarded.adain.gauge =
        ltx2::DetailGauge{std::vector<double>(128, 0.0), std::vector<double>(128, 1.0)};
    guarded.adain.guard = ltx2::AdainGuard::retry;
    guarded.adain.calibration.warning_level = 0.85;
    KINOMTL_EXPECT(
        binds_of(guarded) ==
            "2 in stage 1, 1 in stage 2, 2 more if the AdaIN guard retries stage 2",
        "a stage-2 list binds again, and so would the guard's retry: " + binds_of(guarded));
    ltx2::GenerateRequest decode = request;
    decode.restart = ltx2::GenerateRequest::Restart::decode;
    ltx2::GenerateRequest refused = chunked;
    refused.frames = 240;
    KINOMTL_EXPECT(binds_of(decode) == "<none>" && binds_of(refused) == "<none>",
                   "a decode restart binds nothing, and a chunk layout the run refuses shows no "
                   "count");
}

}  // namespace

// A run from a Diffusers transformer folder: its plan names the connectors' file, which a run from
// a file that holds its own does not; and a pipeline's connectors folder beside it, which is not
// read, is a warning that names the file used instead.
void check_connectors() {
    ltx2::GenerateRequest request;
    request.prompt = "a boat";
    ltx2::ModelFiles files;
    files.transformer = "/models/pipeline/transformer";
    files.connectors = "/models/ltx-2.3-22b-distilled-1.1.safetensors";
    const std::string folder =
        plan_of(request, ltx2::ModelGeneration::ltx23, nullptr, {}, {}, &files);
    KINOMTL_EXPECT(folder.contains("connectors") &&
                       folder.contains("/models/ltx-2.3-22b-distilled-1.1.safetensors"),
                   "a folder run's plan names its connectors' file:\n" + folder);
    files.connectors = files.transformer = "/models/ltx-2.3-22b-distilled-1.1.safetensors";
    KINOMTL_EXPECT(!plan_of(request, ltx2::ModelGeneration::ltx23, nullptr, {}, {}, &files)
                        .contains("connectors"),
                   "a run from a file with its own connectors names no other");
    KINOMTL_EXPECT(!runner::ltx2::unread_connectors_warning(files),
                   "no warning without a pipeline's connectors folder");
    files.transformer = "/models/pipeline/transformer";
    files.unread_connectors = "/models/pipeline/connectors";
    const std::optional<std::string> warning = runner::ltx2::unread_connectors_warning(files);
    KINOMTL_EXPECT(warning && warning->contains("/models/pipeline/connectors are not read") &&
                       warning->contains("/models/ltx-2.3-22b-distilled-1.1.safetensors"),
                   "the unread connectors' warning names them and the file used");
}

// The refiner's plan: the Model line, a Refiner section with its name, generation and
// transformer, its one step and its noise preset, its streams, the audio frozen beside the video,
// refined with it or left out, and its text, the resources' revisions and files, each by the
// refiner's generation; stage 2's AdaIN and audio among the sampling lines, the distilled stage
// 2's audio too; a draft, which runs no stage 2, and a decode restart show none of it.
void check_refiner_plan() {
    ltx2::ModelGeneration generation = ltx2::ModelGeneration::ltx23;
    const auto plan = [&](const ltx2::GenerateRequest& request,
                          const ltx2::RefinerTextFiles* text) {
        std::FILE* console = std::tmpfile();
        {
            cli::ProgressLog log(console, test::fixed_local_time);
            ltx2::ModelFiles files;
            config::ltx2::GenerateOptions options;
            const bool ltx23 = generation == ltx2::ModelGeneration::ltx23;
            options.refiner.kind = ltx23 ? ltx2::RefinerKind::sol23 : ltx2::RefinerKind::sol25;
            options.refiner.noise = config::ltx2::NoiseLevel{0.725, "mid"};
            const ltx2::RefinerFiles refiner{.transformer = "/hf/sol/transformer",
                                             .generation = generation,
                                             .revision = ltx23 ? "c69c2a5" : "4655337"};
            runner::ltx2::show_plan(log, options, request, files, {}, nullptr, nullptr,
                                    request.refiner ? &refiner : nullptr, text);
        }
        std::fflush(console);
        std::rewind(console);
        std::string out;
        for (int c = std::fgetc(console); c != EOF; c = std::fgetc(console)) {
            out.push_back(static_cast<char>(c));
        }
        std::fclose(console);
        return out;
    };
    ltx2::GenerateRequest request;
    request.prompt = "a boat";
    request.stage2_sigmas = {0.725f, 0.0f};
    request.adain.factor = 1.0;
    request.refiner_audio = ltx2::RefinerAudio::frozen;
    request.refiner = ltx2::RefinerStage{.transformer = "/hf/sol/transformer"};
    const std::string own = plan(request, nullptr);
    KINOMTL_EXPECT(own.contains("Distilled, SoL refiner sol23 in stage 2\n") &&
                       own.contains("  Refiner: sol23, LTX-2.3: /hf/sol/transformer\n") &&
                       own.contains("  Stage 2: 1 step on 0.725, 0 (refiner noise mid)\n") &&
                       own.contains("  Stage 2 AdaIN: 1, to the stage-1 latent's statistics\n") &&
                       own.contains("  Streams: the video, with stage 1's audio frozen beside "
                                    "it; the audio is stage 1's\n") &&
                       own.contains("  Stage 2 audio: frozen: stage 1's audio held fixed beside "
                                    "the video; the soundtrack is stage 1's\n") &&
                       own.contains("  Text: the run's own text conditioning\n") &&
                       own.contains("  SoL refiner main (sol23): c69c2a5\n") &&
                       own.contains("  refiner_transformer: /hf/sol/transformer\n"),
                   "the refiner's plan:\n" + own);
    const ltx2::RefinerTextFiles text{
        .text_encoder = "/hf/gemma3",
        .text_encoder_revision = "d62fe4f",
        .text_connectors = "/hf/ltx23/ltx-2.3-22b-distilled-1.1.safetensors",
        .text_connectors_revision = "76730e6"};
    request.refiner->prompt = "a boat";
    request.refiner->text_encoder = text.text_encoder;
    request.refiner->text_connectors = text.text_connectors;
    const std::string encoded = plan(request, &text);
    KINOMTL_EXPECT(encoded.contains("  Text: the prompt encoded again as its recipe encodes it, "
                                    "Gemma 3 /hf/gemma3 with LTX-2.3's connectors from "
                                    "/hf/ltx23/ltx-2.3-22b-distilled-1.1.safetensors\n") &&
                       encoded.contains("  Refiner text: Gemma 3 main: d62fe4f\n") &&
                       encoded.contains("  Refiner text: LTX-2.3 main: 76730e6\n") &&
                       encoded.contains("  refiner_text_connectors: "),
                   "the recipe's text, encoded again, and its files:\n" + encoded);
    // sol25's: LTX-2.5's Gemma 4 and transformer files, both from LTX-2.5's snapshot.
    generation = ltx2::ModelGeneration::ltx25;
    const ltx2::RefinerTextFiles text25{
        .text_encoder = "/hf/ltx25/text_encoders/gemma4.safetensors",
        .text_encoder_revision = "6c7e5e5",
        .text_connectors = "/hf/ltx25/diffusion_models/transformer.safetensors",
        .text_connectors_revision = "6c7e5e5"};
    request.refiner->text_encoder = text25.text_encoder;
    request.refiner->text_connectors = text25.text_connectors;
    const std::string sol25 = plan(request, &text25);
    KINOMTL_EXPECT(sol25.contains("Distilled, SoL refiner sol25 in stage 2\n") &&
                       sol25.contains("  Refiner: sol25, LTX-2.5: /hf/sol/transformer\n") &&
                       sol25.contains("  SoL refiner main (sol25): 4655337\n") &&
                       sol25.contains("  Text: the prompt encoded again as its recipe encodes it, "
                                      "Gemma 4 /hf/ltx25/text_encoders/gemma4.safetensors with "
                                      "LTX-2.5's connectors from "
                                      "/hf/ltx25/diffusion_models/transformer.safetensors\n") &&
                       sol25.contains("  Refiner text: LTX-2.5 main: 6c7e5e5\n") &&
                       !sol25.contains("Gemma 3 main"),
                   "sol25's plan, its text LTX-2.5's:\n" + sol25);
    // Isolated, or a run without audio: the video alone; refined, both streams.
    request.refiner_audio = ltx2::RefinerAudio::isolated;
    const std::string isolated = plan(request, &text25);
    request.refiner_audio = ltx2::RefinerAudio::refined;
    const std::string refined = plan(request, &text25);
    request.refiner_audio = ltx2::RefinerAudio::frozen;
    request.generate_audio = false;
    const std::string silent = plan(request, &text25);
    KINOMTL_EXPECT(isolated.contains("  Streams: video only; the audio is stage 1's\n") &&
                       isolated.contains("  Stage 2 audio: isolated: the video alone; the "
                                         "soundtrack is stage 1's\n") &&
                       refined.contains("  Streams: the video and the audio, refined together; "
                                        "the audio is stage 2's\n") &&
                       refined.contains("  Stage 2 audio: refined with the video; the soundtrack "
                                        "is stage 2's\n") &&
                       silent.contains("  Streams: video only; the audio is stage 1's\n") &&
                       !silent.contains("Stage 2 audio"),
                   "the stage's audio: isolated or without audio the video alone, refined both");
    // The distilled stage 2 shows its audio as well, and a draft or a decode restart none.
    request.generate_audio = true;
    request.refiner.reset();
    const std::string distilled = plan(request, nullptr);
    request.restart = ltx2::GenerateRequest::Restart::decode;
    const std::string decode = plan(request, nullptr);
    request.restart = ltx2::GenerateRequest::Restart::none;
    KINOMTL_EXPECT(distilled.contains("  Stage 2 audio: frozen: stage 1's audio held fixed beside "
                                      "the video; the soundtrack is stage 1's\n") &&
                       !distilled.contains("Refiner:") && !decode.contains("Stage 2 audio"),
                   "the distilled stage 2's audio in the plan, none at a decode restart");
    // Auto with its target, the region levels and the guard's level in the AdaIN line.
    request.adain.automatic = true;
    request.adain.region = 2.0;
    request.adain.guard = ltx2::AdainGuard::warn;
    request.adain.gauge =
        ltx2::DetailGauge{std::vector<double>(128, 0.0), std::vector<double>(128, 1.0)};
    request.adain.calibration = {.target = 0.6, .warning_level = 0.85, .region_share = 0.11};
    const std::string automatic = plan(request, nullptr);
    KINOMTL_EXPECT(automatic.contains("  Stage 2 AdaIN: auto (target 0.6), to the stage-1 "
                                      "latent's statistics; region levels 2 in 5-token windows; "
                                      "guard warn past 1.07\n"),
                   "auto's target, the region levels and the guard in the plan:\n" + automatic);
    request.adain = {};
    request.adain.factor = 1.0;
    // Temporal coherence in the stage that takes it, none in the other.
    request.coherence.stage2.strength = 4.0;
    request.coherence.conditions = ltx2::CoherenceConditions::keep;
    const std::string coherent = plan(request, nullptr);
    KINOMTL_EXPECT(coherent.contains("  Stage 2 coherence: tau 4 on every step of 1, 9-frame "
                                     "windows, conditions kept\n") &&
                       !coherent.contains("Stage 1 coherence"),
                   "the refine's temporal coherence in the plan:\n" + coherent);
    request.coherence = {};
    request.stop_after_stage1 = true;
    const std::string draft = plan(request, nullptr);
    KINOMTL_EXPECT(!draft.contains("Refiner") && !draft.contains("refiner") &&
                       !draft.contains("AdaIN") && !draft.contains("Stage 2 audio"),
                   "a draft shows nothing of the refiner or of stage 2's restyle and audio");
}

// The adapter section with known file lookup and the same schedule fields the command passes to
// the engine. The fixtures exercise configuration and reporting without loading weights.
void check_stages(const std::filesystem::path& weights) {
    const std::filesystem::path sol =
        weights / "sol-h3-ltx25-distilled-4gb-video-only-fp16.safetensors";
    const std::filesystem::path lv_draft =
        weights / "ltx25_stage1_distill_2step_rank_64_lora.safetensors";
    const std::filesystem::path lv_refine =
        weights / "ltx25_stage2_distill_1step_rank_128_lora.safetensors";
    for (const auto& path : {sol, lv_draft, lv_refine}) {
        test::touch(path);
    }
    const auto plan = [&](std::vector<std::string_view> arguments) {
        const std::string folder = weights.string();
        arguments.insert(arguments.begin(), {"--weights-path", folder});
        const config::GenerateConfiguration configuration = cli::compose_generate(arguments);
        config::ltx2::GenerateOptions options = config::ltx2::bind_options(configuration);
        config::ltx2::resolve_stages(options, ltx2::ModelGeneration::ltx25);
        config::ltx2::add_stage_adapters(options, configuration.effective);
        std::vector<std::string> warnings;
        config::ltx2::resolve_adapter_files(options, nullptr, warnings);
        ltx2::GenerateRequest request;
        request.prompt = "a boat";
        request.stage1_sigmas.assign(options.stage1_sigmas.begin(), options.stage1_sigmas.end());
        request.stage2_sigmas.assign(options.stage2_sigmas.begin(), options.stage2_sigmas.end());
        return plan_of(request, ltx2::ModelGeneration::ltx25, nullptr, options);
    };
    const std::string given =
        plan({"--adapter", "style.safetensors", "--draft-steps", "2", "--stage1-sigmas",
              "1,0.95,0.909375,0", "--refiner-steps", "1"});
    KINOMTL_EXPECT(
        given.contains("  Draft: distilled, 3 steps\n") &&
            given.contains("  Refine: distilled, 1 step from 0.909375 (high)\n") &&
            given.contains("  adapters[0]: style.safetensors (stage 1 at 1, step strengths "
                           "[1, 1, 1], stage 2 at 1, step strengths [1])\n") &&
            !given.contains("lv-2step") && !given.contains("lv-1step"),
        "a shared adapter on a custom three-step draft and a one-step refine:\n" + given);
    const std::string recipe =
        plan({"--draft-steps", "4", "--draft", "lv-2step", "--refiner", "sol25-adapter"});
    KINOMTL_EXPECT(recipe.contains("  Draft: lv-2step, 4 steps\n") &&
                       recipe.contains("  Refine: sol25-adapter, 1 step from 0.909375 (high)\n") &&
                       recipe.contains("stage 1 at 1 in window 0.909375:0, "
                                       "step strengths [0, 0, 1, 1]"),
                   "lv-2step's draft and the SoL adapter's refine:\n" + recipe);
    // --refiner lv-1step uses the same refine schedule as the bare one-step shortcut.
    const std::string named = plan({"--refiner", "lv-1step"});
    const std::string stronger = plan({"--refiner", "lv-1step", "--refiner-strength", "0.8"});
    KINOMTL_EXPECT(
        named.contains("  Refine: distilled, 1 step with lv-1step from 0.909375 "
                       "(high)\n") &&
            named.contains("  refiner lv-1step (lv-1step): " + lv_refine.string() + " (") &&
            named.contains("stage 2 at 1, step strengths [1])") &&
            stronger.contains("stage 2 at 0.8, step strengths [0.8])"),
        "lv-1step's refine, as refiner_steps 1's:\n" + named + stronger);
    // Equivalent windows and lists on a file used by both stages.
    const std::string by_step =
        plan({"--draft-steps", "4", "--adapter", "a.safetensors:1:1",
              "--adapter-stage1-sigma-window", "0.909375:0.975", "--adapter-stage2-sigma-window",
              "0.909375:0.825,0.725:0.5@0.5", "--adapter", "b.safetensors:1:1",
              "--adapter-stage1-steps", "0,1,1,0", "--adapter-stage2-steps", "1,0.5,0"});
    KINOMTL_EXPECT(
        by_step.contains("  adapters[0]: a.safetensors (stage 1 at 1 in window 0.975:0.909375, "
                         "step strengths [0, 1, 1, 0], stage 2 at 1 in window "
                         "0.909375:0.825,0.725:0.5@0.5, step strengths [1, 0.5, 0])\n") &&
            by_step.contains("  adapters[1]: b.safetensors (stage 1 at 1, step strengths "
                             "[0, 1, 1, 0], stage 2 at 1, step strengths [1, 0.5, 0])\n"),
        "the authored windows and the applied vectors beside the equivalent lists:\n" + by_step);

    const std::string bare =
        plan({"--draft-steps", "2", "--refiner-steps", "1", "--draft-adapter-step-strengths", "0,1",
              "--refiner-adapter-step-strengths", "0.8"});
    KINOMTL_EXPECT(
        bare.contains("  Draft: distilled, 2 steps with lv-2step\n") &&
            bare.contains("  Refine: distilled, 1 step with lv-1step from 0.909375 (high)\n") &&
            bare.contains("  draft_steps 2 (lv-2step): " + lv_draft.string() + " (") &&
            bare.contains("  refiner_steps 1 (lv-1step): " + lv_refine.string() + " (") &&
            bare.contains("stage 1 at 1, step strengths [0, 1]") &&
            bare.contains("stage 2 at 1, step strengths [0.8])"),
        "the two shortcuts with explicit timing:\n" + bare);
    const std::string direct =
        plan({"--draft-steps", "2", "--refiner-steps", "1", "--draft-adapter", "sol25",
              "--refiner-adapter", "sol25", "--draft-adapter-step-strengths", "0,1",
              "--refiner-adapter-sigma-window", "0.909375:0@0.8"});
    KINOMTL_EXPECT(
        direct.contains("  Draft: distilled, 2 steps\n") &&
            direct.contains("  Refine: distilled, 1 step from 0.909375 (high)\n") &&
            direct.contains("  draft_adapter sol25 (sol25 4gb): " + sol.string() + " (") &&
            direct.contains("  refiner_adapter sol25 (sol25 4gb): " + sol.string() + " (") &&
            direct.contains("stage 1 at 1, step strengths [0, 1]") &&
            direct.contains("stage 2 at 1 in window 0.909375:0@0.8, step strengths [0.8])") &&
            !direct.contains("lv-2step") && !direct.contains("lv-1step"),
        "direct SoL selects the same file for both short stages and shows its own timing:\n" +
            direct);
}

// A chunked run's plan shows the chunk prompts its chunks take (chunk_prompts_taken), each on lines
// of its own with its weighted phrases, and names the rest unused, reading none of their weights,
// so that a malformed phrase in a prompt no chunk reaches stops nothing: 33 frames in chunks of 25
// carrying 17 are two chunks, which take chunk prompt 1, and 25 frames one, which takes none.
void check_chunk_prompts() {
    ltx2::GenerateRequest request;
    request.prompt = "a paper boat";
    request.prompt_weights = true;
    request.frames = 33;
    request.chunks =
        ltx2::GenerateRequest::Chunks{.frames = 25,
                                      .carry_frames = 17,
                                      .blend_frames = 17,
                                      .prompts = {"the boat (drifts:2)", "it sinks (a:128.5)"}};
    std::string two;
    const std::string refused =
        test::thrown([&] { two = plan_of(request, ltx2::ModelGeneration::ltx25, nullptr); });
    KINOMTL_EXPECT(
        refused == "none" && two.contains("Chunk prompt 1 (chunk 2):\nthe boat (drifts:2)\n") &&
            two.contains("Chunk prompt 1 weights: \"drifts\" +2\n") &&
            two.contains("Chunk prompt 2: unused, as no chunk reaches it\n") &&
            !two.contains("Chunk prompt 2 (") && !two.contains("it sinks"),
        "two chunks show chunk prompt 1 and name chunk prompt 2 unused, unread: " + refused + "\n" +
            two);
    request.frames = 25;
    const std::string one = plan_of(request, ltx2::ModelGeneration::ltx25, nullptr);
    KINOMTL_EXPECT(one.contains("Chunk prompts 1 to 2: unused, as no chunk reaches them\n") &&
                       !one.contains("Chunk prompt 1 (") && !one.contains("Chunk prompt 1 weights"),
                   "one chunk shows no chunk prompt and names both unused:\n" + one);

    request.frames = 33;
    request.chunks->prompts.front() = "the boat (drifts:128.5)";
    KINOMTL_EXPECT(test::thrown([&] {
                       (void)plan_of(request, ltx2::ModelGeneration::ltx25, nullptr);
                   }).contains("weight must be at most 128"),
                   "a malformed weighted phrase in a used chunk prompt is refused");
    request.frames = 34;
    const std::string invalid = plan_of(request, ltx2::ModelGeneration::ltx25, nullptr);
    request.chunks->prompts.clear();
    const std::string invalid_without_prompts =
        plan_of(request, ltx2::ModelGeneration::ltx25, nullptr);
    KINOMTL_EXPECT(invalid.contains("Chunks: 25 frames") && !invalid.contains("Chunk prompt 1") &&
                       invalid_without_prompts.contains("Chunks: 25 frames"),
                   "the plan shows the chunk settings of an invalid layout and leaves the "
                   "refusal to the run:\n" +
                       invalid + "\n" + invalid_without_prompts);
}

int main() {
    return test::run("ltx2_console", [] {
        check_connectors();
        check_lines();
        check_image_plan();
        check_plan();
        check_binds();
        check_refiner_plan();
        check_chunk_prompts();
        const test::TemporaryDirectory fixtures;
        check_stages(fixtures.path);
    });
}
