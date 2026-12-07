// `kinomtl`'s options (config/ltx2/options.hpp): its defaults, 1024x576x121 at 24 fps, seed 42,
// auto samplers, every sidecar unset, rank-26 for the feed-forward and the attention projections,
// the transformer's blocks bound once, and audio on; --name VALUE and --name=VALUE, the last given
// winning; --stream-transformer and its --no- form; its four --rank26 values,
// feed-forward turning the projections off, and each boolean's --no- form; a sidecar unset
// following --save-all-sidecars, a set one not, and the PNGs never; the model and output options;
// and the refusals: an unknown option, a positional argument, a missing value, a flag given a
// value, --help, and values KinoMTL does not take. The video decoder and its sharpening, refused
// with the conv decoder (check_video_decoder). Its VAE tiling: auto by default,
// single one tile, custom 256 frames overlapping by 24 unless given, a tile size or an overlap
// alone selecting custom, a tile size beside auto or single refused and an overlap there dropped,
// and the decoder's limits checked. Frame rates are exact; the output directory is --output-dir,
// else KINOMTL_OUTPUT_DIR, else outputs; the default prefix names the generation, the size, the
// frames and the seed. Sparse attention's schedules resolve against each stage's steps
// (check_sparse_attention). An HDR conversion's reference binds with its strength and fit, its
// path's ~ expanded; its audio is off unless asked for; and the stages, unset until the generation
// resolves them, are 1 for an LTX-2.5 conversion and 2 otherwise, one stage beside a draft refused
// once they resolve (check_hdr). A conversion's recipe resolves once the generation is known: a
// run that names no text takes the scene embedding beside the IC-LoRA, a prompt replaces it with a
// warning, a text station without one, and a decode restart resolves it as its run did, its saved
// prompt counted as text, warned about no more; without an adapter that declares the IC-LoRA, the
// one the model files found joins the adapters at strength 1, and none found is refused with
// where it was looked for; native HDR has none, and LTX-2.3's HDR without a reference is refused
// (check_conversion_recipe). Text to audio: its option, its one stage, its prefix and output, and
// its refusals (check_text_to_audio). A chunked run: --chunked alone is 97 frames carrying 25,
// crossfaded over 25 and decoded as chunks; any layout option chunks the run too, the blend
// following the carry unless given; each --chunk-prompts one prompt whole, commas included, and
// --chunk-prompt-files read as prompt files; a reference image with its strength and each chunk's
// bias; chunk prompts without chunks, and both prompt options in one layer, refused; stage 2
// keeps each later chunk's exposure unless --chunk-exposure is off, and auto at a stage-2 or decode
// restart replays the saved run's, off for a run log from before the option (check_chunks).
// With the SDR-to-HDR file found, another adapter that declares LTX-2.5's IC-LoRA, as each of
// Lightricks' does, is the conversion's with a warning naming both files, at a stage-2 restart too;
// the found file named, or a copy by its name, and a decode restart warn of nothing
// (check_conversion_recipe).
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cli/generate_arguments.hpp"
#include "cli/usage.hpp"
#include "config/ltx2/binding.hpp"
#include "config/ltx2/chunks.hpp"
#include "config/ltx2/options.hpp"
#include "config/ltx2/sparse_attention.hpp"
#include "config/user_paths.hpp"
#include "engine/runtime/safetensors.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/hdr_recipe.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/sampling.hpp"
#include "tests/support/files.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

config::ltx2::GenerateOptions parse(std::vector<std::string_view> arguments) {
    return config::ltx2::bind_options(cli::compose_generate(arguments));
}

// What `arguments` throws: "usage", "help", "error" or "" for nothing.
std::string thrown(std::vector<std::string_view> arguments) {
    try {
        parse(std::move(arguments));
    } catch (const cli::UsageError&) {
        return "usage";
    } catch (const cli::HelpRequest&) {
        return "help";
    } catch (const Error&) {
        return "error";
    }
    return "";
}

// The message of the error `arguments` throw, or "none".
std::string message(std::vector<std::string_view> arguments) {
    return test::thrown([&] { parse(std::move(arguments)); });
}

void check_defaults() {
    const config::ltx2::GenerateOptions o = parse({});
    KINOMTL_EXPECT(o.width == 1024 && o.height == 576 && o.frames == 121 && o.fps.numerator == 24 &&
                       o.fps.denominator == 1 && o.seed == 42,
                   "the default size, frames, rate and seed");
    KINOMTL_EXPECT(o.stage1_sampler == config::ltx2::StageSampler::automatic &&
                       o.stage2_sampler == config::ltx2::StageSampler::automatic &&
                       o.rank26_feed_forward && o.rank26_projections && o.generate_audio &&
                       !o.stream_transformer,
                   "auto samplers, rank-26 feed-forward and projections, blocks bound once, and "
                   "audio on");
    KINOMTL_EXPECT(!o.save_latents.value && !o.save_text_conditioning.value &&
                       !o.save_audio_sidecar.value && !o.save_console_log.value &&
                       !o.save_vae_frames && !o.save_all_sidecars && !o.save_frames &&
                       o.output.empty() && o.output_dir.empty() && o.output_prefix.empty() &&
                       o.output_suffix.empty() && !o.prompt.given() &&
                       o.text_conditioning.empty() && !o.verbose && !o.quiet,
                   "nothing saved, named or prompted by default, the console neither verbose nor "
                   "quiet");
    KINOMTL_EXPECT(o.model.hf_home == config::default_hf_home() && !o.model.generation &&
                       o.model.weights.empty() && o.model.transformer.empty(),
                   "the default Hugging Face home, nothing named");
    KINOMTL_EXPECT(!o.save_latents.selected(false) && o.save_latents.selected(true),
                   "an unset sidecar follows save-all");
}

void check_values() {
    const config::ltx2::GenerateOptions o = parse({"--prompt",
                                                   "a cat",
                                                   "--width=768",
                                                   "--height",
                                                   "448",
                                                   "--frames",
                                                   "97",
                                                   "--fps",
                                                   "24000/1001",
                                                   "--seed=7",
                                                   "--stage1-sampler",
                                                   "ancestral",
                                                   "--stage2-sampler=deterministic",
                                                   "--rank26",
                                                   "off",
                                                   "--no-generate-audio",
                                                   "--audio-onset-trim",
                                                   "off",
                                                   "--model-generation",
                                                   "2.3",
                                                   "--weights-path",
                                                   "w",
                                                   "--transformer-path",
                                                   "t",
                                                   "--text-encoder-path",
                                                   "e",
                                                   "--video-vae-path",
                                                   "v",
                                                   "--audio-vae-path",
                                                   "a",
                                                   "--spatial-upscaler-path",
                                                   "u",
                                                   "--hf-home",
                                                   "h",
                                                   "--video-vae",
                                                   "conv",
                                                   "--noise-stream",
                                                   "torch-mps",
                                                   "--output-dir",
                                                   "d",
                                                   "--output-prefix",
                                                   "p",
                                                   "--output-suffix=take 2",
                                                   "--save-frames"});
    KINOMTL_EXPECT(o.prompt.text == "a cat" && o.width == 768 && o.height == 448 &&
                       o.frames == 97 && o.fps.numerator == 24000 && o.fps.denominator == 1001 &&
                       o.seed == 7,
                   "values with a space or =");
    KINOMTL_EXPECT(parse({"--seed", "1", "--seed=7"}).seed == 7 &&
                       parse({"--seeds", "1,2", "--seed", "3"}).seed == 3,
                   "the last seed given wins, one --seed over several --seeds too");
    KINOMTL_EXPECT(o.stage1_sampler == config::ltx2::StageSampler::ancestral &&
                       o.stage2_sampler == config::ltx2::StageSampler::deterministic &&
                       !o.rank26_feed_forward && !o.generate_audio && o.onset.describe() == "off",
                   "samplers by both spellings, rank-26 off, no audio, no onset trim");
    const config::ltx2::GenerateOptions feed_forward = parse({"--rank26", "feed-forward"});
    const config::ltx2::GenerateOptions projections = parse({"--rank26", "projections"});
    const config::ltx2::GenerateOptions all = parse({"--rank26=all"});
    KINOMTL_EXPECT(feed_forward.rank26_feed_forward && !feed_forward.rank26_projections &&
                       !projections.rank26_feed_forward && projections.rank26_projections &&
                       all.rank26_feed_forward && all.rank26_projections && !o.rank26_projections,
                   "--rank26 feed-forward, projections and all");
    KINOMTL_EXPECT(
        parse({"--stream-transformer"}).stream_transformer &&
            !parse({"--stream-transformer", "--no-stream-transformer"}).stream_transformer,
        "--stream-transformer streams the blocks, its --no- form does not");
    KINOMTL_EXPECT(o.model.generation == ltx2::ModelGeneration::ltx23 && o.model.weights == "w" &&
                       o.model.transformer == "t" && o.model.text_encoder == "e" &&
                       o.model.video_vae == "v" && o.model.audio_vae == "a" &&
                       o.model.spatial_upscaler == "u" && o.model.hf_home == "h",
                   "the model options");
    KINOMTL_EXPECT(parse({"--output", "o.mp4"}).output == "o.mp4" && o.output_dir == "d" &&
                       o.output_prefix == "p" && o.output_suffix == "take 2" && o.save_frames,
                   "the output options");
    // A prompt file is read as the configuration is composed: a BOM dropped, \r\n read as \n, the
    // ends stripped.
    test::TemporaryDirectory dir;
    const std::string prompt_path = (dir.path / "p.txt").string();
    std::ofstream(prompt_path, std::ios::binary) << "\xef\xbb\xbf  a dog\r\nruns \n";
    const config::ltx2::GenerateOptions file =
        parse({"--prompt-file", prompt_path, "--prompt-unconditional", "--no-prompt-unconditional",
               "--text-conditioning", "s.safetensors"});
    KINOMTL_EXPECT(file.prompt.text == "a dog\nruns" && !file.prompt.unconditional &&
                       file.text_conditioning == "s.safetensors",
                   "a prompt file read, --no-prompt-unconditional after it, a text station");
    KINOMTL_EXPECT(
        parse({}).noise_backend == NoiseBackend::mlx &&
            parse({"--noise-stream", "torch-mps"}).noise_backend == NoiseBackend::torch_mps,
        "--noise-stream, mlx by default, or torch-mps");
    KINOMTL_EXPECT(parse({}).generated_keyframes == 0 &&
                       parse({"--generated-keyframes", "3"}).generated_keyframes == 3,
                   "--generated-keyframes, 0 by default");
    KINOMTL_EXPECT(!parse({}).mark_first_frame &&
                       parse({"--first-frame-marker", "always"}).mark_first_frame &&
                       !parse({"--first-frame-marker=always", "--first-frame-marker", "with-slots"})
                            .mark_first_frame,
                   "--first-frame-marker, with-slots by default");
    KINOMTL_EXPECT(
        parse({}).model.gemma_variant == ltx2::GemmaVariant::qat &&
            parse({"--gemma-variant", "plain"}).model.gemma_variant == ltx2::GemmaVariant::plain &&
            parse({"--gemma-variant=qat"}).model.gemma_variant == ltx2::GemmaVariant::qat,
        "--gemma-variant, qat by default");
    KINOMTL_EXPECT(
        parse({"--prompt-unconditional"}).prompt.unconditional &&
            parse({"--model-generation", "2.5"}).model.generation == ltx2::ModelGeneration::ltx25 &&
            parse({"--fps", "23.976"}).fps.numerator == 2997 &&
            parse({"--fps", "23.976"}).fps.denominator == 125 &&
            parse({"--fps", "30.0"}).fps.numerator == 30 &&
            parse({"--fps", "30.0"}).fps.denominator == 1,
        "the unconditional prompt, the 2.5 spelling, decimal rates exactly");
}

void check_sidecars() {
    const config::ltx2::GenerateOptions all = parse({"--save-all-sidecars", "--no-save-latents"});
    KINOMTL_EXPECT(all.save_all_sidecars && !all.save_latents.selected(all.save_all_sidecars) &&
                       all.save_text_conditioning.selected(all.save_all_sidecars) &&
                       all.save_audio_sidecar.selected(all.save_all_sidecars) &&
                       all.save_console_log.selected(all.save_all_sidecars) &&
                       !all.save_vae_frames && !all.save_frames,
                   "save-all selects every sidecar not cleared, never the PNGs or the frames file");
    const config::ltx2::GenerateOptions debug =
        parse({"--save-all-sidecars", "--no-save-all-sidecars", "--save-text-conditioning",
               "--save-audio-sidecar", "--save-console-log", "--save-vae-frames", "--save-latents",
               "--save-frames"});
    KINOMTL_EXPECT(!debug.save_all_sidecars && debug.save_text_conditioning.selected(false) &&
                       debug.save_audio_sidecar.selected(false) &&
                       debug.save_console_log.selected(false) && debug.save_vae_frames &&
                       debug.save_latents.selected(false) && debug.save_frames,
                   "save-all cleared, and sidecars chosen one by one");
    const config::ltx2::GenerateOptions off =
        parse({"--save-text-conditioning", "--no-save-text-conditioning", "--no-save-audio-sidecar",
               "--no-save-console-log", "--no-save-vae-frames", "--generate-audio"});
    const config::ltx2::GenerateOptions console = parse({"--verbose", "--quiet", "--no-quiet"});
    KINOMTL_EXPECT(console.verbose && !console.quiet && parse({"--quiet"}).quiet &&
                       !parse({"--verbose", "--no-verbose"}).verbose,
                   "--verbose and --quiet, and their --no- forms");
    KINOMTL_EXPECT(
        !off.save_text_conditioning.selected(true) && !off.save_audio_sidecar.selected(true) &&
            !off.save_console_log.selected(true) && !off.save_vae_frames && off.generate_audio,
        "a cleared sidecar stays off under save-all");
}

void check_refusals() {
    KINOMTL_EXPECT(thrown({"--bogus"}) == "usage" && thrown({"clip"}) == "usage" &&
                       thrown({"--prompt"}) == "usage" && thrown({"--save-latents=1"}) == "usage",
                   "an unknown option, a positional argument, a missing value, a valued flag");
    KINOMTL_EXPECT(thrown({"--help"}) == "help" && thrown({"-h"}) == "help" &&
                       thrown({"--prompt", "--help"}) == "help" &&
                       thrown({"--prompt=--help"}).empty() && thrown({"--", "--help"}) == "usage",
                   "--help and -h before -- ask for the usage, after an option too; a prompt "
                   "that reads --help does not");
    // What the parser refuses, with its usage: a number its type does not read, as std::from_chars
    // reads it, so no plus sign, underscore or space; a choice it does not list; a seed outside 64
    // unsigned bits.
    for (const std::vector<std::string_view>& values :
         std::vector<std::vector<std::string_view>>{{"--seed", "-1"},
                                                    {"--seed", "4.2"},
                                                    {"--seed", "+5"},
                                                    {"--width", "768.0"},
                                                    {"--width", "+768"},
                                                    {"--width", "7_68"},
                                                    {"--width", " 768"},
                                                    {"--fps", "2_4"},
                                                    {"--fps", "twenty"},
                                                    {"--fps", "."},
                                                    {"--stage1-sampler", "euler"},
                                                    {"--noise-stream", "cpu"},
                                                    {"--rank26", "on"},
                                                    {"--model-generation", "2"},
                                                    {"--gemma-variant", "qat4"},
                                                    {"--first-frame-marker", "never"},
                                                    {"--vae-tiling", "spatial"}}) {
        KINOMTL_EXPECT(
            thrown(values) == "usage",
            std::string(values[0]) + " " + std::string(values[1]) + " is refused with the usage");
    }
    // What the configuration refuses: a value out of its field's range or grammar.
    for (const std::vector<std::string_view>& values :
         std::vector<std::vector<std::string_view>>{{"--width", "0"},
                                                    {"--frames", "-1"},
                                                    {"--fps", "0"},
                                                    {"--fps", "1/0"},
                                                    {"--generated-keyframes", "-1"},
                                                    {"--audio-onset-trim", "soon"}}) {
        KINOMTL_EXPECT(thrown(values) == "error",
                       std::string(values[0]) + " " + std::string(values[1]) + " is refused");
    }
}

// --hdr: what an HDR run's EXRs hold, and the HEIC stills, bound; the record rules that keep an HDR
// run to EXR images, never a prompt alone, and to HDR frames, each refusal by its message.
void check_hdr() {
    const config::ltx2::GenerateOptions sdr = parse({});
    KINOMTL_EXPECT(!sdr.hdr && !sdr.save_hdr_heic_frames, "an SDR run by default");
    const config::ltx2::GenerateOptions codes =
        parse({"--hdr", "ACESCCT", "--image", "plate.exr", "--save-hdr-heic-frames"});
    KINOMTL_EXPECT(codes.hdr == ltx2::HdrAuthoring::acescct && codes.save_hdr_heic_frames,
                   "--hdr ACESCCT and --save-hdr-heic-frames are bound");
    KINOMTL_EXPECT(
        parse({"--hdr", "SRGB_LINEAR", "--image", "plate.exr"}).hdr ==
                ltx2::HdrAuthoring::srgb_linear &&
            parse({"--hdr", "ACESCG", "--image", "Plate.EXR"}).hdr == ltx2::HdrAuthoring::acescg,
        "--hdr SRGB_LINEAR and ACESCG are bound, an upper-case extension an EXR's");
    KINOMTL_EXPECT(thrown({"--hdr", "BT2020"}) == "usage", "--hdr takes its three choices");
    struct Case {
        std::vector<std::string_view> arguments;
        std::string_view saying;
    };
    for (const Case& c : std::vector<Case>{
             {{"--hdr", "SRGB_LINEAR"}, "a run from a prompt alone stays SDR"},
             {{"--hdr", "SRGB_LINEAR", "--image", "plate.exr", "--image", "still.png@8"},
              "still.png is not one"},
             {{"--image", "plate.exr"}, "EXR conditioning requires an explicit --hdr"},
             {{"--hdr", "ACESCG", "--image", "plate.exr", "--save-vae-frames"},
              "save_vae_frames writes SDR PNGs"},
             {{"--save-hdr-heic-frames"}, "it needs --hdr"},
             {{"--hdr-reference", "clip.mp4"}, "hdr_reference requires an explicit HDR"},
             {{"--hdr-reference-fit", "crop"}, "hdr_reference_fit needs hdr_reference"},
             {{"--frozen-video-fit", "crop"}, "frozen_video_fit needs frozen_video"},
             {{"--hdr", "ACESCCT", "--hdr-reference", "clip.mp4", "--model-generation", "2.5",
               "--stop-after", "stage-1"},
              "stages 1 runs stage 1 alone at the output size"}}) {
        KINOMTL_EXPECT(
            message(c.arguments).find(c.saying) != std::string::npos,
            "refused, saying \"" + std::string(c.saying) + "\": " + message(c.arguments));
    }

    // A conversion: its reference with its strength and fit, its audio off unless asked for.
    const config::ltx2::GenerateOptions converted =
        parse({"--hdr", "ACESCCT", "--hdr-reference", "~/clip.mp4", "--hdr-reference-strength",
               "0.5", "--hdr-reference-fit", "crop"});
    KINOMTL_EXPECT(converted.hdr_reference &&
                       converted.hdr_reference->path == config::expand_user("~/clip.mp4") &&
                       converted.hdr_reference->strength == 0.5 &&
                       converted.hdr_reference->fit == ltx2::ReferenceFit::crop &&
                       !converted.generate_audio,
                   "the reference, its strength and its fit bound, the audio off");
    const config::ltx2::GenerateOptions padded =
        parse({"--hdr", "ACESCCT", "--hdr-reference", "clip.mp4", "--generate-audio"});
    KINOMTL_EXPECT(padded.hdr_reference->strength == 1.0 &&
                       padded.hdr_reference->fit == ltx2::ReferenceFit::pad &&
                       padded.generate_audio && !sdr.hdr_reference && sdr.generate_audio,
                   "strength 1 and pad by default; audio on when asked for, and for other runs");

    // The stages: unset until the generation resolves them.
    const auto stages = [](config::ltx2::GenerateOptions options,
                           ltx2::ModelGeneration generation) {
        config::ltx2::resolve_stages(options, generation);
        return *options.stages;
    };
    KINOMTL_EXPECT(
        !converted.stages && stages(converted, ltx2::ModelGeneration::ltx25) == 1 &&
            stages(converted, ltx2::ModelGeneration::ltx23) == 2 &&
            stages(sdr, ltx2::ModelGeneration::ltx25) == 2 &&
            stages(parse({"--hdr", "ACESCCT", "--hdr-reference", "clip.mp4", "--stages", "2"}),
                   ltx2::ModelGeneration::ltx25) == 2,
        "one stage for an LTX-2.5 conversion, two otherwise, a given count kept");
    const auto conversion =
        parse({"--hdr", "ACESCCT", "--hdr-reference", "clip.mp4", "--height", "544"});
    KINOMTL_EXPECT(stages(conversion, ltx2::ModelGeneration::ltx25) == 1 &&
                       test::thrown([&] {
                           stages(conversion, ltx2::ModelGeneration::ltx23);
                       }).contains("multiples of 64"),
                   "the size follows the stage count when the model files resolve it");
    config::ltx2::GenerateOptions draft =
        parse({"--hdr", "ACESCCT", "--hdr-reference", "clip.mp4", "--stop-after", "stage-1"});
    KINOMTL_EXPECT(test::thrown([&] {
                       config::ltx2::resolve_stages(draft, ltx2::ModelGeneration::ltx25);
                   }).starts_with("stages 1 runs stage 1 alone at the output size") &&
                       stages(draft, ltx2::ModelGeneration::ltx23) == 2,
                   "a draft of an LTX-2.5 conversion, refused once its one stage resolves");
}

void check_conversion_recipe() {
    const test::TemporaryDirectory directory;
    const std::filesystem::path adapter = directory.path / "ic.safetensors";
    const std::vector<float> values = {0.0f, 0.0f};
    runtime::write_safetensors(adapter, nullptr,
                               std::vector<runtime::TensorData>{
                                   {"diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight",
                                    runtime::DType::f32,
                                    {1, 2},
                                    std::as_bytes(std::span(values))}},
                               {{"reference_downscale_factor", "1"}});
    const std::filesystem::path scene = directory.path / "ic-scene-emb.safetensors";
    test::touch(scene);
    const std::string adapter_text = adapter.string();
    const auto converted = [&](std::vector<std::string_view> extra) {
        std::vector<std::string_view> arguments = {"--hdr",    "ACESCCT",   "--hdr-reference",
                                                   "clip.mp4", "--adapter", adapter_text};
        arguments.insert(arguments.end(), extra.begin(), extra.end());
        config::ltx2::GenerateOptions options = parse(arguments);
        config::ltx2::resolve_stages(options, ltx2::ModelGeneration::ltx25);
        return options;
    };
    const auto resolved = [](config::ltx2::GenerateOptions& options,
                             ltx2::ModelGeneration generation, std::vector<std::string>& warnings,
                             const std::filesystem::path& found = {}) {
        ltx2::ModelFiles files;
        files.generation = generation;
        files.hdr_adapter = found;
        return config::ltx2::resolve_conversion(options, files, warnings);
    };

    std::vector<std::string> warnings;
    config::ltx2::GenerateOptions plain = converted({});
    const std::optional<ltx2::HdrConversion> recipe =
        resolved(plain, ltx2::ModelGeneration::ltx25, warnings);
    KINOMTL_EXPECT(recipe && recipe->producer == ltx2::kLtx25HdrProducer && recipe->stages == 1 &&
                       recipe->scene_embedding == scene && plain.text_conditioning == scene &&
                       warnings.empty(),
                   "a conversion that names no text takes the scene embedding as its text");
    config::ltx2::GenerateOptions prompted = converted({"--prompt", "a cat"});
    const std::optional<ltx2::HdrConversion> with_prompt =
        resolved(prompted, ltx2::ModelGeneration::ltx25, warnings);
    KINOMTL_EXPECT(with_prompt && with_prompt->scene_embedding.empty() &&
                       prompted.text_conditioning.empty() && warnings.size() == 1 &&
                       warnings.front().starts_with("The prompt replaces the HDR IC-LoRA's scene "
                                                    "embedding"),
                   "a prompt replaces the scene embedding, with a warning");
    warnings.clear();
    config::ltx2::GenerateOptions stationed =
        converted({"--text-conditioning", "station.safetensors"});
    const std::optional<ltx2::HdrConversion> with_station =
        resolved(stationed, ltx2::ModelGeneration::ltx25, warnings);
    KINOMTL_EXPECT(with_station && with_station->scene_embedding.empty() &&
                       stationed.text_conditioning == "station.safetensors" && warnings.empty(),
                   "a text station replaces it without one");

    // A decode restart resolves the recipe as its run did, from the saved run's adapters.
    config::ltx2::RestartPlan decode;
    decode.stage = "decode";
    config::ltx2::GenerateOptions restarted = converted({});
    restarted.restart = decode;
    const std::optional<ltx2::HdrConversion> again =
        resolved(restarted, ltx2::ModelGeneration::ltx25, warnings);
    config::ltx2::GenerateOptions saved_prompt = converted({});
    saved_prompt.restart = decode;
    saved_prompt.prompt.text = "a cat";
    const std::optional<ltx2::HdrConversion> prompted_again =
        resolved(saved_prompt, ltx2::ModelGeneration::ltx25, warnings);
    saved_prompt.prompt.text = "";
    const std::optional<ltx2::HdrConversion> empty_prompt =
        resolved(saved_prompt, ltx2::ModelGeneration::ltx25, warnings);
    KINOMTL_EXPECT(again && again->scene_embedding == scene && prompted_again &&
                       prompted_again->scene_embedding.empty() && empty_prompt &&
                       empty_prompt->scene_embedding == scene && warnings.empty(),
                   "a decode restart's recipe: its run's scene embedding, or its saved prompt's "
                   "text, an empty prompt none, warned about no more");

    // Without --adapter, the IC-LoRA the model files found, at strength 1, its scene embedding
    // beside it; none found is refused with where it was looked for.
    config::ltx2::GenerateOptions bare = parse({"--hdr", "ACESCCT", "--hdr-reference", "clip.mp4"});
    config::ltx2::resolve_stages(bare, ltx2::ModelGeneration::ltx25);
    KINOMTL_EXPECT(bare.model.hdr && bare.model.hdr_reference,
                   "a conversion's model files look for its IC-LoRA");
    const std::optional<ltx2::HdrConversion> found =
        resolved(bare, ltx2::ModelGeneration::ltx25, warnings, adapter);
    KINOMTL_EXPECT(found && found->found && found->adapter == 0 && bare.adapters.size() == 1 &&
                       bare.adapters.front().path == adapter &&
                       bare.adapters.front().strength_for_stage(1) == 1.0 &&
                       bare.text_conditioning == scene,
                   "the found IC-LoRA joins the adapters at strength 1, its scene embedding "
                   "the text");
    // Another IC-LoRA that declares the factor, as each of Lightricks' does, is taken as the HDR
    // IC-LoRA, with a warning that names it and the file the run found; the found file named, at
    // its path or by its name in another folder, takes none.
    const std::filesystem::path deblur =
        directory.path / "deblur" / "ltx-2.5-22b-ic-lora-deblur-0.9.safetensors";
    std::filesystem::create_directories(deblur.parent_path());
    runtime::write_safetensors(deblur, nullptr,
                               std::vector<runtime::TensorData>{
                                   {"diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight",
                                    runtime::DType::f32,
                                    {1, 2},
                                    std::as_bytes(std::span(values))}},
                               {{"model_version", "2.5"}, {"reference_downscale_factor", "1"}});
    const std::filesystem::path copy = directory.path / "copy" / adapter.filename();
    std::filesystem::create_directories(copy.parent_path());
    std::filesystem::copy_file(adapter, copy);
    const auto named = [&](const std::filesystem::path& path,
                           std::optional<config::ltx2::RestartPlan> restart = std::nullopt,
                           std::vector<std::string_view> extra = {}) {
        const std::string text = path.string();
        std::vector<std::string_view> arguments = {
            "--hdr",     "ACESCCT", "--hdr-reference",     "clip.mp4",
            "--adapter", text,      "--text-conditioning", "station.safetensors"};
        arguments.insert(arguments.end(), extra.begin(), extra.end());
        config::ltx2::GenerateOptions options = parse(arguments);
        config::ltx2::resolve_stages(options, ltx2::ModelGeneration::ltx25);
        options.restart = std::move(restart);
        std::vector<std::string> said;
        const std::optional<ltx2::HdrConversion> taken =
            resolved(options, ltx2::ModelGeneration::ltx25, said, adapter);
        KINOMTL_EXPECT(taken && !taken->found && taken->adapter_path == path,
                       "the named IC-LoRA is the conversion's: " + text);
        return said;
    };
    const std::vector<std::string> other = named(deblur);
    KINOMTL_EXPECT(
        other.size() == 1 &&
            other.front() == "Adapter " + deblur.string() +
                                 " declares reference_downscale_factor, as each of Lightricks' "
                                 "LTX-2.5 IC-LoRAs does, so this conversion takes it as its HDR "
                                 "IC-LoRA in place of the SDR-to-HDR file the run found, " +
                                 adapter.string() +
                                 "; leave the adapter out to convert with that file",
        "another declaring IC-LoRA, warned about with both files: " +
            (other.empty() ? std::string("none") : other.front()));
    KINOMTL_EXPECT(named(adapter).empty() && named(copy).empty(),
                   "the found file named, or a copy by its name, warns of nothing");
    // A stage-2 restart runs the conversion again, refining its one stage at twice the size in two
    // stages, as the restart's saved configuration gives them, so it warns as its run did; a
    // decode restart denoises nothing and warns of nothing.
    config::ltx2::RestartPlan stage2;
    stage2.stage = "stage-2";
    const std::vector<std::string> refined = named(deblur, stage2, {"--stages", "2"});
    KINOMTL_EXPECT(refined == other && named(deblur, decode).empty(),
                   "a stage-2 restart warns as its run did, a decode restart of nothing: " +
                       (refined.empty() ? std::string("none") : refined.front()));

    config::ltx2::GenerateOptions unfound =
        parse({"--hdr", "ACESCCT", "--hdr-reference", "clip.mp4"});
    config::ltx2::resolve_stages(unfound, ltx2::ModelGeneration::ltx25);
    KINOMTL_EXPECT(
        test::thrown([&] { resolved(unfound, ltx2::ModelGeneration::ltx25, warnings); })
            .ends_with("Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR; name its file with --adapter "
                       "PATH, or download it with its scene embedding: `hf download "
                       "Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR "
                       "ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors "
                       "ltx-2.5-22b-ic-lora-sdr-to-hdr-scene-emb.safetensors` (or by hand from "
                       "https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR)"),
        "no IC-LoRA named or found, refused with the download of it and its scene embedding");

    config::ltx2::GenerateOptions native = parse({"--hdr", "ACESCCT", "--image", "plate.exr"});
    KINOMTL_EXPECT(!resolved(native, ltx2::ModelGeneration::ltx25, warnings),
                   "native HDR has no conversion recipe");
    config::ltx2::GenerateOptions ltx23 =
        parse({"--hdr", "ACESCCT", "--image", "plate.exr", "--adapter", adapter_text});
    KINOMTL_EXPECT(test::thrown([&] { resolved(ltx23, ltx2::ModelGeneration::ltx23, warnings); })
                       .starts_with("LTX-2.3 HDR requires a LoRA that explicitly declares "
                                    "hdr_transform=logc3; it was not found"),
                   "LTX-2.3's HDR is a conversion, and its IC-LoRA declares logc3");
}

void check_tiling() {
    const auto tiled = [](std::vector<std::string_view> arguments) {
        ltx2::VideoDecodeOptions options;
        parse(std::move(arguments)).vae_tiling.apply(options);
        return options;
    };
    const auto refused = [&](std::vector<std::string_view> arguments) {
        try {
            tiled(std::move(arguments));
        } catch (const Error&) {
            return true;
        }
        return false;
    };
    const ltx2::VideoDecodeOptions defaults;
    const ltx2::VideoDecodeOptions automatic = tiled({});
    KINOMTL_EXPECT(!automatic.tile_frames && automatic.overlap_frames == defaults.overlap_frames,
                   "auto by default: KinoMTL's plan and overlap");
    KINOMTL_EXPECT(tiled({"--vae-tiling", "single"}).tile_frames == 0, "single: one tile");
    const ltx2::VideoDecodeOptions custom = tiled({"--vae-tiling", "custom"});
    KINOMTL_EXPECT(custom.tile_frames == 256 && custom.overlap_frames == 24,
                   "custom: 256 frames overlapping by 24");
    const ltx2::VideoDecodeOptions tile = tiled({"--vae-temporal-tile-frames", "128"});
    KINOMTL_EXPECT(tile.tile_frames == 128 && tile.overlap_frames == 24,
                   "a tile size alone selects custom");
    const ltx2::VideoDecodeOptions overlap = tiled({"--vae-temporal-overlap-frames=8"});
    KINOMTL_EXPECT(overlap.tile_frames == 256 && overlap.overlap_frames == 8,
                   "an overlap alone selects custom");
    const ltx2::VideoDecodeOptions dropped =
        tiled({"--vae-tiling", "auto", "--vae-temporal-overlap-frames", "16"});
    KINOMTL_EXPECT(!dropped.tile_frames && dropped.overlap_frames == defaults.overlap_frames,
                   "an overlap beside auto is dropped");
    KINOMTL_EXPECT(refused({"--vae-temporal-tile-frames", "0"}),
                   "custom tiles of 0 frames, no tile size, refused");
    KINOMTL_EXPECT(refused({"--vae-tiling", "auto", "--vae-temporal-tile-frames", "128"}) &&
                       refused({"--vae-tiling", "single", "--vae-temporal-tile-frames", "128"}),
                   "a tile size beside auto or single is refused");
    KINOMTL_EXPECT(
        refused({"--vae-temporal-tile-frames", "8", "--vae-temporal-overlap-frames", "0"}) &&
            refused({"--vae-temporal-tile-frames", "20"}) &&
            refused({"--vae-temporal-overlap-frames", "12"}) &&
            refused({"--vae-temporal-tile-frames", "32", "--vae-temporal-overlap-frames", "32"}) &&
            !refused({"--vae-temporal-tile-frames", "16", "--vae-temporal-overlap-frames", "8"}),
        "tiles of 16 frames and up in eights, overlaps in eights below the tile");
}

// --video-vae and the diffusion decoder's sharpening: the conv decoder, unsharpened, by default;
// the decoder into the model files' request and the sharpening bound; each value's range; and
// sharpening refused with the conv decoder, a radius alone not, since it sharpens nothing.
void check_video_decoder() {
    const config::ltx2::GenerateOptions defaults = parse({});
    KINOMTL_EXPECT(defaults.model.video_decoder == ltx2::VideoDecoderKind::conv &&
                       defaults.diffusion_decode.sharpen == 0.0 &&
                       defaults.diffusion_decode.sharpen_radius == 2.0,
                   "the conv decoder by default, the sharpening off at radius 2");
    const config::ltx2::GenerateOptions diffusion =
        parse({"--video-vae", "diffusion", "--vae-sharpen", "0.5", "--vae-sharpen-radius", "3.5"});
    KINOMTL_EXPECT(diffusion.model.video_decoder == ltx2::VideoDecoderKind::diffusion &&
                       diffusion.diffusion_decode.sharpen == 0.5 &&
                       diffusion.diffusion_decode.sharpen_radius == 3.5,
                   "the diffusion decoder and its sharpening, bound");
    KINOMTL_EXPECT(
        parse({"--video-vae", "diffusion", "--vae-sharpen", "10", "--vae-sharpen-radius", "8"})
                    .diffusion_decode.sharpen == 10.0 &&
            parse({"--vae-sharpen-radius", "0.25"}).diffusion_decode.sharpen_radius == 0.25,
        "the largest amount and radius, and a radius beside the conv decoder");
    for (const std::vector<std::string_view>& values : std::vector<std::vector<std::string_view>>{
             {"--video-vae", "diffusion", "--vae-sharpen", "10.5"},
             {"--video-vae", "diffusion", "--vae-sharpen", "-1"},
             {"--video-vae", "diffusion", "--vae-sharpen-radius", "0"},
             {"--video-vae", "diffusion", "--vae-sharpen-radius", "8.5"},
             {"--video-vae", "spatial"}}) {
        KINOMTL_EXPECT(thrown(values) != "", std::string(values[values.size() - 2]) + " " +
                                                 std::string(values.back()) + " is refused");
    }
    const std::string conv = message({"--vae-sharpen", "0.5"});
    KINOMTL_EXPECT(conv.contains("vae_sharpen, 0.5, sharpens the diffusion decoder's context, and "
                                 "the conv decoder decodes this run: decode with --video-vae "
                                 "diffusion, or leave vae_sharpen at 0"),
                   "sharpening with the conv decoder, refused by its message: " + conv);
    KINOMTL_EXPECT(message({"--video-vae", "conv", "--vae-sharpen", "1"}).contains("vae_sharpen, "),
                   "sharpening with the conv decoder named, refused");
}

void check_names() {
    const char* saved = std::getenv("KINOMTL_OUTPUT_DIR");
    const std::string previous = saved != nullptr ? saved : "";
    setenv("KINOMTL_OUTPUT_DIR", "/kino/out", 1);
    KINOMTL_EXPECT(output_directory(parse({})) == "/kino/out" &&
                       output_directory(parse({"--output-dir", "mine"})) == "mine",
                   "KINOMTL_OUTPUT_DIR, which --output-dir overrides");
    unsetenv("KINOMTL_OUTPUT_DIR");
    KINOMTL_EXPECT(output_directory(parse({})) == "outputs", "outputs without either");
    if (saved != nullptr) {
        setenv("KINOMTL_OUTPUT_DIR", previous.c_str(), 1);
    }
    KINOMTL_EXPECT(config::ltx2::default_output_prefix(ltx2::ModelGeneration::ltx25, 1024, 576, 721,
                                                       42) == "ltx25_1024x576x721_s42" &&
                       config::ltx2::default_output_prefix(ltx2::ModelGeneration::ltx23, 768, 448,
                                                           121, 7) == "ltx23_768x448x121_s7",
                   "the default prefix: the generation, the size, the frames and the seed");
    KINOMTL_EXPECT(resolve_sampler(config::ltx2::StageSampler::automatic,
                                   ltx2::ModelGeneration::ltx25) == Sampler::ancestral &&
                       resolve_sampler(config::ltx2::StageSampler::automatic,
                                       ltx2::ModelGeneration::ltx23) == Sampler::euler &&
                       resolve_sampler(config::ltx2::StageSampler::deterministic,
                                       ltx2::ModelGeneration::ltx25) == Sampler::euler &&
                       resolve_sampler(config::ltx2::StageSampler::ancestral,
                                       ltx2::ModelGeneration::ltx23) == Sampler::ancestral,
                   "auto is each generation's published sampler; deterministic is Euler");
    KINOMTL_EXPECT(config::ltx2::sampler_name(Sampler::euler) == "deterministic" &&
                       config::ltx2::sampler_name(Sampler::ancestral) == "ancestral",
                   "the samplers' names");
}

// Sparse attention: both stages dense by default, layer 0 kept dense and routing the refinement;
// each stage's schedule resolved against its steps, one entry a step, one for every step, steps by
// number, the others dense, or auto, stage 2's alone, on three steps only; the plan's text; and the
// refusals, each naming its option.
void check_sparse_attention() {
    using Taus = std::vector<std::optional<double>>;
    const std::optional<double> dense;
    const config::ltx2::GenerateOptions o = parse({});
    KINOMTL_EXPECT((o.stage1_sparse_attention.taus == Taus(8, dense) &&
                    o.stage2_sparse_attention.taus == Taus(3, dense) &&
                    !o.stage1_sparse_attention.active() && !o.stage2_sparse_attention.active() &&
                    o.stage1_sparse_attention.dense_layers == std::vector<std::int64_t>{0} &&
                    o.stage2_sparse_attention.refinement.error_routing &&
                    !o.stage2_sparse_attention.refinement.first_order),
                   "dense stages by default, layer 0 dense and the routing refinement");
    const config::ltx2::GenerateOptions given =
        parse({"--stage1-sparse-attention", "1,1.25,dense,dense,dense,dense,dense,1.5",
               "--stage2-sparse-attention", "auto", "--stage1-dense-layers", "0,46-47",
               "--stage2-dense-layers", "none", "--sparse-attention-refinement", "all"});
    const ltx2::StageSparseAttention& one = given.stage1_sparse_attention;
    const ltx2::StageSparseAttention& two = given.stage2_sparse_attention;
    KINOMTL_EXPECT((one.taus == Taus{1.0, 1.25, dense, dense, dense, dense, dense, 1.5} &&
                    one.dense_layers == std::vector<std::int64_t>{0, 46, 47} &&
                    two.taus == Taus{1.0, 1.25, 1.5} && two.dense_layers.empty() &&
                    one.refinement.error_routing && one.refinement.first_order &&
                    two.refinement == one.refinement),
                   "a tau or dense a step, auto, layers and ranges, none, and the refinement");
    KINOMTL_EXPECT(
        config::ltx2::sparse_attention_text(one) ==
                "1, 1.25, dense, dense, dense, dense, dense, 1.5; dense layers 0,46-47; "
                "refinement all" &&
            config::ltx2::sparse_attention_text(
                parse({"--stage2-sparse-attention", "auto", "--sparse-attention-refinement", "off"})
                    .stage2_sparse_attention) == "1, 1.25, 1.5; dense layers 0",
        "the plan's text: each step's tau or dense, the dense layers, and a refinement but off");
    KINOMTL_EXPECT(
        (parse({"--stage1-sparse-attention", "2-3=1.5,8=1"}).stage1_sparse_attention.taus ==
             Taus{dense, 1.5, 1.5, dense, dense, dense, dense, 1.0} &&
         parse({"--stage2-sparse-attention", "1.5", "--stage2-sigmas", "0.9,0.7,0.5,0.25,0"})
                 .stage2_sparse_attention.taus == Taus(4, 1.5)),
        "steps by number, the others dense; one tau for every step of given sigmas");
    for (const auto& [arguments, expected] :
         std::vector<std::pair<std::vector<std::string_view>, std::string>>{
             {{"--stage1-sparse-attention", "auto"},
              "stage1_sparse_attention: \"auto\" is Sol-Engine's stage-2 schedule; stage 1 takes "
              "taus or \"dense\""},
             {{"--stage2-sparse-attention", "auto", "--stage2-sigmas", "0.9,0.5,0"},
              "stage2_sparse_attention: \"auto\" sets the taus of the distilled three-step stage "
              "2 (1, 1.25 and 1.5), but the stage runs 2 steps; write the taus out"},
             {{"--stage2-sparse-attention", "1,1"},
              "stage2_sparse_attention lists 2 steps, but the stage runs 3; give one entry per "
              "step or a single entry for every step"},
             {{"--stage1-sparse-attention", "9=1"},
              "stage1_sparse_attention names step 9, but the stage runs 8 steps"},
             {{"--stage2-sparse-attention", "1,inf,1"},
              "--stage2-sparse-attention: a step takes a finite tau or dense, not inf"},
             {{"--stage2-dense-layers", "48"},
              "--stage2-dense-layers: dense layers run from 0 to 47, in increasing ranges, not "
              "48"}}) {
        const std::string error = message(arguments);
        KINOMTL_EXPECT(
            error.find(expected) != std::string::npos,
            std::string(arguments[0]) + " " + std::string(arguments[1]) + " is refused: " + error);
    }
}

}  // namespace

// Text to audio, --no-generate-video: the video off, the audio on, its stages 1 once they resolve,
// whatever the generation; its default prefix names the generation, the frames and the seed; and
// an exact output its M4A, an .mp4 refused for it and an .m4a for a run with video. Each refusal
// by its message, wherever an option asks for what it lacks, adain at any factor among them;
// the same options at their defaults, as a run's records write them, the options that only shape
// the video and the refiner's, kept without effect while it is distilled, are accepted.
void check_text_to_audio() {
    const config::ltx2::GenerateOptions plain = parse({});
    config::ltx2::GenerateOptions o = parse({"--no-generate-video"});
    KINOMTL_EXPECT(plain.generate_video && !o.generate_video && o.generate_audio && !o.stages,
                   "--no-generate-video turns the video off and leaves the audio on");
    config::ltx2::resolve_stages(o, ltx2::ModelGeneration::ltx25);
    config::ltx2::GenerateOptions older = parse({"--no-generate-video"});
    config::ltx2::resolve_stages(older, ltx2::ModelGeneration::ltx23);
    KINOMTL_EXPECT(o.stages == 1 && older.stages == 1, "text to audio is one stage");
    KINOMTL_EXPECT(config::ltx2::default_audio_prefix(ltx2::ModelGeneration::ltx25, 121, 7) ==
                       "ltx25_audio_121_s7",
                   "a text-to-audio run's default prefix: the generation, the frames, the seed");
    KINOMTL_EXPECT(parse({"--no-generate-video", "--output", "rain.m4a"}).output == "rain.m4a",
                   "a text-to-audio run's exact output is its M4A");
    KINOMTL_EXPECT(
        message({"--no-generate-video", "--output", "rain.mp4"})
                .contains("output names a text-to-audio run's M4A (generate_video = false): end it "
                          "in .m4a, not .mp4") &&
            message({"--output", "rain.m4a"})
                .contains("output names the MP4 of a run with video: end it in .mp4"),
        "an exact output that is not the run's own file is refused");
    const std::vector<std::pair<std::vector<std::string_view>, std::string>> refusals = {
        {{"--no-generate-audio"}, "generate_audio = false leaves nothing to generate"},
        {{"--image", "a.png"}, "images condition video frames"},
        {{"--first-frame-mode", "guide"}, "first_frame_mode guide guides the video's first frame"},
        {{"--first-frame-marker", "always"}, "first_frame_marker always marks the video's first"},
        {{"--generated-keyframes", "1"}, "generated_keyframes adds generated video frames"},
        {{"--hdr", "ACESCCT"}, "hdr makes the video HDR"},
        {{"--refiner", "sol25"}, "refiner sol25 runs stage 2 in place of the run's transformer"},
        {{"--stage2-sigmas", "0.9,0"}, "stage2_sigmas sets stage 2's schedule"},
        {{"--stage2-sampler", "ancestral"}, "stage2_sampler sets stage 2's sampler"},
        {{"--refiner-audio", "frozen"}, "refiner_audio sets stage 2's audio"},
        {{"--refiner-audio", "isolated"}, "refiner_audio sets stage 2's audio"},
        {{"--stage2-sparse-attention", "auto"}, "stage2_sparse_attention makes stage 2's video"},
        {{"--adain", "0"},
         "adain restyles stage 2's upscaled latent, and a text-to-audio run "
         "(generate_video = false) has no stage 2"},
        {{"--stages", "2"}, "stages 2 runs a stage 2"},
        {{"--stop-after", "stage-1"}, "stop_after stage-1 makes a draft of a run with video"},
        {{"--stage1-sparse-attention", "1"}, "stage1_sparse_attention makes the video's"},
        {{"--save-vae-frames"}, "save_vae_frames writes the decoded video's frames"},
        {{"--save-frames"}, "save_frames writes the decoded video's frames"}};
    for (const auto& [arguments, saying] : refusals) {
        std::vector<std::string_view> args = {"--no-generate-video"};
        args.insert(args.end(), arguments.begin(), arguments.end());
        const std::string refused = message(args);
        KINOMTL_EXPECT(refused.contains(saying) &&
                           (refused.contains("a text-to-audio run (generate_video = false)") ||
                            refused.contains("in a text-to-audio run (generate_video = false)")),
                       std::string(arguments.front()) + " with text to audio is refused, saying " +
                           saying + ": " + refused);
    }
    KINOMTL_EXPECT(thrown({"--no-generate-video",
                           "--first-frame-mode",
                           "anchor",
                           "--first-frame-marker",
                           "with-slots",
                           "--stage2-sampler",
                           "auto",
                           "--stage1-sparse-attention",
                           "dense",
                           "--stop-after",
                           "decode",
                           "--stages",
                           "1",
                           "--refiner",
                           "distilled",
                           "--refiner-text",
                           "run",
                           "--refiner-noise",
                           "high",
                           "--refiner-audio",
                           "auto",
                           "--generated-keyframes",
                           "0",
                           "--width",
                           "768",
                           "--height",
                           "448",
                           "--video-vae",
                           "diffusion",
                           "--vae-tiling",
                           "single",
                           "--encode-quality",
                           "0.9",
                           "--rank26",
                           "off"})
                       .empty(),
                   "the same options at their defaults, those that shape only the video, and the "
                   "refiner's path, text and noise, which a distilled refiner takes none of, are "
                   "accepted with text to audio");
}

void check_chunks() {
    using kinomtl::ltx2::ChunkDecode;
    KINOMTL_EXPECT(!parse({}).chunks && parse({}).images.empty(),
                   "a run is one pass, without a reference image, by default");
    const config::ltx2::GenerateOptions chunked = parse({"--chunked"});
    KINOMTL_EXPECT(chunked.chunks && chunked.chunks->frames == 97 &&
                       chunked.chunks->carry_frames == 25 && chunked.chunks->blend_frames == 25 &&
                       chunked.chunks->decode == ChunkDecode::chunks &&
                       chunked.chunks->prompts.empty(),
                   "--chunked is 97 frames carrying 25, crossfaded over 25, decoded as chunks");
    const config::ltx2::GenerateOptions layout =
        parse({"--chunk-frames", "113", "--chunk-carry-frames", "17", "--chunk-decode", "whole"});
    KINOMTL_EXPECT(layout.chunks && layout.chunks->frames == 113 &&
                       layout.chunks->carry_frames == 17 && layout.chunks->blend_frames == 17 &&
                       layout.chunks->decode == ChunkDecode::whole,
                   "a layout option chunks the run, the blend following the carry");
    const config::ltx2::GenerateOptions cut = parse({"--chunk-blend-frames", "0"});
    KINOMTL_EXPECT(
        cut.chunks && cut.chunks->blend_frames == 0 && !parse({"--chunked", "--no-chunked"}).chunks,
        "a blend of 0 chunks the run as a cut; --no-chunked undoes --chunked");
    const config::ltx2::GenerateOptions prompted = parse(
        {"--chunked", "--chunk-prompts", "  a cat, walking ", "--chunk-prompts", "then rain"});
    KINOMTL_EXPECT((prompted.chunks && prompted.chunks->prompts ==
                                           std::vector<std::string>{"a cat, walking", "then rain"}),
                   "each --chunk-prompts is one prompt whole, its ends stripped");
    test::TemporaryDirectory dir;
    const std::string first = (dir.path / "first.txt").string();
    const std::string second = (dir.path / "second.txt").string();
    std::ofstream(first, std::ios::binary) << "\xef\xbb\xbfthe gust, then rain\r\n";
    std::ofstream(second, std::ios::binary) << " the return \n";
    const config::ltx2::GenerateOptions files = parse(
        {"--chunk-frames=113", "--chunk-prompt-files", first, "--chunk-prompt-files", second});
    KINOMTL_EXPECT(
        (files.chunks &&
         files.chunks->prompts == std::vector<std::string>{"the gust, then rain", "the return"}),
        "--chunk-prompt-files reads each file as a prompt file");
    const config::ltx2::GenerateOptions referenced =
        parse({"--reference-image", "~/subject.png", "--reference-image-strength", "0.5",
               "--reference-attention-bias", "0,0,3"});
    KINOMTL_EXPECT((referenced.images.size() == 1 && referenced.images.front().each_chunk &&
                    referenced.images.front().frame_index == "0" &&
                    referenced.images.front().path ==
                        config::expand_user(std::filesystem::path("~/subject.png")) &&
                    referenced.images.front().strength == 0.5 &&
                    referenced.images.front().attention_bias == std::vector<double>{0.0, 0.0, 3.0}),
                   "the reference image binds with its strength, its ~ expanded, and the biases");
    test::expect_refused([] { parse({"--chunk-prompts", "x"}); }, "chunk prompts without chunks",
                         "chunk prompts are for a chunked run");
    test::expect_refused(
        [&] { parse({"--chunked", "--chunk-prompts", "x", "--chunk-prompt-files", first}); },
        "chunk prompts and chunk prompt files together", "cannot both be set");
    test::expect_refused([] { parse({"--chunked", "--chunk-prompts", "  "}); },
                         "an empty chunk prompt");

    using kinomtl::ltx2::ChunkExposure;
    KINOMTL_EXPECT(chunked.chunks->exposure == ChunkExposure::keep &&
                       parse({"--chunked", "--chunk-exposure", "off"}).chunks->exposure ==
                           ChunkExposure::off &&
                       parse({"--chunked", "--chunk-exposure", "keep"}).chunks->exposure ==
                           ChunkExposure::keep,
                   "stage 2 keeps each later chunk's exposure unless --chunk-exposure is off");
    const auto resolved = [](std::string_view given, std::string_view stage,
                             std::optional<std::string> saved) {
        text::Value values;
        values.set("chunk_exposure", text::Value::from_string(std::string(given)));
        config::ltx2::RestartPlan restart;
        restart.stage = std::string(stage);
        restart.source_chunk_exposure = std::move(saved);
        return config::ltx2::chunk_exposure(values, &restart);
    };
    KINOMTL_EXPECT(resolved("auto", "stage-2", "keep") == ChunkExposure::keep &&
                       resolved("auto", "stage-2", "off") == ChunkExposure::off &&
                       resolved("auto", "decode", "off") == ChunkExposure::off,
                   "auto at a stage-2 or decode restart replays what the saved run did or, a "
                   "draft, resolved");
    KINOMTL_EXPECT(resolved("auto", "stage-2", std::nullopt) == ChunkExposure::off,
                   "auto at a stage-2 restart of a run from before the option keeps none, as that "
                   "run did");
    KINOMTL_EXPECT(resolved("keep", "stage-2", std::nullopt) == ChunkExposure::keep &&
                       resolved("off", "stage-2", "keep") == ChunkExposure::off,
                   "a restart's own --chunk-exposure wins over the saved run's");
}

// Prompt weights: off by default, so a prompt's parentheses are text; --prompt-weights reads them,
// and --no-prompt-weights turns them off again.
void check_prompt_weights() {
    KINOMTL_EXPECT(!parse({}).prompt_weights, "prompt weights are off by default");
    KINOMTL_EXPECT(parse({"--prompt-weights"}).prompt_weights &&
                       !parse({"--prompt-weights", "--no-prompt-weights"}).prompt_weights,
                   "--prompt-weights turns them on, --no-prompt-weights off");
}

// A frozen video: its path and fit, and whether the frames and the frame rate were given, the
// file's own standing in for those that were not, and a rate given refused unless it is the file's
// within 0.1%; one stage, which stages 2 cannot change.
void check_frozen_video() {
    KINOMTL_EXPECT(!parse({}).frozen_video, "a run holds no video by default");
    const config::ltx2::GenerateOptions held = parse({"--frozen-video", "clip.mp4"});
    KINOMTL_EXPECT(held.frozen_video && held.frozen_video->path == "clip.mp4" &&
                       held.frozen_video->fit == kinomtl::ltx2::ReferenceFit::pad &&
                       !held.frozen_video->frames_given && !held.frozen_video->fps_given,
                   "--frozen-video, padded, its frames and rate the file's");
    const config::ltx2::GenerateOptions given =
        parse({"--frozen-video", "clip.mp4", "--frozen-video-fit", "crop", "--frames", "49",
               "--fps", "30"});
    KINOMTL_EXPECT(given.frozen_video &&
                       given.frozen_video->fit == kinomtl::ltx2::ReferenceFit::crop &&
                       given.frozen_video->frames_given && given.frozen_video->fps_given,
                   "a crop, and frames and a rate given");
    config::ltx2::GenerateOptions one = held;
    config::ltx2::resolve_stages(one, kinomtl::ltx2::ModelGeneration::ltx25);
    KINOMTL_EXPECT(one.stages == 1, "a frozen video is one stage");
    config::ltx2::GenerateOptions two = parse({"--frozen-video", "clip.mp4", "--stages", "2"});
    test::expect_refused(
        [&] { config::ltx2::resolve_stages(two, kinomtl::ltx2::ModelGeneration::ltx25); },
        "a frozen video in two stages");

    // The file's frames and rate where the run gave none: 100 frames make 97, at its 29.97.
    const kinomtl::VideoFileInfo clip{
        .frames = 100, .rate = {30000, 1001}, .width = 1280, .height = 720};
    config::ltx2::GenerateOptions own = held;
    config::ltx2::resolve_frozen_video(own, clip);
    KINOMTL_EXPECT(own.frames == 97 && own.fps.numerator == 30000 && own.fps.denominator == 1001,
                   "the file's frames, 8k + 1 of them, at the file's rate");
    config::ltx2::GenerateOptions fewer = parse({"--frozen-video", "clip.mp4", "--frames", "49"});
    config::ltx2::resolve_frozen_video(fewer, clip);
    KINOMTL_EXPECT(fewer.frames == 49 && fewer.fps.numerator == 30000,
                   "frames given, at the file's rate");
    // A duration counts its frames at the run's rate: 3 s of a 30 fps file are 97 frames, where the
    // default 24 fps would make them 73.
    const kinomtl::VideoFileInfo thirty{
        .frames = 100, .rate = {30, 1}, .width = 1280, .height = 720};
    config::ltx2::GenerateOptions seconds =
        parse({"--frozen-video", "clip.mp4", "--duration", "3"});
    config::ltx2::resolve_frozen_video(seconds, thirty);
    KINOMTL_EXPECT(
        seconds.frames == 97 && seconds.fps.numerator == 30 && seconds.fps.denominator == 1,
        "a duration counted at the file's rate");
    // A rate given within 0.1% of the file's is the file's: 29.97, and 30 at 0.1% from 30000/1001,
    // give way to its exact rate, which the run takes and a duration counts its frames at.
    config::ltx2::GenerateOptions paced =
        parse({"--frozen-video", "clip.mp4", "--duration", "3", "--fps", "29.97"});
    config::ltx2::resolve_frozen_video(paced, clip);
    config::ltx2::GenerateOptions whole = parse({"--frozen-video", "clip.mp4", "--fps", "30"});
    config::ltx2::resolve_frozen_video(whole, clip);
    KINOMTL_EXPECT(paced.frames == 97 && paced.fps.numerator == 30000 &&
                       paced.fps.denominator == 1001 && whole.frames == 97 &&
                       whole.fps.numerator == 30000 && whole.fps.denominator == 1001,
                   "a rate given within 0.1% of the file's gives way to the file's exact rate");
    // A rate given further from the file's is refused, the layer that gave it named: the MP4
    // keeps the file's frame times, so the held frames and the new sound would follow another
    // clock than the picture's.
    config::ltx2::GenerateOptions doubled = parse({"--frozen-video", "clip.mp4", "--fps", "60"});
    test::expect_refused([&] { config::ltx2::resolve_frozen_video(doubled, thirty); },
                         "twice a 30 fps file's rate",
                         "fps 60, set by command line, is not frozen_video clip.mp4's rate, 30, "
                         "whose frame times its MP4 keeps: leave fps out to take the file's");
    KINOMTL_EXPECT(doubled.frames == 121 && doubled.fps.numerator == 60,
                   "a refused rate leaves the options as they were");
    config::ltx2::GenerateOptions near = parse({"--frozen-video", "clip.mp4", "--fps", "29.9"});
    test::expect_refused(
        [&] { config::ltx2::resolve_frozen_video(near, clip); }, "a rate 0.23% from the file's",
        "fps 29.9, set by command line, is not frozen_video clip.mp4's rate, 29.97,");
    // A file of 9 frames, the fewest a run takes, and frames given that are all of a file's.
    config::ltx2::GenerateOptions nine = held;
    config::ltx2::resolve_frozen_video(nine,
                                       {.frames = 9, .rate = {24, 1}, .width = 64, .height = 64});
    config::ltx2::GenerateOptions all = parse({"--frozen-video", "clip.mp4", "--frames", "97"});
    config::ltx2::resolve_frozen_video(all,
                                       {.frames = 97, .rate = {24, 1}, .width = 64, .height = 64});
    KINOMTL_EXPECT(nine.frames == 9 && all.frames == 97,
                   "a file of 9 frames, and frames given that are all of a file's");
    config::ltx2::GenerateOptions plain = parse({});
    config::ltx2::resolve_frozen_video(plain, clip);
    KINOMTL_EXPECT(plain.frames == 121 && plain.fps.numerator == 24,
                   "a run without a frozen video keeps its own frames and rate");

    config::ltx2::GenerateOptions over = parse({"--frozen-video", "clip.mp4", "--frames", "105"});
    test::expect_refused([&] { config::ltx2::resolve_frozen_video(over, clip); },
                         "frames past the file's",
                         "frames: 105, and frozen_video clip.mp4 holds 100");
    KINOMTL_EXPECT(over.frames == 105 && over.fps.numerator == 24,
                   "a refusal leaves the options as they were");
    // 4 s at 29.97 are 120 frames, 121 of 8k + 1.
    config::ltx2::GenerateOptions longer = parse({"--frozen-video", "clip.mp4", "--duration", "4"});
    test::expect_refused([&] { config::ltx2::resolve_frozen_video(longer, clip); },
                         "a duration past the file's", "duration: 121 frames cover it");
    config::ltx2::GenerateOptions short_file = held;
    test::expect_refused(
        [&] {
            config::ltx2::resolve_frozen_video(
                short_file, {.frames = 8, .rate = {24, 1}, .width = 64, .height = 64});
        },
        "a file of 8 frames", "fewer than the 9");
    config::ltx2::GenerateOptions automatic = held;
    automatic.auto_duration = true;
    test::expect_refused([&] { config::ltx2::resolve_frozen_video(automatic, clip); },
                         "an automatic duration", "auto_duration predicts");
}

// A frozen audio file: its path, and whether the frames were given; its frames as many as its
// sound covers at the run's rate, up to the run's, or the frames given when covered; the samples
// the frames' time at the file's rate, rounded; stage 2's audio held; and the refusals, which
// leave the options as they were.
void check_frozen_audio() {
    KINOMTL_EXPECT(!parse({}).frozen_audio, "a run holds no audio by default");
    const config::ltx2::GenerateOptions held = parse({"--frozen-audio", "voice.wav"});
    KINOMTL_EXPECT(held.frozen_audio && held.frozen_audio->path == "voice.wav" &&
                       !held.frozen_audio->frames_given,
                   "--frozen-audio, its frames its sound's");
    KINOMTL_EXPECT(
        parse({"--frozen-audio", "voice.wav", "--frames", "49"}).frozen_audio->frames_given &&
            parse({"--frozen-audio", "voice.wav", "--duration", "3"}).frozen_audio->frames_given,
        "frames or a duration given");
    KINOMTL_EXPECT(
        std::abs(config::ltx2::frozen_audio_seconds(held) - (121.0 / 24.0 + 1.0)) < 1e-12,
        "the sound a run can hold: its frames' time and a second more");

    // Ten seconds at 48 kHz cover 233 frames of 8k + 1 at 24 fps: the run keeps its 121.
    const kinomtl::AudioFileInfo ten{.frames = 480000, .sample_rate = 48000, .channels = 2};
    config::ltx2::GenerateOptions own = held;
    config::ltx2::resolve_frozen_audio(own, ten);
    KINOMTL_EXPECT(own.frames == 121 && own.frozen_audio->samples == 242000 &&
                       own.frozen_audio->sample_rate == 48000 && own.frozen_audio->channels == 2 &&
                       own.refiner.audio == kinomtl::ltx2::RefinerAudio::frozen,
                   "the run's 121 frames, 242000 samples of its sound, stage 2's audio held");
    // Three seconds at 44.1 kHz in mono cover 72 frames: 65 of 8k + 1, whose 2.708 s are
    // 119437.5 samples, rounded up.
    config::ltx2::GenerateOptions shorter = held;
    config::ltx2::resolve_frozen_audio(shorter,
                                       {.frames = 132300, .sample_rate = 44100, .channels = 1});
    KINOMTL_EXPECT(shorter.frames == 65 && shorter.frozen_audio->samples == 119438 &&
                       shorter.frozen_audio->channels == 1,
                   "a shorter sound sets fewer frames, its samples rounded");
    // Frames given, covered; a duration counted at the rate given: 3 s at 30 fps are 97 frames.
    config::ltx2::GenerateOptions given = parse({"--frozen-audio", "voice.wav", "--frames", "49"});
    config::ltx2::resolve_frozen_audio(given, ten);
    config::ltx2::GenerateOptions paced =
        parse({"--frozen-audio", "voice.wav", "--duration", "3", "--fps", "30"});
    config::ltx2::resolve_frozen_audio(paced, ten);
    KINOMTL_EXPECT(given.frames == 49 && given.frozen_audio->samples == 98000 &&
                       paced.frames == 97 && paced.frozen_audio->samples == 155200,
                   "frames given, and a duration at the rate given");
    // At 29.97 fps, 121 frames last 4.0373 s: 193794.0 samples at 48 kHz.
    config::ltx2::GenerateOptions ntsc =
        parse({"--frozen-audio", "voice.wav", "--fps", "30000/1001"});
    config::ltx2::resolve_frozen_audio(ntsc, ten);
    KINOMTL_EXPECT(ntsc.frames == 121 && ntsc.frozen_audio->samples == 193794,
                   "an NTSC rate's frames at the file's rate");
    // The long decimal of that rate's float, 2997002997002997/10^14, whose products with a
    // file's samples pass 64 bits: 1 s at 48 kHz covers 29 frames, 25 of 8k + 1, 40040 samples.
    config::ltx2::GenerateOptions decimal =
        parse({"--frozen-audio", "voice.wav", "--fps", "29.97002997002997"});
    std::string decimal_refused;
    try {
        config::ltx2::resolve_frozen_audio(decimal,
                                           {.frames = 48000, .sample_rate = 48000, .channels = 2});
    } catch (const Error& error) {
        decimal_refused = error.what();
    }
    KINOMTL_EXPECT(
        decimal_refused.empty() && decimal.frames == 25 && decimal.frozen_audio->samples == 40040,
        "a long decimal rate's frames and samples: " + decimal_refused);
    // A fraction's terms reach 63 bits, twice which passes 64: 8999999999999999999/3 x 10^17, all
    // but 30, over 1 s at 48 kHz covers 29 frames, 25 of 8k + 1, 40000 samples.
    config::ltx2::GenerateOptions wide =
        parse({"--frozen-audio", "voice.wav", "--fps", "8999999999999999999/300000000000000000"});
    std::string wide_refused;
    try {
        config::ltx2::resolve_frozen_audio(wide,
                                           {.frames = 48000, .sample_rate = 48000, .channels = 2});
    } catch (const Error& error) {
        wide_refused = error.what();
    }
    KINOMTL_EXPECT(wide_refused.empty() && wide.frames == 25 && wide.frozen_audio->samples == 40000,
                   "a 63-bit fraction's frames and samples: " + wide_refused);
    // A sound of 9 frames' time exactly, the fewest a run takes.
    config::ltx2::GenerateOptions nine = held;
    config::ltx2::resolve_frozen_audio(nine, {.frames = 6000, .sample_rate = 16000, .channels = 2});
    KINOMTL_EXPECT(nine.frames == 9 && nine.frozen_audio->samples == 6000,
                   "a sound of 9 frames' time");
    config::ltx2::GenerateOptions plain = parse({});
    config::ltx2::resolve_frozen_audio(plain, ten);
    KINOMTL_EXPECT(plain.frames == 121 && !plain.refiner.audio,
                   "a run without a frozen audio keeps its own frames and stage 2's audio");

    // Five seconds at 48 kHz cover 120 frames, 113 of 8k + 1.
    const kinomtl::AudioFileInfo five{.frames = 240000, .sample_rate = 48000, .channels = 2};
    config::ltx2::GenerateOptions over = parse({"--frozen-audio", "voice.wav", "--frames", "121"});
    test::expect_refused([&] { config::ltx2::resolve_frozen_audio(over, five); },
                         "frames past the sound's",
                         "frames: 121, and frozen_audio voice.wav lasts 5 s, 113 frames");
    KINOMTL_EXPECT(over.frames == 121 && over.frozen_audio->samples == 0 && !over.refiner.audio,
                   "a refusal leaves the options as they were");
    const std::pair<std::vector<std::string_view>, std::string_view> refused[] = {
        {{"--frozen-audio", "voice.wav", "--frozen-video", "clip.mp4"}, "give one of them"},
        {{"--frozen-audio", "voice.wav", "--no-generate-audio"}, "leave generate_video and"},
        {{"--frozen-audio", "voice.wav", "--chunked"}, "leave the chunk options out"},
        {{"--frozen-audio", "voice.wav", "--hdr", "SRGB_LINEAR", "--image", "still.exr"},
         "held beside an SDR video"},
        {{"--frozen-audio", "voice.wav", "--refiner-audio", "refined"},
         "refiner_audio refined: frozen_audio voice.wav is held in stage 2 too"},
    };
    for (const auto& [arguments, message] : refused) {
        config::ltx2::GenerateOptions options = parse(arguments);
        test::expect_refused([&] { config::ltx2::resolve_frozen_audio(options, ten); },
                             arguments.back(), message);
    }
    config::ltx2::GenerateOptions frozen =
        parse({"--frozen-audio", "voice.wav", "--refiner-audio", "frozen"});
    config::ltx2::resolve_frozen_audio(frozen, ten);
    KINOMTL_EXPECT(frozen.frames == 121, "stage 2's audio given as frozen");
    config::ltx2::GenerateOptions tiny = held;
    test::expect_refused(
        [&] {
            config::ltx2::resolve_frozen_audio(
                tiny, {.frames = 5999, .sample_rate = 16000, .channels = 2});
        },
        "a sound shorter than 9 frames", "1 frames at the run's rate, fewer than the 9");
    config::ltx2::GenerateOptions automatic = held;
    automatic.auto_duration = true;
    test::expect_refused([&] { config::ltx2::resolve_frozen_audio(automatic, ten); },
                         "an automatic duration", "auto_duration predicts");
}

int main() {
    return test::run("generate_options", [] {
        test::clear_configuration_environment();
        check_defaults();
        check_text_to_audio();
        check_values();
        check_sidecars();
        check_refusals();
        check_hdr();
        check_conversion_recipe();
        check_tiling();
        check_video_decoder();
        check_names();
        check_sparse_attention();
        check_chunks();
        check_prompt_weights();
        check_frozen_video();
        check_frozen_audio();
    });
}
