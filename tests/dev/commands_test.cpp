// kinomtl-dev's commands (commands.hpp) read their arguments into their requests: each command
// the forms the parity runs give it, and the rest of its options; and refuse what they cannot
// run, naming why: a missing required option, the wrong positional arguments, a missing or
// doubled prompt, a run with nothing to do, a value an option does not take. Every command
// writes its help from its options. A decode of the frames with a mel decodes the audio for the
// mel: a latent file without the audio latent is refused naming it, and one with it reads the
// audio weights, a missing file refused by name, before the frames or the mel are written.
#include "dev/commands.hpp"

#include <algorithm>
#include <filesystem>
#include <format>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "cli/usage.hpp"
#include "config/output_paths.hpp"
#include "engine/kernels/hdr.hpp"
#include "engine/runtime/safetensors.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/adain.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/onset.hpp"
#include "kinomtl/sampling.hpp"
#include "kinomtl/text/json.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using Arguments = std::vector<std::string_view>;

// The message `body` is refused with, as a usage error; "none" when it is not refused so.
std::string refusal(const std::function<void()>& body) {
    return test::thrown<cli::UsageError>(body);
}

void check_decode() {
    const ltx2::VideoDecodeRequest tiles = dev::read_decode(
        Arguments{"--vae-temporal-tile-frames", "64", "--vae-temporal-overlap-frames", "8",
                  "--save-frames", "frames.safetensors", "ltx.safetensors", "latent.safetensors"});
    KINOMTL_EXPECT(tiles.checkpoint == "ltx.safetensors" && tiles.latent == "latent.safetensors" &&
                       tiles.frames == "frames.safetensors" && tiles.options.tile_frames == 64 &&
                       tiles.options.overlap_frames == 8 && tiles.video.empty() &&
                       !tiles.audio_off && !tiles.video_off,
                   "decode: custom tiles, the frames written");
    const ltx2::VideoDecodeRequest audio = dev::read_decode(Arguments{
        "--audio-only", "--audio-onset-trim", "off", "--audio-precision", "mixed",
        "--audio-vae-path", "audio_vae.safetensors", "--waveform", "waveform.safetensors",
        "--mel-input", "mel.safetensors:mel_bf16", "ltx.safetensors", "latent.safetensors"});
    using Precision = ltx2::Vocoder::Precision;
    KINOMTL_EXPECT(audio.video_off && audio.onset.mode == OnsetTrim::Mode::off &&
                       audio.audio_options.precision.inner == Precision::mixed().inner &&
                       audio.audio_options.precision.stream == Precision::mixed().stream &&
                       audio.audio_checkpoint == "audio_vae.safetensors" &&
                       audio.waveform == "waveform.safetensors" &&
                       audio.mel_input == "mel.safetensors" && audio.mel_input_tensor == "mel_bf16",
                   "decode: the audio alone, its options read");
    const ltx2::VideoDecodeRequest media = dev::read_decode(
        Arguments{"--audio-vae-path", "audio_vae.safetensors", "--output", "work/station.mov",
                  "--save-audio-sidecar", "--no-generate-audio", "--fps", "24000/1001",
                  "ltx.safetensors", "latent.safetensors"});
    KINOMTL_EXPECT(media.video == "work/station.mp4" &&
                       media.wav == config::output_bundle("work/station.mp4").audio_waveform &&
                       media.vae_frames.empty() && media.audio_off &&
                       media.frame_rate.numerator == 24000 && media.frame_rate.denominator == 1001,
                   "decode: the MP4 named .mp4, the WAV beside it, no audio decoded, the rate");
    const ltx2::VideoDecodeRequest diffusion = dev::read_decode(Arguments{
        "--video-vae", "diffusion", "--seed", "7", "--noise-stream", "mlx", "--vae-sharpen", "1.5",
        "--vae-sharpen-radius", "3", "vae.safetensors", "latent.safetensors"});
    KINOMTL_EXPECT(diffusion.decoder == ltx2::VideoDecoderKind::diffusion && diffusion.seed == 7 &&
                       diffusion.noise == NoiseBackend::mlx &&
                       diffusion.sharpening.sharpen == 1.5 &&
                       diffusion.sharpening.sharpen_radius == 3.0,
                   "decode: the diffusion decoder, its noise and its sharpening");
    const ltx2::VideoDecodeRequest plain = dev::read_decode(Arguments{"a", "b"});
    KINOMTL_EXPECT(plain.decoder == ltx2::VideoDecoderKind::conv && plain.seed == 42 &&
                       plain.noise == NoiseBackend::torch_mps && plain.sharpening.sharpen == 0.0,
                   "decode: the conv decoder by default, seed 42 and torch-mps noise");
    bool conv_sharpened = false;
    try {
        dev::read_decode(Arguments{"--vae-sharpen", "1", "a", "b"});
    } catch (const Error& error) {
        conv_sharpened =
            std::string(error.what()).find("conv decoder has none") != std::string::npos;
    }
    KINOMTL_EXPECT(conv_sharpened, "decode: sharpening refused with the conv decoder");
    KINOMTL_EXPECT(refusal([] { dev::read_decode(Arguments{"--vae-tiling", "huge", "a", "b"}); }) ==
                       "--vae-tiling takes auto, single or custom, not huge",
                   "decode: a tiling it does not know");
    bool beside_nothing = false;
    try {
        dev::read_decode(Arguments{"--save-vae-frames", "a", "b"});
    } catch (const Error& error) {
        beside_nothing = std::string(error.what()).find("--output") != std::string::npos;
    }
    KINOMTL_EXPECT(beside_nothing, "decode: PNGs beside an MP4 that is not asked for");
}

// The frames and a mel: the mel takes the audio, so the decode decodes it before the video.
void check_decode_mel() {
    const test::TemporaryDirectory directory;
    const std::vector<float> zeros(4 * 2 * 16, 0.0f);
    const std::filesystem::path silent = directory.path / "silent.safetensors";
    const std::filesystem::path sound = directory.path / "sound.safetensors";
    runtime::write_safetensors(
        silent, nullptr,
        std::vector<runtime::TensorData>{
            {"other", runtime::DType::f32, {4}, std::as_bytes(std::span(zeros).first(4))}});
    runtime::write_safetensors(
        sound, nullptr,
        std::vector<runtime::TensorData>{
            {"audio_latent", runtime::DType::f32, {1, 4, 2, 16}, std::as_bytes(std::span(zeros))}});
    const auto decode = std::ranges::find_if(
        dev::commands(), [](const dev::Command* command) { return command->name == "decode"; });
    const std::string frames = (directory.path / "frames.safetensors").string();
    const std::string mel = (directory.path / "mel.safetensors").string();
    const std::string audio_vae = (directory.path / "missing_audio_vae.safetensors").string();
    const std::string silent_text = silent.string();
    const std::string sound_text = sound.string();
    test::expect_refused(
        [&] {
            (*decode)->run(
                Arguments{"--save-frames", frames, "--mel", mel, "ltx.safetensors", silent_text},
                nullptr);
        },
        "decode: a mel from a latent file without the audio latent",
        silent_text + " has no audio_latent to write audio from");
    test::expect_refused(
        [&] {
            (*decode)->run(Arguments{"--save-frames", frames, "--mel", mel, "--audio-vae-path",
                                     audio_vae, "ltx.safetensors", sound_text},
                           nullptr);
        },
        "decode: a mel whose audio weights are missing", audio_vae + ": cannot open it");
    KINOMTL_EXPECT(!std::filesystem::exists(frames) && !std::filesystem::exists(mel),
                   "decode: a refused mel writes neither the frames nor the mel");
}

void check_transformer_and_denoise() {
    const dev::TransformerRunRequest speed = dev::read_transformer(Arguments{
        "--forward", "--rounds", "3", "--rank26", "feed-forward", "ltx.safetensors", "in", "out"});
    KINOMTL_EXPECT(speed.forward && speed.rounds == 3 && speed.rank26_feed_forward &&
                       !speed.rank26_projections && speed.blocks.empty() && !speed.heads &&
                       speed.checkpoint == "ltx.safetensors" && speed.input == "in" &&
                       speed.output == "out",
                   "transformer: timed forwards with the feed-forward's products alone");
    const dev::TransformerRunRequest blocks = dev::read_transformer(
        Arguments{"--blocks", "46-47,0,23,0", "--forward", "--heads", "--rank26", "all",
                  "--hidden-states", "f16", "--streamed-bind", "--chain-states", "c", "i", "o"});
    KINOMTL_EXPECT(blocks.blocks == std::vector<int>({0, 23, 46, 47}) && blocks.heads &&
                       blocks.rank26_feed_forward && blocks.rank26_projections &&
                       blocks.hidden_states == runtime::DType::f16 && blocks.streamed_bind &&
                       blocks.chain_states,
                   "transformer: blocks sorted without repeats, the heads, FP16 states");
    KINOMTL_EXPECT(refusal([] { dev::read_transformer(Arguments{"c", "i", "o"}); }) ==
                           "transformer needs --blocks, --forward or --heads" &&
                       refusal([] {
                           dev::read_transformer(Arguments{"--blocks", "5-3", "c", "i", "o"});
                       }) == "--blocks: the range 5-3 runs backward" &&
                       refusal([] { dev::read_transformer(Arguments{"--forward", "c", "i"}); }) ==
                           "transformer takes CHECKPOINT, INPUT and OUTPUT",
                   "transformer: nothing to run, a range backward, an input missing");

    const dev::DenoiseRunRequest denoise = dev::read_denoise(Arguments{
        "--text-conditioning", "text.safetensors", "--rank26", "off", "--media-conditioning",
        "stage1.safetensors", "--media-conditioning", "stage2.safetensors", "--generated-keyframes",
        "2", "--first-frame-marker", "always", "--adapter", "style.safetensors", "--adapter",
        "detail.safetensors", "ltx.safetensors", "steps.safetensors", "steps_out.safetensors"});
    KINOMTL_EXPECT(
        denoise.text == "text.safetensors" && !denoise.rank26_feed_forward &&
            !denoise.rank26_projections &&
            denoise.media_conditioning ==
                std::vector<std::filesystem::path>({"stage1.safetensors", "stage2.safetensors"}) &&
            denoise.generated_keyframes == 2 && denoise.mark_first_frame &&
            denoise.adapters ==
                std::vector<std::filesystem::path>({"style.safetensors", "detail.safetensors"}) &&
            denoise.checkpoint == "ltx.safetensors" && denoise.input == "steps.safetensors" &&
            denoise.output == "steps_out.safetensors",
        "denoise: its station, both sidecars in order, the slots, the marker and both adapters "
        "in order");
    KINOMTL_EXPECT(refusal([] { dev::read_denoise(Arguments{"c", "i", "o"}); }) ==
                       "denoise needs --text-conditioning",
                   "denoise: no station");
}

void check_small_commands() {
    const dev::UpscaleRunRequest upscale =
        dev::read_upscale(Arguments{"upscaler", "vae", "in", "out"});
    KINOMTL_EXPECT(upscale.upscaler == "upscaler" && upscale.vae == "vae" &&
                       upscale.input == "in" && upscale.output == "out",
                   "upscale: its four files");
    const dev::AdainRunRequest adain = dev::read_adain(Arguments{"stage1", "upscaled", "out"});
    KINOMTL_EXPECT(adain.reference == "stage1" && adain.latent == "upscaled" &&
                       adain.output == "out" && adain.factor == 1.0f,
                   "adain: its three files, at factor 1");
    KINOMTL_EXPECT(dev::read_adain(Arguments{"--factor", "0.25", "r", "l", "o"}).factor == 0.25f,
                   "adain: --factor");
    const dev::AdainRunRequest parts =
        dev::read_adain(Arguments{"--factor", "2.5", "--spread", "1", "--region", "2",
                                  "--region-window", "7", "r", "l", "o"});
    KINOMTL_EXPECT(parts.factor == 2.5f && parts.spread == 1.0f && parts.region == 2.0f &&
                       parts.region_window == 7 && !adain.spread && adain.region == 0.0f &&
                       adain.region_window == 5,
                   "adain: a factor past 1, the spread and the region levels with their window");
    KINOMTL_EXPECT(refusal([] { dev::read_adain(Arguments{"--factor", "4.5", "r", "l", "o"}); }) ==
                       "--factor takes a number from 0 to 4, not 4.5",
                   "adain: a factor above 4");
    KINOMTL_EXPECT(refusal([] {
                       dev::read_adain(Arguments{"--region-window", "6", "r", "l", "o"});
                   }) == "--region-window takes an odd number from 3 to 15, not 6",
                   "adain: an even region window");
    // Anchored, with generate's options and the refine whose calibration it takes.
    const dev::AdainRunRequest anchored = dev::read_adain(Arguments{"--anchored", "r", "l", "o"});
    const dev::AdainRunRequest options = dev::read_adain(
        Arguments{"--anchored", "--adain-detail", "1.25", "--adain-background", "auto",
                  "--adain-fallback", "off", "--refiner", "sol23", "--region", "1", "r", "l", "o"});
    const dev::AdainRunRequest background =
        dev::read_adain(Arguments{"--anchored", "--adain-background", "2.5", "--refiner",
                                  "distilled", "--refiner-steps", "3", "r", "l", "o"});
    KINOMTL_EXPECT(!adain.anchored && anchored.anchored && anchored.anchored->detail == 0.75 &&
                       anchored.anchored->background == ltx2::AdainBackground::draft &&
                       anchored.anchored->fallback == ltx2::AdainFallback::automatic &&
                       anchored.refiner == "sol25-adapter" && anchored.refiner_steps == 1 &&
                       options.anchored->detail == 1.25 &&
                       options.anchored->background == ltx2::AdainBackground::automatic &&
                       options.anchored->fallback == ltx2::AdainFallback::off &&
                       options.refiner == "sol23" && options.region == 1.0f &&
                       background.anchored->background == ltx2::AdainBackground::factor &&
                       background.anchored->background_factor == 2.5 &&
                       background.refiner == "distilled" && background.refiner_steps == 3,
                   "adain --anchored: generate's defaults, its options and the refine it reads");
    KINOMTL_EXPECT(
        refusal([] { dev::read_adain(Arguments{"--adain-detail", "1", "r", "l", "o"}); }) ==
                "--adain-detail needs --anchored" &&
            refusal([] {
                dev::read_adain(Arguments{"--anchored", "--factor", "2", "r", "l", "o"});
            }).starts_with("--anchored gives each token a factor of its own") &&
            refusal([] {
                dev::read_adain(Arguments{"--anchored", "--spread", "1", "r", "l", "o"});
            }).starts_with("--anchored scales each token's whole correction") &&
            refusal([] {
                dev::read_adain(Arguments{"--anchored", "--adain-detail", "2.5", "r", "l", "o"});
            }) == "--adain-detail takes a number from 0 to 2, not 2.5" &&
            refusal([] {
                dev::read_adain(
                    Arguments{"--anchored", "--adain-background", "4.5", "r", "l", "o"});
            }) == "--adain-background takes draft, auto or a number from 0 to 4, not 4.5" &&
            refusal([] {
                dev::read_adain(Arguments{"--anchored", "--adain-fallback", "on", "r", "l", "o"});
            }) == "--adain-fallback takes auto or off, not on" &&
            refusal([] {
                dev::read_adain(Arguments{"--anchored", "--refiner-steps", "2", "r", "l", "o"});
            }) == "--refiner-steps takes 1 or 3, not 2",
        "adain --anchored refuses its options without it, --factor and --spread beside it, and "
        "values out of range");
    const std::vector<std::filesystem::path> latents =
        dev::read_gauge(Arguments{"a.safetensors", "b.safetensors"});
    KINOMTL_EXPECT(
        latents.size() == 2 && latents[0] == "a.safetensors" && latents[1] == "b.safetensors" &&
            refusal([] { dev::read_gauge(Arguments{}); }) == "gauge: give at least one LATENT",
        "gauge: its latents, at least one");
    const dev::CoherenceArguments coherence = dev::read_coherence(Arguments{"run.json"});
    const dev::CoherenceArguments blocks = dev::read_coherence(Arguments{"--blocks", "run.json"});
    KINOMTL_EXPECT(
        coherence.run_log == "run.json" && !coherence.blocks && blocks.blocks &&
            refusal([] { dev::read_coherence(Arguments{}); }) == "coherence takes RUN_LOG",
        "coherence: its run log, and --blocks");
    // A run log's steps: stage 1's second took coherence, its first none; stage 2's none.
    const text::JsonValue payload = text::parse_json(std::as_bytes(std::span(std::string_view(
        R"({"report": {"stage1_steps": [{"wall_seconds": 1.0},
              {"wall_seconds": 1.0, "coherence": {"tau": 4.0, "gain_min": 1.0,
               "gain_median": 1.25, "gain_max": 1.5, "cfi": [0.05, 0.1, 0.125],
               "gains": [1.0, 1.25, 1.5]}}],
            "stage2_steps": [{"wall_seconds": 2.0}]}})"))));
    KINOMTL_EXPECT(dev::coherence_listing(payload, false) ==
                           "stage 1 step 2/2: tau 4, gain 1.000000 to 1.500000, median "
                           "1.250000\n" &&
                       dev::coherence_listing(payload, true) ==
                           "stage 1 step 2/2: tau 4, gain 1.000000 to 1.500000, median "
                           "1.250000\n  block 0: CFI 0.050000, gain 1.000000\n  block 1: CFI "
                           "0.100000, gain 1.250000\n  block 2: CFI 0.125000, gain 1.500000\n",
                   "coherence: each step that took it, its spread, and each block with --blocks");
    // A guard's retry of a one-step refine, and a stage of two chunks of four steps that took it
    // from the second: each step numbered in its schedule, named by its attempt or its chunk.
    const auto gained = [](int chunk, int attempt) {
        return std::format(R"({{"wall_seconds": 1.0, "coherence": {{"chunk": {}, "attempt": {},
            "tau": 4.0, "gain_min": 1.0, "gain_median": 1.25, "gain_max": 1.5,
            "cfi": [0.1], "gains": [1.25]}}}})",
                           chunk, attempt);
    };
    const std::string plain = R"({"wall_seconds": 1.0})";
    const std::string retried =
        R"({"report": {"stage2_steps": [)" + gained(0, 0) + ", " + gained(0, 1) + "]}}";
    const std::string chunked = R"({"report": {"stage1_steps": [)" + plain + ", " + gained(0, 0) +
                                ", " + gained(0, 0) + ", " + gained(0, 0) + ", " + plain + ", " +
                                gained(1, 0) + ", " + gained(1, 0) + ", " + gained(1, 0) + "]}}";
    const auto listing = [](const std::string& json) {
        return dev::coherence_listing(
            text::parse_json(std::as_bytes(std::span(std::string_view(json)))), false);
    };
    const std::string spread = ": tau 4, gain 1.000000 to 1.500000, median 1.250000\n";
    KINOMTL_EXPECT(listing(retried) == "stage 2 attempt 1 step 1/1" + spread +
                                           "stage 2 attempt 2 step 1/1" + spread,
                   "coherence: a retry's step is the retry's step 1 of 1, not a second step");
    KINOMTL_EXPECT(
        listing(chunked) == "stage 1 chunk 1 step 2/4" + spread + "stage 1 chunk 1 step 3/4" +
                                spread + "stage 1 chunk 1 step 4/4" + spread +
                                "stage 1 chunk 2 step 2/4" + spread + "stage 1 chunk 2 step 3/4" +
                                spread + "stage 1 chunk 2 step 4/4" + spread,
        "coherence: each chunk's steps numbered in its own schedule");
    const text::JsonValue none = text::parse_json(std::as_bytes(
        std::span(std::string_view(R"({"report": {"stage1_steps": [{"wall_seconds": 1.0}]}})"))));
    KINOMTL_EXPECT(dev::coherence_listing(none, true) == "no step took temporal coherence\n" &&
                       test::thrown([] {
                           dev::coherence_listing(
                               text::parse_json(std::as_bytes(std::span(std::string_view("{}")))),
                               false);
                       }).contains("holds no report"),
                   "coherence: a run without it, and a run log without a report");
    const dev::ImageEncodeRequest image = dev::read_encode_image(
        Arguments{"--width", "768", "--height", "448", "--pixels", "vae", "image.png", "out"});
    KINOMTL_EXPECT(image.width == 768 && image.height == 448 && image.pixels &&
                       image.vae == "vae" && image.image == "image.png" && image.output == "out" &&
                       !image.hdr,
                   "encode-image: the stage's size and the pixels, no HDR");
    const dev::ImageEncodeRequest plate = dev::read_encode_image(Arguments{
        "--width", "448", "--height", "768", "--hdr", "ACESCG", "vae", "plate.exr", "out"});
    KINOMTL_EXPECT(plate.hdr == kernels::HdrAuthoring::acescg,
                   "encode-image: what an EXR's samples hold, --hdr");
    KINOMTL_EXPECT(refusal([] {
                       dev::read_encode_image(Arguments{"--width", "768", "v", "i", "o"});
                   }) == "encode-image needs --height",
                   "encode-image: a side missing");
    const dev::VideoEncodeRequest video =
        dev::read_encode_video(Arguments{"--width", "448", "--height", "768", "--frames", "49",
                                         "--pixels", "vae", "clip.mp4", "out"});
    KINOMTL_EXPECT(video.width == 448 && video.height == 768 && video.frames == 49 &&
                       video.pixels && video.vae == "vae" && video.video == "clip.mp4" &&
                       video.output == "out" && video.working == kernels::HdrWorking::acescct &&
                       video.fit == kernels::ReferenceFit::pad &&
                       video.fp32_transforms == ltx2::Fp32Transforms::none,
                   "encode-video: the stage, the frames and the pixels; LTX-2.5's ACEScct, the "
                   "pad and FP16 transforms unless given");
    const dev::VideoEncodeRequest logc3 = dev::read_encode_video(
        Arguments{"--width", "224", "--height", "384", "--frames", "9", "--model-generation", "2.3",
                  "--fit", "crop", "--fp32-transforms", "all", "vae", "clip.mp4", "out"});
    KINOMTL_EXPECT(logc3.working == kernels::HdrWorking::logc3 &&
                       logc3.fit == kernels::ReferenceFit::crop &&
                       logc3.fp32_transforms == ltx2::Fp32Transforms::all,
                   "encode-video: LTX-2.3's codes as decoded, the crop and FP32 transforms");
    KINOMTL_EXPECT(
        refusal([] {
            dev::read_encode_video(Arguments{"--width", "448", "--height", "768", "v", "c", "o"});
        }) == "encode-video needs --frames",
        "encode-video: no frames");
    const dev::AudioEncodeRequest audio =
        dev::read_encode_audio(Arguments{"--mel", "mel.safetensors", "--repeat", "3", "--profile",
                                         "ltx.safetensors", "clip.safetensors", "latent"});
    KINOMTL_EXPECT(audio.checkpoint == "ltx.safetensors" && audio.input == "clip.safetensors" &&
                       audio.output == "latent" && audio.mel == "mel.safetensors" &&
                       audio.resampled.empty() && audio.repeats == 3 && audio.profile &&
                       !audio.from_mel && !audio.sample_rate && audio.tensor.empty() &&
                       !audio.resident_filters,
                   "encode-audio: its three files, the mel, three timed encodes and the profile");
    const dev::AudioEncodeRequest given = dev::read_encode_audio(Arguments{
        "--from-mel", "--input-tensor", "given_mel", "--resident-filters", "c", "m", "o"});
    KINOMTL_EXPECT(given.from_mel && given.tensor == "given_mel" && given.resident_filters,
                   "encode-audio: a given log-mel, by its tensor, with resident filters");
    KINOMTL_EXPECT(
        dev::read_encode_audio(Arguments{"--sample-rate", "44100", "c", "w", "o"}).sample_rate ==
            44100,
        "encode-audio: a rate over the metadata's");
    KINOMTL_EXPECT(refusal([] {
                       dev::read_encode_audio(Arguments{"--from-mel", "--mel", "m", "c", "w", "o"});
                   }) ==
                       "encode-audio --from-mel runs no front end to write --mel or --resampled "
                       "from",
                   "encode-audio: a front end's output from a given log-mel");
    KINOMTL_EXPECT(refusal([] {
                       dev::read_encode_audio(Arguments{"--repeat", "0", "c", "w", "o"});
                   }) == "--repeat takes a count of 1 or more",
                   "encode-audio: no encode");
    KINOMTL_EXPECT(refusal([] {
                       dev::read_encode_audio(Arguments{"--sample-rate", "0", "c", "w", "o"});
                   }) == "--sample-rate takes a rate above 0",
                   "encode-audio: a rate of 0");
    const dev::NoiseRunRequest mlx = dev::read_noise(
        Arguments{"--backend", "mlx", "--seed", "42", "--draws", "2", "--counts", "4,5,6", "out"});
    KINOMTL_EXPECT(mlx.backend == NoiseBackend::mlx && mlx.seed == 42 && mlx.draws == 2 &&
                       mlx.counts == std::vector<std::int64_t>({4, 5, 6}) && mlx.output == "out",
                   "noise: MLX's stream after two draws");
    const dev::NoiseRunRequest torch = dev::read_noise(
        Arguments{"--seed", "18446744073709551615", "--offset", "3", "--counts", "1,2", "out"});
    KINOMTL_EXPECT(torch.backend == NoiseBackend::torch_mps &&
                       torch.seed == 18446744073709551615ull && torch.philox_blocks == 3 &&
                       torch.counts == std::vector<std::int64_t>({1, 2}),
                   "noise: torch-mps's stream from a block, any 64-bit seed");
    const dev::NoiseRunRequest patched =
        dev::read_noise(Arguments{"--backend", "mlx", "--f16", "--patches", "3,2,8,12,4", "--seed",
                                  "5", "--counts", "576", "out"});
    KINOMTL_EXPECT(patched.f16 && patched.channels == 3 && patched.frames == 2 &&
                       patched.height == 8 && patched.width == 12 && patched.patch == 4 &&
                       !torch.f16 && torch.patch == 0,
                   "noise: F16 draws patchified as [3, 2, 8, 12] by 4; in order and F32 without");
    KINOMTL_EXPECT(refusal([] {
                       dev::read_noise(
                           Arguments{"--patches", "3,2,8,12", "--seed", "1", "--counts", "1", "o"});
                   }) == "--patches takes C,F,H,W,P" &&
                       refusal([] {
                           dev::read_noise(Arguments{"--patches", "3,2,8,12,4,1", "--seed", "1",
                                                     "--counts", "1", "o"});
                       }) == "--patches takes C,F,H,W,P" &&
                       refusal([] {
                           dev::read_noise(Arguments{"--patches", "3,0,8,12,4", "--seed", "1",
                                                     "--counts", "1", "o"});
                       }) == "--patches takes five positive sides",
                   "noise: patches need five positive sides");
    KINOMTL_EXPECT(refusal([] { dev::read_noise(Arguments{"--seed", "1", "out"}); }) ==
                           "noise needs --counts" &&
                       refusal([] { dev::read_noise(Arguments{"--counts", "1", "out"}); }) ==
                           "noise needs --seed",
                   "noise: no counts, no seed");
    const dev::DurationArguments oracle = dev::read_duration(
        Arguments{"head", "--oracle", "--fps", "24000/1001", "--auto-duration-max", "20"});
    KINOMTL_EXPECT(oracle.head == "head" && oracle.oracle && oracle.input.empty() &&
                       oracle.rate.numerator == 24000 && oracle.rate.denominator == 1001 &&
                       oracle.bounds.min_seconds == 1.0 && oracle.bounds.max_seconds == 20.0,
                   "duration: the oracle streams at a rational rate, under another upper bound");
    const dev::DurationArguments station =
        dev::read_duration(Arguments{"head", "--input", "text", "--auto-duration-min", "2.5"});
    KINOMTL_EXPECT(station.input == "text" && !station.oracle && station.rate.numerator == 24 &&
                       station.rate.denominator == 1 && station.bounds.min_seconds == 2.5 &&
                       station.bounds.max_seconds == 30.0,
                   "duration: a station at 24 fps, over another lower bound");
    for (const Arguments& arguments :
         {Arguments{"head"}, Arguments{"head", "--oracle", "--input", "text"}}) {
        KINOMTL_EXPECT(refusal([&] { dev::read_duration(arguments); }) ==
                           "duration takes --input STATION or --oracle, one of them",
                       "duration: neither the station nor the oracle, or both");
    }
    KINOMTL_EXPECT(
        refusal([] {
            dev::read_duration(Arguments{"head", "--oracle", "--auto-duration-max", "soon"});
        }).contains("--auto-duration-max takes seconds, a finite number"),
        "duration: a bound that is no number");
    const dev::KernelArguments kernel = dev::read_kernel(Arguments{"winograd_conv3d", "in", "out"});
    KINOMTL_EXPECT(
        kernel.name == "winograd_conv3d" && kernel.input == "in" && kernel.output == "out",
        "kernel: the kernel and its files");
}

void check_text_commands() {
    const dev::TokenizeArguments files =
        dev::read_tokenize(Arguments{"--max-length", "64", "gemma", "prompts", "ids"});
    KINOMTL_EXPECT(!files.prompt && files.request.max_length == 64 &&
                       files.request.source == "gemma" && files.request.input == "prompts" &&
                       files.request.output == "ids",
                   "tokenize: a file of prompts");
    const dev::TokenizeArguments prompt =
        dev::read_tokenize(Arguments{"--prompt", "  A paper boat.\n", "gemma"});
    KINOMTL_EXPECT(prompt.prompt == "A paper boat." && prompt.request.source == "gemma",
                   "tokenize: one prompt, its ends stripped");
    KINOMTL_EXPECT(refusal([] {
                       dev::read_tokenize(Arguments{"--prompt", "x", "gemma", "in", "out"});
                   }) == "tokenize takes SOURCE",
                   "tokenize: files beside a prompt");

    const dev::GemmaRunRequest gemma =
        dev::read_gemma(Arguments{"--input", "states", "--hidden-states", "f16",
                                  "--model-generation", "2.3", "--layers", "0-47", "g", "o"});
    std::vector<int> every(48);
    for (int i = 0; i < 48; ++i) {
        every[static_cast<std::size_t>(i)] = i;
    }
    KINOMTL_EXPECT(gemma.input == "states" && gemma.hidden_states == runtime::DType::f16 &&
                       gemma.generation == ltx2::ModelGeneration::ltx23 && gemma.layers == every &&
                       !gemma.prompt && gemma.gemma == "g" && gemma.output == "o",
                   "gemma: Gemma 3's layers alone from states");
    KINOMTL_EXPECT(refusal([] { dev::read_gemma(Arguments{"g", "o"}); }) ==
                       "gemma needs a prompt option or --input",
                   "gemma: nothing to run on");

    const dev::TextRunRequest text =
        dev::read_text(Arguments{"--prompt-unconditional", "--max-length", "256", "g", "t", "o"});
    KINOMTL_EXPECT(text.prompt == "" && text.max_length == 256 && text.gemma == "g" &&
                       text.transformer == "t" && text.output == "o",
                   "text: the empty prompt");
    KINOMTL_EXPECT(refusal([] {
                       dev::read_text(Arguments{"--prompt", "x", "--input", "i", "g", "t", "o"});
                   }) == "text needs a prompt option or --input, one of them",
                   "text: a prompt and an input both");
}

void check_help() {
    std::vector<std::string_view> names;
    for (const dev::Command* command : dev::commands()) {
        const std::string help = command->help();
        KINOMTL_EXPECT(help.starts_with("usage: kinomtl-dev " + std::string(command->name) + " "),
                       std::string(command->name) + ": its help, from its options");
        names.push_back(command->name);
    }
    KINOMTL_EXPECT(names == std::vector<std::string_view>(
                                {"kernel", "decode", "transformer", "denoise", "upscale", "adain",
                                 "gauge", "coherence", "encode-image", "encode-video",
                                 "encode-audio", "noise", "tokenize", "gemma", "text", "duration"}),
                   "the commands, in the help's order");
}

}  // namespace

int main() {
    return test::run("commands", [] {
        check_decode();
        check_decode_mel();
        check_transformer_and_denoise();
        check_small_commands();
        check_text_commands();
        check_help();
    });
}
