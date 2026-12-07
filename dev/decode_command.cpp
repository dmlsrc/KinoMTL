// `kinomtl-dev decode`: a saved LTX latent through the conv or the diffusion video decoder, and its
// audio latent through the audio decoder and the vocoder, written as frames, an MP4, PNGs, a
// waveform or a WAV.
#include <cmath>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

#include "config/ltx2/options.hpp"
#include "config/output_paths.hpp"
#include "config/user_paths.hpp"
#include "dev/commands.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/onset.hpp"
#include "kinomtl/sampling.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/print.hpp"

namespace kinomtl::dev {

namespace {

constexpr std::string_view kArguments = "CHECKPOINT LATENT";
constexpr std::string_view kAbout =
    "Decodes a saved LTX latent with the video decoder whose weights are in CHECKPOINT: the conv "
    "decoder of an LTX-2.3 checkpoint or LTX-2.5's conv VAE file, or with --video-vae diffusion "
    "the diffusion decoder of LTX-2.5's diffusion VAE file, which decodes either generation's "
    "latents; and reports times and memory. LATENT is a safetensors file holding the normalized "
    "latent, [1, C, F, H, W] or [C, F, H, W], such as a final-latent station. When an output "
    "takes audio and LATENT holds an audio latent, it is decoded first, by the audio VAE decoder "
    "and the vocoder, to 48 kHz stereo, its onset repaired.";

// What decode reads before it settles the request.
struct Arguments {
    ltx2::VideoDecodeRequest request;
    bool save_vae_frames = false;
    bool save_audio_sidecar = false;
    bool generate_audio = true;
    config::ltx2::VaeTiling tiling;
};

// A number option's value, finite.
double number(std::string_view option, std::string_view text) {
    const std::optional<double> value = text::number_text(text);
    if (!value || !std::isfinite(*value)) {
        throw cli::UsageError(std::string(option) + " takes a number, not " + std::string(text));
    }
    return *value;
}

std::vector<cli::Option> options(Arguments& a) {
    ltx2::VideoDecodeRequest& r = a.request;
    using Precision = ltx2::Vocoder::Precision;
    using ltx2::Fp32Transforms;
    return {
        cli::choice("--video-vae",
                    "the video decoder: conv (the default) or diffusion, LTX-2.5's one-step "
                    "diffusion decoder",
                    {{"conv", ltx2::VideoDecoderKind::conv},
                     {"diffusion", ltx2::VideoDecoderKind::diffusion}},
                    r.decoder),
        cli::count("--seed", "S", "the diffusion decoder's noise seed (default 42)", r.seed),
        cli::choice("--noise-stream",
                    "the diffusion decoder's noise: torch-mps (the default) or mlx, drawn in FP16",
                    {{"torch-mps", NoiseBackend::torch_mps}, {"mlx", NoiseBackend::mlx}}, r.noise),
        cli::value(
            "--vae-sharpen", "A",
            "the diffusion decoder's context sharpening, 0 (the default, off) to 10",
            [&r](std::string_view text) { r.sharpening.sharpen = number("--vae-sharpen", text); }),
        cli::value("--vae-sharpen-radius", "R",
                   "the sharpening's radius in output pixels, above 0 and at most 8 (default 2)",
                   [&r](std::string_view text) {
                       r.sharpening.sharpen_radius = number("--vae-sharpen-radius", text);
                   }),
        cli::value("--output", "PATH",
                   "encode the frames to PATH, a new HEVC Main 10 MP4 (BT.709, 10-bit video range, "
                   "4:2:0), with the audio as Apple Lossless",
                   [&r](std::string_view text) {
                       r.video =
                           config::normalized_video_path(config::expand_user(std::string(text)));
                   }),
        cli::toggle("--save-vae-frames",
                    "also write the frames as 8-bit sRGB PNGs beside it, as generate does: "
                    "STEM_vae_frames/",
                    a.save_vae_frames),
        cli::toggle("--save-audio-sidecar", "also write the audio beside it: STEM.wav, float32",
                    a.save_audio_sidecar),
        cli::value(
            "--save-frames", "PATH",
            "write the frames to PATH, a new safetensors file holding frames, F16 "
            "[F, H, W, 3] on the decoder's [-1, 1] scale, unclamped",
            [&r](std::string_view text) { r.frames = config::expand_user(std::string(text)); }),
        cli::path("--waveform", "PATH",
                  "write the audio to PATH, a new safetensors file holding waveform, F32 "
                  "[samples, 2]",
                  r.waveform),
        cli::value("--audio-vae-path", "PATH",
                   "the audio VAE and vocoder weights (default CHECKPOINT; LTX-2.5: its audio VAE "
                   "file)",
                   [&r](std::string_view text) {
                       r.audio_checkpoint = config::expand_user(std::string(text));
                   }),
        cli::text("--audio-tensor", "NAME", "the audio latent's tensor name (default audio_latent)",
                  r.audio_tensor),
        cli::choice("--audio-precision",
                    "the vocoder's types: fp32 (the default), mixed (FP16 activations "
                    "and weights, FP32 sums and residual stream) or fp16",
                    {{"fp32", Precision::fp32()},
                     {"mixed", Precision::mixed()},
                     {"fp16", Precision::fp16()}},
                    r.audio_options.precision),
        cli::value("--audio-onset-trim", "TRIM",
                   "the onset repair, as for generate: auto (the default), off, or a "
                   "duration in milliseconds to zero always",
                   [&r](std::string_view text) { r.onset = OnsetTrim::parse(text); }),
        cli::path("--mel", "PATH",
                  "for validation: write the audio decoder's mel to PATH, a new safetensors file "
                  "holding mel, F32 [T, 64, 2]",
                  r.mel),
        cli::value("--mel-input", "FILE[:T]",
                   "for validation: vocode tensor T (default mel) of FILE, F32 or F16 "
                   "[T, 64, 2], instead of the decoder's mel",
                   [&r](std::string_view spec) {
                       const std::size_t colon = spec.rfind(':');
                       r.mel_input = std::string(spec.substr(0, colon));
                       if (colon != std::string_view::npos) {
                           r.mel_input_tensor = std::string(spec.substr(colon + 1));
                       }
                   }),
        cli::toggle("--generate-audio",
                    "decode the audio when an output takes it (the default); --no-generate-audio "
                    "decodes none",
                    a.generate_audio),
        cli::flag("--audio-only", "decode no video; needs --waveform or --save-audio-sidecar",
                  r.video_off),
        cli::value("--fps", "RATE", "the video's frame rate, as for generate (default 24)",
                   [&r](std::string_view text) {
                       r.frame_rate = config::ltx2::parse_frame_rate("--fps", text);
                   }),
        cli::text("--latent-tensor", "NAME", "the latent's tensor name (default video_latent)",
                  r.latent_tensor),
        cli::choice<std::optional<std::string>>(
            "--vae-tiling",
            "the temporal tiles, as for generate: auto (the default), the longest that fit the "
            "memory budget, overlapping by 8 frames; single, one tile; custom, "
            "--vae-temporal-tile-frames overlapping by --vae-temporal-overlap-frames",
            {{"auto", "auto"}, {"single", "single"}, {"custom", "custom"}}, a.tiling.mode),
        cli::value("--vae-temporal-tile-frames", "N",
                   "custom tiles' frames (default 256); "
                   "alone, it selects custom",
                   [&a](std::string_view text) {
                       a.tiling.tile_frames =
                           cli::read_count<std::int64_t>("--vae-temporal-tile-frames", text);
                   }),
        cli::value("--vae-temporal-overlap-frames", "N",
                   "custom tiles' overlap (default 24); alone, it selects custom",
                   [&a](std::string_view text) {
                       a.tiling.overlap_frames =
                           cli::read_count<std::int64_t>("--vae-temporal-overlap-frames", text);
                   }),
        cli::value("--memory-gib", "N",
                   "the decode's memory budget (default: what the system has without swapping, "
                   "less 4 GiB)",
                   [&r](std::string_view text) {
                       r.options.memory_budget = cli::read_count<std::size_t>("--memory-gib", text)
                                                 << 30;
                   }),
        cli::value("--band-mib", "N", "MiB per Winograd band buffer (default 128)",
                   [&r](std::string_view text) {
                       r.options.band_budget = cli::read_count<std::size_t>("--band-mib", text)
                                               << 20;
                   }),
        cli::flag("--resident-filters", "keep every layer's transformed filters",
                  r.options.resident_filters),
        cli::flag("--profile",
                  "report the GPU time of each layer and kernel, summed over the tiles", r.profile),
        cli::choice("--fp32-transforms",
                    "the layers that keep Winograd-transformed inputs in FP32: none (the "
                    "default), output (the output convolution) or all",
                    {{"none", Fp32Transforms::none},
                     {"output", Fp32Transforms::output},
                     {"all", Fp32Transforms::all}},
                    r.options.fp32_transforms),
    };
}

std::string help() {
    Arguments scratch;
    return cli::command_help("kinomtl-dev", "decode", kArguments, kAbout, options(scratch));
}

int run(std::span<const std::string_view> arguments, Leftovers* leftovers) {
    ltx2::VideoDecodeRequest request = read_decode(arguments);
    request.leftovers = leftovers;
    const ltx2::VideoDecodeReport report = ltx2::run_video_decode(request);
    if (report.audio) {
        const ltx2::AudioDecodeReport& a = report.audio_report;
        kinomtl::text::print(stdout,
                             "audio_samples: {:d}\naudio_channels: {:d}\naudio_sample_rate: "
                             "{:d}\nmel_frames: {:d}\naudio_bind_seconds: "
                             "{:.3f}\naudio_decode_seconds: {:.3f}\nvocode_seconds: {:.3f}\n",
                             static_cast<long long>(report.audio_samples), report.audio_channels,
                             report.audio_rate, static_cast<long long>(report.mel_frames),
                             a.bind_seconds, a.decode_seconds, a.vocode_seconds);
        kinomtl::text::print(
            stdout,
            "audio_mapped_bytes: {:d}\naudio_filter_bytes: {:d}\naudio_activation_bytes: "
            "{:d}\naudio_scratch_bytes: {:d}\nvocoder_mapped_bytes: {:d}\nvocoder_weight_bytes: "
            "{:d}\nvocoder_signal_bytes: {:d}\naudio_peak_footprint_bytes: {:d}\n",
            a.decoder_memory.mapped + 0, a.decoder_memory.filters, a.decoder_memory.activations,
            a.decoder_memory.scratch, a.vocoder_memory.mapped, a.vocoder_memory.weights,
            a.vocoder_memory.signals, static_cast<unsigned long long>(report.audio_peak_footprint));
        kinomtl::text::print(stdout,
                             "onset_trim: {}\nonset_detected: {}\nonset_zeroed_samples: {:d}\n",
                             request.onset.describe().c_str(), report.onset.detected ? "yes" : "no",
                             static_cast<long long>(report.onset.zeroed));
        for (const ltx2::DecodeProfileEntry& entry : report.audio_kernels) {
            kinomtl::text::print(stdout, "audio kernel: {}: {:d} dispatches, {:.3f} s\n",
                                 entry.layer.c_str(), entry.commits, entry.gpu_seconds);
        }
        for (const ltx2::DecodeProfileEntry& entry : report.audio_stage_kernels) {
            kinomtl::text::print(stdout, "audio stage kernel: {}: {:d} dispatches, {:.3f} s\n",
                                 entry.layer.c_str(), entry.commits, entry.gpu_seconds);
        }
    }
    if (request.video_off) {
        return 0;
    }
    kinomtl::text::print(stdout, "frames: {:d}\nheight: {:d}\nwidth: {:d}\ntiles: {:d}\n",
                         static_cast<long long>(report.frames),
                         static_cast<long long>(report.height),
                         static_cast<long long>(report.width), report.tiles);
    if (request.decoder == ltx2::VideoDecoderKind::conv) {
        kinomtl::text::print(stdout, "tile_frames: {:d}\nmemory_budget_bytes: {:d}\n",
                             static_cast<long long>(report.memory.tile_frames),
                             report.memory.budget);
    }
    kinomtl::text::print(stdout, "bind_seconds: {:.3f}\ndecode_seconds: {:.3f}\n",
                         report.bind_seconds, report.decode_seconds);
    if (request.decoder == ltx2::VideoDecoderKind::diffusion) {
        const ltx2::DiffusionVideoDecoder::Memory& m = report.diffusion_memory;
        kinomtl::text::print(
            stdout,
            "plan_tile_frames: {:d}\nplan_overlap_frames: {:d}\nplan_tile_pixels: "
            "{:d}\nplan_overlap_pixels: {:d}\nmemory_budget_bytes: {:d}\nweight_bytes: "
            "{:d}\nbuffer_bytes: {:d}\nfeature_bytes: {:d}\n",
            static_cast<long long>(m.plan.tile_frames),
            static_cast<long long>(m.plan.overlap_frames),
            static_cast<long long>(m.plan.tile_pixels),
            static_cast<long long>(m.plan.overlap_pixels), m.budget, m.weights, m.buffers,
            m.features);
        kinomtl::text::print(
            stdout,
            "noise_stream: {}\nnoise_seed: {:d}\nnoise_draws: {:d}\n"
            "noise_elements: {:d}\nnoise_philox_blocks: {:d}\n",
            report.noise.backend == NoiseBackend::mlx ? kMlxBackend : kTorchMpsBackend,
            static_cast<unsigned long long>(report.noise.seed),
            static_cast<long long>(report.noise.draws),
            static_cast<long long>(report.noise.elements),
            static_cast<unsigned long long>(report.noise.philox_blocks));
    } else {
        kinomtl::text::print(
            stdout,
            "mapped_weight_bytes: {:d}\nresident_filter_bytes: {:d}\nactivation_bytes: "
            "{:d}\nscratch_bytes: {:d}\noverlap_frame_bytes: {:d}\n",
            report.memory.mapped, report.memory.filters, report.memory.activations,
            report.memory.scratch, report.memory.frames);
    }
    kinomtl::text::print(stdout, "peak_device_allocation_bytes: {:d}\npeak_footprint_bytes: {:d}\n",
                         report.peak_device_allocation,
                         static_cast<unsigned long long>(report.peak_footprint));
    if (request.profile) {
        kinomtl::text::print(stdout, "gpu_busy_seconds: {:.3f}\n", report.gpu_busy_seconds);
        for (const ltx2::DecodeProfileEntry& entry : report.profile) {
            kinomtl::text::print(stdout, "profile: {}: {:d} commits, {:.3f} s\n",
                                 entry.layer.c_str(), entry.commits, entry.gpu_seconds);
        }
        for (const ltx2::DecodeProfileEntry& entry : report.kernels) {
            kinomtl::text::print(stdout, "kernel: {}: {:d} dispatches, {:.3f} s\n",
                                 entry.layer.c_str(), entry.commits, entry.gpu_seconds);
        }
        for (const ltx2::DecodeProfileEntry& entry : report.layer_kernels) {
            kinomtl::text::print(stdout, "layer kernel: {}: {:d} dispatches, {:.3f} s\n",
                                 entry.layer.c_str(), entry.commits, entry.gpu_seconds);
        }
    }
    if (!request.vae_frames.empty()) {
        kinomtl::text::print(stdout, "vae_frames: {}\n", request.vae_frames.c_str());
    }
    return 0;
}

}  // namespace

ltx2::VideoDecodeRequest read_decode(std::span<const std::string_view> arguments) {
    Arguments a;
    const std::vector<std::string_view> positionals = cli::parse("decode", arguments, options(a));
    cli::expect_positionals("decode", positionals, {"CHECKPOINT", "LATENT"});
    ltx2::VideoDecodeRequest& request = a.request;
    request.checkpoint = std::string(positionals[0]);
    request.latent = std::string(positionals[1]);
    request.audio_off = !a.generate_audio;
    a.tiling.apply(request.options);
    if (request.decoder == ltx2::VideoDecoderKind::conv && request.sharpening.sharpen != 0.0) {
        throw Error(
            "decode: --vae-sharpen sharpens the diffusion decoder's context; the conv "
            "decoder has none");
    }
    if (a.save_vae_frames || a.save_audio_sidecar) {
        if (request.video.empty()) {
            throw Error(
                "decode: --save-vae-frames and --save-audio-sidecar write beside --output, which "
                "is missing");
        }
        const config::OutputBundle bundle = config::output_bundle(request.video);
        if (a.save_vae_frames) {
            request.vae_frames = bundle.vae_frames;
        }
        if (a.save_audio_sidecar) {
            request.wav = bundle.audio_waveform;
        }
    }
    return request;
}

extern const Command kDecode{
    .name = "decode",
    .summary = "a saved latent through a video decoder, and its audio through the vocoder",
    .help = help,
    .run = run,
};

}  // namespace kinomtl::dev
