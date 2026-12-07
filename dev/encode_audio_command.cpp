// `kinomtl-dev encode-audio`: a saved waveform through LTX's audio front end and encoder into an
// audio latent that `kinomtl-dev decode` reads, or a given log-mel through the encoder alone.
#include <cstdio>
#include <string>
#include <vector>

#include "cli/usage.hpp"
#include "dev/audio_runs.hpp"
#include "dev/commands.hpp"
#include "kinomtl/text/print.hpp"

namespace kinomtl::dev {

namespace {

constexpr std::string_view kArguments = "CHECKPOINT INPUT OUTPUT";
constexpr std::string_view kAbout =
    "Encodes the waveform of INPUT with LTX's audio VAE encoder in CHECKPOINT (an LTX-2.3 "
    "checkpoint or LTX-2.5's audio VAE file): resampled to 16 kHz when it is not, its stereo "
    "log-mel spectrogram (n_fft 1024, hop 160, 64 slaney bands to 8 kHz; mono feeds both "
    "channels), then the encoder's normalized means, written to OUTPUT, a new safetensors file, "
    "as audio_latent, F16 [1, 8, T, 16], the layout decode reads. INPUT holds waveform, F32 "
    "[frames, channels] with the channels interleaved (one or two) or [frames], and its rate as "
    "sample_rate in its metadata, as decode's --waveform writes it.";

std::vector<cli::Option> options(AudioEncodeRequest& r) {
    return {
        cli::text("--input-tensor", "NAME",
                  "INPUT's tensor (default waveform, or mel with --from-mel)", r.tensor),
        cli::value("--sample-rate", "HZ", "the waveform's rate, over INPUT's sample_rate",
                   [&r](std::string_view text) {
                       r.sample_rate = cli::read_count<int>("--sample-rate", text);
                   }),
        cli::flag("--from-mel",
                  "for validation: encode INPUT's log-mel, F32, F16 or BF16 [T, 64, 2], as the "
                  "encoder reads its own (rounded to FP16), with no front end",
                  r.from_mel),
        cli::path("--mel", "PATH",
                  "for validation: write the log-mel the encoder reads, before its rounding to "
                  "FP16, to PATH, a new safetensors file holding mel, F32 [T, 64, 2]",
                  r.mel),
        cli::path("--resampled", "PATH",
                  "for validation: write the 16 kHz audio the log-mel is taken from to PATH, a new "
                  "safetensors file holding waveform, F32 [frames, channels]",
                  r.resampled),
        cli::count("--repeat", "N", "encode N times, each timed (default 1)", r.repeats),
        cli::flag("--profile", "report the GPU time of each layer of the last encode", r.profile),
        cli::flag("--resident-filters",
                  "keep every convolution's transformed filters from the bind, instead of "
                  "transforming them as each runs",
                  r.resident_filters),
        cli::choice("--fp32-transforms",
                    "the convolutions that keep Winograd-transformed inputs in FP32: none (the "
                    "default), output (the output convolution) or all",
                    {{"none", ltx2::Fp32Transforms::none},
                     {"output", ltx2::Fp32Transforms::output},
                     {"all", ltx2::Fp32Transforms::all}},
                    r.fp32_transforms),
        cli::value("--band-mib", "N", "MiB per Winograd band buffer (default 128)",
                   [&r](std::string_view text) {
                       r.band_budget = cli::read_count<std::size_t>("--band-mib", text) << 20;
                   }),
    };
}

std::string help() {
    AudioEncodeRequest scratch;
    return cli::command_help("kinomtl-dev", "encode-audio", kArguments, kAbout, options(scratch));
}

int run(std::span<const std::string_view> arguments, Leftovers* leftovers) {
    AudioEncodeRequest request = read_encode_audio(arguments);
    request.leftovers = leftovers;
    const AudioEncodeReport report = run_audio_encode(request);
    if (request.from_mel) {
        kinomtl::text::print(stdout, "mel_frames: {:d}\n", static_cast<long long>(report.frames));
    } else {
        kinomtl::text::print(stdout,
                             "input_frames: {:d}\ninput_channels: {:d}\ninput_rate: {:d}\n"
                             "samples_16k: {:d}\nmel_frames: {:d}\n",
                             static_cast<long long>(report.frames),
                             static_cast<long long>(report.channels), report.rate,
                             static_cast<long long>(report.samples),
                             static_cast<long long>(report.mel_frames));
    }
    kinomtl::text::print(stdout, "latent_frames: {:d}\nbind_seconds: {:.3f}\n",
                         static_cast<long long>(report.latent_frames), report.bind_seconds);
    for (const double seconds : report.encode_seconds) {
        kinomtl::text::print(stdout, "encode_seconds: {:.4f}\n", seconds);
    }
    kinomtl::text::print(stdout,
                         "mapped_bytes: {:d}\nfilter_bytes: {:d}\nactivation_bytes: {:d}\n"
                         "scratch_bytes: {:d}\npeak_footprint_bytes: {:d}\n",
                         report.memory.mapped, report.memory.filters, report.memory.activations,
                         report.memory.scratch,
                         static_cast<unsigned long long>(report.peak_footprint));
    double total = 0.0;
    for (const auto& [label, seconds] : report.layers) {
        kinomtl::text::print(stdout, "profile: {}: {:.4f} s\n", label.c_str(), seconds);
        total += seconds;
    }
    if (request.profile) {
        kinomtl::text::print(stdout, "gpu_seconds: {:.4f}\n", total);
    }
    return 0;
}

}  // namespace

AudioEncodeRequest read_encode_audio(std::span<const std::string_view> arguments) {
    AudioEncodeRequest request;
    const std::vector<std::string_view> positionals =
        cli::parse("encode-audio", arguments, options(request));
    cli::expect_positionals("encode-audio", positionals, {"CHECKPOINT", "INPUT", "OUTPUT"});
    if (request.repeats < 1) {
        throw cli::UsageError("--repeat takes a count of 1 or more");
    }
    if (request.from_mel && (!request.mel.empty() || !request.resampled.empty())) {
        throw cli::UsageError(
            "encode-audio --from-mel runs no front end to write --mel or --resampled from");
    }
    if (request.from_mel && request.sample_rate) {
        throw cli::UsageError("encode-audio --from-mel takes no --sample-rate");
    }
    if (request.sample_rate && *request.sample_rate == 0) {
        throw cli::UsageError("--sample-rate takes a rate above 0");
    }
    request.checkpoint = std::string(positionals[0]);
    request.input = std::string(positionals[1]);
    request.output = std::string(positionals[2]);
    return request;
}

extern const Command kEncodeAudio{
    .name = "encode-audio",
    .summary = "a saved waveform through the audio front end and encoder into an audio latent",
    .help = help,
    .run = run,
};

}  // namespace kinomtl::dev
