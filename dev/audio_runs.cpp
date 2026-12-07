#include "dev/audio_runs.hpp"

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <vector>

#include "engine/runtime/clock.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/process.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/version.hpp"

namespace kinomtl::dev {

namespace {

using runtime::Clock;
using runtime::DType;
using runtime::seconds_since;
using runtime::TensorView;

template <class T>
std::span<const std::byte> bytes_of(const std::vector<T>& values) {
    return std::as_bytes(std::span(values));
}

// The rate in a waveform file's metadata, a positive integer.
std::optional<int> metadata_rate(const runtime::SafetensorsFile& file) {
    const auto& metadata = file.metadata();
    const auto found = metadata.find("sample_rate");
    if (found == metadata.end()) {
        return std::nullopt;
    }
    int rate = 0;
    const std::string& text = found->second;
    const auto [end, error] = std::from_chars(text.data(), std::to_address(text.end()), rate);
    if (error != std::errc() || end != std::to_address(text.end()) || rate <= 0) {
        throw Error(file.path().string() + ": its sample_rate, " + text +
                    ", is not a positive integer");
    }
    return rate;
}

void refuse_existing(const std::filesystem::path& path) {
    if (!path.empty() && std::filesystem::exists(path)) {
        throw Error(path.string() + " exists; the output must be a new file");
    }
}

}  // namespace

AudioEncodeReport run_audio_encode(const AudioEncodeRequest& request) {
    for (const std::filesystem::path* path : {&request.output, &request.mel, &request.resampled}) {
        refuse_existing(*path);
    }
    if (request.from_mel && (!request.mel.empty() || !request.resampled.empty())) {
        throw Error(
            "encode-audio: a given log-mel has no front end to write the mel or the "
            "resampled audio of");
    }
    if (request.repeats < 1) {
        throw Error("encode-audio: at least one encode");
    }
    AudioEncodeReport report;
    runtime::Gpu gpu;
    const runtime::SafetensorsFile input(request.input);
    const std::string name =
        request.tensor.empty() ? (request.from_mel ? "mel" : "waveform") : request.tensor;
    const runtime::TensorInfo& info = input.tensor(name);
    // A copy in GPU memory, so that no encode reads the file.
    const runtime::Buffer source =
        runtime::copy_to_buffer(gpu, input, info, runtime::Residency::activations);

    auto start = Clock::now();
    const runtime::SafetensorsFile checkpoint(request.checkpoint);
    const ltx2::AudioEncoderConfig config = ltx2::AudioEncoderConfig::ltx();
    ltx2::AudioEncoder::Options options;
    options.band_budget = request.band_budget;
    options.filter_slab = request.resident_filters ? 0 : options.filter_slab;
    options.fp32_transforms = request.fp32_transforms;
    ltx2::AudioEncoder encoder(gpu, checkpoint, config, options);
    report.bind_seconds = seconds_since(start);

    TensorView given;
    if (request.from_mel) {
        if (info.shape.size() != 3) {
            throw Error(request.input.string() + ": " + name + " must be [T, " +
                        std::to_string(config.mel_bins) + ", " +
                        std::to_string(config.in_channels) + "]");
        }
        given = runtime::view(source, info.dtype, info.shape);
        report.frames = report.mel_frames = info.shape[0];
    } else {
        if (info.dtype != DType::f32 || info.shape.empty() || info.shape.size() > 2) {
            throw Error(request.input.string() + ": " + name +
                        " must be F32 [frames, channels] or [frames]");
        }
        report.frames = info.shape[0];
        report.channels = info.shape.size() == 2 ? info.shape[1] : 1;
        given = runtime::view(source, DType::f32, {report.frames, report.channels});
        const std::optional<int> rate =
            request.sample_rate ? request.sample_rate : metadata_rate(input);
        if (!rate) {
            throw Error(request.input.string() +
                        " gives no sample_rate in its metadata; give --sample-rate");
        }
        report.rate = *rate;
        report.samples = config.resampled_frames(report.frames, report.rate);
        report.mel_frames = config.mel_frames(report.samples);
    }
    report.latent_frames = config.latent_frames(report.mel_frames);
    const std::int64_t features = config.latent_features();
    runtime::Buffer latent =
        gpu.new_buffer(static_cast<std::size_t>(report.latent_frames * features) * 2,
                       runtime::Storage::shared, runtime::Residency::activations, "audio latent");
    const TensorView latent_view =
        runtime::view(latent, DType::f16, {report.latent_frames, features});
    runtime::Buffer mel;
    runtime::Buffer resampled;
    TensorView mel_view, resampled_view;
    ltx2::AudioFrontEndOutputs front_end;
    if (!request.mel.empty()) {
        mel = runtime::shared_buffer(
            gpu,
            static_cast<std::size_t>(report.mel_frames * config.mel_bins * config.in_channels) * 4,
            runtime::Residency::activations, "log-mel");
        mel_view = runtime::view(mel, DType::f32,
                                 {report.mel_frames, config.mel_bins, config.in_channels});
        front_end.mel = &mel_view;
    }
    if (!request.resampled.empty()) {
        resampled = runtime::shared_buffer(
            gpu, static_cast<std::size_t>(report.samples * report.channels) * 4,
            runtime::Residency::activations, "resampled audio");
        resampled_view = runtime::view(resampled, DType::f32, {report.samples, report.channels});
        front_end.resampled = &resampled_view;
    }
    for (int repeat = 0; repeat < request.repeats; ++repeat) {
        const bool profiled = request.profile && repeat + 1 == request.repeats;
        if (profiled) {
            gpu.finish();
            (void)gpu.take_timings();
            gpu.set_timing(true);
        }
        start = Clock::now();
        if (request.from_mel) {
            encoder.encode_mel(given, latent_view);
        } else {
            encoder.encode(given, report.rate, latent_view, front_end);
        }
        report.encode_seconds.push_back(seconds_since(start));
        if (profiled) {
            gpu.finish();
            gpu.set_timing(false);
            for (const runtime::CommitTiming& timing : gpu.take_timings()) {
                report.layers.emplace_back(timing.label, timing.gpu_end - timing.gpu_start);
            }
        }
    }
    report.memory = encoder.memory();
    report.peak_footprint = runtime::process_footprint().peak;

    // The token-major latent [T', Z M'] as a station holds it, channels first [1, Z, T', M'].
    const std::int64_t frames = report.latent_frames;
    const std::int64_t channels = config.latent_channels;
    const std::int64_t bins = config.latent_bins();
    const auto tokens = latent.bytes().values<_Float16>();
    std::vector<_Float16> planar(static_cast<std::size_t>(frames * features));
    for (std::int64_t c = 0; c < channels; ++c) {
        for (std::int64_t t = 0; t < frames; ++t) {
            for (std::int64_t m = 0; m < bins; ++m) {
                planar[static_cast<std::size_t>((c * frames + t) * bins + m)] =
                    tokens[static_cast<std::size_t>(t * features + c * bins + m)];
            }
        }
    }
    const std::map<std::string, std::string, std::less<>> metadata = {
        {"producer", std::string("kinomtl ") + version()},
        {"encoder", "LTX audio VAE encoder, normalized means"},
        {"input_rate", std::to_string(report.rate)},
        {"mel_frames", std::to_string(report.mel_frames)}};
    const runtime::TensorData tensors[] = {
        {"audio_latent", DType::f16, {1, channels, frames, bins}, bytes_of(planar)}};
    runtime::write_safetensors(request.output, request.leftovers, tensors, metadata);
    if (!request.mel.empty()) {
        const auto values = mel.bytes().values<float>();
        const std::vector<float> copy(values.begin(), values.begin() + mel_view.numel());
        const runtime::TensorData mel_tensors[] = {
            {"mel",
             DType::f32,
             {report.mel_frames, config.mel_bins, config.in_channels},
             bytes_of(copy)}};
        runtime::write_safetensors(request.mel, request.leftovers, mel_tensors,
                                   {{"producer", std::string("kinomtl ") + version()}});
    }
    if (!request.resampled.empty()) {
        const auto values = resampled.bytes().values<float>();
        const std::vector<float> copy(values.begin(), values.begin() + resampled_view.numel());
        const runtime::TensorData audio_tensors[] = {
            {"waveform", DType::f32, {report.samples, report.channels}, bytes_of(copy)}};
        runtime::write_safetensors(request.resampled, request.leftovers, audio_tensors,
                                   {{"producer", std::string("kinomtl ") + version()},
                                    {"sample_rate", std::to_string(config.sample_rate)},
                                    {"layout", "samples, channels (interleaved)"}});
    }
    return report;
}

}  // namespace kinomtl::dev
