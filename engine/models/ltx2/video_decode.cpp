#include "engine/models/ltx2/video_decode.hpp"

#include <algorithm>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "engine/audio/onset.hpp"
#include "engine/media/wav_writer.hpp"
#include "engine/models/ltx2/frame_writer.hpp"
#include "engine/runtime/clock.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/process.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/version.hpp"

namespace kinomtl::ltx2 {

namespace {

using runtime::Clock;
using runtime::DType;
using runtime::seconds_since;
using runtime::TensorView;

void add_profile(std::vector<DecodeProfileEntry>& entries, const std::string& name,
                 double seconds) {
    auto entry = std::find_if(entries.begin(), entries.end(),
                              [&](const DecodeProfileEntry& e) { return e.layer == name; });
    if (entry == entries.end()) {
        entries.push_back({name, 0, 0});
        entry = entries.end() - 1;
    }
    entry->commits += 1;
    entry->gpu_seconds += seconds;
}

// The audio decode, the onset repair and the audio files, in its own scope so the models'
// memory goes before the video decode's.
std::optional<DecodedAudio> decode_station_audio(runtime::Gpu& gpu,
                                                 const VideoDecodeRequest& request,
                                                 const runtime::SafetensorsFile& latent_file,
                                                 VideoDecodeReport& report) {
    const runtime::TensorInfo* info = latent_file.find(request.audio_tensor);
    // The audio files ask for the audio; the video takes it when the latent file holds it.
    const bool files = !request.waveform.empty() || !request.wav.empty() || !request.mel.empty();
    const bool wanted = files || (!request.video.empty() && !request.video_off);
    if (request.audio_off || !wanted) {
        return std::nullopt;
    }
    if (info == nullptr) {
        if (files) {
            throw Error(request.latent.string() + " has no " + request.audio_tensor +
                        " to write audio from");
        }
        return std::nullopt;
    }
    std::optional<DecodedAudio> decoded;
    std::vector<float> mel;
    {
        const runtime::BoundTensor latent(gpu, latent_file, *info);
        const runtime::SafetensorsFile checkpoint(
            request.audio_checkpoint.empty() ? request.checkpoint : request.audio_checkpoint);
        AudioDecodeOptions options = request.audio_options;
        std::optional<runtime::SafetensorsFile> mel_file;
        std::optional<runtime::BoundTensor> mel_input;
        if (!request.mel_input.empty()) {
            mel_file.emplace(request.mel_input);
            mel_input.emplace(gpu, *mel_file, mel_file->tensor(request.mel_input_tensor));
            options.mel_input = &mel_input->view;
        }
        if (!request.mel.empty()) {
            options.mel_output = &mel;
        }
        if (request.profile) {
            gpu.take_dispatch_timings();
            gpu.set_dispatch_timing(true);
        }
        decoded.emplace(decode_audio(gpu, checkpoint, latent.view, options, report.audio_report));
        if (request.profile) {
            gpu.set_dispatch_timing(false);
            for (const runtime::DispatchTiming& timing : gpu.take_dispatch_timings()) {
                add_profile(report.audio_kernels, timing.pipeline, timing.seconds);
                add_profile(report.audio_stage_kernels,
                            timing.command_buffer + " | " + timing.pipeline, timing.seconds);
            }
        }
    }
    if (!request.mel.empty()) {
        const runtime::SafetensorsWriter::Entry entries[] = {
            {"mel",
             DType::f32,
             {decoded->mel_frames, static_cast<std::int64_t>(mel.size()) / decoded->mel_frames / 2,
              2}}};
        runtime::SafetensorsWriter file(request.mel, request.leftovers, entries);
        file.write(std::as_bytes(std::span(mel)));
        file.finish();
    }
    report.audio = true;
    report.audio_samples = decoded->samples;
    report.audio_channels = decoded->channels;
    report.audio_rate = decoded->sample_rate;
    report.mel_frames = decoded->mel_frames;
    report.onset = audio::repair_onset(decoded->data(), decoded->samples, decoded->channels,
                                       decoded->sample_rate, request.onset);
    report.audio_peak_footprint = runtime::process_footprint().peak;
    if (!request.waveform.empty()) {
        const runtime::SafetensorsWriter::Entry entries[] = {
            {"waveform", DType::f32, {decoded->samples, decoded->channels}}};
        runtime::SafetensorsWriter file(
            request.waveform, request.leftovers, entries,
            std::map<std::string, std::string, std::less<>>{
                {"producer", std::string("kinomtl ") + version()},
                {"decoder", "LTX audio VAE decoder and vocoder with bandwidth extension"},
                {"sample_rate", std::to_string(decoded->sample_rate)},
                {"layout", "samples, channels (interleaved)"},
                {"onset_trim", request.onset.describe()},
                {"onset_trim_applied", report.onset.applied ? "true" : "false"}});
        file.write(std::as_bytes(decoded->data()));
        file.finish();
    }
    if (!request.wav.empty()) {
        media::write_wav(request.wav, request.leftovers, decoded->media_samples());
    }
    return decoded;
}

}  // namespace

VideoDecodeReport run_video_decode(const VideoDecodeRequest& request) {
    VideoDecodeReport report;
    runtime::Gpu gpu;
    const runtime::SafetensorsFile latent_file(request.latent);
    if (request.video_off && request.waveform.empty() && request.wav.empty()) {
        throw Error("an audio-only decode needs a waveform or WAV output");
    }
    const std::optional<DecodedAudio> audio =
        decode_station_audio(gpu, request, latent_file, report);
    if (request.video_off) {
        return report;
    }

    // The latent, bound in place, or copied when MLX's unpadded header leaves it misaligned.
    const runtime::TensorInfo& info = latent_file.tensor(request.latent_tensor);
    std::vector<std::int64_t> shape = info.shape;
    if (shape.size() == 5 && shape[0] == 1) {
        shape.erase(shape.begin());
    }
    if (shape.size() != 4) {
        throw Error(request.latent.string() + ": " + request.latent_tensor +
                    " must be [1, C, F, H, W] or [C, F, H, W]");
    }
    std::optional<runtime::FileWindows> latent_windows;
    runtime::Buffer latent_copy;
    TensorView latent;
    if (runtime::is_aligned(info)) {
        latent_windows.emplace(gpu, latent_file, runtime::Residency::activations,
                               [&](const runtime::TensorInfo& tensor) {
                                   return tensor.name == request.latent_tensor;
                               });
        const TensorView bound = latent_windows->view(info);
        latent = TensorView::dense(info.dtype, shape, bound.address, bound.host);
    } else {
        latent_copy =
            runtime::copy_to_buffer(gpu, latent_file, info, runtime::Residency::activations);
        latent = runtime::view(latent_copy, info.dtype, shape);
    }

    const auto bind_start = Clock::now();
    const runtime::SafetensorsFile checkpoint(request.checkpoint);
    const bool diffusion = request.decoder == VideoDecoderKind::diffusion;
    std::optional<ltx2::ConvVideoDecoder> conv;
    std::optional<ltx2::DiffusionVideoDecoder> diffuse;
    if (diffusion) {
        diffuse.emplace(gpu, checkpoint,
                        ltx2::DiffusionVideoDecoder::Options{.tiles = request.options,
                                                             .sharpening = request.sharpening,
                                                             .seed = request.seed,
                                                             .noise = request.noise});
        report.frames = 1 + (shape[1] - 1) * diffuse->config().time_scale();
        report.height = shape[2] * diffuse->config().space_scale();
        report.width = shape[3] * diffuse->config().space_scale();
    } else {
        conv.emplace(gpu, checkpoint, ltx2::ConvDecoderConfig::ltx(), request.options);
        report.frames = 1 + (shape[1] - 1) * conv->config().time_scale();
        report.height = shape[2] * conv->config().space_scale();
        report.width = shape[3] * conv->config().space_scale();
    }
    report.bind_seconds = seconds_since(bind_start);

    std::optional<media::AudioSamples> track;
    if (audio) {
        track = audio->media_samples();
    }
    std::map<std::string, std::string, std::less<>> metadata{
        {"tile_frames", request.options.tile_frames ? std::to_string(*request.options.tile_frames)
                                                    : std::string("automatic")},
        {"overlap_frames", std::to_string(request.options.overlap_frames)}};
    if (diffusion) {
        metadata.insert(
            {{"seed", std::to_string(request.seed)},
             {"noise_stream", request.noise == NoiseBackend::mlx ? kMlxBackend : kTorchMpsBackend},
             {"vae_sharpen", text::shortest(request.sharpening.sharpen)},
             {"vae_sharpen_radius", text::shortest(request.sharpening.sharpen_radius)}});
    }
    FrameWriter writer = open_frame_writer(
        gpu, {.frames = request.frames,
              .video = request.video,
              .pngs = request.vae_frames,
              .leftovers = request.leftovers,
              .count = report.frames,
              .width = report.width,
              .height = report.height,
              .rate = request.frame_rate,
              .audio = track ? &*track : nullptr,
              .decoder = diffusion ? "LTX diffusion video decoder" : "LTX conv video decoder",
              .metadata = std::move(metadata)});
    // Profiling times every commit and every dispatch of this one decode. A second decode would
    // plan afresh while the first one's memory is still being returned, so it could take another
    // plan, or, held to the first one's, overcommit the machine. The timestamps slow the decode
    // slightly.
    if (request.profile) {
        gpu.take_timings();
        gpu.take_dispatch_timings();
        gpu.set_timing(true);
        gpu.set_dispatch_timing(true);
    }
    const auto decode_start = Clock::now();
    if (diffusion) {
        diffuse->decode(latent, writer);
    } else {
        conv->decode(latent, writer);
    }
    report.decode_seconds = seconds_since(decode_start);
    if (request.profile) {
        gpu.finish();
        gpu.set_timing(false);
        gpu.set_dispatch_timing(false);
        for (const runtime::CommitTiming& timing : gpu.take_timings()) {
            // Labels are "decode tile N of M: layer".
            const std::size_t colon = timing.label.find(": ");
            const std::string layer =
                colon == std::string::npos ? timing.label : timing.label.substr(colon + 2);
            add_profile(report.profile, layer, timing.gpu_end - timing.gpu_start);
            report.gpu_busy_seconds += timing.gpu_end - timing.gpu_start;
        }
        for (const runtime::DispatchTiming& timing : gpu.take_dispatch_timings()) {
            const std::size_t colon = timing.command_buffer.find(": ");
            const std::string layer = colon == std::string::npos
                                          ? timing.command_buffer
                                          : timing.command_buffer.substr(colon + 2);
            add_profile(report.kernels, timing.pipeline, timing.seconds);
            add_profile(report.layer_kernels, layer + " | " + timing.pipeline, timing.seconds);
        }
    }
    if (writer.written() != report.frames) {
        throw Error("the decoder handed out " + std::to_string(writer.written()) + " of " +
                    std::to_string(report.frames) + " frames");
    }
    writer.finish();
    if (diffusion) {
        report.diffusion_memory = diffuse->memory();
        report.noise = diffuse->noise_state();
        report.tiles = report.diffusion_memory.tiles;
    } else {
        report.memory = conv->memory();
        report.tiles = report.memory.tiles;
    }
    report.peak_device_allocation = writer.peak();
    report.peak_footprint = runtime::process_footprint().peak;
    return report;
}

}  // namespace kinomtl::ltx2
