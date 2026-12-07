// A decode on its own: a saved LTX station's video latent decoded by the conv or the diffusion
// video decoder, its frames written for a validation run, encoded to HEVC, or both; and its audio
// latent, when an output takes it, decoded first by the audio VAE decoder and the vocoder, its
// onset repaired, written as a waveform for validation, a WAV sidecar, the MP4's Apple Lossless
// track, or any of them. The command line reaches it through `kinomtl-dev decode`.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "engine/models/ltx2/audio_decode.hpp"
#include "engine/models/ltx2/conv_video_decoder.hpp"
#include "engine/models/ltx2/diffusion_video_decoder.hpp"
#include "kinomtl/frame_rate.hpp"
#include "kinomtl/leftovers.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/onset.hpp"
#include "kinomtl/sampling.hpp"

namespace kinomtl::ltx2 {

struct VideoDecodeRequest {
    // An LTX checkpoint or a conv VAE file for the conv decoder; LTX-2.5's diffusion VAE file for
    // the diffusion decoder.
    std::filesystem::path checkpoint;
    VideoDecoderKind decoder = VideoDecoderKind::conv;
    // A safetensors file holding the normalized latent, [1, C, F, H, W] or [C, F, H, W], as a
    // final-latent station does.
    std::filesystem::path latent;
    std::string latent_tensor = "video_latent";
    // Where to write the frames, a new safetensors file holding `frames`, F16 [F, H, W, 3] in the
    // decoder's [-1, 1] range; empty to decode without writing them.
    std::filesystem::path frames;
    // Where to encode the frames, a new HEVC Main 10 MP4 (media::VideoWriter), at `frame_rate`;
    // empty to encode none.
    std::filesystem::path video;
    // Where to write the frames as images, a new directory of PNGs (media::PngSequence); empty to
    // write none.
    std::filesystem::path vae_frames;
    FrameRate frame_rate;
    // Both decoders' tiles and memory budget; the Winograd settings are the conv decoder's.
    ltx2::ConvVideoDecoder::Options options;
    // The diffusion decoder's: its context's sharpening, and the seed and stream of its noise.
    DiffusionDecodeOptions sharpening;
    std::uint64_t seed = 42;
    NoiseBackend noise = NoiseBackend::torch_mps;
    // Collect each commit's GPU time for the report's profile.
    bool profile = false;
    // Skip the video decode: only the audio outputs are made.
    bool video_off = false;

    // The audio: decoded when the latent file holds `audio_tensor` and an output takes it (the
    // video, `waveform`, `wav` or `mel`), unless `audio_off`; a file without it is refused for
    // `waveform`, `wav` or `mel`. Its weights are in `audio_checkpoint`, an LTX-2.3 checkpoint or
    // LTX-2.5's audio VAE file; empty: `checkpoint`.
    bool audio_off = false;
    std::filesystem::path audio_checkpoint;
    std::string audio_tensor = "audio_latent";
    // A new safetensors file holding `waveform`, F32 [samples, channels] in [-1, 1], after the
    // onset repair; empty to write none.
    std::filesystem::path waveform;
    // A new float32 WAV sidecar; empty to write none.
    std::filesystem::path wav;
    // For validation: a new safetensors file holding the decoder's `mel`, F32 [T, mel bins,
    // channels]; and a mel to vocode instead, a safetensors file and its tensor, as that.
    std::filesystem::path mel;
    std::filesystem::path mel_input;
    std::string mel_input_tensor = "mel";
    AudioDecodeOptions audio_options;
    OnsetTrim onset;
    // The outputs' leftovers host (kinomtl/leftovers.hpp); with none, nothing is registered.
    Leftovers* leftovers = nullptr;
};

// GPU time per layer, summed over the tiles, in the order the layers first ran.
struct DecodeProfileEntry {
    std::string layer;
    std::size_t commits = 0;
    double gpu_seconds = 0;
};

struct VideoDecodeReport {
    std::int64_t frames = 0;
    std::int64_t height = 0;
    std::int64_t width = 0;
    std::size_t tiles = 0;
    double bind_seconds = 0;    // mapping the decoder's tensors and transforming filters
    double decode_seconds = 0;  // every tile, from the latent to the last frame handed out
    ltx2::ConvVideoDecoder::Memory memory;  // the conv decoder's
    // The diffusion decoder's memory and plan, and where its noise stream stopped.
    ltx2::DiffusionVideoDecoder::Memory diffusion_memory;
    ltx2::DiffusionVideoDecoder::NoiseState noise;
    std::size_t peak_device_allocation = 0;  // the device's allocated size, highest sample
    std::uint64_t peak_footprint = 0;        // the process's physical footprint at its peak
    // With request.profile: per layer, and the GPU's busy time over the decode's commits.
    std::vector<DecodeProfileEntry> profile;
    double gpu_busy_seconds = 0;
    // With request.profile: per kernel, and per layer and kernel (`layer | kernel`), from a
    // timestamp after every dispatch of the same decode.
    std::vector<DecodeProfileEntry> kernels;
    std::vector<DecodeProfileEntry> layer_kernels;

    // The audio, when decoded.
    bool audio = false;
    std::int64_t audio_samples = 0;
    int audio_channels = 0;
    int audio_rate = 0;
    std::int64_t mel_frames = 0;
    AudioDecodeReport audio_report;
    OnsetResult onset;
    std::uint64_t audio_peak_footprint = 0;  // the process's physical footprint after the audio
    // With request.profile: the audio's GPU time per kernel, and per stage and kernel.
    std::vector<DecodeProfileEntry> audio_kernels;
    std::vector<DecodeProfileEntry> audio_stage_kernels;
};

// Decodes the latent in `request.latent`. Throws kinomtl::Error for a missing or misshapen
// tensor, an output file that already exists, frames that are not finite, or a GPU error.
VideoDecodeReport run_video_decode(const VideoDecodeRequest& request);

}  // namespace kinomtl::ltx2
