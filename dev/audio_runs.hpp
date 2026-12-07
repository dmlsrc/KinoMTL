// `kinomtl-dev encode-audio`: a saved waveform through LTX's audio front end and encoder into the
// audio latent a station holds, which `kinomtl-dev decode` reads back; or, for validation, a given
// log-mel through the encoder alone.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "engine/models/ltx2/audio_encoder.hpp"
#include "kinomtl/leftovers.hpp"

namespace kinomtl::dev {

struct AudioEncodeRequest {
    std::filesystem::path checkpoint;  // an LTX-2.3 checkpoint or LTX-2.5's audio VAE file
    // A safetensors file holding the waveform, F32 [frames, channels] with the channels
    // interleaved, one or two of them, or F32 [frames], with its rate in the metadata's
    // sample_rate; or, with from_mel, a log-mel F32, F16 or BF16 [T, 64, 2].
    std::filesystem::path input;
    std::string tensor;  // the input's tensor; "waveform", or "mel" with from_mel, when empty
    bool from_mel = false;
    std::optional<int> sample_rate;  // the waveform's rate, over the metadata's
    // A new safetensors file: `audio_latent`, F16 [1, 8, T', 16], the normalized means
    // channels first, as a station holds them.
    std::filesystem::path output;
    // For validation, new safetensors files: `mel`, F32 [T, 64, 2], the log-mel the encoder reads
    // before its rounding to FP16; `waveform`, F32 [frames, channels] at 16 kHz, the audio it was
    // taken from.
    std::filesystem::path mel;
    std::filesystem::path resampled;
    int repeats = 1;  // encodes, each timed; the last one's latent is written
    bool profile = false;
    bool resident_filters = false;
    ltx2::Fp32Transforms fp32_transforms = ltx2::Fp32Transforms::none;
    std::size_t band_budget = std::size_t{128} << 20;
    // The outputs' leftovers host (kinomtl/leftovers.hpp); with none, nothing is registered.
    Leftovers* leftovers = nullptr;
};

struct AudioEncodeReport {
    std::int64_t frames = 0;  // the input: frames, channels and rate, or the given mel's frames
    std::int64_t channels = 0;
    int rate = 0;
    std::int64_t samples = 0;  // at 16 kHz
    std::int64_t mel_frames = 0;
    std::int64_t latent_frames = 0;
    double bind_seconds = 0.0;           // binding the weights, the filterbank and pipelines
    std::vector<double> encode_seconds;  // each encode, front end included, waited for
    ltx2::AudioEncoder::Memory memory;
    std::uint64_t peak_footprint = 0;
    // With profile: the GPU seconds of each of the last encode's commits, by label, in order.
    std::vector<std::pair<std::string, double>> layers;
};

// Throws kinomtl::Error for an input without the tensor or of another type or shape, a waveform
// without a positive rate, audio too short for the spectrogram, an output that exists, or a GPU
// error; each output appears only once whole.
AudioEncodeReport run_audio_encode(const AudioEncodeRequest& request);

}  // namespace kinomtl::dev
