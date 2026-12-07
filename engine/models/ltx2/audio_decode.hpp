// An audio decode on its own: a saved LTX audio latent through the audio VAE decoder and the
// vocoder into 48 kHz stereo PCM in memory the CPU can read, for the writers to take without a
// copy. `kinomtl-dev decode` runs it before the video decode, which needs far more memory, and
// releases both models first.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "engine/media/audio_samples.hpp"
#include "engine/models/ltx2/audio_decoder.hpp"
#include "engine/models/ltx2/vocoder.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/process.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

// Decoded audio: F32 PCM, interleaved [samples][channels], in [-1, 1], in pages from the system
// that the GPU wrote through a buffer wrapping them. Writers keep the pages alive by holding
// `pages.memory`, from any thread, after the buffer is gone.
struct DecodedAudio {
    runtime::Pages pages;
    runtime::Buffer pcm;
    std::int64_t samples = 0;
    int channels = 0;
    int sample_rate = 0;
    std::int64_t mel_frames = 0;

    runtime::TensorView view() const [[clang::lifetimebound]];
    // The exact PCM samples; keep pages.memory alive and wait for GPU writes before use.
    std::span<float> data() const [[clang::lifetimebound]];
    // The samples as the media writers take them, sharing these pages.
    media::AudioSamples media_samples() const;
};

struct AudioDecodeReport {
    double bind_seconds = 0;    // mapping both models' tensors and preparing their weights
    double decode_seconds = 0;  // the audio VAE decoder
    double vocode_seconds = 0;  // the vocoder and its bandwidth extension
    ltx2::AudioDecoder::Memory decoder_memory;
    ltx2::Vocoder::Memory vocoder_memory;
};

struct AudioDecodeOptions {
    ltx2::Vocoder::Precision precision;
    // For validation: a mel to vocode instead of the decoder's, [T, mel bins, channels] F32, F16
    // or BF16 on the GPU (the decoder's layout), so two vocoders can be compared on one input.
    const runtime::TensorView* mel_input = nullptr;
    // For validation: receives a copy of the decoder's mel, F32 [T, mel bins, channels].
    std::vector<float>* mel_output = nullptr;
};

// Jobs that build the product pipelines decode_audio() runs with `options`, the audio decoder's and
// the vocoder's, before either is made: built and dropped on `kernels`, for their own families to
// find compiled. They read `kernels`, which must outlive them.
std::vector<std::function<void()>> audio_pipeline_builds(const kernels::ProductKernels& kernels,
                                                         const AudioDecodeOptions& options);

// Decodes `latent`, normalized [C, T, M] (dense or token-major) or dense [1, C, T, M] on the GPU,
// with the audio VAE decoder
// and vocoder whose weights are in `checkpoint` (an LTX-2.3 checkpoint or LTX-2.5's audio VAE
// file). Throws kinomtl::Error for a missing or misshapen tensor, audio that is not finite, or a
// GPU error.
DecodedAudio decode_audio(runtime::Gpu& gpu, const runtime::SafetensorsFile& checkpoint,
                          const runtime::TensorView& latent, const AudioDecodeOptions& options,
                          AudioDecodeReport& report);

}  // namespace kinomtl::ltx2
