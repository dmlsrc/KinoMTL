// The spectrogram family (spectrogram.metal) on the host: audio resampled by a Hann-windowed sinc,
// the slaney mel scale's filterbank, and log-mel spectrograms of reflect-padded frames through a
// 1024-point transform, all in FP32. Audio is F32 [frames, channels], the channels interleaved.
//
// Every encode function puts a barrier before each of its dispatches, so a sequence of them runs
// in order and each sees the writes of the ones before.
#pragma once

#include <cstdint>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::kernels {

// The family's pipelines, built at once when made.
class SpectrogramKernels {
   public:
    explicit SpectrogramKernels(runtime::Gpu& gpu);

    runtime::Pipeline resample;
    runtime::Pipeline filterbank;
    runtime::Pipeline log_mel_f16;
    runtime::Pipeline log_mel_f32;
};

// A band-limited resampling: a sinc lowpass at `rolloff` of the lower rate's Nyquist frequency,
// windowed by a Hann taper reaching `width` zero crossings to each side.
struct Resampling {
    int width = 6;
    double rolloff = 0.99;
};

// Frames of `frames` input frames resampled from rate `from` to rate `to`: ceil(to frames / from).
// Throws kinomtl::Error for a rate that is not positive.
std::int64_t resampled_frames(std::int64_t frames, int from, int to);

// Resamples `input`, F32 [frames, channels] at rate `from`, into `output`, F32
// [resampled_frames(frames, from, to), channels] at rate `to`: with the rates divided by their
// greatest common divisor, source and target, output frame q target + j sums input frames
// q source + k (zeros outside the input) times sinc(t) cos(pi t / (2 width))^2 base / source,
// t = (k / source - j / target) base, base = min(source, target) rolloff, over the k with
// |t| <= width. One or two channels; the rates differ. Throws kinomtl::Error, before encoding
// anything, for anything else.
void encode_resample(const SpectrogramKernels& kernels, runtime::CommandBuffer& commands,
                     const runtime::TensorView& input, int from, int to,
                     const runtime::TensorView& output, const Resampling& resampling = {});

// A mel scale over a transform's bins: `mels` slaney bands from f_min to f_max Hz over the
// n_fft / 2 + 1 bins of a transform of audio at `sample_rate`, each bin (sample_rate / 2) /
// (n_fft / 2) Hz above the last.
struct MelScale {
    int sample_rate = 16000;
    int n_fft = 1024;
    int mels = 64;
    double f_min = 0.0;
    double f_max = 8000.0;

    int bins() const noexcept { return n_fft / 2 + 1; }
};

// A frequency on the slaney mel scale: linear at 3 / 200 mels per Hz below 1 kHz, 27 mels for each
// factor of 6.4 above.
double slaney_mel(double hz);

// Writes the scale's triangular filterbank into `filterbank`, dense F32 [mels, bins]: band m rises
// from mel point m to m + 1 and falls to m + 2, the points equally spaced in mels from f_min to
// f_max, scaled by 2 / (hz(m + 2) - hz(m)) for equal area. The transform is 1024 points, at most
// 64 bands. Throws kinomtl::Error, before encoding anything, for anything else.
void encode_mel_filterbank(const SpectrogramKernels& kernels, runtime::CommandBuffer& commands,
                           const MelScale& scale, const runtime::TensorView& filterbank);

// The log-mel spectrogram of `audio`, F32 [N, in channels] (one, or as many as the output),
// into `output`, F16 or F32 [1 + N / hop, mels, out channels]: frame t is the audio's frames
// [t hop - 512, t hop + 512) reflected at its ends, times the periodic Hann window, through a
// 1024-point transform; its bins' magnitudes through `filterbank` (encode_mel_filterbank of
// `scale`), and log(max(mel, floor)). Mono audio feeds every output channel. The audio must be
// longer than the reflection's 512 frames. Throws kinomtl::Error, before encoding anything, for
// anything else.
void encode_log_mel(const SpectrogramKernels& kernels, runtime::CommandBuffer& commands,
                    const runtime::TensorView& audio, const MelScale& scale,
                    const runtime::TensorView& filterbank, int hop, float floor,
                    const runtime::TensorView& output);

}  // namespace kinomtl::kernels
