// The spectrogram family's shared header: sizes, argument-table slots and parameter structs that
// spectrogram.metal and its host code both use. Every field is a 4-byte scalar, so the layouts
// agree in MSL and C++.
#pragma once

namespace kinomtl {
namespace kernels {
namespace spectrogram {

// The log-mel kernel's transform: kFftSize points in threadgroup memory, transformed by
// kFftThreads threads, one radix-4 butterfly each per pass, which also hold four lanes for each
// of at most kFftThreads / 4 mel bands. The most channels an input interleaves.
enum Size : unsigned int {
    kFftSize = 1024,
    kFftThreads = 256,
    kMaxMels = 64,
    kMaxChannels = 2,
};

// Slots of resample_sinc_hann.
enum ResampleSlot : unsigned int {
    kResampleInput = 0,   // F32 [frames][channels], interleaved
    kResampleOutput = 1,  // F32 [out_frames][channels], interleaved
    kResampleParams = 2,
};

// The two rates divided by their greatest common divisor, `source` and `target`, and
// base = min(source, target) rolloff: output frame n = q target + j, j < target, sums input frames
// q source + k, zeros outside the input, each times sinc(t) cos(pi t / (2 width))^2 base / source,
// t = (k / source - j / target) base, over the k with |t| <= width. The kernel visits `taps` k
// from below the window and skips the rest.
struct ResampleParams {
    unsigned int frames;  // input frames
    unsigned int channels;
    unsigned int out_frames;
    unsigned int source;
    unsigned int target;
    unsigned int taps;  // the k an output visits, the loop's bound
    float width;        // zero crossings of the sinc on each side of the window's center
    float half_span;    // width source / base: the window's half-length in input frames
    float step;         // source / target: the window's center for j = 1
    float t_scale;      // base / (source target): t of the integer k target - j source
    float gain;         // base / source
};

// Slots of mel_filterbank_slaney.
enum FilterbankSlot : unsigned int {
    kFilterbankOutput = 0,  // F32 [mels][bins]
    kFilterbankParams = 1,
};

// The slaney mel scale's triangles over the bins of a transform: mel point i lies at
// mel_min + (mel_max - mel_min) i / (mels + 1) on the slaney scale (linear below 1 kHz,
// logarithmic above), and band m rises from point m to m + 1 and falls to m + 2, scaled by
// 2 / (hz(m + 2) - hz(m)) for equal area. Bin f is the frequency f bin_hz.
struct MelScaleParams {
    unsigned int bins;
    unsigned int mels;
    float bin_hz;
    float mel_min;
    float mel_max;
};

// Slots of log_mel_f16 and log_mel_f32.
enum LogMelSlot : unsigned int {
    kLogMelInput = 0,       // F32 [frames][in_channels], interleaved
    kLogMelFilterbank = 1,  // F32 [mels][bins], from mel_filterbank_slaney
    kLogMelOutput = 2,      // F16 or F32 [mel_frames][mels][out_channels]
    kLogMelParams = 3,
};

// Mel frame t of an input channel: the input's frames [t hop - kFftSize / 2,
// t hop + kFftSize / 2), reflected at its ends (frame -i reads frame i, frame N - 1 + i reads
// frame N - 1 - i), times the periodic Hann window sin(pi n / kFftSize)^2, transformed; each
// band's sum of its triangle times the bins' magnitudes; and log(max(sum, floor)). Output channel
// o takes input channel o, or the one input channel of mono input.
struct LogMelParams {
    MelScaleParams scale;
    unsigned int frames;  // N, more than kFftSize / 2
    unsigned int in_channels;
    unsigned int out_channels;
    unsigned int mel_frames;  // 1 + N / hop
    unsigned int hop;
    float floor;
};

}  // namespace spectrogram
}  // namespace kernels
}  // namespace kinomtl
