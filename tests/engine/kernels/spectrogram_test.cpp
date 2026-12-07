// The spectrogram family (spectrogram.hpp) on the GPU against CPU references in double
// (spectrogram_reference.hpp): the Hann-windowed sinc resampler from 48, 44.1, 22.05 and 8 kHz to
// 16 kHz, stereo and mono, against the full kernel of every output phase; the slaney filterbank;
// and the log-mel spectrogram of stereo audio whose channels differ, with a band held a few times
// above the log's floor beside a loud tone, and of mono audio, which feeds both output channels.
// The FP16 log-mel is the FP32 one rounded once. Then the counts the encoder plans with, and the
// refusals: audio too short for the reflection, rates that need no resampling, three channels, a
// mel scale or output of the wrong shape.
#include "engine/kernels/spectrogram.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <print>
#include <random>
#include <string>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/engine/kernels/spectrogram_reference.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using kernels::MelScale;
using kernels::SpectrogramKernels;
using runtime::Buffer;
using runtime::DType;
using runtime::TensorView;
using test::upload;

constexpr int kRate = 16000;
constexpr int kHop = 160;
constexpr float kFloor = 1e-5f;

// `frames` x `channels` of tones and noise, each channel its own, as F32 and as exact doubles.
struct Audio {
    std::vector<float> samples;
    std::vector<double> exact;
};

Audio tones(std::int64_t frames, int channels, int rate, std::uint64_t seed) {
    std::mt19937_64 generator(seed);
    std::normal_distribution<float> normal(0.0f, 0.05f);
    Audio audio;
    audio.samples.resize(static_cast<std::size_t>(frames * channels));
    for (std::int64_t n = 0; n < frames; ++n) {
        const double time = static_cast<double>(n) / rate;
        for (int c = 0; c < channels; ++c) {
            const double value = 0.4 * std::sin(2.0 * M_PI * (220.0 + 330.0 * c) * time) +
                                 0.2 * std::sin(2.0 * M_PI * (1870.0 - 410.0 * c) * time + c) +
                                 normal(generator);
            audio.samples[static_cast<std::size_t>(n * channels + c)] = static_cast<float>(value);
        }
    }
    audio.exact.assign(audio.samples.begin(), audio.samples.end());
    return audio;
}

std::vector<float> read(const Buffer& buffer, std::size_t count) {
    const auto values = buffer.bytes().values<float>();
    return {values.begin(), values.begin() + static_cast<std::ptrdiff_t>(count)};
}

// The resampler from `from` to 16 kHz against the reference: within 2^-17 of the input's peak,
// some 50 times the FP32 rounding of 40 taps' sum. A wrong phase, tap, window or scale is wrong by
// a share of the signal itself.
void check_resample(runtime::Gpu& gpu, const SpectrogramKernels& kernels, int from, int channels,
                    std::uint64_t seed) {
    constexpr std::int64_t kFrames = 3001;
    const Audio audio = tones(kFrames, channels, from, seed);
    const std::int64_t out_frames = kernels::resampled_frames(kFrames, from, kRate);
    Buffer input = upload(gpu, audio.samples, "audio");
    Buffer output = test::shared(gpu, static_cast<std::size_t>(out_frames * channels) * 4, "out");
    runtime::CommandBuffer commands = gpu.begin("resample");
    kernels::encode_resample(kernels, commands,
                             runtime::view(input, DType::f32, {kFrames, channels}), from, kRate,
                             runtime::view(output, DType::f32, {out_frames, channels}));
    gpu.wait(gpu.commit(commands));
    const std::vector<double> exact =
        test::resample_exact(audio.exact, kFrames, channels, from, kRate);
    const std::vector<float> got = read(output, exact.size());
    double worst = 0.0, peak = 0.0;
    bool finite = true;
    for (std::size_t i = 0; i < exact.size(); ++i) {
        finite = finite && std::isfinite(got[i]);
        worst = std::max(worst, std::fabs(got[i] - exact[i]));
    }
    for (const double value : audio.exact) {
        peak = std::max(peak, std::fabs(value));
    }
    std::print(
        "resample {:d} Hz to {:d} Hz, {:d} channel(s): {:d} frames, max |error| {:.3g} of "
        "peak {:.3g}\n",
        from, kRate, channels, static_cast<long long>(out_frames), worst, peak);
    KINOMTL_EXPECT(out_frames == (kFrames * kRate + from - 1) / from,
                   "resampled frames are ceil(16000 frames / rate)");
    KINOMTL_EXPECT(finite && worst <= peak * 0x1p-17,
                   "resample from " + std::to_string(from) + " Hz is wrong");
}

// The filterbank against the reference, within 2^-18 of its largest weight: FP32's rounding of
// the points' exp and the triangles' quotients.
std::vector<double> check_filterbank(runtime::Gpu& gpu, const SpectrogramKernels& kernels,
                                     const MelScale& scale, Buffer& bank) {
    runtime::CommandBuffer commands = gpu.begin("filterbank");
    kernels::encode_mel_filterbank(kernels, commands, scale,
                                   runtime::view(bank, DType::f32, {scale.mels, scale.bins()}));
    gpu.wait(gpu.commit(commands));
    const std::vector<double> exact = test::mel_filterbank_exact(
        scale.sample_rate, scale.n_fft, scale.mels, scale.f_min, scale.f_max);
    const std::vector<float> got = read(bank, exact.size());
    double worst = 0.0, largest = 0.0;
    for (std::size_t i = 0; i < exact.size(); ++i) {
        worst = std::max(worst, std::fabs(got[i] - exact[i]));
        largest = std::max(largest, std::fabs(exact[i]));
    }
    std::print("filterbank, {:d} bands: max |error| {:.3g} of the largest weight {:.3g}\n",
               scale.mels, worst, largest);
    KINOMTL_EXPECT(worst <= largest * 0x1p-18, "the filterbank is wrong");
    return exact;
}

// The log-mel of `audio` against the reference, F32: within 2^-14 in the log for bands above
// 1e-3, where a symmetric window instead of a periodic one, or a bin off by one, is wrong by
// 2^-10 or more; within 2^-8 for quieter bands down to the floor, where the transform's FP32
// rounding relative to the frame's loudest bins (2e-8 of a mel there beside a tone of 0.5) is
// what remains, and FP16's would be wrong by about half the log; the floor's log where the
// reference clamps. F16 is the F32 result rounded once.
void check_log_mel(runtime::Gpu& gpu, const SpectrogramKernels& kernels, const MelScale& scale,
                   const Buffer& bank, const std::vector<double>& bank_exact, const Audio& audio,
                   std::int64_t frames, int channels, const char* name) {
    constexpr int kOut = 2;
    const std::int64_t mel_frames = 1 + frames / kHop;
    const auto count = static_cast<std::size_t>(mel_frames * scale.mels * kOut);
    Buffer input = upload(gpu, audio.samples, "audio");
    Buffer f32 = test::shared(gpu, count * 4, "log-mel f32");
    Buffer f16 = test::nan_buffer(gpu, count, "log-mel f16");
    const TensorView audio_view = runtime::view(input, DType::f32, {frames, channels});
    const TensorView bank_view = runtime::view(bank, DType::f32, {scale.mels, scale.bins()});
    runtime::CommandBuffer commands = gpu.begin("log-mel");
    kernels::encode_log_mel(kernels, commands, audio_view, scale, bank_view, kHop, kFloor,
                            runtime::view(f32, DType::f32, {mel_frames, scale.mels, kOut}));
    kernels::encode_log_mel(kernels, commands, audio_view, scale, bank_view, kHop, kFloor,
                            runtime::view(f16, DType::f16, {mel_frames, scale.mels, kOut}));
    gpu.wait(gpu.commit(commands));
    const std::vector<double> exact = test::log_mel_exact(
        audio.exact, frames, channels, kOut, scale.n_fft, kHop, bank_exact, scale.mels, kFloor);
    const std::vector<float> got = read(f32, count);
    const auto halves = f16.bytes().values<_Float16>();
    const double clamped = std::log(static_cast<double>(kFloor));
    const double loud = std::log(1e-3);
    double worst_loud = 0.0, worst_quiet = 0.0, quietest = 0.0;
    bool finite = true, rounded = true, clamps = true;
    for (std::size_t i = 0; i < count; ++i) {
        finite = finite && std::isfinite(got[i]);
        rounded = rounded && halves[i] == static_cast<_Float16>(got[i]);
        if (exact[i] <= clamped) {
            // The reference clamps; a GPU value just above the floor is within its rounding.
            clamps = clamps && got[i] - clamped <= 0x1p-8;
            continue;
        }
        const double error = std::fabs(got[i] - exact[i]);
        if (exact[i] > loud) {
            worst_loud = std::max(worst_loud, error);
        } else {
            worst_quiet = std::max(worst_quiet, error);
        }
        quietest = quietest == 0.0 ? exact[i] : std::min(quietest, exact[i]);
    }
    std::print(
        "log-mel {}: {:d} frames, max |error| in the log {:.3g} above 1e-3, {:.3g} below; "
        "the quietest band unclamped {:.3f} (the floor {:.3f})\n",
        name, static_cast<long long>(mel_frames), worst_loud, worst_quiet, quietest, clamped);
    KINOMTL_EXPECT(finite && worst_loud <= 0x1p-14 && worst_quiet <= 0x1p-8 && clamps,
                   std::string("the log-mel of ") + name + " is wrong");
    KINOMTL_EXPECT(rounded,
                   std::string("the F16 log-mel of ") + name + " is not the F32 one rounded");
}

void check_refusals(runtime::Gpu& gpu, const SpectrogramKernels& kernels, const MelScale& scale,
                    const Buffer& bank) {
    const std::vector<float> zeros(4 * 1024, 0.0f);
    Buffer audio = upload(gpu, zeros, "audio");
    // Large enough for every view below, so that only the encode functions refuse.
    Buffer out = test::shared(gpu, 160 * 1024, "out");
    const TensorView bank_view = runtime::view(bank, DType::f32, {scale.mels, scale.bins()});
    const auto log_mel = [&](std::int64_t frames, int channels, std::int64_t mel_frames,
                             int out_c) {
        runtime::CommandBuffer commands = gpu.begin("refused log-mel");
        kernels::encode_log_mel(kernels, commands,
                                runtime::view(audio, DType::f32, {frames, channels}), scale,
                                bank_view, kHop, kFloor,
                                runtime::view(out, DType::f32, {mel_frames, scale.mels, out_c}));
    };
    test::expect_refused([&] { log_mel(512, 1, 4, 2); }, "audio of 512 frames",
                         "too short for the spectrogram's reflection");
    log_mel(513, 1, 4, 2);  // the shortest the reflection takes
    test::expect_refused([&] { log_mel(513, 2, 4, 1); }, "stereo into one channel");
    test::expect_refused([&] { log_mel(640, 1, 4, 2); }, "a log-mel of the wrong frames");
    test::expect_refused(
        [&] {
            runtime::CommandBuffer commands = gpu.begin("refused log-mel");
            kernels::encode_log_mel(kernels, commands, runtime::view(audio, DType::f32, {1000, 3}),
                                    scale, bank_view, kHop, kFloor,
                                    runtime::view(out, DType::f32, {7, scale.mels, 2}));
        },
        "three channels");
    test::expect_refused(
        [&] {
            runtime::CommandBuffer commands = gpu.begin("refused resample");
            kernels::encode_resample(kernels, commands, runtime::view(audio, DType::f32, {1000, 2}),
                                     16000, 16000, runtime::view(out, DType::f32, {1000, 2}));
        },
        "resampling to the same rate", "needs no resampling");
    MelScale wide = scale;
    wide.mels = 65;
    test::expect_refused(
        [&] {
            runtime::CommandBuffer commands = gpu.begin("refused filterbank");
            kernels::encode_mel_filterbank(kernels, commands, wide,
                                           runtime::view(out, DType::f32, {65, wide.bins()}));
        },
        "65 mel bands");
    MelScale other = scale;
    other.n_fft = 512;
    test::expect_refused(
        [&] {
            runtime::CommandBuffer commands = gpu.begin("refused filterbank");
            kernels::encode_mel_filterbank(kernels, commands, other,
                                           runtime::view(out, DType::f32, {64, other.bins()}));
        },
        "a 512-point transform");
}

}  // namespace

int main() {
    return test::run("spectrogram", [] {
        KINOMTL_EXPECT(kernels::resampled_frames(1000, 48000, 16000) == 334 &&
                           kernels::resampled_frames(441, 44100, 16000) == 160 &&
                           kernels::resampled_frames(7, 8000, 16000) == 14 &&
                           kernels::resampled_frames(0, 22050, 16000) == 0,
                       "resampled frames are ceil(to frames / from)");
        runtime::Gpu gpu;
        const SpectrogramKernels kernels(gpu);
        for (const int from : {48000, 44100, 22050, 8000}) {
            check_resample(gpu, kernels, from, 2, static_cast<std::uint64_t>(from));
        }
        check_resample(gpu, kernels, 44100, 1, 7);

        const MelScale scale;
        Buffer bank = test::shared(gpu, static_cast<std::size_t>(scale.mels * scale.bins()) * 4,
                                   "filterbank");
        const std::vector<double> bank_exact = check_filterbank(gpu, kernels, scale, bank);

        // Stereo, each channel its own; channel 0 a loud tone beside one at 5 kHz whose band sits
        // a few times above the floor, then a stretch of silence that clamps every band.
        constexpr std::int64_t kFrames = 4321;
        Audio stereo = tones(kFrames, 2, kRate, 3);
        for (std::int64_t n = 0; n < kFrames; ++n) {
            const double time = static_cast<double>(n) / kRate;
            const double value = n >= 3600 ? 0.0
                                           : 0.5 * std::sin(2.0 * M_PI * 440.0 * time) +
                                                 5.0e-5 * std::sin(2.0 * M_PI * 5000.0 * time);
            stereo.samples[static_cast<std::size_t>(n * 2)] = static_cast<float>(value);
            stereo.exact[static_cast<std::size_t>(n * 2)] =
                static_cast<double>(stereo.samples[static_cast<std::size_t>(n * 2)]);
        }
        check_log_mel(gpu, kernels, scale, bank, bank_exact, stereo, kFrames, 2,
                      "stereo, a quiet band and silence");
        const Audio mono = tones(2000, 1, kRate, 4);
        check_log_mel(gpu, kernels, scale, bank, bank_exact, mono, 2000, 1, "mono");
        check_refusals(gpu, kernels, scale, bank);
    });
}
