#include "engine/kernels/spectrogram.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>

#include "engine/kernels/counts.hpp"
#include "engine/kernels/spectrogram.h"
#include "kinomtl/error.hpp"

namespace kinomtl::kernels {

namespace {

namespace sg = spectrogram;
using runtime::CommandBuffer;
using runtime::DType;
using runtime::TensorView;

constexpr Require require("spectrogram: ");

constexpr std::int64_t kI32 = std::numeric_limits<std::int32_t>::max();
constexpr std::int64_t kU32 = std::numeric_limits<std::uint32_t>::max();
// The most taps a resampler's output visits: a ratio of about 400 to 1.
constexpr std::int64_t kMaxTaps = std::int64_t{1} << 14;

// Whether `view` is dense F32 of rank `rank` on the GPU, at an address aligned to its elements.
bool is_f32_dense(const TensorView& view, int rank) {
    return view.dtype == DType::f32 && view.rank == rank && view.is_dense() && view.address != 0 &&
           view.address % 4 == 0;
}

// The mel scale's parameters as the kernels take them; throws for a scale they do not take.
sg::MelScaleParams scale_params(const MelScale& scale) {
    require(scale.n_fft == static_cast<int>(sg::kFftSize),
            "the transform is " + std::to_string(sg::kFftSize) + " points, not " +
                std::to_string(scale.n_fft));
    require(scale.mels > 0 && scale.mels <= static_cast<int>(sg::kMaxMels),
            "a mel scale has 1 to " + std::to_string(sg::kMaxMels) + " bands, not " +
                std::to_string(scale.mels));
    require(scale.sample_rate > 0 && std::isfinite(scale.f_min) && std::isfinite(scale.f_max) &&
                scale.f_min >= 0.0 && scale.f_min < scale.f_max &&
                scale.f_max <= scale.sample_rate / 2,
            "a mel scale spans 0 Hz <= f_min < f_max <= half its rate, not " +
                std::to_string(scale.f_min) + " to " + std::to_string(scale.f_max) + " Hz at " +
                std::to_string(scale.sample_rate));
    return {static_cast<std::uint32_t>(scale.bins()), static_cast<std::uint32_t>(scale.mels),
            static_cast<float>(static_cast<double>(scale.sample_rate / 2) / (scale.n_fft / 2)),
            static_cast<float>(slaney_mel(scale.f_min)),
            static_cast<float>(slaney_mel(scale.f_max))};
}

}  // namespace

SpectrogramKernels::SpectrogramKernels(runtime::Gpu& gpu) {
    const runtime::PipelineRequest requests[] = {
        {&resample, "resample_sinc_hann"},
        {&filterbank, "mel_filterbank_slaney"},
        {&log_mel_f16, "log_mel_f16", {}, sg::kFftThreads},
        {&log_mel_f32, "log_mel_f32", {}, sg::kFftThreads},
    };
    gpu.library("spectrogram").build(requests);
}

std::int64_t resampled_frames(std::int64_t frames, int from, int to) {
    require(from > 0 && to > 0, "sample rates must be positive, not " + std::to_string(from) +
                                    " and " + std::to_string(to));
    require(frames >= 0, "frames cannot be negative");
    const int divisor = std::gcd(from, to);
    const std::int64_t source = from / divisor;
    const std::int64_t target = to / divisor;
    return checked_sum({checked_product({frames, target}, "resampled frames"), source - 1},
                       "resampled frames") /
           source;
}

void encode_resample(const SpectrogramKernels& kernels, CommandBuffer& commands,
                     const TensorView& input, int from, int to, const TensorView& output,
                     const Resampling& resampling) {
    require(is_f32_dense(input, 2) && input.dim(0) > 0 && input.dim(1) >= 1 &&
                input.dim(1) <= static_cast<int>(sg::kMaxChannels),
            "the audio to resample must be dense F32 [frames, 1 or 2 channels], not " +
                input.describe());
    require(from != to, "audio at " + std::to_string(from) + " Hz needs no resampling to it");
    require(resampling.width > 0 && resampling.rolloff > 0.0 && resampling.rolloff <= 1.0,
            "a resampler's window reaches a positive number of zero crossings, its rolloff in "
            "(0, 1]");
    const std::int64_t frames = input.dim(0);
    const std::int64_t channels = input.dim(1);
    const std::int64_t out_frames = resampled_frames(frames, from, to);
    require(is_f32_dense(output, 2) && output.dim(0) == out_frames && output.dim(1) == channels,
            "the resampled audio must be dense F32 [" + std::to_string(out_frames) + ", " +
                std::to_string(channels) + "], not " + output.describe());
    const int divisor = std::gcd(from, to);
    const std::int64_t source = from / divisor;
    const std::int64_t target = to / divisor;
    const double base = static_cast<double>(std::min(source, target)) * resampling.rolloff;
    const double half_span = resampling.width * static_cast<double>(source) / base;
    const auto taps = static_cast<std::int64_t>(std::floor(2.0 * half_span)) + 4;
    require(taps <= kMaxTaps, "resampling " + std::to_string(from) + " Hz to " +
                                  std::to_string(to) + " Hz needs " + std::to_string(taps) +
                                  " taps an output, more than " + std::to_string(kMaxTaps));
    // The kernel forms k target - j source in signed 32 bits, k up to source + taps.
    require(checked_product({checked_sum({source, taps}, "resampler reach"), target},
                            "resampler phase") <= kI32,
            "rates " + std::to_string(from) + " and " + std::to_string(to) +
                " reduce to integers whose product passes the resampler's 32 bits");
    // The kernel's frame indices are signed 32-bit, its element offsets unsigned 32-bit.
    require(checked_sum({frames, source, taps}, "resampler frames") <= kI32 &&
                checked_product({frames, channels}, "resampler input") <= kU32 &&
                checked_product({out_frames, channels}, "resampler output") <= kU32,
            "audio of " + input.describe() + " exceeds the resampler's 32-bit indexing");
    const sg::ResampleParams params{
        u32(frames, "frames"),
        static_cast<std::uint32_t>(channels),
        u32(out_frames, "resampled frames"),
        static_cast<std::uint32_t>(source),
        static_cast<std::uint32_t>(target),
        static_cast<std::uint32_t>(taps),
        static_cast<float>(resampling.width),
        static_cast<float>(half_span),
        static_cast<float>(static_cast<double>(source) / static_cast<double>(target)),
        static_cast<float>(base / (static_cast<double>(source) * static_cast<double>(target))),
        static_cast<float>(base / static_cast<double>(source))};
    commands.barrier();
    commands.bind(sg::kResampleInput, input.address);
    commands.bind(sg::kResampleOutput, output.address);
    commands.bind_constant(sg::kResampleParams, params);
    commands.dispatch(kernels.resample, {groups(out_frames, 256), 1, 1}, {256, 1, 1});
}

double slaney_mel(double hz) {
    constexpr double kLinear = 200.0 / 3.0;  // Hz per mel below 1 kHz
    if (hz < 1000.0) {
        return hz / kLinear;
    }
    return 1000.0 / kLinear + std::log(hz / 1000.0) / (std::log(6.4) / 27.0);
}

void encode_mel_filterbank(const SpectrogramKernels& kernels, CommandBuffer& commands,
                           const MelScale& scale, const TensorView& filterbank) {
    const sg::MelScaleParams params = scale_params(scale);
    require(is_f32_dense(filterbank, 2) && filterbank.dim(0) == scale.mels &&
                filterbank.dim(1) == scale.bins(),
            "the filterbank must be dense F32 [" + std::to_string(scale.mels) + ", " +
                std::to_string(scale.bins()) + "], not " + filterbank.describe());
    commands.barrier();
    commands.bind(sg::kFilterbankOutput, filterbank.address);
    commands.bind_constant(sg::kFilterbankParams, params);
    commands.dispatch(kernels.filterbank, {groups(params.bins, 32), params.mels, 1}, {32, 1, 1});
}

void encode_log_mel(const SpectrogramKernels& kernels, CommandBuffer& commands,
                    const TensorView& audio, const MelScale& scale, const TensorView& filterbank,
                    int hop, float floor, const TensorView& output) {
    const sg::MelScaleParams scale_parameters = scale_params(scale);
    require(is_f32_dense(audio, 2) && audio.dim(1) >= 1 &&
                audio.dim(1) <= static_cast<int>(sg::kMaxChannels),
            "the audio must be dense F32 [frames, 1 or 2 channels], not " + audio.describe());
    const std::int64_t frames = audio.dim(0);
    const std::int64_t in_channels = audio.dim(1);
    constexpr std::int64_t kReflected = sg::kFftSize / 2;
    require(frames > kReflected, "audio of " + std::to_string(frames) +
                                     " frames is too short for the spectrogram's reflection of " +
                                     std::to_string(kReflected) + " frames at each end; it needs " +
                                     std::to_string(kReflected + 1));
    require(hop > 0 && std::isfinite(floor) && floor > 0.0f,
            "the hop and the log's floor must be positive");
    require(is_f32_dense(filterbank, 2) && filterbank.dim(0) == scale.mels &&
                filterbank.dim(1) == scale.bins(),
            "the filterbank must be dense F32 [" + std::to_string(scale.mels) + ", " +
                std::to_string(scale.bins()) + "], not " + filterbank.describe());
    const std::int64_t mel_frames = 1 + frames / hop;
    require((output.dtype == DType::f16 || output.dtype == DType::f32) && output.rank == 3 &&
                output.is_dense() && output.address != 0 &&
                output.address % runtime::dtype_size(output.dtype) == 0 &&
                output.dim(0) == mel_frames && output.dim(1) == scale.mels &&
                output.dim(2) >= in_channels &&
                output.dim(2) <= static_cast<int>(sg::kMaxChannels) &&
                (in_channels == 1 || output.dim(2) == in_channels),
            "the log-mel must be dense F16 or F32 [" + std::to_string(mel_frames) + ", " +
                std::to_string(scale.mels) + ", " + std::to_string(in_channels) +
                (in_channels == 1 ? " or 2" : "") + "], not " + output.describe());
    // Signed 32-bit frame indices, unsigned 32-bit element offsets.
    require(checked_sum({frames, hop, sg::kFftSize}, "log-mel frames") <= kI32 &&
                checked_product({frames, in_channels}, "log-mel input") <= kU32 &&
                output.numel() <= kU32,
            "audio of " + audio.describe() + " exceeds the log-mel's 32-bit indexing");
    const sg::LogMelParams params{scale_parameters,
                                  u32(frames, "frames"),
                                  static_cast<std::uint32_t>(in_channels),
                                  static_cast<std::uint32_t>(output.dim(2)),
                                  u32(mel_frames, "mel frames"),
                                  static_cast<std::uint32_t>(hop),
                                  floor};
    commands.barrier();
    commands.bind(sg::kLogMelInput, audio.address);
    commands.bind(sg::kLogMelFilterbank, filterbank.address);
    commands.bind(sg::kLogMelOutput, output.address);
    commands.bind_constant(sg::kLogMelParams, params);
    commands.dispatch(output.dtype == DType::f16 ? kernels.log_mel_f16 : kernels.log_mel_f32,
                      {params.mel_frames, params.in_channels, 1}, {sg::kFftThreads, 1, 1});
}

}  // namespace kinomtl::kernels
