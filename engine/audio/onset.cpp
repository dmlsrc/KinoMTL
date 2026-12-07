#include "engine/audio/onset.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <span>

#include "kinomtl/error.hpp"
#include "kinomtl/onset.hpp"

namespace kinomtl::audio {

namespace {

constexpr double kDetectWindowMs = 50.0;
constexpr double kDetectThresholdRatio = 2.0;
constexpr double kSilenceStartMs = 100.0;
constexpr double kSilenceEndMs = 250.0;
constexpr double kSilenceRatio = 0.1;

// ms / 1000 * rate, rounded to the nearest sample, half to even.
std::int64_t samples_in(double ms, int sample_rate) {
    return static_cast<std::int64_t>(std::nearbyint(ms / 1000.0 * sample_rate));
}

// Validate by division before any multiplication of untrusted frame and channel counts.
void require_samples(std::span<const float> interleaved, std::int64_t frames, int channels,
                     int sample_rate) {
    if (frames < 0 || channels <= 0 || sample_rate <= 0 ||
        static_cast<std::uint64_t>(frames) >
            interleaved.size() / static_cast<std::size_t>(channels)) {
        throw Error(
            "audio onset: the sample span must hold every frame and channel at a positive rate");
    }
}

// The RMS of the channels' mean over frames [first, last).
double mono_rms(std::span<const float> interleaved, int channels, std::int64_t first,
                std::int64_t last) {
    double squares = 0.0;
    for (std::int64_t frame = first; frame < last; ++frame) {
        double sum = 0.0;
        for (int c = 0; c < channels; ++c) {
            sum += static_cast<double>(interleaved[frame * channels + c]);
        }
        const double mono = sum / channels;
        squares += mono * mono;
    }
    return std::sqrt(squares / static_cast<double>(last - first));
}

}  // namespace

bool detect_onset_spike(std::span<const float> interleaved, std::int64_t frames, int channels,
                        int sample_rate) {
    require_samples(interleaved, frames, channels, sample_rate);
    const std::int64_t window = std::max<std::int64_t>(1, samples_in(kDetectWindowMs, sample_rate));
    const std::int64_t silence_start = samples_in(kSilenceStartMs, sample_rate);
    const std::int64_t silence_end = samples_in(kSilenceEndMs, sample_rate);
    if (frames < window || frames < silence_end || silence_start >= silence_end) {
        return false;
    }
    const double global = mono_rms(interleaved, channels, 0, frames);
    if (global <= 1e-9) {
        return false;
    }
    if (mono_rms(interleaved, channels, 0, window) <= kDetectThresholdRatio * global) {
        return false;
    }
    return mono_rms(interleaved, channels, silence_start, silence_end) < kSilenceRatio * global;
}

OnsetResult repair_onset(std::span<float> interleaved, std::int64_t frames, int channels,
                         int sample_rate, const OnsetTrim& trim) {
    OnsetResult result;
    if (trim.mode == OnsetTrim::Mode::off) {
        return result;
    }
    result.detected = detect_onset_spike(interleaved, frames, channels, sample_rate);
    if (trim.mode == OnsetTrim::Mode::automatic && !result.detected) {
        return result;
    }
    if (trim.trim_ms <= 0.0) {
        return result;
    }
    result.zeroed = std::min<std::int64_t>(samples_in(trim.trim_ms, sample_rate), frames);
    if (result.zeroed > 0) {
        std::ranges::fill(interleaved.first(static_cast<std::size_t>(result.zeroed * channels)),
                          0.0f);
        result.applied = true;
    }
    return result;
}

}  // namespace kinomtl::audio
