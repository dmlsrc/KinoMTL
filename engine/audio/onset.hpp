// The sequence-start onset repair.
//
// Some generated audio opens with a short loud click followed by silence until the first intended
// sound. The detector looks for exactly that, a loud first window followed by near silence:
//
//   RMS of the first 50 ms > 2 x the clip's RMS, and RMS over 100 to 250 ms < 0.1 x the clip's RMS,
//
// on the mean of the channels, in double. A real loud onset sustains, so its 100 to 250 ms window
// stays near the clip's RMS and nothing is trimmed. The repair zero-fills the first 120 ms of
// every channel rather than dropping them, so audio and video stay in sync.
#pragma once

#include <cstdint>
#include <span>

#include "kinomtl/onset.hpp"

namespace kinomtl::audio {

// Whether interleaved `samples` frames of `channels` channels at `sample_rate` open with the click.
// A clip shorter than 250 ms, or silent, never does. Throws Error if the shape or rate is invalid
// or the span cannot hold all frames and channels.
bool detect_onset_spike(std::span<const float> interleaved, std::int64_t frames, int channels,
                        int sample_rate);

// Applies `trim` to the samples in place.
OnsetResult repair_onset(std::span<float> interleaved, std::int64_t frames, int channels,
                         int sample_rate, const OnsetTrim& trim);

}  // namespace kinomtl::audio
