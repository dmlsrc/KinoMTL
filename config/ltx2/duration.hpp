// LTX-2's duration rule: a duration against the frames, the one given clearing the other; how a
// printed configuration and KinoMTL's refusals see them; and the frames a run renders, from the
// frames or from the duration at the frame rate.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "kinomtl/frame_rate.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// after implications: frames against duration and auto_duration. An auto_duration of false stays
// for automatic_duration_selection, which reads the layers below.
void duration_selection(text::Value& layer);

// A stack rule: auto_duration = false, consumed. Over the layers' below automatic duration, their
// frames and duration cleared, it puts the frames back at their default, 121, unless its own layer
// gives frames or a duration, which then win as they would; over anything else it changes
// nothing. With no layers below known, `below` null, a composed configuration replayed or saved,
// which holds no auto_duration, nothing.
void automatic_duration_selection(text::Value& layer, const text::Value* below);

// printed: KinoMTL's own, a lower layer's frames left out under a duration, which the run ignores;
// and frames and duration both cleared written as auto_duration.
void duration_serialization(text::Value& values);

// effective and printed: an automatic duration's bounds left out when the frames are given, which
// the run then ignores, as a tile size under automatic tiling.
void drop_inactive_duration_bounds(text::Value& values);

// auto_duration, a source-only field that duration_selection consumes, as the effective values
// keep it: frames and duration both cleared, given as auto_duration = true by the frames' layer;
// none otherwise, and for any other field.
std::optional<std::pair<std::string, text::Value>> consumed_source(const text::Value& effective,
                                                                   std::string_view path);

// The 8k + 1 frames that cover `seconds` at `rate`, at least 1.
std::int64_t covering_frames(double seconds, FrameRate rate);

// The frames a request resolves to: the 8k + 1 that cover its duration, which wins over frames a
// lower layer gave, else its frames, else the default; none when the duration head would choose
// them.
std::optional<std::int64_t> resolved_frames(const text::Value& values);

}  // namespace kinomtl::config::ltx2
