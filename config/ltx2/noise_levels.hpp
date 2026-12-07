// The noise ladder that --draft-noise and --refiner-noise name their levels by, one ladder for
// both, and the levels they take; and a sigma window's bands of levels as a restart compares them.
#pragma once

#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "kinomtl/ltx2/sigma_window.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// A rung of the ladder: its name and its level. high, 0.909375, is the distilled stage 2's first
// level and the LTX-2.5 SoL refiner's recipe; upper, 0.825; mid, 0.725, the LTX-2.3 SoL refiner's
// recipe; low, 0.5.
struct NoiseRung {
    std::string_view name;
    double level;
};
inline constexpr NoiseRung kNoiseLadder[] = {
    {"high", 0.909375}, {"upper", 0.825}, {"mid", 0.725}, {"low", 0.5}};

// A level as an option gives it: the level, and the ladder's name when a name gave it.
struct NoiseLevel {
    double level = 0.0;
    std::string name;  // empty for a number

    bool operator==(const NoiseLevel&) const = default;
};

// The level a ladder name names; none for any other name.
std::optional<double> ladder_level(std::string_view name);

// `value`'s level: a ladder name, or a number greater than 0 and at most 1, as the options admit
// them. Throws kinomtl::Error for any other value, auto among them, which the caller resolves.
NoiseLevel noise_level(const text::Value& value);

// A level as messages and the plan show it: "0.825 (upper)", or "0.8" for a number.
std::string noise_level_text(const NoiseLevel& level);

// A sigma window as a restart's lock compares it, by its bands' values, never their spelling: each
// band in the window's order as [HIGH, LOW], or [HIGH, LOW, VALUE] with a value of its own.
text::Value sigma_window_value(std::span<const kinomtl::ltx2::SigmaBand> bands);

}  // namespace kinomtl::config::ltx2
