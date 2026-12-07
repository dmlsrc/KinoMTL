// LTX's sigma windows: the noise levels a stage option applies at, step by step, as bands of levels
// that each may give the option a value of its own there. Adapters' strengths and temporal
// coherence's tau take the same grammar, so a run has one band syntax.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kinomtl::ltx2 {

// One band of a window: the noise levels from `low` to `high`, both included, and the value a step
// starting at one of them takes, in a stage where the option is on; without one, the option's own
// for the stage.
struct SigmaBand {
    double low = 0.0;
    double high = 1.0;
    std::optional<double> strength;
    bool operator==(const SigmaBand&) const = default;
};

// What a band's @ value is: an adapter's strength, any finite number, negative ones too; or
// temporal coherence's tau, a finite number from 0.
enum class BandValue : std::uint8_t { strength, tau };

// A sigma window's bands, joined by commas, the first that holds a level taking it: HIGH:LOW, its
// two ends in either order, since a schedule's levels only fall, so 0.725:0 and 0:0.725 are one
// band; or LOW alone, the levels from LOW up to 1; either followed by @VALUE. Refuses an empty
// window or band, a level that is not a number from 0 to 1, and a value `value` does not take.
std::vector<SigmaBand> parse_sigma_window(std::string_view text, BandValue value);

// The window in one spelling, as schedules print their levels, high to low: each band as
// HIGH:LOW, LOW alone as 1:LOW, followed by @VALUE when it has one, each number in its shortest
// form.
std::string sigma_window_text(std::span<const SigmaBand> bands);

// The first band of `window` that holds `level`, compared at FP32 as a schedule runs, so that a
// band edge written as one of the schedule's levels holds it; null when none does.
const SigmaBand* band_holding(std::span<const SigmaBand> window, float level);

// An option's value at each step of `sigmas`, a stage's schedule, one more level than its steps:
// at `value` 0, 0 at every step, the option off in the stage whatever its window; without a
// window, `value` at every step; with one, each step takes the first band that holds the level it
// starts from, at the band's value or else `value`, and 0 where no band holds that level. Throws
// kinomtl::Error for a schedule of fewer than two levels.
std::vector<double> step_values(std::span<const SigmaBand> window, double value,
                                std::span<const float> sigmas);

// Whether a band of `window` holds a level a step of `sigmas` starts from.
bool holds_a_step(std::span<const SigmaBand> window, std::span<const float> sigmas);

// The levels the steps of `sigmas` start from, each in its shortest form, joined by ", ".
std::string step_levels_text(std::span<const float> sigmas);

}  // namespace kinomtl::ltx2
