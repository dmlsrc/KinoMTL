// The draft (stage 1): its denoising schedule, adapter cutoff and strength, and validation of
// stage-specific adapter controls. Adapter choice is resolved in stage_adapters.hpp.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "config/ltx2/known_adapters.hpp"
#include "config/ltx2/noise_levels.hpp"
#include "config/model.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// Stage 1's schedules by draft_steps: 8 runs the distilled schedule (kinomtl/ltx2/recipe.hpp); 4
// its levels 1, 0.975, 0.909375 and 0.725 to 0; 2 lv-2step's, as its author gives it.
inline constexpr std::array<double, 5> kFourStepStage1Sigmas{1.0, 0.975, 0.909375, 0.725, 0.0};
inline constexpr std::array<double, 3> kTwoStepStage1Sigmas{1.0, 0.909375, 0.0};

// The known adapter that runs a two-step draft.
inline constexpr std::string_view kTwoStepAdapter = "lv-2step";

// draft_steps as `values` give it: 8, 4 or 2, 8 unless given.
std::int64_t draft_steps(const text::Value& values);

// Stage 1's schedule as `values` give it: their stage1_sigmas when given and not empty, else
// draft_steps' schedule, empty for 8, which is the distilled schedule. Every reader of stage 1's
// schedule or step count from a configuration takes it from here.
std::vector<double> stage1_sigmas(const text::Value& values);

// The levels stage 1's steps start from: its schedule but its last level, the distilled one's for
// an empty schedule.
std::vector<double> stage1_step_levels(const text::Value& values);

// The adapter named by the draft recipe. Direct and implicit selections use stage_adapter_choice.
const KnownAdapter* draft_adapter_of(const text::Value& values);

// Whether the video draft selects lv-2step. Its default sampler is ancestral.
bool two_step_adapter_drafts(const text::Value& values);

// Validate a stage's file selector and whether its strength and timing controls have a target.
struct StageAdapterChoice;
void check_stage_adapter_controls(const text::Value& values, int stage,
                                  const StageAdapterChoice& choice);

// The authored cutoff, or high for an adapter-backed draft recipe with no timing override.
std::optional<NoiseLevel> draft_adapter_noise(const text::Value& values);

// draft_strength as `values` give it, 1 unless given.
double draft_strength(const text::Value& values);

// Validate merged draft controls and ensure an applicable cutoff covers at least one step.
void check_draft(const text::Value& values);

// A stack rule: preserve a stage adapter's file, strength, and timing across compatible
// selections of the same adapter. Replacing or removing the adapter clears its inherited
// controls. A timing choice takes precedence over other forms from lower layers. The refine's
// starting sigma and supported counts follow its recipe. With no layers below, reconstruct the
// clear markers a composed configuration can carry when printed or saved.
void draft_and_refiner_selection(text::Value& layer, const text::Value* below);

}  // namespace kinomtl::config::ltx2
