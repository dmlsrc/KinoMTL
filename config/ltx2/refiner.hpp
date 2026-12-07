// Stage 2's transformer, schedule, sampler and audio defaults, recipe validation, and warnings.
// Stage-specific adapter selection is resolved in stage_adapters.hpp.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "config/ltx2/known_adapters.hpp"
#include "config/ltx2/noise_levels.hpp"
#include "config/ltx2/options.hpp"
#include "config/model.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/ltx2/refiner.hpp"
#include "kinomtl/sampling.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// The known adapter that runs the distilled stage 2 in one step.
inline constexpr std::string_view kOneStepAdapter = "lv-1step";

// Whether `adapter`, the adapter a refiner names, is lvladikov's one-step adapter. Its refiner,
// lv-1step, is the distilled stage 2 in one step (refiner_steps 1) on its own file and strength,
// so it takes, refuses and warns of what refiner_steps 1 does.
bool is_one_step_adapter(const KnownAdapter* adapter);

// --refiner as `values` give it, "distilled" unless given.
std::string refiner_value(const text::Value& values);

// A refiner value as the restart locks, the stage-2 changes that AdaIN's replay reads and a layer
// that names a refiner compare it: lv-1step as distilled, whose one step it is, and any other as
// it is; the steps, strength and file tell the refines apart. So restating refiner_steps 1 as
// lv-1step, or lv-1step at strength 1 on its own file as refiner_steps 1, is no change.
std::string compared_refiner(std::string_view refiner);

// The transformer `values`' refiner runs stage 2 on: a SoL refiner's, sol23 or sol25; or the
// run's own, distilled, for the distilled stage 2 and for a refiner adapter.
kinomtl::ltx2::RefinerKind refiner_of(const text::Value& values);

// The adapter named by the refiner recipe. Direct and implicit choices use stage_adapter_choice.
const KnownAdapter* refiner_adapter_of(const text::Value& values);

// The recipe step count before an explicit sigma schedule, 3 for distilled or 1 for the other
// recipes at auto. Distilled and sol25-adapter can set 1 or 3 explicitly.
std::int64_t refine_steps(const text::Value& values);

// refiner_strength as `values` give it, 1 unless given.
double refiner_strength(const text::Value& values);

// refiner_noise as `values` give it, or its auto: high for the distilled stage 2, its first
// level, and lvladikov's one-step recipe; a refiner adapter's own level from its data file, high
// for sol25-adapter, its card's Recipe 1, and for lv-1step, that one-step recipe; and mid for the
// whole SoL refiners, KinoMTL's choice for both, where sol25's own recipe is high and sol23's mid.
// Whatever the steps, and whether or not a given schedule replaces it.
NoiseLevel refiner_noise_choice(const text::Value& values);

// The level stage 2's one step starts from as `values` give it: for a one-step refine with no
// stage2_sigmas, refiner_noise, its auto as refiner_noise_choice resolves it; none for the
// distilled three steps or a given schedule.
std::optional<NoiseLevel> refiner_noise(const text::Value& values);

// Stage 2's schedule as `values` give it: their stage2_sigmas when given and not empty, else the
// one step from refiner_noise's level, else empty, which is the distilled schedule.
std::vector<double> stage2_sigmas(const text::Value& values);

// The sampler at auto: ancestral for a video draft with lv-2step, deterministic Euler for a
// one-step refine or full SoL refiner. Other schedules use the generation's default.
std::optional<Sampler> recipe_sampler(const text::Value& values, int stage);

// Where stage `stage`'s schedule comes from, as the receipts record it: "explicit" when given,
// "draft-steps" (stage 1, four or two steps) or "refiner-noise" (stage 2, a one-step refine) when a
// recipe implies it, else "distilled-literal".
std::string sigma_source(const text::Value& values, int stage);

// The stage-2 audio `values` give (refiner_audio): frozen, refined or isolated; none for auto.
std::optional<kinomtl::ltx2::RefinerAudio> refiner_audio_given(const text::Value& values);

// Stage 2's audio as `values` resolve it. At auto, a one-step refine or full SoL refiner freezes
// audio. Other schedules refine it. A run without audio uses video alone.
kinomtl::ltx2::RefinerAudio refiner_audio(const text::Value& values);
// The same of bound options.
kinomtl::ltx2::RefinerAudio refiner_audio(const GenerateOptions& options);

// Whether the options run a stage 2: two stages, not a draft, a decode restart or text to audio.
bool stage2_runs(const GenerateOptions& options);
// Whether the run computes the input to stage 2 with the upscaler and AdaIN.
bool upscales_stage2(const GenerateOptions& options);

// Warn if a full SoL refiner or active one-step SoL or LV adapter refines audio, or if a multistep
// distilled refine isolates audio. Call after adding stage adapters to the options.
std::optional<std::string> refiner_audio_warning(const GenerateOptions& options);

// The noise level that set stage 2's schedule, as the run log and the receipts record it:
// {"given": refiner_noise as given or auto, "preset": the ladder's name for the level or null for
// a number, "level": LEVEL}, or null when none did (refiner_noise).
text::Value refiner_noise_record(const text::Value& values);

// Validate the merged refiner recipe, schedule and adapter controls. Full SoL refiners require a
// stage 2 and refuse HDR, generated keyframes, stage adapter controls, and stage-2 strength on
// the distilled entry. The named SoL adapter recipe also requires stage 2. A one-step recipe
// uses either refiner_noise or stage2_sigmas to set the schedule. Throws ConfigError.
void check_refiner(const Model& model, const text::Value& values);

// Whether the run runs a SoL refiner's stage: a SoL refiner, and a stage 2 to run, not a draft or
// a decode restart. Only such a run looks the refiner's transformer up.
bool refiner_runs(const GenerateOptions& options);

// Where the refiner's stage takes its text from, on a run of `generation`: the station
// refiner_text_conditioning names; the prompt encoded again as the refiner's recipe encodes it,
// its own generation's stock text (refiner_text auto on a run of the other generation); or the
// run's own text conditioning (refiner_text run, and auto on a run of the refiner's generation,
// whose own text already is the recipe's).
enum class RefinerTextSource { station, encoded, run };
RefinerTextSource refiner_text_source(const GenerateOptions& options,
                                      kinomtl::ltx2::ModelGeneration generation);
// "station", "encoded" or "run".
std::string_view refiner_text_source_name(RefinerTextSource source) noexcept;

// The warnings of a run off the refiner's recipe, `refiner` its found transformer and `files` the
// run's: adapters in the refiner's stage, which NVIDIA's recipe runs bare; and the run's own text
// conditioning for a refiner of the other generation, whose recipe encodes the prompt with its
// own generation's stock text.
std::vector<std::string> refiner_warnings(const GenerateOptions& options,
                                          const kinomtl::ltx2::ModelFiles& files,
                                          const kinomtl::ltx2::RefinerFiles& refiner);

// The run log's refiner, for a SoL refiner's stage: which refiner, its transformer, generation and
// cached revision, its schedule and the noise level that set it, the run's audio in its stage as it
// runs (isolated in a run without audio) and where its text comes from, with the recipe's text
// files when the run encodes it (`text`) on a run of `generation`.
text::Value refiner_report(const GenerateOptions& options,
                           const kinomtl::ltx2::RefinerFiles& refiner,
                           kinomtl::ltx2::ModelGeneration generation,
                           const kinomtl::ltx2::RefinerTextFiles* text);

}  // namespace kinomtl::config::ltx2
