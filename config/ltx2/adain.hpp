// Stage 2's AdaIN as the configuration takes it (kinomtl/ltx2/adain.hpp): adain, a factor, auto or
// anchored, and its sub-options, adain_target, adain_offset, adain_spread, adain_guard,
// adain_region, adain_region_window and adain_region_saturation, and anchored's adain_detail,
// adain_background and adain_fallback; what they refuse, and how a layer that changes adain or
// adain_region clears what only the old value read; the engine's request, its calibration resolved
// for the refine the run runs (adain_calibration.hpp); the warnings of a run out of that
// calibration, and of an anchored run off what was tested; what the plan, the printed
// configuration and the run log show of it; and a saved run's AdaIN, whose offset a stage-2
// restart of the same draft replays, or re-measures from its final when the restart asks for it.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "config/generate_config.hpp"
#include "config/ltx2/adain_calibration.hpp"
#include "config/ltx2/options.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/ltx2/adain.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// The AdaIN options, in their declaration order.
inline constexpr std::string_view kAdainOptions[] = {"adain"_option,
                                                     "adain_target"_option,
                                                     "adain_offset"_option,
                                                     "adain_spread"_option,
                                                     "adain_guard"_option,
                                                     "adain_region"_option,
                                                     "adain_region_window"_option,
                                                     "adain_region_saturation"_option,
                                                     "adain_detail"_option,
                                                     "adain_background"_option,
                                                     "adain_fallback"_option};

// Anchored's own options, which only adain anchored reads.
inline constexpr std::string_view kAnchoredOptions[] = {
    "adain_detail"_option, "adain_background"_option, "adain_fallback"_option};

// adain as `values` give it: whether it is auto, whether it is anchored, and its factor, 1 unless
// given, whatever runs stage 2: the LTX-2.3 refiner's recipe restyles, and the LTX-2.5 refiner and
// the distilled stage 2 take the same, off their recipes, which have none; 1 at auto and anchored
// too, the floor auto starts from.
bool adain_automatic(const text::Value& values);
bool adain_anchored(const text::Value& values);
double adain_factor(const text::Value& values);

// The AdaIN options `values` give, as GenerateOptions holds them.
AdainOptions adain_options(const text::Value& values);

// The first AdaIN option `values` give, which a run without a stage 2 refuses; empty for none.
std::string_view given_adain_option(const text::Value& values);

// The refusal of `option`, an AdaIN option given to a run that `lacks` the upscaled latent, as
// "stages 1 runs no upscale", with the `alternative` to leaving it out: a ConfigError naming it.
ConfigError adain_refusal(std::string_view option, std::string_view lacks,
                          std::string_view alternative);

// AdaIN's refusals, once the layers are merged: adain_target beside a factor, since it only feeds
// auto's factor, which auto and anchored read; adain_offset measured beside a factor, and outside a
// stage-2 restart, which alone has a saved run's final to re-measure; adain_region_window and
// adain_region_saturation without adain_region above 0, where they would do nothing; anchored's
// options beside a factor or auto, which do not read them; and anchored beside a spread given as a
// factor, which its map scales with each token's whole correction, and beside adain_guard retry,
// which re-picks one shared factor. Throws ConfigError.
void check_adain(const text::Value& values);

// A stack rule: a layer that gives adain a factor clears the layers' below adain_target and
// adain_offset, which only auto's factor reads; one that gives adain a factor or auto their
// anchored options, which only anchored reads; and one that gives adain_region 0 their
// adain_region_window and adain_region_saturation, which only the region levels read. With no
// layers below known, `below` null, a composed configuration replayed or saved, the same for those
// of its own it does not give. A layer that gives adain auto or anchored, or adain_region above 0,
// clears no more, so a restart that restates them keeps the saved target and window.
void adain_selection(text::Value& layer, const text::Value* below);

// adain as a restart's lock compares it: "auto", "anchored", or the factor it resolves to.
text::Value adain_stage_value(const text::Value& values);

// adain_background as a restart's lock compares it: "auto", or the factor it resolves to, draft's
// 1, so that draft and 1 are one background.
text::Value adain_background_stage_value(const text::Value& values);

// The refiner value and steps of the refine `options` run in stage 2, as the calibration names
// them, once the run's stage adapters are added (add_stage_adapters in stage_adapters.hpp). The
// refiner follows the strength each adapter runs at on each stage-2 step, as the engine resolves
// it over the schedule (kinomtl::ltx2::AdapterSelection::step_strengths), the distilled adapter
// aside: none running gives --refiner's, a refiner adapter at strength 0, which stage 2 drops,
// giving the refiner it runs on; one known refiner adapter alone, on the run's own transformer and
// its own targets, at strength 1 on every step, its value (sol25-adapter), whether --refiner or
// --adapter names it, and lvladikov's one-step adapter in one step the distilled refine it belongs
// to, whether refiner_steps 1, --refiner lv-1step or --adapter names it; at one strength between 0
// and 1 on every step, the nearer of the two, the one with the lower target at 0.5, borrowed; any
// other adapters --refiner's, borrowed. Auto's warning and the guard's name a borrowed refine's
// strength or entries. A run that adds no entry for --refiner's adapter, a draft, takes the refine
// that adapter belongs to, distilled for lv-1step. The steps are those its stage-2 schedule runs,
// its levels less one: 3 for the distilled schedule, 1 for a one-step refine's or a given one of
// two levels.
std::string adain_refiner(const GenerateOptions& options);
std::int64_t adain_steps(const GenerateOptions& options);

// The level stage 2's first step starts from: its schedule's first, or the distilled schedule's,
// 0.909375, high.
double refine_start(const GenerateOptions& options);

// The calibration of the refine `options` run, by its refiner and steps (adain_refiner,
// adain_steps), provisional for stage-2 adapters it does not cover. Steps the calibration lists
// none for, such as a two-step schedule, borrow the same refiner's refine with the lowest target,
// the gentlest push, which auto's warning and the guard's name as provisional. At a stage-2 restart
// that changes none of the options its refine is made of (the refiner, its adapter and strength,
// the stage-2 schedule and the adapters with their stage strengths and windows, as
// RestartPlan::refine_changes compares them), the saved run's record whole (SavedCalibration),
// replayed whatever this build's rules would take, adain_refiner and the record's strength its
// own, and auto's warnings say what the rules would take instead. Throws kinomtl::Error for a
// refiner the calibration lists no refine of, which a test ties to every refiner.
const AdainRefineCalibration& refine_calibration(const GenerateOptions& options);

// Why a stage-2 restart's saved run's measured final gives it no offset, as the warning of
// adain_offset measured names it: no stage-2 restart of a run with an AdaIN record; other stage-1
// latents (restart_latents); no gauge readings in the saved run's report; a change of stage 2 but
// AdaIN's own options (RestartPlan::refine_changes); another seed or noise stream, which draw
// stage 2's noise (RestartPlan::noise_changes); a changed or unverified adapter profile
// (RestartPlan::stage2_adapter_changes); changed or unverified model component identities
// (RestartPlan::stage2_file_changes); saved inputs, the
// stage-1 latents and the text station, not compared with the identities the saved run's log
// records for them, or other than those (RestartPlan::station_changes); and a saved record of
// another refine (refiner, steps, strength or first level, its steps those its schedule ran; a run
// log that recorded the recipe's nominal steps, which differ, measures none). None when it gives
// one (measured_offset).
std::optional<std::string> why_unmeasured(const GenerateOptions& options);

// The offset a stage-2 restart re-aims auto from, the saved run's measured final's: the saved
// final less the region levels' share and the slope times the saved start, when why_unmeasured
// finds no reason against it; none otherwise.
std::optional<double> measured_offset(const GenerateOptions& options,
                                      const AdainRefineCalibration& refine);

// The offset auto predicts the final from, and where it comes from, as the run log's
// offset_source names it: "measured", measured_offset, for a stage-2 restart that asks for it
// (adain_offset measured) and gets one; "saved", the offset the saved run used, replayed at a
// stage-2 restart that replays its calibration whole (refine_calibration) or keeps the saved
// refiner and step count, authored adapter settings, and applied adapter receipts;
// else "refine", the refine's calibrated offset, as a first run takes, a run log without the
// record among them.
struct AdainOffset {
    double value = 0.0;
    std::string_view source;
};
AdainOffset adain_offset(const GenerateOptions& options, const AdainRefineCalibration& refine);

// The engine's AdaIN for a run of `generation` that runs stage 2: the options' parts, anchored's
// with the calibration file's texture estimate and gate, the gauge, and the refine's calibration
// (refine_calibration), with auto's target given or the calibration's, its offset adain_offset's,
// auto's floor and cap the calibration file's or a replayed record's, and why the guard's warning
// level is provisional on the run, as adain_warnings words it, for the guard's own warnings.
kinomtl::ltx2::AdainRequest adain_request(const GenerateOptions& options,
                                          kinomtl::ltx2::ModelGeneration generation);

// The warnings of a run that runs stage 2 with auto or anchored, or a guard that retries, out of
// the refine's calibration (anchored's naming what its warning level rests on too, since its
// forecast compares with it): a calibration borrowed from another refine of the refiner, a
// prediction or levels not measured for the refine, a run of another generation, a first level
// other than high (a lower start passes more of the start latent into the final, so auto would
// overshoot), the diffusion decoder (the levels are the conv decoder's, whose grid it does not
// draw), a stage-2 restart with a changed refiner, step count, adapter selection, or timing
// (auto takes the refine's calibrated offset), temporal coherence's gain at a step of the
// refine, a tau above 0 (the prediction was calibrated without it), and for the guard a refine with
// no warning level; for anchored with --adain-fallback off, the forecast it reports as deciding
// nothing, and auto's factor and target only for an auto background; for a restart that asks for
// the measured offset and cannot have it, why_unmeasured's reason and the offset auto takes
// instead; and for anchored, off what was tested: region levels above 0, and a refine other than
// sol25-adapter's or sol23's own in one step.
std::vector<std::string> adain_warnings(const GenerateOptions& options,
                                        kinomtl::ltx2::ModelGeneration generation);

// AdaIN as the plan and the printed configuration show it: "1, to the stage-1 latent's
// statistics", "auto (target 0.6), ...", "anchored (detail 0.75, background draft, fallback
// auto, target 0.6), ...", or "off" for nothing restyled, with the spread, the region levels and
// the guard's level when they apply.
std::string adain_text(const kinomtl::ltx2::AdainRequest& request);

// The run log's AdaIN at the start of a run that runs stage 2: the options as they resolve,
// anchored's detail, background and fallback with the texture estimate's source among them,
// auto's target and where it came from (given, refine, or saved for a replayed calibration), and
// the calibration the run takes: the refine (refiner, the steps its schedule runs, strength, the
// one its refiner adapter runs at on every step, 1 for any other refine, first level, generation),
// the slope, the offset and where it came from, the warning level, the region share, the floor and
// the cap, and which parts were measured, none of a borrowed refine's, a replayed record's as it
// marks them.
text::Value adain_record(const GenerateOptions& options,
                         const kinomtl::ltx2::AdainRequest& request);

// A saved run's AdaIN from its run log `payload`: its start's adain record, which a run that runs
// stage 2 writes, with its readings from its report's adain gauge when it has them; none when the
// record is missing or malformed, since it is advisory.
std::optional<SavedAdain> saved_adain(const text::Value& payload);

}  // namespace kinomtl::config::ltx2
