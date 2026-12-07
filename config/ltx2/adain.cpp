#include "config/ltx2/adain.hpp"

#include <algorithm>
#include <format>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "config/generate_config.hpp"
#include "config/ltx2/adapter_records.hpp"
#include "config/ltx2/coherence.hpp"
#include "config/ltx2/known_adapters.hpp"
#include "config/ltx2/noise_levels.hpp"
#include "config/ltx2/refiner.hpp"
#include "config/ltx2/restart.hpp"
#include "config/ltx2/stage_adapters.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/ltx2/refiner.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::config::ltx2 {

namespace {

using kinomtl::ltx2::AdainBackground;
using kinomtl::ltx2::AdainFallback;
using kinomtl::ltx2::AdainGuard;
using kinomtl::ltx2::AdainRequest;
using text::Value;

constexpr std::string_view kRefineAdapterOptions[] = {
    "refiner_adapter"_option, "refiner_strength"_option, "refiner_adapter_sigma_window"_option,
    "refiner_adapter_step_strengths"_option, "adapters"_option};
constexpr std::string_view kRefineOptions[] = {"refiner"_option, "refiner_steps"_option,
                                               "refiner_noise"_option, "stage2_sigmas"_option};

bool same_refine_adapters(const RestartPlan& restart) {
    return restart.stage2_adapter_changes && restart.stage2_adapter_changes->empty() &&
           std::ranges::none_of(restart.refine_changes, [](std::string_view changed) {
               return std::ranges::contains(kRefineAdapterOptions, changed);
           });
}

std::optional<std::string> applied_adapter_change(const RestartPlan& restart) {
    if (!restart.stage2_adapter_changes) {
        return "this restart has not compared its stage-2 adapters with the saved receipts";
    }
    if (!restart.stage2_adapter_changes->empty()) {
        return "this restart changes the saved run's applied stage-2 adapters (" +
               text::join(*restart.stage2_adapter_changes, ", ") + ")";
    }
    return std::nullopt;
}

// The saved run's calibration a stage-2 restart replays whole: its run log's record, when the
// restart keeps its refine schedule, authored adapter settings, and applied adapter profile.
const SavedCalibration* replayed_calibration(const GenerateOptions& options) {
    const std::optional<RestartPlan>& restart = options.restart;
    if (!restart || restart->stage != "stage-2" || !restart->stage2_start.empty() ||
        !restart->source_adain || !restart->source_adain->calibration ||
        !same_refine_adapters(*restart)) {
        return nullptr;
    }
    for (const std::string& changed : restart->refine_changes) {
        if (std::ranges::contains(kRefineOptions, changed)) {
            return nullptr;
        }
    }
    return &*restart->source_adain->calibration;
}

// Whether `value` is the string `choice`.
bool is_choice(const text::Value* value, std::string_view choice) {
    return value != nullptr && value->is(VKind::string) && value->as_string() == choice;
}

// A number `values` give `path` as a number, unset for a choice or nothing.
std::optional<double> given_number(const text::Value& values, std::string_view path) {
    const text::Value* value = given(values, path);
    if (value != nullptr && (value->is(VKind::real) || value->is(VKind::integer))) {
        return value->as_real();
    }
    return std::nullopt;
}

// Whether `values` restart from stage 2: a restart request whose stage is stage-2.
bool stage2_restart(const text::Value& values) {
    return given(values, "restart"_option) != nullptr &&
           is_choice(given(values, "restart_from"_option), "stage-2");
}

// A level at FP32, as the stages compare and run it.
bool same_level(double a, double b) { return static_cast<float>(a) == static_cast<float>(b); }

std::string shortest(double value) { return text::shortest(value); }

// A refine of `refiner` in `steps` as messages name it: "sol25-adapter", "distilled in three
// steps", "sol25 in two steps".
std::string refine_words(std::string_view refiner, std::int64_t steps) {
    const std::string count = steps == 1   ? "one step"
                              : steps == 2 ? "two steps"
                              : steps == 3 ? "three steps"
                                           : std::format("{} steps", steps);
    return refiner == "distilled" || steps != 1 ? std::format("{} in {}", refiner, count)
                                                : std::string(refiner);
}

// A calibrated refine as messages name it.
std::string refine_name(const AdainRefineCalibration& refine) {
    return refine_words(refine.refiner, refine.steps);
}

// Whether an entry runs on its known adapter's own targets.
bool own_targets(const kinomtl::ltx2::AdapterSelection& entry, const KnownAdapter& known) {
    return canonical_adapter_terms(entry.exclude) == canonical_adapter_terms(known.exclude) &&
           canonical_adapter_terms(entry.include) == canonical_adapter_terms(known.include);
}

// The refine a known adapter belongs to alone at strength 1 on its own targets in `steps` steps,
// as the calibration names it: lvladikov's one-step adapter's in one step, the distilled refine,
// whose one-step numbers are his, whichever option names it; a refiner adapter's, its --refiner
// value (sol25-adapter); none for any other adapter, or lv-1step in other steps.
std::optional<std::string> own_refine(const KnownAdapter& known, std::int64_t steps) {
    if (is_one_step_adapter(&known)) {
        return steps == 1 ? std::optional<std::string>(
                                kinomtl::ltx2::refiner_name(kinomtl::ltx2::RefinerKind::distilled))
                          : std::nullopt;
    }
    return known.refiner.empty() ? std::nullopt : std::optional(known.refiner);
}

// The calibration of a refine of `refiner` in `steps`: its own, else, for steps the calibration
// lists none for, the refiner's with the lowest target, the gentlest push. Throws kinomtl::Error
// for a refiner it lists no refine of.
const AdainRefineCalibration& calibration_of(std::string_view refiner, std::int64_t steps) {
    if (const AdainRefineCalibration* refine = adain_refine_calibration(refiner, steps)) {
        return *refine;
    }
    const AdainRefineCalibration* lowest = nullptr;
    for (const AdainRefineCalibration& refine : adain_calibration().refines) {
        if (refine.refiner == refiner && (lowest == nullptr || refine.target < lowest->target)) {
            lowest = &refine;
        }
    }
    if (lowest == nullptr) {
        throw Error("AdaIN's calibration lists no refine of " + std::string(refiner));
    }
    return *lowest;
}

// The refine AdaIN's calibration takes stage 2 for, by the strength each adapter runs at on each
// of stage 2's steps, as the engine resolves it over the run's stage-2 schedule
// (kinomtl::ltx2::AdapterSelection::step_strengths), the distilled adapter aside, which makes the
// run's own transformer the distilled model; an entry runs in stage 2 when its strength is not 0
// on one of the steps, as the engine runs it.
// - None: the refiner --refiner runs, distilled, sol23 or sol25.
// - One known refiner adapter alone, on the run's own transformer and its own targets, at one
//   strength on every step: at 1, its own refine, the refiner it is named by, sol25-adapter, or for
//   lvladikov's one-step adapter in one step the distilled refine it belongs to; between 0 and 1,
//   the nearer of the refines measured at the ends, its own above 0.5 and the refiner without it
//   below, the one with the lower target at 0.5, borrowed (`partial`).
// - Anything else, the refiner --refiner runs, borrowed (`uncovered`, its entries).
// A draft's planned refine evaluates its stage-owned adapter and explicit records on its future
// schedule. The planned adapter is outside the runtime adapter list, so it has no index there.
struct RefineAdapter {
    const kinomtl::ltx2::AdapterSelection* selection;
    const KnownAdapter* known;
    std::optional<std::size_t> index;
};

struct RefineClass {
    std::string refiner;
    double strength = 1.0;
    std::optional<RefineAdapter> partial;  // The adapter at a strength between 0 and 1.
    std::vector<RefineAdapter> uncovered;  // The adapters of a profile without a calibration.
};
RefineClass refine_class(const GenerateOptions& options) {
    const std::string base(kinomtl::ltx2::refiner_name(options.refiner.kind));
    const std::vector<float> sigmas = stage_schedule(options, 2);
    std::vector<RefineAdapter> active;
    std::vector<double> strengths;  // the sole active entry's, at each step
    const auto add_active = [&](const kinomtl::ltx2::AdapterSelection& selection,
                                const KnownAdapter* known, std::optional<std::size_t> index) {
        std::vector<double> steps = selection.step_strengths(2, sigmas);
        if (std::ranges::any_of(steps, [](double strength) { return strength != 0.0; })) {
            active.push_back({&selection, known, index});
            strengths = std::move(steps);
        }
    };
    for (std::size_t index = 0; index < options.adapters.size(); ++index) {
        if (options.distilled && options.distilled->index == index) {
            continue;
        }
        add_active(options.adapters[index], known_adapter_entry(options, index), index);
    }
    if (const auto& planned = options.refiner.planned_adapter) {
        add_active(*planned, options.refiner.adapter, std::nullopt);
    }
    if (active.empty()) {
        return {.refiner = base};
    }
    const std::int64_t steps = adain_steps(options);
    // The refine the sole entry belongs to at strength 1: a known refiner adapter's, on the run's
    // own transformer and its own targets; none for any other entry, or several.
    const std::optional<std::string> own = [&]() -> std::optional<std::string> {
        if (active.size() != 1 || options.refiner.kind != kinomtl::ltx2::RefinerKind::distilled) {
            return std::nullopt;
        }
        const RefineAdapter& entry = active.front();
        if (entry.known == nullptr || !own_targets(*entry.selection, *entry.known)) {
            return std::nullopt;
        }
        return own_refine(*entry.known, steps);
    }();
    const double strength = strengths.front();
    if (own && std::ranges::all_of(strengths, [&](double s) { return s == strength; })) {
        if (strength == 1.0) {
            return {.refiner = *own};
        }
        if (strength > 0.0 && strength < 1.0) {
            const bool upper =
                strength > 0.5 || (strength == 0.5 && calibration_of(*own, steps).target <
                                                          calibration_of(base, steps).target);
            return {
                .refiner = upper ? *own : base, .strength = strength, .partial = active.front()};
        }
    }
    return {.refiner = base, .uncovered = std::move(active)};
}

// Why the calibration of the run of `options`, `refine`, is borrowed: a refiner adapter at a
// strength between the refines it was measured at, or adapters it does not cover (refine_class);
// and another refine of its refiner, since the calibration lists none of the steps the run takes
// (refine_calibration); empty for its own.
std::vector<std::string> borrowed_reasons(const GenerateOptions& options,
                                          const AdainRefineCalibration& refine) {
    std::vector<std::string> out;
    if (replayed_calibration(options) != nullptr) {
        return out;  // the saved run's own, its marks its own
    }
    const RefineClass refined = refine_class(options);
    const std::int64_t steps = adain_steps(options);
    const auto name = [&](const RefineAdapter& entry) {
        if (entry.index) {
            return entry_text(options, *entry.index);
        }
        return entry.known != nullptr ? "the planned " + entry.known->keyword + " refine adapter"
                                      : std::string("the planned refine adapter");
    };
    if (refined.partial) {
        const std::string base(kinomtl::ltx2::refiner_name(options.refiner.kind));
        const std::string own = own_refine(*refined.partial->known, steps).value_or(base);
        out.push_back(std::format(
            "stage 2 runs {} at strength {}, between the refines the calibration measured, {} at "
            "strength 1 and {} without it, so it borrows the numbers of {}, the {}",
            name(*refined.partial), shortest(refined.strength), refine_words(own, steps),
            refine_words(base, steps), refine_name(refine),
            refined.strength == 0.5 ? "lower target, both being as near" : "nearer"));
    }
    if (!refined.uncovered.empty()) {
        std::vector<std::string> entries;
        for (const RefineAdapter& entry : refined.uncovered) {
            entries.push_back(name(entry));
        }
        out.push_back(std::format(
            "stage 2 runs adapters the calibration does not cover ({}), so it borrows the numbers "
            "of {}; it covers a known refiner adapter alone, on its own targets, at one strength "
            "on every step",
            text::join(entries, ", "), refine_name(refine)));
    }
    if (refine.steps != steps) {
        out.push_back(std::format(
            "the calibration lists no refine of {}, so it borrows {}'s numbers, its lowest target "
            "for {}",
            refine_words(refine.refiner, steps), refine_name(refine), refine.refiner));
    }
    return out;
}

// The strength the refine of `options` runs its refiner adapter at, as the run log records it
// beside the refine whose numbers it takes: the adapter's, at one strength on every step; 1 for
// any other refine.
double refine_strength(const GenerateOptions& options) {
    return replayed_calibration(options) != nullptr ? options.restart->source_adain->strength
                                                    : refine_class(options).strength;
}

}  // namespace

bool adain_automatic(const text::Value& values) {
    return is_choice(given(values, "adain"_option), "auto");
}

bool adain_anchored(const text::Value& values) {
    return is_choice(given(values, "adain"_option), "anchored");
}

double adain_factor(const text::Value& values) {
    return given_number(values, "adain"_option).value_or(1.0);
}

AdainOptions adain_options(const text::Value& values) {
    AdainOptions o;
    o.automatic = adain_automatic(values);
    o.factor = adain_factor(values);
    o.target = given_number(values, "adain_target"_option);
    o.offset_measured = is_choice(given(values, "adain_offset"_option), "measured");
    o.spread = given_number(values, "adain_spread"_option);
    if (const text::Value* guard = given(values, "adain_guard"_option)) {
        o.guard = guard->as_string() == "retry" ? AdainGuard::retry
                  : guard->as_string() == "off" ? AdainGuard::off
                                                : AdainGuard::warn;
    }
    o.region = given_number(values, "adain_region"_option).value_or(0.0);
    if (const text::Value* window = given(values, "adain_region_window"_option)) {
        o.region_window = static_cast<std::int64_t>(window->as_integer());
    }
    o.anchored = adain_anchored(values);
    o.detail = given_number(values, "adain_detail"_option).value_or(o.detail);
    if (const text::Value* background = given(values, "adain_background"_option)) {
        if (background->is(VKind::string)) {
            o.background = background->as_string() == "auto" ? AdainBackground::automatic
                                                             : AdainBackground::draft;
        } else {
            o.background = AdainBackground::factor;
            o.background_factor = background->as_real();
        }
    }
    if (is_choice(given(values, "adain_fallback"_option), "off")) {
        o.fallback = AdainFallback::off;
    }
    o.given = std::string(given_adain_option(values));
    return o;
}

std::string_view given_adain_option(const text::Value& values) {
    for (const std::string_view option : kAdainOptions) {
        if (given(values, option) != nullptr) {
            return option;
        }
    }
    return {};
}

ConfigError adain_refusal(std::string_view option, std::string_view lacks,
                          std::string_view alternative) {
    const std::string name(option);
    return ConfigError(
        (option == "adain"_option ? name + " restyles the upscaled latent"
                                  : name + " shapes stage 2's AdaIN, which restyles the upscaled "
                                           "latent") +
        ", and " + std::string(lacks) + ": leave " + name + " out, or " + std::string(alternative));
}

void check_adain(const text::Value& values) {
    const bool anchored = adain_anchored(values);
    // The target feeds auto's factor alone, which auto and anchored read.
    if (given(values, "adain_target"_option) != nullptr && !adain_automatic(values) && !anchored) {
        throw ConfigError("adain_target sets what adain auto lands the final at, and adain is " +
                          shortest(adain_factor(values)) +
                          (given(values, "adain"_option) == nullptr ? " (the default)" : "") +
                          ": give adain = \"auto\" (--adain auto), or leave adain_target out");
    }
    // Anchored's options shape its map alone.
    if (!anchored) {
        for (const std::string_view option : kAnchoredOptions) {
            if (given(values, option) != nullptr) {
                const std::string adain =
                    adain_automatic(values)
                        ? std::string("auto")
                        : shortest(adain_factor(values)) +
                              (given(values, "adain"_option) == nullptr ? " (the default)" : "");
                throw ConfigError(std::string(option) +
                                  " shapes adain anchored's texture push, and adain is " + adain +
                                  ": give adain = \"anchored\" (--adain anchored), or leave " +
                                  std::string(option) + " out");
            }
        }
    }
    // Anchored scales each token's whole correction by its own factor, and its guard never
    // retries, which would re-pick one shared push.
    if (anchored) {
        if (const std::optional<double> spread = given_number(values, "adain_spread"_option)) {
            throw ConfigError(
                "adain_spread " + shortest(*spread) +
                " gives the spread a factor of its own, and adain anchored scales each token's "
                "whole correction by that token's factor: leave adain_spread out (match), or give "
                "adain a factor or auto");
        }
        if (is_choice(given(values, "adain_guard"_option), "retry")) {
            throw ConfigError(
                "adain_guard retry runs stage 2 again at one lower shared push, and adain anchored "
                "gives each token a factor of its own: give adain_guard warn or off, or adain "
                "auto");
        }
    }
    // The measured offset re-aims auto from a saved run's final, which a stage-2 restart reads.
    if (is_choice(given(values, "adain_offset"_option), "measured")) {
        if (!adain_automatic(values) && !anchored) {
            throw ConfigError(
                "adain_offset measured re-aims what adain auto lands the final at, and adain is " +
                shortest(adain_factor(values)) +
                (given(values, "adain"_option) == nullptr ? " (the default)" : "") +
                ": give adain = \"auto\" (--adain auto), or leave adain_offset out");
        }
        if (!stage2_restart(values)) {
            throw ConfigError(
                "adain_offset measured re-aims auto from a saved run's measured final, which only "
                "a stage-2 restart reads: restart with restart_from = \"stage-2\" "
                "(--restart-from stage-2), or leave adain_offset out");
        }
    }
    // The window and the saturation restore shape the region levels, which strength 0 leaves out.
    if (given_number(values, "adain_region"_option).value_or(0.0) <= 0.0) {
        for (const std::string_view option :
             {"adain_region_window"_option, "adain_region_saturation"_option}) {
            if (given(values, option) != nullptr) {
                throw ConfigError(std::string(option) +
                                  " shapes the region levels, and adain_region is 0, which leaves "
                                  "them out: give adain_region above 0, or leave " +
                                  std::string(option) + " out");
            }
        }
    }
}

void adain_selection(text::Value& layer, const text::Value* below) {
    // Each of `paths` this layer does not give, cleared: with layers below, only where they give
    // it.
    const auto clear = [&](std::initializer_list<std::string_view> paths) {
        for (const std::string_view path : paths) {
            if (value_at(layer, path) == nullptr &&
                (below == nullptr || given(*below, path) != nullptr)) {
                set_at(layer, path, text::Value::make_null());
            }
        }
    };
    // A factor here, beside which a target and a measured offset are refused; a factor or auto,
    // beside which anchored's options are.
    if (const text::Value* adain = value_at(layer, "adain"_option);
        adain != nullptr && !adain->is(VKind::null) && !is_choice(adain, "anchored")) {
        if (!is_choice(adain, "auto")) {
            clear({"adain_target"_option, "adain_offset"_option});
        }
        clear({"adain_detail"_option, "adain_background"_option, "adain_fallback"_option});
    }
    // Region levels at 0 here, beside which their window and saturation restore are refused.
    if (const text::Value* region = value_at(layer, "adain_region"_option);
        region != nullptr && (region->is(VKind::real) || region->is(VKind::integer)) &&
        region->as_real() <= 0.0) {
        clear({"adain_region_window"_option, "adain_region_saturation"_option});
    }
}

text::Value adain_stage_value(const text::Value& values) {
    return adain_automatic(values)  ? Value::from_string("auto")
           : adain_anchored(values) ? Value::from_string("anchored")
                                    : Value::from_real(adain_factor(values));
}

text::Value adain_background_stage_value(const text::Value& values) {
    const text::Value* background = given(values, "adain_background"_option);
    if (is_choice(background, "auto")) {
        return Value::from_string("auto");
    }
    return Value::from_real(given_number(values, "adain_background"_option).value_or(1.0));
}

std::string adain_refiner(const GenerateOptions& options) {
    if (const SavedCalibration* saved = replayed_calibration(options)) {
        return saved->refine.refiner;
    }
    return refine_class(options).refiner;
}

std::int64_t adain_steps(const GenerateOptions& options) {
    return static_cast<std::int64_t>(stage_schedule(options, 2).size()) - 1;
}

double refine_start(const GenerateOptions& options) {
    return options.stage2_sigmas.empty() ? static_cast<double>(kinomtl::ltx2::kStage2Sigmas[0])
                                         : options.stage2_sigmas.front();
}

// Whether temporal coherence's gain runs in a step of the refine: a tau above 0 at a step of stage
// 2's schedule, as the engine encodes it, so a strength whose window gives every step tau 0 runs
// none.
bool refine_coherent(const GenerateOptions& options) {
    return std::ranges::any_of(options.coherence.stage2.step_taus(stage_schedule(options, 2)),
                               [](double tau) { return tau > 0.0; });
}

const AdainRefineCalibration& refine_calibration(const GenerateOptions& options) {
    if (const SavedCalibration* saved = replayed_calibration(options)) {
        return saved->refine;
    }
    return calibration_of(adain_refiner(options), adain_steps(options));
}

namespace {

// Auto's target for the run of `options`, whose calibration is `refine`, and where it comes from
// as the run log's target_source names it: a number the options give, "given", inherited from a
// saved run or given by the restart; at a restart that replays its saved run's calibration, the
// saved target, "saved", unless the saved run's target was given and the options give none, the
// restart having set it back to auto, which takes the calibrated target of the replayed refine,
// its refiner and steps, "refine"; else the refine's, "refine".
std::pair<double, std::string_view> auto_target(const GenerateOptions& options,
                                                const AdainRefineCalibration& refine) {
    if (options.adain.target) {
        return {*options.adain.target, "given"};
    }
    if (const SavedCalibration* saved = replayed_calibration(options)) {
        if (saved->target_given) {
            return {calibration_of(refine.refiner, refine.steps).target, "refine"};
        }
        return {refine.target, "saved"};
    }
    return {refine.target, "refine"};
}

}  // namespace

std::optional<std::string> why_unmeasured(const GenerateOptions& options) {
    const std::optional<RestartPlan>& restart = options.restart;
    if (!restart || restart->stage != "stage-2" || !restart->source_adain) {
        return "this run is no stage-2 restart of a run that recorded its AdaIN";
    }
    const SavedAdain& saved = *restart->source_adain;
    if (restart->latents_given) {
        return "this restart reads other stage-1 latents than the saved run's";
    }
    if (!saved.start || !saved.final) {
        return "the saved run's log holds no gauge readings of its start and final";
    }
    // The same refine on the same files: what the run found for stage 2 compared with the saved
    // run's record, which a restart that has not compared them measures no offset without.
    if (!restart->refine_changes.empty()) {
        return "this restart changes the saved run's stage 2 (" +
               text::join(restart->refine_changes, ", ") + ")";
    }
    if (!restart->noise_changes.empty()) {
        return "this restart draws stage 2's noise otherwise than the saved run (" +
               text::join(restart->noise_changes, ", ") + ")";
    }
    if (const auto change = applied_adapter_change(*restart)) {
        return change;
    }
    if (!restart->stage2_file_changes) {
        return "this restart has not compared the files its stage 2 runs on with the saved run's";
    }
    if (!restart->stage2_file_changes->empty()) {
        return "this restart's stage 2 runs on files other than the saved run's (" +
               text::join(*restart->stage2_file_changes, ", ") + ")";
    }
    // The saved inputs it reads, as its restart block finds them against the saved run's record.
    if (!restart->station_changes) {
        return "this restart has not compared the saved inputs it reads with the saved run's "
               "record";
    }
    if (!restart->station_changes->empty()) {
        return "this restart reads saved inputs other than the saved run wrote (" +
               text::join(*restart->station_changes, ", ") + ")";
    }
    // A run log from before the record took the steps the schedule runs holds the recipe's
    // nominal steps, which another schedule's do not match.
    if (saved.refiner != adain_refiner(options) || saved.steps != adain_steps(options) ||
        !same_level(saved.refine_start, refine_start(options)) ||
        saved.strength != refine_strength(options)) {
        return std::format(
            "the saved run refined with {} from {} at strength {}, and this restart with {} from "
            "{} at strength {}",
            refine_words(saved.refiner, saved.steps), shortest(saved.refine_start),
            shortest(saved.strength), refine_words(adain_refiner(options), adain_steps(options)),
            shortest(refine_start(options)), shortest(refine_strength(options)));
    }
    return std::nullopt;
}

std::optional<double> measured_offset(const GenerateOptions& options,
                                      const AdainRefineCalibration& refine) {
    if (why_unmeasured(options)) {
        return std::nullopt;
    }
    const SavedAdain& saved = *options.restart->source_adain;
    kinomtl::ltx2::AdainCalibration calibration;
    calibration.slope = refine.slope;
    calibration.region_share = refine.region_share;
    return kinomtl::ltx2::measured_adain_offset(calibration, *saved.start, *saved.final,
                                                saved.region);
}

AdainOffset adain_offset(const GenerateOptions& options, const AdainRefineCalibration& refine) {
    if (options.adain.offset_measured) {
        if (const std::optional<double> measured = measured_offset(options, refine)) {
            return {*measured, "measured"};
        }
    }
    // The saved run's own: the same refiner and step count, and the same adapter selections and
    // timing, including a restart that replays its entire calibration.
    if (const std::optional<RestartPlan>& restart = options.restart;
        restart && restart->stage == "stage-2" && restart->stage2_start.empty() &&
        restart->source_adain && same_refine_adapters(*restart) &&
        (replayed_calibration(options) != nullptr ||
         (restart->source_adain->refiner == adain_refiner(options) &&
          restart->source_adain->steps == adain_steps(options)))) {
        return {restart->source_adain->offset, "saved"};
    }
    return {refine.offset, "refine"};
}

namespace {

// What every calibrated number of `refine` shares out of calibration on a run of `generation`:
// another generation, and the diffusion decoder.
std::vector<std::string> shared_reasons(const GenerateOptions& options,
                                        const AdainRefineCalibration& refine,
                                        kinomtl::ltx2::ModelGeneration generation) {
    std::vector<std::string> out;
    if (generation != refine.generation) {
        out.push_back(std::format("this run is LTX-{}, and {}'s numbers are LTX-{} runs'",
                                  kinomtl::ltx2::generation_name(generation), refine_name(refine),
                                  kinomtl::ltx2::generation_name(refine.generation)));
    }
    if (options.model.video_decoder == kinomtl::ltx2::VideoDecoderKind::diffusion) {
        out.push_back(
            "the diffusion decoder decodes this run, and the levels are the conv decoder's, whose "
            "grid the diffusion decoder does not draw");
    }
    return out;
}

// Why the guard's warning level for `refine` is provisional on the run: borrowed from another
// refine, untested levels, region levels raising it by a provisional share, and the shared
// reasons; empty when it is measured.
std::vector<std::string> guard_reasons(const GenerateOptions& options,
                                       const AdainRefineCalibration& refine,
                                       kinomtl::ltx2::ModelGeneration generation) {
    std::vector<std::string> out;
    if (!refine.warning_level) {
        return out;
    }
    std::vector<std::string> borrowed = borrowed_reasons(options, refine);
    out.insert(out.end(), borrowed.begin(), borrowed.end());
    if (!refine.levels_measured) {
        out.push_back(std::format("its level for {}, {}, is untested", refine_name(refine),
                                  shortest(*refine.warning_level)));
    }
    if (options.adain.region > 0.0 && !refine.region_measured) {
        out.push_back(std::format("the region levels raise it by {} per unit of strength",
                                  shortest(refine.region_share)));
    }
    std::vector<std::string> shared = shared_reasons(options, refine, generation);
    out.insert(out.end(), shared.begin(), shared.end());
    return out;
}

}  // namespace

AdainRequest adain_request(const GenerateOptions& options,
                           kinomtl::ltx2::ModelGeneration generation) {
    const AdainOptions& o = options.adain;
    const AdainCalibrationData& data = adain_calibration();
    const AdainRefineCalibration& refine = refine_calibration(options);
    // Auto's floor and cap: the saved run's at a restart that replays its calibration.
    const SavedCalibration* saved = replayed_calibration(options);
    AdainRequest request;
    request.automatic = o.automatic;
    request.factor = o.automatic || o.anchored ? 0.0 : o.factor;
    if (o.anchored) {
        request.anchored = kinomtl::ltx2::AdainAnchored{.detail = o.detail,
                                                        .background = o.background,
                                                        .background_factor = o.background_factor,
                                                        .fallback = o.fallback,
                                                        .texture = data.texture};
    }
    request.spread = o.spread;
    request.region = o.region;
    request.region_window = o.region_window;
    request.guard = o.guard;
    request.gauge = data.gauge;
    request.calibration = {
        .target = auto_target(options, refine).first,
        .slope = refine.slope,
        .offset = adain_offset(options, refine).value,
        .floor = saved != nullptr ? saved->floor : data.floor,
        .cap = saved != nullptr ? saved->cap : data.cap,
        .warning_level = refine.warning_level,
        .region_share = refine.region_share,
        .provisional = text::join(guard_reasons(options, refine, generation), "; ")};
    return request;
}

std::vector<std::string> adain_warnings(const GenerateOptions& options,
                                        kinomtl::ltx2::ModelGeneration generation) {
    std::vector<std::string> out;
    if (!upscales_stage2(options)) {
        return out;
    }
    const AdainOptions& o = options.adain;
    const AdainRefineCalibration& refine = refine_calibration(options);
    const std::string name = refine_name(refine);
    const std::string run_name = refine_words(adain_refiner(options), adain_steps(options));
    const AdainOffset offset = adain_offset(options, refine);
    // A restart that replays the saved run's calibration where this build's rules would take
    // other numbers for the refine: both, so that the replay is seen.
    if (replayed_calibration(options) != nullptr) {
        const RefineClass rules = refine_class(options);
        const AdainRefineCalibration& own = calibration_of(rules.refiner, adain_steps(options));
        const auto numbers = [](const AdainRefineCalibration& c) {
            return std::format("target {}, warning level {}, final = {} + {} x start",
                               shortest(c.target),
                               c.warning_level ? shortest(*c.warning_level) : "none",
                               shortest(c.offset), shortest(c.slope));
        };
        if (own.refiner != refine.refiner || own.steps != refine.steps ||
            own.target != refine.target || own.warning_level != refine.warning_level ||
            own.slope != refine.slope || own.offset != refine.offset ||
            own.region_share != refine.region_share || rules.partial || !rules.uncovered.empty()) {
            out.push_back(std::format(
                "AdaIN replays the saved run's calibration for {} ({}), as this restart refines "
                "as the saved run did; this build's rules would take {}'s ({}){}",
                name, numbers(refine), refine_name(own), numbers(own),
                rules.partial || !rules.uncovered.empty() ? ", borrowed" : ""));
        }
    }
    // A restart that asks for the measured offset and cannot have it: why, and what auto takes,
    // for auto's factor, which anchored reads too.
    if ((o.automatic || o.anchored) && o.offset_measured) {
        if (const std::optional<std::string> why = why_unmeasured(options)) {
            out.push_back(
                "AdaIN measures no offset from the saved run's final (--adain-offset "
                "measured): " +
                *why + ", so auto " +
                (offset.source == "saved" ? "replays the saved run's offset"
                                          : "takes this refine's calibrated offset"));
        }
    }
    // Out of auto's calibration: what auto's factor, which anchored's fallback and an auto
    // background read too, rests on; for anchored, with what its forecast's warning level rests on.
    if (o.automatic || o.anchored) {
        // Whether auto's factor restyles anything: auto's own, and anchored's where its fallback
        // or an auto background takes it. With --adain-fallback off and another background, the
        // calibration reaches only the forecast anchored reports, which then decides nothing.
        const bool auto_factor = o.automatic || o.fallback == AdainFallback::automatic ||
                                 o.background == AdainBackground::automatic;
        std::vector<std::string> reasons;
        std::vector<std::string> borrowed = borrowed_reasons(options, refine);
        reasons.insert(reasons.end(), borrowed.begin(), borrowed.end());
        if (!refine.prediction_measured) {
            reasons.push_back(std::format(
                "its prediction for {}, final = {} + {} x start, is unmeasured, borrowed", name,
                shortest(refine.offset), shortest(refine.slope)));
        }
        if (!refine.levels_measured && !o.target && auto_factor) {
            reasons.push_back(
                std::format("its target for {}, {}, is untested", name, shortest(refine.target)));
        }
        const double start = refine_start(options);
        if (!same_level(start, *ladder_level("high"))) {
            reasons.push_back(std::format(
                "the refine starts at {}, and the calibration is from high, 0.909375: a lower "
                "start passes more of the start latent into the final, so auto may overshoot",
                shortest(start)));
        }
        // A stage-2 restart of another refine uses its calibrated offset. A restart asking to
        // measure the offset has its own warning.
        if (const std::optional<RestartPlan>& restart = options.restart;
            !o.offset_measured && restart && restart->stage == "stage-2" && restart->source_adain &&
            offset.source == "refine") {
            if (const auto change = applied_adapter_change(*restart)) {
                reasons.push_back(*change + ", so auto takes this refine's calibrated offset");
            } else if (restart->source_adain->refiner == adain_refiner(options) &&
                       restart->source_adain->steps == adain_steps(options)) {
                reasons.push_back(
                    "this restart changes the saved run's refine adapter profile, "
                    "so auto takes this refine's calibrated offset");
            } else {
                reasons.push_back(std::format(
                    "the saved run refined with {}, and this restart with {}, so auto takes this "
                    "refine's calibrated offset, not the saved run's",
                    refine_words(restart->source_adain->refiner, restart->source_adain->steps),
                    run_name));
            }
        }
        const std::vector<std::string> shared = shared_reasons(options, refine, generation);
        reasons.insert(reasons.end(), shared.begin(), shared.end());
        // Temporal coherence's gain in a refine step moves the final's reading, which the
        // prediction was calibrated without; a draft's gain is in the stage-1 latent, which the
        // gauge reads as it is.
        if (refine_coherent(options)) {
            reasons.push_back(
                "temporal coherence runs, and the gauge was calibrated without its gain, which "
                "moves the reading a little");
        }
        if (o.anchored) {
            for (std::string& reason : guard_reasons(options, refine, generation)) {
                if (!std::ranges::contains(reasons, reason)) {
                    reasons.push_back(std::move(reason));
                }
            }
        }
        if (!reasons.empty()) {
            // What is provisional: with --adain-fallback off, the forecast anchored reports
            // decides nothing, and auto's factor counts only for an auto background.
            const std::string_view what =
                o.automatic ? "AdaIN auto runs out of its calibration, so the factor it picks is "
                              "provisional: "
                : o.fallback == AdainFallback::automatic
                    ? "AdaIN anchored runs out of its calibration, so auto's factor, which its "
                      "fallback and an auto background take, and the forecast it falls back on "
                      "are provisional: "
                : auto_factor
                    ? "AdaIN anchored runs out of its calibration, so auto's factor, which its "
                      "auto background takes, and the forecast it reports, which decides "
                      "nothing with --adain-fallback off, are provisional: "
                    : "AdaIN anchored runs out of its calibration, so the forecast it reports, "
                      "which decides nothing with --adain-fallback off, is provisional: ";
            out.push_back(std::string(what) + text::join(reasons, "; "));
        }
    }
    // Anchored was tested without region levels, refining with sol25-adapter and sol23 in one
    // step, on their own calibrations.
    if (o.anchored) {
        std::vector<std::string> untested;
        if (o.region > 0.0) {
            untested.push_back(
                std::format("region levels at {} (--adain-region), which its testing left at 0",
                            shortest(o.region)));
        }
        const std::string refiner = adain_refiner(options);
        const bool borrowed = !borrowed_reasons(options, refine).empty();
        if ((refiner != "sol25-adapter" && refiner != "sol23") || adain_steps(options) != 1 ||
            borrowed) {
            untested.push_back(std::format(
                "a refine with {}{}, where its testing refined with sol25-adapter and sol23 in "
                "one step, each on its own calibration",
                run_name, borrowed ? ", its calibration borrowed" : ""));
        }
        if (!untested.empty()) {
            out.push_back("AdaIN anchored runs untested: " + text::join(untested, "; "));
        }
    }
    if (o.guard == AdainGuard::retry) {
        if (!refine.warning_level) {
            out.push_back(std::format(
                "The AdaIN guard knows no warning level for {}: it reads the final and retries "
                "nothing (--adain-guard retry)",
                run_name));
        } else if (const std::vector<std::string> reasons =
                       guard_reasons(options, refine, generation);
                   !reasons.empty()) {
            out.push_back("The AdaIN guard retries at a provisional warning level: " +
                          text::join(reasons, "; "));
        }
    }
    return out;
}

std::string adain_text(const AdainRequest& request) {
    std::string out;
    if (!request.restyles()) {
        out = "off";
    } else {
        if (request.automatic) {
            out = std::format("auto (target {})", shortest(request.calibration.target));
        } else if (const std::optional<kinomtl::ltx2::AdainAnchored>& a = request.anchored) {
            out = std::format(
                "anchored (detail {}, background {}, fallback {}, target {})", shortest(a->detail),
                a->background == AdainBackground::factor
                    ? shortest(a->background_factor)
                    : std::string(kinomtl::ltx2::adain_background_name(a->background)),
                kinomtl::ltx2::adain_fallback_name(a->fallback),
                shortest(request.calibration.target));
        } else {
            out = shortest(request.factor);
        }
        out += ", to the stage-1 latent's statistics";
        if (request.spread) {
            out += ", spread " + shortest(*request.spread);
        }
        if (request.region > 0.0) {
            out += std::format("; region levels {} in {}-token windows", shortest(request.region),
                               request.region_window);
        }
    }
    if (request.guard != AdainGuard::off && request.calibration.warning_level) {
        out += std::format("; guard {} past {}", kinomtl::ltx2::adain_guard_name(request.guard),
                           shortest(*request.calibration.warning_level +
                                    request.calibration.region_share * request.region));
    }
    return out;
}

text::Value adain_record(const GenerateOptions& options, const AdainRequest& request) {
    const AdainOptions& o = options.adain;
    const AdainRefineCalibration& refine = refine_calibration(options);
    const kinomtl::ltx2::AdainCalibration& c = request.calibration;
    // A borrowed refine's numbers are measured for another refine, provisional for this one.
    const bool own = borrowed_reasons(options, refine).empty();
    const auto mark = [own](bool measured) {
        return Value::from_string(measured && own ? "measured" : "provisional");
    };
    Value calibration;
    calibration.set("refiner", Value::from_string(refine.refiner));
    calibration.set("steps", Value::from_integer(adain_steps(options)));
    calibration.set("strength", Value::from_real(refine_strength(options)));
    calibration.set("refine_start", Value::from_real(refine_start(options)));
    calibration.set("generation",
                    Value::from_string(kinomtl::ltx2::generation_name(refine.generation)));
    calibration.set("target", Value::from_real(c.target));
    calibration.set("target_source",
                    Value::from_string(std::string(auto_target(options, refine).second)));
    calibration.set("slope", Value::from_real(c.slope));
    calibration.set("offset", Value::from_real(c.offset));
    calibration.set("offset_source",
                    Value::from_string(std::string(adain_offset(options, refine).source)));
    calibration.set("warning_level",
                    c.warning_level ? Value::from_real(*c.warning_level) : Value::make_null());
    calibration.set("region_share", Value::from_real(c.region_share));
    calibration.set("floor", Value::from_real(c.floor));
    calibration.set("cap", Value::from_real(c.cap));
    calibration.set("levels", mark(refine.levels_measured));
    calibration.set("prediction", mark(refine.prediction_measured));
    calibration.set("region", mark(refine.region_measured));
    Value out;
    out.set("adain", o.automatic  ? Value::from_string("auto")
                     : o.anchored ? Value::from_string("anchored")
                                  : Value::from_real(o.factor));
    out.set("spread", o.spread ? Value::from_real(*o.spread) : Value::from_string("match"));
    out.set("guard", Value::from_string(kinomtl::ltx2::adain_guard_name(o.guard)));
    out.set("region", Value::from_real(o.region));
    out.set("region_window", Value::from_integer(o.region_window));
    out.set("region_saturation", Value::from_string("off"));
    // Anchored's options as they resolve, and the source of its frozen texture estimate.
    if (o.anchored) {
        Value anchored;
        anchored.set("detail", Value::from_real(o.detail));
        anchored.set("background",
                     o.background == AdainBackground::factor
                         ? Value::from_real(o.background_factor)
                         : Value::from_string(kinomtl::ltx2::adain_background_name(o.background)));
        anchored.set("fallback",
                     Value::from_string(kinomtl::ltx2::adain_fallback_name(o.fallback)));
        anchored.set("texture_source", Value::from_string(adain_calibration().anchored_source));
        out.set("anchored", std::move(anchored));
    }
    out.set("calibration", std::move(calibration));
    return out;
}

std::optional<SavedAdain> saved_adain(const text::Value& payload) {
    const auto number = [](const text::Value* table,
                           std::string_view key) -> std::optional<double> {
        const text::Value* value =
            table != nullptr && table->is(VKind::table) ? table->find(key) : nullptr;
        if (value == nullptr || !(value->is(VKind::real) || value->is(VKind::integer))) {
            return std::nullopt;
        }
        return value->as_real();
    };
    const text::Value* record = payload.find("adain");
    const text::Value* calibration =
        record != nullptr && record->is(VKind::table) ? record->find("calibration") : nullptr;
    const text::Value* report = payload.find("report");
    const text::Value* adain =
        report != nullptr && report->is(VKind::table) ? report->find("adain") : nullptr;
    const text::Value* gauge =
        adain != nullptr && adain->is(VKind::table) ? adain->find("gauge") : nullptr;
    const text::Value* refiner = calibration != nullptr && calibration->is(VKind::table)
                                     ? calibration->find("refiner")
                                     : nullptr;
    const std::optional<double> steps = number(calibration, "steps");
    const std::optional<double> strength = number(calibration, "strength");
    const std::optional<double> start_level = number(calibration, "refine_start");
    const std::optional<double> region = number(record, "region");
    const std::optional<double> offset = number(calibration, "offset");
    if (refiner == nullptr || !refiner->is(VKind::string) || !steps || !strength || !start_level ||
        !region || !offset) {
        return std::nullopt;
    }
    SavedAdain saved{.refiner = refiner->as_string(),
                     .steps = static_cast<std::int64_t>(*steps),
                     .strength = *strength,
                     .refine_start = *start_level,
                     .region = *region,
                     .offset = *offset,
                     .start = number(gauge, "start"),
                     .final = number(gauge, "final")};
    // The calibration whole, for a record that holds each of its numbers and marks: a warning
    // level may be null, a refine that has none.
    const auto text_at = [&](std::string_view key) -> std::optional<std::string> {
        const text::Value* value = calibration->find(key);
        return value != nullptr && value->is(VKind::string) ? std::optional(value->as_string())
                                                            : std::nullopt;
    };
    const auto mark = [&](std::string_view key) -> std::optional<bool> {
        const std::optional<std::string> text = text_at(key);
        return text == "measured"      ? std::optional(true)
               : text == "provisional" ? std::optional(false)
                                       : std::nullopt;
    };
    const std::optional<std::string> generation = text_at("generation");
    const std::optional<double> target = number(calibration, "target");
    const std::optional<double> slope = number(calibration, "slope");
    const std::optional<double> share = number(calibration, "region_share");
    const std::optional<double> floor = number(calibration, "floor");
    const std::optional<double> cap = number(calibration, "cap");
    const text::Value* level = calibration->find("warning_level");
    const std::optional<bool> levels = mark("levels");
    const std::optional<bool> prediction = mark("prediction");
    const std::optional<bool> region_mark = mark("region");
    if ((generation == "2.3" || generation == "2.5") && target && slope && share && floor && cap &&
        level != nullptr &&
        (level->is(VKind::null) || level->is(VKind::real) || level->is(VKind::integer)) && levels &&
        prediction && region_mark) {
        saved.calibration = SavedCalibration{
            .refine = {.refiner = saved.refiner,
                       .steps = saved.steps,
                       .generation = generation == "2.3" ? kinomtl::ltx2::ModelGeneration::ltx23
                                                         : kinomtl::ltx2::ModelGeneration::ltx25,
                       .target = *target,
                       .warning_level =
                           level->is(VKind::null) ? std::nullopt : std::optional(level->as_real()),
                       .levels_measured = *levels,
                       .slope = *slope,
                       .offset = saved.offset,
                       .prediction_measured = *prediction,
                       .region_share = *share,
                       .region_measured = *region_mark,
                       .basis = "the saved run's record"},
            .target_given = text_at("target_source") == "given",
            .floor = *floor,
            .cap = *cap};
    }
    return saved;
}

}  // namespace kinomtl::config::ltx2
