#include "config/ltx2/coherence.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "config/generate_config.hpp"
#include "config/ltx2/binding.hpp"
#include "config/ltx2/draft.hpp"
#include "config/ltx2/duration.hpp"
#include "config/ltx2/noise_levels.hpp"
#include "config/ltx2/refiner.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/ltx2/sigma_window.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::config::ltx2 {

namespace {

using kinomtl::ltx2::CoherenceConditions;
using kinomtl::ltx2::CoherenceRequest;
using kinomtl::ltx2::SigmaBand;
using text::Value;

// Each stage's options: its strength and its window.
struct StageOptions {
    std::string_view strength;
    std::string_view window;
    std::string_view name;  // as messages name the stage's steps
};
constexpr std::array<StageOptions, 2> kStages = {
    {{"draft_coherence"_option, "draft_coherence_sigma_window"_option, "draft"},
     {"refiner_coherence"_option, "refiner_coherence_sigma_window"_option, "refine"}}};

// A number `values` give `path`, unset for anything else.
std::optional<double> number_at(const text::Value& values, std::string_view path) {
    const text::Value* value = given(values, path);
    if (value != nullptr && (value->is(VKind::real) || value->is(VKind::integer))) {
        return value->as_real();
    }
    return std::nullopt;
}

// The bands of the window `values` give `path`; none unless given. Throws ConfigError naming it.
std::vector<SigmaBand> window_of(const text::Value& values, std::string_view path) {
    const text::Value* window = given(values, path);
    if (window == nullptr || !window->is(VKind::string)) {
        return {};
    }
    try {
        return kinomtl::ltx2::parse_sigma_window(window->as_string(),
                                                 kinomtl::ltx2::BandValue::tau);
    } catch (const ConfigError&) {
        throw;
    } catch (const Error& error) {
        throw ConfigError(std::string(path) + ": " + error.what());
    }
}

// Stage `stage`'s schedule as `values` give it, at FP32: the draft's or the refine's, else the
// distilled one.
std::vector<float> schedule_of(const std::vector<double>& schedule, int stage) {
    std::vector<float> levels;
    for (const double level : schedule) {
        levels.push_back(static_cast<float>(level));
    }
    if (levels.empty()) {
        const std::span<const float> distilled =
            stage == 1 ? std::span<const float>(kinomtl::ltx2::kStage1Sigmas)
                       : std::span<const float>(kinomtl::ltx2::kStage2Sigmas);
        levels.assign(distilled.begin(), distilled.end());
    }
    return levels;
}

std::string shortest(double value) { return text::shortest(value); }

// The window's frames as the record writes it: an integer, or "all".
Value frames_value(std::int64_t frames) {
    return frames == 0 ? Value::from_string("all") : Value::from_integer(frames);
}

// Each stage's tau at each step of its schedule as `values` give them; none for a window the band
// grammar refuses.
std::optional<std::array<std::vector<double>, 2>> step_taus_of(const text::Value& values) {
    try {
        const CoherenceRequest request = coherence_request(values);
        return std::array{request.stage1.step_taus(schedule_of(stage1_sigmas(values), 1)),
                          request.stage2.step_taus(schedule_of(stage2_sigmas(values), 2))};
    } catch (const Error&) {
        return std::nullopt;
    }
}

bool gains(const std::vector<double>& taus) {
    return std::ranges::any_of(taus, [](double tau) { return tau > 0.0; });
}

}  // namespace

CoherenceRequest coherence_request(const text::Value& values) {
    CoherenceRequest request;
    request.stage1.strength = number_at(values, kStages[0].strength).value_or(0.0);
    request.stage1.sigma_window = window_of(values, kStages[0].window);
    request.stage2.strength = number_at(values, kStages[1].strength).value_or(0.0);
    request.stage2.sigma_window = window_of(values, kStages[1].window);
    if (const text::Value* frames = given(values, "coherence_frames"_option)) {
        request.frames =
            frames->is(VKind::integer) ? static_cast<std::int64_t>(frames->as_integer()) : 0;
    }
    if (const text::Value* conditions = given(values, "coherence_conditions"_option);
        conditions != nullptr && conditions->is(VKind::string)) {
        request.conditions = kinomtl::ltx2::parse_coherence_conditions(conditions->as_string())
                                 .value_or(CoherenceConditions::scale);
    }
    return request;
}

std::string_view asking_coherence_option(const text::Value& values) {
    for (const std::string_view option : kCoherenceOptions) {
        const text::Value* value = given(values, option);
        const bool strength = option == kStages[0].strength || option == kStages[1].strength;
        if (value != nullptr &&
            (!strength || !(value->is(VKind::real) || value->is(VKind::integer)) ||
             value->as_real() > 0.0)) {
            return option;
        }
    }
    return {};
}

void check_coherence(const text::Value& values) {
    const CoherenceRequest request = coherence_request(values);
    const std::array<double, 2> strengths = {request.stage1.strength, request.stage2.strength};
    const bool on = strengths[0] > 0.0 || strengths[1] > 0.0;
    // A frozen video, or an audio restart's, is held as it is.
    if (const std::string_view option = asking_coherence_option(values); !option.empty()) {
        const text::Value* from = given(values, "restart_from"_option);
        const bool audio_restart =
            from != nullptr && from->is(VKind::string) && from->as_string() == "audio";
        if (given(values, "frozen_video"_option) != nullptr || audio_restart) {
            throw ConfigError(std::string(option) + " steadies the video a run generates, and " +
                              (audio_restart ? std::string("an audio restart")
                                             : std::string("a run of frozen_video")) +
                              " holds its video as it is: leave " + std::string(option) + " out");
        }
    }
    // A window picks the steps its stage's strength runs at, which 0 leaves out.
    for (std::size_t s = 0; s < 2; ++s) {
        const StageOptions& stage = kStages[s];
        if (given(values, stage.window) != nullptr && strengths[s] <= 0.0) {
            throw ConfigError(
                std::string(stage.window) + " picks the " + std::string(stage.name) + " steps " +
                std::string(stage.strength) + " applies at, and " + std::string(stage.strength) +
                " is 0, which leaves the stage out: give " + std::string(stage.strength) +
                " above 0, or leave " + std::string(stage.window) + " out");
        }
    }
    // The window and the conditions shape coherence, which both strengths at 0 leave out.
    if (!on) {
        for (const std::string_view option :
             {"coherence_frames"_option, "coherence_conditions"_option}) {
            if (given(values, option) != nullptr) {
                throw ConfigError(std::string(option) +
                                  " shapes temporal coherence, and draft_coherence and "
                                  "refiner_coherence are 0, which leave it out: give either "
                                  "above 0, or leave " +
                                  std::string(option) + " out");
            }
        }
    }
    // One stage runs stage 1 alone, which the draft's options take; it has no refine. A refine
    // strength of 0 asks for nothing, as above.
    if (resolved_stages(values) == 1) {
        for (const std::string_view option :
             {"refiner_coherence"_option, "refiner_coherence_sigma_window"_option}) {
            if (option == kStages[1].strength ? strengths[1] > 0.0
                                              : given(values, option) != nullptr) {
                throw ConfigError(std::string(option) +
                                  " takes the refine's steps, and stages 1 runs no refine: "
                                  "leave " +
                                  std::string(option) +
                                  " out, or give draft_coherence for the one stage");
            }
        }
    }
    if (!on) {
        return;
    }
    // A clip of one latent frame has no other frame to attend to.
    if (const std::optional<std::int64_t> frames = resolved_frames(values); frames == 1) {
        throw ConfigError(
            "temporal coherence measures attention between latent frames, and frames 1 is one: "
            "give frames of 9 or more, or leave draft_coherence and refiner_coherence at 0");
    }
    // A window must take a step of its stage's schedule.
    const std::array<std::vector<float>, 2> schedules = {schedule_of(stage1_sigmas(values), 1),
                                                         schedule_of(stage2_sigmas(values), 2)};
    for (std::size_t s = 0; s < 2; ++s) {
        const std::vector<SigmaBand>& window =
            s == 0 ? request.stage1.sigma_window : request.stage2.sigma_window;
        if (strengths[s] > 0.0 && !window.empty() &&
            !kinomtl::ltx2::holds_a_step(window, schedules[s])) {
            throw ConfigError(std::string(kStages[s].window) + " " +
                              kinomtl::ltx2::sigma_window_text(window) + " holds no level a " +
                              std::string(kStages[s].name) + " step starts from (" +
                              kinomtl::ltx2::step_levels_text(schedules[s]) +
                              "), so it applies nowhere; its bands fit other schedules");
        }
    }
    // Each step's tau as the GPU takes it, in FP32 with the window's frames, named by the option
    // that gives it: the strength, or a band's tau.
    for (std::size_t s = 0; s < 2; ++s) {
        const std::vector<double> taus =
            request.stage(static_cast<int>(s) + 1).step_taus(schedules[s]);
        for (std::size_t step = 0; step < taus.size(); ++step) {
            if (taus[step] > 0.0 &&
                !kinomtl::ltx2::coherence_tau_fits(taus[step], request.frames)) {
                const std::string_view option =
                    taus[step] == strengths[s] ? kStages[s].strength : kStages[s].window;
                throw ConfigError(std::string(option) + " gives " + std::string(kStages[s].name) +
                                  " step " + std::to_string(step + 1) + " a tau of " +
                                  shortest(taus[step]) +
                                  ", past the range of FP32, which the GPU computes the gain in: "
                                  "give a smaller tau");
            }
        }
    }
}

void coherence_window_spelling(text::Value& layer) {
    for (const StageOptions& stage : kStages) {
        text::Value* window = layer.find(stage.window);
        if (window == nullptr || !window->is(VKind::string)) {
            continue;
        }
        try {
            *window = Value::from_string(
                kinomtl::ltx2::sigma_window_text(kinomtl::ltx2::parse_sigma_window(
                    window->as_string(), kinomtl::ltx2::BandValue::tau)));
        } catch (const Error&) {
            // Refused once the layers are merged (check_coherence), as given.
        }
    }
}

void coherence_selection(text::Value& layer, const text::Value* below) {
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
    // Whether this layer gives `path` a strength of 0; and a stage's strength as this layer
    // leaves it, its own, else the layers' below, else 0.
    const auto zero_here = [&](std::string_view path) {
        const text::Value* own = value_at(layer, path);
        return own != nullptr && (own->is(VKind::real) || own->is(VKind::integer)) &&
               own->as_real() <= 0.0;
    };
    const auto strength = [&](std::string_view path) {
        if (const text::Value* own = value_at(layer, path); own != nullptr) {
            return own->is(VKind::real) || own->is(VKind::integer) ? own->as_real() : 0.0;
        }
        return below != nullptr ? number_at(*below, path).value_or(0.0) : 0.0;
    };
    bool zeroed = false;
    for (const StageOptions& stage : kStages) {
        if (zero_here(stage.strength)) {
            clear({stage.window});
            zeroed = true;
        }
    }
    if (zeroed && strength(kStages[0].strength) <= 0.0 && strength(kStages[1].strength) <= 0.0) {
        clear({"coherence_frames"_option, "coherence_conditions"_option});
    }
}

std::optional<text::Value> coherence_stage_value(const text::Value& values, std::string_view path,
                                                 std::string_view stage) {
    const bool frames = path == "coherence_frames"_option;
    const bool conditions = path == "coherence_conditions"_option;
    const std::size_t windowed = path == kStages[0].window ? 1 : path == kStages[1].window ? 2 : 0;
    if (!frames && !conditions && windowed == 0) {
        return std::nullopt;
    }
    // A stage takes the gain where a step's tau is above 0; a window that gives every step 0 is a
    // stage without it, as a strength of 0 is.
    std::array<bool, 2> on = {number_at(values, kStages[0].strength).value_or(0.0) > 0.0,
                              number_at(values, kStages[1].strength).value_or(0.0) > 0.0};
    if (const auto taus = step_taus_of(values)) {
        on = {gains((*taus)[0]), gains((*taus)[1])};
    }
    if (windowed != 0) {
        if (!on[windowed - 1]) {
            return text::Value::make_null();
        }
        // By its bands' values, whichever order a band's ends are written in, or as written where
        // the grammar refuses it, as it ran.
        const text::Value* window = given(values, path);
        if (window == nullptr || !window->is(VKind::string)) {
            return text::Value::make_null();
        }
        try {
            return sigma_window_value(kinomtl::ltx2::parse_sigma_window(
                window->as_string(), kinomtl::ltx2::BandValue::tau));
        } catch (const Error&) {
            return *window;
        }
    }
    const CoherenceRequest request = [&] {
        CoherenceRequest resolved;
        if (const text::Value* given_frames = given(values, "coherence_frames"_option)) {
            resolved.frames = given_frames->is(VKind::integer)
                                  ? static_cast<std::int64_t>(given_frames->as_integer())
                                  : 0;
        }
        if (const text::Value* given_conditions = given(values, "coherence_conditions"_option);
            given_conditions != nullptr && given_conditions->is(VKind::string)) {
            resolved.conditions =
                kinomtl::ltx2::parse_coherence_conditions(given_conditions->as_string())
                    .value_or(CoherenceConditions::scale);
        }
        return resolved;
    }();
    const Value resolved =
        frames ? frames_value(request.frames)
               : Value::from_string(kinomtl::ltx2::coherence_conditions_name(request.conditions));
    if (stage == "stage-2") {
        return on[0] ? resolved : text::Value::make_null();
    }
    return text::Value::make_array(
        {on[0] ? resolved : text::Value::make_null(), on[1] ? resolved : text::Value::make_null()});
}

std::optional<text::Value> coherence_effect(const text::Value& values, std::string_view path) {
    const std::size_t stage = path == kStages[0].strength || path == kStages[0].window   ? 0
                              : path == kStages[1].strength || path == kStages[1].window ? 1
                                                                                         : 2;
    const auto taus = stage < 2 ? step_taus_of(values) : std::nullopt;
    if (!taus) {
        return std::nullopt;
    }
    const std::vector<double>& own = (*taus)[stage];
    if (!gains(own)) {
        return text::Value::make_null();
    }
    Value out = Value::make_array();
    for (const double tau : own) {
        out.items().push_back(Value::from_real(tau));
    }
    return out;
}

std::vector<float> stage_schedule(const GenerateOptions& options, int stage) {
    return schedule_of(stage == 1 ? options.stage1_sigmas : options.stage2_sigmas, stage);
}

std::string coherence_stage_text(const CoherenceRequest& request, int stage,
                                 std::span<const float> sigmas) {
    const kinomtl::ltx2::StageCoherence& own = request.stage(stage);
    const std::vector<double> taus = own.step_taus(sigmas);
    std::vector<std::size_t> on;
    for (std::size_t step = 0; step < taus.size(); ++step) {
        if (taus[step] > 0.0) {
            on.push_back(step);
        }
    }
    if (on.empty()) {
        return "off";
    }
    const bool one_tau =
        std::ranges::all_of(on, [&](std::size_t step) { return taus[step] == taus[on.front()]; });
    const bool contiguous = on.back() - on.front() + 1 == on.size();
    std::string out;
    if (one_tau && on.size() == taus.size()) {
        out = std::format("tau {} on every step of {}", shortest(taus[on.front()]), taus.size());
    } else if (one_tau && contiguous) {
        out = on.size() == 1
                  ? std::format("tau {} on step {} of {}", shortest(taus[on.front()]),
                                on.front() + 1, taus.size())
                  : std::format("tau {} on steps {} to {} of {}", shortest(taus[on.front()]),
                                on.front() + 1, on.back() + 1, taus.size());
    } else {
        std::vector<std::string> spelled;
        for (const double tau : taus) {
            spelled.push_back(shortest(tau));
        }
        out = "tau by step " + text::join(spelled, ", ");
    }
    if (!own.sigma_window.empty()) {
        out += " (sigma window " + kinomtl::ltx2::sigma_window_text(own.sigma_window) + ")";
    }
    out += request.frames == 0 ? ", the whole clip"
                               : std::format(", {}-frame windows", request.frames);
    out += request.conditions == CoherenceConditions::keep ? ", conditions kept"
                                                           : ", conditions scaled";
    return out;
}

text::Value coherence_record(const GenerateOptions& options) {
    const CoherenceRequest& request = options.coherence;
    // Whether the run denoises stage `stage`: stage 1 but at a stage-2 or decode restart, stage 2
    // when it runs (stage2_runs).
    const auto denoised = [&](int stage) {
        if (stage == 2) {
            return stage2_runs(options);
        }
        return !(options.restart &&
                 (options.restart->stage == "stage-2" || options.restart->stage == "decode"));
    };
    Value out;
    for (const int stage : {1, 2}) {
        const kinomtl::ltx2::StageCoherence& own = request.stage(stage);
        Value record;
        record.set("strength", Value::from_real(own.strength));
        record.set("sigma_window",
                   own.sigma_window.empty()
                       ? Value::make_null()
                       : Value::from_string(kinomtl::ltx2::sigma_window_text(own.sigma_window)));
        if (denoised(stage)) {
            Value taus = Value::make_array();
            for (const double tau : own.step_taus(stage_schedule(options, stage))) {
                taus.items().push_back(Value::from_real(tau));
            }
            record.set("taus", std::move(taus));
        }
        out.set(stage == 1 ? "draft" : "refine", std::move(record));
    }
    out.set("frames", frames_value(request.frames));
    out.set("conditions",
            Value::from_string(kinomtl::ltx2::coherence_conditions_name(request.conditions)));
    return out;
}

}  // namespace kinomtl::config::ltx2
