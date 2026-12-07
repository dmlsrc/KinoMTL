#include "config/ltx2/draft.hpp"

#include <algorithm>
#include <optional>
#include <string>

#include "config/generate_config.hpp"
#include "config/ltx2/binding.hpp"
#include "config/ltx2/field_rules.hpp"
#include "config/ltx2/refiner.hpp"
#include "config/ltx2/stage_adapters.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::config::ltx2 {

std::int64_t draft_steps(const text::Value& values) {
    const text::Value* steps = given(values, "draft_steps"_option);
    return steps != nullptr && steps->is(VKind::integer)
               ? static_cast<std::int64_t>(steps->as_integer())
               : 8;
}

std::vector<double> stage1_sigmas(const text::Value& values) {
    if (const text::Value* sigmas = given(values, "stage1_sigmas"_option);
        sigmas != nullptr && sigmas->is(VKind::array) && !sigmas->items().empty()) {
        std::vector<double> out;
        for (const text::Value& level : sigmas->items()) {
            out.push_back(level.as_real());
        }
        return out;
    }
    switch (draft_steps(values)) {
        case 4:
            return {kFourStepStage1Sigmas.begin(), kFourStepStage1Sigmas.end()};
        case 2:
            return {kTwoStepStage1Sigmas.begin(), kTwoStepStage1Sigmas.end()};
        default:
            return {};
    }
}

std::vector<double> stage1_step_levels(const text::Value& values) {
    std::vector<double> levels = stage1_sigmas(values);
    if (levels.empty()) {
        levels.assign(std::begin(kinomtl::ltx2::kStage1Sigmas),
                      std::end(kinomtl::ltx2::kStage1Sigmas));
    }
    levels.pop_back();
    return levels;
}

const KnownAdapter* draft_adapter_of(const text::Value& values) {
    const text::Value* draft = given(values, "draft"_option);
    return draft != nullptr && draft->is(VKind::string) ? known_draft_adapter(draft->as_string())
                                                        : nullptr;
}

bool two_step_adapter_drafts(const text::Value& values) {
    return !text_to_audio(values) && stage_selects_adapter(values, 1, kTwoStepAdapter);
}

namespace {

void check_adapter_file(const text::Value& values, std::string_view option,
                        const KnownAdapter& adapter, std::string_view named) {
    const text::Value* file = given(values, option);
    if (file == nullptr || !file->is(VKind::string)) {
        return;
    }
    const std::string& value = file->as_string();
    if (value == "auto" || value.find('/') != std::string::npos ||
        value.find('.') != std::string::npos) {
        return;  // auto, or a path
    }
    std::vector<std::string> labels;
    for (const AdapterSize& size : adapter.sizes) {
        if (!size.label.empty()) {
            labels.push_back(size.label);
        }
    }
    if (std::ranges::contains(labels, value)) {
        return;
    }
    throw ConfigError(std::string(option) + " " + value + " is not a file of " +
                      std::string(named) +
                      (labels.empty() ? ", which comes in one size: give auto or a file's path"
                                      : ", whose sizes are " + text::either(labels) +
                                            ": give auto, one of them, or a file's path") +
                      " (a path holds a / or a .)");
}

}  // namespace

void check_stage_adapter_controls(const text::Value& values, int stage,
                                  const StageAdapterChoice& choice) {
    const bool draft = stage == 1;
    const std::string_view timing = stage_adapter_timing_option(values, stage);
    const std::string_view selector = draft ? "draft_adapter"_option : "refiner_adapter"_option;
    const std::string_view recipe = draft ? "draft" : "refiner";
    if (given(values, selector) != nullptr && choice.source != StageAdapterSource::direct) {
        if (choice.adapter == nullptr) {
            throw ConfigError(std::string(selector) + " takes a known adapter keyword such as " +
                              "sol25 on a distilled " + std::string(recipe) +
                              ". Select an adapter-backed recipe to choose a file");
        }
        const std::string& name = choice.source != StageAdapterSource::recipe
                                      ? choice.adapter->keyword
                                      : (draft ? choice.adapter->draft : choice.adapter->refiner);
        check_adapter_file(values, selector, *choice.adapter, std::string(recipe) + " " + name);
    }
    if (choice.adapter != nullptr) {
        return;
    }
    const auto require_target = [&](std::string_view option, std::string_view member) {
        if (given(values, option) == nullptr) {
            return;
        }
        if (choice.source == StageAdapterSource::records) {
            throw ConfigError(std::string(option) + " needs a stage adapter. Set " +
                              std::string(member) + " on the explicit adapters record");
        }
        throw ConfigError(std::string(option) + " needs a stage adapter. Select one with " +
                          std::string(selector) + " or an adapter-backed recipe");
    };
    if (draft) {
        require_target("draft_strength"_option, "stage1_strength");
        if (!timing.empty()) {
            require_target(timing, timing == "draft_adapter_step_strengths"_option
                                       ? "stage1_steps"
                                       : "stage1_sigma_window");
        }
    } else {
        require_target("refiner_strength"_option, "stage2_strength");
        if (!timing.empty()) {
            require_target(timing, timing == "refiner_adapter_step_strengths"_option
                                       ? "stage2_steps"
                                       : "stage2_sigma_window");
        }
    }
}

std::optional<NoiseLevel> draft_adapter_noise(const text::Value& values) {
    const std::string_view timing = stage_adapter_timing_option(values, 1);
    if (timing == "draft_noise"_option) {
        return noise_level(*given(values, timing));
    }
    if (timing.empty() && draft_adapter_of(values) != nullptr) {
        return NoiseLevel{*ladder_level("high"), "high"};
    }
    return std::nullopt;
}

double draft_strength(const text::Value& values) {
    const text::Value* strength = given(values, "draft_strength"_option);
    return strength != nullptr ? strength->as_real() : 1.0;
}

void check_draft(const text::Value& values) {
    const StageAdapterChoice choice = stage_adapter_choice(values, 1);
    check_stage_adapter_controls(values, 1, choice);
    const std::optional<NoiseLevel> noise = draft_adapter_noise(values);
    if (choice.adapter == nullptr || !noise || draft_strength(values) == 0.0) {
        return;
    }
    // The draft's adapter joins the steps that start at its noise level or below, compared at
    // FP32 as the steps run, and must join one.
    const std::vector<double> starts = stage1_step_levels(values);
    const bool holds = std::ranges::any_of(starts, [&](double start) {
        return static_cast<float>(start) <= static_cast<float>(noise->level);
    });
    if (!holds) {
        std::vector<std::string> spelled;
        for (const double start : starts) {
            spelled.push_back(text::shortest(start));
        }
        const std::string& named = choice.source == StageAdapterSource::recipe
                                       ? choice.adapter->draft
                                       : choice.adapter->keyword;
        throw ConfigError("draft_noise " + noise_level_text(*noise) + " brings " + named +
                          " into no draft step: the " + std::to_string(starts.size()) +
                          " steps start at " + text::join(spelled, ", ") +
                          "; give a level of at least " + spelled.back() + ", or 1 for every step");
    }
}

void draft_and_refiner_selection(text::Value& layer, const text::Value* below) {
    const auto clear = [&](std::string_view path) {
        if (value_at(layer, path) == nullptr &&
            (below == nullptr || given(*below, path) != nullptr)) {
            set_at(layer, path, text::Value::make_null());
        }
    };

    if (const text::Value* recipe = given(layer, "refiner"_option)) {
        const std::string refiner = recipe->as_string();
        // The refine's starting sigma follows the recipe. The equivalent one-step LV and
        // distilled spellings can share it.
        if (below == nullptr ||
            compared_refiner(refiner) != compared_refiner(refiner_value(*below))) {
            clear("refiner_noise"_option);
        }
        // Both SoL adapter schedules accept explicit counts. The full SoL and LV recipes can
        // inherit a compatible count, including auto, and default back to one from a lower 3.
        if (below == nullptr ||
            ((refiner != "distilled" && refiner != "sol25-adapter") && refine_steps(*below) == 3)) {
            clear("refiner_steps"_option);
        }
    }

    struct StageFields {
        int stage;
        std::string_view recipe, selector, strength, steps;
    };
    constexpr StageFields stages[] = {
        {1, "draft"_option, "draft_adapter"_option, "draft_strength"_option, "draft_steps"_option},
        {2, "refiner"_option, "refiner_adapter"_option, "refiner_strength"_option,
         "refiner_steps"_option}};
    for (const StageFields& stage : stages) {
        const auto timing = stage_adapter_timing_options(stage.stage);
        const std::string_view authored = stage_adapter_timing_option(layer, stage.stage);
        if (!authored.empty()) {
            for (const std::string_view option : timing) {
                if (option != authored) {
                    clear(option);
                }
            }
        }

        const auto sets = [&](std::string_view option) {
            return value_at(layer, option) != nullptr;
        };
        if (!sets(stage.recipe) && !sets(stage.selector) && !sets(stage.steps) &&
            !sets("adapters"_option)) {
            continue;
        }

        if (below != nullptr) {
            const StageAdapterChoice old = stage_adapter_choice(*below, stage.stage);
            if (old.adapter == nullptr) {
                continue;
            }
            const StageAdapterChoice next =
                stage_adapter_choice(text::merged(*below, layer), stage.stage);
            if (old.adapter == next.adapter) {
                // The direct keyword's size becomes the named recipe's file choice if the
                // higher layer names the same adapter's recipe.
                if (old.source == StageAdapterSource::direct &&
                    next.source == StageAdapterSource::recipe &&
                    value_at(layer, stage.selector) == nullptr) {
                    set_at(layer, stage.selector, text::Value::from_string(old.file));
                }
                continue;
            }
        }

        // A different adapter drops its predecessor's options. With no layer below, reconstruct
        // the clear markers that any authored selection could have produced before persistence.
        clear(stage.selector);
        clear(stage.strength);
        for (const std::string_view option : timing) {
            clear(option);
        }
    }
}

}  // namespace kinomtl::config::ltx2
