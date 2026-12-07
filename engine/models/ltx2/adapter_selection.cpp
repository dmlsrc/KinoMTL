#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/unicode.hpp"

namespace kinomtl::ltx2 {

namespace {

constexpr Require require("LTX-2 adapters: ");
constexpr auto kCategories = std::to_array<std::string_view>({
    "adaln",
    "attn",
    "attn1",
    "attn2",
    "audio",
    "audio_attn1",
    "audio_attn2",
    "audio_ff",
    "audio_to_video_attn",
    "av_ca",
    "blocks",
    "cross",
    "cross_control",
    "distill_control",
    "ff",
    "gate",
    "gate_adaln",
    "global",
    "patchify_proj",
    "proj_out",
    "project_in",
    "project_out",
    "prompt_adaln",
    "prompt_scale_shift",
    "scale_shift",
    "to_gate_logits",
    "to_k",
    "to_out",
    "to_q",
    "to_v",
    "video",
    "video_to_audio_attn",
});

void check_stage(int stage) { require(stage == 1 || stage == 2, "stage must be 1 or 2"); }

// Every part of `text` between the separators `mark`, empty parts included.
std::vector<std::string_view> split(std::string_view text, char mark) {
    std::vector<std::string_view> parts;
    for (;;) {
        const std::size_t at = text.find(mark);
        parts.push_back(text.substr(0, at));
        if (at == std::string_view::npos) {
            return parts;
        }
        text.remove_prefix(at + 1);
    }
}

// A block number: decimal digits alone, no sign or spaces.
std::optional<std::uint64_t> block_number(std::string_view text) {
    return text::unsigned_text(text);
}

// An entry of a profile at `strength`, its terms checked.
StageAdapter stage_entry(const AdapterSelection& selection, double strength) {
    check_adapter_terms(selection.exclude);
    check_adapter_terms(selection.include);
    return {selection.path, strength, selection.exclude, selection.include, {}};
}

// `n` things: "1 strength", "4 strengths".
std::string counted(std::size_t n, std::string_view thing) {
    return std::to_string(n) + " " + std::string(thing) + (n == 1 ? "" : "s");
}

// Refuses `selection`'s list of strengths for `stage` beside a window of the stage's own, with a
// strength that is not finite, or whose count is not the steps of `sigmas`, the stage's schedule;
// `name` names the entry, "adapters[0]".
void check_step_list(const AdapterSelection& selection, int stage, std::span<const float> sigmas,
                     std::string_view name) {
    const std::vector<double>& listed = selection.steps_for_stage(stage);
    const std::string number = std::to_string(stage);
    require((stage == 1 ? selection.stage1_sigma_window : selection.stage2_sigma_window).empty(),
            std::string(name) + " gives stage " + number +
                " a list of strengths and a sigma window of its own; a stage takes one or the "
                "other");
    for (const double strength : listed) {
        require(std::isfinite(strength), std::string(name) + "'s stage-" + number +
                                             " strengths are finite numbers, not " +
                                             text::shortest(strength));
    }
    require(sigmas.size() >= 2, "a schedule needs at least two levels, one more than its steps");
    if (listed.size() + 1 != sigmas.size()) {
        std::vector<std::string> levels;
        for (const float level : sigmas) {
            levels.push_back(text::shortest(level));
        }
        require(false, std::string(name) + "'s stage-" + number + " list gives " +
                           counted(listed.size(), "strength") + ", and stage " + number + " runs " +
                           counted(sigmas.size() - 1, "step") + " (sigmas " +
                           text::join(levels, ", ") + "): give one strength a step");
    }
}

}  // namespace

double AdapterSelection::strength_for_stage(int stage) const {
    check_stage(stage);
    const double value = (stage == 1 ? stage1_strength : stage2_strength).value_or(strength);
    require(std::isfinite(value), "strength must be finite");
    return value;
}

const std::vector<SigmaBand>& AdapterSelection::window_for_stage(int stage) const {
    check_stage(stage);
    // A stage's list replaces any window there.
    static const std::vector<SigmaBand> kEveryLevel;
    if (!steps_for_stage(stage).empty()) {
        return kEveryLevel;
    }
    const std::vector<SigmaBand>& own = stage == 1 ? stage1_sigma_window : stage2_sigma_window;
    return own.empty() ? sigma_window : own;
}

const std::vector<double>& AdapterSelection::steps_for_stage(int stage) const {
    check_stage(stage);
    return stage == 1 ? stage1_steps : stage2_steps;
}

bool AdapterSelection::by_step(int stage) const {
    return !steps_for_stage(stage).empty() || !window_for_stage(stage).empty();
}

std::vector<double> AdapterSelection::step_strengths(int stage,
                                                     std::span<const float> sigmas) const {
    // At stage strength 0 the entry is off, and a list there has no effect.
    const std::vector<double>& listed = steps_for_stage(stage);
    if (listed.empty() || strength_for_stage(stage) == 0.0) {
        return step_values(window_for_stage(stage), strength_for_stage(stage), sigmas);
    }
    // The list's strengths themselves, as a band's @S replaces the stage's strength.
    check_step_list(*this, stage, sigmas, "the entry");
    return listed;
}

std::vector<StageAdapter> adapter_profile_for_stage(std::span<const AdapterSelection> selections,
                                                    int stage) {
    check_stage(stage);
    std::vector<StageAdapter> profile;
    for (const AdapterSelection& selection : selections) {
        const double strength = selection.strength_for_stage(stage);
        if (strength != 0.0) {
            profile.push_back(stage_entry(selection, strength));
        }
    }
    return profile;
}

std::vector<StageAdapter> adapter_profile_for_stage(std::span<const AdapterSelection> selections,
                                                    int stage, std::span<const float> sigmas) {
    check_stage(stage);
    std::vector<StageAdapter> profile;
    for (const AdapterSelection& selection : selections) {
        const std::vector<double> steps = selection.step_strengths(stage, sigmas);
        if (std::ranges::none_of(steps, [](double s) { return s != 0.0; })) {
            continue;
        }
        StageAdapter entry = stage_entry(selection, selection.strength_for_stage(stage));
        if (selection.by_step(stage)) {
            entry.step_strengths = steps;
        }
        profile.push_back(std::move(entry));
    }
    return profile;
}

std::vector<AdapterSegment> adapter_segments(std::span<const AdapterSelection> selections,
                                             int stage, std::span<const float> sigmas) {
    check_stage(stage);
    std::vector<std::vector<double>> strengths;
    for (const AdapterSelection& selection : selections) {
        strengths.push_back(selection.step_strengths(stage, sigmas));
    }
    std::vector<AdapterSegment> segments;
    for (std::size_t step = 0; step + 1 < sigmas.size(); ++step) {
        std::vector<StageAdapter> profile;
        for (std::size_t i = 0; i < selections.size(); ++i) {
            if (strengths[i][step] != 0.0) {
                profile.push_back(stage_entry(selections[i], strengths[i][step]));
            }
        }
        if (!segments.empty() && segments.back().profile == profile) {
            segments.back().end = step + 1;
        } else {
            segments.push_back({step, step + 1, std::move(profile)});
        }
    }
    return segments;
}

void check_adapter_sigma_windows(std::span<const AdapterSelection> selections,
                                 std::span<const float> stage1, std::span<const float> stage2) {
    if (stage1.empty() && stage2.empty()) {
        return;
    }
    const std::array<std::span<const float>, 2> schedules = {stage1, stage2};
    for (std::size_t i = 0; i < selections.size(); ++i) {
        const AdapterSelection& selection = selections[i];
        // Each window the entry selects steps with, the common one or a stage's own: where it
        // selects them, the run's stages that use it with the entry on, and whether it holds a
        // level a step of one of them starts from.
        struct Use {
            const std::vector<SigmaBand>* window;
            std::string name;
            std::vector<int> stages;
            bool held = false;
        };
        std::vector<Use> uses;
        for (int stage = 1; stage <= 2; ++stage) {
            const std::span<const float> sigmas = schedules[static_cast<std::size_t>(stage - 1)];
            const std::vector<SigmaBand>& window = selection.window_for_stage(stage);
            if (sigmas.empty() || window.empty() || selection.strength_for_stage(stage) == 0.0) {
                continue;
            }
            auto use = std::ranges::find(uses, &window, &Use::window);
            if (use == uses.end()) {
                const bool common = &window == &selection.sigma_window;
                uses.push_back({&window,
                                common ? std::string("sigma window")
                                       : "stage-" + std::to_string(stage) + " sigma window",
                                {},
                                false});
                use = uses.end() - 1;
            }
            use->stages.push_back(stage);
            use->held = use->held || holds_a_step(window, sigmas);
        }
        for (const Use& use : uses) {
            std::vector<std::string> starts;
            for (const int stage : use.stages) {
                starts.push_back("stage " + std::to_string(stage) + "'s steps start at " +
                                 step_levels_text(schedules[static_cast<std::size_t>(stage - 1)]));
            }
            require(use.held, "adapters[" + std::to_string(i) + "]'s " + use.name + " " +
                                  sigma_window_text(*use.window) +
                                  " holds no level a step it would select starts from (" +
                                  text::join(starts, "; ") +
                                  "), so it applies nowhere; its bands fit other schedules");
        }
    }
}

void check_adapter_step_lists(std::span<const AdapterSelection> selections,
                              std::span<const float> stage1, std::span<const float> stage2) {
    for (std::size_t i = 0; i < selections.size(); ++i) {
        const AdapterSelection& selection = selections[i];
        for (const int stage : {1, 2}) {
            const std::span<const float> sigmas = stage == 1 ? stage1 : stage2;
            if (sigmas.empty() || selection.steps_for_stage(stage).empty() ||
                selection.strength_for_stage(stage) == 0.0) {
                continue;
            }
            check_step_list(selection, stage, sigmas, "adapters[" + std::to_string(i) + "]");
        }
    }
}

bool AdapterTerm::matches(const std::set<std::string>& target_categories,
                          std::optional<std::int64_t> block) const {
    if (!std::ranges::all_of(categories, [&](const std::string& category) {
            return target_categories.contains(category);
        })) {
        return false;
    }
    if (blocks.empty()) {
        return true;
    }
    return block && std::ranges::any_of(blocks, [&](const auto& range) {
               return range.first <= *block && *block <= range.second;
           });
}

AdapterTerm parse_adapter_term(std::string_view text) {
    const std::string_view term = text::ascii_trim(text);
    require(!term.empty(), "a target term must not be empty");
    const std::size_t at = term.find('@');
    const std::string_view names = term.substr(0, at);
    require(!names.empty() || at != std::string_view::npos, "a target term must not be empty");
    std::set<std::string> categories;
    if (!names.empty()) {
        for (const std::string_view name : split(names, '.')) {
            require(!name.empty(), "target term " + text::shown(term) +
                                       " has an empty category name; join names with one dot");
            require(std::ranges::find(kCategories, name) != kCategories.end(),
                    "unknown target category " + text::shown(name) +
                        (name == term ? "" : " in " + text::shown(term)));
            categories.emplace(name);
        }
    }
    AdapterTerm parsed;
    parsed.categories.assign(categories.begin(), categories.end());
    if (at == std::string_view::npos) {
        return parsed;
    }
    const std::string_view blocks = term.substr(at + 1);
    require(!blocks.empty(), "target term " + text::shown(term) +
                                 " names no blocks after @; give blocks such "
                                 "as @0-7 or @0-7+40-47");
    std::vector<std::pair<std::int64_t, std::int64_t>> ranges;
    for (const std::string_view part : split(blocks, '+')) {
        const std::size_t dash = part.find('-');
        const auto first = block_number(part.substr(0, dash));
        const auto last =
            dash == std::string_view::npos ? first : block_number(part.substr(dash + 1));
        require(first && last, "target term " + text::shown(term) +
                                   " takes blocks as numbers or ranges such as " +
                                   "@0-7+40-47, not " + text::shown(part));
        require(*first <= *last, "block range " + text::shown(part) + " in " + text::shown(term) +
                                     " runs backwards");
        require(*last < static_cast<std::uint64_t>(kAdapterBlocks),
                "block " + std::to_string(*last) + " in " + text::shown(term) +
                    " is outside 0 to " + std::to_string(kAdapterBlocks - 1));
        ranges.emplace_back(static_cast<std::int64_t>(*first), static_cast<std::int64_t>(*last));
    }
    // Ascending ranges, overlapping or adjacent ones merged.
    std::ranges::sort(ranges);
    for (const auto& range : ranges) {
        if (!parsed.blocks.empty() && range.first <= parsed.blocks.back().second + 1) {
            parsed.blocks.back().second = std::max(parsed.blocks.back().second, range.second);
        } else {
            parsed.blocks.push_back(range);
        }
    }
    return parsed;
}

std::string canonical_adapter_term(std::string_view text) {
    const AdapterTerm term = parse_adapter_term(text);
    std::string out;
    for (const std::string& category : term.categories) {
        out += (out.empty() ? "" : ".") + category;
    }
    for (std::size_t i = 0; i < term.blocks.size(); ++i) {
        const auto [first, last] = term.blocks[i];
        out += i == 0 ? "@" : "+";
        out += std::to_string(first);
        if (last != first) {
            out += "-" + std::to_string(last);
        }
    }
    return out;
}

std::span<const std::string_view> adapter_target_categories() noexcept { return kCategories; }

void check_adapter_terms(std::span<const std::string> terms) {
    for (const std::string& term : terms) {
        parse_adapter_term(term);
    }
}

}  // namespace kinomtl::ltx2
