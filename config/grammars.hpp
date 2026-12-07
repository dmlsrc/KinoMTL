// Value grammars: sigma schedules, and sparse attention steps and dense layers, with their
// messages. A model names the grammar each of its fields takes (config/model.hpp, grammar_of).
// Their numbers are read as std::from_chars reads them, each item trimmed of ASCII's spaces.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace kinomtl::config {

// A value its grammar refuses, with the grammar's message; the caller places it.
struct GrammarError {
    std::string message;
};

// A sigma schedule: at least two levels, finite, within [0, 1], strictly decreasing.
void check_sigma_schedule(const std::vector<double>& values);

// parse_sigmas: --stage1-sigmas' and --stage2-sigmas' comma list.
std::vector<double> parse_sigmas(std::string_view text);

// A comma-separated list of finite adapter strengths, one per denoising step.
std::vector<double> parse_adapter_step_strengths(std::string_view text);

// A stage's sparse attention schedule: each step's tau, nullopt for a dense step.
struct StepSchedule {
    struct Range {
        std::int64_t start = 0;
        std::int64_t end = 0;
        std::optional<double> entry;
        bool operator<(const Range& other) const {
            return std::tie(start, end) < std::tie(other.start, other.end);
        }
    };
    std::vector<std::optional<double>> entries;
    std::vector<Range> ranges;
    bool automatic = false;
};

// parse_step_schedule: dense, auto, one entry per step, or STEPS=ENTRY items.
StepSchedule parse_step_schedule(std::string_view text);

// canonical_step_schedule: the schedule's canonical spelling.
std::string canonical_step_schedule(std::string_view text);

// `schedule` resolved against stage `stage` of `steps` steps: each step's tau, nullopt for a
// dense step; auto, stage 2's alone, Sol-Engine's taus 1, 1.25 and 1.5 for its three steps.
std::vector<std::optional<double>> resolve_step_schedule(const StepSchedule& schedule,
                                                         std::int64_t steps,
                                                         const std::string& label, int stage);

// parse_layer_ranges: layer numbers and inclusive ranges from 0 to 47, or none.
std::vector<std::int64_t> parse_layer_ranges(std::string_view text);

// canonical_layer_ranges: ascending numbers and merged ranges, or none.
std::string canonical_layer_ranges(std::string_view text);

// Ascending, distinct layers written as canonical_layer_ranges writes them: 0,46-47, or none.
std::string layer_ranges_text(std::span<const std::int64_t> layers);

// The grammars a field's value may take.
enum class GrammarKind : std::uint8_t {
    none,
    sigma_schedule,          // an array of sigmas, a sigma schedule
    adapter_step_strengths,  // an array of strengths, one per step
    sparse_attention_steps,  // a stage's sparse attention steps
    layer_ranges,            // dense layers: layer numbers and ranges
};

struct FieldGrammar {
    GrammarKind kind = GrammarKind::none;
};

}  // namespace kinomtl::config
