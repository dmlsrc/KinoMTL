#include "config/grammars.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <utility>

#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/unicode.hpp"
#include "kinomtl/text/write.hpp"

namespace kinomtl::config {

namespace {

// Sigmas as a message lists them, each in its shortest spelling, a long schedule abbreviated.
std::string render_sigmas(const std::vector<double>& values) {
    std::vector<std::string> rendered;
    for (const double v : values) {
        rendered.push_back(text::shortest(v));
    }
    if (rendered.empty()) {
        return "none";
    }
    constexpr std::size_t kLimit = 12;
    if (rendered.size() <= kLimit) {
        return text::join(rendered, ", ");
    }
    const std::vector<std::string> head(rendered.begin(), rendered.begin() + (kLimit - 3));
    const std::vector<std::string> tail(rendered.end() - 2, rendered.end());
    return text::join(head, ", ") + ", ... , " + text::join(tail, ", ") + " (" +
           std::to_string(rendered.size()) + " values)";
}

}  // namespace

// A sigma schedule: at least two levels, finite, within [0, 1], strictly decreasing.
void check_sigma_schedule(const std::vector<double>& values) {
    if (values.size() < 2) {
        throw GrammarError{
            "a sigma schedule needs at least two values, one more than its step count"};
    }
    if (!std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); })) {
        throw GrammarError{"sigma values must be finite"};
    }
    std::vector<std::string> outside;
    for (const double v : values) {
        if (!(0.0 <= v && v <= 1.0)) {
            outside.push_back(text::shortest(v));
        }
    }
    if (!outside.empty()) {
        throw GrammarError{"sigma values must lie from 0 to 1, not " + text::join(outside, ", ")};
    }
    for (std::size_t i = 1; i < values.size(); ++i) {
        if (values[i - 1] <= values[i]) {
            throw GrammarError{"sigma values must decrease strictly, not " + render_sigmas(values)};
        }
    }
}

// parse_sigmas: --stage1-sigmas' and --stage2-sigmas' comma list.
std::vector<double> parse_sigmas(std::string_view text) {
    std::vector<double> values;
    for (const std::string_view part : text::split_commas(text)) {
        const std::optional<double> value = text::number_text(text::ascii_trim(part));
        if (!value) {
            throw GrammarError{
                "sigmas are numbers separated by commas, such as 1,0.75,0.5,0, not " +
                text::shown(text)};
        }
        values.push_back(*value);
    }
    check_sigma_schedule(values);
    return values;
}

std::vector<double> parse_adapter_step_strengths(std::string_view text) {
    std::vector<double> values;
    for (const std::string_view part : text::split_commas(text)) {
        const std::string_view entry = text::ascii_trim(part);
        if (entry.empty()) {
            throw GrammarError{
                "takes a strength for each step, numbers separated by commas "
                "such as 0,0,1,1, without empty items"};
        }
        const std::optional<double> value = text::number_text(entry);
        if (!value || !std::isfinite(*value)) {
            throw GrammarError{"takes a finite representable number, not " + text::shown(entry)};
        }
        values.push_back(*value);
    }
    return values;
}

namespace {

std::optional<double> step_entry(std::string_view text) {
    const std::string_view value = text::ascii_trim(text);
    if (value == "dense") {
        return std::nullopt;
    }
    const std::optional<double> tau = text::number_text(value);
    if (!tau || !std::isfinite(*tau)) {
        throw GrammarError{"a step takes a finite tau or dense, not " + text::shown(value)};
    }
    return tau;
}

// A layer or a step number, or a range of them, N or N-M, each number trimmed: its first and last.
std::optional<std::pair<std::int64_t, std::int64_t>> number_range(std::string_view text) {
    const std::size_t dash = text.find('-');
    const std::optional<std::int64_t> start =
        text::integer_text(text::ascii_trim(text.substr(0, dash)));
    const std::optional<std::int64_t> end =
        dash == std::string_view::npos
            ? start
            : text::integer_text(text::ascii_trim(text.substr(dash + 1)));
    if (!start || !end) {
        return std::nullopt;
    }
    return std::pair{*start, *end};
}

std::pair<std::int64_t, std::int64_t> step_range(std::string_view text) {
    const std::optional<std::pair<std::int64_t, std::int64_t>> range = number_range(text);
    if (!range || range->first < 1 || range->second < range->first) {
        throw GrammarError{"steps are numbered from 1, such as 3 or 5-8, not " +
                           text::shown(text::ascii_trim(text))};
    }
    return *range;
}

}  // namespace

// parse_step_schedule: dense, auto, one entry per step, or STEPS=ENTRY items.
StepSchedule parse_step_schedule(std::string_view text) {
    StepSchedule schedule;
    const std::string_view whole = text::ascii_trim(text);
    if (whole.empty()) {
        throw GrammarError{"a sparse attention schedule must not be empty; use \"dense\""};
    }
    if (whole == "auto") {
        schedule.automatic = true;
        return schedule;
    }
    std::vector<std::string_view> items;
    for (const std::string_view part : text::split_commas(text)) {
        items.push_back(text::ascii_trim(part));
    }
    if (std::any_of(items.begin(), items.end(), [](std::string_view i) { return i.empty(); })) {
        throw GrammarError{"a sparse attention schedule has an empty entry: " + text::shown(text)};
    }
    const auto keyed = [](std::string_view i) { return i.find('=') != std::string_view::npos; };
    if (std::none_of(items.begin(), items.end(), keyed)) {
        for (const std::string_view item : items) {
            schedule.entries.push_back(step_entry(item));
        }
        return schedule;
    }
    if (!std::all_of(items.begin(), items.end(), keyed)) {
        throw GrammarError{
            "a sparse attention schedule lists entries per step or sets STEPS=ENTRY items, not "
            "both: " +
            text::shown(text)};
    }
    for (const std::string_view item : items) {
        const std::size_t equals = item.find('=');
        const auto [start, end] = step_range(item.substr(0, equals));
        for (const StepSchedule::Range& other : schedule.ranges) {
            if (start <= other.end && other.start <= end) {
                throw GrammarError{"a sparse attention schedule sets step " +
                                   std::to_string(start) + " twice: " + text::shown(text)};
            }
        }
        const std::optional<double> entry = step_entry(item.substr(equals + 1));
        schedule.ranges.push_back({start, end, entry});
    }
    std::sort(schedule.ranges.begin(), schedule.ranges.end());
    return schedule;
}

namespace {

std::string render_step_entry(const std::optional<double>& entry) {
    if (!entry) {
        return "dense";
    }
    std::string text = text::toml_float(*entry);
    if (text.ends_with(".0")) {
        text.resize(text.size() - 2);
    }
    return text;
}

}  // namespace

// canonical_step_schedule: the schedule's canonical spelling.
std::string canonical_step_schedule(std::string_view text) {
    const StepSchedule schedule = parse_step_schedule(text);
    if (schedule.automatic) {
        return "auto";
    }
    std::vector<std::string> parts;
    if (!schedule.ranges.empty()) {
        for (const StepSchedule::Range& r : schedule.ranges) {
            parts.push_back((r.start == r.end
                                 ? std::to_string(r.start)
                                 : std::to_string(r.start) + "-" + std::to_string(r.end)) +
                            "=" + render_step_entry(r.entry));
        }
    } else {
        for (const std::optional<double>& entry : schedule.entries) {
            parts.push_back(render_step_entry(entry));
        }
    }
    return text::join(parts, ",");
}

// `schedule` resolved against a stage of `steps` steps.
std::vector<std::optional<double>> resolve_step_schedule(const StepSchedule& schedule,
                                                         std::int64_t steps,
                                                         const std::string& label, int stage) {
    if (schedule.automatic) {
        if (stage != 2) {
            throw GrammarError{label +
                               ": \"auto\" is Sol-Engine's stage-2 schedule; stage 1 "
                               "takes taus or \"dense\""};
        }
        if (steps != 3) {
            throw GrammarError{label +
                               ": \"auto\" sets the taus of the distilled three-step "
                               "stage 2 (1, 1.25 and 1.5), but the stage runs " +
                               std::to_string(steps) + " steps; write the taus out"};
        }
        return {1.0, 1.25, 1.5};
    }
    if (!schedule.ranges.empty()) {
        std::vector<std::optional<double>> taus(static_cast<std::size_t>(steps));
        for (const StepSchedule::Range& r : schedule.ranges) {
            if (r.end > steps) {
                throw GrammarError{label + " names step " + std::to_string(r.end) +
                                   ", but the stage runs " + std::to_string(steps) + " steps"};
            }
            for (std::int64_t step = r.start; step <= r.end; ++step) {
                taus[static_cast<std::size_t>(step - 1)] = r.entry;
            }
        }
        return taus;
    }
    const auto listed = static_cast<std::int64_t>(schedule.entries.size());
    if (listed != 1 && listed != steps) {
        throw GrammarError{label + " lists " + std::to_string(listed) +
                           " steps, but the stage "
                           "runs " +
                           std::to_string(steps) +
                           "; give one entry per step or a single entry for every step"};
    }
    if (listed == 1) {
        return std::vector<std::optional<double>>(static_cast<std::size_t>(steps),
                                                  schedule.entries.front());
    }
    return schedule.entries;
}

// parse_layer_ranges: layer numbers and inclusive ranges from 0 to 47, or none.
std::vector<std::int64_t> parse_layer_ranges(std::string_view text) {
    if (text::ascii_trim(text).empty()) {
        throw GrammarError{"dense layers must not be empty; use \"none\" for no layers"};
    }
    if (text::ascii_trim(text) == "none") {
        return {};
    }
    std::set<std::int64_t> layers;
    for (const std::string_view part : text::split_commas(text)) {
        const std::string_view item = text::ascii_trim(part);
        const std::optional<std::pair<std::int64_t, std::int64_t>> range = number_range(item);
        if (!range) {
            throw GrammarError{"dense layers are numbers and ranges such as 0,46-47, not " +
                               text::shown(item)};
        }
        const auto [start, end] = *range;
        if (!(0 <= start && start <= end && end < 48)) {
            throw GrammarError{"dense layers run from 0 to 47, in increasing ranges, not " +
                               text::shown(item)};
        }
        for (std::int64_t layer = start; layer <= end; ++layer) {
            if (layers.contains(layer)) {
                throw GrammarError{"dense layers repeat layer " + std::to_string(layer)};
            }
        }
        for (std::int64_t layer = start; layer <= end; ++layer) {
            layers.insert(layer);
        }
    }
    return {layers.begin(), layers.end()};
}

// canonical_layer_ranges: ascending numbers and merged ranges, or none.
std::string canonical_layer_ranges(std::string_view text) {
    return layer_ranges_text(parse_layer_ranges(text));
}

std::string layer_ranges_text(std::span<const std::int64_t> layers) {
    if (layers.empty()) {
        return "none";
    }
    std::vector<std::string> runs;
    std::size_t i = 0;
    while (i < layers.size()) {
        std::size_t j = i;
        while (j + 1 < layers.size() && layers[j + 1] == layers[j] + 1) {
            ++j;
        }
        runs.push_back(i == j ? std::to_string(layers[i])
                              : std::to_string(layers[i]) + "-" + std::to_string(layers[j]));
        i = j + 1;
    }
    return text::join(runs, ",");
}

}  // namespace kinomtl::config
