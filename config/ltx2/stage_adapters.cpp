#include "config/ltx2/stage_adapters.hpp"

#include <algorithm>
#include <filesystem>
#include <optional>
#include <system_error>
#include <utility>

#include "config/generate_config.hpp"
#include "config/ltx2/adapter_records.hpp"
#include "config/ltx2/adapter_report.hpp"
#include "config/ltx2/binding.hpp"
#include "config/ltx2/coherence.hpp"
#include "config/ltx2/draft.hpp"
#include "config/ltx2/known_adapters.hpp"
#include "config/ltx2/refiner.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::config::ltx2 {

namespace {

using text::Value;

// The draft's or the refiner's adapter record: `file`, draft_adapter's or refiner_adapter's value
// for `adapter`, as a keyword or a path, a path taking the adapter's own target terms.
Value adapter_file_record(const KnownAdapter& adapter, const std::string& file) {
    Value record;
    if (file == "auto") {
        record.set("name", Value::from_string(adapter.keyword));
        return record;
    }
    for (const AdapterSize& size : adapter.sizes) {
        if (!size.label.empty() && file == size.label) {
            record.set("name", Value::from_string(adapter.keyword + "-" + size.label));
            return record;
        }
    }
    record.set("path", Value::from_string(file));
    for (const auto& [key, terms] :
         {std::pair{"exclude", &adapter.exclude}, std::pair{"include", &adapter.include}}) {
        if (!terms->empty()) {
            Value list = Value::make_array();
            for (const std::string& term : *terms) {
                list.items().push_back(Value::from_string(term));
            }
            record.set(key, std::move(list));
        }
    }
    return record;
}

// `option`'s value as given, auto unless given.
std::string file_choice(const Value& values, std::string_view option) {
    const Value* given_file = given(values, option);
    return given_file != nullptr && given_file->is(VKind::string) ? given_file->as_string()
                                                                  : std::string("auto");
}

// A targeted record suppresses the fallback even if its list or window turns it off every step.
// With a keyword, also identify the catalog adapter for choices such as the draft's sampler.
bool has_targeted_record(const Value& values, int stage, std::string_view keyword = {}) {
    const Value* records = given(values, "adapters"_option);
    if (records == nullptr || !records->is(VKind::array)) {
        return false;
    }
    return std::ranges::any_of(records->items(), [&](const Value& record) {
        if (is_distilled(record) || adapter_record_strength(record, stage) == 0.0) {
            return false;
        }
        if (keyword.empty()) {
            return true;
        }
        if (const auto choice = known_choice(keyword_of(record))) {
            return choice->adapter->keyword == keyword;
        }
        if (const Value* path = record.find("path"); path != nullptr && path->is(VKind::string)) {
            const KnownAdapter* adapter = known_adapter_of_file(path->as_string());
            return adapter != nullptr && adapter->keyword == keyword;
        }
        return false;
    });
}

std::string_view source_key(StageAdapterSource source, int stage) {
    switch (source) {
        case StageAdapterSource::recipe:
            return stage == 1 ? "draft" : "refiner";
        case StageAdapterSource::direct:
            return stage == 1 ? "draft_adapter" : "refiner_adapter";
        case StageAdapterSource::shortcut:
            return stage == 1 ? "draft_steps" : "refiner_steps";
        default:
            return {};
    }
}

// The option and value an origin's source names, as the plan and the run log say it.
std::string source_text(const AdapterOrigin& origin, const GenerateOptions& options) {
    if (origin.source == "draft_steps") {
        return "draft_steps " + std::to_string(options.draft.steps);
    }
    if (origin.source == "draft") {
        return "draft " +
               (options.draft.adapter != nullptr ? options.draft.adapter->draft : std::string());
    }
    if (origin.source == "refiner_steps") {
        return "refiner_steps 1";
    }
    if (origin.source == "refiner") {
        return "refiner " + (options.refiner.adapter != nullptr ? options.refiner.adapter->refiner
                                                                : std::string());
    }
    if (origin.source == "draft_adapter" || origin.source == "refiner_adapter") {
        return origin.source + " " + origin.keyword;
    }
    return origin.source;
}

// The origin of `options`' entry `index`, or null for an entry found by its path.
const AdapterOrigin* origin_of(const GenerateOptions& options, std::size_t index) {
    for (const AdapterOrigin& origin : options.origins) {
        if (origin.index == index) {
            return &origin;
        }
    }
    return nullptr;
}

bool stage_owned_adapter(const GenerateOptions& options, std::size_t index) {
    const AdapterOrigin* origin = origin_of(options, index);
    return origin != nullptr && origin->source != "adapters";
}

bool same_target_filter(const std::vector<std::string>& first,
                        const std::vector<std::string>& second) {
    const auto canonical = [](const std::vector<std::string>& terms) {
        std::vector<std::string> filter;
        filter.reserve(terms.size());
        for (const std::string& term : terms) {
            filter.push_back(kinomtl::ltx2::canonical_adapter_term(term));
        }
        std::ranges::sort(filter);
        const auto duplicates = std::ranges::unique(filter);
        filter.erase(duplicates.begin(), duplicates.end());
        return filter;
    };
    return first == second || canonical(first) == canonical(second);
}

// The warning for the draft's or the refiner's adapter given as a path, `origin`, whose file name
// is a file of another known adapter than its option names: that option runs it with its own
// adapter's target terms and recipe, which the warning names with the option that runs the file
// as itself. None otherwise.
std::optional<std::string> other_adapter_file(const GenerateOptions& options,
                                              const AdapterOrigin& origin) {
    const bool draft = origin.source.starts_with("draft");
    const KnownAdapter* named = known_adapter_entry(options, origin.index);
    const std::filesystem::path& path = options.adapters.at(origin.index).path;
    const KnownAdapter* owner = known_adapter_of_file(path);
    if (named == nullptr || owner == nullptr || owner == named) {
        return std::nullopt;
    }
    // Its value for this stage's option, else for the other stage's, else its keyword.
    const std::string& here = draft ? owner->draft : owner->refiner;
    const std::string& there = draft ? owner->refiner : owner->draft;
    const std::string itself = !here.empty()    ? (draft ? "--draft " : "--refiner ") + here
                               : !there.empty() ? (draft ? "--refiner " : "--draft ") + there
                                                : "--adapter " + owner->keyword;
    const std::string& value = draft ? named->draft : named->refiner;
    return std::string(draft ? "draft_adapter " : "refiner_adapter ") +
           text::display_bytes(path.string()) + " is a file of " + owner->keyword + ", " +
           owner->title + ", and " + source_text(origin, options) + " runs it with " + value +
           "'s target terms and " + (draft ? "sampler" : "AdaIN calibration") + ", not " +
           owner->keyword + "'s; " + itself + " runs it as itself";
}

}  // namespace

StageAdapterChoice stage_adapter_choice(const Value& values, int stage) {
    const bool draft = stage == 1;
    const bool accepts_stage_adapter =
        !text_to_audio(values) &&
        (draft || refiner_of(values) == kinomtl::ltx2::RefinerKind::distilled);
    const std::string_view selector = draft ? "draft_adapter"_option : "refiner_adapter"_option;
    std::string file = file_choice(values, selector);
    if (accepts_stage_adapter) {
        if (const KnownAdapter* named =
                draft ? draft_adapter_of(values) : refiner_adapter_of(values)) {
            return {named, StageAdapterSource::recipe, std::move(file)};
        }
        if (auto direct = known_choice(file)) {
            return {direct->adapter, StageAdapterSource::direct,
                    direct->size.empty() ? std::string("auto") : std::move(direct->size)};
        }
    }
    if (has_targeted_record(values, stage)) {
        return {nullptr, StageAdapterSource::records, {}};
    }
    if (accepts_stage_adapter && (draft ? draft_steps(values) == 2 : refine_steps(values) == 1)) {
        return {known_choice(draft ? kTwoStepAdapter : kOneStepAdapter)->adapter,
                StageAdapterSource::shortcut, std::move(file)};
    }
    return {};
}

bool stage_selects_adapter(const Value& values, int stage, std::string_view keyword) {
    const StageAdapterChoice choice = stage_adapter_choice(values, stage);
    return (choice.adapter != nullptr && choice.adapter->keyword == keyword) ||
           (choice.source != StageAdapterSource::none &&
            choice.source != StageAdapterSource::shortcut &&
            has_targeted_record(values, stage, keyword));
}

std::vector<StageAdapterRecord> stage_adapter_records(const Value& values, bool stage1,
                                                      bool stage2) {
    std::vector<StageAdapterRecord> out;
    for (const int stage : {1, 2}) {
        const bool draft = stage == 1;
        if (!(draft ? stage1 : stage2)) {
            continue;
        }
        const StageAdapterChoice choice = stage_adapter_choice(values, stage);
        if (choice.adapter == nullptr) {
            continue;
        }
        Value record = adapter_file_record(*choice.adapter, choice.file);
        record.set("stage1_strength", Value::from_real(draft ? draft_strength(values) : 0.0));
        record.set("stage2_strength", Value::from_real(draft ? 0.0 : refiner_strength(values)));
        const std::string_view steps =
            draft ? "draft_adapter_step_strengths"_option : "refiner_adapter_step_strengths"_option;
        const std::string_view window =
            draft ? "draft_adapter_sigma_window"_option : "refiner_adapter_sigma_window"_option;
        if (const Value* listed = given(values, steps)) {
            record.set(draft ? "stage1_steps" : "stage2_steps", *listed);
        } else if (const Value* bands = given(values, window)) {
            record.set(draft ? "stage1_sigma_window" : "stage2_sigma_window", *bands);
        } else if (draft) {
            if (const auto noise = draft_adapter_noise(values); noise && noise->level < 1.0) {
                record.set("stage1_sigma_window",
                           Value::from_string(text::shortest(noise->level) + ":0"));
            }
        }
        out.push_back({std::string(source_key(choice.source, stage)), std::move(record)});
    }
    return out;
}

bool denoises_stage(const GenerateOptions& options, int stage) {
    const bool decode = options.restart && options.restart->stage == "decode";
    if (stage == 1) {
        return !decode && !(options.restart && options.restart->stage == "stage-2");
    }
    return stage2_runs(options);
}

void add_stage_adapters(GenerateOptions& options, const Value& values) {
    if (!options.generate_video) {
        return;  // the draft's and the refiner's adapters are video adapters
    }
    const bool decode = options.restart && options.restart->stage == "decode";
    const KnownAdapter* recipe = refiner_adapter_of(values);
    // A named refine recipe requires stage 2. The named LV shortcut can be left unused just as
    // its bare step count can.
    if (recipe != nullptr && !is_one_step_adapter(recipe) && !decode &&
        !options.stop_after_stage1 && options.stages.value_or(2) == 1) {
        throw ConfigError("refiner " + recipe->refiner +
                          " refines stage 1's draft in stage 2, and this run resolves to one "
                          "stage, which runs no stage 2: give stages 2, or leave the refiner at "
                          "distilled");
    }
    if (options.stop_after_stage1) {
        const auto planned = stage_adapter_records(values, false, true);
        if (!planned.empty()) {
            options.refiner.planned_adapter = adapter_selection(planned.front().record);
        }
    }
    const std::vector<StageAdapterRecord> records =
        stage_adapter_records(values, denoises_stage(options, 1), denoises_stage(options, 2));
    // Right after the distilled entry, else first.
    const std::size_t at = options.distilled ? options.distilled->index + 1 : 0;
    for (AdapterOrigin& origin : options.origins) {
        if (origin.index >= at) {
            origin.index += records.size();
        }
    }
    std::vector<AdapterOrigin> added;
    for (std::size_t i = 0; i < records.size(); ++i) {
        options.adapters.insert(options.adapters.begin() + static_cast<std::ptrdiff_t>(at + i),
                                adapter_selection(records[i].record));
        added.push_back({.index = at + i,
                         .source = records[i].source,
                         .keyword = keyword_of(records[i].record)});
    }
    options.origins.insert(options.origins.end(), added.begin(), added.end());
    std::ranges::sort(options.origins, {}, &AdapterOrigin::index);
}

const KnownAdapter* known_adapter_entry(const GenerateOptions& options, std::size_t index) {
    const AdapterOrigin* origin = origin_of(options, index);
    if (origin == nullptr) {
        return nullptr;
    }
    if (const auto choice = known_choice(origin->keyword)) {
        return choice->adapter;
    }
    if (origin->source.starts_with("draft")) {
        return options.draft.adapter;
    }
    return origin->source.starts_with("refiner") ? options.refiner.adapter : nullptr;
}

void resolve_adapter_files(GenerateOptions& options, const kinomtl::ltx2::ModelFiles* files,
                           std::vector<std::string>& warnings, bool refuse) {
    const bool sol_refiner = options.refiner.kind != kinomtl::ltx2::RefinerKind::distilled;
    std::vector<std::string> warned;
    for (AdapterOrigin& origin : options.origins) {
        kinomtl::ltx2::AdapterSelection& entry = options.adapters.at(origin.index);
        // Only the entries a stage the run denoises takes.
        origin.unused = !(denoises_stage(options, 1) && entry.strength_for_stage(1) != 0.0) &&
                        !(denoises_stage(options, 2) && entry.strength_for_stage(2) != 0.0);
        if (origin.unused) {
            continue;
        }
        const std::string asked = entry_text(options, origin.index);
        if (origin.keyword.empty()) {
            // A draft's or refiner's adapter given as a path, which must be a file.
            std::error_code error;
            if (refuse && !std::filesystem::is_regular_file(entry.path, error)) {
                throw ConfigError(asked + ": " +
                                  std::string(origin.source.starts_with("draft")
                                                  ? "draft_adapter"
                                                  : "refiner_adapter") +
                                  " names no file, " + entry.path.string() +
                                  "; give auto, a size of the adapter, or a file's path");
            }
            if (std::optional<std::string> other = other_adapter_file(options, origin)) {
                warnings.push_back(*std::move(other));
            }
            continue;
        }
        const KnownChoice choice = *known_choice(origin.keyword);
        try {
            const FoundAdapter found = find_known_adapter(choice, options.model, asked);
            entry.path = found.path;
            origin.size = found.size;
            origin.revision = found.revision;
        } catch (const ConfigError&) {
            if (refuse) {
                throw;
            }
            continue;
        }
        // Off its recipe where the run's own transformer runs it: stage 1, and stage 2 unless a
        // SoL refiner's transformer runs it. Once for each adapter, whatever its entries.
        const bool own =
            (denoises_stage(options, 1) && entry.strength_for_stage(1) != 0.0) ||
            (denoises_stage(options, 2) && entry.strength_for_stage(2) != 0.0 && !sol_refiner);
        if (files != nullptr && own && !std::ranges::contains(warned, choice.adapter->keyword)) {
            if (std::optional<std::string> off =
                    known_adapter_warning(*choice.adapter, options.distilled.has_value(), *files)) {
                warnings.push_back(*std::move(off));
                warned.push_back(choice.adapter->keyword);
            }
        }
    }
}

void check_adapter_steps(const GenerateOptions& options, std::vector<std::string>& warnings) {
    if (options.adapters.empty() && !options.refiner.planned_adapter) {
        return;
    }
    const std::vector<float> draft = stage_schedule(options, 1);
    const std::vector<float> refine = stage_schedule(options, 2);
    const auto check = [&](const kinomtl::ltx2::AdapterSelection& entry, int stage,
                           std::string_view label, std::string_view member) {
        const std::string field = std::string(label) + "'s " + std::string(member);
        const std::string number = std::to_string(stage);
        if (entry.strength_for_stage(stage) == 0.0) {
            warnings.push_back(field + " has no effect: its stage-" + number +
                               " strength is 0, which turns it off in stage " + number +
                               " whatever the list says");
            return;
        }
        const std::size_t listed = entry.steps_for_stage(stage).size();
        const std::vector<float>& levels = stage == 1 ? draft : refine;
        const std::size_t steps = levels.size() - 1;
        if (listed == steps) {
            return;
        }
        std::vector<std::string> spelled;
        for (const float level : levels) {
            spelled.push_back(text::shortest(level));
        }
        throw ConfigError(field + " gives " + std::to_string(listed) +
                          (listed == 1 ? " strength" : " strengths") + ", and stage " + number +
                          " runs " + std::to_string(steps) + (steps == 1 ? " step" : " steps") +
                          " (sigmas " + text::join(spelled, ", ") + "): give one strength a step");
    };
    for (std::size_t i = 0; i < options.adapters.size(); ++i) {
        const kinomtl::ltx2::AdapterSelection& entry = options.adapters[i];
        for (const int stage : {1, 2}) {
            if (entry.steps_for_stage(stage).empty() ||
                (stage == 2 && options.stages.value_or(2) != 2)) {
                continue;
            }
            const AdapterOrigin* origin = origin_of(options, i);
            const std::string member = origin != nullptr && origin->source != "adapters"
                                           ? (stage == 1 ? "draft_adapter_step_strengths"
                                                         : "refiner_adapter_step_strengths")
                                           : "stage" + std::to_string(stage) + "_steps";
            check(entry, stage, entry_text(options, i), member);
        }
    }
    if (const auto& planned = options.refiner.planned_adapter;
        planned && !planned->steps_for_stage(2).empty()) {
        check(*planned, 2, "the planned refine adapter", "refiner_adapter_step_strengths");
    }
    kinomtl::ltx2::check_adapter_sigma_windows(
        options.adapters, denoises_stage(options, 1) ? std::span(draft) : std::span<const float>(),
        denoises_stage(options, 2) ? std::span(refine) : std::span<const float>());
}

void refuse_stacked_files(const GenerateOptions& options) {
    if (!denoises_stage(options, 1) && !denoises_stage(options, 2)) {
        return;
    }
    for (std::size_t i = 0; i < options.adapters.size(); ++i) {
        const auto& first = options.adapters[i];
        if (first.path.empty()) {
            continue;
        }
        const bool first_owned = stage_owned_adapter(options, i);
        for (std::size_t j = i + 1; j < options.adapters.size(); ++j) {
            const auto& second = options.adapters[j];
            std::error_code error;
            if (second.path.empty() ||
                !std::filesystem::equivalent(first.path, second.path, error)) {
                continue;
            }
            const bool stage_owned = first_owned || stage_owned_adapter(options, j);
            if (!stage_owned && (!same_target_filter(first.exclude, second.exclude) ||
                                 !same_target_filter(first.include, second.include))) {
                continue;
            }
            for (const int stage : {1, 2}) {
                if (!denoises_stage(options, stage) || first.strength_for_stage(stage) == 0.0 ||
                    second.strength_for_stage(stage) == 0.0) {
                    continue;
                }
                const std::vector<float> levels = stage_schedule(options, stage);
                const std::vector<double> first_steps = first.step_strengths(stage, levels);
                const std::vector<double> second_steps = second.step_strengths(stage, levels);
                for (std::size_t step = 0; step < first_steps.size(); ++step) {
                    if (first_steps[step] != 0.0 && second_steps[step] != 0.0) {
                        const std::string action =
                            stage_owned
                                ? ", where their strengths would add: give the file once, its "
                                  "strengths with the option that adds it, or leave that option out"
                                : " with the same target filters. Use one entry or give the "
                                  "entries separate steps or stages.";
                        throw ConfigError(entry_text(options, i) + " and " +
                                          entry_text(options, j) + " are one file, " +
                                          first.path.string() + ", and both run on stage " +
                                          std::to_string(stage) + "'s step from " +
                                          text::shortest(levels[step]) + action);
                    }
                }
            }
        }
    }
}

std::optional<std::string> hdr_stage_adapters_warning(const GenerateOptions& options) {
    if (!options.hdr) {
        return std::nullopt;
    }
    std::vector<std::string> added;
    for (const AdapterOrigin& origin : options.origins) {
        if (origin.source != "adapters") {
            added.push_back(entry_text(options, origin.index));
        }
    }
    if (added.empty()) {
        return std::nullopt;
    }
    return "This HDR conversion runs with " + text::join(added, " and ") +
           ", which no HDR conversion has been tested with; the conversion's recipe runs the "
           "distilled stages with its IC-LoRA alone";
}

std::string entry_label(const GenerateOptions& options, std::size_t index) {
    if (options.found_hdr_adapter == index) {
        return "the HDR IC-LoRA";
    }
    std::size_t added_before = 0;
    for (const AdapterOrigin& origin : options.origins) {
        if (origin.source == "adapters") {
            continue;
        }
        if (origin.index == index) {
            return source_text(origin, options);
        }
        added_before += origin.index < index ? 1 : 0;
    }
    return "adapters[" + std::to_string(index - added_before) + "]";
}

std::string entry_text(const GenerateOptions& options, std::size_t index) {
    std::string text = entry_label(options, index);
    if (const AdapterOrigin* origin = origin_of(options, index);
        origin != nullptr && !origin->keyword.empty()) {
        text += " (" + origin->keyword;
        if (!origin->size.empty() && !origin->keyword.ends_with("-" + origin->size)) {
            text += " " + origin->size;
        }
        text += ")";
    } else if (options.distilled && options.distilled->index == index) {
        text += " (the distilled adapter)";
    }
    return text;
}

Value adapter_sources(const GenerateOptions& options) {
    const std::vector<float> draft =
        denoises_stage(options, 1) ? stage_schedule(options, 1) : std::vector<float>();
    const std::vector<float> refine =
        denoises_stage(options, 2) ? stage_schedule(options, 2) : std::vector<float>();
    Value out = Value::make_array();
    for (std::size_t i = 0; i < options.adapters.size(); ++i) {
        const kinomtl::ltx2::AdapterSelection& entry = options.adapters[i];
        const AdapterOrigin* origin = origin_of(options, i);
        const std::string from = origin != nullptr                ? origin->source
                                 : options.found_hdr_adapter == i ? "hdr_reference"
                                                                  : "adapters";
        Value record;
        record.set("entry", Value::from_string(entry_label(options, i)));
        record.set("order", Value::from_integer(static_cast<__int128>(i)));
        record.set("from", Value::from_string(from));
        record.set("keyword", origin == nullptr || origin->keyword.empty()
                                  ? Value::make_null()
                                  : Value::from_string(origin->keyword));
        record.set("size", origin == nullptr || origin->size.empty()
                               ? Value::make_null()
                               : Value::from_string(origin->size));
        record.set("path", entry.path.empty() ? Value::make_null()
                                              : Value::from_string(entry.path.string()));
        record.set("revision", origin == nullptr || origin->revision.empty()
                                   ? Value::make_null()
                                   : Value::from_string(origin->revision));
        record.set("stage1_strength", Value::from_real(entry.strength_for_stage(1)));
        record.set("stage2_strength", Value::from_real(entry.strength_for_stage(2)));
        const auto terms = [](const std::vector<std::string>& items) {
            Value list = Value::make_array();
            for (const std::string& item : items) {
                list.items().push_back(Value::from_string(item));
            }
            return list;
        };
        record.set("exclude", terms(entry.exclude));
        record.set("include", terms(entry.include));
        for (const auto& [stage, sigmas] : {std::pair{1, &draft}, std::pair{2, &refine}}) {
            const std::string prefix = "stage" + std::to_string(stage);
            const auto& window = entry.window_for_stage(stage);
            record.set(prefix + "_sigma_window",
                       window.empty()
                           ? Value::make_null()
                           : Value::from_string(kinomtl::ltx2::sigma_window_text(window)));
            const std::vector<double>& listed = entry.steps_for_stage(stage);
            record.set(prefix + "_steps",
                       listed.empty() ? Value::make_null() : adapter_strengths_record(listed));
            record.set(prefix + "_step_strengths",
                       sigmas->empty()
                           ? Value::make_null()
                           : adapter_strengths_record(entry.step_strengths(stage, *sigmas)));
        }
        out.items().push_back(std::move(record));
    }
    return out;
}

}  // namespace kinomtl::config::ltx2
