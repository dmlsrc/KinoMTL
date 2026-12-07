#include "config/ltx2/adapter_records.hpp"

#include <algorithm>
#include <cmath>
#include <expected>
#include <filesystem>
#include <functional>
#include <map>
#include <system_error>
#include <utility>
#include <vector>

#include "config/generate_config.hpp"
#include "config/grammars.hpp"
#include "config/ltx2/known_adapters.hpp"
#include "config/option_text.hpp"
#include "config/user_paths.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/close_match.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/unicode.hpp"
#include "kinomtl/text/write.hpp"

namespace kinomtl::config::ltx2 {

namespace {

constexpr Require require("LTX-2 adapter record: ");
using Kind = text::Value::Kind;

std::optional<double> strength_member(const text::Value& record, std::string_view name) {
    if (const text::Value* member = record.find(name);
        member != nullptr && (member->is(Kind::real) || member->is(Kind::integer))) {
        return member->as_real();
    }
    return std::nullopt;
}

std::optional<double> stage_strength(const text::Value& record, const KnownAdapter* known,
                                     int stage) {
    const auto specified =
        strength_member(record, stage == 1 ? "stage1_strength" : "stage2_strength");
    if (specified || known == nullptr) {
        return specified;
    }
    return stage == 1 ? known->stage1_strength : known->stage2_strength;
}

double strength(std::string_view value, std::string_view flag) {
    const auto number = text::read_number_text(text::ascii_trim(value));
    if (!number || !std::isfinite(*number)) {
        throw Error(std::string(flag) + " takes a finite representable number, not " +
                    text::shown(value));
    }
    return *number;
}

// The numeric suffixes of `remainder`, each between colons, or none when one is not a number in
// the native grammar, which leaves the whole token a literal path.
std::optional<std::vector<std::string_view>> numeric_suffixes(std::string_view remainder) {
    std::vector<std::string_view> suffixes;
    for (;;) {
        const std::size_t colon = remainder.find(':');
        const std::string_view part = remainder.substr(0, colon);
        const auto number = text::read_number_text(text::ascii_trim(part));
        if (!number && number.error() == text::NumberTextError::syntax) {
            return std::nullopt;
        }
        suffixes.push_back(part);
        if (colon == std::string_view::npos) {
            return suffixes;
        }
        remainder.remove_prefix(colon + 1);
    }
}

// The strengths `suffixes` give `record`: one the common strength, two the stage strengths.
void set_strengths(text::Value& record, const std::vector<std::string_view>& suffixes) {
    require(suffixes.size() <= 2, "--adapter takes one strength or two stage strengths");
    if (suffixes.size() == 1) {
        record.set("strength", text::Value::from_real(strength(suffixes[0], "--adapter")));
    } else {
        record.set("stage1_strength", text::Value::from_real(strength(suffixes[0], "--adapter")));
        record.set("stage2_strength", text::Value::from_real(strength(suffixes[1], "--adapter")));
    }
}

text::Value start_record(std::string_view value) {
    require(!value.empty(), "--adapter requires a path or a known adapter's keyword");
    text::Value record;
    // A known adapter's keyword, alone or with its strengths: no / and no . in it, so that a path
    // never reads as one.
    if (const std::string_view head = value.substr(0, value.find(':')); is_known_keyword(head)) {
        if (head.size() == value.size()) {
            record.set("name", text::Value::from_string(head));
            return record;
        }
        if (const auto suffixes = numeric_suffixes(value.substr(head.size() + 1))) {
            record.set("name", text::Value::from_string(head));
            set_strengths(record, *suffixes);
            return record;
        }
    }
    record.set("path", text::Value::from_string(value));
    constexpr std::string_view kMarker = ".safetensors:";
    const std::size_t marker = value.rfind(kMarker);
    if (marker == std::string_view::npos) {
        return record;
    }
    const auto suffixes = numeric_suffixes(value.substr(marker + kMarker.size()));
    if (!suffixes) {
        return record;  // A nonnumeric suffix remains part of the literal filename.
    }
    record.set("path", text::Value::from_string(value.substr(0, marker + kMarker.size() - 1)));
    set_strengths(record, *suffixes);
    return record;
}

// The terms of --adapter-exclude or --adapter-include, `member` the record's member it sets.
text::Value target_terms(std::string_view value, std::string_view member, std::string_view flag) {
    text::Value result = text::Value::make_array();
    if (!text::ascii_trim(value).empty()) {
        for (std::string_view part : text::split_commas(value)) {
            part = text::ascii_trim(part);
            require(!part.empty(), std::string(flag) + " takes target terms without empty items");
            result.items().push_back(text::Value::from_string(part));
        }
    }
    admit_adapter_member(Admission{}, member, result, std::string(flag));
    return result;
}

// The strengths of --adapter-stage1-steps or --adapter-stage2-steps, `member` the record's member
// it sets: finite numbers separated by commas, one a step.
text::Value step_list(std::string_view value, std::string_view flag) {
    text::Value result = text::Value::make_array();
    try {
        for (const double strength : parse_adapter_step_strengths(value)) {
            result.items().push_back(text::Value::from_real(strength));
        }
    } catch (const GrammarError& error) {
        throw Error(std::string(flag) + " " + error.message);
    }
    return result;
}

// The members that set a stage's strength by step: its list, and its own window. A stage takes one
// or the other.
struct StageByStep {
    int stage;
    std::string_view steps, window;
};
constexpr StageByStep kByStep[] = {{1, "stage1_steps", "stage1_sigma_window"},
                                   {2, "stage2_steps", "stage2_sigma_window"}};

// The command line's flag of an adapter record's member: --adapter-stage1-steps for stage1_steps.
std::string member_flag(std::string_view member) {
    std::string flag = "--adapter-" + std::string(member);
    std::ranges::replace(flag, '_', '-');
    return flag;
}

// The distilled marker's flags; --no- and its flag's name drop the entry.
constexpr std::string_view kDistilledFlag = "--adapter-distilled";
constexpr std::string_view kNoDistilledFlag = "--no-adapter-distilled";

// Whether `record` is marked `member`, true.
bool marked(const text::Value& record, std::string_view member) {
    const text::Value* value = record.find(member);
    return value != nullptr && value->is(Kind::boolean) && value->as_bool();
}

// The command line's adapter records. With no --adapter, the distilled marker edits the records
// the layers below give instead of replacing them: --adapter-distilled true sets what it and the
// modifiers after it give over the members of their distilled entry, or adds the entry first;
// --adapter-distilled false, or --no-adapter-distilled, drops their distilled entry.
class AdapterRecordReader final : public RecordReader {
   public:
    void read(std::string_view flag, std::string_view value) override {
        if (flag == "--adapter") {
            records_.items().push_back(start_record(value));
            paths_ = true;
            return;
        }
        std::string member;
        text::Value given;
        const bool marker = flag == kDistilledFlag || flag == kNoDistilledFlag;
        if (flag == "--adapter-strength" || flag == "--adapter-stage1-strength" ||
            flag == "--adapter-stage2-strength") {
            member = flag == "--adapter-strength"          ? "strength"
                     : flag == "--adapter-stage1-strength" ? "stage1_strength"
                                                           : "stage2_strength";
            given = text::Value::from_real(strength(value, flag));
        } else if (flag == "--adapter-exclude" || flag == "--adapter-include") {
            member = flag == "--adapter-exclude" ? "exclude" : "include";
            given = target_terms(value, member, flag);
        } else if (flag == "--adapter-sigma-window" || flag == "--adapter-stage1-sigma-window" ||
                   flag == "--adapter-stage2-sigma-window") {
            member = flag == "--adapter-sigma-window"          ? "sigma_window"
                     : flag == "--adapter-stage1-sigma-window" ? "stage1_sigma_window"
                                                               : "stage2_sigma_window";
            given = text::Value::from_string(text::ascii_trim(value));
            admit_adapter_member(Admission{}, member, given, std::string(flag));
        } else if (flag == "--adapter-stage1-steps" || flag == "--adapter-stage2-steps") {
            member = flag == "--adapter-stage1-steps" ? "stage1_steps" : "stage2_steps";
            given = step_list(value, flag);
        } else if (marker) {
            member = "distilled";
            try {
                given = text::Value::from_bool(boolean_text(value));
            } catch (const OptionTextError& error) {
                throw Error(std::string(flag) + " " + error.what());
            }
            if (given.as_bool() && !dropped_.empty()) {
                throw Error(std::string(flag) + " true keeps the distilled adapter that " +
                            dropped_ + " drops");
            }
        } else {
            throw Error("unknown adapter member flag " + text::shown(flag));
        }
        if (records_.items().empty() && !marker) {
            throw Error(std::string(flag) +
                        " sets a member of the latest --adapter, or of the entry "
                        "--adapter-distilled true starts, and none is given");
        }
        // With no entry to mark, the marker starts one of its own, or drops the one below.
        if (marker && records_.items().empty()) {
            if (!given.as_bool()) {
                dropped_ =
                    flag.starts_with("--no-") ? std::string(flag) : std::string(flag) + " false";
                return;
            }
            // Its entry needs no path, so the marker starts one of its own.
            records_.items().push_back(text::Value());
        }
        text::Value& record = records_.items().back();
        if (record.find(member) != nullptr) {
            throw Error(std::string(flag) + " sets " + member + " twice for the latest --adapter");
        }
        // A stage's list of strengths and its own window both set its strength by step.
        for (const StageByStep& stage : kByStep) {
            const std::string_view other = member == stage.steps    ? stage.window
                                           : member == stage.window ? stage.steps
                                                                    : std::string_view();
            if (!other.empty() && record.find(other) != nullptr) {
                throw Error(std::string(flag) + " and " + member_flag(other) + " both set stage " +
                            std::to_string(stage.stage) +
                            "'s strength by step for the latest --adapter; a stage takes a list "
                            "of strengths or a window of its own, not both");
            }
        }
        // A known adapter's entry is not the distilled adapter; false says so, as a record's
        // distilled = false does.
        if (marker && given.as_bool()) {
            if (const std::string keyword = keyword_of(record); !keyword.empty()) {
                throw Error(std::string(flag) + " cannot make " + keyword +
                            ", a known adapter, the distilled adapter; give --adapter-distilled "
                            "true before --adapter " +
                            keyword + " to start the distilled adapter's own entry");
            }
        }
        record.set(member, std::move(given));
    }

    text::Value value() const override { return records_; }

    bool edits() const override {
        return !paths_ && (!dropped_.empty() || !records_.items().empty());
    }

    text::Value edit(const text::Value* below) const override {
        // The command line's distilled entry: without an --adapter, its one record.
        const text::Value* own = records_.items().empty() ? nullptr : &records_.items().front();
        text::Value result = text::Value::make_array();
        bool placed = false;
        if (below != nullptr) {
            for (const text::Value& record : below->items()) {
                if (!marked(record, "distilled")) {
                    result.items().push_back(record);
                } else if (own != nullptr) {
                    result.items().push_back(text::merged(record, *own));
                    placed = true;
                } else if (dropped_.empty()) {
                    result.items().push_back(record);
                }
            }
        }
        // A distilled entry goes first.
        if (own != nullptr && !placed) {
            result.items().insert(result.items().begin(), *own);
        }
        return result;
    }

   private:
    text::Value records_ = text::Value::make_array();
    bool paths_ = false;  // an --adapter given, so the records replace those below
    // How the command line dropped the distilled entry below, or empty.
    std::string dropped_;
};

}  // namespace

std::unique_ptr<RecordReader> adapter_record_reader() {
    return std::make_unique<AdapterRecordReader>();
}

void adapter_window_spelling(text::Value& layer) {
    text::Value* records = layer.find("adapters"_option);
    if (records == nullptr || !records->is(Kind::array)) {
        return;
    }
    for (text::Value& record : records->items()) {
        for (const std::string_view member :
             {"sigma_window", "stage1_sigma_window", "stage2_sigma_window"}) {
            text::Value* window = record.find(member);
            if (window == nullptr || !window->is(Kind::string)) {
                continue;
            }
            try {
                *window = text::Value::from_string(
                    kinomtl::ltx2::sigma_window_text(kinomtl::ltx2::parse_sigma_window(
                        window->as_string(), kinomtl::ltx2::BandValue::strength)));
            } catch (const Error&) {
                // Refused where the record is admitted, as given.
            }
        }
    }
}

void admit_adapter_member(const Admission& a, std::string_view name, const text::Value& value,
                          const std::string& where) {
    if (name == "path") {
        if (!value.is(Kind::string) || value.as_string().empty()) {
            refuse_value(a, where, "a nonempty path", value);
        }
        admit_leading_tilde(a, where, value);
    } else if (name == "name") {
        if (!value.is(Kind::string) || !known_choice(value.as_string())) {
            const std::vector<std::string> keywords = known_keywords();
            fail(a, where + " takes a known adapter's keyword, " + text::either(keywords) +
                        ", not " + text::shown_value(value) +
                        (value.is(Kind::string) ? text::did_you_mean(value.as_string(), keywords)
                                                : std::string()));
        }
    } else if (name == "strength" || name == "stage1_strength" || name == "stage2_strength") {
        if ((!value.is(Kind::real) && !value.is(Kind::integer)) ||
            !std::isfinite(value.as_real())) {
            refuse_value(a, where, "a finite number", value);
        }
    } else if (name == "exclude" || name == "include") {
        if (!value.is(Kind::array)) {
            refuse_value(a, where, "an array of target terms", value);
        }
        std::vector<std::string> terms;
        for (const text::Value& item : value.items()) {
            if (!item.is(Kind::string)) {
                refuse_value(a, where, "an array of target terms", value);
            }
            terms.push_back(item.as_string());
        }
        try {
            kinomtl::ltx2::check_adapter_terms(terms);
        } catch (const Error& error) {
            fail(a, where + ": " + error.what());
        }
    } else if (name == "sigma_window" || name == "stage1_sigma_window" ||
               name == "stage2_sigma_window") {
        if (!value.is(Kind::string)) {
            refuse_value(a, where, "bands of noise levels such as \"0.909375:0\"", value);
        }
        try {
            kinomtl::ltx2::parse_sigma_window(value.as_string(),
                                              kinomtl::ltx2::BandValue::strength);
        } catch (const Error& error) {
            fail(a, where + ": " + error.what());
        }
    } else if (name == "stage1_steps" || name == "stage2_steps") {
        const auto finite = [](const text::Value& item) {
            return (item.is(Kind::real) || item.is(Kind::integer)) && std::isfinite(item.as_real());
        };
        if (!value.is(Kind::array) || value.items().empty() ||
            !std::ranges::all_of(value.items(), finite)) {
            refuse_value(a, where,
                         "a strength for each of the stage's steps, finite numbers such as "
                         "[0, 0, 1, 1]",
                         value);
        }
    } else if (name == "distilled") {
        if (!value.is(Kind::boolean)) {
            refuse_value(a, where, "a boolean", value);
        }
    } else {
        throw Error("LTX-2's adapter records take no member " + std::string(name));
    }
}

kinomtl::ltx2::AdapterSelection adapter_selection(const text::Value& record) {
    for (const auto& [name, value] : record.members()) {
        admit_adapter_member(Admission{}, name, value, name);
    }
    const text::Value* path = record.find("path");
    const std::string keyword = keyword_of(record);
    require(path != nullptr || !keyword.empty() || is_distilled(record),
            "an adapter entry needs a path or a known adapter's keyword, unless it is the "
            "distilled adapter");
    require(path == nullptr || keyword.empty(),
            "an adapter entry takes a path or a known adapter's name, not both");
    require(keyword.empty() || !is_distilled(record),
            "an adapter entry that names a known adapter, " + keyword +
                ", is not the distilled adapter, which the model files find");
    kinomtl::ltx2::AdapterSelection selection;
    if (path != nullptr) {
        selection.path = expand_user(path->as_string());
    }
    const KnownAdapter* known = keyword.empty() ? nullptr : known_choice(keyword)->adapter;
    selection.strength = strength_member(record, "strength").value_or(selection.strength);
    selection.stage1_strength = stage_strength(record, known, 1);
    selection.stage2_strength = stage_strength(record, known, 2);
    if (const text::Value* excluded = record.find("exclude")) {
        for (const text::Value& term : excluded->items()) {
            selection.exclude.push_back(term.as_string());
        }
    }
    if (const text::Value* included = record.find("include")) {
        for (const text::Value& term : included->items()) {
            selection.include.push_back(term.as_string());
        }
    }
    // A known adapter's own terms, for those the record does not give.
    if (known != nullptr) {
        if (record.find("exclude") == nullptr) {
            selection.exclude = known->exclude;
        }
        if (record.find("include") == nullptr) {
            selection.include = known->include;
        }
    }
    for (auto [name, window] : {std::pair{"sigma_window", &selection.sigma_window},
                                std::pair{"stage1_sigma_window", &selection.stage1_sigma_window},
                                std::pair{"stage2_sigma_window", &selection.stage2_sigma_window}}) {
        if (const text::Value* found = record.find(name)) {
            *window = kinomtl::ltx2::parse_sigma_window(found->as_string(),
                                                        kinomtl::ltx2::BandValue::strength);
        }
    }
    // Each stage's list of strengths, which a window of the stage's own may not stand beside.
    for (const StageByStep& stage : kByStep) {
        const text::Value* listed = record.find(stage.steps);
        if (listed == nullptr) {
            continue;
        }
        require(record.find(stage.window) == nullptr,
                std::string(stage.steps) + " and " + std::string(stage.window) +
                    " both set stage " + std::to_string(stage.stage) +
                    "'s strength by step; a stage takes a list of strengths or a window of its "
                    "own, not both");
        std::vector<double>& steps =
            stage.stage == 1 ? selection.stage1_steps : selection.stage2_steps;
        for (const text::Value& item : listed->items()) {
            steps.push_back(item.as_real());
        }
    }
    return selection;
}

std::vector<std::string> canonical_adapter_terms(std::span<const std::string> terms) {
    std::vector<std::string> out;
    for (const std::string& term : terms) {
        out.push_back(kinomtl::ltx2::canonical_adapter_term(term));
    }
    std::ranges::sort(out);
    const auto duplicates = std::ranges::unique(out);
    out.erase(duplicates.begin(), duplicates.end());
    return out;
}

bool is_distilled(const text::Value& record) { return marked(record, "distilled"); }

std::string keyword_of(const text::Value& record) {
    const text::Value* name = record.find("name");
    return name != nullptr && name->is(Kind::string) ? name->as_string() : std::string();
}

double adapter_record_strength(const text::Value& record, int stage) {
    const auto known = known_choice(keyword_of(record));
    return stage_strength(record, known ? known->adapter : nullptr, stage)
        .value_or(strength_member(record, "strength").value_or(1.0));
}

void apply_distilled(std::vector<kinomtl::ltx2::AdapterSelection>& adapters,
                     const DistilledEntry& entry, const kinomtl::ltx2::ModelFiles& files) {
    kinomtl::ltx2::AdapterSelection& distilled = adapters.at(entry.index);
    distilled.path = files.distilled_adapter;
    if (!entry.strength_given) {
        const double strength = kinomtl::ltx2::distilled_adapter_strength(files.generation);
        distilled.stage1_strength = distilled.stage1_strength.value_or(strength);
        distilled.stage2_strength = distilled.stage2_strength.value_or(strength);
    }
    // Another entry with the distilled adapter's file, whose strengths belong on the distilled
    // entry.
    for (std::size_t i = 0; i < adapters.size(); ++i) {
        std::error_code error;
        if (i != entry.index &&
            std::filesystem::equivalent(adapters[i].path, distilled.path, error)) {
            throw ConfigError("adapters[" + std::to_string(i) +
                              "] is the distilled adapter's file; remove it and set its strengths "
                              "on adapters[" +
                              std::to_string(entry.index) + "], the distilled adapter's entry");
        }
    }
}

}  // namespace kinomtl::config::ltx2
