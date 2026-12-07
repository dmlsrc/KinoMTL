#include "config/overrides.hpp"

#include <algorithm>
#include <utility>

#include "config/admission.hpp"
#include "config/generate_config.hpp"
#include "config/grammars.hpp"
#include "config/model.hpp"
#include "config/serialization.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/toml.hpp"
#include "kinomtl/text/unicode.hpp"
#include "kinomtl/text/value.hpp"
#include "kinomtl/text/write.hpp"

namespace kinomtl::config {

std::string format_target(const Target& target) {
    return target.option + (target.index ? "[" + std::to_string(*target.index) + "]" : "") +
           (target.member.empty() ? "" : "." + target.member);
}

namespace {

// A target: NAME, NAME[N] or NAME[N].MEMBER, each name [A-Za-z_][A-Za-z0-9_-]*; none for any
// other text.
std::optional<Target> parse_target_path(std::string_view text) {
    const std::string_view whole = text::ascii_trim(text);
    std::size_t i = 0;
    const auto letter = [](char c) {
        return c == '_' || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    };
    const auto name = [&]() -> std::optional<std::string> {
        const std::size_t start = i;
        if (i == whole.size() || !letter(whole[i])) {
            return std::nullopt;
        }
        while (i < whole.size() &&
               (letter(whole[i]) || text::ascii_digit(whole[i]) || whole[i] == '-')) {
            ++i;
        }
        return std::string(whole.substr(start, i - start));
    };
    Target path;
    const std::optional<std::string> option = name();
    if (!option) {
        return std::nullopt;
    }
    path.option = *option;
    if (i == whole.size()) {
        return path;
    }
    const std::size_t close = whole.find(']', i);
    const std::string_view digits = whole[i] != '[' || close == std::string_view::npos
                                        ? std::string_view()
                                        : whole.substr(i + 1, close - i - 1);
    if (digits.empty() || digits.size() > 18 ||
        !std::all_of(digits.begin(), digits.end(), text::ascii_digit)) {
        return std::nullopt;
    }
    path.index = static_cast<std::size_t>(std::stoull(std::string(digits)));
    i = close + 1;
    if (i == whole.size()) {
        return path;
    }
    if (whole[i] != '.') {
        return std::nullopt;
    }
    ++i;
    const std::optional<std::string> member = name();
    if (!member || i != whole.size()) {
        return std::nullopt;
    }
    path.member = *member;
    return path;
}

}  // namespace

// parse_config_value: the text as a TOML value, or as itself when it is none.
text::Value parse_config_value(std::string_view text) {
    text::Value value;
    try {
        value = text::from_toml(*text::parse_toml("value = " + std::string(text)).find("value"));
    } catch (const Error&) {
        return text::Value::from_string(text);
    }
    return decode_stored_values(std::move(value));
}

// parse_set_argument: TARGET=VALUE.
Assignment parse_set_argument(std::string_view argument, int ordinal) {
    const std::size_t equals = argument.find('=');
    const std::optional<Target> path = equals == std::string_view::npos
                                           ? std::nullopt
                                           : parse_target_path(argument.substr(0, equals));
    if (!path) {
        throw ConfigError("--set takes NAME=VALUE, NAME[N]=VALUE or NAME[N].MEMBER=VALUE, not " +
                          text::shown(argument));
    }
    Assignment assignment;
    assignment.target = *path;
    assignment.value = parse_config_value(argument.substr(equals + 1));
    assignment.ordinal = ordinal;
    return assignment;
}

// An assignment admitted on its own, as "--set #N"; an index reaches only a record of a
// collection or one of its members.
void admit_assignment(const Model& model, const Assignment& s) {
    const std::string source = "--set #" + std::to_string(s.ordinal);
    const Admission a{source};
    const std::string& name = s.target.option;
    if (!s.target.index) {
        text::Value layer;
        layer.set(name, s.value);
        admit_layer(model, a, layer);
        return;
    }
    const GenerateField* target = model.find_field(name);
    if (target == nullptr || target->record_item.empty()) {
        fail(a, format_target(s.target) + " names no option");
    }
    // The record's members, as the declaration names them, sorted for the messages.
    std::vector<std::string> known = target->record_members;
    std::sort(known.begin(), known.end());
    const std::string record = format_target({s.target.option, s.target.index, {}});
    if (!s.target.member.empty()) {
        const std::string& member = s.target.member;
        if (std::find(known.begin(), known.end(), member) == known.end()) {
            unknown_member(a, record, member, known);
        }
        admit_record_member(model, a, *target, member, s.value, record + "." + member);
        return;
    }
    if (!s.value.is(VKind::table)) {
        refuse_value(a, record, "a table", s.value);
    }
    for (const auto& [key, value] : s.value.members()) {
        if (std::find(known.begin(), known.end(), key) == known.end()) {
            unknown_member(a, record, key, known);
        }
    }
    for (const std::string& member : target->record_required) {
        if (s.value.find(member) == nullptr) {
            fail(a, record + " needs " + member);
        }
    }
    for (const auto& [key, value] : s.value.members()) {
        admit_record_member(model, a, *target, key, value, record + "." + key);
    }
}

void assign(text::Value& values, const Target& target, const text::Value& value) {
    if (!target.index) {
        values.set(target.option, value);
        return;
    }
    text::Value* collection = values.find(target.option);
    if (collection == nullptr || !collection->is(VKind::array) ||
        *target.index >= collection->items().size()) {
        throw GrammarError{target.option + " has no item " + std::to_string(*target.index)};
    }
    text::Value& item = collection->items()[*target.index];
    if (target.member.empty()) {
        item = value;
    } else {
        if (!item.is(VKind::table)) {
            throw GrammarError{format_target({target.option, target.index, {}}) + " is " +
                               text::shown_value(item) + ", not a table"};
        }
        item.set(target.member, value);
    }
}

void erase_at(text::Value& root, std::string_view name) { root.erase(name); }

}  // namespace kinomtl::config
