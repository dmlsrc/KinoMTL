#include "config/admission.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <utility>

#include "config/generate_config.hpp"
#include "config/grammars.hpp"
#include "config/model.hpp"
#include "config/user_paths.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/onset.hpp"
#include "kinomtl/text/close_match.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/toml.hpp"
#include "kinomtl/text/unicode.hpp"
#include "kinomtl/text/value.hpp"
#include "kinomtl/text/write.hpp"

namespace kinomtl::config {

[[noreturn]] void fail(std::string_view source, const std::string& message) {
    throw ConfigError(source.empty() ? message : std::string(source) + ": " + message);
}

[[noreturn]] void fail(const Admission& a, const std::string& message) { fail(a.source, message); }

[[noreturn]] void refuse_value(const Admission& a, const std::string& where, std::string_view takes,
                               const text::Value& value) {
    fail(a, where + " takes " + std::string(takes) + ", not " + text::shown_value(value));
}

[[noreturn]] void unknown_field(const Admission& a, const std::string& where, std::string_view name,
                                const std::vector<std::string>& known) {
    fail(a, where + " names no option" +
                text::did_you_mean(name, known, where.substr(0, where.size() - name.size())));
}

[[noreturn]] void unknown_member(const Admission& a, const std::string& where,
                                 std::string_view name, const std::vector<std::string>& known) {
    fail(a, where + " has no member " + std::string(name) + text::did_you_mean(name, known));
}

void admit_leading_tilde(const Admission& a, const std::string& where, const text::Value& value) {
    if (!value.is(text::Value::Kind::string) || !keeps_leading_tilde(value.as_string())) {
        return;
    }
    const std::string& path = value.as_string();
    const std::string why =
        path == "~" || path.starts_with("~/")
            ? "HOME is not set"
            : text::shown("./" + path) + " names a file or folder beginning with ~";
    fail(a, where + " takes a path whose leading ~ expands, ~ or ~/ with HOME set, not " +
                text::shown_value(value) + "; " + why);
}

namespace {

// A seed's range, 0 to 2^64 - 1, as its refusals state it.
constexpr std::string_view kSeedTakes = "an integer from 0 to 18446744073709551615";

// An onset trim's values.
constexpr std::string_view kOnsetTakes =
    "\"auto\", \"off\", \"none\" or milliseconds of at least 0";

// What a number of `field` takes, its bounds included: "an integer of at least 1", "a finite
// number greater than 0", "a number from 0 to 1". A number is held finite, which bounds on both
// sides say and one or none does not.
std::string number_takes(const GenerateField& field, bool integer) {
    const std::optional<double>& low = field.minimum;
    const std::optional<double>& high = field.maximum;
    const std::string kind = integer ? "an integer" : low && high ? "a number" : "a finite number";
    if (low && high) {
        return field.exclusive_minimum
                   ? kind + " greater than " + text::shortest(*low) + " and at most " +
                         text::shortest(*high)
                   : kind + " from " + text::shortest(*low) + " to " + text::shortest(*high);
    }
    if (low) {
        return kind + (field.exclusive_minimum ? " greater than " : " of at least ") +
               text::shortest(*low);
    }
    if (high) {
        return kind + " of at most " + text::shortest(*high);
    }
    return kind;
}

// A field's choices as a message lists them, each a string as TOML spells one: "mlx" or
// "torch-mps".
std::string choices_takes(const std::vector<std::string>& choices) {
    std::vector<std::string> quoted;
    for (const std::string& choice : choices) {
        quoted.push_back(text::quoted(choice));
    }
    return text::either(quoted);
}

// A path and the endings it may take, in their order: "a path ending in .mp4".
std::string path_takes(const GenerateField& field) {
    std::vector<std::string> sorted = field.suffixes;
    std::sort(sorted.begin(), sorted.end());
    return sorted.empty() ? "a path" : "a path ending in " + text::either(sorted);
}

// A number's limits, finite and within its bounds, else refused as taking `takes`.
void check_limits(const Admission& a, const GenerateField& field, const std::string& where,
                  const text::Value& value, std::string_view takes) {
    const double x = value.as_real();
    bool admitted = std::isfinite(x);
    if (admitted && field.minimum) {
        admitted = field.exclusive_minimum ? x > *field.minimum : x >= *field.minimum;
    }
    if (admitted && field.maximum) {
        admitted = x <= *field.maximum;
    }
    if (!admitted) {
        refuse_value(a, where, takes, value);
    }
}

// The checks a scalar field adds to its type's: its model's, a sparse attention schedule's or dense
// layers' grammar, the model a configuration names, and a path's suffixes.
void check_field_rules(const Model& model, const Admission& a, const GenerateField& field,
                       const std::string& where, const text::Value& value) {
    const std::string_view path = field.path;
    model.check_value(a, field, where, value);
    const GrammarKind grammar = model.grammar_of(path).kind;
    if ((grammar == GrammarKind::sparse_attention_steps || grammar == GrammarKind::layer_ranges) &&
        value.is(VKind::string)) {
        // A step schedule or layer ranges: at least a character, then the grammar.
        if (value.as_string().empty()) {
            refuse_value(a, where, "a nonempty string", value);
        }
        try {
            if (grammar == GrammarKind::sparse_attention_steps) {
                parse_step_schedule(value.as_string());
            } else {
                parse_layer_ranges(value.as_string());
            }
        } catch (const GrammarError& error) {
            fail(a, where + ": " + error.message);
        }
    }
    if (path == "model"_option && value.is(VKind::string) && value.as_string() != model.name()) {
        refuse_value(a, where, text::quoted(model.name()), value);
    }
    // The final filename's extension, in ASCII lowercase, one of the field's suffixes.
    if (!field.suffixes.empty() && value.is(VKind::string)) {
        const std::string suffix =
            text::ascii_lower(std::filesystem::path(value.as_string()).extension().string());
        if (std::find(field.suffixes.begin(), field.suffixes.end(), suffix) ==
            field.suffixes.end()) {
            refuse_value(a, where, path_takes(field), value);
        }
    }
}

// A seed from 0 to 2^64 - 1: an integer, or its digits as a string, as TOML holds a seed past
// 2^63 - 1 and as the command line gives one.
void admit_seed(const Admission& a, const text::Value& value, const std::string& where) {
    constexpr __int128 most = (static_cast<__int128>(1) << 64) - 1;
    const bool admitted =
        value.is(VKind::integer)  ? value.as_integer() >= 0 && value.as_integer() <= most
        : value.is(VKind::string) ? text::unsigned_text(value.as_string()).has_value()
                                  : false;
    if (!admitted) {
        refuse_value(a, where, kSeedTakes, value);
    }
}

}  // namespace

// audio_onset_trim: a number spelled as its string, then auto, off, none or milliseconds.
std::string onset_text(const Admission& a, const text::Value& value, const std::string& where) {
    std::string text;
    if (value.is(VKind::integer)) {
        text = text::decimal(value.as_integer());
    } else if (value.is(VKind::real)) {
        const double d = value.as_real();
        text = std::isfinite(d) && d == std::floor(d) ? text::decimal(static_cast<__int128>(d))
                                                      : text::toml_float(d);
    } else if (value.is(VKind::string)) {
        text = value.as_string();
    } else {
        refuse_value(a, where, kOnsetTakes, value);
    }
    try {
        OnsetTrim::parse(text);
    } catch (const Error&) {
        refuse_value(a, where, kOnsetTakes, value);
    }
    return text;
}

namespace {

// A record collection: an array of tables, each giving only the schema's members and each member
// the schema requires, in its order, each admitted as the model takes it.
void admit_records(const Model& model, const Admission& a, const GenerateField& field,
                   const text::Value& value, const std::string& where) {
    if (!value.is(VKind::array)) {
        refuse_value(a, where, takes_text(model, field), value);
    }
    std::vector<std::string> known = field.record_members;
    std::sort(known.begin(), known.end());
    for (std::size_t i = 0; i < value.items().size(); ++i) {
        const text::Value& item = value.items()[i];
        const std::string at = where + "[" + std::to_string(i) + "]";
        if (!item.is(VKind::table)) {
            refuse_value(a, at, "a table", item);
        }
        for (const auto& [key, member] : item.members()) {
            if (!std::binary_search(known.begin(), known.end(), key)) {
                unknown_member(a, at, key, known);
            }
        }
        for (const std::string& name : field.record_required) {
            if (item.find(name) == nullptr) {
                fail(a, at + " needs " + name);
            }
        }
        for (const std::string& name : field.record_members) {
            if (const text::Value* member = item.find(name)) {
                admit_record_member(model, a, field, name, *member, at + "." + name);
            }
        }
    }
}

void admit_scalar(const Model& model, const Admission& a, const GenerateField& field,
                  FieldType type, const text::Value& value, const std::string& where) {
    switch (type) {
        case FieldType::boolean:
            if (!value.is(VKind::boolean)) {
                refuse_value(a, where, takes_text(model, field), value);
            }
            break;
        case FieldType::integer:
            if (!value.is(VKind::integer)) {
                refuse_value(a, where, takes_text(model, field), value);
            }
            check_limits(a, field, where, value, takes_text(model, field));
            break;
        case FieldType::number:
            if (field.fraction && value.is(VKind::string) &&
                text::fraction_text(value.as_string())) {
                break;  // KinoMTL's own spelling of a rate, N/D, in any layer
            }
            if (!value.is(VKind::integer) && !value.is(VKind::real)) {
                refuse_value(a, where, takes_text(model, field), value);
            }
            check_limits(a, field, where, value, takes_text(model, field));
            break;
        case FieldType::text:
            if (!value.is(VKind::string)) {
                refuse_value(a, where, takes_text(model, field), value);
            }
            break;
        case FieldType::path:
            if (!value.is(VKind::string) || value.as_string().empty()) {
                refuse_value(a, where, takes_text(model, field), value);
            }
            admit_leading_tilde(a, where, value);
            break;
        case FieldType::choice:
        case FieldType::text_choice:
            if (!value.is(VKind::string) || std::find(field.choices.begin(), field.choices.end(),
                                                      value.as_string()) == field.choices.end()) {
                refuse_value(a, where, choices_takes(field.choices), value);
            }
            break;
        case FieldType::choice_or_number:
        case FieldType::choice_or_integer: {
            const bool integer = type == FieldType::choice_or_integer;
            if (value.is(VKind::string)) {
                if (std::find(field.choices.begin(), field.choices.end(), value.as_string()) ==
                    field.choices.end()) {
                    refuse_value(a, where, takes_text(model, field), value);
                }
                break;
            }
            if (!value.is(VKind::integer) && (integer || !value.is(VKind::real))) {
                refuse_value(a, where, takes_text(model, field), value);
            }
            check_limits(a, field, where, value, takes_text(model, field));
            break;
        }
        default:
            break;
    }
    check_field_rules(model, a, field, where, value);
}

}  // namespace

std::string takes_text(const Model& model, const GenerateField& field) {
    if (field.path == "model"_option) {
        return text::quoted(model.name());
    }
    switch (field.type) {
        case FieldType::boolean:
            return "true or false";
        case FieldType::integer:
            return number_takes(field, true);
        case FieldType::number:
            return number_takes(field, false) +
                   (field.fraction ? " or a fraction such as \"24000/1001\"" : "");
        case FieldType::text:
            return "a string";
        case FieldType::path:
            return path_takes(field);
        case FieldType::choice:
        case FieldType::text_choice:
            return choices_takes(field.choices);
        case FieldType::integers:
            return "an array of integers";
        case FieldType::numbers:
            return "an array of numbers";
        case FieldType::texts:
            return "an array of strings";
        case FieldType::seed:
            return std::string(kSeedTakes);
        case FieldType::seeds:
            return "an array of at least one seed";
        case FieldType::onset_trim:
            return std::string(kOnsetTakes);
        case FieldType::images:
        case FieldType::adapters:
            return "an array of tables";
        case FieldType::choice_or_number:
            return choices_takes(field.choices) + ", or " + number_takes(field, false);
        case FieldType::choice_or_integer:
            return choices_takes(field.choices) + ", or " + number_takes(field, true);
    }
    return "a value";
}

void admit_record_member(const Model& model, const Admission& a, const GenerateField& field,
                         std::string_view name, const text::Value& member,
                         const std::string& where) {
    if (model.parts().admit_record_member == nullptr) {
        throw Error(model.name() + " admits no record of " + field.path);
    }
    model.parts().admit_record_member(a, field, name, member, where);
}

void admit_value(const Model& model, const Admission& a, const GenerateField& field,
                 const text::Value& value, const std::string& where) {
    switch (field.type) {
        case FieldType::integers:
        case FieldType::numbers:
        case FieldType::texts: {
            const bool integers = field.type == FieldType::integers;
            const bool texts = field.type == FieldType::texts;
            if (!value.is(VKind::array)) {
                refuse_value(a, where, takes_text(model, field), value);
            }
            const std::vector<text::Value>& items = value.items();
            for (std::size_t i = 0; i < items.size(); ++i) {
                const std::string at = where + "[" + std::to_string(i) + "]";
                const text::Value& item = items[i];
                if (texts) {
                    if (!item.is(VKind::string)) {
                        refuse_value(a, at, "a string", item);
                    }
                    continue;
                }
                if (!item.is(VKind::integer) && (integers || !item.is(VKind::real))) {
                    refuse_value(a, at, number_takes(field, integers), item);
                }
                check_limits(a, field, at, item, number_takes(field, integers));
            }
            if (model.grammar_of(field.path).kind == GrammarKind::sigma_schedule &&
                !items.empty()) {
                std::vector<double> numbers;
                for (const text::Value& item : items) {
                    numbers.push_back(item.as_real());
                }
                try {
                    check_sigma_schedule(numbers);
                } catch (const GrammarError& error) {
                    fail(a, where + ": " + error.message);
                }
            }
            model.check_value(a, field, where, value);
            break;
        }
        case FieldType::seed:
            admit_seed(a, value, where);
            break;
        case FieldType::seeds:
            if (!value.is(VKind::array) || value.items().empty()) {
                refuse_value(a, where, takes_text(model, field), value);
            }
            for (std::size_t i = 0; i < value.items().size(); ++i) {
                admit_seed(a, value.items()[i], where + "[" + std::to_string(i) + "]");
            }
            break;
        case FieldType::onset_trim:
            onset_text(a, value, where);
            break;
        case FieldType::images:
        case FieldType::adapters:
            admit_records(model, a, field, value, where);
            break;
        default:
            admit_scalar(model, a, field, field.type, value, where);
    }
}

// A fixed field given another value than KinoMTL's, or one KinoMTL takes only absent.
void check_fixed(const Admission& a, const GenerateField& field, const text::Value& value,
                 const std::string& where) {
    if (field.support != FieldSupport::one_value) {
        return;
    }
    if (field.fixed.empty()) {
        fail(a, where + " is not implemented: " + std::string(field.reason));
    }
    const text::Value expected =
        text::from_toml(*text::parse_toml("v = " + std::string(field.fixed)).find("v"));
    const bool numbers = (expected.is(VKind::integer) || expected.is(VKind::real)) &&
                         (value.is(VKind::integer) || value.is(VKind::real));
    const bool same = numbers ? expected.as_real() == value.as_real() : expected == value;
    if (!same) {
        fail(a, where + " = " + text::dump_value(value, false, true) + " is not implemented: " +
                    std::string(field.reason) + "; it takes " + std::string(field.fixed));
    }
}

void skip_unknown_keys(const Model& model, const Admission& a, text::Value& layer,
                       std::vector<std::string>& warnings) {
    std::vector<std::string> unknown;
    for (const auto& [key, value] : layer.members()) {
        if (model.find_field(key) == nullptr) {
            unknown.push_back(key);
        }
    }
    for (const std::string& key : unknown) {
        std::string warning = std::string(a.source) + ": skipped " + key;
        if (layer.find(key)->is(VKind::table)) {
            warning += ", a table: every option is a top-level key";
        } else {
            warning += ", which names no option" + text::did_you_mean(key, model.names());
        }
        warnings.push_back(std::move(warning));
        layer.erase(key);
    }
}

void admit_layer(const Model& model, const Admission& a, const text::Value& layer) {
    for (const auto& [key, value] : layer.members()) {
        const GenerateField* field = model.find_field(key);
        if (field == nullptr && value.is(VKind::table)) {
            fail(a, key + " is a table, and every option is a top-level key");
        }
        if (field == nullptr) {
            unknown_field(a, key, key, model.names());
        }
        if (value.is(VKind::null)) {
            continue;
        }
        admit_value(model, a, *field, value, key);
    }
}

}  // namespace kinomtl::config
