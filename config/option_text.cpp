#include "config/option_text.hpp"

#include <algorithm>
#include <filesystem>
#include <limits>
#include <utility>

#include "config/grammars.hpp"
#include "config/model.hpp"
#include "config/user_paths.hpp"
#include "kinomtl/text/close_match.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::config {

namespace {

[[noreturn]] void refuse(std::string_view takes, std::string_view text) {
    throw OptionTextError("takes " + std::string(takes) + ", not " + text::shown(text));
}

// What an integer that does not read takes: an integer, or one in 64 bits when the text is
// decimal digits too many for them.
std::string integer_range(std::string_view text) {
    std::string_view digits = text;
    if (digits.starts_with('-')) {
        digits.remove_prefix(1);
    }
    const bool decimal =
        !digits.empty() && std::all_of(digits.begin(), digits.end(), text::ascii_digit);
    return decimal ? "an integer from " + std::to_string(std::numeric_limits<std::int64_t>::min()) +
                         " to " + std::to_string(std::numeric_limits<std::int64_t>::max())
                   : "an integer";
}

// An integer, a number or a text: one value of a list, or an option's own.
text::Value scalar(FieldType type, std::string_view text, bool fraction = false) {
    switch (type) {
        case FieldType::integer:
            if (const std::optional<std::int64_t> n = text::integer_text(text)) {
                return text::Value::from_integer(*n);
            }
            refuse(integer_range(text), text);
        case FieldType::number:
            if (const std::optional<double> x = text::number_text(text)) {
                return text::Value::from_real(*x);
            }
            if (fraction && text::fraction_text(text)) {
                return text::Value::from_string(text);  // a frame rate as N/D
            }
            refuse(fraction ? "a number or a fraction N/D" : "a number", text);
        default:
            return text::Value::from_string(text);
    }
}

}  // namespace

std::vector<std::uint64_t> seeds_text(std::string_view text) {
    std::vector<std::uint64_t> seeds;
    for (const std::string_view part : text::split_commas(text)) {
        const std::optional<std::uint64_t> seed = text::unsigned_text(part);
        if (!seed) {
            refuse("an integer from 0 to " +
                       std::to_string(std::numeric_limits<std::uint64_t>::max()) +
                       ", or several separated by commas",
                   text);
        }
        seeds.push_back(*seed);
    }
    return seeds;
}

bool boolean_text(std::string_view text) {
    if (text == "true" || text == "1") {
        return true;
    }
    if (text == "false" || text == "0") {
        return false;
    }
    refuse("true, false, 1 or 0", text);
}

text::Value option_text_value(const Model& model, const GenerateField& field,
                              std::string_view text) {
    switch (model.grammar_of(field.path).kind) {
        case GrammarKind::sigma_schedule: {
            std::vector<text::Value> items;
            for (const double sigma : parse_sigmas(text)) {
                items.push_back(text::Value::from_real(sigma));
            }
            return text::Value::make_array(std::move(items));
        }
        case GrammarKind::adapter_step_strengths: {
            std::vector<text::Value> items;
            for (const double strength : parse_adapter_step_strengths(text)) {
                items.push_back(text::Value::from_real(strength));
            }
            return text::Value::make_array(std::move(items));
        }
        case GrammarKind::sparse_attention_steps:
            return text::Value::from_string(canonical_step_schedule(text));
        case GrammarKind::layer_ranges:
            return text::Value::from_string(canonical_layer_ranges(text));
        case GrammarKind::none:
            break;
    }
    switch (field.type) {
        case FieldType::integer:
        case FieldType::number:
            return scalar(field.type, text, field.fraction);
        case FieldType::boolean:
            return text::Value::from_bool(boolean_text(text));
        case FieldType::path: {
            // The path as given, its leading ~ expanded where the option says so.
            const std::filesystem::path path(text);
            return text::Value::from_string(
                (field.expand_home ? expand_user(path) : path).string());
        }
        case FieldType::choice:
        case FieldType::text_choice: {
            if (std::find(field.choices.begin(), field.choices.end(), text) !=
                field.choices.end()) {
                return text::Value::from_string(text);
            }
            throw OptionTextError("takes " + text::either(field.choices) + ", not " +
                                  text::shown(text) + text::did_you_mean(text, field.choices));
        }
        case FieldType::choice_or_number:
        case FieldType::choice_or_integer: {
            // A choice as spelled, else a number, or an integer, which admission bounds.
            if (std::find(field.choices.begin(), field.choices.end(), text) !=
                field.choices.end()) {
                return text::Value::from_string(text);
            }
            const bool integer = field.type == FieldType::choice_or_integer;
            if (integer) {
                if (const std::optional<std::int64_t> n = text::integer_text(text)) {
                    return text::Value::from_integer(*n);
                }
            } else if (const std::optional<double> x = text::number_text(text)) {
                return text::Value::from_real(*x);
            }
            throw OptionTextError("takes " + text::either(field.choices) + ", or " +
                                  (integer ? "an integer" : "a number") + ", not " +
                                  text::shown(text) + text::did_you_mean(text, field.choices));
        }
        case FieldType::seed: {
            const std::optional<std::uint64_t> seed = text::unsigned_text(text);
            if (!seed) {
                refuse("an integer from 0 to " +
                           std::to_string(std::numeric_limits<std::uint64_t>::max()),
                       text);
            }
            return text::Value::from_integer(*seed);
        }
        case FieldType::seeds: {
            const std::vector<std::uint64_t> seeds = seeds_text(text);
            std::vector<text::Value> items;
            for (const std::uint64_t seed : seeds) {
                items.push_back(text::Value::from_integer(seed));
            }
            return text::Value::make_array(std::move(items));
        }
        case FieldType::integers:
        case FieldType::numbers:
        case FieldType::texts: {
            const FieldType item = field.type == FieldType::integers  ? FieldType::integer
                                   : field.type == FieldType::numbers ? FieldType::number
                                                                      : FieldType::text;
            std::vector<text::Value> items;
            if (!text.empty()) {
                for (const std::string_view part : text::split_commas(text)) {
                    try {
                        items.push_back(scalar(item, part));
                    } catch (const OptionTextError&) {
                        refuse(item == FieldType::integer ? "integers separated by commas"
                                                          : "numbers separated by commas",
                               text);
                    }
                }
            }
            return text::Value::make_array(std::move(items));
        }
        default:
            return text::Value::from_string(text);
    }
}

}  // namespace kinomtl::config
