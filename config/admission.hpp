// Admission: each layer's values checked against the schema, their types, limits, grammars and
// names, with its messages, and a fixed field held to KinoMTL's one value.
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "config/field.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config {

class Model;

// The command line's layer, as messages name it.
inline constexpr std::string_view kCommandLine = "command line";

[[noreturn]] void fail(std::string_view source, const std::string& message);

// Where a layer's values come from, as its messages name it before a colon: a file, the command
// line, --set, the saved configuration, the environment, or one environment variable.
struct Admission {
    std::string_view source;
};

[[noreturn]] void fail(const Admission& a, const std::string& message);

// A value refused: "WHERE takes TAKES, not VALUE", WHERE the option's name, or its item's or
// member's as --set spells it, such as images[0].strength, and the value as TOML spells it.
[[noreturn]] void refuse_value(const Admission& a, const std::string& where, std::string_view takes,
                               const text::Value& value);

// What `model`'s option `field` takes, as its refusals say and the starter shows it: "true or
// false", "an integer of at least 1", "\"mlx\" or \"torch-mps\"", "a path ending in .mp4", and the
// model's own name for `model`. A model's rules may hold a value to more, which their refusals say.
std::string takes_text(const Model& model, const GenerateField& field);

// A name no option has: "WHERE names no option", WHERE the name as given, with the closest of
// `known`, the model's names, suggested.
[[noreturn]] void unknown_field(const Admission& a, const std::string& where, std::string_view name,
                                const std::vector<std::string>& known);

// A member no record has: "WHERE has no member NAME", WHERE the record, with the closest of
// `known`, the record's members, suggested.
[[noreturn]] void unknown_member(const Admission& a, const std::string& where,
                                 std::string_view name, const std::vector<std::string>& known);

// A path whose leading ~ would stay as given (keeps_leading_tilde) refused, since it would name a
// file or folder beginning with ~ in the working directory, where a person meant a home folder;
// ./~name names one on purpose.
void admit_leading_tilde(const Admission& a, const std::string& where, const text::Value& value);

// audio_onset_trim: a number spelled as its string, then auto, off, none or milliseconds.
std::string onset_text(const Admission& a, const text::Value& value, const std::string& where);

// One member of `model`'s record collection `field`, admitted as the model takes it
// (ModelConfiguration::admit_record_member). Throws kinomtl::Error for a model that admits none.
void admit_record_member(const Model& model, const Admission& a, const GenerateField& field,
                         std::string_view name, const text::Value& member,
                         const std::string& where);

// A value admitted for `model`'s field, as its type, limits and grammar take it.
void admit_value(const Model& model, const Admission& a, const GenerateField& field,
                 const text::Value& value, const std::string& where);

// A fixed field given another value than KinoMTL's, or one KinoMTL takes only absent.
void check_fixed(const Admission& a, const GenerateField& field, const text::Value& value,
                 const std::string& where);

// A layer's keys that name no option, each removed with a warning, as unknown_keys = "warn" takes
// them: "c.toml: skipped widht, which names no option; did you mean width?", or for a table,
// "c.toml: skipped generate, a table: every option is a top-level key". admit_layer refuses each.
void skip_unknown_keys(const Model& model, const Admission& a, text::Value& layer,
                       std::vector<std::string>& warnings);

// A layer's values, each a top-level key that names one of `model`'s options, each admitted; a
// table, which names no option, refused as one.
void admit_layer(const Model& model, const Admission& a, const text::Value& layer);

}  // namespace kinomtl::config
