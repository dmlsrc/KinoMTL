// An option's value read from the text a command line or an environment variable gives it, by the
// option's type through the standard library: an integer or a number by std::from_chars, in ASCII,
// an optional minus and no spaces, plus sign or underscores; a boolean as true, false, 1 or 0; a
// choice as spelled; seeds and a list's items between commas; a path as user_paths.hpp spells it;
// and an option with a value grammar by the model's grammar.
#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

#include "config/field.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config {

class Model;

// Text an option's type does not read. Its message reads after the option's name: "takes an
// integer, not 7.5".
class OptionTextError : public Error {
   public:
    using Error::Error;
};

// Seeds between commas, each a decimal integer from 0 to 2^64 - 1. Throws OptionTextError for
// any other text.
std::vector<std::uint64_t> seeds_text(std::string_view text);

// TOML's true/false spellings, or 1/0 as environment variables often hold a switch.
bool boolean_text(std::string_view text);

// `text` as `field`'s value, read by `model`'s grammar for the field when it has one, else by the
// field's type: an integer, a number (a fraction N/D too, as text, for a field that takes one), a
// boolean (which the command line gives as flags instead), a choice among the field's, a path,
// seeds, or a list's items. Throws OptionTextError for text its type does not read, and
// GrammarError for text its grammar refuses.
text::Value option_text_value(const Model& model, const GenerateField& field,
                              std::string_view text);

}  // namespace kinomtl::config
