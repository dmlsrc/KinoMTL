// --set: ordered assignments over the composed layers: their target paths and values read,
// admitted, and applied, a record collection's items by index.
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

#include "kinomtl/text/value.hpp"

namespace kinomtl::config {

class Model;

struct Target {
    std::string option;
    std::optional<std::size_t> index;
    std::string member;
};

std::string format_target(const Target& target);

// parse_config_value: the text as a TOML value, or as itself when it is none.
text::Value parse_config_value(std::string_view text);

struct Assignment {
    Target target;
    text::Value value;
    int ordinal = 0;
};

// parse_set_argument: NAME=VALUE, an option's value; NAME[N]=VALUE, a record's; or
// NAME[N].MEMBER=VALUE, a record's member.
Assignment parse_set_argument(std::string_view argument, int ordinal);

// An assignment admitted on its own for `model`, as "--set #N"; an index reaches only a record of
// a collection or one of its members.
void admit_assignment(const Model& model, const Assignment& s);

// Replace an option, one existing record, or one of that record's members.
void assign(text::Value& values, const Target& target, const text::Value& value);

// Remove a flat option.
void erase_at(text::Value& root, std::string_view name);

}  // namespace kinomtl::config
