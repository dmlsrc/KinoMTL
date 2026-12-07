// A field's default as a configuration value, and a value in its field's type.
#pragma once

#include <cstdint>

#include "config/field.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config {

// A field's record value, typed: a number as a float, a path as expand_user spells it, a seed
// as an integer.
text::Value typed(const GenerateField& field, const text::Value& value);

text::Value default_of(const GenerateField& field);

// A seed's value, an integer or its decimal string, as the seed type admits it.
std::uint64_t seed_of(const text::Value& value);

}  // namespace kinomtl::config
