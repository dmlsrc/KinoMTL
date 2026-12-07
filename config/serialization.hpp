// Saved values use Unicode strings. A byte string that is not UTF-8 is stored as the reserved
// one-member table {"$bytes": "hex digits"}, in both JSON run logs and TOML configurations.
// TOML uses {"$clear": true} for a layer clear that must be written explicitly.
#pragma once

#include <string_view>

#include "kinomtl/text/value.hpp"

namespace kinomtl::config {

struct GenerateConfiguration;

inline constexpr std::string_view kRunFormat = "kinomtl.run.v4";

// Recurses through arrays and tables. Encoding refuses an ordinary table with a reserved key;
// decoding refuses a malformed tag. Neither changes numeric values or valid Unicode strings.
text::Value encode_stored_values(text::Value value);
text::Value decode_stored_values(text::Value value);

// Prepare TOML assignments for a composed configuration. Omit inactive generated naming values,
// preserve authored clears, and omit a rule's clear when replay over the same lower layers leaves
// its option unset.
text::Value encode_config_values(const GenerateConfiguration& configuration, text::Value values);

}  // namespace kinomtl::config
