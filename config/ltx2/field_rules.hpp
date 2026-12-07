// LTX-2's field rules: the checks its fields add to their types, with their messages, and the value
// grammar each field takes.
#pragma once

#include <span>
#include <string>
#include <string_view>

#include "config/admission.hpp"
#include "config/field.hpp"
#include "config/grammars.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// A two-stage resolution in 64s, frames 8k + 1, the draft's 8, 4 or 2 steps and the refine's 3 or
// 1, the VAE tiles on their grids, and a frames file's path naming a file.
void check_value(const Admission& a, const GenerateField& field, const std::string& where,
                 const text::Value& value);

// Each stage's sigma schedule, adapter step strengths, sparse attention steps, and dense layers.
FieldGrammar grammar_of(std::string_view path);

// The mutually exclusive timing fields for the stage's selected adapter.
std::span<const std::string_view> stage_adapter_timing_options(int stage);

// The timing field set for this stage, or empty. Throws ConfigError for competing forms.
std::string_view stage_adapter_timing_option(const text::Value& values, int stage);

// Normalize admitted stage adapter windows to inclusive high-to-low bands.
void stage_adapter_window_spelling(text::Value& layer);

}  // namespace kinomtl::config::ltx2
