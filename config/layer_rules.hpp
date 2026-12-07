// Layer rules, in their phases: each layer prepared before the layers merge by its model's rules
// (config/model.hpp) and the schema's implications, such as save-all setting its sidecars; the
// shared rules, which a model lists among its own; and the effective values the merged layers
// leave.
#pragma once

#include <set>
#include <span>
#include <string_view>
#include <vector>

#include "config/admission.hpp"
#include "config/model.hpp"

namespace kinomtl::config {

// The shared rules, which name a prompt's, a seed's and an output's options, each declaring the
// names it reads and writes: a model that lists one is held to them (self_check.hpp).

// source: prompt_file read into prompt.
void prompt_file_rule(const Admission& a, text::Value& layer);

// before implications: seed against seeds, the one given clearing the other.
void seed_selection(text::Value& layer);

// after implications: a directory, prefix or suffix without a path clears a lower layer's path,
// so that the generated name they shape is the run's.
void output_selection(text::Value& layer);

// Refuse simultaneous naming choices in the layer that selects the final output.
void refuse_output_conflict(const Admission& a, const text::Value& layer);

// Keep only the selected naming options when storing a configuration.
void drop_inactive_output_naming(text::Value& values);

// The paths a shared rule reads and writes; none for any other rule, a model's own, whose code
// names its paths. And every path the shared rules declare.
std::span<const std::string_view> shared_rule_paths(SourceRule rule);
std::span<const std::string_view> shared_rule_paths(LayerRule rule);
std::vector<std::string_view> shared_rules_paths();

// One input layer prepared by `model`'s rules in their phases, once every layer is admitted, each
// refusal under `a`'s source; a run's already composed configuration, before it is saved,
// by the pure rules alone, without `sources`. `implied`, when given, gets the paths save-all set,
// which a printed configuration leaves out. `below`, the layers under an input layer merged, is
// what its stack rules read; null for a composed configuration.
void apply_rules(const Model& model, const Admission& a, text::Value& layer,
                 std::set<std::string>* implied = nullptr, bool sources = true,
                 const text::Value* below = nullptr);

// The merged values' effective rules: the model's, then, as each field's serialization says, a
// value left out when it is cleared and text stripped of its ends.
text::Value effective_values(const Model& model, const text::Value& intent);

}  // namespace kinomtl::config
