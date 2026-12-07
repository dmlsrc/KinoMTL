// The self-check. Data has no compiler, so the option names the code a model runs uses are checked
// against the model's declarations when the model reads them (model.hpp, Model), and in the core
// suite: each name one of the model's options. The build lists the names the code writes
// "NAME"_option (cmake/config_names.cmake) by who runs it: the generic code in config/ and cli/,
// which every model runs and which names only options every model shares; the shared rules
// (config/layer_rules.hpp), whose declared names hold the models that list them, and which name
// none they do not declare; and each model's own code, in config/MODEL/.
#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "config/model.hpp"
#include "config/schema_reader.hpp"

namespace kinomtl::config {

// The paths the build lists, each sorted: the generic code's; the shared rules' code's; and a
// model's own code's, none for a model without a directory in config/.
std::span<const std::string_view> generic_named_paths();
std::span<const std::string_view> shared_rule_named_paths();
std::span<const std::string_view> model_named_paths(std::string_view model);

// The paths the code `model` runs names: the generic code's, its own code's, and those each shared
// rule its parts list declares.
std::vector<std::string_view> named_paths(const std::string& model,
                                          const ModelConfiguration& parts);

// Throws kinomtl::Error naming each of `paths` that is not one of `schema`'s options.
void check_names(const ModelSchema& schema, std::span<const std::string_view> paths);

// Throws kinomtl::Error naming each option the generic code names that is the model's own rather
// than one every model shares.
void check_generic_names(const ModelSchema& schema);

// Throws kinomtl::Error naming each path the shared rules' code names that no shared rule
// declares.
void check_shared_rules();

}  // namespace kinomtl::config
