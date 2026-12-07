// The restart selection: the restart request chosen from the layers; and the values the record
// rules read, a default for one unset.
#pragma once

#include <filesystem>
#include <optional>
#include <string_view>
#include <vector>

#include "config/environment.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config {

class Model;

// The options of a restart request: the shared `restart`, the run log, and the model's own
// (ModelConfiguration::restart_options).
std::vector<std::string_view> restart_option_names(const Model& model);

// restart_selection: the restart options merged from the layers, a later layer's winning, which the
// model reads as its restart request (config/model.hpp, read_restart); options without the run log
// are no request when the environment alone gave them, a variable left in a shell that would
// otherwise fail every later run, and are refused otherwise.
std::optional<text::Value> restart_selection(const Model& model,
                                             const std::filesystem::path& config_file,
                                             EnvironmentLayer& environment, const text::Value& file,
                                             const text::Value& command_line,
                                             const text::Value& set);

// A field's effective value, or `model`'s default for it. Throws kinomtl::Error for a path that
// names none of the model's fields.
text::Value value_or_default(const Model& model, const text::Value& values, std::string_view path);

bool nonempty(const text::Value& value);

}  // namespace kinomtl::config
