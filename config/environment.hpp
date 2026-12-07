// The environment layer, the lowest: read from each option's variable, its text as the command
// line reads the option's type (option_text.hpp), a boolean as true, false, 1 or 0, a record
// collection as a TOML array of tables, as --set gives one, and an empty variable as unset.
#pragma once

#include <functional>
#include <map>
#include <string>
#include <vector>

#include "kinomtl/text/value.hpp"

namespace kinomtl::config {

class Model;

struct EnvironmentLayer {
    text::Value values;
    std::map<std::string, std::string, std::less<>> variables;  // each path's variable
};

// `model`'s environment layer: an unknown variable with the shared prefix or the model's refused,
// the closest known one suggested, or with `skip_unknown` (unknown_keys = "warn") skipped with a
// warning added to `warnings`; another model's variables left alone; each option from its variable
// when it is set and not empty, read and admitted, a refusal naming the variable.
EnvironmentLayer read_environment(const Model& model, bool skip_unknown,
                                  std::vector<std::string>& warnings);

}  // namespace kinomtl::config
