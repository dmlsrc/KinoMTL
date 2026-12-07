// `kinomtl config`, the configuration utilities: `config init` writes a model's annotated starter
// configuration to a new file, and `config inspect` prints its fields as JSON.
#pragma once

#include <span>
#include <string_view>

#include "kinomtl/leftovers.hpp"

namespace kinomtl::runner {

// Runs `config` with `arguments`, those after it, and returns the exit status. Prints the help for
// -h or --help; throws cli::UsageError for arguments it refuses.
int config_command(std::span<const std::string_view> arguments, Leftovers* leftovers);

}  // namespace kinomtl::runner
