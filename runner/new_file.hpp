// A configuration file written new, the configuration --save-config saves and the starter
// `config init` writes: created only where nothing is, written whole, and removed after a failure,
// or by the run's leftovers host after a signal.
#pragma once

#include <filesystem>
#include <string_view>

#include "kinomtl/leftovers.hpp"

namespace kinomtl::runner {

// Writes `text` to `destination`, a new file. Refuses a path where anything is, a dangling link
// included, and reports a failure, on stderr for `operation`, such as "config init": "kinomtl:
// config init refused: output already exists: PATH; choose another path or remove the existing
// file", or "kinomtl: config init failed for PATH: " and the error, such as "No such file
// or directory". Returns whether it wrote the file.
bool write_new_file(std::string_view operation, const std::filesystem::path& destination,
                    std::string_view text, Leftovers* leftovers);

}  // namespace kinomtl::runner
