// The bootstrap: the configuration file --config names, read as TOML into its layer, and the model
// it, --model and --set select, checked against those KinoMTL runs (model.hpp's catalog).
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "kinomtl/text/value.hpp"

namespace kinomtl::config {

// The bootstrap's selection, read from the command line before the rest: --config and --model,
// each the last given, and each --set.
struct Selection {
    std::optional<std::string> config;
    std::optional<std::string> model;
    std::vector<std::string> sets;  // each --set, in order
};

// --config's file and its values, and the model the invocation selects.
struct Bootstrap {
    std::filesystem::path config_file;  // as given, "." for an empty one; empty without --config
    text::Value file;
    std::string model;          // "ltx2"
    bool model_chosen = false;  // by the file, --model or --set, not by default
};

// The file read, its ~ expanded, and the model selected: the file's, then --model's, then a --set
// of model, LTX-2's when none chooses one, by name alone: no model's schema is read. Throws
// ConfigError for a file it cannot read or that is not TOML, and for a model it does not know or
// KinoMTL's catalog lacks.
Bootstrap read_bootstrap(const Selection& selection);

}  // namespace kinomtl::config
