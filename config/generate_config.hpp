// `kinomtl`'s configuration: the composition of a model's invocation. The model the bootstrap
// selects (model.hpp) holds every field of its schema with its flags, type, default and limits,
// and how KinoMTL takes it, read from the model's schema and support files (config/ltx2/ for
// LTX-2); the command line, the TOML file --config names, the effective configuration KinoMTL
// writes, `kinomtl --model ltx2 --help` and `kinomtl config inspect` all come from it, so none can
// name a field the others lack.
//
// Each step in order, with its messages: the bootstrap reads --config's file and selects the model
// (config_file.hpp); the command line's layer comes as its parser reads it
// (cli/generate_arguments.hpp); the environment's layer is read from the fields' variables. Every
// layer, the environment, the file and the command line, is then admitted as the same TOML-typed
// values: types, limits, grammars (sigma schedules, sparse attention steps, dense layers, layout
// and quantization specs) and names. A restart request is selected, its run read. Each layer is
// prepared by the layer rules: a prompt file read into the prompt; seed against seeds, frames
// against duration, the output path against its directory and prefix, a model generation against
// the source paths, each clearing the other's lower value; save-all setting its sidecars; the VAE
// tiling's mode. The layers merge by option, each higher value replacing the lower one; the record
// rules check the result (the tiling, image frames, keyframe slots, HDR sources, sparse steps and
// the settings' own rules); and only then does KinoMTL refuse what it does not run. A higher
// layer's value wins; a lower layer's bad value still fails, as each layer is admitted before
// precedence.
#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "config/config_file.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config {

class Model;
class RecordReader;
struct SavedRun;

// A configuration that composition refuses, or that KinoMTL does not run, with its message; the
// command line prints it as "config error: ..." and exits with 2.
class ConfigError : public Error {
   public:
    using Error::Error;
};

// One invocation: --config's file, the command line, and what they compose.
struct GenerateConfiguration {
    const Model* model = nullptr;       // the model the bootstrap selected, which it composes
    std::filesystem::path config_file;  // as given; empty without --config
    text::Value environment;            // the environment's layer, admitted and prepared
    // Each environment value's variable, by its path.
    std::map<std::string, std::string, std::less<>> environment_variables;
    text::Value file;  // the file's layer, admitted and prepared
    // A restart's saved layer, under the file's: the saved run's invocation, prepared, with the
    // resolved runtime selections.
    text::Value saved;
    text::Value command_line;  // the command line's layer, admitted and prepared
    text::Value intent;        // the layers merged, before the effective rules
    text::Value effective;     // after them: the values a model's command binds
    // A restart's saved run as the model read it (config/restart.hpp), for its command; none
    // without a restart.
    std::shared_ptr<const SavedRun> restart;
    // The invocation controls: print the configuration, save it to a new file, either without the
    // defaults' reference block.
    bool print_config = false;
    std::optional<std::filesystem::path> save_config;  // as expand_user spells it
    bool only_non_defaults = false;
    // The intent's paths that only an implication gave, which a printed configuration leaves out.
    std::set<std::string> unprinted;
    // Explicit clear markers in the input TOML before the layer rules add their own clears.
    std::set<std::string> authored_file_clears;
    // The warnings for the command to show: each key and variable unknown_keys = "warn" skipped,
    // then a restart's advisory receipt warnings.
    std::vector<std::string> warnings;
};

// The command line as composition takes it: its layer, the values its parser read from its
// options (cli/generate_arguments.hpp), each --set, and the invocation controls.
struct CommandLine {
    text::Value layer;
    // The record collections it edits rather than replaces, each by its path with its reader,
    // whose records join the layer once the layers below are known.
    std::vector<std::pair<std::string, std::shared_ptr<const RecordReader>>> edits;
    std::vector<std::string> sets;  // each --set, in order
    bool print_config = false;
    std::optional<std::string> save_config;
    bool only_non_defaults = false;
};

// `model`'s configuration of the bootstrap's file and the command line, with the environment's
// layer and a restart's saved run; the bootstrap must have selected the model. Throws ConfigError
// for a value it refuses or KinoMTL does not run.
GenerateConfiguration compose_generate(const Model& model, Bootstrap bootstrap,
                                       const CommandLine& line);

// The configuration --print-config prints and --save-config saves: the composed layers' values in
// the order they first appear, then, without --only-non-defaults, the built-in defaults as
// comments. Inactive settings are left out. Authored clears are kept. A rule's clear is written
// explicitly if a lower layer's value would otherwise return when the file reads back.
std::string configuration_text(const GenerateConfiguration& configuration);

// A model's options as JSON for `kinomtl config inspect`: each option's name, type, how KinoMTL
// takes it, whether every model shares it, its flags and variable, its default, its limits, a fixed
// option's value and reason, and the help; only `option`'s when one is named. Throws ConfigError
// for an option the model does not have.
std::string inspect_options_json(const Model& model,
                                 std::optional<std::string_view> option = std::nullopt);

// A model's starter configuration for `kinomtl config init`, written from its declarations, its
// run line `command`: every option the model runs, in its group, with its help, what it takes, its
// default and its variable; the model and any option with a starter value set, the rest commented
// out at an example or its default.
std::string starter_configuration(const Model& model, std::string_view command);

}  // namespace kinomtl::config
