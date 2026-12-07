// `kinomtl`'s command line, read by the options reader the developer commands use (options.hpp)
// with the options the model's schema declares, and the configuration it composes. An option's
// value follows its "=", or is the next argument, whatever it looks like; a flag takes none; an
// option given again replaces its value; positional arguments and -- are refused; the first
// argument at fault is named.
#pragma once

#include <span>
#include <string_view>

#include "config/generate_config.hpp"
#include "config/model.hpp"

namespace kinomtl::cli {

// The model an invocation selects, as the bootstrap reads it before the rest of the command line,
// and whether the file, --model or --set chose it. With `tolerant`, as for a help request, a
// selection that does not read is LTX-2's, not chosen. Throws config::ConfigError for one that does
// not read otherwise.
config::Bootstrap select_model(std::span<const std::string_view> arguments, bool tolerant);

// The command line's layer and controls, every argument read with `model`'s options, each
// option's text by its type (config/option_text.hpp). Throws UsageError for an argument it
// refuses, HelpRequest for --help, and config::ConfigError for a record collection the model does
// not implement.
config::CommandLine read_command_line(const config::Model& model,
                                      std::span<const std::string_view> arguments);

// In order: -h or --help anywhere before -- asks for the usage, whatever else is wrong; the
// bootstrap reads --config's file and selects the model, --config, --model and --set read first;
// then the whole command line is read with the selected model's options, and the model's
// configuration composes. Throws UsageError for an argument the command line refuses,
// HelpRequest for --help, and config::ConfigError for a value the configuration refuses or
// KinoMTL does not run.
config::GenerateConfiguration compose_generate(std::span<const std::string_view> arguments);

}  // namespace kinomtl::cli
