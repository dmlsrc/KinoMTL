// A model's options as `kinomtl --model NAME --help` lists them, written from its declarations.
#pragma once

#include <string>

#include "config/model.hpp"

namespace kinomtl::cli {

// How an option is spelled, then --config and the other configuration options, then each of
// `model`'s groups that holds an option KinoMTL runs, under its title and introduction: each option
// its flag on a line of its own and its help indented under it, a blank line after, and a record's
// member flags, each likewise, right after its item flag, a member's --no- spelling right after
// its flag; the options KinoMTL does not run summarized.
std::string generate_options_help(const config::Model& model);

}  // namespace kinomtl::cli
