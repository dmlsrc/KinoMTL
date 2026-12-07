// LTX-2's command: `kinomtl` with LTX-2 selected, its default, and its help.
#pragma once

#include <cstdio>
#include <span>
#include <string_view>

#include "kinomtl/leftovers.hpp"

namespace kinomtl::runner::ltx2 {

// The run, from the whole command line: its configuration composed and bound to its options, its
// model files found, its outputs named and reserved, its plan and progress shown on stderr and,
// with --save-console-log, kept in its console log, and its report as "key: value" DEBUG lines,
// which the console log keeps and --verbose also shows. What it writes, its lock and its
// reservation are registered with `leftovers`, the program's host (kinomtl/leftovers.hpp).
int run(std::span<const std::string_view> arguments, Leftovers* leftovers);

// `kinomtl --model ltx2 --help`: the prompt, the run, and the options by table.
void print_help(std::FILE* stream);

}  // namespace kinomtl::runner::ltx2
