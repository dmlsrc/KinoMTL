// What reading a command line can end in besides its options: an argument the command refuses,
// and a request for its help. `kinomtl`'s options (generate_arguments.hpp) and the developer
// commands' (options.hpp) throw them; help_asked finds the request before any option is read.
#pragma once

#include <span>
#include <string_view>

#include "kinomtl/error.hpp"

namespace kinomtl::cli {

// An option a command does not take, an option without its value, or an argument it does not
// expect; the command line answers with the message and a pointer to its usage.
class UsageError : public Error {
   public:
    using Error::Error;
};

// --help or -h among a command's options: the command line prints its usage.
struct HelpRequest {};

// Whether -h or --help is among `arguments` before any --.
inline bool help_asked(std::span<const std::string_view> arguments) {
    for (const std::string_view argument : arguments) {
        if (argument == "--") {
            return false;
        }
        if (argument == "-h" || argument == "--help") {
            return true;
        }
    }
    return false;
}

}  // namespace kinomtl::cli
