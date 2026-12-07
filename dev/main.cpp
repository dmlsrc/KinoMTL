// kinomtl-dev: KinoMTL's developer commands, each running a part of KinoMTL alone
// (dev/commands.hpp).

#include <cstdio>
#include <cstring>
#include <exception>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "cli/options.hpp"
#include "cli/signal_cleanup.hpp"
#include "cli/usage.hpp"
#include "config/generate_config.hpp"
#include "dev/commands.hpp"
#include "kinomtl/program.hpp"
#include "kinomtl/text/print.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/version.hpp"

namespace {

void print_usage(std::FILE* stream) {
    kinomtl::text::print(stream, "{}",
                         "usage: kinomtl-dev --version\n"
                         "       kinomtl-dev COMMAND [options] ARGUMENTS\n"
                         "       kinomtl-dev COMMAND --help\n"
                         "\n");
    kinomtl::text::print(
        stream, "{}",
        kinomtl::cli::wrap("kinomtl-dev runs parts of KinoMTL alone and reports times and "
                           "memory as key: value lines. Its commands:",
                           "", "")
            .c_str());
    kinomtl::text::print(stream, "{}", "\n");
    for (const kinomtl::dev::Command* command : kinomtl::dev::commands()) {
        std::string name = "  " + std::string(command->name);
        name.resize(16, ' ');
        kinomtl::text::print(
            stream, "{}", kinomtl::cli::wrap(command->summary, name, std::string(16, ' ')).c_str());
        kinomtl::text::print(stream, "{}", "\n");
    }
}

}  // namespace

int main(int argc, char** raw_arguments) {
    const kinomtl::dev::Command* command = nullptr;
    try {
        const std::span<char* const> argv = kinomtl::program_arguments(argc, raw_arguments);
        // ^C, a SIGTERM or SIGHUP, or a crash removes what a command leaves behind.
        kinomtl::cli::SignalCleanup leftovers;
        if (argc == 2 && std::string_view(argv[1]) == "--version") {
            kinomtl::text::print(stdout, "kinomtl-dev {} (macOS {})\n", kinomtl::version(),
                                 kinomtl::os_version().c_str());
            return 0;
        }
        if (argc == 2 &&
            (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
            print_usage(stdout);
            return 0;
        }
        if (argc < 2) {
            print_usage(stderr);
            return 2;
        }
        for (const kinomtl::dev::Command* candidate : kinomtl::dev::commands()) {
            if (candidate->name == argv[1]) {
                command = candidate;
            }
        }
        if (command == nullptr) {
            kinomtl::text::print(
                stderr,
                "kinomtl-dev: no command named {}\n(kinomtl-dev --help lists the commands)\n",
                kinomtl::text::display_bytes(argv[1]).c_str());
            return 2;
        }
        const auto values = argv.subspan(2);
        const std::vector<std::string_view> arguments(values.begin(), values.end());
        return command->run(arguments, &leftovers);
    } catch (const kinomtl::cli::HelpRequest&) {
        kinomtl::text::print(stdout, "{}", command->help().c_str());
        return 0;
    } catch (const kinomtl::cli::UsageError& error) {
        kinomtl::text::print(stderr, "kinomtl-dev: {}\n(kinomtl-dev {} --help lists its options)\n",
                             kinomtl::text::display_bytes(error.what()).c_str(),
                             command->name.substr(0, command->name.find('\0')));
        return 2;
    } catch (const kinomtl::config::ConfigError& error) {
        kinomtl::text::print(stderr, "kinomtl-dev: config error: {}\n",
                             kinomtl::text::display_bytes(error.what()).c_str());
        return 2;
    } catch (const std::exception& error) {
        kinomtl::text::print(stderr, "kinomtl-dev: {}\n",
                             kinomtl::text::display_bytes(error.what()).c_str());
        return 1;
    } catch (...) {
        // Caught, so the stack unwinds and its destructors release locks and reservations.
        kinomtl::text::print(stderr, "kinomtl-dev: an unknown error\n");
        return 1;
    }
}
