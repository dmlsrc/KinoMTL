// kinomtl: the command-line tool. It runs the selected model's command, the model chosen by the
// --config file's model, then --model, then a --set of model, LTX-2 by default, and its
// configuration utilities, `config init` and `config inspect`.

#include <cstdio>
#include <exception>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "cli/generate_arguments.hpp"
#include "cli/signal_cleanup.hpp"
#include "cli/usage.hpp"
#include "config/config_file.hpp"
#include "config/generate_config.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/leftovers.hpp"
#include "kinomtl/program.hpp"
#include "kinomtl/text/print.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/version.hpp"
#include "runner/config_command.hpp"
#include "runner/ltx2/command.hpp"

namespace {

using Arguments = std::span<const std::string_view>;

// A model the runner runs: its name, a line about it, its command and its help.
struct Model {
    std::string_view name;
    std::string_view summary;
    int (*run)(Arguments arguments, kinomtl::Leftovers* leftovers);
    void (*print_help)(std::FILE* stream);
};

constexpr Model kModels[] = {
    {"ltx2", "generate distilled LTX-2.3/LTX-2.5 video", kinomtl::runner::ltx2::run,
     kinomtl::runner::ltx2::print_help},
};

const Model& model_named(std::string_view name) {
    for (const Model& model : kModels) {
        if (model.name == name) {
            return model;
        }
    }
    throw kinomtl::Error("kinomtl has no command for the model " + std::string(name));
}

void print_root_help(std::FILE* stream) {
    std::string models;
    for (const Model& model : kModels) {
        models += "  " + std::string(model.name) + "  " + std::string(model.summary) + "\n";
    }
    kinomtl::text::print(
        stream, "{}",
        ("usage: kinomtl [--model NAME] [options]\n"
         "       kinomtl config init [--model NAME] [--output PATH]\n"
         "       kinomtl config inspect [--model NAME] [--option NAME]\n"
         "       kinomtl --version\n"
         "\n"
         "kinomtl runs a model's command: the model chosen by the --config file's model, then\n"
         "--model, then a --set of model, LTX-2 by default, and the whole command line given to\n"
         "that model's command. Every model takes --config FILE, --set NAME=VALUE, "
         "--print-config,\n"
         "--save-config PATH and --only-non-defaults, which its help describes with its own\n"
         "options.\n"
         "\n"
         "Models:\n" +
         models +
         "\n"
         "Utilities:\n"
         "  config init     write a model's annotated starter configuration\n"
         "  config inspect  list a model's options as JSON\n"
         "\n"
         "kinomtl --model NAME --help lists a model's options, and kinomtl config --help the\n"
         "utilities.\n")
            .c_str());
}

// The command line run: config, or the selected model's command, the root help where --help names
// no model. What printing a help throws, a schema that fails its self-check among them, the caller
// reports as any other error.
int run(Arguments arguments) {
    if (arguments.size() == 1 && arguments.front() == "--version") {
        kinomtl::text::print(stdout, "kinomtl {} (macOS {})\n", kinomtl::version(),
                             kinomtl::os_version().c_str());
        return 0;
    }
    if (!arguments.empty() && arguments.front() == "config") {
        // ^C, a SIGTERM or SIGHUP, or a crash removes a starter written in part.
        kinomtl::cli::SignalCleanup leftovers;
        return kinomtl::runner::config_command(arguments.subspan(1), &leftovers);
    }
    const bool help = kinomtl::cli::help_asked(arguments);
    const kinomtl::config::Bootstrap selection = kinomtl::cli::select_model(arguments, help);
    if (help && !selection.model_chosen) {
        print_root_help(stdout);
        return 0;
    }
    const Model& model = model_named(selection.model);
    try {
        // ^C, a SIGTERM or SIGHUP, or a crash removes what the run leaves behind.
        kinomtl::cli::SignalCleanup leftovers;
        return model.run(arguments, &leftovers);
    } catch (const kinomtl::cli::HelpRequest&) {
        model.print_help(stdout);
        return 0;
    }
}

}  // namespace

int main(int argc, char** raw_arguments) {
    try {
        const std::span<char* const> argv = kinomtl::program_arguments(argc, raw_arguments);
        const auto values = argv.empty() ? argv : argv.subspan(1);
        const std::vector<std::string_view> arguments(values.begin(), values.end());
        return run(arguments);
    } catch (const kinomtl::cli::UsageError& error) {
        kinomtl::text::print(stderr,
                             "kinomtl: {}\n(kinomtl --help lists the commands and options)\n",
                             kinomtl::text::display_bytes(error.what()).c_str());
        return 2;
    } catch (const kinomtl::config::ConfigError& error) {
        kinomtl::text::print(stderr, "kinomtl: config error: {}\n",
                             kinomtl::text::display_bytes(error.what()).c_str());
        return 2;
    } catch (const std::exception& error) {
        kinomtl::text::print(stderr, "kinomtl: {}\n",
                             kinomtl::text::display_bytes(error.what()).c_str());
        return 1;
    } catch (...) {
        // Caught, so the stack unwinds and its destructors release locks and reservations.
        kinomtl::text::print(stderr, "kinomtl: an unknown error\n");
        return 1;
    }
}
