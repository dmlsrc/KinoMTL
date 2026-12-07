#include "runner/config_command.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "cli/options.hpp"
#include "cli/progress.hpp"
#include "cli/usage.hpp"
#include "config/generate_config.hpp"
#include "config/model.hpp"
#include "config/user_paths.hpp"
#include "kinomtl/text/console.hpp"
#include "kinomtl/text/print.hpp"
#include "kinomtl/text/strings.hpp"
#include "runner/new_file.hpp"

namespace kinomtl::runner {

namespace {

using Arguments = std::span<const std::string_view>;

// A config command's options: the model, and its other option's value when given.
struct Utility {
    std::string model = std::string(config::default_model());
    std::optional<std::string> value;
};

// Reads the config command's `arguments` with the options reader (cli/options.hpp): init or
// inspect, then --model, and --output for init or --option for inspect, each the last given.
// Throws UsageError for anything else: no command or another, an option the command does not
// take, or more arguments.
std::pair<bool, Utility> read_utility(Arguments arguments) {
    Utility utility;
    std::optional<std::string> output;
    std::optional<std::string> option;
    const std::span<const std::string_view> models = config::model_names();
    const cli::Option options[] = {
        cli::value("--model", "NAME", "",
                   [&](std::string_view text) {
                       if (std::find(models.begin(), models.end(), text) == models.end()) {
                           throw cli::UsageError("--model takes " +
                                                 text::either(std::vector<std::string>(
                                                     models.begin(), models.end())) +
                                                 ", not " + std::string(text));
                       }
                       utility.model = text;
                   }),
        cli::value("--output", "PATH", "",
                   [&](std::string_view text) { output = std::string(text); }),
        cli::value("--option", "NAME", "",
                   [&](std::string_view text) { option = std::string(text); }),
    };
    const std::vector<std::string_view> positionals = cli::parse("config", arguments, options);
    if (positionals.empty()) {
        throw cli::UsageError("config takes init or inspect");
    }
    const std::string_view command = positionals.front();
    if (command != "init" && command != "inspect") {
        throw cli::UsageError("config takes init or inspect, not " + std::string(command));
    }
    const bool init = command == "init";
    if (positionals.size() > 1) {
        throw cli::UsageError("config " + std::string(command) + " takes options only, not " +
                              std::string(positionals[1]));
    }
    if (init ? option.has_value() : output.has_value()) {
        throw cli::UsageError("config " + std::string(command) + " has no option " +
                              (init ? "--option" : "--output"));
    }
    utility.value = init ? output : option;
    return {init, std::move(utility)};
}

// config init: the starter written to --output, its ~ expanded, or ./kino-config.toml, its run line
// naming that path quoted for a shell.
int config_init(const Utility& utility, Leftovers* leftovers) {
    const std::filesystem::path output =
        config::expand_user(utility.value.value_or("kino-config.toml"));
    const std::string text =
        config::starter_configuration(config::model_named(utility.model),
                                      "kinomtl --config " + text::shell_quote(output.string()));
    if (!write_new_file("config init", output, text, leftovers)) {
        return 2;
    }
    cli::ProgressLog log(stderr);
    log.info("Wrote " + utility.model + " starter configuration to " + output.string());
    return 0;
}

// config inspect: a model's options, or one of them, an unknown one refused.
int config_inspect(const Utility& utility) {
    const std::optional<std::string_view> option =
        utility.value ? std::optional<std::string_view>(*utility.value) : std::nullopt;
    try {
        kinomtl::text::print(
            stdout, "{}",
            config::inspect_options_json(config::model_named(utility.model), option).c_str());
    } catch (const config::ConfigError& error) {
        kinomtl::text::print(stderr, "kinomtl: config inspect: {}\n",
                             text::display_bytes(error.what()).c_str());
        return 2;
    }
    return 0;
}

void print_config_help(std::FILE* stream) {
    kinomtl::text::print(
        stream, "{}",
        "usage: kinomtl config init [--model NAME] [--output PATH]\n"
        "       kinomtl config inspect [--model NAME] [--option NAME]\n"
        "\n"
        "config init writes a model's annotated starter configuration to a new file:\n"
        "./kino-config.toml, or --output PATH with a leading ~ expanded; a path that exists is\n"
        "refused. Every option KinoMTL runs is in it, in its group, with its purpose, what it\n"
        "takes, its default and its variable; the model and the prompt are set and the rest\n"
        "commented out, and its run line names kinomtl.\n"
        "\n"
        "config inspect prints, as JSON, each of a model's options: its name, flags, variable,\n"
        "type, limits and default, and how KinoMTL takes it: it runs it; it runs one value of it,\n"
        "refusing another; or the option is planned, accepted with no effect. --option names\n"
        "one, such as seed.\n"
        "\n"
        "--model names the model, LTX-2 by default.\n");
}

}  // namespace

int config_command(Arguments arguments, Leftovers* leftovers) {
    if (cli::help_asked(arguments)) {
        print_config_help(stdout);
        return 0;
    }
    const auto [init, utility] = read_utility(arguments);
    return init ? config_init(utility, leftovers) : config_inspect(utility);
}

}  // namespace kinomtl::runner
