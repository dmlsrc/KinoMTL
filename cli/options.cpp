#include "cli/options.hpp"

#include <algorithm>
#include <optional>
#include <set>
#include <stdexcept>

namespace kinomtl::cli {

namespace {

// The words of `text`, between spaces and line breaks.
std::vector<std::string> words_of(std::string_view text) {
    std::vector<std::string> words;
    std::size_t start = 0;
    while (start < text.size()) {
        const std::size_t space = text.find_first_of(" \n", start);
        const std::size_t end = space == std::string_view::npos ? text.size() : space;
        if (end > start) {
            words.emplace_back(text.substr(start, end - start));
        }
        start = end + 1;
    }
    return words;
}

// An option as the help spells it: its name and its value's name, or --[no-]NAME.
std::string spelled(const Option& option) {
    if (option.negatable) {
        return "--[no-]" + option.name.substr(2);
    }
    return option.value.empty() ? option.name : option.name + " " + option.value;
}

// Throws std::logic_error for declarations the reader cannot read: a name without its leading
// --, a name declared twice (a negatable flag's --no-NAME counting), a flag without a setter or
// with a value's name, an option with a value but no reader.
void check_declarations(std::string_view command, std::span<const Option> options) {
    std::set<std::string> names;
    const auto refuse = [&](const Option& option, std::string_view problem) {
        throw std::logic_error(std::string(command) + "'s option " + option.name + " " +
                               std::string(problem));
    };
    for (const Option& option : options) {
        if (!option.name.starts_with("--") || option.name.size() < 3) {
            refuse(option, "is not named --NAME");
        }
        if (!names.insert(option.name).second ||
            (option.negatable && !names.insert("--no-" + option.name.substr(2)).second)) {
            refuse(option, "is declared twice");
        }
        const bool is_flag = option.value.empty();
        if (is_flag ? (!option.set || option.read) : (!option.read || option.set)) {
            refuse(option, is_flag ? "is a flag without a setter" : "has a value without a reader");
        }
        if (option.negatable && !is_flag) {
            refuse(option, "takes a value, so it has no --no- form");
        }
    }
}

}  // namespace

Option flag(std::string_view name, std::string_view help, bool& target) {
    return {.name = std::string(name), .help = std::string(help), .set = [&target](bool on) {
                target = on;
            }};
}

Option toggle(std::string_view name, std::string_view help, bool& target) {
    Option option = flag(name, help, target);
    option.negatable = true;
    return option;
}

Option value(std::string_view name, std::string_view value, std::string_view help,
             std::function<void(std::string_view value)> read) {
    return {.name = std::string(name),
            .value = std::string(value),
            .help = std::string(help),
            .read = std::move(read)};
}

Option text(std::string_view name, std::string_view value, std::string_view help,
            std::string& target) {
    return cli::value(name, value, help, [&target](std::string_view text) { target = text; });
}

Option path(std::string_view name, std::string_view value, std::string_view help,
            std::filesystem::path& target) {
    return cli::value(name, value, help,
                      [&target](std::string_view text) { target = std::string(text); });
}

Option required(Option option) {
    option.required = true;
    return option;
}

std::vector<std::string_view> parse(std::string_view command,
                                    std::span<const std::string_view> arguments,
                                    std::span<const Option> options) {
    check_declarations(command, options);
    std::vector<bool> given(options.size(), false);
    std::vector<std::string_view> positionals;
    for (std::size_t index = 0; index < arguments.size(); ++index) {
        const std::string_view argument = arguments[index];
        if (argument == "--help" || argument == "-h") {
            throw HelpRequest{};
        }
        if (!argument.starts_with("--")) {
            positionals.push_back(argument);
            continue;
        }
        const std::size_t equals = argument.find('=');
        const std::string_view name = argument.substr(0, equals);
        const std::optional<std::string_view> attached =
            equals == std::string_view::npos ? std::nullopt
                                             : std::optional(argument.substr(equals + 1));
        if (name == "--help") {
            throw UsageError("--help takes no value");
        }
        std::size_t found = options.size();
        bool on = true;
        for (std::size_t i = 0; i < options.size() && found == options.size(); ++i) {
            if (options[i].name == name) {
                found = i;
            } else if (options[i].negatable && name.starts_with("--no-") &&
                       name.substr(5) == std::string_view(options[i].name).substr(2)) {
                found = i;
                on = false;
            }
        }
        if (found == options.size()) {
            throw UsageError(std::string(command) + " has no option " + std::string(name));
        }
        const Option& option = options[found];
        if (option.value.empty()) {
            if (attached) {
                throw UsageError(std::string(name) + " takes no value");
            }
            option.set(on);
        } else if (attached) {
            option.read(*attached);
        } else if (index + 1 < arguments.size() && !arguments[index + 1].starts_with("--")) {
            option.read(arguments[++index]);
        } else {
            // A value that starts with -- is given as --NAME=VALUE, so a flag is never one.
            throw UsageError(std::string(name) + " needs a value" +
                             (index + 1 < arguments.size()
                                  ? ", not the flag " + std::string(arguments[index + 1])
                                  : ""));
        }
        given[found] = true;
    }
    for (std::size_t i = 0; i < options.size(); ++i) {
        if (options[i].required && !given[i]) {
            throw UsageError(std::string(command) + " needs " + options[i].name);
        }
    }
    return positionals;
}

void expect_positionals(std::string_view command, std::span<const std::string_view> positionals,
                        std::initializer_list<std::string_view> names) {
    if (positionals.size() == names.size()) {
        return;
    }
    std::string listed;
    std::size_t i = 0;
    for (const std::string_view name : names) {
        listed += (i == 0 ? "" : i + 1 == names.size() ? " and " : ", ") + std::string(name);
        ++i;
    }
    throw UsageError(std::string(command) + " takes " + listed);
}

std::string wrap(std::string_view text, std::string_view first, std::string_view indent,
                 std::size_t width) {
    const std::vector<std::string> words = words_of(text);
    return text::wrap_words(words, width, first, indent);
}

std::string command_help(std::string_view program, std::string_view command,
                         std::string_view arguments, std::string_view about,
                         std::span<const Option> options) {
    constexpr std::size_t kWidth = 100;
    std::vector<std::string> usage;
    bool others = false;
    for (const Option& option : options) {
        if (option.required) {
            usage.push_back(spelled(option));
        } else {
            others = true;
        }
    }
    if (others) {
        usage.emplace_back("[options]");
    }
    for (std::string& word : words_of(arguments)) {
        usage.push_back(std::move(word));
    }
    const std::string lead = "usage: " + std::string(program) + " " + std::string(command) + " ";
    std::string out = text::wrap_words(usage, kWidth, lead, std::string(lead.size(), ' ')) + "\n";
    std::size_t start = 0;
    while (start < about.size()) {
        const std::size_t blank = about.find("\n\n", start);
        const std::size_t end = blank == std::string_view::npos ? about.size() : blank;
        out += "\n" + wrap(about.substr(start, end - start), "", "", kWidth) + "\n";
        start = end + 2;
    }
    if (options.empty()) {
        return out;
    }
    std::size_t column = 0;
    for (const Option& option : options) {
        column = std::max(column, 2 + spelled(option).size() + 2);
    }
    column = std::min<std::size_t>(column, 32);
    out += "\noptions:\n";
    for (const Option& option : options) {
        const std::string name = "  " + spelled(option);
        const std::string help = option.help + (option.required ? " (required)" : "");
        const std::string indent(column, ' ');
        if (name.size() + 2 <= column) {
            out += wrap(help, name + std::string(column - name.size(), ' '), indent, kWidth);
        } else {
            out += name + "\n" + wrap(help, indent, indent, kWidth);
        }
        out += "\n";
    }
    return out;
}

}  // namespace kinomtl::cli
