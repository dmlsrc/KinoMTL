// A command's options, declared once: what the command line reads, long options as --name VALUE or
// --name=VALUE (a VALUE that starts with -- only so), a flag alone, and --no-NAME for a flag that
// has that form; and the help it prints, written from the same declarations.
#pragma once

#include <charconv>
#include <concepts>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include "cli/usage.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::cli {

// One option: its name, --NAME; the name of its value as the help shows it, empty for a flag; its
// help, a sentence or more; and what reading it does: `read` takes an option's value, `set` a
// flag's, true but for --no-NAME. An option given twice is read twice, so a target the reader
// sets keeps the last, and one it appends to keeps both.
struct Option {
    std::string name;
    std::string value;
    std::string help;
    bool required = false;   // the command refuses to run without it
    bool negatable = false;  // a flag that --no-NAME clears
    std::function<void(std::string_view value)> read;
    std::function<void(bool on)> set;
};

// A flag that sets `target`.
Option flag(std::string_view name, std::string_view help, bool& target);
// A flag that sets `target`, and clears it as --no-NAME.
Option toggle(std::string_view name, std::string_view help, bool& target);
// An option whose value `read` takes, throwing UsageError or kinomtl::Error for one it refuses.
Option value(std::string_view name, std::string_view value, std::string_view help,
             std::function<void(std::string_view value)> read);
// An option whose value is the text, or the path, as given.
Option text(std::string_view name, std::string_view value, std::string_view help,
            std::string& target);
Option path(std::string_view name, std::string_view value, std::string_view help,
            std::filesystem::path& target);
// `option`, which the command refuses to run without.
Option required(Option option);

// A decimal integer from 0 to the largest `T` holds, read for `option`. Throws UsageError naming
// the option and the range for any other text.
template <std::integral T>
T read_count(std::string_view option, std::string_view text) {
    T value{};
    const auto [end, error] = std::from_chars(text.data(), std::to_address(text.end()), value);
    bool negative = false;
    if constexpr (std::is_signed_v<T>) {
        negative = value < 0;
    }
    if (error != std::errc() || end != std::to_address(text.end()) || negative) {
        throw UsageError(std::string(option) + " takes an integer from 0 to " +
                         std::to_string(std::numeric_limits<T>::max()) + ", not " +
                         std::string(text));
    }
    return value;
}

// An option whose value is a count, read_count's.
template <std::integral T>
Option count(std::string_view name, std::string_view value, std::string_view help, T& target) {
    return cli::value(name, value, help,
                      [name = std::string(name), &target](std::string_view text) {
                          target = read_count<T>(name, text);
                      });
}

// An option whose value is one of `choices`, each a spelling and what it sets `target` to; its
// value's name lists them. Throws UsageError naming them for any other.
template <class T>
Option choice(std::string_view name, std::string_view help,
              std::initializer_list<std::pair<std::string_view, T>> choices, T& target) {
    std::vector<std::pair<std::string, T>> owned;
    std::vector<std::string> spellings;
    for (const auto& [spelling, chosen] : choices) {
        owned.emplace_back(std::string(spelling), chosen);
        spellings.emplace_back(spelling);
    }
    std::string listed = text::either(spellings);
    return cli::value(
        name, text::join(spellings, "|"), help,
        [name = std::string(name), listed = std::move(listed), owned = std::move(owned),
         &target](std::string_view given) {
            for (const auto& [spelling, chosen] : owned) {
                if (spelling == given) {
                    target = chosen;
                    return;
                }
            }
            throw UsageError(name + " takes " + listed + ", not " + std::string(given));
        });
}

// Reads `arguments` for `command`: each option of `options` by its name, in any order and as
// often as given, and every argument that does not start with -- a positional one, which this
// returns in order. Throws HelpRequest for --help or -h, and UsageError for an option the command
// does not take, a value missing or given to a flag or to --help, or a required option missing;
// what an option's reader throws for its value passes through.
std::vector<std::string_view> parse(std::string_view command,
                                    std::span<const std::string_view> arguments,
                                    std::span<const Option> options);

// Throws UsageError unless `positionals` are as many as `names`, naming them.
void expect_positionals(std::string_view command, std::span<const std::string_view> positionals,
                        std::initializer_list<std::string_view> names);

// A command's help: its usage line, `program` and `command` with the required options, [options]
// when it has others, and `arguments`; `about`, each paragraph (separated by a blank line)
// wrapped; and each option with its value's name and its help, wrapped beside them; all within
// 100 columns.
std::string command_help(std::string_view program, std::string_view command,
                         std::string_view arguments, std::string_view about,
                         std::span<const Option> options);

// `text` wrapped to `width` columns, its first line after `first` and the rest after `indent`.
std::string wrap(std::string_view text, std::string_view first, std::string_view indent,
                 std::size_t width = 100);

}  // namespace kinomtl::cli
