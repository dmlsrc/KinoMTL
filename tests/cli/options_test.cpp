// A command's declared options (options.hpp): --name VALUE and --name=VALUE, an empty value
// included; flags, and a toggle's --no-NAME; an option read each time it is given; positional
// arguments in order around the options; --help and -h; refusals, each naming what it refuses:
// an option the command does not take, a value missing or given to a flag or the help, --no-NAME
// for a flag without it, a required option missing, a count out of its range, a choice not among
// its spellings, positional arguments not as many as named; declarations the reader cannot read;
// and the help, written from the declarations within 100 columns.
#include "cli/options.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "cli/usage.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

enum class Mode { quick, thorough };

struct Read {
    std::string name;
    std::filesystem::path file;
    bool verbose = false;
    bool audio = true;
    std::int64_t frames = 0;
    std::uint64_t seed = 0;
    int rounds = 0;
    Mode mode = Mode::quick;
    std::vector<std::string> tags;
};

std::vector<cli::Option> options(Read& r) {
    return {
        cli::text("--name", "NAME", "the name", r.name),
        cli::required(cli::path("--file", "PATH", "the file", r.file)),
        cli::flag("--verbose", "say more", r.verbose),
        cli::toggle("--audio", "decode the audio", r.audio),
        cli::count("--frames", "N", "the frames", r.frames),
        cli::count("--seed", "S", "the seed", r.seed),
        cli::count("--rounds", "N", "the rounds", r.rounds),
        cli::choice("--mode", "how", {{"quick", Mode::quick}, {"thorough", Mode::thorough}},
                    r.mode),
        cli::value("--tag", "TAG", "a tag, given once for each",
                   [&r](std::string_view text) { r.tags.emplace_back(text); }),
    };
}

std::vector<std::string_view> parse(Read& r, std::initializer_list<std::string_view> arguments) {
    const std::vector<std::string_view> list(arguments);
    return cli::parse("probe", list, options(r));
}

// The message `body` is refused with, as a usage error; "none" when it is not refused so.
std::string refusal(const std::function<void()>& body) {
    return test::thrown<cli::UsageError>(body);
}

void check_reading() {
    Read r;
    const std::vector<std::string_view> positionals =
        parse(r, {"first", "--name", "boat", "--file=a=b.txt", "second", "--verbose", "--no-audio",
                  "--frames", "121", "--seed=18446744073709551615", "--mode", "thorough", "--tag",
                  "x", "--tag=", "-x", "--rounds", "2147483647"});
    KINOMTL_EXPECT(positionals == std::vector<std::string_view>({"first", "second", "-x"}),
                   "positional arguments in order around the options, a single dash among them");
    KINOMTL_EXPECT(r.name == "boat" && r.file == "a=b.txt" && r.verbose && !r.audio &&
                       r.frames == 121 && r.seed == 18446744073709551615ull &&
                       r.rounds == 2147483647 && r.mode == Mode::thorough,
                   "--name VALUE and --name=VALUE, flags, --no-NAME, counts and a choice");
    KINOMTL_EXPECT(r.tags == std::vector<std::string>({"x", ""}),
                   "an option read each time it is given, an empty value after = included");

    Read again;
    parse(again,
          {"--file", "f", "--name", "one", "--name", "two", "--audio", "--no-audio", "--audio"});
    KINOMTL_EXPECT(again.name == "two" && again.audio, "the last of an option given twice");

    for (const std::string_view help : {"--help", "-h"}) {
        bool asked = false;
        try {
            Read h;
            parse(h, {"--name", "x", help});
        } catch (const cli::HelpRequest&) {
            asked = true;
        }
        KINOMTL_EXPECT(asked, std::string(help) + " asks for the help");
    }
}

void check_refusals() {
    const auto refused = [](std::initializer_list<std::string_view> arguments) {
        return refusal([&] {
            Read r;
            parse(r, arguments);
        });
    };
    KINOMTL_EXPECT(refused({"--file", "f", "--colour", "red"}) == "probe has no option --colour",
                   "an option the command does not take");
    KINOMTL_EXPECT(refused({"--file", "f", "--no-verbose"}) == "probe has no option --no-verbose",
                   "--no-NAME for a flag without it");
    KINOMTL_EXPECT(refused({"--file", "f", "--verbose=yes"}) == "--verbose takes no value" &&
                       refused({"--file", "f", "--help=yes"}) == "--help takes no value",
                   "a value given to a flag, or to the help");
    KINOMTL_EXPECT(refused({"--file", "f", "--name"}) == "--name needs a value",
                   "a value missing at the end");
    KINOMTL_EXPECT(
        refused({"--name", "--file", "f"}) == "--name needs a value, not the flag --file",
        "a flag after an option that needs a value is not its value");
    Read dashed;
    parse(dashed, {"--file", "f", "--name=--x"});
    KINOMTL_EXPECT(dashed.name == "--x", "a value that starts with -- given as --name=VALUE");
    KINOMTL_EXPECT(refused({"--name", "x"}) == "probe needs --file", "a required option missing");
    KINOMTL_EXPECT(refused({"--file", "f", "--frames", "-1"}) ==
                           "--frames takes an integer from 0 to 9223372036854775807, not -1" &&
                       refused({"--file", "f", "--frames", "+1"}) != "" &&
                       refused({"--file", "f", "--frames", "1x"}) != "" &&
                       refused({"--file", "f", "--frames", ""}) != "" &&
                       refused({"--file", "f", "--rounds", "2147483648"}) ==
                           "--rounds takes an integer from 0 to 2147483647, not 2147483648" &&
                       refused({"--file", "f", "--seed", "18446744073709551616"}) != "",
                   "a count: decimal digits for a value from 0 to the largest its target holds");
    KINOMTL_EXPECT(
        refused({"--file", "f", "--mode", "fast"}) == "--mode takes quick or thorough, not fast",
        "a choice not among its spellings");
    const std::vector<std::string_view> two = {"a", "b"};
    KINOMTL_EXPECT(
        refusal([&] { cli::expect_positionals("probe", two, {"A", "B", "C"}); }) ==
                "probe takes A, B and C" &&
            refusal([&] { cli::expect_positionals("probe", two, {"A"}); }) == "probe takes A" &&
            refusal([&] { cli::expect_positionals("probe", two, {"A", "B"}); }) == "none",
        "positional arguments as many as named, or the names");
}

void check_declarations() {
    const auto refused = [](std::vector<cli::Option> options) {
        try {
            const std::vector<std::string_view> none;
            cli::parse("probe", none, options);
        } catch (const std::logic_error&) {
            return true;
        }
        return false;
    };
    bool on = false;
    std::string text;
    cli::Option flag_with_value = cli::flag("--on", "on", on);
    flag_with_value.value = "VALUE";
    KINOMTL_EXPECT(refused({cli::flag("--on", "on", on), cli::text("--on", "X", "x", text)}) &&
                       refused({cli::toggle("--on", "on", on), cli::flag("--no-on", "off", on)}) &&
                       refused({cli::flag("-o", "on", on)}) && refused({flag_with_value}) &&
                       !refused({cli::toggle("--on", "on", on), cli::text("--o", "X", "x", text)}),
                   "a name declared twice, --no-NAME included, a name without --, a flag with a "
                   "value's name");
}

void check_help() {
    Read r;
    const std::string help = cli::command_help(
        "kinomtl-dev", "probe", "INPUT OUTPUT",
        "Reads INPUT and writes OUTPUT, a paragraph long enough to be wrapped at a hundred columns "
        "into two lines or more.\n\nA second paragraph.",
        options(r));
    std::istringstream lines(help);
    std::vector<std::string> all;
    std::size_t longest = 0;
    for (std::string line; std::getline(lines, line);) {
        longest = std::max(longest, line.size());
        all.push_back(line);
    }
    KINOMTL_EXPECT(!all.empty() && all[0] ==
                                       "usage: kinomtl-dev probe --file PATH [options] INPUT "
                                       "OUTPUT",
                   "the usage line: the required options, [options] and the positional "
                   "arguments; got " +
                       (all.empty() ? std::string() : all[0]));
    KINOMTL_EXPECT(longest <= 100,
                   "every line within 100 columns, the longest " + std::to_string(longest));
    KINOMTL_EXPECT(help.find("\nReads INPUT and writes OUTPUT,") != std::string::npos &&
                       help.find("\n\nA second paragraph.\n") != std::string::npos,
                   "the paragraphs, wrapped, a blank line between");
    KINOMTL_EXPECT(help.find("\n  --file PATH  ") != std::string::npos &&
                       help.find("the file (required)") != std::string::npos &&
                       help.find("\n  --[no-]audio  ") != std::string::npos &&
                       help.find("\n  --mode quick|thorough  ") != std::string::npos,
                   "each option with its value's name in one column and its help beside it");
    KINOMTL_EXPECT(cli::wrap("one two three", "> ", "  ", 9) == "> one two\n  three" &&
                       cli::wrap("unbreakable-word next", "", "", 5) == "unbreakable-word\nnext",
                   "words kept whole, the first line after its lead and the rest indented");
}

}  // namespace

int main() {
    return test::run("options", [] {
        check_reading();
        check_refusals();
        check_declarations();
        check_help();
    });
}
