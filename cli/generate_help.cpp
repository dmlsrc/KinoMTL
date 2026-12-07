#include "cli/generate_help.hpp"

#include <algorithm>
#include <string_view>

#include "config/field.hpp"
#include "config/generate_config.hpp"
#include "config/model.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::cli {

namespace {

constexpr std::size_t kWidth = 90;  // the help's lines, at most

// One option: its flag on a line of its own, its description indented under it, and a blank line,
// so that no two descriptions run together.
void entry(std::string& out, std::string_view flag, std::string_view text) {
    out += "  " + std::string(flag) + "\n" + text::wrap(text, kWidth, "      ") + "\n";
}

// A flag and its value's name, when it takes one.
std::string with_value(std::string flag, std::string_view metavar) {
    if (!metavar.empty()) {
        flag += " " + std::string(metavar);
    }
    return flag;
}

// An option's flag as the help shows it, --[no-]name for a boolean, and its value's name.
std::string shown_flag(const config::GenerateField& f) {
    return with_value(f.action == config::FieldAction::boolean
                          ? "--[no-]" + f.flags.front().substr(2)
                          : f.flags.front(),
                      f.metavar);
}

// A record's member flags, which follow its item flag: each with its value's name and its help,
// and a member's --no- spelling, which reads as false, right after it.
void member_entries(std::string& out, const config::GenerateField& f) {
    for (const config::MemberFlag& member : f.member_flags) {
        entry(out, with_value(member.flag, member.metavar), member.help);
        const std::string negated = "--no-" + member.flag.substr(2);
        if (std::ranges::contains(f.false_flags, negated)) {
            entry(out, negated,
                  member.metavar.empty()
                      ? "turn off " + member.flag + " for the latest " + f.record_item
                      : "as " + member.flag + " false");
        }
    }
}

}  // namespace

std::string generate_options_help(const config::Model& model) {
    std::string out = text::wrap(
        "Each option is a flag, --name VALUE or --name=VALUE (the second for a value that starts "
        "with --); a key of the same name in a --config "
        "file, its dashes as underscores; and a variable, " +
            model.environment_prefix() + "NAME, or " +
            std::string(config::kSharedEnvironmentPrefix) +
            "NAME for an option every model shares.",
        kWidth, "");
    out += "\nConfiguration\n\n";
    entry(out, "--config FILE",
          "a TOML file of these options, read under the command line, whose values win, each "
          "array or value replacing the file's");
    entry(out, "--set NAME=VALUE",
          "a TOML value for an option, over the file and the options; NAME[N]=VALUE sets a "
          "record and NAME[N].MEMBER=VALUE its member, such as images[0].strength=0.5; "
          "repeatable, in order");
    entry(out, "--print-config",
          "print the composed configuration as TOML, the built-in defaults after it as comments, "
          "and stop");
    entry(out, "--save-config PATH", "save it to PATH, a new file, and stop");
    entry(out, "--only-non-defaults", "with either, leave the defaults out");
    entry(out, "--help", "show this");
    for (const config::OptionGroup& group : model.schema().groups) {
        std::string body;
        for (const std::string& name : group.names) {
            const config::GenerateField& f = *model.find_field(name);
            if (f.support == config::FieldSupport::runs) {
                entry(body, shown_flag(f), f.help);
                member_entries(body, f);
            }
        }
        if (body.empty()) {
            continue;
        }
        out += group.title + "\n";
        if (!group.help.empty()) {
            out += text::wrap(text::sentence(group.help), kWidth, "  ");
        }
        out += "\n" + body;
    }
    return out + text::wrap(
                     "The other options are taken where KinoMTL runs the value given or has "
                     "nothing to tune, and refused otherwise. kinomtl config inspect lists every "
                     "one: its flags, variable, type, default and how KinoMTL takes it.",
                     kWidth, "");
}

}  // namespace kinomtl::cli
