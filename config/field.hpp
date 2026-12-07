// An option as KinoMTL declares it (config/options.json, the options every model shares, and each
// model's own): its name, type, default, limits, choices and restart policies, and how KinoMTL
// takes it; its flags and its variable, which the reader spells from the name.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace kinomtl::config {

// How KinoMTL takes an option.
enum class FieldSupport : std::uint8_t {
    runs,       // read into the run
    one_value,  // KinoMTL runs one value, `fixed`; another is refused by name
    planned,    // a feature still to come: admitted, no effect
};

// An option's type: the values it admits.
enum class FieldType : std::uint8_t {
    boolean,
    integer,
    number,  // an integer or a float
    text,
    path,         // a nonempty string
    choice,       // one of the option's choices
    text_choice,  // the same, a string limited to choices
    integers,
    numbers,
    texts,
    seed,  // an unsigned 64-bit integer, or its decimal string
    seeds,
    onset_trim,  // auto, off, none or milliseconds, a number or its string
    images,
    adapters,
    choice_or_number,   // one of the option's choices, or a number within its limits
    choice_or_integer,  // one of the option's choices, or an integer within its limits
};

// How the command line gives an option, by its type.
enum class FieldAction : std::uint8_t {
    store,    // --name VALUE, the last given winning
    boolean,  // --name sets true, --no-name false
    seed,     // --seed and --seeds: one or more values, each a comma list
    record,   // --image (or --adapter) starts an item, its member flags set the latest
    append,   // --name VALUE, each one more item of a list of texts, taken whole
};

// The names the declarations give a type and a way of taking an option, and `config inspect`'s
// name for an action: "text_choice", "one value", "record". Each switch covers every enumerator, so
// one without a name fails the build; a value that is no enumerator is named "".
std::string_view name_of(FieldType type);
std::string_view name_of(FieldSupport support);
std::string_view name_of(FieldAction action);

// An option at a restart from a saved run's stage: open, a value the restart may change; locked,
// one the saved run fixed, whose change is refused; and irrelevant, one the stage does not read,
// ignored or, when given, refused.
enum class StageMode : std::uint8_t { open, locked, ignored, refused };

// An option's mode at a restart from `stage`, with the reason a refusal quotes; no stage for a
// shared option locked at every restart.
struct StagePolicy {
    std::string stage;
    StageMode mode = StageMode::open;
    std::string reason;
};

// A record member's flag as the help lists it: the flag, its value's name and its help.
struct MemberFlag {
    std::string flag;
    std::string metavar;
    std::string help;

    bool operator==(const MemberFlag&) const = default;
};

struct GenerateField {
    std::string path;  // the option's name, which is its key: "width"
    FieldType type = FieldType::text;
    FieldSupport support = FieldSupport::planned;
    FieldAction action = FieldAction::store;
    bool shared = false;             // KinoMTL's, every model's
    bool nullable = false;           // unset by default
    std::vector<std::string> flags;  // every spelling the command line takes
    // A boolean's --no- spelling, or a record's for a boolean member, which reads as false.
    std::vector<std::string> false_flags;
    // The variable the option is read from: KINOMTL_NAME for a shared option, KINOMTL_MODEL_NAME
    // for a model's own, unless it names another; empty for none.
    std::string variable;
    std::string default_toml;  // KinoMTL's default as TOML; empty when unset
    std::vector<std::string> choices;
    // The numeric limits, for an integer, a number and their arrays.
    std::optional<double> minimum;
    std::optional<double> maximum;
    bool exclusive_minimum = false;
    // A record collection's item, as its flags spell it (image), its members in their order, and
    // those each record must give; empty for any other option.
    std::string record_item;
    std::vector<std::string> record_members;
    std::vector<std::string> record_required;
    // Its member flags as the help lists them after the item flag, in the members' order: each
    // member's but the path's, with its value's name and its help; empty for any other option, and
    // for a record not run that describes none.
    std::vector<MemberFlag> member_flags;
    // The endings a path must take, in any case; empty for any.
    std::vector<std::string> suffixes;
    // A path whose leading ~ the command line expands, as the environment and --image expand any
    // path's.
    bool expand_home = false;
    // A fixed option's value as TOML; empty when KinoMTL takes it only absent.
    std::string fixed;
    // Why a fixed option takes only that, in KinoMTL's refusal.
    std::string reason;
    std::string metavar;
    std::string help;
    // The starter's value for a running option, as TOML: `starter`, which it sets; else `example`,
    // which it shows commented out in place of the default, or the only value it shows for an
    // option without one. Empty for none.
    std::string starter;
    std::string example;
    // A source-only input, which a run log's saved configuration may not hold: it is read into
    // the option it stands for (prompt_file into prompt, auto_duration into frames).
    bool source_only = false;
    // A list of texts the command line takes one item at a time, each flag's value one item
    // whatever it holds, commas included (FieldAction::append).
    bool repeated = false;
    // How the value is written: stripped of Unicode's white space at its ends, as a prompt is for
    // the tokenizer (text::strip_white_space), as a multiline string, a large integer as a string,
    // and left out when it is cleared.
    bool strip = false;
    bool multiline = false;
    bool stringify_large_int = false;
    bool drop_when_none = false;
    // The value may also be a fraction, N/D, as text, from the command line, the environment, a
    // file or a saved run alike.
    bool fraction = false;
    // The stages where the option is not open at a restart.
    std::vector<StagePolicy> restart;

    // Its mode at a restart from `stage`, open unless a policy says otherwise.
    StagePolicy at_restart(std::string_view stage) const;
};

}  // namespace kinomtl::config
