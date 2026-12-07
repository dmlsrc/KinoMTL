// A model's options, read from KinoMTL's declarations: the options every model shares
// (config/options.json) and the model's own file, which holds its restart stages, its layout (the
// groups its help, its starter and a printed configuration show the options in) and its
// implications. The reader spells each option's flags and variable from its name.
#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "config/field.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config {

// config/options.json, the options every model shares, embedded at build time.
std::span<const std::byte> shared_options();

// The prefix of the shared options' variables, KINOMTL_.
inline constexpr std::string_view kSharedEnvironmentPrefix = "KINOMTL_";

// The prefix of a model's own options' variables: KINOMTL_, the model's name in capitals, and _,
// such as KINOMTL_LTX2_.
std::string environment_prefix(std::string_view model);

struct SchemaFiles {
    std::string_view model;              // the model's display name, for messages
    std::span<const std::byte> options;  // the model's own options
    // The shared options; a test may give its own.
    std::span<const std::byte> shared = shared_options();
};

// An implication, expanded inside each layer: when `trigger` holds `value`, each implied option
// the layer leaves unset takes its value.
struct Implication {
    std::string trigger;
    text::Value value;
    std::vector<std::pair<std::string, text::Value>> implies;
};

// One of the layout's groups: its title, as the help heads it, an introduction, and its options'
// names in order.
struct OptionGroup {
    std::string title;
    std::string help;
    std::vector<std::string> names;
};

// A model's options as its declarations state them.
struct ModelSchema {
    std::string model;                  // the catalog's name, as its file gives it: "ltx2"
    std::vector<std::string> stages;    // its restarts' stages, which its options' policies name
    std::vector<GenerateField> fields;  // the shared options and its own, in the layout's order
    std::vector<Implication> implications;
    std::vector<OptionGroup> groups;
};

// The options `files` declare. Throws kinomtl::Error, naming the file and the option, for a
// document not in the declarations' form (a key missing or unknown, a value of another kind, a name
// that is no type or stage mode), a name that is not lowercase letters, digits and underscores, a
// name twice, a model's option with a shared option's name, a shared name that begins with the
// model's, a policy for a stage the model lacks, an option the layout lists twice or leaves out,
// an implication of an option that is not declared, a record's member flag described for no
// member a flag sets, and a running record's member flag without its value's name and help.
ModelSchema read_schema(const SchemaFiles& files);

}  // namespace kinomtl::config
