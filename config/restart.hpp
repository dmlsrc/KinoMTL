// A restart's run log as read for any model: the log decoded, its saved configuration admitted,
// and the objects every restart reads; and what
// composition takes of a restart, whose model reads the rest (config/model.hpp,
// ModelConfiguration::read_restart).
#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "config/generate_config.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config {

class Model;

// A restart's saved run as its model reads it: what composition takes of it. A model's own reading
// derives from it and keeps the rest for the model's command.
struct SavedRun {
    virtual ~SavedRun() = default;
    std::string model;   // the model that ran it, refused when it is not the one composed
    std::string stage;   // where the restart starts, as the model's stage locks name it
    text::Value values;  // the prepared saved layer, including resolved restart settings
    // Saved options that a choice from the saved layer or one above it replaces, each with the
    // options that make that choice. A choice must give text after composition and its source
    // rules (a prompt file read into its prompt). A layer above the saved one can supply the
    // option itself.
    std::vector<std::pair<std::string, std::vector<std::string>>> replaced_by;
    // Advisory receipt warnings for the command to log.
    std::vector<std::string> warnings;
};

// One decoded run log: its absolute path, root object, admitted flat configuration and outputs.
struct RestartRunLog {
    std::filesystem::path source;
    text::Value payload;
    text::Value values;
    text::Value outputs;
};

// Standard JSON in kRunFormat, its byte tags decoded, the model checked, then its flat
// configuration admitted with `admit`. Unknown saved options are refused, as other malformed
// current-format input is. Older formats require the build that wrote them.
RestartRunLog read_restart_run(const std::filesystem::path& run, const Model& model,
                               const std::function<void(const text::Value&)>& admit);

// restart_object: a recorded object, refused by the field's label when it is not one.
const text::Value& restart_object(const text::Value* value, std::string_view label,
                                  const std::filesystem::path& source);

}  // namespace kinomtl::config
