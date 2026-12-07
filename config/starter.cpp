// `kinomtl config init`'s starter configuration (generate_config.hpp, starter_configuration),
// written from the model's declarations.

#include <string>
#include <string_view>
#include <vector>

#include "config/admission.hpp"
#include "config/field.hpp"
#include "config/generate_config.hpp"
#include "config/model.hpp"
#include "config/schema_reader.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/write.hpp"

namespace kinomtl::config {

namespace {

constexpr std::size_t kWidth = 100;  // the starter's lines, at most

// The value an option's line shows: the starter's, its example, a switch's other value, or its
// default.
std::string shown_value(const GenerateField& f) {
    if (!f.starter.empty()) {
        return f.starter;
    }
    if (!f.example.empty()) {
        return f.example;
    }
    if (f.type == FieldType::boolean) {
        return f.default_toml == "true" ? "false" : "true";
    }
    return f.default_toml;
}

// One option: its help, in its own case, since it may begin with a value (mlx, auto), what it
// takes, its default and its variable, then its line, set for the model and a starter value,
// commented out for the rest.
std::string option_block(const Model& model, const GenerateField& f) {
    std::string out = text::wrap(f.help + (f.help.ends_with('.') ? "" : "."), kWidth, "# ") + "#\n";
    out += text::wrap("Takes: " + takes_text(model, f) + ".", kWidth, "# ");
    out += "# Default: " + (f.default_toml.empty() ? std::string("unset") : f.default_toml) + ".\n";
    if (!f.variable.empty()) {
        out += "# Variable: " + f.variable + ".\n";
    }
    if (f.path == "model"_option) {
        return out + f.path + " = " + text::quoted(model.name()) + "\n";
    }
    return out + (f.starter.empty() ? "# " : "") + f.path + " = " + shown_value(f) + "\n";
}

}  // namespace

std::string starter_configuration(const Model& model, std::string_view command) {
    std::vector<std::string> set = {std::string("model"_option)};
    for (const GenerateField& f : model.fields()) {
        if (f.support == FieldSupport::runs && !f.starter.empty()) {
            set.push_back(f.path);
        }
    }
    std::string named = set.front();
    for (std::size_t i = 1; i < set.size(); ++i) {
        named += (i + 1 == set.size() ? " and " : ", ") + set[i];
    }
    std::string out = "# A KinoMTL configuration for " + std::string(model.parts().files().model) +
                      ". Run it with:\n#\n#   " + std::string(command) + "\n#\n";
    out += text::wrap(
        "Only " + named + (set.size() == 1 ? " is" : " are") +
            " set. Every other option KinoMTL runs follows in its group, commented out at its "
            "default or at an example: uncomment one to set it. An option's variable sets it "
            "under this file, and its flag over it. kinomtl config inspect lists every option, "
            "those KinoMTL takes at one value or not yet among them.",
        kWidth, "# ");
    for (const OptionGroup& group : model.schema().groups) {
        std::string body;
        for (const std::string& name : group.names) {
            const GenerateField& f = *model.find_field(name);
            if (f.support == FieldSupport::runs) {
                body += "\n" + option_block(model, f);
            }
        }
        if (body.empty()) {
            continue;
        }
        out += "\n\n# == " + group.title + " ==\n";
        if (!group.help.empty()) {
            out += "#\n" + text::wrap(text::sentence(group.help), kWidth, "# ");
        }
        out += body;
    }
    return out;
}

}  // namespace kinomtl::config
