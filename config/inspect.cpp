// `kinomtl config inspect`'s options as JSON (generate_config.hpp, inspect_options_json).

#include <optional>
#include <string_view>
#include <utility>

#include "config/field.hpp"
#include "config/generate_config.hpp"
#include "config/model.hpp"
#include "kinomtl/text/close_match.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/write.hpp"

namespace kinomtl::config {

std::string inspect_options_json(const Model& model, std::optional<std::string_view> option) {
    if (option && model.find_field(*option) == nullptr) {
        throw ConfigError(model.name() + " has no option " + text::shown(*option) +
                          text::did_you_mean(*option, model.names()));
    }
    const auto list = [](const std::vector<std::string>& items) {
        std::vector<std::string> quoted;
        for (const std::string& item : items) {
            quoted.push_back(text::quoted(item));
        }
        return "[" + text::join(quoted, ", ") + "]";
    };
    std::vector<std::string> options;
    for (const GenerateField& f : model.fields()) {
        if (option && f.path != *option) {
            continue;
        }
        std::string entry = "  {\"name\": " + text::quoted(f.path);
        entry += ", \"type\": \"" + std::string(name_of(f.type)) + "\"";
        entry += ", \"takes\": \"" + std::string(name_of(f.support)) + "\"";
        entry += ", \"shared\": " + std::string(f.shared ? "true" : "false");
        entry += ", \"action\": \"" + std::string(name_of(f.action)) + "\"";
        entry += ", \"flags\": " + list(f.flags);
        entry += ", \"false_flags\": " + list(f.false_flags);
        entry += ", \"variable\": " +
                 (f.variable.empty() ? std::string("null") : text::quoted(f.variable));
        entry += ", \"choices\": " + list(f.choices);
        entry += ", \"default_toml\": " +
                 (f.default_toml.empty() ? std::string("null") : text::quoted(f.default_toml));
        entry += ", \"fixed\": " + (f.support == FieldSupport::one_value ? text::quoted(f.fixed)
                                                                         : std::string("null"));
        entry += ", \"nullable\": " + std::string(f.nullable ? "true" : "false");
        const auto limit = [](const std::optional<double>& value) {
            return value ? text::toml_float(*value) : std::string("null");
        };
        entry += ", \"minimum\": " + limit(f.minimum);
        entry += ", \"maximum\": " + limit(f.maximum);
        entry += ", \"exclusive_minimum\": " + std::string(f.exclusive_minimum ? "true" : "false");
        entry +=
            ", \"reason\": " + (f.reason.empty() ? std::string("null") : text::quoted(f.reason));
        entry += ", \"help\": " + (f.help.empty() ? std::string("null") : text::quoted(f.help));
        entry += "}";
        options.push_back(std::move(entry));
    }
    return "{\"model\": " + text::quoted(model.name()) + ", \"options\": [\n" +
           text::join(options, ",\n") + "\n]}\n";
}

}  // namespace kinomtl::config
