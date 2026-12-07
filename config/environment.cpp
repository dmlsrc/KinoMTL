#include "config/environment.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "config/admission.hpp"
#include "config/field.hpp"
#include "config/generate_config.hpp"
#include "config/grammars.hpp"
#include "config/model.hpp"
#include "config/option_text.hpp"
#include "config/overrides.hpp"
#include "config/user_paths.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/program.hpp"
#include "kinomtl/text/close_match.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::config {

namespace {

// `variable`'s text as `field`'s value: a path with its leading ~ expanded (expand_user); a
// record collection as a TOML array of tables, as --set gives one; and any other value as the
// command line reads its type (option_text.hpp), a boolean as true, false, 1 or 0. Throws
// ConfigError, naming the variable, for text the type or grammar does not read.
text::Value variable_value(const Model& model, const GenerateField& field,
                           std::string_view variable, std::string_view text) {
    if (field.type == FieldType::images || field.type == FieldType::adapters) {
        text::Value records = parse_config_value(text);
        if (!records.is(VKind::array)) {
            throw ConfigError(
                std::string(variable) +
                " takes a TOML array of tables, such as [{ path = \"a.png\" }], not " +
                text::shown(text));
        }
        return records;
    }
    try {
        if (field.type == FieldType::path) {
            return text::Value::from_string(expand_user(std::string(text)).string());
        }
        return option_text_value(model, field, text);
    } catch (const OptionTextError& error) {
        throw ConfigError(std::string(variable) + " " + error.what());
    } catch (const GrammarError& error) {
        throw ConfigError(std::string(variable) + ": " + error.message);
    }
}

}  // namespace

// The environment's layer: an unknown variable with the shared prefix or the model's refused, the
// closest known one suggested, or skipped with a warning; another model's variables left alone;
// each option from its variable when it is set and not empty, read and admitted, the variable
// named.
EnvironmentLayer read_environment(const Model& model, bool skip_unknown,
                                  std::vector<std::string>& warnings) {
    std::vector<std::string> known;
    for (const GenerateField& field : model.fields()) {
        if (!field.variable.empty()) {
            known.push_back(field.variable);
        }
    }
    std::sort(known.begin(), known.end());
    // Each other model's prefix, whose variables are that model's to read.
    std::vector<std::string> others;
    for (const std::string_view name : model_names()) {
        if (name != model.name()) {
            others.push_back(environment_prefix(name));
        }
    }
    std::vector<std::string> unknown;
    for (const std::string_view text : environment_entries()) {
        const std::string name(text.substr(0, text.find('=')));
        const bool another = std::any_of(others.begin(), others.end(),
                                         [&](const std::string& p) { return name.starts_with(p); });
        if (name.starts_with(kSharedEnvironmentPrefix) && !another &&
            !std::binary_search(known.begin(), known.end(), name)) {
            unknown.push_back(name);
        }
    }
    std::sort(unknown.begin(), unknown.end());
    for (const std::string& name : unknown) {
        const std::string message =
            name + " names no option of " + model.name() + text::did_you_mean(name, known);
        if (!skip_unknown) {
            throw ConfigError(message);
        }
        warnings.push_back("environment: skipped " + name + ", which" +
                           message.substr(name.size()));
    }
    EnvironmentLayer layer;
    for (const GenerateField& field : model.fields()) {
        if (field.variable.empty()) {
            continue;
        }
        const char* raw = std::getenv(field.variable.c_str());
        if (raw == nullptr || *raw == '\0') {
            continue;  // unset, or empty, which is the same
        }
        text::Value value = variable_value(model, field, field.variable, raw);
        admit_value(model, Admission{field.variable}, field, value, field.path);
        set_at(layer.values, field.path, std::move(value));
        layer.variables[field.path] = field.variable;
    }
    return layer;
}

}  // namespace kinomtl::config
