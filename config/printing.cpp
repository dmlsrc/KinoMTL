// The printed configuration (generate_config.hpp, configuration_text).

#include <set>
#include <utility>

#include "config/generate_config.hpp"
#include "config/model.hpp"
#include "config/serialization.hpp"
#include "config/user_paths.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/text/toml.hpp"
#include "kinomtl/text/unicode.hpp"
#include "kinomtl/text/value.hpp"
#include "kinomtl/text/write.hpp"

namespace kinomtl::config {

namespace {

// The paths of `model`'s fields written so: as a multiline string, or a large integer as a string.
std::set<std::string> paths_written(const Model& model, bool GenerateField::* serialized) {
    std::set<std::string> paths;
    for (const GenerateField& field : model.fields()) {
        if (field.*serialized) {
            paths.insert(field.path);
        }
    }
    return paths;
}

// `values` as dump_config writes `model`'s, each option in the layout's order.
std::string dump_model_config(const Model& model, const text::Value& values) {
    text::Value ordered;
    for (const GenerateField& field : model.fields()) {
        if (const text::Value* value = values.find(field.path)) {
            ordered.set(field.path, *value);
        }
    }
    return text::dump_config(ordered, paths_written(model, &GenerateField::multiline),
                             paths_written(model, &GenerateField::stringify_large_int));
}

// The composed layers as TOML, what only an implication or an environment fallback gave left
// out; the model's printed rules (its serialization phase, and KinoMTL's own: what the run ignores
// is not printed, so the file reads back to the same run); a field's text stripped where its
// serialization strips it; authored clears and clears needed to prevent a lower value returning.
std::string intent_text(const GenerateConfiguration& c) {
    const Model& model = *c.model;
    text::Value values = c.intent;
    for (const std::string& path : c.unprinted) {
        values.erase(path);
    }
    for (const ValuesRule rule : model.parts().printed_rules) {
        rule(values);
    }
    for (const GenerateField& field : model.fields()) {
        const text::Value* text = field.strip ? given(values, field.path) : nullptr;
        if (text != nullptr && text->is(VKind::string)) {
            // A field written stripped of Unicode's white space, as its effective value is.
            set_at(values, field.path,
                   text::Value::from_string(text::strip_white_space(text->as_string())));
        }
    }
    values.set("model"_option, text::Value::from_string(model.name()));
    return dump_model_config(model, encode_config_values(c, std::move(values)));
}

// The built-in defaults, the home paths expanded: every option that has one.
std::string defaults_text(const Model& model) {
    text::Value root;
    for (const GenerateField& field : model.fields()) {
        if (field.default_toml.empty()) {
            continue;
        }
        text::Value value =
            text::from_toml(*text::parse_toml("v = " + field.default_toml).find("v"));
        if (field.type == FieldType::path && value.is(VKind::string)) {
            value = text::Value::from_string(expand_user(value.as_string()).string());
        }
        set_at(root, field.path, std::move(value));
    }
    return dump_model_config(model, encode_stored_values(std::move(root)));
}

}  // namespace

std::string configuration_text(const GenerateConfiguration& configuration) {
    std::string text = intent_text(configuration);
    if (!configuration.only_non_defaults) {
        std::string reference;
        const std::string all = defaults_text(*configuration.model);
        std::size_t start = 0;
        while (start < all.size()) {
            const std::size_t end = all.find('\n', start);
            const std::string line = all.substr(start, end - start);
            reference += (reference.empty() ? "" : "\n") + (line.empty() ? "#" : "# " + line);
            if (end == std::string::npos) {
                break;
            }
            start = end + 1;
        }
        text += "\n# Built-in defaults for reference only; these comments are not inputs.\n" +
                reference + "\n";
    }
    return text;
}

}  // namespace kinomtl::config
