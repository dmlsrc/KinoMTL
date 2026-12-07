#include "config/restart_selection.hpp"

#include <algorithm>
#include <map>
#include <utility>

#include "config/admission.hpp"
#include "config/defaults.hpp"
#include "config/environment.hpp"
#include "config/generate_config.hpp"
#include "config/model.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::config {

std::vector<std::string_view> restart_option_names(const Model& model) {
    std::vector<std::string_view> names = {"restart"_option};
    names.insert(names.end(), model.parts().restart_options.begin(),
                 model.parts().restart_options.end());
    return names;
}

std::optional<text::Value> restart_selection(const Model& model,
                                             const std::filesystem::path& config_file,
                                             EnvironmentLayer& environment, const text::Value& file,
                                             const text::Value& command_line,
                                             const text::Value& set) {
    const std::string file_label = config_file.string();
    const std::vector<std::string_view> names = restart_option_names(model);
    std::map<std::string, std::string> written;  // each option, by the last layer that gave it
    text::Value merged;                          // the restart request
    const std::pair<std::string, const text::Value*> layers[] = {
        {"environment", &environment.values},
        {file_label, &file},
        {std::string(kCommandLine), &command_line},
        {"--set", &set}};
    for (const auto& [label, layer] : layers) {
        for (const std::string_view name : names) {
            if (const text::Value* value = layer->find(name)) {
                written[std::string(name)] = label;
                merged.set(name, *value);
            }
        }
    }
    if (written.empty()) {
        return std::nullopt;
    }
    const text::Value* run = merged.find("restart"_option);
    if (run == nullptr || run->is(VKind::null) || run->as_string().empty()) {
        if (std::all_of(written.begin(), written.end(),
                        [](const auto& entry) { return entry.second == "environment"; })) {
            for (const std::string_view name : names) {
                environment.values.erase(name);
            }
            return std::nullopt;
        }
        std::vector<std::string> parts;
        for (const auto& [name, label] : written) {
            const auto variable = environment.variables.find(name);
            parts.push_back(name + " was set by " +
                            (label == "environment" && variable != environment.variables.end()
                                 ? variable->second
                                 : label));
        }
        throw ConfigError((config_file.empty() ? std::string("invocation") : file_label) +
                          ": restart, the run log a restart reads, is not given; " +
                          text::join(parts, "; "));
    }
    return merged;
}

// A field's effective value, or its default.
text::Value value_or_default(const Model& model, const text::Value& values, std::string_view path) {
    if (const text::Value* v = given(values, path)) {
        return *v;
    }
    const GenerateField* field = model.find_field(path);
    if (field == nullptr) {
        throw Error(model.name() + " has no field " + std::string(path));
    }
    return default_of(*field);
}

bool nonempty(const text::Value& value) {
    return value.is(VKind::array)    ? !value.items().empty()
           : value.is(VKind::string) ? !value.as_string().empty()
                                     : !value.is(VKind::null);
}

}  // namespace kinomtl::config
