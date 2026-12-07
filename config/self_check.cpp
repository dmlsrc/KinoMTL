#include "config/self_check.hpp"

#include <algorithm>
#include <set>
#include <string>
#include <vector>

#include "config/layer_rules.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::config {

std::vector<std::string_view> named_paths(const std::string& model,
                                          const ModelConfiguration& parts) {
    std::vector<std::string_view> paths(generic_named_paths().begin(), generic_named_paths().end());
    const std::span<const std::string_view> own = model_named_paths(model);
    paths.insert(paths.end(), own.begin(), own.end());
    const auto add = [&](std::span<const std::string_view> declared) {
        paths.insert(paths.end(), declared.begin(), declared.end());
    };
    for (const SourceRule rule : parts.source_rules) {
        add(shared_rule_paths(rule));
    }
    for (const auto* rules : {&parts.before_implications, &parts.after_implications}) {
        for (const LayerRule rule : *rules) {
            add(shared_rule_paths(rule));
        }
    }
    std::sort(paths.begin(), paths.end());
    paths.erase(std::unique(paths.begin(), paths.end()), paths.end());
    return paths;
}

void check_names(const ModelSchema& schema, std::span<const std::string_view> paths) {
    std::set<std::string_view> known;
    for (const GenerateField& field : schema.fields) {
        known.insert(field.path);
    }
    std::vector<std::string> missing;
    for (const std::string_view path : paths) {
        if (!known.contains(path)) {
            missing.emplace_back(path);
        }
    }
    if (!missing.empty()) {
        throw Error("KinoMTL's code names " + text::join(missing, ", ") + ", which " +
                    schema.model + " does not declare");
    }
}

void check_generic_names(const ModelSchema& schema) {
    std::vector<std::string> model_own;
    for (const std::string_view name : generic_named_paths()) {
        const auto found = std::find_if(schema.fields.begin(), schema.fields.end(),
                                        [&](const GenerateField& f) { return f.path == name; });
        if (found != schema.fields.end() && !found->shared) {
            model_own.emplace_back(name);
        }
    }
    if (!model_own.empty()) {
        throw Error("the code every model runs names " + text::join(model_own, ", ") + ", " +
                    schema.model + "'s own");
    }
}

void check_shared_rules() {
    const std::vector<std::string_view> declared = shared_rules_paths();
    std::vector<std::string> undeclared;
    for (const std::string_view path : shared_rule_named_paths()) {
        if (std::find(declared.begin(), declared.end(), path) == declared.end()) {
            undeclared.emplace_back(path);
        }
    }
    if (!undeclared.empty()) {
        throw Error("the shared layer rules name " + text::join(undeclared, ", ") +
                    ", which none of them declares");
    }
}

}  // namespace kinomtl::config
