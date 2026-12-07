#include "config/layer_rules.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <set>

#include "config/admission.hpp"
#include "config/generate_config.hpp"
#include "config/model.hpp"
#include "config/overrides.hpp"
#include "config/prompt_source.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/text/unicode.hpp"

namespace kinomtl::config {

namespace {

// Each shared rule's declared paths.
constexpr std::string_view kPromptFilePaths[] = {"prompt"_option, "prompt_file"_option};
constexpr std::string_view kSeedSelectionPaths[] = {"seed"_option, "seeds"_option};
constexpr std::string_view kOutputSelectionPaths[] = {
    "output"_option, "output_dir"_option, "output_prefix"_option, "output_suffix"_option};
constexpr auto kGeneratedOutputPaths = std::span(kOutputSelectionPaths).subspan<1>();

}  // namespace

void prompt_file_rule(const Admission& a, text::Value& layer) {
    const text::Value* file = given(layer, "prompt_file"_option);
    if (file == nullptr) {
        return;
    }
    if (given(layer, "prompt"_option) != nullptr) {
        fail(a, "prompt and prompt_file cannot both be set in the same layer");
    }
    if (!file->is(VKind::string)) {
        refuse_value(a, std::string("prompt_file"_option), "a path", *file);
    }
    std::string prompt;
    try {
        prompt = read_prompt_file(file->as_string());
    } catch (const Error& refused) {
        fail(a, refused.what());
    }
    erase_at(layer, "prompt_file"_option);
    set_at(layer, "prompt"_option, text::Value::from_string(std::move(prompt)));
}

void seed_selection(text::Value& layer) {
    const bool scalar = given(layer, "seed"_option) != nullptr;
    const bool multiple = given(layer, "seeds"_option) != nullptr;
    if (scalar && multiple) {
        throw ConfigError("seed and seeds are mutually exclusive");
    }
    if (scalar || multiple) {
        const std::string_view cleared = scalar ? "seeds"_option : "seed"_option;
        set_at(layer, cleared, text::Value::make_null());
    }
}

void output_selection(text::Value& layer) {
    if (given(layer, "output"_option) == nullptr &&
        std::ranges::any_of(kGeneratedOutputPaths, [&](std::string_view path) {
            return value_at(layer, path) != nullptr;
        })) {
        set_at(layer, "output"_option, text::Value::make_null());
    }
}

void refuse_output_conflict(const Admission& a, const text::Value& layer) {
    if (given(layer, "output"_option) == nullptr) {
        return;
    }
    for (const std::string_view path : kGeneratedOutputPaths) {
        if (given(layer, path) != nullptr) {
            fail(a, "output conflicts with " + std::string(path) +
                        " in the same layer. Choose an exact path or a generated name.");
        }
    }
}

void drop_inactive_output_naming(text::Value& values) {
    if (given(values, "output"_option) != nullptr) {
        for (const std::string_view path : kGeneratedOutputPaths) {
            if (given(values, path) != nullptr) {
                erase_at(values, path);
            }
        }
    }
}

std::span<const std::string_view> shared_rule_paths(SourceRule rule) {
    return rule == prompt_file_rule ? std::span<const std::string_view>(kPromptFilePaths)
                                    : std::span<const std::string_view>();
}

std::span<const std::string_view> shared_rule_paths(LayerRule rule) {
    if (rule == seed_selection) {
        return kSeedSelectionPaths;
    }
    if (rule == output_selection) {
        return kOutputSelectionPaths;
    }
    return {};
}

std::vector<std::string_view> shared_rules_paths() {
    std::vector<std::string_view> paths;
    for (const std::span<const std::string_view> declared :
         {std::span<const std::string_view>(kPromptFilePaths),
          std::span<const std::string_view>(kSeedSelectionPaths),
          std::span<const std::string_view>(kOutputSelectionPaths)}) {
        paths.insert(paths.end(), declared.begin(), declared.end());
    }
    return paths;
}

namespace {

// implications: each trigger holding its value, such as save_all_sidecars = true, sets the paths
// it implies in its own layer, unless the layer set them.
void expand_implications(const Model& model, text::Value& layer, std::set<std::string>* implied) {
    for (const Implication& implication : model.schema().implications) {
        const text::Value* trigger = given(layer, implication.trigger);
        if (trigger == nullptr || !(*trigger == implication.value)) {
            continue;
        }
        for (const auto& [path, value] : implication.implies) {
            if (value_at(layer, path) == nullptr) {
                set_at(layer, path, value);
                if (implied != nullptr) {
                    implied->insert(path);
                }
            }
        }
    }
}

}  // namespace

// One input layer prepared by the rules in their phases, once every layer is admitted, the stack
// rules last, reading `below`; a run's already composed configuration, before it is saved, by the
// pure rules alone, without `sources` and with no layers below. `implied`, when given, gets the
// paths save-all set, which a printed configuration leaves out.
void apply_rules(const Model& model, const Admission& a, text::Value& layer,
                 std::set<std::string>* implied, bool sources, const text::Value* below) {
    const ModelConfiguration& parts = model.parts();
    if (sources) {
        for (const SourceRule rule : parts.source_rules) {
            rule(a, layer);
        }
    }
    // A rule's refusal, placed under the layer's source.
    const auto run = [&](const LayerRule rule) {
        try {
            rule(layer);
        } catch (const ConfigError& error) {
            fail(a, error.what());
        }
    };
    for (const LayerRule rule : parts.before_implications) {
        run(rule);
    }
    expand_implications(model, layer, implied);
    for (const LayerRule rule : parts.after_implications) {
        run(rule);
    }
    for (const StackRule rule : parts.stack_rules) {
        try {
            rule(layer, below);
        } catch (const ConfigError& error) {
            fail(a, error.what());
        }
    }
}

text::Value effective_values(const Model& model, const text::Value& intent) {
    text::Value values = intent;
    for (const ValuesRule rule : model.parts().effective_rules) {
        rule(values);
    }
    for (const GenerateField& field : model.fields()) {
        const text::Value* v = value_at(values, field.path);
        if (v == nullptr) {
            continue;
        }
        if (field.drop_when_none && v->is(VKind::null)) {
            erase_at(values, field.path);
        } else if (field.strip && v->is(VKind::string)) {
            const std::string stripped(text::strip_white_space(v->as_string()));
            set_at(values, field.path, text::Value::from_string(stripped));
        }
    }
    return values;
}

}  // namespace kinomtl::config
