// The composition of `kinomtl`'s configuration (generate_config.hpp, compose_generate), with its
// messages; the model's own parts come from its configuration (config/model.hpp).

#include <algorithm>
#include <cstdlib>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <utility>

#include "config/admission.hpp"
#include "config/config_file.hpp"
#include "config/environment.hpp"
#include "config/generate_config.hpp"
#include "config/grammars.hpp"
#include "config/layer_rules.hpp"
#include "config/model.hpp"
#include "config/overrides.hpp"
#include "config/restart.hpp"
#include "config/restart_selection.hpp"
#include "config/support_check.hpp"
#include "config/user_paths.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/unicode.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config {

namespace {

// Whether a configuration file's key or a KINOMTL_ variable that names no option is skipped with a
// warning, unknown_keys = "warn", rather than refused: --set's value over the command line's over
// the file's over the environment's, read before the layers are admitted. Any value but "warn"
// refuses, and admission refuses one unknown_keys does not take.
bool skips_unknown(const Model& model, const std::vector<Assignment>& sets, const text::Value& line,
                   const text::Value& file) {
    const std::string_view name = "unknown_keys"_option;
    std::optional<text::Value> mode;
    const std::string& variable = model.find_field(name)->variable;
    if (const char* raw = std::getenv(variable.c_str()); raw != nullptr && *raw != '\0') {
        mode = text::Value::from_string(raw);
    }
    for (const text::Value* layer : {&file, &line}) {
        if (const text::Value* value = layer->find(name)) {
            mode = *value;
        }
    }
    for (const Assignment& set : sets) {
        if (!set.target.index && set.target.option == name) {
            mode = set.value;
        }
    }
    return mode && mode->is(VKind::string) && mode->as_string() == "warn";
}

// Whether `value` gives text: a string with more than white space.
bool gives_text(const text::Value* value) {
    return value != nullptr && value->is(VKind::string) &&
           !text::strip_white_space(value->as_string()).empty();
}

}  // namespace

GenerateConfiguration compose_generate(const Model& model, Bootstrap bootstrap,
                                       const CommandLine& line) {
    if (bootstrap.model != model.name()) {
        throw Error("the bootstrap selected " + bootstrap.model + ", not " + model.name());
    }
    GenerateConfiguration c;
    c.model = &model;
    c.config_file = std::move(bootstrap.config_file);
    c.file = std::move(bootstrap.file);
    c.print_config = line.print_config;
    if (line.save_config) {
        c.save_config = expand_user(*line.save_config);
    }
    c.only_non_defaults = line.only_non_defaults;
    // Each --set admitted on its own, before the environment is read.
    std::vector<Assignment> assignments;
    for (std::size_t i = 0; i < line.sets.size(); ++i) {
        assignments.push_back(parse_set_argument(line.sets[i], static_cast<int>(i + 1)));
        admit_assignment(model, assignments.back());
    }
    // The command-line layer holds its values in its fields' order.
    for (const GenerateField& field : model.fields()) {
        if (const text::Value* value = value_at(line.layer, field.path)) {
            set_at(c.command_line, field.path, *value);
        }
    }
    // A configuration file's key or a KINOMTL_ variable that names no option: refused, or with
    // unknown_keys = "warn" skipped with a warning.
    const bool skip = skips_unknown(model, assignments, c.command_line, c.file);
    EnvironmentLayer environment = read_environment(model, skip, c.warnings);
    // Every layer admitted, the restart selected, then each layer's rules.
    const std::string file_label = c.config_file.string();
    const Admission environment_admission{"environment"};
    const Admission file_admission{file_label};
    const Admission line_admission{kCommandLine};
    const Admission saved_admission{"saved configuration"};
    const Admission set_admission{"--set"};
    admit_layer(model, environment_admission, environment.values);
    if (!c.config_file.empty()) {
        if (skip) {
            skip_unknown_keys(model, file_admission, c.file, c.warnings);
        }
        admit_layer(model, file_admission, c.file);
        for (const auto& [name, value] : c.file.members()) {
            if (value.is(VKind::null)) {
                c.authored_file_clears.insert(name);
            }
        }
    }
    admit_layer(model, line_admission, c.command_line);
    text::Value set_restart;  // --set's restart options, for the selection
    const std::vector<std::string_view> restart_names = restart_option_names(model);
    for (const Assignment& assignment : assignments) {
        if (!assignment.target.index &&
            std::find(restart_names.begin(), restart_names.end(), assignment.target.option) !=
                restart_names.end()) {
            set_restart.set(assignment.target.option, assignment.value);
        }
    }
    const std::optional<text::Value> restart =
        restart_selection(model, c.config_file, environment, c.file, c.command_line, set_restart);
    // A restart: the saved run, which the model reads, and its invocation prepared as the layer
    // under the file's, each failure placed under restart, then admitted as a layer of its own.
    std::shared_ptr<const SavedRun> saved_run;
    if (restart) {
        if (model.parts().read_restart == nullptr) {
            throw ConfigError("restart: " + model.name() + " cannot restart");
        }
        try {
            saved_run = model.parts().read_restart(model, *restart, [&](const text::Value& values) {
                // A layer's admission, then no source-only input.
                admit_layer(model, saved_admission, values);
                for (const GenerateField& field : model.fields()) {
                    if (field.source_only && value_at(values, field.path) != nullptr) {
                        throw ConfigError(std::string(field.path) +
                                          ": source-only input must be resolved before "
                                          "persistence");
                    }
                }
            });
            c.saved = saved_run->values;
        } catch (const ConfigError& error) {
            const std::string message = error.what();
            if (message.starts_with("restart:")) {
                throw;
            }
            throw ConfigError("restart: " + message);
        } catch (const Error& error) {
            throw ConfigError("restart: restart run " +
                              text::display_bytes(restart->find("restart"_option)->as_string()) +
                              ": " + error.what());
        }
        c.warnings.insert(c.warnings.end(), saved_run->warnings.begin(), saved_run->warnings.end());
        admit_layer(model, saved_admission, c.saved);
    }
    c.environment = std::move(environment.values);
    c.environment_variables = std::move(environment.variables);
    // A record collection the command line edits: its records from the layers below, admitted as
    // the command line's, which then holds its values in its fields' order again.
    if (!line.edits.empty()) {
        const text::Value below = text::merged(text::merged(c.environment, c.saved), c.file);
        text::Value edited;
        for (const auto& [path, reader] : line.edits) {
            set_at(edited, path, reader->edit(value_at(below, path)));
        }
        admit_layer(model, line_admission, edited);
        text::Value layer;
        for (const GenerateField& field : model.fields()) {
            const text::Value* value = value_at(edited, field.path);
            if (value == nullptr) {
                value = value_at(c.command_line, field.path);
            }
            if (value != nullptr) {
                set_at(layer, field.path, *value);
            }
        }
        c.command_line = std::move(layer);
    }
    std::set<std::string> environment_implied, file_implied, line_implied, set_implied;
    // Each layer's rules, its stack rules reading the layers below as their own rules left them.
    const text::Value nothing_below;
    apply_rules(model, environment_admission, c.environment, &environment_implied, true,
                &nothing_below);
    const text::Value under_file = text::merged(c.environment, c.saved);
    apply_rules(model, file_admission, c.file, &file_implied, true, &under_file);
    const text::Value under_line = text::merged(under_file, c.file);
    apply_rules(model, line_admission, c.command_line, &line_implied, true, &under_line);
    text::Value lower = text::merged(under_line, c.command_line);
    text::Value applied = lower;
    std::set<std::string> touched;
    for (const Assignment& assignment : assignments) {
        try {
            assign(applied, assignment.target, assignment.value);
        } catch (const GrammarError& error) {
            throw ConfigError("--set #" + std::to_string(assignment.ordinal) + ": " +
                              error.message);
        }
        touched.insert(assignment.target.option);
    }
    // Indexed assignments change an existing collection. Copy the resulting whole option into
    // the --set layer so its rules run once, after all ordered edits.
    text::Value set_layer;
    for (const std::string& option : touched) {
        set_layer.set(option, *applied.find(option));
    }
    admit_layer(model, set_admission, set_layer);
    apply_rules(model, set_admission, set_layer, &set_implied, true, &lower);
    c.intent = text::merged(lower, set_layer);
    // A choice from the saved layer or one above it replaces a saved option if the choice still
    // gives text after composition. A higher layer can clear the choice or supply the option
    // itself.
    if (saved_run) {
        // Whether a layer above the saved one gives `path` a value, a clear among them.
        const auto above = [&](std::string_view path) {
            return value_at(c.file, path) != nullptr || value_at(c.command_line, path) != nullptr ||
                   value_at(set_layer, path) != nullptr;
        };
        for (const auto& [option, choices] : saved_run->replaced_by) {
            const bool chosen = std::ranges::any_of(choices, [&](const std::string& choice) {
                return gives_text(given(c.intent, choice)) &&
                       (value_at(c.saved, choice) != nullptr || above(choice));
            });
            if (chosen && !above(option)) {
                erase_at(c.saved, option);
                erase_at(c.intent, option);
            }
        }
    }
    const std::set<std::string> none;
    struct Layer {
        const text::Value& values;
        const std::set<std::string>& implied;
        Admission admission;
    };
    const Layer layers[] = {{c.environment, environment_implied, environment_admission},
                            {c.saved, none, saved_admission},
                            {c.file, file_implied, file_admission},
                            {c.command_line, line_implied, line_admission},
                            {set_layer, set_implied, set_admission}};
    const std::span stack(layers);
    // A generated name's layer clears the exact path. Check only the layer that last set or
    // cleared that path, so an explicit choice can resolve a conflict in an earlier layer.
    const auto output_layer = std::find_if(stack.rbegin(), stack.rend(), [](const Layer& layer) {
        return value_at(layer.values, "output"_option) != nullptr;
    });
    if (output_layer != stack.rend()) {
        refuse_output_conflict(output_layer->admission, output_layer->values);
    }
    // What only an implication gave, which the printed configuration leaves out: where the highest
    // layer that holds the path gave it so. The saved layer's values are all inherited, which a
    // printed configuration keeps.
    for (std::size_t i = 0; i < stack.size(); ++i) {
        for (const std::string& path : stack[i].implied) {
            bool above = false;
            for (std::size_t j = i + 1; j < stack.size(); ++j) {
                above = above || value_at(stack[j].values, path) != nullptr;
            }
            if (!above) {
                c.unprinted.insert(path);
            }
        }
    }
    c.effective = effective_values(model, c.intent);
    const ModelConfiguration& parts = model.parts();
    if (saved_run && saved_run->model != model.name()) {
        throw ConfigError("restart: source model " + text::shown_quoted(saved_run->model) +
                          " cannot restart as " + text::shown_quoted(model.name()));
    }
    if (parts.check_records != nullptr) {
        parts.check_records(model, c.effective);
    }
    if (parts.refuse_resource_only_work != nullptr) {
        parts.refuse_resource_only_work(model, c.effective, saved_run != nullptr);
    }
    if (saved_run && parts.refuse_restart_changes != nullptr) {
        parts.refuse_restart_changes(model, c.effective, effective_values(model, c.saved),
                                     saved_run->stage);
    }
    if (c.only_non_defaults && !c.print_config && !c.save_config) {
        throw ConfigError("--only-non-defaults requires --print-config or --save-config");
    }
    check_support(c);
    c.restart = std::move(saved_run);
    return c;
}

}  // namespace kinomtl::config
