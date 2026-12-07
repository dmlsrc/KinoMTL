#include "config/config_file.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <span>
#include <string_view>
#include <vector>

#include "config/admission.hpp"
#include "config/generate_config.hpp"
#include "config/model.hpp"
#include "config/overrides.hpp"
#include "config/serialization.hpp"
#include "config/user_paths.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/toml.hpp"
#include "kinomtl/text/value.hpp"
#include "kinomtl/text/write.hpp"
#include "kinomtl/whole_file.hpp"

namespace kinomtl::config {

namespace {

text::Value read_config_file(const std::filesystem::path& given_path) {
    // The path with its ~ expanded, in its messages too; the bootstrap's model check names it as
    // given.
    const std::filesystem::path path = expand_user(given_path);
    const std::string label = text::display_bytes(path.native());
    const std::expected<std::string, std::error_code> bytes = read_whole_file(path);
    if (!bytes) {
        throw ConfigError("cannot read config " + label + ": " + bytes.error().message());
    }
    text::Value document;
    try {
        document = text::from_toml(text::parse_toml(*bytes));
    } catch (const Error& error) {
        throw ConfigError("invalid TOML in " + label + ": " + error.what());
    }
    try {
        document = decode_stored_values(std::move(document));
        if (!document.is(text::Value::Kind::table)) {
            throw Error("the configuration must be a table");
        }
    } catch (const Error& error) {
        throw ConfigError("invalid configuration in " + label + ": " + error.what());
    }
    return document;
}

// The bootstrap's model: the file's, then --model's, then a --set of model, LTX-2's when none
// chooses one; KinoMTL runs the model its schema is for alone. Sets `bootstrap.model` and whether
// a source chose it.
void select_model(Bootstrap& bootstrap, const Selection& selection) {
    const text::Value& file = bootstrap.file;
    const std::filesystem::path& config = bootstrap.config_file;
    std::optional<text::Value> selected;
    std::string source;  // where a refusal places the choice, as admission's messages do
    if (const text::Value* model = file.find("model"_option)) {
        selected = *model;
        source = text::display_bytes(config.native());
    }
    if (selection.model) {
        selected = text::Value::from_string(*selection.model);
        source = "--model";
    }
    for (std::size_t i = 0; i < selection.sets.size(); ++i) {
        const Assignment assignment =
            parse_set_argument(selection.sets[i], static_cast<int>(i + 1));
        if (!assignment.target.index && assignment.target.option == "model"_option) {
            selected = assignment.value;
            source = "--set #" + std::to_string(i + 1);
        }
    }
    if (!selected) {
        bootstrap.model = default_model();
        return;
    }
    const std::span<const std::string_view> runs = model_names();
    if (!selected->is(VKind::string) ||
        std::find(runs.begin(), runs.end(), selected->as_string()) == runs.end()) {
        // The command line's text as typed; a file's or --set's value, and the models, as TOML
        // spells them.
        std::vector<std::string> names(runs.begin(), runs.end());
        if (source == "--model") {
            throw ConfigError("--model takes " + text::either(names) + ", not " +
                              text::shown(*selection.model));
        }
        for (std::string& name : names) {
            name = text::quoted(name);
        }
        refuse_value(Admission{source}, std::string("model"_option), text::either(names),
                     *selected);
    }
    bootstrap.model = selected->as_string();
    bootstrap.model_chosen = true;
}

}  // namespace

Bootstrap read_bootstrap(const Selection& selection) {
    Bootstrap bootstrap;
    if (selection.config) {
        bootstrap.config_file = *selection.config;
        bootstrap.file = read_config_file(bootstrap.config_file);
    }
    select_model(bootstrap, selection);
    return bootstrap;
}

}  // namespace kinomtl::config
