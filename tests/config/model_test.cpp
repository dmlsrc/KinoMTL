// A model as composition takes it (config/model.hpp): the catalog, which holds LTX-2 alone and
// gives it by name, the same model each time; the index over a model's fields; and composition,
// printing, config inspect and the help taking the model they are given, so that a second model
// read from LTX-2's parts composes in the same process as the catalog's, each configuration naming
// its own.
#include "config/model.hpp"

#include <algorithm>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "cli/generate_help.hpp"
#include "config/config_file.hpp"
#include "config/field.hpp"
#include "config/generate_config.hpp"
#include "config/ltx2/model.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/value.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

void check_catalog() {
    const std::span<const std::string_view> names = config::model_names();
    KINOMTL_EXPECT(
        names.size() == 1 && names.front() == "ltx2" && config::default_model() == "ltx2",
        "the catalog holds LTX-2 alone, its default");
    const config::Model& ltx2 = config::model_named("ltx2");
    KINOMTL_EXPECT(&config::model_named("ltx2") == &ltx2 && ltx2.name() == "ltx2",
                   "the catalog gives a model by its name, the same one each time");
    std::string refusal;
    try {
        config::model_named("flux2");
    } catch (const Error& error) {
        refusal = error.what();
    }
    KINOMTL_EXPECT(refusal == "KinoMTL has no model flux2", "a name the catalog lacks: " + refusal);
}

void check_index() {
    const config::Model& model = config::model_named("ltx2");
    const config::GenerateField* width = model.find_field("width");
    KINOMTL_EXPECT(
        width != nullptr && width->path == "width" && model.find_field("nonesuch") == nullptr,
        "options by name");
    const std::vector<std::string>& names = model.names();
    KINOMTL_EXPECT(
        names.size() == 145 && std::is_sorted(names.begin(), names.end()) &&
            std::binary_search(names.begin(), names.end(), "vae_temporal_tile_frames") &&
            std::binary_search(names.begin(), names.end(), "output_dir") &&
            std::binary_search(names.begin(), names.end(), "reference_video_stage") &&
            std::binary_search(names.begin(), names.end(), "reference_video_filter") &&
            std::binary_search(names.begin(), names.end(), "draft_adapter_step_strengths") &&
            std::binary_search(names.begin(), names.end(), "draft_adapter_sigma_window") &&
            std::binary_search(names.begin(), names.end(), "refiner_adapter_step_strengths") &&
            std::binary_search(names.begin(), names.end(), "refiner_adapter_sigma_window"),
        "every name, the shared options' among them, sorted");
    KINOMTL_EXPECT(model.field_of_type(config::FieldType::seed).path == "seed" &&
                       model.field_of_type(config::FieldType::seeds).path == "seeds",
                   "a seed action's two targets");
    KINOMTL_EXPECT(model.environment_prefix() == "KINOMTL_LTX2_", "the model's variables' prefix");
    KINOMTL_EXPECT(model.find_field("model_generation")->default_toml == "\"2.5\"" &&
                       model.find_field("noise_stream")->default_toml == "\"mlx\"",
                   "KinoMTL's defaults");
    KINOMTL_EXPECT(model.find_field("width")->variable == "KINOMTL_LTX2_WIDTH" &&
                       model.find_field("output_dir")->variable == "KINOMTL_OUTPUT_DIR" &&
                       model.find_field("hf_home")->variable == "HF_HOME" &&
                       model.find_field("model")->variable.empty(),
                   "a variable spelled from the name, the model's prefix on its own options");
    KINOMTL_EXPECT(
        model.find_field("noise_stream")->flags == std::vector<std::string>({"--noise-stream"}) &&
            model.find_field("generate_audio")->flags ==
                std::vector<std::string>({"--generate-audio", "--no-generate-audio"}) &&
            model.find_field("images")->flags.front() == "--image" &&
            model.find_field("images")->flags.back() == "--no-image-each-chunk",
        "flags spelled from the name, a record's from its item and members");
}

// Two models read from LTX-2's parts, the catalog's and a second: each composes, prints and lists
// its own fields, and each configuration names the model it composed.
void check_models_in_one_process() {
    test::clear_configuration_environment();
    const config::Model& catalog = config::model_named("ltx2");
    const config::Model second(config::ltx2::configuration());
    KINOMTL_EXPECT(&second.fields().front() != &catalog.fields().front() &&
                       second.fields().size() == catalog.fields().size(),
                   "a second model holds fields of its own");
    config::CommandLine line;
    config::set_at(line.layer, "prompt", text::Value::from_string("a cat"));
    config::set_at(line.layer, "width", text::Value::from_integer(768));
    line.print_config = true;
    line.only_non_defaults = true;
    config::Bootstrap bootstrap;
    bootstrap.model = "ltx2";
    const config::GenerateConfiguration a = config::compose_generate(catalog, bootstrap, line);
    const config::GenerateConfiguration b = config::compose_generate(second, bootstrap, line);
    KINOMTL_EXPECT(a.model == &catalog && b.model == &second,
                   "each configuration names the model it composed");
    const std::string printed = config::configuration_text(b);
    KINOMTL_EXPECT(printed == config::configuration_text(a) &&
                       printed.find("width = 768") != std::string::npos,
                   "both print the same configuration");
    KINOMTL_EXPECT(config::inspect_options_json(second) == config::inspect_options_json(catalog) &&
                       cli::generate_options_help(second) == cli::generate_options_help(catalog),
                   "config inspect and the help list either model's fields");
    std::string refusal;
    bootstrap.model = "flux2";
    try {
        config::compose_generate(second, bootstrap, line);
    } catch (const Error& error) {
        refusal = error.what();
    }
    KINOMTL_EXPECT(refusal == "the bootstrap selected flux2, not ltx2",
                   "composition takes the model the bootstrap selected: " + refusal);
}

}  // namespace

int main() {
    return test::run("model", [] {
        check_catalog();
        check_index();
        check_models_in_one_process();
    });
}
