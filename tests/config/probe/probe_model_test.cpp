// A test-only model, the probe, through the generic configuration: its options file and its parts
// in this directory of their own, four options of its own beside the shared ones and one rule,
// which composes, prints, inspects, reads its command line and environment and writes its help as
// any model's. The generic code names no model's own option and takes this one as it takes LTX-2:
// a model needs only its directory and, in the product, a line in the catalog (config/models.cpp).
#include <cstdlib>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "cli/generate_arguments.hpp"
#include "cli/generate_help.hpp"
#include "config/config_file.hpp"
#include "config/generate_config.hpp"
#include "config/model.hpp"
#include "config/schema_reader.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/toml.hpp"
#include "kinomtl/text/value.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
constexpr unsigned char kOptions[] = {
#embed "options.json"
};
#pragma clang diagnostic pop

config::SchemaFiles probe_files() { return {"Probe", std::as_bytes(std::span(kOptions))}; }

// The probe's one rule, before the implications: seconds or beats, the one a layer gives clearing
// the other's lower value.
void length_selection(text::Value& layer) {
    const bool seconds = config::given(layer, "seconds") != nullptr;
    const bool beats = config::given(layer, "beats") != nullptr;
    if (seconds && beats) {
        throw config::ConfigError("seconds and beats are mutually exclusive");
    }
    if (seconds || beats) {
        const char* cleared = seconds ? "beats" : "seconds";
        config::set_at(layer, cleared, text::Value::make_null());
    }
}

constexpr config::LayerRule kRules[] = {length_selection};

// The probe's parts: its files and its rule, nothing else.
const config::ModelConfiguration& probe_parts() {
    static const config::ModelConfiguration parts{.files = probe_files,
                                                  .before_implications = kRules};
    return parts;
}

struct Composed {
    std::string error;  // the message, or empty
    config::GenerateConfiguration configuration;
};

// The probe's configuration of a file, `document` (none when empty), and `arguments`, as the
// generic code composes a model's: the file under the command line, which the probe's argument
// reader reads, and the environment under both.
Composed compose(const config::Model& probe, const std::string& document,
                 std::vector<std::string_view> arguments) {
    Composed out;
    try {
        config::Bootstrap bootstrap;
        bootstrap.model = "probe";
        bootstrap.model_chosen = true;
        if (!document.empty()) {
            bootstrap.config_file = "c.toml";
            bootstrap.file = text::from_toml(text::parse_toml(document));
        }
        const config::CommandLine line = cli::read_command_line(probe, arguments);
        out.configuration = config::compose_generate(probe, std::move(bootstrap), line);
    } catch (const Error& error) {
        out.error = error.what();
    }
    return out;
}

void check_model(const config::Model& probe) {
    KINOMTL_EXPECT(probe.name() == "probe" && probe.fields().size() == 22 &&
                       probe.environment_prefix() == "KINOMTL_PROBE_" &&
                       probe.find_field("pitch")->variable == "KINOMTL_PROBE_PITCH" &&
                       probe.find_field("output_dir")->variable == "KINOMTL_OUTPUT_DIR",
                   "the probe's options, its own and the shared ones, read, checked and indexed");
}

void check_composition(const config::Model& probe) {
    setenv("KINOMTL_PROBE_PITCH", "880", 1);
    const Composed c = compose(probe, "beats = 8\n",
                               {"--seconds", "2.5", "--print-config", "--only-non-defaults"});
    unsetenv("KINOMTL_PROBE_PITCH");
    if (!KINOMTL_EXPECT(c.error.empty(), "the probe composes: " + c.error)) {
        return;
    }
    const text::Value& values = c.configuration.effective;
    KINOMTL_EXPECT(c.configuration.model == &probe &&
                       config::value_at(values, "pitch")->as_integer() == 880 &&
                       config::value_at(values, "seconds")->as_real() == 2.5 &&
                       config::given(values, "beats") == nullptr,
                   "the environment's pitch, the command line's seconds, the file's beats cleared "
                   "by the rule");
    KINOMTL_EXPECT(
        config::configuration_text(c.configuration) ==
            "model = \"probe\"\npitch = 880\nseconds = 2.5\n",
        "printed, the cleared beats left out: " + config::configuration_text(c.configuration));
}

// What the probe refuses, with its messages: its rule's contradiction, a table it lacks, a value
// past its limits, a value of a field KinoMTL fixes, an unknown variable of its prefix, an option
// it lacks, and a configuration that names another model.
void check_refusals(const config::Model& probe) {
    const std::pair<std::pair<std::string, std::vector<std::string_view>>, std::string> cases[] = {
        {{"seconds = 2.0\nbeats = 4\n", {}}, "c.toml: seconds and beats are mutually exclusive"},
        {{"width = 768\n", {}}, "c.toml: width names no option; did you mean pitch?"},
        {{"[tone]\npitch = 880\n", {}},
         "c.toml: tone is a table, and every option is a top-level key"},
        {{"", {"--pitch", "10"}}, "command line: pitch takes an integer from 20 to 20000, not 10"},
        {{"", {"--wave", "square"}},
         "command line: wave = \"square\" is not implemented: the probe plays sine waves; it takes "
         "\"sine\""},
        {{"", {"--image", "x.png"}}, "probe has no option --image"},
        {{"", {"--model", "ltx2"}}, "command line: model takes \"probe\", not \"ltx2\""},
    };
    for (const auto& [input, message] : cases) {
        const Composed c = compose(probe, input.first, input.second);
        KINOMTL_EXPECT(c.error == message, message + "; got: " + c.error);
    }
    setenv("KINOMTL_PROBE_PICH", "1", 1);
    const Composed c = compose(probe, "", {});
    unsetenv("KINOMTL_PROBE_PICH");
    KINOMTL_EXPECT(
        c.error == "KINOMTL_PROBE_PICH names no option of probe; did you mean KINOMTL_PROBE_PITCH?",
        "an unknown variable with the probe's prefix: " + c.error);
    setenv("KINOMTL_LTX2_WIDTH", "768", 1);
    const Composed other = compose(probe, "", {});
    unsetenv("KINOMTL_LTX2_WIDTH");
    KINOMTL_EXPECT(other.error.empty(), "another model's variable left alone: " + other.error);
}

// The probe's help, inspection and starter, written from its declarations.
void check_listings(const config::Model& probe) {
    const std::string help = cli::generate_options_help(probe);
    KINOMTL_EXPECT(help.find("KINOMTL_PROBE_NAME") != std::string::npos &&
                       help.find("Tone\n  The tone it plays.\n\n  --pitch HZ\n      the pitch") !=
                           std::string::npos &&
                       help.find("--width") == std::string::npos,
                   "the help lists the probe's options under its group:\n" + help);
    const std::string inspect = config::inspect_options_json(probe);
    KINOMTL_EXPECT(
        inspect.starts_with("{\"model\": \"probe\", \"options\": [\n  {\"name\": \"model\"") &&
            inspect.find("{\"name\": \"wave\", \"type\": \"choice\", "
                         "\"takes\": \"one value\"") != std::string::npos,
        "config inspect lists the probe's options and how KinoMTL takes each");
    const std::string starter = config::starter_configuration(probe, "kinomtl --config c.toml");
    KINOMTL_EXPECT(starter.starts_with("# A KinoMTL configuration for Probe. Run it with:\n#\n"
                                       "#   kinomtl --config c.toml\n#\n# Only model is set.") &&
                       starter.find("\n# == Tone ==\n#\n# The tone it plays.\n\n"
                                    "# the pitch, in hertz (default 440).\n#\n"
                                    "# Takes: an integer from 20 to 20000.\n# Default: 440.\n"
                                    "# Variable: KINOMTL_PROBE_PITCH.\n# pitch = 440\n") !=
                           std::string::npos &&
                       starter.find("\n# beats = 4\n") != std::string::npos &&
                       starter.find("wave") == std::string::npos,
                   "the probe's starter: its running options in its groups, an example where an "
                   "option has no default, and no option it runs at one value:\n" +
                       starter);
}

}  // namespace

int main() {
    return test::run("probe_model", [] {
        test::clear_configuration_environment();
        const config::Model probe(probe_parts());
        check_model(probe);
        check_composition(probe);
        check_refusals(probe);
        check_listings(probe);
    });
}
