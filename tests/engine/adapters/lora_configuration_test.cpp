// Local and embedded PEFT declarations determine scale; ordinary files keep direct strength.
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <source_location>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/adapters/configuration.hpp"
#include "kinomtl/error.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using runtime::DType;
namespace fs = std::filesystem;
const std::string kTarget = "base_model.model.transformer_blocks.0.attn1.to_q";

std::vector<test::Entry> pairs(const std::string& target = kTarget) {
    return {{target + ".lora_A.default.weight", DType::f32, {2, 3}},
            {target + ".lora_B.default.weight", DType::bf16, {5, 2}}};
}

void expect_refused(const fs::path& path, const std::string& expected,
                    std::source_location where = std::source_location::current()) {
    test::expect_refused([&] { adapters::load_lora_source(path); },
                         "the adapter source " + path.filename().string(), expected, where);
}

void scales_and_sources(const fs::path& directory) {
    const auto path = directory / "adapter_model.safetensors";
    fs::remove(path);
    test::write_checkpoint(path, pairs(), 1201);
    auto source = adapters::load_lora_source(path);
    KINOMTL_EXPECT(
        source.configuration.scale_unknown &&
            source.configuration.intrinsic_scales == std::vector<double>{1.0} &&
            source.file.entries()[0].target == kTarget,
        "missing PEFT metadata uses direct strength and preserves named-adapter targets");

    const auto companion = directory / "adapter_config.json";
    const std::string config = R"({"peft_type":"LORA","r":2,"lora_alpha":8})";
    std::ofstream(companion) << config;
    source = adapters::load_lora_source(path);
    KINOMTL_EXPECT(!source.configuration.scale_unknown &&
                       source.configuration.source == companion.string() &&
                       source.configuration.intrinsic_scales == std::vector<double>{4.0},
                   "an adjacent PEFT declaration scales the pair by alpha/rank");
    fs::create_symlink(path.filename(), directory / "selected.safetensors");
    KINOMTL_EXPECT(adapters::load_lora_source(directory / "selected.safetensors")
                           .configuration.intrinsic_scales == std::vector<double>{4.0},
                   "a selected link retains the configuration beside its PEFT destination");
    const auto blob = directory / "blob";
    fs::rename(path, blob);
    fs::create_symlink(blob.filename(), path);
    KINOMTL_EXPECT(adapters::load_lora_source(directory / "selected.safetensors")
                           .configuration.intrinsic_scales == std::vector<double>{4.0},
                   "the snapshot link keeps its companion before following a blob-store link");
    for (const std::string_view disabled : {"null", "false"}) {
        std::ofstream(companion) << R"({"peft_type":"LORA","r":2,"lora_alpha":8,"use_bdlora":)"
                                 << disabled << '}';
        KINOMTL_EXPECT(adapters::load_lora_source(path).configuration.intrinsic_scales ==
                           source.configuration.intrinsic_scales,
                       "ordinary LoRA keeps its scale with use_bdlora " + std::string(disabled));
    }
    const auto renamed = directory / "renamed.safetensors";
    test::write_checkpoint(renamed, pairs("patchify_proj"), 1202);
    const auto direct = adapters::load_lora_source(renamed);
    KINOMTL_EXPECT(direct.configuration.source.empty() && !direct.configuration.scale_unknown &&
                       direct.configuration.intrinsic_scales == std::vector<double>{1.0},
                   "a renamed community file does not consume an unrelated adjacent config");

    fs::remove(path);
    auto entries = pairs();
    entries.push_back({kTarget + ".alpha", DType::f32, {}});
    entries.push_back({kTarget + ".scalar", DType::f32, {}});
    fs::remove(path);
    test::write_checkpoint(path, entries, 1203,
                           {{kTarget + ".alpha", 3}, {kTarget + ".scalar", 10}});
    KINOMTL_EXPECT(adapters::load_lora_source(path).configuration.intrinsic_scales[0] == 1.5,
                   "saved alpha overrides config alpha while LTX ignores saved scalar");
    std::ofstream(companion) << R"({"peft_type":"LORA","r":2,"lora_alpha":8,"use_rslora":true})";
    KINOMTL_EXPECT(std::abs(adapters::load_lora_source(path).configuration.intrinsic_scales[0] -
                            3 / std::sqrt(2.0)) < 1e-12,
                   "rank-stabilized LoRA uses alpha/sqrt(rank)");
    fs::remove(path);
    test::write_checkpoint(path, entries, 1204, {{kTarget + ".alpha", 0}});
    KINOMTL_EXPECT(adapters::load_lora_source(path).configuration.intrinsic_scales[0] == 1,
                   "saved zero alpha retains unit intrinsic scale");

    fs::remove(path);
    test::write_checkpoint(path, pairs(), 1205);
    std::ofstream(companion) << R"({"peft_type":"LORA","r":8,"lora_alpha":1,
        "rank_pattern":{"attn1.to_q":2},"alpha_pattern":{"to_q":6,"attn1.to_q":10}})";
    KINOMTL_EXPECT(adapters::load_lora_source(path).configuration.intrinsic_scales[0] == 3,
                   "suffix patterns select actual rank and the first matching alpha override");
    KINOMTL_EXPECT(adapters::module_pattern_matches(R"(transformer_blocks\.[0-9]+\.attn1\.to_q)",
                                                    "model.transformer_blocks.7.attn1.to_q") &&
                       !adapters::module_pattern_matches("to_q", "model.to_q_extra"),
                   "module patterns match full suffixes with the native regex engine");
    // A plain pattern, compared directly, answers as the same pattern compiled: "[t]o.q" is
    // compiled, "to.q" is not. '.' matches any character but a line terminator, and the pattern
    // takes a whole dotted suffix.
    for (const auto& [direct, compiled] : {std::pair{"to.q", "[t]o.q"},
                                           {"to_q", "[t]o_q"},
                                           {"attn1.to_q", "[a]ttn1.to_q"},
                                           {"q", "[q]"}}) {
        for (const std::string_view module :
             {"to_q", "attn.to_q", "attn1.to_q", "x.attn1.to_q", "attn.to\nq", "attn.to\vq",
              "attn.to\fq", "attn.to\rq", "attn.to\tq", "a\n.to_q", "a\v.to_q", "x.to_q.y", "to_qq",
              "xto_q", "attn1Xto_q", ".to_q", "attn.to\xc3\xa9q"}) {
            KINOMTL_EXPECT(
                adapters::module_pattern_matches(direct, module) ==
                    adapters::module_pattern_matches(compiled, module),
                std::string(direct) + " and " + compiled + " agree on " + std::string(module));
        }
    }
    KINOMTL_EXPECT(adapters::module_pattern_matches("to.q", "attn.to_q") &&
                       !adapters::module_pattern_matches("q", "attn.to_q"),
                   "a plain pattern: '.' matches any character, at a dotted suffix only");
    // One file's matching shares a budget: a direct comparison costs 1, a compiled match 100.
    adapters::ModulePatterns bounded(150);
    bounded.matches("[t]o_q", "attn.to_q");
    for (int i = 0; i < 50; ++i) {
        bounded.matches("to_q", "attn.to_q");
    }
    bool refused = false;
    try {
        bounded.matches("to_q", "attn.to_q");
    } catch (const Error&) {
        refused = true;
    }
    KINOMTL_EXPECT(refused, "matching past the file's budget is refused");

    std::ofstream(companion) << config;
    fs::remove(path);
    test::write_checkpoint(
        path, pairs(), 1206, {},
        {{"lora_adapter_metadata",
          R"({"transformer.lora_alpha":8.0,"transformer.r":2,"transformer.peft_type":"LORA"})"}});
    KINOMTL_EXPECT(adapters::load_lora_source(path).configuration.intrinsic_scales[0] == 4,
                   "embedded component prefixes and reordered equivalent declarations agree");
    std::ofstream(companion) << R"({"peft_type":"LORA","r":2,"lora_alpha":6})";
    expect_refused(path, "configurations disagree");
}

void invalid_and_training(const fs::path& directory) {
    const auto path = directory / "adapter_model.safetensors";
    const auto companion = directory / "adapter_config.json";
    fs::remove(path);
    test::write_checkpoint(path, pairs(), 1210);
    for (const auto& [declaration, reason] : std::map<std::string, std::string>{
             {R"({"peft_type":"IA3"})", "ordinary LoRA"},
             {R"({"peft_type":"LORA","use_dora":true})", "use_dora"},
             {R"({"peft_type":"LORA","use_dora":null})", "must be a boolean"},
             {R"({"peft_type":"LORA","use_bdlora":true})", "use_bdlora"},
             {R"({"peft_type":"LORA","use_bdlora":{"nblocks":2}})", "use_bdlora"},
             {R"({"peft_type":"LORA","use_bdlora":"false"})", "use_bdlora"},
             {R"({"peft_type":"LORA","fan_in_fan_out":true})", "fan_in_fan_out"},
             {R"({"peft_type":"LORA","alora_invocation_tokens":[4]})", "static ordinary"},
             {R"({"peft_type":"LORA","arrow_config":{}})", "static ordinary"},
             {R"({"peft_type":"LORA","init_lora_weights":"pissa"})", "original base"},
             {R"({"peft_type":"LORA","r":4})", "configured rank"},
             {R"({"peft_type":"LORA","r":2,"lora_alpha":"4"})", "finite number"},
             {R"({"peft_type":"LORA","r":2,"lora_alpha":0,"use_rslora":"yes"})", "boolean"},
             {R"({"peft_type":"LORA","alpha_pattern":{"(a+)+":1}})", "complex module"}}) {
        std::ofstream(companion) << declaration;
        expect_refused(path, reason);
    }
    std::ofstream(companion) << std::string(1024 * 1024 + 1, ' ');
    expect_refused(path, "1 MiB");
    std::ofstream(companion) << R"({"peft_type":"LORA","r":2,"lora_alpha":2,
        "velora_config":{},"monteclora_config":{}})";
    auto entries = pairs();
    entries.push_back({kTarget + ".lora_velora_embed.default", DType::f32, {2, 3}});
    entries.push_back(
        {kTarget + ".lora_monteclora_sampler.default.expert_weights", DType::f32, {2}});
    fs::remove(path);
    test::write_checkpoint(path, entries, 1211);
    const auto trained = adapters::load_lora_source(path);
    KINOMTL_EXPECT(trained.configuration.training_only_tensors == 2 &&
                       trained.file.unrecognized_tensors().empty() &&
                       trained.configuration.intrinsic_scales[0] == 1,
                   "declared training-only state is counted and removed before factor grouping");
    fs::remove(path);
    test::write_checkpoint(
        path, entries, 1212,
        {{kTarget + ".lora_velora_embed.default", std::numeric_limits<float>::infinity()}});
    expect_refused(path, "nonfinite training state");
    KINOMTL_EXPECT(adapters::load_lora_source(path, false).configuration.training_only_tensors == 2,
                   "disabling value checks also skips ignored training-state value scans");
    std::ofstream(companion) << R"({"peft_type":"LORA","r":2})";
    expect_refused(path, "unsupported semantic tensor");
    entries = pairs();
    entries[1].name = kTarget + ".lora_B.other.weight";
    fs::remove(path);
    test::write_checkpoint(path, entries, 1213);
    expect_refused(path, "multiple named adapters");
    entries = pairs();
    entries.push_back({"saved_head.weight", DType::f32, {2, 3}});
    fs::remove(path);
    test::write_checkpoint(path, entries, 1214);
    std::ofstream(companion) << R"({"peft_type":"LORA","r":2,"modules_to_save":["saved_head"]})";
    expect_refused(path, "saved parameter");
}

}  // namespace

int main() {
    return kinomtl::test::run("lora_configuration", [] {
        const kinomtl::test::TemporaryDirectory directory;
        scales_and_sources(directory.path);
        invalid_and_training(directory.path);
    });
}
