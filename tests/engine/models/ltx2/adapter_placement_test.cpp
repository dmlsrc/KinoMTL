// Community names reach native transformer tensors in both generations. Partial, excluded and
// cross-generation adapters keep compatible targets, with factual coverage and skip reasons.
// Include and exclude terms select targets by category, by intersection and by block.
#include "engine/models/ltx2/adapter_placement.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/adapters/fusion.hpp"
#include "engine/adapters/lora.hpp"
#include "engine/kernels/adapter_fusion.hpp"
#include "engine/kernels/product.hpp"
#include "engine/models/ltx2/adapter_keys.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "tests/engine/models/ltx2/ltx_checkpoint.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using ltx2::AdapterPlacementOptions;
using ltx2::AdapterPlacementStatus;
using ltx2::AdapterTarget;
using ltx2::ModelGeneration;
using ltx2::plan_adapter_placement;
using runtime::DType;
const std::string kPrefix = "model.diffusion_model.";
const std::string kBlock = "transformer_blocks.0.";

adapters::LoraEntry entry(std::string target, std::int64_t out = 3, std::int64_t in = 2) {
    return {.target = std::move(target), .inputs = in, .outputs = out, .rank = 1};
}

void native_keys() {
    const auto aliases = std::to_array<std::pair<std::string_view, std::string_view>>({
        {"model.diffusion_model.transformer_blocks.0.attn1.to_q",
         "transformer_blocks.0.attn1.to_q.weight"},
        {"diffusion_model.transformer_blocks.0.attn1.to_out.0",
         "transformer_blocks.0.attn1.to_out.0.weight"},
        {"base_model.model.transformer_blocks.0.attn2.to_out",
         "transformer_blocks.0.attn2.to_out.0.weight"},
        {"wrapped.model.diffusion_model.transformer_blocks.0.ff.project_in.proj",
         "transformer_blocks.0.ff.net.0.proj.weight"},
        {"transformer_blocks.0.ff.net.2", "transformer_blocks.0.ff.net.2.weight"},
        {"transformer_blocks.0.audio_ff.project_out", "transformer_blocks.0.audio_ff.net.2.weight"},
        {"transformer_blocks.0.audio_ff.net.0.proj",
         "transformer_blocks.0.audio_ff.net.0.proj.weight"},
        {"transformer_blocks.0.audio_to_video_attn.to_k",
         "transformer_blocks.0.audio_to_video_attn.to_k.weight"},
        {"transformer_blocks.0.video_to_audio_attn.to_gate_logits",
         "transformer_blocks.0.video_to_audio_attn.to_gate_logits.weight"},
        {"wrapped.prompt_adaln_single.linear", "prompt_adaln_single.linear.weight"},
        {"transformer_blocks.0.scale_shift_table_a2v_ca_audio",
         "transformer_blocks.0.scale_shift_table_a2v_ca_audio"},
    });
    for (const auto generation : {ModelGeneration::ltx23, ModelGeneration::ltx25}) {
        std::vector<AdapterTarget> targets;
        for (const auto& tensor : test::ltx_entries({}, generation == ModelGeneration::ltx23,
                                                    generation == ModelGeneration::ltx25)) {
            targets.push_back({tensor.name, tensor.shape});
        }
        AdapterPlacementOptions options;
        options.model_generation = generation;
        options.declared_generation =
            generation == ModelGeneration::ltx23 ? ModelGeneration::ltx25 : ModelGeneration::ltx23;
        for (const auto& [source, expected] : aliases) {
            const std::string native = kPrefix + std::string(expected);
            const auto target =
                std::find_if(targets.begin(), targets.end(),
                             [&](const auto& value) { return value.key == native; });
            if (!KINOMTL_EXPECT(target != targets.end(), "fixture contains the native target")) {
                continue;
            }
            const std::array entries{
                entry(std::string(source), target->shape[0], target->shape[1])};
            const auto plan = plan_adapter_placement(entries, targets, options);
            KINOMTL_EXPECT(
                plan.placed == 1 && plan.targets[0].key == native && plan.effective &&
                    plan.generation_mismatch == true && plan.warnings.empty(),
                "a compatible target maps across generation labels: " + std::string(source));
        }
        const std::array keyframe{entry("keyframes_abs_pos_embedding", 1, 64)};
        const auto plan = plan_adapter_placement(keyframe, targets, options);
        KINOMTL_EXPECT(generation == ModelGeneration::ltx25 ? plan.placed == 1 : plan.missing == 1,
                       "a generation-specific parameter is placed when present, otherwise skipped");
        const std::array connector{
            entry("model.diffusion_model.video_embeddings_connector.proj", 64, 64)};
        KINOMTL_EXPECT(plan_adapter_placement(connector, targets).unmapped == 1,
                       "an existing connector is outside the transformer adapter target set");
    }
}

void partial_coverage() {
    const std::array entries{
        entry(kBlock + "attn1.to_q"),
        entry("unet.projection"),
        entry("transformer_blocks.99.attn1.to_q"),
        entry(kBlock + "attn2.to_q", 4),
        entry(kBlock + "audio_to_video_attn.to_k"),
        entry("scale_shift_table", 2),
    };
    const std::array targets{
        AdapterTarget{kPrefix + kBlock + "attn1.to_q.weight", {3, 2}},
        AdapterTarget{kPrefix + kBlock + "attn2.to_q.weight", {3, 2}},
        AdapterTarget{kPrefix + kBlock + "audio_to_video_attn.to_k.weight", {3, 2}, false, true},
        AdapterTarget{kPrefix + "scale_shift_table", {2, 2}},
    };
    const std::vector<std::string> excluded{"cross"};
    AdapterPlacementOptions options;
    options.exclude = excluded;
    options.extra_unmapped = 2;  // an ignored B bias and unrelated tensor from classification
    auto plan = plan_adapter_placement(entries, targets, options);
    KINOMTL_EXPECT(plan.resolved == 4 && plan.present == 3 && plan.placed == 2 &&
                       plan.excluded == 1 && plan.unmapped == 3 && plan.missing == 1 &&
                       plan.shape_mismatched == 1 && plan.bare_parameters == 1,
                   "partial placement and excluded quantized targets do not veto usable pairs");
    KINOMTL_EXPECT(
        plan.complete_targets() == 8 && plan.structural_coverage == 0.25 && plan.effective &&
            plan.warnings.size() == 4 && plan.skipped_reasons.at("unmapped") == 3 &&
            plan.skipped_reasons.at("excluded") == 1 &&
            plan.skipped_reasons.at("missing_target") == 1 &&
            plan.skipped_reasons.at("shape_mismatch") == 1 &&
            plan.target_categories.at("video") == 4 && !plan.target_categories.contains("cross"),
        "coverage includes excluded/unknown entries and warns below half placement");
    options.strength = 0;
    plan = plan_adapter_placement(entries, targets, options);
    KINOMTL_EXPECT(plan.placed == 2 && plan.structural_coverage == 0.25 && !plan.effective &&
                       plan.warnings.back().contains("no effective merge"),
                   "zero strength keeps structural accounting and is a successful no-op");
    const std::vector<std::string> all{"video", "cross"};
    options.exclude = all;
    options.strength = -1;
    plan = plan_adapter_placement(entries, targets, options);
    KINOMTL_EXPECT(plan.placed == 0 && plan.excluded == 5 && !plan.effective &&
                       plan.warnings.back().contains("no effective merge"),
                   "zero effective placement after exclusions remains a reported no-op");
}

void categories_and_layout() {
    KINOMTL_EXPECT(
        ltx2::adapter_key_categories(kBlock + "scale_shift_table_a2v_ca_audio") ==
            (std::set<std::string>{"audio", "av_ca", "blocks", "distill_control", "scale_shift"}),
        "a trailing audio table tag selects the audio stream");
    KINOMTL_EXPECT(
        ltx2::adapter_key_categories(kBlock + "audio_to_video_attn.to_gate_logits") ==
            (std::set<std::string>{"cross", "gate", "audio_to_video_attn", "to_gate_logits",
                                   "blocks", "cross_control", "distill_control"}),
        "cross-stream gates have overlapping cross/control categories, not audio/attn");
    KINOMTL_EXPECT(
        ltx2::adapter_key_categories("prompt_adaln_single.linear") ==
            (std::set<std::string>{"video", "adaln", "prompt_adaln", "prompt_scale_shift", "global",
                                   "cross_control", "distill_control"}),
        "prompt modulation belongs to the prompt and compound control categories");
    KINOMTL_EXPECT(ltx2::adapter_key_categories("audio_proj_out") ==
                           (std::set<std::string>{"audio", "global", "proj_out"}) &&
                       ltx2::adapter_key_categories("patchify_proj") ==
                           (std::set<std::string>{"video", "global", "patchify_proj"}),
                   "the input and output projections have names of their own beside their branch");
    KINOMTL_EXPECT(ltx2::adapter_key_block("transformer_blocks.12.attn1.to_q") == 12 &&
                       !ltx2::adapter_key_block("proj_out") &&
                       !ltx2::adapter_key_block("transformer_blocks.x.attn1.to_q"),
                   "a target's block is its number after transformer_blocks, else none");
    const std::array entries{entry(kBlock + "attn1.to_q")};
    std::array targets{AdapterTarget{kPrefix + kBlock + "attn1.to_q.weight", {2, 3}, true}};
    auto plan = plan_adapter_placement(entries, targets);
    KINOMTL_EXPECT(plan.placed == 1 && plan.targets[0].transposed,
                   "physical transposed shape is matched to logical output/input dimensions");
    targets[0].transposed = false;
    KINOMTL_EXPECT(plan_adapter_placement(entries, targets).shape_mismatched == 1,
                   "the same rectangular storage without transposition is incompatible");
    targets[0].quantized = true;
    bool refused = false;
    try {
        plan_adapter_placement(entries, targets);
    } catch (const Error& error) {
        refused = std::string_view(error.what()).contains("before quantizing");
    }
    KINOMTL_EXPECT(refused, "a selected quantized destination must be fused before packing");
    const std::array audio{entry("audio_patchify_proj")};
    AdapterPlacementOptions options;
    options.include_audio = false;
    KINOMTL_EXPECT(plan_adapter_placement(audio, {}, options).unmapped == 1,
                   "a video-only target set does not claim missing audio targets");
}

void target_aliases() {
    std::array entries{entry(kBlock + "attn1.to_q"), entry(kPrefix + kBlock + "attn1.to_q")};
    const std::array targets{AdapterTarget{kPrefix + kBlock + "attn1.to_q.weight", {3, 2}}};
    auto plan = plan_adapter_placement(entries, targets);
    KINOMTL_EXPECT(plan.placed == 2 && plan.fusion_entries.size() == 1 &&
                       plan.fusion_entries.at(targets[0].key) == 1,
                   "aliases within one source select the last pair once, not two additions");
    entries[1].outputs = 4;
    plan = plan_adapter_placement(entries, targets);
    KINOMTL_EXPECT(plan.placed == 1 && plan.shape_mismatched == 1 && plan.fusion_entries.empty() &&
                       !plan.effective && plan.warnings.back().contains("no effective merge"),
                   "an incompatible final alias replaces the earlier pair without a stale merge");
}

void selected_fusion(const std::filesystem::path& directory) {
    const std::string good = "base_model.model." + kBlock + "attn1.to_q";
    const std::string mismatch = kBlock + "attn2.to_q";
    const std::string excluded = kBlock + "audio_attn1.to_q";
    const float infinity = std::numeric_limits<float>::infinity();
    const auto path = directory / "partial.safetensors";
    test::write_checkpoint(path,
                           {{good + ".lora_A.weight", DType::f32, {1, 2}},
                            {good + ".lora_B.weight", DType::f32, {3, 1}},
                            {good + ".alpha", DType::f32, {}},
                            {mismatch + ".lora_A.weight", DType::f32, {1, 2}},
                            {mismatch + ".lora_B.weight", DType::f32, {4, 1}},
                            {excluded + ".lora_A.weight", DType::f32, {1, 2}},
                            {excluded + ".lora_B.weight", DType::f32, {3, 1}}},
                           1740,
                           {{good + ".lora_A.weight", 2},
                            {good + ".lora_B.weight", 3},
                            {good + ".alpha", 100},
                            {mismatch + ".lora_A.weight", infinity},
                            {excluded + ".lora_A.weight", infinity}});
    const adapters::LoraFile file(path);
    const std::vector<std::string> exclusions{"audio"};
    AdapterPlacementOptions options;
    options.exclude = exclusions;
    options.strength = 0.25;
    runtime::Gpu gpu;
    kernels::ProductKernels kernels(gpu);
    kernels::AdapterFusion fusion(gpu);
    for (const bool transposed : {false, true}) {
        const std::vector<std::int64_t> shape =
            transposed ? std::vector<std::int64_t>{2, 3} : std::vector<std::int64_t>{3, 2};
        const std::array targets{
            AdapterTarget{kPrefix + kBlock + "attn1.to_q.weight", shape, transposed},
            AdapterTarget{kPrefix + kBlock + "attn2.to_q.weight", {3, 2}},
            AdapterTarget{kPrefix + kBlock + "audio_attn1.to_q.weight", {3, 2}},
        };
        const auto plan = plan_adapter_placement(file.entries(), targets, options);
        KINOMTL_EXPECT(plan.placed == 1 && plan.shape_mismatched == 1 && plan.excluded == 1,
                       "only the compatible nonexcluded pair is loaded for fusion");
        for (const auto& [key, index] : plan.fusion_entries) {
            const auto& placement = plan.targets.at(index);
            KINOMTL_EXPECT(
                placement.status == AdapterPlacementStatus::placed && key == placement.key,
                "selected fusion entries refer to a compatible native destination");
            const auto pair = file.load(gpu, file.entries()[index].target);
            const std::array terms{pair.weighted(options.strength, adapters::LoraScaling::direct)};
            const std::vector<float> original{1, 2, 3, 4, 5, 6};
            const auto base = test::upload(gpu, original, "adapter placement base");
            const auto fused =
                adapters::fuse_lora(gpu, kernels, fusion, runtime::view(base, DType::f32, shape),
                                    terms, DType::f32, {.transposed = placement.transposed});
            const auto actual = runtime::read_floats(runtime::view(fused, DType::f32, shape));
            for (std::size_t i = 0; i < original.size(); ++i) {
                const double expected = static_cast<double>(original[i]) + 0.25 * 3.0 * 2.0;
                KINOMTL_EXPECT(std::abs(actual[i] - expected) < 1e-6,
                               "selected direct-strength fusion matches the independent sum");
            }
            KINOMTL_EXPECT(runtime::read_floats(runtime::view(base, DType::f32, shape)) == original,
                           "partial placement and fusion leave source weights intact");
        }
    }
}

// B biases and differences reach biases, norm weights and tables by the pairs' names and rules,
// and are skipped for the same reasons; two kinds of update to one tensor from one source, which
// aliases can bring together, are refused.
void biases_and_differences() {
    std::vector<AdapterTarget> targets;
    for (const auto& tensor : test::ltx_entries({}, false, true)) {
        targets.push_back({tensor.name, tensor.shape});
    }
    const auto shape = [&](const std::string& name) {
        const auto found = std::ranges::find(targets, kPrefix + kBlock + name, &AdapterTarget::key);
        KINOMTL_EXPECT(found != targets.end(), "the fixture has " + name);
        return found->shape;
    };
    const auto q = shape("attn1.to_q.weight"), v = shape("attn1.to_v.weight");
    const auto audio = shape("audio_attn1.to_q.weight");
    const auto table = shape("scale_shift_table");
    const auto with_bias = [](adapters::LoraEntry pair) {
        pair.up_bias_key = pair.target + ".lora_B.bias";
        return pair;
    };
    const std::vector<adapters::LoraEntry> pairs{
        with_bias(entry(kBlock + "attn1.to_q", q[0], q[1])),
        with_bias(entry(kBlock + "audio_attn1.to_q", audio[0], audio[1])),
        with_bias(entry("transformer_blocks.99.attn1.to_q", q[0], q[1])),
        with_bias(entry(kBlock + "scale_shift_table", table[0], table[1])),
        with_bias(entry(kBlock + "attn1.to_v", v[0] + 1, v[1])),
    };
    using adapters::DifferencePart;
    const std::vector<adapters::DifferenceEntry> differences{
        {"diffusion_model." + kBlock + "attn1.q_norm", "q", DifferencePart::tensor,
         shape("attn1.q_norm.weight")},
        {kBlock + "prompt_scale_shift_table", "t", DifferencePart::tensor,
         shape("prompt_scale_shift_table")},
        {kBlock + "attn1.to_out.0", "o", DifferencePart::bias, shape("attn1.to_out.0.bias")},
        {kBlock + "attn1.to_k.bias", "k", DifferencePart::tensor, shape("attn1.to_k.bias")},
        {kBlock + "audio_attn1.k_norm", "a", DifferencePart::tensor,
         shape("audio_attn1.k_norm.weight")},
        {"transformer_blocks.99.attn1.q_norm", "m", DifferencePart::tensor,
         shape("attn1.q_norm.weight")},
        {kBlock + "attn2.q_norm", "s", DifferencePart::tensor, {3}},
    };
    const std::vector<std::string> exclude{"audio"};
    AdapterPlacementOptions options;
    options.exclude = exclude;
    const auto plan = plan_adapter_placement(pairs, targets, options, differences);
    const auto native = [&](const std::string& name) { return kPrefix + kBlock + name; };
    KINOMTL_EXPECT(plan.placed == 7 && plan.excluded == 3 && plan.missing == 4 &&
                       plan.shape_mismatched == 3 && plan.complete_targets() == 17 &&
                       plan.bias_targets == 1 && plan.difference_targets == 4 &&
                       plan.bare_parameters == 3 && plan.selected_targets() == 7,
                   "each B bias and difference is one operation, placed or skipped with a reason");
    KINOMTL_EXPECT(plan.skipped_reasons.at("excluded") == 3 &&
                       plan.skipped_reasons.at("missing_target") == 4 &&
                       plan.skipped_reasons.at("shape_mismatch") == 3,
                   "a B bias is skipped as its weight is, and a table has no bias");
    KINOMTL_EXPECT(plan.bias_entries.size() == 1 &&
                       plan.bias_entries.contains(native("attn1.to_q.bias")) &&
                       plan.fusion_entries.size() == 2 &&
                       plan.fusion_entries.contains(native("scale_shift_table")),
                   "a pair's B bias goes to the bias beside the weight it placed");
    KINOMTL_EXPECT(plan.difference_entries.size() == 4 &&
                       plan.difference_entries.contains(native("attn1.q_norm.weight")) &&
                       plan.difference_entries.contains(native("prompt_scale_shift_table")) &&
                       plan.difference_entries.contains(native("attn1.to_out.0.bias")) &&
                       plan.difference_entries.contains(native("attn1.to_k.bias")),
                   "a difference reaches a norm's weight, a table, or a bias by either spelling");
    const auto updates = [&](ltx2::AdapterUpdate update) {
        return std::ranges::count(plan.targets, update, &ltx2::AdapterPlacement::update);
    };
    KINOMTL_EXPECT(plan.targets.size() == 17 && updates(ltx2::AdapterUpdate::pair) == 5 &&
                       updates(ltx2::AdapterUpdate::bias) == 5 &&
                       updates(ltx2::AdapterUpdate::difference) == 7 &&
                       plan.targets[3].key == native("scale_shift_table"),
                   "receipt records keep the pairs at their inventory indices");

    const auto refused = [&](std::vector<adapters::LoraEntry> aliased_pairs,
                             std::vector<adapters::DifferenceEntry> aliased_differences) {
        return test::thrown(
                   [&] { plan_adapter_placement(aliased_pairs, targets, {}, aliased_differences); })
            .contains("receives more than one update from one source");
    };
    KINOMTL_EXPECT(
        refused({entry(kBlock + "attn1.to_v", v[0], v[1])},
                {{"base_model.model." + kBlock + "attn1.to_v", "d", DifferencePart::tensor, v}}),
        "a pair and a difference on one weight, by two spellings, are refused");
    KINOMTL_EXPECT(refused({with_bias(entry(kBlock + "attn1.to_q", q[0], q[1]))},
                           {{"diffusion_model." + kBlock + "attn1.to_q", "b", DifferencePart::bias,
                             shape("attn1.to_q.bias")}}),
                   "a B bias and a bias difference on one bias, by two spellings, are refused");
    const std::vector<adapters::LoraEntry> aliased{
        with_bias(entry(kBlock + "attn1.to_q", q[0], q[1])),
        entry("diffusion_model." + kBlock + "attn1.to_q", q[0], q[1])};
    const auto replaced = plan_adapter_placement(aliased, targets);
    KINOMTL_EXPECT(replaced.fusion_entries.size() == 1 && replaced.bias_entries.empty(),
                   "a later alias's pair leaves no earlier alias's B bias active");
}

// Include and exclude terms: names joined by dots must all be carried, @ keeps a term to blocks,
// exclusion wins over inclusion, and each target left out is counted by why.
void target_terms() {
    KINOMTL_EXPECT(ltx2::canonical_adapter_term(" gate.attn1@4-7+0-3 ") == "attn1.gate@0-7" &&
                       ltx2::canonical_adapter_term("@40-47+0") == "@0+40-47" &&
                       ltx2::canonical_adapter_term("ff.ff@3-3") == "ff@3",
                   "a term is spelled with its names in order and its blocks merged ascending");
    std::size_t refused = 0;
    for (const std::string_view bad :
         {"", "@", ".gate", "attn1..gate", "nope", "attn1@", "attn1@48", "attn1@7-3", "attn1@1-x",
          "attn1@-1", "attn1@0@1", "attn1@+3"}) {
        try {
            ltx2::parse_adapter_term(bad);
        } catch (const Error&) {
            ++refused;
        }
    }
    KINOMTL_EXPECT(refused == 12,
                   "empty names, unknown names and bad or outside blocks are refused");

    const std::array entries{
        entry("transformer_blocks.0.attn1.to_q"),
        entry("transformer_blocks.0.attn1.to_gate_logits"),
        entry("transformer_blocks.0.attn2.to_gate_logits"),
        entry("transformer_blocks.1.attn1.to_gate_logits"),
        entry("transformer_blocks.2.ff.net.2"),
        entry("patchify_proj"),
        entry("proj_out"),
        entry("adaln_single.linear"),
    };
    std::vector<AdapterTarget> targets;
    for (const auto& source : entries) {
        targets.push_back({kPrefix + source.target + ".weight", {3, 2}});
    }
    const auto plan_for = [&](const std::vector<std::string>& include,
                              const std::vector<std::string>& exclude) {
        AdapterPlacementOptions options;
        options.include = include;
        options.exclude = exclude;
        return plan_adapter_placement(entries, targets, options);
    };

    const auto gates = plan_for({"attn1.gate"}, {});
    KINOMTL_EXPECT(
        gates.placed == 2 && gates.not_included == 6 && gates.excluded == 0 &&
            gates.skipped_reasons.at("not_included") == 6 &&
            gates.target_blocks == (std::map<std::int64_t, std::size_t>{{0, 1}, {1, 1}}) &&
            gates.complete_targets() == 8 && gates.warnings.empty(),
        "an intersection includes only the self-attention gates, with no coverage "
        "warning for what it leaves out");
    const auto without = plan_for({}, {"attn1.gate"});
    KINOMTL_EXPECT(without.placed == 6 && without.excluded == 2 && without.not_included == 0,
                   "the same term excluded keeps every other target");
    const auto later = plan_for({"@1-2"}, {});
    KINOMTL_EXPECT(later.placed == 2 &&
                       later.target_blocks == (std::map<std::int64_t, std::size_t>{{1, 1}, {2, 1}}),
                   "blocks alone include every target of those blocks and none outside them");
    const auto outside = plan_for({"global"}, {});
    KINOMTL_EXPECT(outside.placed == 3 && outside.target_blocks.empty() &&
                       plan_for({"patchify_proj", "proj_out"}, {}).placed == 2,
                   "global names the targets outside the blocks, and the projections their own");
    const auto both = plan_for({"attn1"}, {"to_gate_logits@0"});
    KINOMTL_EXPECT(both.placed == 2 && both.excluded == 2 && both.not_included == 4,
                   "an exclude term wins over an include term on the same target");
    const auto none = plan_for({"audio"}, {"cross"});
    KINOMTL_EXPECT(none.placed == 0 && none.not_included == 8 && !none.effective &&
                       std::ranges::any_of(none.warnings,
                                           [](const std::string& warning) {
                                               return warning.starts_with("include term") &&
                                                      warning.contains("matches no target");
                                           }) &&
                       std::ranges::any_of(none.warnings,
                                           [](const std::string& warning) {
                                               return warning.starts_with("exclude term") &&
                                                      warning.contains("matches no target");
                                           }),
                   "a term that matches nothing in the source is a warning, and nothing kept is "
                   "no effective merge");
}

}  // namespace

int main() {
    return test::run("adapter_placement", [] {
        native_keys();
        partial_coverage();
        categories_and_layout();
        target_terms();
        target_aliases();
        biases_and_differences();
        const test::TemporaryDirectory directory;
        selected_fusion(directory.path);
    });
}
