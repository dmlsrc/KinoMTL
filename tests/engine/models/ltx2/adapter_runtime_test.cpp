// Native two-stage execution against independently pre-fused CPU checkpoints. Dyadic factors
// and base tables make every update exact before the one final F16 cast, so latent bits agree.
// Four blocks stream through the bind's two slots, and a block-0 weight that overflows F16 fails
// the check made before its slot is reused. The streamed transformer, every block bound and fused
// in every step, gives the latents of the transformer bound once, bit for bit, and its overflow
// fails the same way.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "engine/kernels/adapter_fusion.hpp"
#include "engine/layers/linear.hpp"
#include "engine/layers/scaled_stage.hpp"
#include "engine/layers/weights.hpp"
#include "engine/models/ltx2/adapter_weights.hpp"
#include "engine/models/ltx2/stations.hpp"
#include "engine/models/ltx2/transformer_weights.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/ltx2/generate.hpp"
#include "kinomtl/ltx2/report.hpp"
#include "tests/engine/models/ltx2/ltx_checkpoint.hpp"
#include "tests/engine/models/ltx2/transformer_binds.hpp"
#include "tests/engine/models/ltx2/upscaler_checkpoint.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using runtime::DType;
namespace fs = std::filesystem;
// Four blocks: the streamed bind holds two, so blocks 2 and 3 reuse the slots of blocks 0 and 1,
// each after waiting for and checking the block it held.
constexpr test::LtxSizes kSizes{256, 2, 1024, 128, 2, 512, 128, 256, 4};
// Explicit source-to-checkpoint pairs; the CPU oracle does not call the product's mapper. The
// targets in blocks 2 and 3 have the sizes of those in blocks 0 and 1, so they fuse into the
// outputs those blocks leave behind.
const std::map<std::string, std::string> kTargets{
    {"patchify_proj.weight", "wrapped.diffusion_model.patchify_proj"},
    {"adaln_single.emb.timestep_embedder.linear_1.weight",
     "adaln_single.emb.timestep_embedder.linear_1"},
    {"transformer_blocks.0.attn1.to_q.weight", "base_model.model.transformer_blocks.0.attn1.to_q"},
    {"transformer_blocks.0.attn1.to_out.0.weight", "transformer_blocks.0.attn1.to_out"},
    {"transformer_blocks.1.ff.net.0.proj.weight", "transformer_blocks.1.ff.project_in.proj"},
    {"transformer_blocks.2.attn1.to_q.weight", "transformer_blocks.2.attn1.to_q"},
    {"transformer_blocks.3.ff.net.0.proj.weight", "transformer_blocks.3.ff.net.0.proj"},
    {"transformer_blocks.0.scale_shift_table", "transformer_blocks.0.scale_shift_table"},
    {"scale_shift_table", "scale_shift_table"},
    {"keyframes_abs_pos_embedding", "keyframes_abs_pos_embedding"},
};

bool selected(std::string_view native) {
    return native.starts_with(test::kLtxPrefix) &&
           kTargets.contains(std::string(native.substr(test::kLtxPrefix.size())));
}

void write_adapter(const fs::path& path, const test::Checkpoint& base, bool configured) {
    std::vector<test::Entry> entries;
    std::map<std::string, float> fill;
    for (const auto& tensor : base.entries) {
        if (!selected(tensor.name)) {
            continue;
        }
        const auto& target = kTargets.at(tensor.name.substr(test::kLtxPrefix.size()));
        entries.push_back({target + ".lora_A.default.weight", DType::f32, {2, tensor.shape[1]}});
        entries.push_back({target + ".lora_B.default.weight", DType::bf16, {tensor.shape[0], 2}});
        fill[target + ".lora_A.default.weight"] = 1.0f / 32;
        fill[target + ".lora_B.default.weight"] = 1.0f / 16;
        if (!configured) {
            entries.push_back({target + ".alpha", DType::f32, {}});
            entries.push_back({target + ".scalar", DType::f32, {}});
            fill[target + ".alpha"] = 123;
            fill[target + ".scalar"] = 7;
        }
    }
    // These values must never be scanned or fused: an absent target, a wrong shape, an excluded
    // target and unrelated baggage. Placement happens before selected factors are loaded.
    for (const auto& [target, out, in] : {std::tuple{"transformer_blocks.99.attn1.to_q", 5, 3},
                                          {"transformer_blocks.1.audio_attn1.to_q", 1, 1},
                                          {"audio_proj_out", kSizes.latent, kSizes.audio}}) {
        entries.push_back({std::string(target) + ".lora_A.weight", DType::f32, {2, in}});
        entries.push_back({std::string(target) + ".lora_B.weight", DType::f32, {out, 2}});
        fill[std::string(target) + ".lora_A.weight"] = std::numeric_limits<float>::infinity();
    }
    entries.push_back({"unrelated.statistics", DType::f32, {1}});
    fill["unrelated.statistics"] = std::numeric_limits<float>::infinity();
    std::map<std::string, std::string, std::less<>> metadata{{"model_version", "LTX-2.3"}};
    if (configured) {
        metadata.emplace("lora_adapter_metadata", R"({"peft_type":"LORA","r":2,"lora_alpha":6})");
    }
    test::write_checkpoint(path, std::move(entries), 1602, fill, metadata);
}

void write_cpu_fused(const fs::path& path, const runtime::SafetensorsFile& base,
                     const test::Checkpoint& fixture, double coefficient) {
    std::vector<std::vector<float>> replacements;
    replacements.reserve(kTargets.size());
    std::vector<runtime::TensorData> data;
    for (const auto& tensor : base.tensors()) {
        if (selected(tensor.name)) {
            auto& values = replacements.emplace_back();
            for (const double original : fixture.values.at(tensor.name)) {
                // Rank 2, both rows A=1/32, both columns B=1/16, so B*A=1/256.
                values.push_back(static_cast<float>(original + coefficient / 256));
            }
            data.push_back(
                {tensor.name, DType::f32, tensor.shape, std::as_bytes(std::span(values))});
        } else {
            data.push_back({tensor.name, tensor.dtype, tensor.shape, base.bytes(tensor)});
        }
    }
    runtime::write_safetensors(path, nullptr, data);
}

void compare_stations(const fs::path& actual_path, const fs::path& expected_path,
                      const std::string& expected_name = "the CPU-prefused checkpoint") {
    const runtime::SafetensorsFile actual(actual_path), expected(expected_path);
    // The audio latent where a run has audio; the video's always.
    for (const std::string key : {"video_latent", "audio_latent"}) {
        const runtime::TensorInfo* a = actual.find(key);
        const runtime::TensorInfo* e = expected.find(key);
        KINOMTL_EXPECT((a == nullptr) == (e == nullptr) && (a != nullptr || key == "audio_latent"),
                       key + " is in both stations or neither, as " + expected_name + "'s");
        if (a == nullptr || e == nullptr) {
            continue;
        }
        KINOMTL_EXPECT(a->shape == e->shape && a->dtype == e->dtype &&
                           std::ranges::equal(actual.bytes(*a), expected.bytes(*e)),
                       key + " agrees bit for bit with " + expected_name);
    }
}

void check_overlay(const runtime::SafetensorsFile& checkpoint, const test::Checkpoint& fixture,
                   const std::vector<ltx2::StageAdapter>& selections) {
    runtime::Gpu gpu;
    const kernels::ProductKernels kernels(gpu);
    const kernels::AdapterFusion fusion(gpu);
    runtime::FileStage source(gpu, checkpoint, runtime::Residency::activations);
    source.read([](const auto&) { return true; });
    const auto complete = [&](const ltx2::AdapterWeights::Stage& fused, double coefficient) {
        auto commands = gpu.begin("adapter overlay");
        fused.encode(commands);
        gpu.wait(gpu.commit(commands));
        fused.check();
        std::set<std::uint64_t> addresses;
        for (const auto& tensor : checkpoint.tensors()) {
            if (!selected(tensor.name)) {
                continue;
            }
            const bool half = tensor.name.ends_with(".weight") ||
                              tensor.name.ends_with("keyframes_abs_pos_embedding");
            const auto view = fused.view(tensor.name);
            addresses.insert(view.address);
            const auto observed = runtime::read_floats(view);
            const auto& original = fixture.values.at(tensor.name);
            bool agrees = observed.size() == original.size();
            for (std::size_t i = 0; i < observed.size(); ++i) {
                const double updated = original[i] + coefficient / 256;
                const float expected = half ? static_cast<float>(static_cast<_Float16>(updated))
                                            : static_cast<float>(updated);
                agrees =
                    agrees && observed[i] == expected &&
                    runtime::read_element(checkpoint.bytes(tensor), tensor.dtype, i) == original[i];
            }
            KINOMTL_EXPECT(agrees, tensor.name + " fuses ordered configured and direct terms once");
        }
        KINOMTL_EXPECT(addresses.size() == kTargets.size(),
                       "each selected weight owns a distinct output allocation");
        return addresses;
    };
    // The same source is admitted on either generation; metadata and coverage stay observational.
    for (const auto generation : {ltx2::ModelGeneration::ltx23, ltx2::ModelGeneration::ltx25}) {
        const ltx2::AdapterWeights adapters(checkpoint, selections, generation);
        ltx2::AdapterWeights::Stage fused(gpu, kernels, fusion, source, adapters,
                                          [](auto) { return true; });
        KINOMTL_EXPECT(fused.pending(), "ordinary staged weights defer their GPU work");
        const auto first_addresses = complete(fused, -0.625);
        KINOMTL_EXPECT(adapters.receipts().size() == 3 &&
                           adapters.receipts()[0].selected_targets == kTargets.size() &&
                           adapters.receipts()[0].generation_mismatch ==
                               (generation == ltx2::ModelGeneration::ltx25),
                       "repeated paths remain separate, with generation mismatch reported only");
        auto recycled = fused.take_results();
        KINOMTL_EXPECT(recycled.size() == kTargets.size(),
                       "a completed overlay transfers every output allocation");
        // Buffer order carries no target identity: only exact byte size makes a buffer reusable.
        std::ranges::reverse(recycled);
        auto next_selections = selections;
        for (auto& selection : next_selections) selection.strength *= -2.0;
        const ltx2::AdapterWeights next_adapters(checkpoint, next_selections, generation);
        const ltx2::AdapterWeights::Stage next(
            gpu, kernels, fusion, source, next_adapters, [](auto) { return true; },
            std::move(recycled));
        const auto next_addresses = complete(next, 1.25);
        KINOMTL_EXPECT(next_addresses == first_addresses,
                       "the next overlay reuses the completed outputs for different fused values");
    }
}

// Which steps of a stage bind blocks on the host: none, the first of a newly loaded model, or
// every step of a streamed transformer.
enum class Binds { none, first, every };

void check_bind_timings(std::span<const ltx2::StepTiming> steps, Binds binds) {
    KINOMTL_EXPECT(!steps.empty(), "a denoising stage reports its step timings");
    for (std::size_t index = 0; index < steps.size(); ++index) {
        const auto& step = steps[index];
        KINOMTL_EXPECT(std::isfinite(step.bind_host_seconds) && step.bind_host_seconds >= 0.0 &&
                           std::isfinite(step.bind_overlap_lower_bound_seconds) &&
                           step.bind_overlap_lower_bound_seconds >= 0.0 &&
                           step.bind_overlap_lower_bound_seconds <= step.bind_host_seconds + 1e-3,
                       "the overlap lower bound is finite and bounded by measured host binding");
        const bool binding = binds == Binds::every || (binds == Binds::first && index == 0);
        KINOMTL_EXPECT(binding ? step.bind_host_seconds > 0.0 : step.bind_host_seconds == 0.0,
                       "host binding belongs to the steps that bind blocks: the first of a newly "
                       "loaded model, or every step of a streamed transformer");
    }
}

void packed_factor_stages(const fs::path& directory) {
    const auto adapter_path = directory / "odd-mixed-adapter.safetensors";
    // An unpadded header and mixed element sizes put every source at an odd address. These are
    // valid stored tensors; packing must align their destinations without changing their bytes.
    std::string header =
        R"({"patchify_proj.lora_A.weight":{"dtype":"BF16","shape":[1,3],"data_offsets":[0,6]},)"
        R"("patchify_proj.lora_B.weight":{"dtype":"F16","shape":[2,1],"data_offsets":[6,10]},)"
        R"("proj_out.lora_A.weight":{"dtype":"F32","shape":[1,3],"data_offsets":[10,22]},)"
        R"("proj_out.lora_B.weight":{"dtype":"BF16","shape":[2,1],"data_offsets":[22,26]}})";
    if (header.size() % 2 == 0) header += ' ';
    const std::array<std::uint16_t, 3> first_down{0x3f80, 0x4000, 0x4040};
    const std::array<std::uint16_t, 2> first_up{0x3800, 0xbc00};
    const std::array<float, 3> second_down{0.25f, 0.5f, 1.0f};
    const std::array<std::uint16_t, 2> second_up{0x4000, 0xbf00};
    {
        std::ofstream out(adapter_path, std::ios::binary);
        const auto length = static_cast<std::uint64_t>(header.size());
        for (int i = 0; i < 8; ++i) out.put(static_cast<char>((length >> (8 * i)) & 0xff));
        out << header;
        const std::array<std::span<const std::byte>, 4> payload{
            std::as_bytes(std::span(first_down)), std::as_bytes(std::span(first_up)),
            std::as_bytes(std::span(second_down)), std::as_bytes(std::span(second_up))};
        for (const auto bytes : payload) {
            for (const std::byte byte : bytes) out.put(std::to_integer<char>(byte));
        }
        out.close();
        KINOMTL_EXPECT(out.good(), "the mixed-dtype adapter fixture is written completely");
    }
    const adapters::LoraFile adapter(adapter_path);
    for (const auto& tensor : adapter.file().tensors()) {
        KINOMTL_EXPECT(tensor.offset % 2 == 1, "the fixture exercises odd source offsets");
    }
    const auto base_path = directory / "packed-base.safetensors";
    const std::string first_key = test::kLtxPrefix + "patchify_proj.weight";
    const std::string second_key = test::kLtxPrefix + "proj_out.weight";
    test::write_checkpoint(base_path,
                           {{first_key, DType::bf16, {2, 3}}, {second_key, DType::bf16, {2, 3}}},
                           1703, {{first_key, 0.0f}, {second_key, 0.0f}});
    const runtime::SafetensorsFile checkpoint(base_path);
    // The unit between the large positive and negative terms rounds away in F32. Combining
    // repeated strengths or regrouping them would give 1.25 instead of the ordered 0.25.
    const std::array selections{ltx2::StageAdapter{adapter_path, 1e8, {}, {}, {}},
                                ltx2::StageAdapter{adapter_path, 1.0, {}, {}, {}},
                                ltx2::StageAdapter{adapter_path, -1e8, {}, {}, {}},
                                ltx2::StageAdapter{adapter_path, 0.25, {}, {}, {}}};
    const ltx2::AdapterWeights profile(checkpoint, selections, ltx2::ModelGeneration::ltx23);
    runtime::Gpu gpu;
    const kernels::ProductKernels kernels(gpu);
    const kernels::AdapterFusion fusion(gpu);
    runtime::FileStage source(gpu, checkpoint, runtime::Residency::activations);
    auto factors = std::make_unique<ltx2::AdapterWeights::Factors>(gpu);
    factors->start(profile, [](auto) { return true; });
    source.read([](const auto&) { return true; });
    factors->finish();
    const auto first = factors->weighted(adapter_path, 0, 0.5);
    const auto repeated = factors->weighted(adapter_path, 0, -0.25);
    KINOMTL_EXPECT(first.down.address == repeated.down.address &&
                       first.up.address == repeated.up.address && first.scale == 0.5f &&
                       repeated.scale == -0.25f,
                   "repeated selections share factor bytes and retain separate strengths");
    KINOMTL_EXPECT(first.down.address % 16 == 0 && first.up.address % 16 == 0 &&
                       first.down.dtype == DType::bf16 && first.up.dtype == DType::f16 &&
                       runtime::read_floats(first.down) == std::vector<float>({1, 2, 3}) &&
                       runtime::read_floats(first.up) == std::vector<float>({0.5f, -1}),
                   "packed factors realign odd offsets and retain stored dtypes and values");
    const auto complete = [&](const ltx2::AdapterWeights::Stage& stage) {
        auto commands = gpu.begin("packed adapter factors");
        stage.encode(commands);
        gpu.wait(gpu.commit(commands));
        stage.check();
    };
    ltx2::AdapterWeights::Stage stage(
        gpu, kernels, fusion, source, profile, [](auto) { return true; }, {}, false,
        std::move(factors));
    complete(stage);
    KINOMTL_EXPECT(runtime::read_floats(stage.view(first_key)) ==
                       std::vector<float>({0.125f, 0.25f, 0.375f, -0.25f, -0.5f, -0.75f}),
                   "packed loading preserves the configured order of repeated adapter terms");
    const std::vector<float> expected_second{0.125f, 0.25f, 0.5f, -0.03125f, -0.0625f, -0.125f};
    KINOMTL_EXPECT(runtime::read_floats(stage.view(second_key)) == expected_second,
                   "mixed F32 and BF16 factors are consumed in their original representation");
    factors = stage.take_factors();
    const auto select_second = [&](std::string_view key) { return key == second_key; };
    factors->start(profile, select_second);
    factors->finish();
    const auto reused = factors->weighted(adapter_path, 1, 1.0);
    KINOMTL_EXPECT(reused.down.address == first.down.address &&
                       runtime::read_floats(reused.down) == std::vector<float>({0.25f, 0.5f, 1}) &&
                       runtime::read_floats(reused.up) == std::vector<float>({2, -0.5f}),
                   "a completed slot reuses its packed storage for a different selection");
    bool refused = false;
    try {
        factors->weighted(adapter_path, 0, 1.0);
    } catch (const Error&) {
        refused = true;
    }
    KINOMTL_EXPECT(refused, "a new packed read no longer exposes an unselected old factor");
    const ltx2::AdapterWeights::Stage next(gpu, kernels, fusion, source, profile, select_second,
                                           stage.take_results(), false, std::move(factors));
    complete(next);
    KINOMTL_EXPECT(runtime::read_floats(next.view(second_key)) == expected_second &&
                       runtime::read_floats(next.view(first_key)) == std::vector<float>(6, 0.0f),
                   "reused factor storage updates only the selected weight from its original base");
}

void stage_rounding_boundary(const fs::path& directory) {
    const std::string key = test::kLtxPrefix + "patchify_proj.weight";
    const auto base_path = directory / "rounding-base.safetensors";
    const auto adapter_path = directory / "rounding-adapter.safetensors";
    test::write_checkpoint(base_path, {{key, DType::bf16, {1, 1}}}, 1701, {{key, 1.0f}});
    test::write_checkpoint(
        adapter_path,
        {{"patchify_proj.lora_A.weight", DType::f32, {1, 1}},
         {"patchify_proj.lora_B.weight", DType::f32, {1, 1}}},
        1702,
        {{"patchify_proj.lora_A.weight", 1.0f / 32}, {"patchify_proj.lora_B.weight", 1.0f / 32}});
    runtime::Gpu gpu;
    const kernels::ProductKernels kernels(gpu);
    const kernels::AdapterFusion fusion(gpu);
    const runtime::SafetensorsFile checkpoint(base_path);
    runtime::FileStage original(gpu, checkpoint, runtime::Residency::activations);
    original.read([](const auto&) { return true; });
    const auto complete = [&](const ltx2::AdapterWeights::Stage& stage) {
        auto commands = gpu.begin("stage rounding boundary");
        stage.encode(commands);
        gpu.wait(gpu.commit(commands));
        stage.check();
    };
    const std::array first_selection{ltx2::StageAdapter{adapter_path, 0.5, {}, {}, {}}};
    const ltx2::AdapterWeights first_profile(checkpoint, first_selection,
                                             ltx2::ModelGeneration::ltx23);
    ltx2::AdapterWeights::Stage first(gpu, kernels, fusion, original, first_profile,
                                      [](auto) { return true; });
    complete(first);
    const auto first_view = first.view(key);
    KINOMTL_EXPECT(first_view.host.load<std::uint16_t>(0) == 0x3c00,
                   "stage 1's halfway value rounds to the even F16 value 1");
    const std::array next_selection{ltx2::StageAdapter{adapter_path, 1.0, {}, {}, {}}};
    const ltx2::AdapterWeights next_profile(checkpoint, next_selection,
                                            ltx2::ModelGeneration::ltx23);
    const ltx2::AdapterWeights::Stage next(
        gpu, kernels, fusion, original, next_profile, [](auto) { return true; },
        first.take_results());
    complete(next);
    // Applying only the 0.5 strength difference to rounded stage 1 would round to 1 again.
    const auto next_view = next.view(key);
    KINOMTL_EXPECT(
        next_view.address == first_view.address && next_view.host.load<std::uint16_t>(0) == 0x3c01,
        "stage 2 reuses storage but fuses its full strength from the original base");
    KINOMTL_EXPECT(original.view(key).host.load<std::uint16_t>(0) == 0x3f80,
                   "both profiles leave the original BF16 base exactly 1");

    // A strength whose fused weight overflows F16, 1 + 1e8 / 1024: the check names the target
    // and the adapter that reaches it.
    const std::array overflow_selection{ltx2::StageAdapter{adapter_path, 1e8, {}, {}, {}}};
    const ltx2::AdapterWeights overflow_profile(checkpoint, overflow_selection,
                                                ltx2::ModelGeneration::ltx23);
    const ltx2::AdapterWeights::Stage overflow(gpu, kernels, fusion, original, overflow_profile,
                                               [](auto) { return true; });
    std::string message;
    try {
        complete(overflow);
    } catch (const Error& error) {
        message = error.what();
    }
    KINOMTL_EXPECT(
        message.contains("not finite") && message.contains(key) &&
            message.contains(adapter_path.filename().string()) &&
            message.contains("exclude one of its categories: "),
        "an overflowing fused weight names its target, adapter and categories: " + message);
}

// B biases and differences fuse into biases, norm weights and tables as pairs fuse into weights,
// in order, each source at its strength: a B bias at its pair's configured scale, a difference at
// the strength alone. A vector's update keeps the vector's rank. The dyadic values make every sum
// exact before its one cast.
void difference_overlay(const fs::path& directory) {
    const std::string weight = test::kLtxPrefix + "patchify_proj.weight";
    const std::string bias = test::kLtxPrefix + "patchify_proj.bias";
    const std::string norm = test::kLtxPrefix + "transformer_blocks.0.attn1.q_norm.weight";
    const std::string table = test::kLtxPrefix + "transformer_blocks.0.scale_shift_table";
    const auto base_path = directory / "difference-base.safetensors";
    test::write_checkpoint(base_path,
                           {{weight, DType::bf16, {2, 3}},
                            {bias, DType::bf16, {2}},
                            {norm, DType::bf16, {4}},
                            {table, DType::f32, {2, 4}}},
                           1721, {{weight, 0.5f}, {bias, 0.25f}, {norm, 1.0f}, {table, 0.125f}});
    const std::string table_difference =
        "diffusion_model.transformer_blocks.0.scale_shift_table.diff";
    const auto first = directory / "difference-first.safetensors";
    test::write_checkpoint(
        first,
        {{"patchify_proj.lora_A.weight", DType::f32, {1, 3}},
         {"patchify_proj.lora_B.weight", DType::f32, {2, 1}},
         {"patchify_proj.lora_B.bias", DType::bf16, {2}},
         {"transformer_blocks.0.attn1.q_norm.w_norm", DType::f32, {4}},
         {table_difference, DType::bf16, {2, 4}}},
        1722,
        {{"patchify_proj.lora_A.weight", 1.0f / 32},
         {"patchify_proj.lora_B.weight", 1.0f / 16},
         {"patchify_proj.lora_B.bias", 0.125f},
         {"transformer_blocks.0.attn1.q_norm.w_norm", 0.25f},
         {table_difference, 0.5f}},
        {{"lora_adapter_metadata", R"({"peft_type":"LORA","r":1,"lora_alpha":2})"}});
    const auto second = directory / "difference-second.safetensors";
    test::write_checkpoint(second, {{"patchify_proj.diff_b", DType::f32, {2}}}, 1723,
                           {{"patchify_proj.diff_b", 0.0625f}});
    const runtime::SafetensorsFile checkpoint(base_path);
    // 0.5 - 0.25 of the first source, its pair and B bias scaled by alpha / r = 2; 2 of the second.
    const std::array selections{ltx2::StageAdapter{first, 0.5, {}, {}, {}},
                                ltx2::StageAdapter{second, 2.0, {}, {}, {}},
                                ltx2::StageAdapter{first, -0.25, {}, {}, {}}};
    const ltx2::AdapterWeights profile(checkpoint, selections, ltx2::ModelGeneration::ltx25);
    const auto& receipts = profile.receipts();
    KINOMTL_EXPECT(receipts.size() == 3 && receipts[0].bias_targets == 1 &&
                       receipts[0].difference_targets == 2 && receipts[0].selected_targets == 4 &&
                       receipts[0].placed_targets == 4 && receipts[1].difference_targets == 1 &&
                       receipts[1].selected_targets == 1,
                   "receipts count a source's B biases and differences among its targets");
    runtime::Gpu gpu;
    const kernels::ProductKernels kernels(gpu);
    const kernels::AdapterFusion fusion(gpu);
    runtime::FileStage source(gpu, checkpoint, runtime::Residency::activations);
    source.read([](const auto&) { return true; });
    const ltx2::AdapterWeights::Stage stage(gpu, kernels, fusion, source, profile,
                                            [](auto) { return true; });
    auto commands = gpu.begin("difference overlay");
    stage.encode(commands);
    gpu.wait(gpu.commit(commands));
    stage.check();
    const auto values = [&](const std::string& key) {
        return runtime::read_floats(stage.view(key));
    };
    KINOMTL_EXPECT(values(weight) == std::vector<float>(6, 0.5f + 0.25f * 2 / 512),
                   "the pair takes its configured scale");
    KINOMTL_EXPECT(values(bias) == std::vector<float>(2, 0.25f + 0.25f * 2 * 0.125f + 2 * 0.0625f),
                   "a B bias takes its pair's scale, and a second source's bias difference adds");
    KINOMTL_EXPECT(values(norm) == std::vector<float>(4, 1.0f + 0.25f * 0.25f) &&
                       values(table) == std::vector<float>(8, 0.125f + 0.25f * 0.5f),
                   "differences take the strength alone, as a norm's weight and as a table");
    KINOMTL_EXPECT(stage.view(bias).rank == 1 && stage.view(bias).dim(0) == 2 &&
                       stage.view(norm).rank == 1 && stage.view(norm).dim(0) == 4 &&
                       stage.view(table).rank == 2,
                   "a fused vector keeps its rank");
    KINOMTL_EXPECT(runtime::read_floats(source.view(bias)) == std::vector<float>(2, 0.25f) &&
                       runtime::read_floats(source.view(norm)) == std::vector<float>(4, 1.0f),
                   "the staged originals are unchanged");
}

// The direct bind fuses into the storage the attention prepares: a bias offered by its linear
// layer, a norm's weight by the attention. A zero input row reads a linear layer's bias exactly.
void direct_vectors(const fs::path& directory) {
    const std::string prefix = test::kLtxPrefix + "transformer_blocks.0.attn1.";
    const ltx2::AttentionShape shape{.query_dim = 8, .context_dim = 8, .heads = 2, .head_dim = 4};
    const std::int64_t inner = shape.inner(), query = shape.query_dim;
    std::vector<test::Entry> entries;
    for (const auto& [name, out, in] : {std::tuple{"to_q", inner, query},
                                        {"to_k", inner, query},
                                        {"to_v", inner, query},
                                        {"to_out.0", query, inner},
                                        {"to_gate_logits", std::int64_t{shape.heads}, query}}) {
        entries.push_back({prefix + name + ".weight", DType::bf16, {out, in}});
        entries.push_back({prefix + name + ".bias", DType::bf16, {out}});
    }
    entries.push_back({prefix + "q_norm.weight", DType::bf16, {inner}});
    entries.push_back({prefix + "k_norm.weight", DType::bf16, {inner}});
    const auto base_path = directory / "direct-vectors-base.safetensors";
    const auto fixture = test::write_checkpoint(base_path, entries, 1731);
    const std::string adapter = "transformer_blocks.0.attn1.";
    const auto adapter_path = directory / "direct-vectors-adapter.safetensors";
    test::write_checkpoint(adapter_path,
                           {{adapter + "to_q.diff_b", DType::f32, {inner}},
                            {adapter + "to_k.lora_A.weight", DType::f32, {1, query}},
                            {adapter + "to_k.lora_B.weight", DType::f32, {inner, 1}},
                            {adapter + "to_k.lora_B.bias", DType::f32, {inner}},
                            {adapter + "q_norm.diff", DType::bf16, {inner}}},
                           1732,
                           {{adapter + "to_q.diff_b", 0.125f},
                            {adapter + "to_k.lora_A.weight", 1.0f / 32},
                            {adapter + "to_k.lora_B.weight", 1.0f / 16},
                            {adapter + "to_k.lora_B.bias", 0.25f},
                            {adapter + "q_norm.diff", 0.0625f}});
    runtime::Gpu gpu;
    const kernels::ProductKernels kernels(gpu);
    const kernels::AdapterFusion fusion(gpu);
    const runtime::SafetensorsFile checkpoint(base_path);
    runtime::FileStage source(gpu, checkpoint, runtime::Residency::activations);
    source.read([](const auto&) { return true; });
    const std::array selection{ltx2::StageAdapter{adapter_path, 0.5, {}, {}, {}}};
    const ltx2::AdapterWeights profile(checkpoint, selection, ltx2::ModelGeneration::ltx25);
    ltx2::AdapterWeights::Stage stage(
        gpu, kernels, fusion, source, profile, [](auto) { return true; }, {}, true);
    const ltx2::AttentionWeights attention(gpu, kernels, stage, prefix, shape);
    {
        auto commands = gpu.begin("direct vectors");
        attention.prepare(commands, &stage);
        stage.encode(commands);
        gpu.wait(gpu.commit(commands));
        stage.check();
    }
    const auto half = [](double value) { return static_cast<float>(static_cast<_Float16>(value)); };
    const auto norm = [&](const runtime::Buffer& buffer) {
        return runtime::read_floats(runtime::view(buffer, DType::f16, {inner}));
    };
    std::vector<float> q_norm, k_norm;
    for (const double value : fixture.values.at(prefix + "q_norm.weight")) {
        q_norm.push_back(half(value + 0.5 * 0.0625));
    }
    for (const double value : fixture.values.at(prefix + "k_norm.weight")) {
        k_norm.push_back(half(value));
    }
    KINOMTL_EXPECT(norm(attention.q_norm) == q_norm,
                   "a norm's difference fuses into the FP16 weight the attention prepares");
    KINOMTL_EXPECT(norm(attention.k_norm) == k_norm, "an unadapted norm keeps the ordinary copy");
    constexpr std::int64_t rows = 2;
    const auto zero = test::upload(gpu, std::vector<_Float16>(rows * query, 0), "zero input");
    for (const auto& [linear, name, delta] : {std::tuple{&attention.to_q, "to_q", 0.5 * 0.125},
                                              std::tuple{&attention.to_k, "to_k", 0.5 * 0.25},
                                              std::tuple{&attention.to_v, "to_v", 0.0}}) {
        auto output = test::upload(
            gpu, std::vector<float>(rows * inner, std::numeric_limits<float>::quiet_NaN()),
            "bias output");
        auto commands = gpu.begin("bias read");
        linear->encode(kernels, commands, runtime::Signal::in(zero, DType::f16, rows, query),
                       runtime::Signal::in(output, DType::f32, rows, inner));
        gpu.wait(gpu.commit(commands));
        const auto& original = fixture.values.at(prefix + name + ".bias");
        bool agrees = true;
        for (std::int64_t row = 0; row < rows; ++row) {
            for (std::int64_t i = 0; i < inner; ++i) {
                agrees &= output.bytes().load<float>(row * inner + i) ==
                          static_cast<float>(original[i] + delta);
            }
        }
        KINOMTL_EXPECT(agrees, std::string(name) +
                                   (delta == 0.0 ? "'s unadapted bias keeps the ordinary copy"
                                                 : "'s bias update fuses into the F32 bias the "
                                                   "linear layer prepares"));
    }
}

// A B bias on a feed-forward layer that has no bias, as LTX-2.5's have none, starts from zeros, as
// diffusers and ComfyUI apply it: every feed-forward layer of that stream then has a bias, zeros
// where no update lands, and the other stream keeps none. In the overlay and in the direct bind.
void missing_feed_forward_bias(const fs::path& directory) {
    const std::string block = test::kLtxPrefix + "transformer_blocks.0.";
    const std::string up = block + "ff.net.0.proj", down = block + "ff.net.2";
    const std::string audio_up = block + "audio_ff.net.0.proj";
    constexpr std::int64_t dim = 2, inner = 4;
    const auto base_path = directory / "missing-bias-base.safetensors";
    test::write_checkpoint(
        base_path,
        {{up + ".weight", DType::bf16, {inner, dim}},
         {down + ".weight", DType::bf16, {dim, inner}},
         {audio_up + ".weight", DType::bf16, {inner, dim}}},
        1741, {{up + ".weight", 0.5f}, {down + ".weight", 0.25f}, {audio_up + ".weight", 0.5f}});
    const std::string adapter = "transformer_blocks.0.ff.net.0.proj.";
    const auto adapter_path = directory / "missing-bias-adapter.safetensors";
    test::write_checkpoint(adapter_path,
                           {{adapter + "lora_A.weight", DType::f32, {1, dim}},
                            {adapter + "lora_B.weight", DType::f32, {inner, 1}},
                            {adapter + "lora_B.bias", DType::f32, {inner}}},
                           1742,
                           {{adapter + "lora_A.weight", 1.0f / 32},
                            {adapter + "lora_B.weight", 1.0f / 16},
                            {adapter + "lora_B.bias", 0.25f}});
    const runtime::SafetensorsFile checkpoint(base_path);
    const std::array selection{ltx2::StageAdapter{adapter_path, 0.5, {}, {}, {}}};
    const ltx2::AdapterWeights profile(checkpoint, selection, ltx2::ModelGeneration::ltx25);
    const auto& receipt = profile.receipts().front();
    KINOMTL_EXPECT(
        receipt.bias_targets == 1 && receipt.added_biases == 1 && receipt.skipped_reasons.empty(),
        "the B bias lands on the bias the layer lacks, nothing skipped");
    KINOMTL_EXPECT(profile.adds_ff_bias(false) && !profile.adds_ff_bias(true) &&
                       profile.added_bias(up + ".bias") == inner &&
                       profile.added_bias(down + ".bias") == dim &&
                       !profile.added_bias(audio_up + ".bias"),
                   "the video stream's feed-forward layers all take biases, the audio's none");
    runtime::Gpu gpu;
    const kernels::ProductKernels kernels(gpu);
    const kernels::AdapterFusion fusion(gpu);
    runtime::FileStage source(gpu, checkpoint, runtime::Residency::activations);
    source.read([](const auto&) { return true; });
    {
        const ltx2::AdapterWeights::Stage stage(gpu, kernels, fusion, source, profile,
                                                [](auto) { return true; });
        auto commands = gpu.begin("missing bias overlay");
        stage.encode(commands);
        gpu.wait(gpu.commit(commands));
        stage.check();
        KINOMTL_EXPECT(runtime::read_floats(stage.view(up + ".bias")) ==
                               std::vector<float>(inner, 0.5f * 0.25f) &&
                           stage.view(up + ".bias").rank == 1,
                       "the B bias adds to zeros at its pair's scale, as a vector");
        KINOMTL_EXPECT(
            runtime::read_floats(stage.view(down + ".bias")) == std::vector<float>(dim, 0.0f),
            "a feed-forward layer no update reaches reads a zero bias");
    }
    ltx2::AdapterWeights::Stage stage(
        gpu, kernels, fusion, source, profile, [](auto) { return true; }, {}, true);
    const layers::Linear up_linear = layers::load_linear(gpu, kernels, stage, up, inner, dim, true);
    const layers::Linear down_linear =
        layers::load_linear(gpu, kernels, stage, down, dim, inner, true);
    {
        auto commands = gpu.begin("missing bias direct");
        up_linear.prepare(commands, &stage);
        down_linear.prepare(commands, &stage);
        stage.encode(commands);
        gpu.wait(gpu.commit(commands));
        stage.check();
    }
    constexpr std::int64_t rows = 2;
    for (const auto& [linear, in, out, value] : {std::tuple{&up_linear, dim, inner, 0.5f * 0.25f},
                                                 std::tuple{&down_linear, inner, dim, 0.0f}}) {
        const auto zero = test::upload(gpu, std::vector<_Float16>(rows * in, 0), "zero input");
        auto output = test::upload(
            gpu, std::vector<float>(rows * out, std::numeric_limits<float>::quiet_NaN()),
            "bias output");
        auto commands = gpu.begin("missing bias read");
        linear->encode(kernels, commands, runtime::Signal::in(zero, DType::f16, rows, in),
                       runtime::Signal::in(output, DType::f32, rows, out));
        gpu.wait(gpu.commit(commands));
        bool agrees = true;
        for (std::int64_t i = 0; i < rows * out; ++i) {
            agrees &= output.bytes().load<float>(i) == value;
        }
        KINOMTL_EXPECT(agrees, value == 0.0f
                                   ? "a direct bind's untouched missing bias reads zero"
                                   : "a direct bind fuses the B bias into the zeros its linear "
                                     "layer prepares");
    }
}

// A whole run with B biases on the video feed-forward layers of a transformer that has none, as
// LTX-2.5's: zero B biases leave it bit for bit as the same pairs without them, nonzero ones
// change it, and the streamed transformer, whose look-ahead builds each block before its bind,
// gives the bound one's latents.
void missing_ff_bias_generate(const fs::path& directory) {
    const auto base_path = directory / "ff-bias-base.safetensors";
    std::map<std::string, float> fill;
    for (const auto& [key, target] : kTargets) {
        if (key.ends_with("table")) {
            fill[test::kLtxPrefix + key] = 0.125f;
        }
    }
    const auto fixture =
        test::write_checkpoint(base_path, test::ltx_entries(kSizes, false, true), 1751, fill);
    // Rank-1 pairs on every video feed-forward layer, with B biases of `bias` or none.
    std::size_t layers = 0;
    const auto write = [&](const fs::path& path, std::optional<float> bias) {
        std::vector<test::Entry> entries;
        std::map<std::string, float> values;
        layers = 0;
        for (const auto& tensor : fixture.entries) {
            const std::string name = tensor.name.substr(test::kLtxPrefix.size());
            if (name.contains("audio_ff") ||
                !(name.ends_with(".ff.net.0.proj.weight") || name.ends_with(".ff.net.2.weight"))) {
                continue;
            }
            const std::string stem = name.substr(0, name.size() - std::string(".weight").size());
            entries.push_back({stem + ".lora_A.weight", DType::f32, {1, tensor.shape[1]}});
            entries.push_back({stem + ".lora_B.weight", DType::f32, {tensor.shape[0], 1}});
            values[stem + ".lora_A.weight"] = 1.0f / 64;
            values[stem + ".lora_B.weight"] = 1.0f / 32;
            if (bias) {
                entries.push_back({stem + ".lora_B.bias", DType::f32, {tensor.shape[0]}});
                values[stem + ".lora_B.bias"] = *bias;
            }
            ++layers;
        }
        test::write_checkpoint(path, std::move(entries), 1752, values);
    };
    const auto pairs = directory / "ff-pairs.safetensors";
    const auto zero = directory / "ff-zero-biases.safetensors";
    const auto biased = directory / "ff-biases.safetensors";
    write(pairs, std::nullopt);
    write(zero, 0.0f);
    write(biased, 1.0f / 16);

    const auto upscaler = directory / "ff-bias-upscaler.safetensors";
    const auto vae = directory / "ff-bias-vae.safetensors";
    test::upscaler::write_files(upscaler, vae, test::upscaler::make_model(1753, kSizes.latent));
    const auto text_path = directory / "ff-bias-text.safetensors";
    auto video = test::normal_f16(3 * kSizes.video, 0, 1, 1754);
    auto audio = test::normal_f16(3 * kSizes.audio, 0, 1, 1755);
    const std::int64_t video_shape[] = {3, kSizes.video}, audio_shape[] = {3, kSizes.audio};
    ltx2::write_text_station(
        text_path, nullptr,
        runtime::TensorView::dense(DType::f16, video_shape, 0, std::as_bytes(std::span(video))),
        runtime::TensorView::dense(DType::f16, audio_shape, 0, std::as_bytes(std::span(audio))),
        "a folded paper shape", ltx2::ModelGeneration::ltx25, {});
    ltx2::GenerateRequest request;
    request.transformer = base_path;
    request.video_vae = vae;
    request.spatial_upscaler = upscaler;
    request.text_conditioning = text_path;
    // Stage 2 has 512 video tokens, reaching the rank-26 feed-forward route.
    request.width = request.height = 512;
    request.frames = 9;
    request.generate_audio = false;
    request.mark_first_frame = true;
    request.stage1_sampler = request.stage2_sampler = Sampler::euler;
    const auto run = [&](const fs::path& adapter, const std::string& name, bool streamed) {
        auto r = request;
        r.adapters = {{.path = adapter, .strength = 1.0}};
        r.final_latents = directory / ("latents-" + name + ".safetensors");
        r.stream_transformer = streamed;
        return ltx2::run_generate(r);
    };
    const auto plain = run(pairs, "ff-pairs", false);
    const auto zeros = run(zero, "ff-zero-biases", false);
    const auto with_biases = run(biased, "ff-biases", false);
    const auto streamed = run(biased, "ff-biases-streamed", true);
    KINOMTL_EXPECT(layers == 8 && plain.adapters.front().added_biases == 0 &&
                       zeros.adapters.front().added_biases == layers &&
                       with_biases.adapters.front().added_biases == layers &&
                       streamed.adapters.front().added_biases == layers,
                   "the receipts count the B biases on the feed-forward layers' missing biases");
    KINOMTL_EXPECT(with_biases.rank26_feed_forward,
                   "the biased feed-forward layers run the rank-26 route too");
    compare_stations(directory / "latents-ff-zero-biases.safetensors",
                     directory / "latents-ff-pairs.safetensors", "the same pairs without B biases");
    compare_stations(directory / "latents-ff-biases-streamed.safetensors",
                     directory / "latents-ff-biases.safetensors", "the transformer bound once");
    const runtime::SafetensorsFile changed(directory / "latents-ff-biases.safetensors");
    const runtime::SafetensorsFile unchanged(directory / "latents-ff-pairs.safetensors");
    KINOMTL_EXPECT(!std::ranges::equal(changed.bytes(*changed.find("video_latent")),
                                       unchanged.bytes(*unchanged.find("video_latent"))),
                   "nonzero B biases on the missing feed-forward biases change the run");
}

// Over a BF16 base, and over an F8 one through the scaled stage the bind reads it with, whose
// bytes fusion reads as the F16 values they decode to, which the adapter's delta adds to exactly
// in FP32.
void retained_product_weights(const fs::path& directory, DType base) {
    constexpr std::int64_t out = 5, in = 12;
    const std::array<std::string, 2> labels{test::kLtxPrefix + "patchify_proj",
                                            test::kLtxPrefix + "proj_out"};
    const std::string form(runtime::dtype_symbol(base));
    const auto base_path = directory / ("retained-base-" + form + ".safetensors");
    const auto adapter_path = directory / ("retained-adapter-" + form + ".safetensors");
    const auto fixture = test::write_checkpoint(
        base_path,
        {{labels[0] + ".weight", base, {out, in}}, {labels[1] + ".weight", base, {out, in}}}, 1711);
    test::write_checkpoint(
        adapter_path,
        {{"patchify_proj.lora_A.weight", DType::bf16, {2, in}},
         {"patchify_proj.lora_B.weight", DType::f32, {out, 2}}},
        1712,
        {{"patchify_proj.lora_A.weight", 1.0f / 32}, {"patchify_proj.lora_B.weight", 1.0f / 16}});
    runtime::Gpu gpu;
    const kernels::ProductKernels kernels(gpu);
    const kernels::AdapterFusion fusion(gpu);
    for (const auto layout : {layers::Linear::Layout::kn, layers::Linear::Layout::nk,
                              layers::Linear::Layout::nk_blocked}) {
        std::array<std::unique_ptr<layers::Linear>, 2> linears;
        std::array<std::uint64_t, 2> addresses{};
        {
            const runtime::SafetensorsFile checkpoint(base_path);
            layers::ScaledStage original(gpu, checkpoint, runtime::Residency::activations);
            original.read([](const auto&) { return true; });
            const std::array selection{ltx2::StageAdapter{adapter_path, 0.75, {}, {}, {}}};
            const ltx2::AdapterWeights profile(checkpoint, selection, ltx2::ModelGeneration::ltx23);
            ltx2::AdapterWeights::Stage stage(
                gpu, kernels, fusion, original, profile, [](auto) { return true; }, {}, true);
            for (std::size_t i = 0; i < linears.size(); ++i) {
                linears[i] = std::make_unique<layers::Linear>(layers::load_linear(
                    gpu, kernels, stage, labels[i], out, in, false,
                    layers::Linear::Options{
                        .layout = layout,
                        .input_blocks = layout == layers::Linear::Layout::nk_blocked ? 3 : 1}));
                addresses[i] = linears[i]->weights().address();
            }
            auto commands = gpu.begin("direct adapted and ordinary preparation");
            for (const auto& linear : linears) linear->prepare(commands, &stage);
            KINOMTL_EXPECT(stage.pending(), "a matching linear registers a deferred final write");
            stage.encode(commands);
            gpu.wait(gpu.commit(commands));
            stage.check();
            KINOMTL_EXPECT(stage.take_results().empty(),
                           "direct fusion leaves final allocations owned by the linear layers");
        }
        // Source staging, adapter factors, and the preparation callback have all ended. The
        // model's prepared allocations must still serve later steps with different inputs.
        for (int step = 0; step < 3; ++step) {
            const std::int64_t rows = 2 + step;
            std::vector<_Float16> input_values(rows * in);
            for (std::size_t i = 0; i < input_values.size(); ++i)
                input_values[i] = static_cast<_Float16>((int((i * 3 + step) % 11) - 5) / 8.0f);
            const auto input = test::upload(gpu, input_values, "retained linear input");
            const auto input_view = runtime::Signal::in(input, DType::f16, rows, in);
            for (std::size_t index = 0; index < linears.size(); ++index) {
                auto output = test::upload(
                    gpu, std::vector<float>(rows * out, std::numeric_limits<float>::quiet_NaN()),
                    "retained linear output");
                auto commands = gpu.begin("later linear step");
                linears[index]->encode(kernels, commands, input_view,
                                       runtime::Signal::in(output, DType::f32, rows, out));
                gpu.wait(gpu.commit(commands));
                KINOMTL_EXPECT(linears[index]->weights().address() == addresses[index],
                               "later steps retain the product's original allocation");
                const auto& source = fixture.values.at(labels[index] + ".weight");
                bool agrees = true;
                for (std::int64_t row = 0; row < rows; ++row) {
                    for (std::int64_t y = 0; y < out; ++y) {
                        double expected = 0;
                        for (std::int64_t x = 0; x < in; ++x) {
                            const double fused = source[y * in + x] + (index == 0 ? 3.0 / 1024 : 0);
                            expected += static_cast<double>(input_values[row * in + x]) *
                                        static_cast<double>(static_cast<_Float16>(fused));
                        }
                        agrees &= std::abs(output.bytes().load<float>(row * out + y) - expected) <=
                                  2e-6 * std::max(1.0, std::abs(expected));
                    }
                }
                KINOMTL_EXPECT(agrees, index == 0
                                           ? "later steps read the retained adapted final layout"
                                           : "an unadapted weight keeps the ordinary gather path");
            }
        }
    }
}

void two_stages(const fs::path& directory) {
    const auto base_path = directory / "base.safetensors";
    std::map<std::string, float> fill;
    for (const auto& [key, target] : kTargets) {
        if (key.ends_with("table")) {
            fill[test::kLtxPrefix + key] = 0.125f;
        }
    }
    const auto fixture =
        test::write_checkpoint(base_path, test::ltx_entries(kSizes, false, true), 1601, fill);
    const runtime::SafetensorsFile base(base_path);
    const auto peft = directory / "peft.safetensors", direct = directory / "direct.safetensors";
    write_adapter(peft, fixture, true);
    write_adapter(direct, fixture, false);
    const std::vector<ltx2::StageAdapter> second{
        {peft, -0.5, {"audio"}, {}, {}},
        {peft, 0.25, {"audio"}, {}, {}},
        {direct, 0.125, {"audio"}, {}, {}},
        {directory / "missing-zero.safetensors", 0, {}, {}, {}}};
    check_overlay(base, fixture, second);

    const auto upscaler = directory / "upscaler.safetensors", vae = directory / "vae.safetensors";
    test::upscaler::write_files(upscaler, vae, test::upscaler::make_model(1603, kSizes.latent));
    const auto text_path = directory / "text.safetensors";
    auto video = test::normal_f16(3 * kSizes.video, 0, 1, 1604);
    auto audio = test::normal_f16(3 * kSizes.audio, 0, 1, 1605);
    const std::int64_t video_shape[] = {3, kSizes.video}, audio_shape[] = {3, kSizes.audio};
    ltx2::write_text_station(
        text_path, nullptr,
        runtime::TensorView::dense(DType::f16, video_shape, 0, std::as_bytes(std::span(video))),
        runtime::TensorView::dense(DType::f16, audio_shape, 0, std::as_bytes(std::span(audio))),
        "a folded paper shape", ltx2::ModelGeneration::ltx25, {});
    ltx2::GenerateRequest request;
    request.transformer = base_path;
    request.video_vae = vae;
    request.spatial_upscaler = upscaler;
    request.text_conditioning = text_path;
    // Stage 2 has 512 video tokens, reaching the rank-26 feed-forward route.
    request.width = request.height = 512;
    request.frames = 9;
    request.generate_audio = false;
    request.mark_first_frame = true;
    request.stage1_sampler = request.stage2_sampler = Sampler::euler;
    request.stage1_latents = directory / "stage1.safetensors";
    request.final_latents = directory / "native.safetensors";
    request.adapters = {
        {.path = peft, .strength = 0.25, .exclude = {"audio"}, .stage2_strength = -0.5},
        {.path = peft, .strength = 0.125, .exclude = {"audio"}, .stage2_strength = 0.25},
        {.path = direct, .strength = 0.125, .exclude = {"audio"}},
        {.path = directory / "missing-zero.safetensors", .strength = 0},
    };
    test::StageBinds loads{};
    int receipts = 0;
    const auto loaded = test::count_loads(loads);
    request.events = [&](const ltx2::GenerateEvent& event) {
        loaded(event);
        receipts += event.kind == ltx2::GenerateEvent::Kind::adapter;
    };
    const test::StageBinds each_once{1, 1}, stage1_once{1, 0};
    const auto report = ltx2::run_generate(request);
    KINOMTL_EXPECT(
        report.audio_tokens == 0 &&
            runtime::SafetensorsFile(request.stage1_latents).find("audio_latent") == nullptr &&
            runtime::SafetensorsFile(request.final_latents).find("audio_latent") == nullptr,
        "a run without audio denoises and saves the video alone");
    check_bind_timings(report.stage1_steps, Binds::first);
    check_bind_timings(report.stage2_steps, Binds::first);
    KINOMTL_EXPECT(report.stage2_video_tokens == 512 && report.rank26_feed_forward &&
                       report.rank26_projections,
                   "adapted weights execute both rank-26 routes");
    KINOMTL_EXPECT(loads == each_once && test::counted_binds(request) == loads && receipts == 6 &&
                       report.adapters.size() == 6 && report.adapters.front().stage == 1 &&
                       report.adapters.back().stage == 2,
                   "different profiles bind a fresh transformer, as transformer_binds counts, and "
                   "report every stage's source");

    // The streamed transformer binds and fuses every block in every step of both stages, into
    // one block's storage, and gives the same latents.
    auto streamed = request;
    streamed.stream_transformer = true;
    streamed.stage1_latents.clear();
    streamed.final_latents = directory / "streamed.safetensors";
    const auto streamed_report = ltx2::run_generate(streamed);
    check_bind_timings(streamed_report.stage1_steps, Binds::every);
    check_bind_timings(streamed_report.stage2_steps, Binds::every);
    KINOMTL_EXPECT(streamed_report.stream_transformer && !report.stream_transformer &&
                       streamed_report.weight_bytes < report.weight_bytes &&
                       streamed_report.adapters.size() == 6,
                   "the streamed transformer holds less than the bound one and reports every "
                   "stage's source");
    compare_stations(streamed.final_latents, request.final_latents, "the transformer bound once");

    const auto cpu_path = directory / "cpu-stage2.safetensors";
    write_cpu_fused(cpu_path, base, fixture, -0.625);
    auto resumed = request;
    resumed.transformer = cpu_path;
    resumed.stage1_latents.clear();
    resumed.final_latents = directory / "cpu.safetensors";
    resumed.restart = ltx2::GenerateRequest::Restart::stage2;
    resumed.restart_latents = request.stage1_latents;
    resumed.adapters = {
        {.path = directory / "missing-stage1.safetensors", .strength = 1, .stage2_strength = 0}};
    loads = {};
    const auto resumed_report = ltx2::run_generate(resumed);
    check_bind_timings(resumed_report.stage2_steps, Binds::first);
    const test::StageBinds stage2_once{0, 1};
    KINOMTL_EXPECT(resumed_report.adapters.empty() && loads == stage2_once &&
                       test::counted_binds(resumed) == loads,
                   "stage-2 restart never opens stage-1-only sources, and binds stage 2 alone");
    compare_stations(request.final_latents, resumed.final_latents);

    // Equal stage profiles keep the same transformer. A separate CPU checkpoint supplies the
    // counterfactual: compounding the second stage would change the exact latent result.
    for (auto& adapter : request.adapters) {
        adapter.stage2_strength.reset();
    }
    request.stage1_latents.clear();
    request.final_latents = directory / "same.safetensors";
    loads = {};
    receipts = 0;
    const auto same = ltx2::run_generate(request);
    check_bind_timings(same.stage1_steps, Binds::first);
    check_bind_timings(same.stage2_steps, Binds::none);
    KINOMTL_EXPECT(loads == stage1_once && test::counted_binds(request) == loads && receipts == 6 &&
                       same.adapters.size() == 6,
                   "an unchanged profile reuses weights while retaining both stage receipts");
    const auto same_cpu = directory / "cpu-same.safetensors";
    write_cpu_fused(same_cpu, base, fixture, 1.25);
    resumed.transformer = same_cpu;
    resumed.final_latents = directory / "same-expected.safetensors";
    ltx2::run_generate(resumed);
    compare_stations(request.final_latents, resumed.final_latents);

    // A sigma window of 0.95 holds stage 1's first five levels, 1 to 0.975, and none of stage 2's:
    // stage 1 binds the adapter, then the transformer alone for its sixth step, and stage 2 keeps
    // that. The receipt gives each step's strength, and the latents differ from the adapter's at
    // every step and from none.
    const auto video_of = [](const fs::path& path) {
        const runtime::SafetensorsFile file(path);
        const auto bytes = file.bytes(*file.find("video_latent"));
        return std::vector(bytes.begin(), bytes.end());
    };
    auto windowed = request;
    windowed.adapters = {
        {.path = direct,
         .strength = 0.5,
         .sigma_window = ltx2::parse_sigma_window("0.95", ltx2::BandValue::strength)}};
    windowed.final_latents = directory / "windowed.safetensors";
    std::vector<std::string> binds;
    windowed.events = [&](const ltx2::GenerateEvent& event) {
        if (event.kind == ltx2::GenerateEvent::Kind::started &&
            event.phase == ltx2::Phase::load_transformer) {
            binds.emplace_back(event.name);
        }
    };
    const auto window_report = ltx2::run_generate(windowed);
    const test::StageBinds stage1_twice{2, 0};
    KINOMTL_EXPECT(binds.size() == 2 && binds[1].ends_with("stage 1 transformer for step 6") &&
                       test::counted_binds(windowed) == stage1_twice &&
                       window_report.adapters.size() == 1 && window_report.adapters[0].stage == 1 &&
                       window_report.adapters[0].step_strengths ==
                           (std::vector<double>{0.5, 0.5, 0.5, 0.5, 0.5, 0, 0, 0}),
                   "stage 1 binds again where the window stops holding its levels, and stage 2, "
                   "outside the window, keeps the transformer alone");
    auto whole = windowed;
    whole.adapters[0].sigma_window.clear();
    whole.final_latents = directory / "whole.safetensors";
    whole.events = {};
    ltx2::run_generate(whole);
    auto bare = whole;
    bare.adapters.clear();
    bare.final_latents = directory / "bare.safetensors";
    ltx2::run_generate(bare);
    const auto windowed_video = video_of(windowed.final_latents);
    KINOMTL_EXPECT(windowed_video != video_of(whole.final_latents) &&
                       windowed_video != video_of(bare.final_latents),
                   "the window applies the adapter at some steps, not at every step or none");
    // Lists of strengths that give each step the window's strength run as the window does: the
    // same binds, the same receipt and the same latents.
    auto listed = windowed;
    listed.adapters[0].sigma_window.clear();
    listed.adapters[0].stage1_steps = {0.5, 0.5, 0.5, 0.5, 0.5, 0, 0, 0};
    listed.adapters[0].stage2_steps = {0, 0, 0};
    listed.final_latents = directory / "listed.safetensors";
    binds.clear();
    const auto list_report = ltx2::run_generate(listed);
    KINOMTL_EXPECT(
        binds.size() == 2 && binds[1].ends_with("stage 1 transformer for step 6") &&
            list_report.adapters.size() == 1 &&
            list_report.adapters[0].step_strengths == window_report.adapters[0].step_strengths &&
            video_of(listed.final_latents) == windowed_video,
        "a list that gives each step the window's strength binds, records and "
        "denoises as the window does");

    // A chunked run binds again in every chunk wherever a stage's profile changes, as
    // transformer_binds counts for the plan: with stage 1's list above and the adapter on stage
    // 2's first step alone, two chunks bind four times in each stage, where the whole clip binds
    // twice in each.
    auto chunked = listed;
    chunked.width = chunked.height = 128;
    chunked.frames = 33;
    chunked.chunks =
        ltx2::GenerateRequest::Chunks{.frames = 25, .carry_frames = 17, .blend_frames = 17};
    chunked.adapters[0].stage2_steps = {0.5, 0, 0};
    chunked.final_latents = directory / "chunked.safetensors";
    loads = {};
    chunked.events = test::count_loads(loads);
    ltx2::run_generate(chunked);
    auto unchunked = chunked;
    unchunked.chunks.reset();
    const test::StageBinds each_four{4, 4}, each_twice{2, 2};
    KINOMTL_EXPECT(loads == each_four && test::counted_binds(chunked) == loads &&
                       test::counted_binds(unchunked) == each_twice,
                   "a chunked run binds each stage's segments again in every chunk, as "
                   "transformer_binds counts");

    auto decode = request;
    decode.restart = ltx2::GenerateRequest::Restart::decode;
    decode.text_conditioning.clear();
    decode.restart_latents = request.final_latents;
    decode.final_latents = directory / "decode-copy.safetensors";
    decode.adapters = {{.path = directory / "missing-decode.safetensors"}};
    loads = {};
    decode.events = test::count_loads(loads);
    const test::StageBinds none{};
    KINOMTL_EXPECT(ltx2::run_generate(decode).adapters.empty() && loads == none &&
                       test::counted_binds(decode) == none,
                   "decode never opens adapter sources, nor binds the transformer");
    compare_stations(decode.final_latents, decode.restart_latents);

    // A block-0 weight that overflows F16 while the blocks stream, 1e8 / 256 per element: the
    // check before block 2 reuses its slot names the target and the adapter. The forward's last
    // check sees only blocks 2 and 3, and the latent's own check would name neither.
    const std::string target = "transformer_blocks.0.attn1.to_q";
    const auto& shape = base.tensor(test::kLtxPrefix + target + ".weight").shape;
    const auto overflow_path = directory / "overflow.safetensors";
    test::write_checkpoint(
        overflow_path,
        {{target + ".lora_A.weight", DType::f32, {2, shape[1]}},
         {target + ".lora_B.weight", DType::f32, {shape[0], 2}}},
        1606, {{target + ".lora_A.weight", 1.0f / 32}, {target + ".lora_B.weight", 1.0f / 16}});
    auto overflow = request;
    overflow.adapters = {{.path = overflow_path, .strength = 1e8}};
    overflow.final_latents = directory / "overflow-latents.safetensors";
    std::string message;
    try {
        ltx2::run_generate(overflow);
    } catch (const Error& error) {
        message = error.what();
    }
    KINOMTL_EXPECT(
        message.contains("not finite") && message.contains(test::kLtxPrefix + target + ".weight") &&
            message.contains(overflow_path.filename().string()) &&
            message.contains("exclude one of its categories: "),
        "a streamed block's overflowing weight names its target and adapter: " + message);
    auto streamed_overflow = overflow;
    streamed_overflow.stream_transformer = true;
    streamed_overflow.final_latents = directory / "streamed-overflow-latents.safetensors";
    const std::string streamed_message =
        test::thrown([&] { ltx2::run_generate(streamed_overflow); });
    KINOMTL_EXPECT(streamed_message.contains("not finite") &&
                       streamed_message.contains(test::kLtxPrefix + target + ".weight") &&
                       streamed_message.contains(overflow_path.filename().string()),
                   "a streamed transformer's overflowing weight names its target and adapter: " +
                       streamed_message);
}

}  // namespace

int main() {
    return kinomtl::test::run("adapter_runtime", [] {
        const kinomtl::test::TemporaryDirectory directory;
        packed_factor_stages(directory.path);
        stage_rounding_boundary(directory.path);
        difference_overlay(directory.path);
        direct_vectors(directory.path);
        missing_feed_forward_bias(directory.path);
        missing_ff_bias_generate(directory.path);
        retained_product_weights(directory.path, DType::bf16);
        retained_product_weights(directory.path, DType::f8_e4m3);
        two_stages(directory.path);
    });
}
