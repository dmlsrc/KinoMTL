// LTX's transformer from a Diffusers transformer folder, against the same small transformer
// written as a native file: the folder's tensors, in three shards placed by an index, a block's
// tensors split between two and the modulation tables BF16, open under their native names with
// the native file's shapes; give the same configuration and generation, which is LTX-2.5's by the
// keyframe embedding, else by a video feed-forward without biases; bind to the same tables'
// bits; and give the native file's step bits, bound before the step, through the first forward or
// in every forward, with an adapter fused into a linear and two tables as well. A folder without
// an index, one diffusion_pytorch_model.safetensors, opens the same. A folder that lacks a tensor
// the transformer reads is refused naming that tensor's native name and the folder; and a folder
// whose tensor has no native name, whose two tensors share one, whose index names a missing shard
// or a file outside the folder, places a tensor in a shard that does not hold it, or misses a
// tensor a shard holds, or that holds neither an index nor the single file, is refused naming the
// tensor and its file.
#include "engine/models/ltx2/transformer_files.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/models/ltx2/adapter_weights.hpp"
#include "engine/models/ltx2/model_files.hpp"
#include "engine/models/ltx2/streamed_bind.hpp"
#include "engine/models/ltx2/transformer_weights.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/engine/models/ltx2/euler_step.hpp"
#include "tests/engine/models/ltx2/ltx_checkpoint.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using ltx2::BlockBind;
using ltx2::StreamedBind;
using ltx2::TransformerConfig;
using ltx2::TransformerFiles;
using ltx2::TransformerWeights;
using runtime::DType;
using runtime::TensorInfo;
namespace fs = std::filesystem;

constexpr test::LtxSizes kSizes{256, 2, 1024, 128, 2, 512, 32, 256, 3};

bool same_config(const TransformerConfig& a, const TransformerConfig& b) {
    const auto same_stream = [](const ltx2::StreamConfig& x, const ltx2::StreamConfig& y) {
        return x.dim == y.dim && x.heads == y.heads && x.head_dim == y.head_dim &&
               x.ff_inner == y.ff_inner && x.ff_bias == y.ff_bias;
    };
    return a.blocks == b.blocks && same_stream(a.video, b.video) && same_stream(a.audio, b.audio) &&
           a.latent_channels == b.latent_channels && a.timestep_features == b.timestep_features &&
           a.keyframes == b.keyframes && a.prefix == b.prefix;
}

// Every table the weights hold, as F32 bits: each block's, then the output tables.
std::vector<std::uint32_t> table_bits(const TransformerWeights& weights) {
    std::vector<std::uint32_t> bits;
    const auto add = [&](const runtime::Buffer& buffer) {
        const std::vector<std::uint32_t> part = test::snapshot<std::uint32_t>(buffer);
        bits.insert(bits.end(), part.begin(), part.end());
    };
    for (int block = 0; block < weights.bound_blocks(); ++block) {
        add(weights.block(block).tables.values);
    }
    add(weights.global().output_table);
    add(weights.global().audio_output_table);
    return bits;
}

// An adapter on a block-0 linear, a block-1 table and the video output table, its factors
// dyadic so each fused value is exact.
void write_adapter(const fs::path& path) {
    std::vector<test::Entry> entries;
    std::map<std::string, float> fill;
    for (const auto& [target, out, in] :
         {std::tuple{"transformer_blocks.0.attn1.to_q", kSizes.video, kSizes.video},
          {"transformer_blocks.1.scale_shift_table", 9, kSizes.video},
          {"scale_shift_table", 2, kSizes.video}}) {
        entries.push_back({std::string(target) + ".lora_A.weight", DType::f32, {2, in}});
        entries.push_back({std::string(target) + ".lora_B.weight", DType::bf16, {out, 2}});
        fill[std::string(target) + ".lora_A.weight"] = 1.0f / 32;
        fill[std::string(target) + ".lora_B.weight"] = 1.0f / 16;
    }
    test::write_checkpoint(
        path, std::move(entries), 1603, fill,
        {{"model_version", "LTX-2.3"},
         {"lora_adapter_metadata", R"({"peft_type":"LORA","r":2,"lora_alpha":2})"}});
}

// A small shard of one-value BF16 tensors under `names`.
void write_shard(const fs::path& path, const std::vector<std::string>& names) {
    std::vector<test::Entry> entries;
    for (const std::string& name : names) {
        entries.push_back({name, DType::bf16, {1}});
    }
    test::write_checkpoint(path, std::move(entries), 7);
}

void write_index(const fs::path& folder, const std::string& weight_map) {
    std::ofstream(folder / "diffusion_pytorch_model.safetensors.index.json")
        << R"({"weight_map":{)" << weight_map << "}}";
}

}  // namespace

int main() {
    return test::run("transformer_files", [] {
        const test::TemporaryDirectory directory;
        const fs::path native_path = directory.path / "ltx.safetensors";
        const fs::path folder_path = directory.path / "transformer";
        test::write_native_and_diffusers(native_path, folder_path, kSizes, true, false, 2029, 3);
        const TransformerFiles native(native_path);
        const TransformerFiles folder(folder_path);

        // The folder opens under native names, every one of the native file's transformer
        // tensors with its shape, the tables BF16 where the native file's are F32.
        KINOMTL_EXPECT(!native.diffusers() && folder.diffusers() && folder.shards().size() == 3 &&
                           folder.location() == folder_path,
                       "the folder opens as a Diffusers folder of three shards");
        std::size_t tables = 0;
        bool shapes = true;
        for (const TensorInfo& tensor : folder.tensors()) {
            const TensorInfo* twin = native.find(tensor.name);
            shapes = shapes && twin != nullptr && twin->shape == tensor.shape &&
                     (twin->dtype == tensor.dtype ||
                      (twin->dtype == DType::f32 && tensor.dtype == DType::bf16));
            tables += twin != nullptr && twin->dtype != tensor.dtype;
            shapes = shapes && &folder.tensor(tensor.name) == &tensor;
        }
        KINOMTL_EXPECT(shapes && folder.tensors().size() + 2 == native.tensors().size() &&
                           tables == 6 * static_cast<std::size_t>(kSizes.blocks) + 2,
                       "every folder tensor has its native twin's name and shape, the tables "
                       "BF16 for F32, and only the connector's weight and bias are not there");
        const std::string block1 = std::string(test::kLtxPrefix) + "transformer_blocks.1.";
        std::set<std::size_t> block1_shards;
        for (const TensorInfo& tensor : folder.tensors()) {
            if (tensor.name.starts_with(block1)) {
                block1_shards.insert(folder.shard_of(tensor));
            }
        }
        KINOMTL_EXPECT(block1_shards.size() == 2, "block 1's tensors lie in two shards, " +
                                                      std::to_string(block1_shards.size()) +
                                                      " here");
        KINOMTL_EXPECT(folder.metadata().empty(), "the folder has no header metadata of its own");

        // The same configuration and generation.
        const TransformerConfig config = TransformerConfig::ltx(native);
        KINOMTL_EXPECT(same_config(TransformerConfig::ltx(folder), config) &&
                           config.blocks == kSizes.blocks && config.video.ff_bias,
                       "the folder gives the native file's configuration");
        KINOMTL_EXPECT(ltx2::transformer_generation(folder) == ltx2::ModelGeneration::ltx23 &&
                           ltx2::transformer_generation(native) == ltx2::ModelGeneration::ltx23,
                       "the folder is LTX-2.3's, as the native file is");
        // LTX-2.5 by its keyframe embedding, or, in a fine-tune without it, by its video
        // feed-forward without biases, native or a folder; LTX-2.3 with the biases, and a file
        // without blocks unless it holds the embedding.
        {
            const std::string p(test::kLtxPrefix);
            const std::string up = "transformer_blocks.0.ff.net.0.proj.";
            const auto native_generation = [&](const std::string& name,
                                               const std::vector<std::string>& names) {
                write_shard(directory.path / name, names);
                return ltx2::transformer_generation(TransformerFiles(directory.path / name));
            };
            const fs::path bare = directory.path / "bare25";
            fs::create_directories(bare);
            write_shard(bare / "diffusion_pytorch_model.safetensors",
                        {up + "weight", "transformer_blocks.0.audio_ff.net.0.proj.bias"});
            KINOMTL_EXPECT(
                native_generation("embedding.safetensors", {p + "keyframes_abs_pos_embedding",
                                                            p + up + "weight", p + up + "bias"}) ==
                        ltx2::ModelGeneration::ltx25 &&
                    native_generation("no_bias.safetensors", {p + up + "weight"}) ==
                        ltx2::ModelGeneration::ltx25 &&
                    ltx2::transformer_generation(TransformerFiles(bare)) ==
                        ltx2::ModelGeneration::ltx25 &&
                    native_generation("bias.safetensors", {p + up + "weight", p + up + "bias"}) ==
                        ltx2::ModelGeneration::ltx23 &&
                    native_generation("connectors.safetensors",
                                      {p + "video_embeddings_connector.learnable_registers"}) ==
                        ltx2::ModelGeneration::ltx23,
                "the generation by the keyframe embedding, else the video feed-forward's biases");
        }

        runtime::Gpu gpu;
        const kernels::ProductKernels kernels(gpu);
        test::StepInputs in(gpu, kSizes);

        // Bound before the step: the same tables and the same step.
        const TransformerWeights native_bound(gpu, kernels, native, config);
        const TransformerWeights folder_bound(gpu, kernels, folder, config);
        KINOMTL_EXPECT(folder_bound.bytes() == native_bound.bytes() &&
                           table_bits(folder_bound) == table_bits(native_bound),
                       "the folder's BF16 tables bind to the native file's F32 tables' bits");
        test::EulerStepper native_steps(gpu, kernels, native_bound, in);
        const std::vector<std::uint16_t> expected = native_steps.step(nullptr);
        test::EulerStepper folder_steps(gpu, kernels, folder_bound, in);
        KINOMTL_EXPECT(folder_steps.step(nullptr) == expected,
                       "the folder bound before the step gives the native file's step bits");

        // Through the first forward, each block read from the shards that hold it.
        TransformerWeights later(gpu, kernels, folder, config, nullptr, BlockBind::later);
        test::EulerStepper later_steps(gpu, kernels, later, in);
        {
            StreamedBind streamed(gpu, folder, later);
            KINOMTL_EXPECT(later_steps.step(&streamed) == expected && streamed.done(),
                           "the folder bound through the first forward gives the native file's "
                           "step bits");
        }
        // In every forward, into one block's storage.
        TransformerWeights streaming(gpu, kernels, folder, config, nullptr,
                                     BlockBind::every_forward);
        test::EulerStepper streaming_steps(gpu, kernels, streaming, in);
        {
            StreamedBind streamer(gpu, folder, streaming);
            KINOMTL_EXPECT(streaming_steps.step(&streamer) == expected &&
                               streaming_steps.step(&streamer) == expected,
                           "the folder streamed through every forward gives the native file's "
                           "step bits, step after step");
        }

        // An adapter fuses into the folder's tensors as into the native file's, its tables' BF16
        // bases included.
        const fs::path adapter_path = directory.path / "adapter.safetensors";
        write_adapter(adapter_path);
        const std::vector<ltx2::StageAdapter> selections = {{.path = adapter_path}};
        // The step's bits after the bind, and every table's bits once every block is bound.
        struct Adapted {
            std::vector<std::uint16_t> step;
            std::vector<std::uint32_t> tables;
        };
        const auto adapted = [&](const TransformerFiles& files, BlockBind bind) {
            const auto adapters = std::make_shared<const ltx2::AdapterWeights>(
                files, selections, ltx2::ModelGeneration::ltx23);
            TransformerWeights weights(gpu, kernels, files, config, nullptr, bind, adapters);
            test::EulerStepper steps(gpu, kernels, weights, in);
            if (bind == BlockBind::now) {
                return Adapted{steps.step(nullptr), table_bits(weights)};
            }
            StreamedBind streamed(gpu, files, weights);
            std::vector<std::uint16_t> step = steps.step(&streamed);
            return Adapted{std::move(step), table_bits(weights)};
        };
        const Adapted native_adapted = adapted(native, BlockBind::now);
        KINOMTL_EXPECT(
            native_adapted.step != expected && native_adapted.tables != table_bits(native_bound),
            "the adapter changes the native file's tables and step");
        for (const BlockBind bind : {BlockBind::now, BlockBind::later}) {
            const Adapted folder_adapted = adapted(folder, bind);
            KINOMTL_EXPECT(folder_adapted.tables == native_adapted.tables &&
                               folder_adapted.step == native_adapted.step,
                           std::string("the adapter fused into the folder, bound ") +
                               (bind == BlockBind::now ? "before the step" : "through it") +
                               ", gives the native file's adapted tables and step bits");
        }

        // One file without an index.
        const fs::path single_path = directory.path / "single";
        test::write_native_and_diffusers(directory.path / "single.safetensors", single_path, kSizes,
                                         true, false, 2029, 0);
        const TransformerFiles single(single_path);
        KINOMTL_EXPECT(single.diffusers() && single.shards().size() == 1 &&
                           single.tensors().size() == folder.tensors().size() &&
                           same_config(TransformerConfig::ltx(single), config),
                       "a folder of one diffusion_pytorch_model.safetensors opens as the sharded "
                       "one does");

        // A tensor the transformer reads and the folder lacks.
        const fs::path lacking_path = directory.path / "lacking";
        const std::string proj_out = std::string(test::kLtxPrefix) + "proj_out.weight";
        test::write_native_and_diffusers(directory.path / "lacking.safetensors", lacking_path,
                                         kSizes, true, false, 2029, 2, {proj_out});
        const TransformerFiles lacking(lacking_path);
        test::expect_refused(
            [&] { const TransformerWeights weights(gpu, kernels, lacking, config); },
            "a folder without proj_out", lacking_path.string() + ": it has no tensor " + proj_out);

        // Malformed folders, each refused naming the tensor and its file.
        const auto make = [&](const std::string& name) {
            const fs::path path = directory.path / name;
            fs::create_directories(path);
            return path;
        };
        const std::string shard1 = "diffusion_pytorch_model-00001-of-00002.safetensors";
        const std::string shard2 = "diffusion_pytorch_model-00002-of-00002.safetensors";
        const auto placed = [](const std::string& tensor, const std::string& shard) {
            return "\"" + tensor + "\":\"" + shard + "\"";
        };

        const fs::path unnamed = make("unnamed");
        write_shard(unnamed / shard1,
                    {"proj_in.weight", "transformer_blocks.0.attn1.extra.weight"});
        write_index(unnamed, placed("proj_in.weight", shard1) + "," +
                                 placed("transformer_blocks.0.attn1.extra.weight", shard1));
        test::expect_refused([&] { const TransformerFiles files(unnamed); },
                             "a tensor without a native name",
                             (unnamed / shard1).string() +
                                 ": tensor transformer_blocks.0.attn1.extra.weight has no native "
                                 "LTX transformer name");

        const fs::path twice = make("twice");
        write_shard(twice / shard1, {"proj_in.weight"});
        write_shard(twice / shard2, {"proj_in.weight", "proj_out.weight"});
        write_index(twice,
                    placed("proj_in.weight", shard1) + "," + placed("proj_out.weight", shard2));
        test::expect_refused(
            [&] { const TransformerFiles files(twice); }, "two tensors with one native name",
            (twice / shard2).string() + ": tensor proj_in.weight has the native name " +
                test::kLtxPrefix + "patchify_proj.weight, as does tensor proj_in.weight of " +
                (twice / shard1).string());

        const fs::path missing = make("missing");
        write_shard(missing / shard1, {"proj_in.weight"});
        write_index(missing,
                    placed("proj_in.weight", shard1) + "," + placed("proj_out.weight", shard2));
        test::expect_refused([&] { const TransformerFiles files(missing); }, "a missing shard",
                             "it names shard " + shard2 + ", which the folder does not hold");

        const fs::path outside = make("outside");
        write_shard(outside / shard1, {"proj_in.weight"});
        write_index(outside, placed("proj_in.weight", "../" + shard1));
        test::expect_refused([&] { const TransformerFiles files(outside); },
                             "a shard outside the folder",
                             "places tensor proj_in.weight in something other than a "
                             ".safetensors file of the folder");

        const fs::path misplaced = make("misplaced");
        write_shard(misplaced / shard1, {"proj_in.weight"});
        write_shard(misplaced / shard2, {"proj_out.weight"});
        write_index(misplaced, placed("proj_in.weight", shard1) + "," +
                                   placed("proj_out.weight", shard2) + "," +
                                   placed("proj_out.bias", shard1));
        test::expect_refused([&] { const TransformerFiles files(misplaced); },
                             "a tensor placed in a shard that does not hold it",
                             (misplaced / shard1).string() +
                                 ": the index places tensor proj_out.bias in it, and it does not "
                                 "hold it");

        const fs::path unlisted = make("unlisted");
        write_shard(unlisted / shard1, {"proj_in.weight", "proj_in.bias"});
        write_index(unlisted, placed("proj_in.weight", shard1));
        test::expect_refused([&] { const TransformerFiles files(unlisted); },
                             "a shard's tensor the index does not name",
                             (unlisted / shard1).string() +
                                 ": it holds tensor proj_in.bias, which the index does not name");

        const fs::path empty = make("empty");
        test::expect_refused([&] { const TransformerFiles files(empty); },
                             "a folder with neither an index nor the single file",
                             "and it has neither");
    });
}
