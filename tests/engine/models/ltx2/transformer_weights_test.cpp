// LTX's transformer bound from a checkpoint, on a small one written in each generation's form:
// TransformerConfig::ltx reads the widths, heads, feed-forward biases, keyframe embedding and
// block count from the file; every linear the bind makes, whichever layout it took, computes the
// checkpoint's own x W^T + b; the modulation tables keep their order and values, the norm weights
// and the keyframe embedding their values; the connectors are left alone; an FP8 checkpoint's
// F8 linears bind to their decodes; weights without the audio branch leave it unread, and weights
// without the video branch read the audio stream's own tensors alone; and a tensor of the wrong
// shape is refused by name.
#include "engine/models/ltx2/transformer_weights.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/layers/linear.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/engine/models/ltx2/ltx_checkpoint.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;
using ltx2::TransformerConfig;
using ltx2::TransformerWeights;
using runtime::DType;
using runtime::Residency;
using runtime::Signal;
using runtime::Storage;
using test::Checkpoint;
using test::Entry;
using test::numel;
using test::write_checkpoint;

constexpr test::LtxSizes kSizes{};
constexpr int kVideo = kSizes.video, kVideoHeads = kSizes.video_heads, kVideoFf = kSizes.video_ff;
constexpr int kAudio = kSizes.audio, kAudioHeads = kSizes.audio_heads, kAudioFf = kSizes.audio_ff;
constexpr int kLatent = kSizes.latent, kTimestep = kSizes.timestep, kBlocks = kSizes.blocks;
const std::string kPrefix = test::kLtxPrefix;

// The worst error an FP32 sum may make, relative to the sum of its terms' magnitudes.
constexpr double kSumTolerance = 1.0 / 65536.0;

// The tensors of a small LTX checkpoint: two blocks, the globals, and a connector tensor.
std::vector<Entry> ltx_entries(bool video_ff_bias, bool keyframes) {
    return test::ltx_entries(kSizes, video_ff_bias, keyframes);
}

// What the bind keeps: FP16 weights, norm weights and keyframes, F32 tables; biases not counted.
std::size_t expected_bytes(const Checkpoint& checkpoint) {
    std::size_t bytes = 0;
    for (const Entry& entry : checkpoint.entries) {
        if (entry.name.find("_connector.") != std::string::npos || entry.name.ends_with(".bias")) {
            continue;
        }
        bytes += static_cast<std::size_t>(numel(entry.shape)) * (entry.dtype == DType::f32 ? 4 : 2);
    }
    return bytes;
}

void check_config(const TransformerConfig& config, bool video_ff_bias, bool keyframes,
                  const std::string& what) {
    KINOMTL_EXPECT(config.blocks == kBlocks, what + ": " + std::to_string(config.blocks) +
                                                 " blocks, not " + std::to_string(kBlocks));
    KINOMTL_EXPECT(config.video.dim == kVideo && config.video.heads == kVideoHeads &&
                       config.video.head_dim == kVideo / kVideoHeads &&
                       config.video.ff_inner == kVideoFf && config.video.ff_bias == video_ff_bias,
                   what + ": the video stream's widths, heads or feed-forward bias");
    KINOMTL_EXPECT(config.audio.dim == kAudio && config.audio.heads == kAudioHeads &&
                       config.audio.head_dim == kAudio / kAudioHeads &&
                       config.audio.ff_inner == kAudioFf && config.audio.ff_bias,
                   what + ": the audio stream's widths, heads or feed-forward bias");
    KINOMTL_EXPECT(config.latent_channels == kLatent && config.timestep_features == kTimestep &&
                       config.keyframes == keyframes,
                   what + ": the latent channels, timestep features or keyframe embedding");
}

// The linear's product on 40 rows of FP16 input, against x W^T + b from the checkpoint's values,
// W rounded to FP16 as the bind keeps it: a tensor bound to the wrong linear, or a layout that
// reads the weight wrongly, is off by whole terms.
void check_product(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                   const layers::Linear& linear, const Checkpoint& checkpoint,
                   const std::string& name, bool bias) {
    constexpr std::int64_t kRows = 40;
    const std::int64_t in = linear.in_features(), out = linear.out_features();
    const std::vector<double>& w = checkpoint.values.at(name + ".weight");
    KINOMTL_EXPECT(static_cast<std::int64_t>(w.size()) == in * out,
                   name + ": the bound linear is " + std::to_string(out) + " x " +
                       std::to_string(in) + ", not the checkpoint's weight");
    if (static_cast<std::int64_t>(w.size()) != in * out) {
        return;
    }
    runtime::Buffer x_buffer = gpu.new_buffer(Signal::bytes(DType::f16, kRows, in, 0),
                                              Storage::shared, Residency::activations, "x");
    runtime::Buffer y_buffer = gpu.new_buffer(Signal::bytes(DType::f16, kRows, out, 0),
                                              Storage::shared, Residency::activations, "y");
    const Signal x = Signal::in(x_buffer, DType::f16, kRows, in, 0);
    const Signal y = Signal::in(y_buffer, DType::f16, kRows, out, 0);
    const test::Stored input =
        test::normal_values(static_cast<std::size_t>(kRows * in), 1.0f, DType::f16, 20261024);
    x.host.copy_from(std::as_bytes(std::span(input.bits)));
    for (std::int64_t i = 0; i < kRows * out; ++i) {
        y.host.store<_Float16>(static_cast<std::size_t>(i), test::fp16_nan());
    }
    runtime::CommandBuffer commands = gpu.begin("transformer weights test: " + name);
    linear.encode(kernels, commands, x, y);
    gpu.wait(gpu.commit(commands));

    const auto outputs = y.host.values<_Float16>();
    const std::vector<double>* b = bias ? &checkpoint.values.at(name + ".bias") : nullptr;
    double worst = 0.0;
    std::size_t worst_index = 0;
    for (std::int64_t u = 0; u < kRows; ++u) {
        for (std::int64_t n = 0; n < out; ++n) {
            double sum = 0.0, terms = 0.0;
            for (std::int64_t k = 0; k < in; ++k) {
                const double weight = static_cast<double>(
                    static_cast<_Float16>(w[static_cast<std::size_t>(n * in + k)]));
                const double term = input.values[static_cast<std::size_t>(u * in + k)] * weight;
                sum += term;
                terms += std::fabs(term);
            }
            const double exact = sum + (b != nullptr ? (*b)[static_cast<std::size_t>(n)] : 0.0);
            const auto index = static_cast<std::size_t>(u * out + n);
            const double bound = kSumTolerance * terms + std::fabs(exact) / 2048.0 + 1e-30;
            const double ratio = std::fabs(static_cast<double>(outputs[index]) - exact) / bound;
            if (!(ratio <= worst)) {
                worst = ratio;
                worst_index = index;
            }
        }
    }
    std::print("{}: worst error {:.3g} of the bound\n", name.c_str(), worst);
    KINOMTL_EXPECT(worst <= 1.0, name + ": output " + std::to_string(worst_index) + " is " +
                                     std::to_string(static_cast<double>(outputs[worst_index])) +
                                     ", beyond the bound by " + std::to_string(worst));
}

// FP16 values in a shared buffer equal the checkpoint's, rounded to FP16.
void check_fp16_copy(const runtime::Buffer& buffer, const std::vector<double>& values,
                     const std::string& what) {
    bool equal = buffer.size() == values.size() * 2;
    const auto copied = buffer.bytes().values<_Float16>();
    for (std::size_t i = 0; equal && i < values.size(); ++i) {
        equal = copied[i] == static_cast<_Float16>(values[i]);
    }
    KINOMTL_EXPECT(equal, what + " holds the checkpoint's values in FP16");
}

void check_tables(const ltx2::BlockTables& tables, const Checkpoint& checkpoint,
                  const std::string& block) {
    const std::array<const char*, 6> names = {"scale_shift_table",
                                              "prompt_scale_shift_table",
                                              "audio_scale_shift_table",
                                              "audio_prompt_scale_shift_table",
                                              "scale_shift_table_a2v_ca_audio",
                                              "scale_shift_table_a2v_ca_video"};
    const std::array<std::int64_t, 6> rows = {9, 2, 9, 2, 5, 5};
    const std::array<std::int64_t, 6> widths = {kVideo, kVideo, kAudio, kAudio, kAudio, kVideo};
    std::int64_t offset = 0;
    const auto values = tables.values.bytes().values<float>();
    for (int t = 0; t < ltx2::BlockTables::kCount; ++t) {
        const std::string what = block + names[t];
        KINOMTL_EXPECT(std::span(tables.offsets)[t] == offset &&
                           std::span(tables.rows)[t] == rows[t] &&
                           std::span(tables.widths)[t] == widths[t],
                       what + " is not where the tables' order puts it");
        const std::vector<double>& expected = checkpoint.values.at(what);
        bool equal = true;
        for (std::size_t i = 0; equal && i < expected.size(); ++i) {
            equal = static_cast<double>(
                        values[std::span(tables.offsets)[t] + static_cast<std::int64_t>(i)]) ==
                    expected[i];
        }
        KINOMTL_EXPECT(equal, what + " holds the checkpoint's F32 values");
        offset += rows[t] * widths[t];
    }
}

// The LTX-2.5 form: keyframes and no video feed-forward biases.
void check_ltx25(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                 const fs::path& directory) {
    const fs::path path = directory / "ltx25_small.safetensors";
    const Checkpoint checkpoint = write_checkpoint(path, ltx_entries(false, true), 25);
    const runtime::SafetensorsFile file(path);
    const TransformerConfig config = TransformerConfig::ltx(file);
    check_config(config, false, true, "LTX-2.5 form");
    const TransformerWeights weights(gpu, kernels, file, config);
    KINOMTL_EXPECT(weights.bytes() == expected_bytes(checkpoint),
                   "the bind keeps " + std::to_string(weights.bytes()) + " bytes, not " +
                       std::to_string(expected_bytes(checkpoint)));
    const std::string b1 = kPrefix + "transformer_blocks.1.";
    const auto& block = weights.block(1);
    check_product(gpu, kernels, block.attn1->to_q, checkpoint, b1 + "attn1.to_q", true);
    check_product(gpu, kernels, block.attn2->to_v, checkpoint, b1 + "attn2.to_v", true);
    check_product(gpu, kernels, block.audio_attn2->to_out, checkpoint, b1 + "audio_attn2.to_out.0",
                  true);
    check_product(gpu, kernels, block.audio_to_video->to_q, checkpoint,
                  b1 + "audio_to_video_attn.to_q", true);
    check_product(gpu, kernels, block.video_to_audio->to_k, checkpoint,
                  b1 + "video_to_audio_attn.to_k", true);
    check_product(gpu, kernels, block.video_to_audio->to_gate_logits, checkpoint,
                  b1 + "video_to_audio_attn.to_gate_logits", true);
    check_product(gpu, kernels, block.ff->up, checkpoint, b1 + "ff.net.0.proj", false);
    check_product(gpu, kernels, block.ff->down, checkpoint, b1 + "ff.net.2", false);
    check_product(gpu, kernels, block.audio_ff->down, checkpoint, b1 + "audio_ff.net.2", true);
    check_product(gpu, kernels, weights.global().adaln->linear, checkpoint,
                  kPrefix + "adaln_single.linear", true);
    check_product(gpu, kernels, weights.global().av_v2a_gate->linear_1, checkpoint,
                  kPrefix + "av_ca_v2a_gate_adaln_single.emb.timestep_embedder.linear_1", true);
    check_product(gpu, kernels, *weights.global().audio_proj_out, checkpoint,
                  kPrefix + "audio_proj_out", true);
    check_tables(block.tables, checkpoint, b1);
    check_fp16_copy(block.attn1->q_norm, checkpoint.values.at(b1 + "attn1.q_norm.weight"),
                    b1 + "attn1.q_norm");
    check_fp16_copy(block.video_to_audio->k_norm,
                    checkpoint.values.at(b1 + "video_to_audio_attn.k_norm.weight"),
                    b1 + "video_to_audio_attn.k_norm");
    check_fp16_copy(weights.global().keyframes,
                    checkpoint.values.at(kPrefix + "keyframes_abs_pos_embedding"),
                    "the keyframe embedding");
}

// The LTX-2.3 form: video feed-forward biases and no keyframes.
void check_ltx23(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                 const fs::path& directory) {
    const fs::path path = directory / "ltx23_small.safetensors";
    const Checkpoint checkpoint = write_checkpoint(path, ltx_entries(true, false), 23);
    const runtime::SafetensorsFile file(path);
    const TransformerConfig config = TransformerConfig::ltx(file);
    check_config(config, true, false, "LTX-2.3 form");
    const TransformerWeights weights(gpu, kernels, file, config);
    KINOMTL_EXPECT(weights.bytes() == expected_bytes(checkpoint),
                   "the LTX-2.3 bind keeps " + std::to_string(weights.bytes()) + " bytes, not " +
                       std::to_string(expected_bytes(checkpoint)));
    KINOMTL_EXPECT(!weights.global().keyframes.valid(), "LTX-2.3 has no keyframe embedding");
    const std::string b0 = kPrefix + "transformer_blocks.0.";
    check_product(gpu, kernels, weights.block(0).ff->up, checkpoint, b0 + "ff.net.0.proj", true);
    check_product(gpu, kernels, weights.block(0).ff->down, checkpoint, b0 + "ff.net.2", true);
}

// The LTX-2.3 form with block 1's linear weights in F8, as an FP8 checkpoint stores them beside a
// BF16 block, its feed-forward's down projection in E5M2: each binds to its decodes times its
// scale, rounded once to F16, and computes x W^T + b with them; the BF16 block binds as before.
void check_ltx23_f8(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                    const fs::path& directory) {
    const fs::path path = directory / "ltx23_f8.safetensors";
    const Checkpoint checkpoint = write_checkpoint(
        path, test::with_f8_blocks(ltx_entries(true, false), {1}, "ff.net.2.weight"), 2311);
    const runtime::SafetensorsFile file(path);
    const TransformerConfig config = TransformerConfig::ltx(file);
    check_config(config, true, false, "LTX-2.3 form in F8");
    const TransformerWeights weights(gpu, kernels, file, config);
    KINOMTL_EXPECT(weights.bytes() == expected_bytes(checkpoint),
                   "the F8 bind keeps " + std::to_string(weights.bytes()) + " bytes, not " +
                       std::to_string(expected_bytes(checkpoint)));
    const std::string b0 = kPrefix + "transformer_blocks.0.";
    const std::string b1 = kPrefix + "transformer_blocks.1.";
    check_product(gpu, kernels, weights.block(1).attn1->to_q, checkpoint, b1 + "attn1.to_q", true);
    check_product(gpu, kernels, weights.block(1).audio_to_video->to_k, checkpoint,
                  b1 + "audio_to_video_attn.to_k", true);
    check_product(gpu, kernels, weights.block(1).ff->up, checkpoint, b1 + "ff.net.0.proj", true);
    check_product(gpu, kernels, weights.block(1).ff->down, checkpoint, b1 + "ff.net.2", true);
    check_product(gpu, kernels, weights.block(0).ff->up, checkpoint, b0 + "ff.net.0.proj", true);
}

// Weights without the audio branch (AudioWeights::skip), on the LTX-2.5 form: the audio branch is
// the audio stream's sub-layers and tables, the A/V attentions, tables and AdaLN paths, and the
// audio patchify and output head with its table, the audio text connector not among it. The
// weights keep the checkpoint's bytes but those, hold no part of it, and bind the video's linears
// and tables as weights with it do. A misshapen tensor of the branch goes unread without it and is
// refused with it.
void check_without_audio(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                         const fs::path& directory) {
    const fs::path path = directory / "ltx25_without_audio.safetensors";
    const Checkpoint checkpoint = write_checkpoint(path, ltx_entries(false, true), 26);
    const runtime::SafetensorsFile file(path);
    const TransformerConfig config = TransformerConfig::ltx(file);
    const std::string b1 = kPrefix + "transformer_blocks.1.";
    for (const auto& [name, audio] : std::initializer_list<std::pair<std::string, bool>>{
             {b1 + "audio_attn1.to_q.weight", true},
             {b1 + "audio_ff.net.2.weight", true},
             {b1 + "audio_to_video_attn.to_k.weight", true},
             {b1 + "video_to_audio_attn.q_norm.weight", true},
             {b1 + "audio_scale_shift_table", true},
             {b1 + "audio_prompt_scale_shift_table", true},
             {b1 + "scale_shift_table_a2v_ca_audio", true},
             {b1 + "scale_shift_table_a2v_ca_video", true},
             {kPrefix + "audio_patchify_proj.weight", true},
             {kPrefix + "audio_adaln_single.linear.weight", true},
             {kPrefix + "av_ca_video_scale_shift_adaln_single.linear.weight", true},
             {kPrefix + "audio_proj_out.weight", true},
             {kPrefix + "audio_scale_shift_table", true},
             {b1 + "attn1.to_q.weight", false},
             {b1 + "ff.net.0.proj.weight", false},
             {b1 + "scale_shift_table", false},
             {b1 + "prompt_scale_shift_table", false},
             {kPrefix + "patchify_proj.weight", false},
             {kPrefix + "scale_shift_table", false},
             {kPrefix + "keyframes_abs_pos_embedding", false},
             {kPrefix + "audio_embeddings_connector.linear.weight", false},
             {"audio_patchify_proj.weight", false}}) {
        KINOMTL_EXPECT(ltx2::audio_branch(config, name) == audio,
                       name + (audio ? " is" : " is not") + " the audio branch's");
    }

    const TransformerWeights weights(gpu, kernels, file, config, nullptr, ltx2::BlockBind::now, {},
                                     ltx2::AudioWeights::skip);
    std::size_t video_bytes = 0;
    for (const Entry& entry : checkpoint.entries) {
        if (entry.name.find("_connector.") != std::string::npos || entry.name.ends_with(".bias") ||
            ltx2::audio_branch(config, entry.name)) {
            continue;
        }
        video_bytes +=
            static_cast<std::size_t>(numel(entry.shape)) * (entry.dtype == DType::f32 ? 4 : 2);
    }
    KINOMTL_EXPECT(!weights.has_audio() && weights.bytes() == video_bytes,
                   "the bind without audio keeps " + std::to_string(weights.bytes()) +
                       " bytes, not the video's " + std::to_string(video_bytes));
    const auto& block = weights.block(1);
    const auto& global = weights.global();
    KINOMTL_EXPECT(!block.audio_attn1 && !block.audio_attn2 && !block.audio_to_video &&
                       !block.video_to_audio && !block.audio_ff && !global.audio_patchify_proj &&
                       !global.audio_proj_out && !global.audio_adaln &&
                       !global.audio_prompt_adaln && !global.av_video_scale_shift &&
                       !global.av_a2v_gate && !global.av_audio_scale_shift && !global.av_v2a_gate &&
                       !global.audio_output_table.valid(),
                   "no part of the audio branch is bound");
    check_product(gpu, kernels, block.attn1->to_q, checkpoint, b1 + "attn1.to_q", true);
    check_product(gpu, kernels, block.attn2->to_out, checkpoint, b1 + "attn2.to_out.0", true);
    check_product(gpu, kernels, block.ff->down, checkpoint, b1 + "ff.net.2", false);
    check_product(gpu, kernels, global.prompt_adaln->linear, checkpoint,
                  kPrefix + "prompt_adaln_single.linear", true);
    check_product(gpu, kernels, *global.proj_out, checkpoint, kPrefix + "proj_out", true);
    const ltx2::BlockTables& tables = block.tables;
    const auto values = tables.values.bytes().values<float>();
    bool video_tables = tables.values.size() == static_cast<std::size_t>(11 * kVideo) * 4;
    for (const auto& [table, name, rows, offset] :
         {std::tuple{ltx2::BlockTables::kVideo, "scale_shift_table", 9, 0},
          std::tuple{ltx2::BlockTables::kVideoPrompt, "prompt_scale_shift_table", 2, 9 * kVideo}}) {
        const std::vector<double>& expected = checkpoint.values.at(b1 + name);
        video_tables = video_tables && std::span(tables.rows)[table] == rows &&
                       std::span(tables.offsets)[table] == offset &&
                       expected.size() == static_cast<std::size_t>(rows * kVideo);
        for (std::size_t i = 0; video_tables && i < expected.size(); ++i) {
            video_tables =
                static_cast<double>(values[offset + static_cast<std::int64_t>(i)]) == expected[i];
        }
    }
    for (const int table : {ltx2::BlockTables::kAudio, ltx2::BlockTables::kAudioPrompt,
                            ltx2::BlockTables::kAvAudio, ltx2::BlockTables::kAvVideo}) {
        video_tables = video_tables && std::span(tables.rows)[table] == 0;
    }
    KINOMTL_EXPECT(video_tables,
                   "the video's two tables at their places with the checkpoint's values, and "
                   "the audio branch's four without rows or room");

    // A misshapen audio tensor: unread without the audio branch, refused with it.
    std::vector<Entry> entries = ltx_entries(false, true);
    const std::string bad = b1 + "audio_attn2.to_v.weight";
    for (Entry& entry : entries) {
        if (entry.name == bad) {
            entry.shape = {kAudio, kAudio + 16};
        }
    }
    const fs::path misshapen = directory / "misshapen_audio.safetensors";
    write_checkpoint(misshapen, entries, 8);
    const runtime::SafetensorsFile bad_file(misshapen);
    const auto bind = [&](ltx2::AudioWeights audio) {
        try {
            const TransformerWeights bound(gpu, kernels, bad_file, TransformerConfig::ltx(bad_file),
                                           nullptr, ltx2::BlockBind::now, {}, audio);
        } catch (const Error& error) {
            return std::string(error.what());
        }
        return std::string();
    };
    KINOMTL_EXPECT(bind(ltx2::AudioWeights::skip).empty(),
                   "a misshapen audio tensor goes unread without the audio branch");
    KINOMTL_EXPECT(bind(ltx2::AudioWeights::bind).find(bad) != std::string::npos,
                   "a misshapen audio tensor is refused by name with the audio branch");
}

// What a stage holds after reading the transformer tensors `select` accepts, part by part as the
// bind reads them, the globals and then each block: their runs, each on whole pages.
std::size_t staged_parts(runtime::Gpu& gpu, const runtime::SafetensorsFile& file,
                         const TransformerConfig& config,
                         const std::function<bool(std::string_view)>& select) {
    const std::string blocks = kPrefix + "transformer_blocks.";
    std::size_t total = 0;
    for (int part = -1; part < config.blocks; ++part) {
        runtime::FileStage stage(gpu, file, Residency::activations);
        const std::string prefix = part < 0 ? kPrefix : config.block_prefix(part);
        stage.read([&](const runtime::TensorInfo& t) {
            const std::string_view name = t.name;
            return name.starts_with(prefix) && (part >= 0 || !name.starts_with(blocks)) &&
                   name.find("_connector.") == std::string_view::npos && select(name);
        });
        total += stage.staged_bytes();
    }
    return total;
}

// Weights without the video branch (VideoWeights::skip), as text to audio binds them, on the
// LTX-2.5 form: the video branch is every transformer tensor but the audio stream's own
// sub-layers, tables, patchify, AdaLN paths and output head with its table, the A/V attentions,
// tables and paths among it and the text connectors not. Such weights read exactly the audio's
// own tensors: their reads pass those and no other, and the bind stages the bytes a stage of them
// alone holds, where the whole transformer's bind stages more. They keep those tensors' bytes,
// hold no part of the video branch, and bind the audio's linears, norms and tables as weights
// with the branch do. A misshapen tensor of the video branch, an A/V attention's among them, goes
// unread without it and is refused with it; weights without either branch are refused.
void check_without_video(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                         const fs::path& directory) {
    const fs::path path = directory / "ltx25_without_video.safetensors";
    const Checkpoint checkpoint = write_checkpoint(path, ltx_entries(false, true), 27);
    const runtime::SafetensorsFile file(path);
    const TransformerConfig config = TransformerConfig::ltx(file);
    const std::string b1 = kPrefix + "transformer_blocks.1.";
    for (const auto& [name, video] : std::initializer_list<std::pair<std::string, bool>>{
             {b1 + "attn1.to_q.weight", true},
             {b1 + "attn2.k_norm.weight", true},
             {b1 + "ff.net.2.weight", true},
             {b1 + "scale_shift_table", true},
             {b1 + "prompt_scale_shift_table", true},
             {b1 + "audio_to_video_attn.to_k.weight", true},
             {b1 + "video_to_audio_attn.q_norm.weight", true},
             {b1 + "scale_shift_table_a2v_ca_audio", true},
             {b1 + "scale_shift_table_a2v_ca_video", true},
             {kPrefix + "patchify_proj.weight", true},
             {kPrefix + "adaln_single.linear.weight", true},
             {kPrefix + "prompt_adaln_single.linear.weight", true},
             {kPrefix + "av_ca_v2a_gate_adaln_single.linear.weight", true},
             {kPrefix + "proj_out.bias", true},
             {kPrefix + "scale_shift_table", true},
             {kPrefix + "keyframes_abs_pos_embedding", true},
             {b1 + "audio_attn1.to_q.weight", false},
             {b1 + "audio_attn2.to_out.0.bias", false},
             {b1 + "audio_ff.net.0.proj.weight", false},
             {b1 + "audio_scale_shift_table", false},
             {b1 + "audio_prompt_scale_shift_table", false},
             {kPrefix + "audio_patchify_proj.weight", false},
             {kPrefix + "audio_adaln_single.emb.timestep_embedder.linear_1.weight", false},
             {kPrefix + "audio_prompt_adaln_single.linear.weight", false},
             {kPrefix + "audio_proj_out.weight", false},
             {kPrefix + "audio_scale_shift_table", false},
             {kPrefix + "video_embeddings_connector.proj.weight", false},
             {kPrefix + "audio_embeddings_connector.linear.weight", false},
             {"patchify_proj.weight", false}}) {
        KINOMTL_EXPECT(ltx2::video_branch(config, name) == video,
                       name + (video ? " is" : " is not") + " the video branch's");
    }

    ltx2::BindReport joint;
    {
        const TransformerWeights whole(gpu, kernels, file, config, &joint);
    }
    ltx2::BindReport report;
    const TransformerWeights weights(gpu, kernels, file, config, &report, ltx2::BlockBind::now, {},
                                     ltx2::AudioWeights::bind, ltx2::VideoWeights::skip);
    bool reads_own = true;
    std::size_t own_bytes = 0;
    for (const Entry& entry : checkpoint.entries) {
        const bool own = !ltx2::video_branch(config, entry.name);
        reads_own = reads_own && weights.reads(entry.name) == own;
        if (own && entry.name.find("_connector.") == std::string::npos &&
            !entry.name.ends_with(".bias")) {
            own_bytes +=
                static_cast<std::size_t>(numel(entry.shape)) * (entry.dtype == DType::f32 ? 4 : 2);
        }
    }
    KINOMTL_EXPECT(reads_own, "the binds read the audio stream's own tensors and no other");
    const std::size_t own_staged = staged_parts(gpu, file, config, [&](std::string_view name) {
        return !ltx2::video_branch(config, name);
    });
    const std::size_t all_staged =
        staged_parts(gpu, file, config, [](std::string_view) { return true; });
    KINOMTL_EXPECT(report.read_bytes == own_staged && joint.read_bytes == all_staged &&
                       own_staged < all_staged,
                   "the bind without the video branch staged " + std::to_string(report.read_bytes) +
                       " bytes, not the audio's own " + std::to_string(own_staged) +
                       "; the whole bind " + std::to_string(joint.read_bytes) + " of " +
                       std::to_string(all_staged));
    KINOMTL_EXPECT(!weights.has_video() && weights.has_audio() && weights.bytes() == own_bytes &&
                       report.weight_bytes == own_bytes,
                   "the bind without video keeps " + std::to_string(weights.bytes()) +
                       " bytes, not the audio's own " + std::to_string(own_bytes));
    const auto& block = weights.block(1);
    const auto& global = weights.global();
    KINOMTL_EXPECT(!block.attn1 && !block.attn2 && !block.ff && !block.audio_to_video &&
                       !block.video_to_audio && !global.patchify_proj && !global.proj_out &&
                       !global.adaln && !global.prompt_adaln && !global.av_video_scale_shift &&
                       !global.av_a2v_gate && !global.av_audio_scale_shift && !global.av_v2a_gate &&
                       !global.output_table.valid() && !global.keyframes.valid(),
                   "no part of the video branch is bound");
    check_product(gpu, kernels, block.audio_attn1->to_q, checkpoint, b1 + "audio_attn1.to_q", true);
    check_product(gpu, kernels, block.audio_attn2->to_gate_logits, checkpoint,
                  b1 + "audio_attn2.to_gate_logits", true);
    check_product(gpu, kernels, block.audio_ff->down, checkpoint, b1 + "audio_ff.net.2", true);
    check_product(gpu, kernels, global.audio_adaln->linear, checkpoint,
                  kPrefix + "audio_adaln_single.linear", true);
    check_product(gpu, kernels, global.audio_prompt_adaln->linear_1, checkpoint,
                  kPrefix + "audio_prompt_adaln_single.emb.timestep_embedder.linear_1", true);
    check_product(gpu, kernels, *global.audio_patchify_proj, checkpoint,
                  kPrefix + "audio_patchify_proj", true);
    check_product(gpu, kernels, *global.audio_proj_out, checkpoint, kPrefix + "audio_proj_out",
                  true);
    check_fp16_copy(block.audio_attn2->k_norm,
                    checkpoint.values.at(b1 + "audio_attn2.k_norm.weight"),
                    b1 + "audio_attn2.k_norm");
    const ltx2::BlockTables& tables = block.tables;
    const auto values = tables.values.bytes().values<float>();
    bool audio_tables = tables.values.size() == static_cast<std::size_t>(11 * kAudio) * 4;
    for (const auto& [table, name, rows, offset] :
         {std::tuple{ltx2::BlockTables::kAudio, "audio_scale_shift_table", 9, 0},
          std::tuple{ltx2::BlockTables::kAudioPrompt, "audio_prompt_scale_shift_table", 2,
                     9 * kAudio}}) {
        const std::vector<double>& expected = checkpoint.values.at(b1 + name);
        audio_tables = audio_tables && std::span(tables.rows)[table] == rows &&
                       std::span(tables.offsets)[table] == offset &&
                       expected.size() == static_cast<std::size_t>(rows * kAudio);
        for (std::size_t i = 0; audio_tables && i < expected.size(); ++i) {
            audio_tables =
                static_cast<double>(values[offset + static_cast<std::int64_t>(i)]) == expected[i];
        }
    }
    for (const int table : {ltx2::BlockTables::kVideo, ltx2::BlockTables::kVideoPrompt,
                            ltx2::BlockTables::kAvAudio, ltx2::BlockTables::kAvVideo}) {
        audio_tables = audio_tables && std::span(tables.rows)[table] == 0;
    }
    KINOMTL_EXPECT(audio_tables,
                   "the audio's two tables at their places with the checkpoint's values, and the "
                   "video's and the A/V tables without rows or room");
    const std::vector<double>& output_table =
        checkpoint.values.at(kPrefix + "audio_scale_shift_table");
    bool output_equal = global.audio_output_table.size() == output_table.size() * 4;
    for (std::size_t i = 0; output_equal && i < output_table.size(); ++i) {
        output_equal = static_cast<double>(global.audio_output_table.bytes().load<float>(i)) ==
                       output_table[i];
    }
    KINOMTL_EXPECT(output_equal, "the audio output table holds the checkpoint's F32 values");

    // Misshapen tensors of the video branch, the video's own and an A/V attention's: unread without
    // the branch, each refused by name with it.
    for (const std::string& bad :
         {b1 + "attn2.to_v.weight", b1 + "video_to_audio_attn.to_k.weight"}) {
        std::vector<Entry> entries = ltx_entries(false, true);
        for (Entry& entry : entries) {
            if (entry.name == bad) {
                entry.shape.back() += 16;
            }
        }
        const fs::path misshapen = directory / "misshapen_video.safetensors";
        fs::remove(misshapen);
        write_checkpoint(misshapen, entries, 9);
        const runtime::SafetensorsFile bad_file(misshapen);
        const auto bind = [&](ltx2::VideoWeights video) {
            try {
                const TransformerWeights bound(
                    gpu, kernels, bad_file, TransformerConfig::ltx(bad_file), nullptr,
                    ltx2::BlockBind::now, {}, ltx2::AudioWeights::bind, video);
            } catch (const Error& error) {
                return std::string(error.what());
            }
            return std::string();
        };
        KINOMTL_EXPECT(bind(ltx2::VideoWeights::skip).empty(),
                       bad + ", misshapen, goes unread without the video branch");
        KINOMTL_EXPECT(bind(ltx2::VideoWeights::bind).find(bad) != std::string::npos,
                       bad + ", misshapen, is refused by name with the video branch");
    }
    std::string neither;
    try {
        const TransformerWeights none(gpu, kernels, file, config, nullptr, ltx2::BlockBind::now, {},
                                      ltx2::AudioWeights::skip, ltx2::VideoWeights::skip);
    } catch (const Error& error) {
        neither = error.what();
    }
    KINOMTL_EXPECT(neither.find("the video branch, the audio branch or both") != std::string::npos,
                   "weights without either branch are refused: \"" + neither + "\"");
}

// A misshapen tensor in the second block is refused, naming it.
void check_refusal(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                   const fs::path& directory) {
    std::vector<Entry> entries = ltx_entries(false, true);
    const std::string bad = kPrefix + "transformer_blocks.1.attn2.to_v.weight";
    for (Entry& entry : entries) {
        if (entry.name == bad) {
            entry.shape = {kVideo, kVideo + 16};
        }
    }
    const fs::path path = directory / "misshapen.safetensors";
    write_checkpoint(path, entries, 7);
    const runtime::SafetensorsFile file(path);
    std::string message;
    try {
        const TransformerWeights weights(gpu, kernels, file, TransformerConfig::ltx(file));
    } catch (const Error& error) {
        message = error.what();
    }
    std::print("misshapen tensor: {}\n", message.c_str());
    KINOMTL_EXPECT(message.find(bad) != std::string::npos,
                   "a misshapen tensor was not refused by name: \"" + message + "\"");
}

}  // namespace

int main() {
    return kinomtl::test::run("transformer_weights", [] {
        const test::TemporaryDirectory directory;
        runtime::Gpu gpu;
        const kernels::ProductKernels kernels(gpu);
        check_ltx25(gpu, kernels, directory.path);
        check_ltx23(gpu, kernels, directory.path);
        check_ltx23_f8(gpu, kernels, directory.path);
        check_without_audio(gpu, kernels, directory.path);
        check_without_video(gpu, kernels, directory.path);
        check_refusal(gpu, kernels, directory.path);
    });
}
