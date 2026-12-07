// The transformer run that `kinomtl-dev transformer` makes, on a small checkpoint: a block run from
// its saved input, the forward from the latents, with its hidden states after the last block, and
// the output heads alone on given hidden states write, under their names, exactly the bits the
// transformer gives those inputs; context rows the mask leaves out, filled with values far larger
// than the rest, change no output bit against a run on the valid rows alone without a mask; and
// blocks that do not increase are refused before anything is written; a forward run again in
// timed rounds gives the first forward's bits, and its profile counts every attention of every
// block; a forward whose blocks bind as it runs them (--streamed-bind) gives the bits of one
// after a bind, as do its later rounds, and refuses listed blocks; the forward's hidden states
// after each block (--chain-states) are the transformer's; the hidden states are F32 by default,
// read from F32 inputs FP16 cannot hold as they are, and F16 on request (--hidden-states f16),
// each the bits of the transformer over the same hidden states; a Diffusers transformer folder
// runs as the same transformer written as a native file does, to the bit; a step saved without
// audio runs the video alone in every mode and way of binding, with an adapter on video and audio
// weights and without, writing only the video's tensors, the bits of the transformer bound
// without the audio branch, which is what it binds, and a step with only part of the audio's
// tensors is refused before anything is written, naming one; and a forward whose output is not
// finite fails, naming it, and leaves no output.
#include "dev/transformer_run.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/models/ltx2/adapter_weights.hpp"
#include "engine/models/ltx2/transformer.hpp"
#include "engine/models/ltx2/transformer_weights.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "tests/engine/models/ltx2/ltx_checkpoint.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using runtime::DType;
namespace fs = std::filesystem;

constexpr test::LtxSizes kSizes{256, 2, 1024, 128, 2, 512, 32, 256, 2};
constexpr std::int64_t kVideoTokens = 12, kAudioTokens = 5, kContext = 9, kMasked = 3;

using test::as_bytes;

struct Inputs {
    std::vector<float> video_positions, audio_positions, video_sigma, audio_sigma;
    std::vector<_Float16> video_context, audio_context, video_latent, audio_latent;
    std::vector<_Float16> block_video, block_audio, head_video, head_audio;
};

Inputs make_inputs() {
    Inputs in;
    for (int axis = 0; axis < 3; ++axis) {
        for (std::int64_t t = 0; t < kVideoTokens; ++t) {
            const float start =
                axis == 0 ? static_cast<float>(t / 6) * 0.3f : static_cast<float>((t % 6) * 32);
            in.video_positions.push_back(start);
            in.video_positions.push_back(start + (axis == 0 ? 0.3f : 32.0f));
        }
    }
    for (std::int64_t t = 0; t < kAudioTokens; ++t) {
        in.audio_positions.push_back(static_cast<float>(t) * 0.04f);
        in.audio_positions.push_back(static_cast<float>(t + 1) * 0.04f);
    }
    in.video_sigma = {0.6f};
    in.audio_sigma = {0.45f};
    in.video_context =
        test::normal_f16(static_cast<std::size_t>(kContext * kSizes.video), 0.0f, 1.0f, 91);
    in.audio_context =
        test::normal_f16(static_cast<std::size_t>(kContext * kSizes.audio), 0.0f, 1.0f, 92);
    in.video_latent =
        test::normal_f16(static_cast<std::size_t>(kVideoTokens * kSizes.latent), 0.0f, 1.0f, 93);
    in.audio_latent =
        test::normal_f16(static_cast<std::size_t>(kAudioTokens * kSizes.latent), 0.0f, 1.0f, 94);
    in.block_video =
        test::normal_f16(static_cast<std::size_t>(kVideoTokens * kSizes.video), 0.0f, 1.0f, 95);
    in.block_audio =
        test::normal_f16(static_cast<std::size_t>(kAudioTokens * kSizes.audio), 0.0f, 1.0f, 96);
    in.head_video =
        test::normal_f16(static_cast<std::size_t>(kVideoTokens * kSizes.video), 2.0f, 1.0f, 97);
    in.head_audio =
        test::normal_f16(static_cast<std::size_t>(kAudioTokens * kSizes.audio), -1.0f, 1.0f, 98);
    return in;
}

// The hidden states block 1 and the heads alone start from.
struct HiddenInputs {
    std::vector<float> block_video, block_audio, head_video, head_audio;
};

// The step's input file. With `masked`, the contexts gain kMasked rows of large values, the
// first, fifth and last, which a mask leaves out; with `f32`, block 1's and the heads' inputs are
// those F32 values; without `audio`, it holds none of the audio's tensors, as a step saved without
// audio.
void write_input(const fs::path& path, const Inputs& in, bool masked,
                 const HiddenInputs* f32 = nullptr, bool audio = true) {
    const auto spread = [&](const std::vector<_Float16>& rows, std::int64_t width) {
        if (!masked) {
            return rows;
        }
        std::vector<_Float16> out;
        std::size_t next = 0;
        for (std::int64_t r = 0; r < kContext + kMasked; ++r) {
            const bool hidden = r == 0 || r == 4 || r == kContext + kMasked - 1;
            for (std::int64_t n = 0; n < width; ++n) {
                out.push_back(hidden ? static_cast<_Float16>(300.0f) : rows[next++]);
            }
        }
        return out;
    };
    const std::vector<_Float16> video_context = spread(in.video_context, kSizes.video);
    const std::vector<_Float16> audio_context = spread(in.audio_context, kSizes.audio);
    const std::int64_t rows = masked ? kContext + kMasked : kContext;
    std::vector<std::int32_t> mask(static_cast<std::size_t>(rows), 1);
    mask[0] = mask[4] = mask[static_cast<std::size_t>(rows - 1)] = 0;
    std::vector<runtime::TensorData> tensors = {
        {"video_positions", DType::f32, {3, kVideoTokens, 2}, as_bytes(in.video_positions)},
        {"audio_positions", DType::f32, {1, kAudioTokens, 2}, as_bytes(in.audio_positions)},
        {"video_context", DType::f16, {rows, kSizes.video}, as_bytes(video_context)},
        {"audio_context", DType::f16, {rows, kSizes.audio}, as_bytes(audio_context)},
        {"video_sigma", DType::f32, {}, as_bytes(in.video_sigma)},
        {"audio_sigma", DType::f32, {}, as_bytes(in.audio_sigma)},
        {"video_latent", DType::f16, {kVideoTokens, kSizes.latent}, as_bytes(in.video_latent)},
        {"audio_latent", DType::f16, {kAudioTokens, kSizes.latent}, as_bytes(in.audio_latent)},
    };
    if (f32 != nullptr) {
        tensors.insert(
            tensors.end(),
            {{"block_01_video",
              DType::f32,
              {kVideoTokens, kSizes.video},
              as_bytes(f32->block_video)},
             {"block_01_audio",
              DType::f32,
              {kAudioTokens, kSizes.audio},
              as_bytes(f32->block_audio)},
             {"head_video", DType::f32, {kVideoTokens, kSizes.video}, as_bytes(f32->head_video)},
             {"head_audio", DType::f32, {kAudioTokens, kSizes.audio}, as_bytes(f32->head_audio)}});
    } else {
        tensors.insert(
            tensors.end(),
            {{"block_01_video", DType::f16, {kVideoTokens, kSizes.video}, as_bytes(in.block_video)},
             {"block_01_audio", DType::f16, {kAudioTokens, kSizes.audio}, as_bytes(in.block_audio)},
             {"head_video", DType::f16, {kVideoTokens, kSizes.video}, as_bytes(in.head_video)},
             {"head_audio", DType::f16, {kAudioTokens, kSizes.audio}, as_bytes(in.head_audio)}});
    }
    if (masked) {
        tensors.push_back({"context_mask", DType::i32, {rows}, as_bytes(mask)});
    }
    if (!audio) {
        std::erase_if(tensors, [](const runtime::TensorData& tensor) {
            return tensor.name.starts_with("audio_") || tensor.name.ends_with("_audio");
        });
    }
    runtime::write_safetensors(path, nullptr, tensors);
}

// What a run with the forward and the heads writes, each tensor's name and shape, in order.
const std::vector<std::pair<std::string, std::vector<std::int64_t>>>& outputs() {
    static const std::vector<std::pair<std::string, std::vector<std::int64_t>>> list = {
        {"block_01_video", {kVideoTokens, kSizes.video}},
        {"block_01_audio", {kAudioTokens, kSizes.audio}},
        {"chain_video", {kVideoTokens, kSizes.video}},
        {"chain_audio", {kAudioTokens, kSizes.audio}},
        {"forward_video", {kVideoTokens, kSizes.latent}},
        {"forward_audio", {kAudioTokens, kSizes.latent}},
        {"head_video", {kVideoTokens, kSizes.latent}},
        {"head_audio", {kAudioTokens, kSizes.latent}}};
    return list;
}

// The bytes of tensor `name` of `file`, which must be `dtype` of `shape`.
std::vector<std::byte> raw(const runtime::SafetensorsFile& file, const std::string& name,
                           DType dtype, const std::vector<std::int64_t>& shape) {
    const runtime::TensorInfo* info = file.find(name);
    KINOMTL_EXPECT(info != nullptr && info->dtype == dtype && info->shape == shape,
                   "the output has no " + std::string(runtime::dtype_name(dtype)) + " " + name +
                       " of the expected shape");
    if (info == nullptr) {
        return {};
    }
    const std::span<const std::byte> data = file.bytes(*info);
    return {data.begin(), data.end()};
}

// An output's type: the heads' outputs F16, the hidden states the run's `hidden`.
DType output_dtype(const std::string& name, DType hidden) {
    return name.starts_with("forward") || name.starts_with("head") ? DType::f16 : hidden;
}

// The values of `dtype` that differ between `a` and `b`, a missing one counted as differing.
std::size_t differing_values(const std::vector<std::byte>& a, const std::vector<std::byte>& b,
                             DType dtype) {
    const std::size_t size = runtime::dtype_size(dtype);
    const std::size_t count = std::max(a.size(), b.size()) / size;
    std::size_t differing = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t at = i * size;
        differing +=
            at + size > a.size() || at + size > b.size() ||
            !std::ranges::equal(std::span(a).subspan(at, size), std::span(b).subspan(at, size));
    }
    return differing;
}

// Whether every F32 or F16 value of `bytes` is finite.
bool all_finite(const std::vector<std::byte>& bytes, DType dtype) {
    const std::size_t size = runtime::dtype_size(dtype);
    const runtime::HostBytes storage{std::span(bytes)};
    for (std::size_t at = 0; at + size <= bytes.size(); at += size) {
        const double value = dtype == DType::f32
                                 ? static_cast<double>(storage.subspan(at, size).load<float>(0))
                                 : static_cast<double>(storage.subspan(at, size).load<_Float16>(0));
        if (!std::isfinite(value)) {
            return false;
        }
    }
    return true;
}

HiddenInputs widened(const Inputs& in) {
    const auto widen = [](const std::vector<_Float16>& values) {
        return std::vector<float>(values.begin(), values.end());
    };
    return {widen(in.block_video), widen(in.block_audio), widen(in.head_video),
            widen(in.head_audio)};
}

// A rank-2 adapter with no configuration, so fused at its direct strength, on two of the video's
// weights and one of the audio's: every A value 1/32 and every B value 1/16, a change of 1/256 to
// each target weight.
void write_adapter(const fs::path& path) {
    struct Target {
        std::string name;
        std::int64_t rows, columns;
    };
    const std::array<Target, 3> targets = {{
        {"transformer_blocks.0.attn1.to_q", kSizes.video, kSizes.video},
        {"transformer_blocks.1.ff.net.0.proj", kSizes.video_ff, kSizes.video},
        {"transformer_blocks.0.audio_attn1.to_q", kSizes.audio, kSizes.audio},
    }};
    std::vector<test::Entry> entries;
    std::map<std::string, float> fill;
    for (const Target& target : targets) {
        entries.push_back({target.name + ".lora_A.weight", DType::f32, {2, target.columns}});
        entries.push_back({target.name + ".lora_B.weight", DType::bf16, {target.rows, 2}});
        fill[target.name + ".lora_A.weight"] = 1.0f / 32;
        fill[target.name + ".lora_B.weight"] = 1.0f / 16;
    }
    test::write_checkpoint(path, std::move(entries), 51, fill);
}

// The transformer itself over `hidden` hidden states on the unmasked inputs: block 1 from
// `start`'s block inputs, the forward from the latents with its hidden states after the last
// block, and the heads alone on `start`'s head inputs, as bytes in the output's order; `chain`
// gets the forward's hidden states after each block, video then audio. Without `audio`, the
// transformer runs the video alone on weights without the audio branch; with `adapter`, its
// weights fuse that adapter as they bind, at strength 1.
std::vector<std::vector<std::byte>> direct(const fs::path& checkpoint_path, const Inputs& in,
                                           const HiddenInputs& start, DType hidden,
                                           std::vector<std::vector<std::byte>>& chain,
                                           bool audio = true, const fs::path& adapter = {}) {
    runtime::Gpu gpu;
    const kernels::ProductKernels kernels(gpu);
    const runtime::SafetensorsFile checkpoint(checkpoint_path);
    const ltx2::TransformerConfig config = ltx2::TransformerConfig::ltx(checkpoint);
    std::shared_ptr<const ltx2::AdapterWeights> adapters;
    if (!adapter.empty()) {
        const ltx2::StageAdapter selections[] = {{.path = adapter}};
        adapters = std::make_shared<const ltx2::AdapterWeights>(
            checkpoint, selections,
            config.keyframes ? ltx2::ModelGeneration::ltx25 : ltx2::ModelGeneration::ltx23);
    }
    const ltx2::TransformerWeights weights(
        gpu, kernels, checkpoint, config, nullptr, ltx2::BlockBind::now, adapters,
        audio ? ltx2::AudioWeights::bind : ltx2::AudioWeights::skip);
    const auto shared = [&](const std::vector<_Float16>& values, const char* label) {
        runtime::Buffer buffer = gpu.new_buffer(values.size() * 2, runtime::Storage::shared,
                                                runtime::Residency::activations, label);
        buffer.bytes().copy_from(std::as_bytes(std::span(values)).first(values.size() * 2));
        return buffer;
    };
    const runtime::Buffer video_context = shared(in.video_context, "video context");
    const runtime::Buffer audio_context = shared(in.audio_context, "audio context");
    const runtime::Buffer video_latent = shared(in.video_latent, "video latent");
    const runtime::Buffer audio_latent = shared(in.audio_latent, "audio latent");
    ltx2::Transformer transformer(gpu, kernels, weights,
                                  ltx2::TransformerShape{kVideoTokens, audio ? kAudioTokens : 0,
                                                         kContext, audio ? kContext : 0},
                                  ltx2::TransformerOptions{.hidden_states = hidden});
    const ltx2::StreamStage video_stage{in.video_positions};
    if (audio) {
        transformer.begin_stage(video_stage, ltx2::StreamStage{in.audio_positions});
    } else {
        transformer.begin_stage(video_stage);
    }
    runtime::CommandBuffer step = gpu.begin("transformer run test: step");
    const ltx2::StreamStep video_step{
        in.video_sigma[0], runtime::view(video_context, DType::f16, {kContext, kSizes.video})};
    if (audio) {
        transformer.encode_step(
            step, video_step,
            ltx2::StreamStep{in.audio_sigma[0],
                             runtime::view(audio_context, DType::f16, {kContext, kSizes.audio})});
    } else {
        transformer.encode_step(step, video_step);
    }
    gpu.wait(gpu.commit(step));
    const auto write = [](const runtime::Signal& signal, const std::vector<float>& values) {
        if (signal.dtype == DType::f32) {
            signal.host.copy_from(std::as_bytes(std::span(values)));
            return;
        }
        for (std::size_t i = 0; i < values.size(); ++i) {
            signal.host.store<_Float16>(i, static_cast<_Float16>(values[i]));
        }
    };
    const auto read = [](const runtime::Signal& signal) {
        const auto bytes =
            signal.host
                .subspan(0, runtime::Signal::bytes(signal.dtype, signal.length, signal.channels, 0))
                .read();
        return std::vector<std::byte>(bytes.begin(), bytes.end());
    };
    write(transformer.video(), start.block_video);
    if (audio) {
        write(transformer.audio(), start.block_audio);
    }
    runtime::CommandBuffer block = gpu.begin("transformer run test: block 1");
    transformer.encode_block(block, 1);
    gpu.wait(gpu.commit(block));
    const auto hidden_rows = [&](std::vector<std::vector<std::byte>>& tensors) {
        tensors.push_back(read(transformer.video()));
        if (audio) {
            tensors.push_back(read(transformer.audio()));
        }
    };
    std::vector<std::vector<std::byte>> out;
    hidden_rows(out);
    const runtime::Buffer video_out =
        gpu.new_buffer(runtime::Signal::bytes(DType::f16, kVideoTokens, kSizes.latent, 0),
                       runtime::Storage::shared, runtime::Residency::activations, "video out");
    const runtime::Buffer audio_out =
        gpu.new_buffer(runtime::Signal::bytes(DType::f16, kAudioTokens, kSizes.latent, 0),
                       runtime::Storage::shared, runtime::Residency::activations, "audio out");
    const runtime::Signal video_rows =
        runtime::Signal::in(video_out, DType::f16, kVideoTokens, kSizes.latent, 0);
    const runtime::Signal audio_rows =
        runtime::Signal::in(audio_out, DType::f16, kAudioTokens, kSizes.latent, 0);
    runtime::CommandBuffer forward = gpu.begin("transformer run test: forward");
    const runtime::TensorView video_input =
        runtime::view(video_latent, DType::f16, {kVideoTokens, kSizes.latent});
    if (audio) {
        transformer.encode_patchify(
            forward, video_input,
            runtime::view(audio_latent, DType::f16, {kAudioTokens, kSizes.latent}));
    } else {
        transformer.encode_patchify(forward, video_input);
    }
    gpu.wait(gpu.commit(forward));
    for (int b = 0; b < kSizes.blocks; ++b) {
        runtime::CommandBuffer commands = gpu.begin("transformer run test: forward block");
        transformer.encode_block(commands, b);
        gpu.wait(gpu.commit(commands));
        hidden_rows(chain);
    }
    hidden_rows(out);
    const auto heads = [&](const char* label) {
        runtime::CommandBuffer commands = gpu.begin(label);
        if (audio) {
            transformer.encode_output(commands, video_rows, audio_rows);
        } else {
            transformer.encode_output(commands, video_rows);
        }
        gpu.wait(gpu.commit(commands));
        out.push_back(read(video_rows));
        if (audio) {
            out.push_back(read(audio_rows));
        }
    };
    heads("transformer run test: forward heads");
    write(transformer.video(), start.head_video);
    if (audio) {
        write(transformer.audio(), start.head_audio);
    }
    heads("transformer run test: heads");
    return out;
}

// A run over `hidden` hidden states from `input`, whose block and head inputs are `start`: it
// reads them into the hidden states and writes block 1's output and the forward's states after
// each block and after the last in `hidden`, and the outputs in F16, all the bits of the
// transformer over the same hidden states.
void check_hidden_states(const fs::path& directory, const fs::path& checkpoint, const Inputs& in,
                         const fs::path& input, const HiddenInputs& start, DType hidden,
                         const std::string& label) {
    dev::TransformerRunRequest request;
    request.checkpoint = checkpoint;
    request.input = input;
    request.output = directory / (label + "_out.safetensors");
    request.blocks = {1};
    request.forward = true;
    request.heads = true;
    request.chain_states = true;
    request.hidden_states = hidden;
    run_transformer(request);

    std::vector<std::vector<std::byte>> chain;
    const std::vector<std::vector<std::byte>> outputs =
        direct(checkpoint, in, start, hidden, chain);
    std::vector<std::pair<std::string, const std::vector<std::byte>*>> expected = {
        {"block_01_video", &outputs[0]}, {"block_01_audio", &outputs[1]},
        {"chain_video", &outputs[2]},    {"chain_audio", &outputs[3]},
        {"forward_video", &outputs[4]},  {"forward_audio", &outputs[5]},
        {"head_video", &outputs[6]},     {"head_audio", &outputs[7]}};
    for (int b = 0; b < kSizes.blocks; ++b) {
        expected.emplace_back("block_chain_0" + std::to_string(b) + "_video",
                              &chain[static_cast<std::size_t>(2 * b)]);
        expected.emplace_back("block_chain_0" + std::to_string(b) + "_audio",
                              &chain[static_cast<std::size_t>(2 * b + 1)]);
    }
    const runtime::SafetensorsFile out(request.output);
    std::size_t differing = 0;
    for (const auto& [name, bytes] : expected) {
        const DType dtype = output_dtype(name, hidden);
        const bool video = name.ends_with("video");
        const bool head = name.starts_with("forward") || name.starts_with("head");
        const std::int64_t tokens = video ? kVideoTokens : kAudioTokens;
        const std::int64_t width = head ? kSizes.latent : (video ? kSizes.video : kSizes.audio);
        differing += differing_values(raw(out, name, dtype, {tokens, width}), *bytes, dtype);
    }
    KINOMTL_EXPECT(differing == 0 && out.tensors().size() == expected.size(),
                   label + ": " + std::to_string(differing) +
                       " values differ from the transformer's over " +
                       std::string(runtime::dtype_name(hidden)) +
                       " hidden states, or the file holds " + std::to_string(out.tensors().size()) +
                       " tensors, not " + std::to_string(expected.size()));
}

// The step with F32 inputs to block 1 and the heads, values F16 cannot hold: the default's F32
// hidden states take them as they are.
void check_f32_inputs(const fs::path& directory, const fs::path& checkpoint, const Inputs& in) {
    const auto widen = [](const std::vector<_Float16>& values) {
        std::vector<float> out(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) {
            out[i] = static_cast<float>(values[i]) + 1e-4f * static_cast<float>(i % 7 + 1);
        }
        return out;
    };
    const HiddenInputs start{widen(in.block_video), widen(in.block_audio), widen(in.head_video),
                             widen(in.head_audio)};
    const fs::path input = directory / "f32_input.safetensors";
    write_input(input, in, false, &start);
    check_hidden_states(directory, checkpoint, in, input, start, DType::f32, "f32_inputs");
}

void check_video_only(const fs::path& directory, const fs::path& checkpoint, const Inputs& in) {
    const fs::path input = directory / "video_only.safetensors";
    write_input(input, in, true, nullptr, false);
    const fs::path adapter = directory / "adapter.safetensors";
    write_adapter(adapter);
    std::vector<std::vector<std::byte>> chain, adapted_chain;
    const auto expected = direct(checkpoint, in, widened(in), DType::f32, chain, false);
    const auto adapted =
        direct(checkpoint, in, widened(in), DType::f32, adapted_chain, false, adapter);
    KINOMTL_EXPECT(adapted[2] != expected[2], "the adapter changes the video's forward output");
    // What weights without the audio branch hold, as a video-only run binds them.
    std::size_t video_weights = 0;
    {
        runtime::Gpu gpu;
        const kernels::ProductKernels kernels(gpu);
        const runtime::SafetensorsFile file(checkpoint);
        video_weights =
            ltx2::TransformerWeights(gpu, kernels, file, ltx2::TransformerConfig::ltx(file),
                                     nullptr, ltx2::BlockBind::now, {}, ltx2::AudioWeights::skip)
                .bytes();
    }
    const auto run = [&](const std::string& label, bool streamed_bind, bool stream_transformer,
                         bool with_adapter) {
        dev::TransformerRunRequest request;
        request.checkpoint = checkpoint;
        request.input = input;
        request.output = directory / (label + ".safetensors");
        if (!streamed_bind && !stream_transformer) {
            request.blocks = {1};
        }
        request.forward = true;
        request.heads = true;
        request.chain_states = true;
        request.rounds = 1;
        request.profile = true;
        request.streamed_bind = streamed_bind;
        request.stream_transformer = stream_transformer;
        if (with_adapter) {
            request.adapters = {adapter};
        }
        const dev::TransformerRunReport report = dev::run_transformer(request);
        KINOMTL_EXPECT(report.audio_tokens == 0 && report.audio_context == 0 &&
                           report.video_tokens == kVideoTokens && report.video_context == kContext,
                       label + " reports only the video stream");
        // The streamed transformer keeps one block's storage; the other binds keep every block.
        KINOMTL_EXPECT(stream_transformer || report.weight_bytes == video_weights,
                       label + " binds " + std::to_string(report.weight_bytes) +
                           " bytes of weights, not the " + std::to_string(video_weights) +
                           " of the weights without the audio branch");
        const std::vector<std::vector<std::byte>>& want = with_adapter ? adapted : expected;
        const std::vector<std::vector<std::byte>>& want_chain =
            with_adapter ? adapted_chain : chain;
        const runtime::SafetensorsFile out(request.output);
        const std::size_t count = request.blocks.size() + want_chain.size() + 3;
        KINOMTL_EXPECT(out.tensors().size() == count,
                       label + " writes only the requested video tensors");
        if (!request.blocks.empty()) {
            KINOMTL_EXPECT(
                raw(out, "block_01_video", DType::f32, {kVideoTokens, kSizes.video}) == want[0],
                label + " listed block matches video-only transformer");
        }
        for (int b = 0; b < kSizes.blocks; ++b) {
            const std::string name = "block_chain_0" + std::to_string(b) + "_video";
            KINOMTL_EXPECT(raw(out, name, DType::f32, {kVideoTokens, kSizes.video}) ==
                               want_chain[static_cast<std::size_t>(b)],
                           label + " matches video-only state " + name);
        }
        KINOMTL_EXPECT(
            raw(out, "chain_video", DType::f32, {kVideoTokens, kSizes.video}) == want[1] &&
                raw(out, "forward_video", DType::f16, {kVideoTokens, kSizes.latent}) == want[2] &&
                raw(out, "head_video", DType::f16, {kVideoTokens, kSizes.latent}) == want[3],
            label + " forward and heads match video-only transformer");
    };
    for (const bool with_adapter : {false, true}) {
        const std::string suffix = with_adapter ? "_adapter" : "";
        run("video_only_resident" + suffix, false, false, with_adapter);
        run("video_only_streamed_bind" + suffix, true, false, with_adapter);
        run("video_only_stream_transformer" + suffix, false, true, with_adapter);
    }

    // Removing one tensor from an audio station must name that tensor, or, when its positions
    // are missing, one of the audio tensors left without them.
    const runtime::SafetensorsFile full(directory / "plain.safetensors");
    constexpr std::array<std::string_view, 6> kAudioInputs = {"audio_positions", "audio_context",
                                                              "audio_sigma",     "audio_latent",
                                                              "block_01_audio",  "head_audio"};
    for (const std::string_view missing : kAudioInputs) {
        const std::string label = "missing_" + std::string(missing);
        dev::TransformerRunRequest request;
        request.checkpoint = checkpoint;
        request.input = directory / (label + ".safetensors");
        request.output = directory / (label + "_out.safetensors");
        request.blocks = {1};
        request.forward = true;
        request.heads = true;
        std::vector<runtime::TensorData> tensors;
        for (const runtime::TensorInfo& item : full.tensors()) {
            if (item.name != missing) {
                tensors.push_back({item.name, item.dtype, item.shape, full.bytes(item)});
            }
        }
        runtime::write_safetensors(request.input, nullptr, tensors);
        std::string error;
        try {
            dev::run_transformer(request);
        } catch (const Error& e) {
            error = e.what();
        }
        const bool named =
            missing == "audio_positions"
                ? std::ranges::any_of(
                      kAudioInputs,
                      [&](std::string_view stray) {
                          return error.find(std::string(stray) + " needs audio_positions") !=
                                 std::string::npos;
                      })
                : error.find(missing) != std::string::npos;
        KINOMTL_EXPECT(named && !fs::exists(request.output),
                       label + " did not fail by tensor name before writing: " + error);
    }
}

void check_runs(const fs::path& directory) {
    const fs::path checkpoint = directory / "ltx_small.safetensors";
    test::write_checkpoint(checkpoint, test::ltx_entries(kSizes, false, false), 4242);
    const Inputs in = make_inputs();
    write_input(directory / "plain.safetensors", in, false);
    write_input(directory / "masked.safetensors", in, true);
    check_video_only(directory, checkpoint, in);
    for (const char* name : {"plain", "masked"}) {
        dev::TransformerRunRequest request;
        request.checkpoint = checkpoint;
        request.input = directory / (std::string(name) + ".safetensors");
        request.output = directory / (std::string(name) + "_out.safetensors");
        request.blocks = {1};
        request.forward = true;
        request.heads = true;
        const dev::TransformerRunReport report = run_transformer(request);
        KINOMTL_EXPECT(report.video_context == kContext && report.audio_context == kContext,
                       std::string(name) + ": the run kept " +
                           std::to_string(report.video_context) + " context rows, not " +
                           std::to_string(kContext));
        KINOMTL_EXPECT(
            report.block_seconds.size() == 1 &&
                report.forward_block_seconds.size() == static_cast<std::size_t>(kSizes.blocks) &&
                report.forward_wall_seconds.size() == 1,
            std::string(name) + ": the run timed " + std::to_string(report.block_seconds.size()) +
                " listed blocks, " + std::to_string(report.forward_block_seconds.size()) +
                " forward blocks and " + std::to_string(report.forward_wall_seconds.size()) +
                " forwards");
    }
    // The forward three times, the last writing the results.
    dev::TransformerRunRequest repeated;
    repeated.checkpoint = checkpoint;
    repeated.input = directory / "plain.safetensors";
    repeated.output = directory / "rounds_out.safetensors";
    repeated.blocks = {1};
    repeated.forward = true;
    repeated.heads = true;
    repeated.rounds = 2;
    repeated.profile = true;
    const dev::TransformerRunReport rounds = run_transformer(repeated);
    bool timed = rounds.forward_wall_seconds.size() == 3 && rounds.forward_gpu_seconds.size() == 3;
    for (std::size_t i = 0; timed && i < 3; ++i) {
        timed = rounds.forward_wall_seconds[i] > 0.0 && rounds.forward_gpu_seconds[i] > 0.0 &&
                rounds.forward_gpu_seconds[i] <= rounds.forward_wall_seconds[i];
    }
    KINOMTL_EXPECT(timed, "three forwards were not each timed, with GPU time within wall time");
    // Each block runs six attentions: each stream's self- and text attention, and the two A/V.
    std::size_t attentions = 0;
    bool counted = !rounds.profile.empty();
    for (const dev::TransformerProfileEntry& entry : rounds.profile) {
        counted = counted && entry.dispatches > 0 && entry.gpu_seconds >= 0.0;
        if (entry.pipeline.starts_with("dense_attention")) {
            attentions += entry.dispatches;
        }
    }
    std::print("profile: {:d} pipelines, {:d} attention dispatches\n", rounds.profile.size(),
               attentions);
    KINOMTL_EXPECT(counted && attentions == 6 * static_cast<std::size_t>(kSizes.blocks),
                   "the profile counted " + std::to_string(attentions) +
                       " attention dispatches, not six a block");
    // By position, each block's dispatches once per block, the positions in order from 0.
    bool positions = !rounds.block_profile.empty();
    std::size_t block_attentions = 0;
    for (std::size_t i = 0; i < rounds.block_profile.size(); ++i) {
        const dev::TransformerBlockProfileEntry& entry = rounds.block_profile[i];
        positions = positions && entry.position == i &&
                    entry.dispatches == static_cast<std::size_t>(kSizes.blocks);
        if (entry.pipeline.starts_with("dense_attention")) {
            ++block_attentions;
        }
    }
    std::print("block profile: {:d} positions, {:d} of them attentions\n",
               rounds.block_profile.size(), block_attentions);
    KINOMTL_EXPECT(positions && block_attentions == 6,
                   "the block profile does not hold each position once per block with six "
                   "attentions");
    const runtime::SafetensorsFile plain(directory / "plain_out.safetensors");
    const runtime::SafetensorsFile masked(directory / "masked_out.safetensors");
    const runtime::SafetensorsFile again(directory / "rounds_out.safetensors");
    KINOMTL_EXPECT(plain.tensors().size() == 8,
                   "the output holds " + std::to_string(plain.tensors().size()) +
                       " tensors, not the block's, the chain's, the forward's and the heads' two "
                       "each");
    // The hidden states in the default's F32, the heads' outputs in F16.
    std::vector<std::vector<std::byte>> expected_chain;
    const std::vector<std::vector<std::byte>> expected =
        direct(checkpoint, in, widened(in), DType::f32, expected_chain);
    std::size_t index = 0;
    for (const auto& [name, shape] : outputs()) {
        const DType dtype = output_dtype(name, DType::f32);
        const std::vector<std::byte> a = raw(plain, name, dtype, shape);
        const std::vector<std::byte> b = raw(masked, name, dtype, shape);
        const std::vector<std::byte> c = raw(again, name, dtype, shape);
        const std::vector<std::byte>& want = expected[index++];
        const std::size_t masked_differing = differing_values(a, b, dtype);
        const std::size_t direct_differing = differing_values(a, want, dtype);
        const std::size_t rounds_differing = differing_values(a, c, dtype);
        std::print(
            "{}: {:d} of {:d} values differ from the transformer's, {:d} with the masked rows, "
            "{:d} after timed rounds\n",
            name.c_str(), direct_differing, a.size() / runtime::dtype_size(dtype), masked_differing,
            rounds_differing);
        KINOMTL_EXPECT(all_finite(a, dtype) && !a.empty(), name + ": an output is not finite");
        KINOMTL_EXPECT(direct_differing == 0, name + ": " + std::to_string(direct_differing) +
                                                  " values differ from the transformer's");
        KINOMTL_EXPECT(masked_differing == 0, name + ": the masked context rows changed " +
                                                  std::to_string(masked_differing) + " values");
        KINOMTL_EXPECT(rounds_differing == 0, name + ": repeating the forward changed " +
                                                  std::to_string(rounds_differing) + " values");
    }

    // The blocks bound through the first forward: its outputs and the heads', and a later
    // round's, are the bits of a run that bound them first.
    for (const int extra_rounds : {0, 1}) {
        dev::TransformerRunRequest streamed;
        streamed.checkpoint = checkpoint;
        streamed.input = directory / "plain.safetensors";
        streamed.output =
            directory / ("streamed_" + std::to_string(extra_rounds) + "_out.safetensors");
        streamed.forward = true;
        streamed.heads = true;
        streamed.rounds = extra_rounds;
        streamed.streamed_bind = true;
        const dev::TransformerRunReport report = run_transformer(streamed);
        KINOMTL_EXPECT(report.block_read_seconds > 0.0 && report.block_bind_seconds > 0.0,
                       "the streamed run read and bound its blocks");
        const runtime::SafetensorsFile out(streamed.output);
        std::size_t differing = 0;
        for (const auto& [name, shape] : outputs()) {
            if (name.starts_with("block_01_")) {
                continue;  // a streamed run writes no lone block's output
            }
            const DType dtype = output_dtype(name, DType::f32);
            differing += differing_values(raw(plain, name, dtype, shape),
                                          raw(out, name, dtype, shape), dtype);
        }
        KINOMTL_EXPECT(differing == 0, "a streamed bind with " + std::to_string(extra_rounds) +
                                           " more rounds changed " + std::to_string(differing) +
                                           " values of a run that bound first");
    }
    // A Diffusers transformer folder of the same transformer as a native file: its run writes the
    // native file's bits.
    {
        const fs::path native = directory / "pair.safetensors";
        const fs::path folder = directory / "pair_transformer";
        test::write_native_and_diffusers(native, folder, kSizes, true, false, 4243, 2);
        std::vector<fs::path> runs;
        for (const fs::path& source : {native, folder}) {
            dev::TransformerRunRequest pair;
            pair.checkpoint = source;
            pair.input = directory / "plain.safetensors";
            pair.output = directory / (source.stem().string() + "_pair_out.safetensors");
            pair.blocks = {1};
            pair.forward = true;
            pair.heads = true;
            run_transformer(pair);
            runs.push_back(pair.output);
        }
        const runtime::SafetensorsFile from_native(runs[0]);
        const runtime::SafetensorsFile from_folder(runs[1]);
        std::size_t differing = 0;
        for (const auto& [name, shape] : outputs()) {
            const DType dtype = output_dtype(name, DType::f32);
            differing += differing_values(raw(from_native, name, dtype, shape),
                                          raw(from_folder, name, dtype, shape), dtype);
        }
        KINOMTL_EXPECT(differing == 0 && from_folder.tensors().size() == outputs().size(),
                       "a run over a Diffusers transformer folder changed " +
                           std::to_string(differing) +
                           " values of the run over the same transformer as a native file");
    }
    // The forward's hidden states after each block, written as it runs them.
    dev::TransformerRunRequest states;
    states.checkpoint = checkpoint;
    states.input = directory / "plain.safetensors";
    states.output = directory / "states_out.safetensors";
    states.forward = true;
    states.chain_states = true;
    run_transformer(states);
    {
        const runtime::SafetensorsFile out(states.output);
        std::size_t differing = 0;
        for (int b = 0; b < kSizes.blocks; ++b) {
            for (const bool video : {true, false}) {
                const std::string name =
                    "block_chain_0" + std::to_string(b) + (video ? "_video" : "_audio");
                const std::vector<std::byte> got =
                    raw(out, name, DType::f32,
                        {video ? kVideoTokens : kAudioTokens, video ? kSizes.video : kSizes.audio});
                differing += differing_values(
                    got, expected_chain[static_cast<std::size_t>(2 * b + (video ? 0 : 1))],
                    DType::f32);
            }
        }
        KINOMTL_EXPECT(differing == 0 && out.tensors().size() == 2 * kSizes.blocks + 4,
                       "the forward's hidden states after each block differ from the "
                       "transformer's in " +
                           std::to_string(differing) +
                           " values, or the file "
                           "holds other tensors than the states, the chain's and the forward's");
    }
    check_f32_inputs(directory, checkpoint, in);
    // F16 hidden states, on request.
    check_hidden_states(directory, checkpoint, in, directory / "plain.safetensors", widened(in),
                        DType::f16, "f16_hidden_states");

    dev::TransformerRunRequest listed;
    listed.checkpoint = checkpoint;
    listed.input = directory / "plain.safetensors";
    listed.output = directory / "listed_out.safetensors";
    listed.blocks = {1};
    listed.forward = true;
    listed.streamed_bind = true;
    std::string refused;
    try {
        run_transformer(listed);
    } catch (const Error& error) {
        refused = error.what();
    }
    KINOMTL_EXPECT(
        refused.find("runs no listed blocks") != std::string::npos && !fs::exists(listed.output),
        "a streamed bind with listed blocks was not refused: \"" + refused + "\"");

    dev::TransformerRunRequest backward;
    backward.checkpoint = checkpoint;
    backward.input = directory / "plain.safetensors";
    backward.output = directory / "backward_out.safetensors";
    backward.blocks = {1, 0};
    std::string message;
    try {
        run_transformer(backward);
    } catch (const Error& error) {
        message = error.what();
    }
    std::print("blocks out of order: {}\n", message.c_str());
    KINOMTL_EXPECT(message.find("increase") != std::string::npos,
                   "blocks out of order were not refused: \"" + message + "\"");
    KINOMTL_EXPECT(!fs::exists(backward.output), "a refused run left an output behind");

    // An infinite video output bias makes the forward's video output infinite.
    const fs::path infinite = directory / "ltx_infinite.safetensors";
    test::write_checkpoint(infinite, test::ltx_entries(kSizes, false, false), 4242,
                           {{test::kLtxPrefix + "proj_out.bias", INFINITY}});
    dev::TransformerRunRequest overflow;
    overflow.checkpoint = infinite;
    overflow.input = directory / "plain.safetensors";
    overflow.output = directory / "infinite_out.safetensors";
    overflow.blocks = {1};
    overflow.forward = true;
    message.clear();
    try {
        run_transformer(overflow);
    } catch (const Error& error) {
        message = error.what();
    }
    std::print("infinite output: {}\n", message.c_str());
    KINOMTL_EXPECT(
        message.find("forward_video is not finite: token 0, channel 0") != std::string::npos,
        "an infinite forward output was not refused by name: \"" + message + "\"");
    KINOMTL_EXPECT(!fs::exists(overflow.output), "a failed run left an output behind");
}

}  // namespace

int main() {
    return kinomtl::test::run("transformer_run", [] {
        const test::TemporaryDirectory directory;
        check_runs(directory.path);
    });
}
