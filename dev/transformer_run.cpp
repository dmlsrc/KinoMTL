#include "dev/transformer_run.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/models/ltx2/adapter_weights.hpp"
#include "engine/models/ltx2/streamed_bind.hpp"
#include "engine/models/ltx2/transformer.hpp"
#include "engine/models/ltx2/transformer_files.hpp"
#include "engine/models/ltx2/transformer_weights.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/process.hpp"
#include "engine/runtime/safetensors.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/model_files.hpp"

namespace kinomtl::dev {

namespace {

using runtime::Buffer;
using runtime::DType;
using runtime::SafetensorsFile;
using runtime::TensorInfo;

constexpr Require require("transformer run: ");

std::int64_t count_of(const TensorInfo& info) {
    std::int64_t count = 1;
    for (const std::int64_t extent : info.shape) {
        count *= extent;
    }
    return count;
}

const TensorInfo& tensor(const SafetensorsFile& file, const std::string& name,
                         const std::vector<std::int64_t>& shape) {
    const TensorInfo& info = file.tensor(name);
    require(info.shape == shape, name + " must be " + runtime::shape_text(shape) + ", not " +
                                     runtime::shape_text(info.shape));
    return info;
}

std::vector<float> floats(const SafetensorsFile& file, const TensorInfo& info) {
    const std::span<const std::byte> bytes = file.bytes(info);
    std::vector<float> values(static_cast<std::size_t>(count_of(info)));
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(runtime::read_element(bytes, info.dtype, i));
    }
    return values;
}

float scalar(const SafetensorsFile& file, const std::string& name) {
    const TensorInfo& info = file.tensor(name);
    require(info.dtype == DType::f32 && count_of(info) == 1,
            name + " must be one F32 value, not " + std::string(runtime::dtype_name(info.dtype)) +
                " " + runtime::shape_text(info.shape));
    return floats(file, info)[0];
}

// Rows `rows` of an F16, BF16 or F32 [*, width] tensor, as F16 at `out`.
void copy_rows(const SafetensorsFile& file, const TensorInfo& info,
               const std::vector<std::int64_t>& rows, std::int64_t width, runtime::HostBytes out) {
    const std::span<const std::byte> bytes = file.bytes(info);
    const std::size_t element_size = runtime::dtype_size(info.dtype);
    require(
        width > 0 && rows.size() <= out.size() / sizeof(_Float16) / static_cast<std::size_t>(width),
        "copied rows do not fit in their destination");
    for (std::size_t r = 0; r < rows.size(); ++r) {
        require(rows[r] >= 0 && static_cast<std::size_t>(rows[r]) <
                                    bytes.size() / element_size / static_cast<std::size_t>(width),
                "a copied row lies outside its tensor");
        const auto first = static_cast<std::size_t>(rows[r]) * static_cast<std::size_t>(width);
        const auto row = out.subspan(r * static_cast<std::size_t>(width) * sizeof(_Float16),
                                     static_cast<std::size_t>(width) * sizeof(_Float16));
        if (info.dtype == DType::f16) {
            row.copy_from(bytes.subspan(first * element_size,
                                        static_cast<std::size_t>(width) * sizeof(_Float16)));
            continue;
        }
        for (std::int64_t n = 0; n < width; ++n) {
            row.store<_Float16>(static_cast<std::size_t>(n),
                                static_cast<_Float16>(runtime::read_element(
                                    bytes, info.dtype, first + static_cast<std::size_t>(n))));
        }
    }
}

// Every row of an F16, BF16 or F32 [rows, signal's width] tensor into the signal's host rows, in
// its type, FP16 or F32: a block's or the heads' input hidden states.
void copy_into(const SafetensorsFile& file, const TensorInfo& info, const runtime::Signal& signal) {
    const std::span<const std::byte> bytes = file.bytes(info);
    const auto count = static_cast<std::size_t>(signal.length * signal.channels);
    if (signal.dtype == DType::f16) {
        std::vector<std::int64_t> rows(static_cast<std::size_t>(signal.length));
        for (std::int64_t r = 0; r < signal.length; ++r) {
            rows[static_cast<std::size_t>(r)] = r;
        }
        copy_rows(file, info, rows, signal.channels, signal.host);
        return;
    }
    for (std::size_t i = 0; i < count; ++i) {
        signal.host.store<float>(i,
                                 static_cast<float>(runtime::read_element(bytes, info.dtype, i)));
    }
}

std::vector<std::int64_t> all_rows(std::int64_t count) {
    std::vector<std::int64_t> rows(static_cast<std::size_t>(count));
    for (std::int64_t r = 0; r < count; ++r) {
        rows[static_cast<std::size_t>(r)] = r;
    }
    return rows;
}

// A [rows, width] tensor as F16 in a new shared buffer.
Buffer upload(runtime::Gpu& gpu, const SafetensorsFile& file, const TensorInfo& info,
              const std::vector<std::int64_t>& rows, std::int64_t width, const std::string& label) {
    const std::size_t bytes = rows.size() * static_cast<std::size_t>(width) * 2;
    Buffer buffer = gpu.new_buffer(std::max<std::size_t>(bytes, 16), runtime::Storage::shared,
                                   runtime::Residency::activations, label);
    copy_rows(file, info, rows, width, buffer.bytes());
    return buffer;
}

// Two digits, so the output file's name order is the block order.
std::string block_name(int block, const char* stream) {
    return std::format("block_{:02d}_{}", block, stream);
}

// The forward's hidden states after block `block`: after every listed block's outputs in name
// order, and before the chain's.
std::string chain_name(int block, const char* stream) {
    return std::format("block_chain_{:02d}_{}", block, stream);
}

std::span<const std::byte> hidden_bytes(const runtime::Signal& signal) {
    return signal.host
        .subspan(0, runtime::Signal::bytes(signal.dtype, signal.length, signal.channels, 0))
        .read();
}

// A step's results must be finite: the run stops at the first F16 or F32 output value that is
// infinite or NaN, all its exponent bits set, naming where.
void require_finite(const runtime::Signal& signal, const std::string& name) {
    const auto count = static_cast<std::size_t>(signal.length * signal.channels);
    const bool f32 = signal.dtype == DType::f32;
    const auto half_bits = signal.host.values<std::uint16_t>();
    const auto float_bits = signal.host.values<std::uint32_t>();
    for (std::size_t i = 0; i < count; ++i) {
        if (f32 ? (float_bits[i] & 0x7F800000u) == 0x7F800000u
                : (half_bits[i] & 0x7C00u) == 0x7C00u) {
            const auto at = static_cast<std::int64_t>(i);
            throw Error("transformer run: " + name + " is not finite: token " +
                        std::to_string(at / signal.channels) + ", channel " +
                        std::to_string(at % signal.channels));
        }
    }
}

}  // namespace

TransformerRunReport run_transformer(const TransformerRunRequest& request) {
    require(!std::filesystem::exists(request.output),
            request.output.string() + " exists; the output must be a new file");
    const ltx2::TransformerFiles checkpoint(request.checkpoint);
    const SafetensorsFile input(request.input);
    const ltx2::TransformerConfig config = ltx2::TransformerConfig::ltx(checkpoint);
    const bool forward = request.forward;
    require(forward || request.heads || !request.blocks.empty(),
            "nothing to run: no blocks, no forward and no heads");
    require(request.rounds >= 0 && ((request.rounds == 0 && !request.profile) || forward),
            "rounds and the profile are of the forward, which was not asked for");
    require(!request.streamed_bind || (forward && request.blocks.empty()),
            "the streamed bind binds the blocks through the forward: it needs the forward, and "
            "runs no listed blocks");
    require(!request.stream_transformer || (forward && request.blocks.empty()),
            "the streamed transformer binds the blocks through every forward: it needs the "
            "forward, and runs no listed blocks");
    require(!(request.streamed_bind && request.stream_transformer),
            "the streamed bind binds every block once and the streamed transformer in every "
            "forward: one of them");
    require(!request.chain_states || forward,
            "the chain states are the forward's, which was not asked for");
    for (std::size_t i = 0; i < request.blocks.size(); ++i) {
        const int b = request.blocks[i];
        require(b >= 0 && b < config.blocks && (i == 0 || b > request.blocks[i - 1]),
                "the blocks must increase within the checkpoint's " +
                    std::to_string(config.blocks) + ", not reach " + std::to_string(b));
    }

    TransformerRunReport report;
    report.blocks = config.blocks;
    const TensorInfo& video_positions_info = input.tensor("video_positions");
    require(video_positions_info.shape.size() == 3 && video_positions_info.shape[0] == 3 &&
                video_positions_info.shape[2] == 2,
            "video_positions must be [3, video tokens, 2], not " +
                runtime::shape_text(video_positions_info.shape));
    const std::int64_t video_tokens = video_positions_info.shape[1];
    const std::vector<float> video_positions = floats(input, video_positions_info);
    const TensorInfo& video_context_info = input.tensor("video_context");
    require(video_context_info.shape.size() == 2 && video_context_info.shape[1] == config.video.dim,
            "video_context must be [C, " + std::to_string(config.video.dim) + "], not " +
                runtime::shape_text(video_context_info.shape));
    const std::int64_t context_rows = video_context_info.shape[0];
    std::int64_t audio_tokens = 0;
    std::vector<float> audio_positions;
    const TensorInfo* audio_context_info = nullptr;
    float audio_sigma = 0.0f;
    const std::int64_t channels = config.latent_channels;
    if (const TensorInfo* positions = input.find("audio_positions"); positions != nullptr) {
        require(
            positions->shape.size() == 3 && positions->shape[0] == 1 && positions->shape[2] == 2,
            "audio_positions must be [1, audio tokens, 2], not " +
                runtime::shape_text(positions->shape));
        audio_tokens = positions->shape[1];
        audio_positions = floats(input, *positions);
        audio_context_info = &tensor(input, "audio_context", {context_rows, config.audio.dim});
        audio_sigma = scalar(input, "audio_sigma");
        for (const int b : request.blocks) {
            tensor(input, block_name(b, "audio"), {audio_tokens, config.audio.dim});
        }
        if (forward) {
            tensor(input, "audio_latent", {audio_tokens, channels});
        }
        if (request.heads) {
            tensor(input, "head_audio", {audio_tokens, config.audio.dim});
        }
    } else {
        for (const TensorInfo& info : input.tensors()) {
            require(!info.name.starts_with("audio_") && !info.name.ends_with("_audio"),
                    info.name + " needs audio_positions");
        }
    }
    const bool run_audio = audio_tokens > 0;
    std::vector<std::int64_t> valid = all_rows(context_rows);
    if (const TensorInfo* mask = input.find("context_mask"); mask != nullptr) {
        require(count_of(*mask) == context_rows, "context_mask must have the contexts' " +
                                                     std::to_string(context_rows) + " rows, not " +
                                                     runtime::shape_text(mask->shape));
        const std::span<const std::byte> bytes = input.bytes(*mask);
        valid.clear();
        for (std::int64_t r = 0; r < context_rows; ++r) {
            if (runtime::read_element(bytes, mask->dtype, static_cast<std::size_t>(r)) != 0.0) {
                valid.push_back(r);
            }
        }
    }
    require(!valid.empty(), "the context mask leaves no valid row");
    const float video_sigma = scalar(input, "video_sigma");
    const auto context_rows_valid = static_cast<std::int64_t>(valid.size());
    report.video_tokens = video_tokens;
    report.audio_tokens = audio_tokens;
    report.video_context = context_rows_valid;
    report.audio_context = run_audio ? context_rows_valid : 0;

    runtime::Gpu gpu;
    const kernels::ProductKernels kernels(gpu);
    // The forward's product pipelines, built while the weights bind, as generate builds them while
    // the prompt encodes.
    const ltx2::TransformerOptions options{.rank26_feed_forward = request.rank26_feed_forward,
                                           .rank26_projections = request.rank26_projections,
                                           .hidden_states = request.hidden_states};
    const ltx2::StageRows rows{video_tokens, audio_tokens, 1, run_audio ? 1 : 0, {}};
    runtime::PipelineBatch ahead(ltx2::Transformer::pipeline_builds(
        kernels, config, options, video_tokens, run_audio, {&rows, 1}));
    const auto bind_start = std::chrono::steady_clock::now();
    std::shared_ptr<const ltx2::AdapterWeights> adapters;
    if (!request.adapters.empty()) {
        std::vector<ltx2::StageAdapter> selections;
        for (const std::filesystem::path& path : request.adapters) {
            selections.push_back({.path = path});
        }
        adapters = std::make_shared<const ltx2::AdapterWeights>(
            checkpoint, selections,
            config.keyframes ? ltx2::ModelGeneration::ltx25 : ltx2::ModelGeneration::ltx23);
    }
    ltx2::TransformerWeights weights(
        gpu, kernels, checkpoint, config, nullptr,
        request.stream_transformer ? ltx2::BlockBind::every_forward
        : request.streamed_bind    ? ltx2::BlockBind::later
                                   : ltx2::BlockBind::now,
        adapters, run_audio ? ltx2::AudioWeights::bind : ltx2::AudioWeights::skip);
    std::optional<ltx2::StreamedBind> streamed;
    if (request.streamed_bind || request.stream_transformer) {
        streamed.emplace(gpu, checkpoint, weights);
    }
    report.bind_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - bind_start).count();
    const Buffer video_context =
        upload(gpu, input, video_context_info, valid, config.video.dim, "video context");
    Buffer audio_context;
    ltx2::StreamStep audio_step{};
    if (run_audio) {
        audio_context =
            upload(gpu, input, *audio_context_info, valid, config.audio.dim, "audio context");
        audio_step = {audio_sigma, runtime::view(audio_context, DType::f16,
                                                 {context_rows_valid, config.audio.dim})};
    }
    const ltx2::StreamStep video_step{
        video_sigma,
        runtime::view(video_context, DType::f16, {context_rows_valid, config.video.dim})};
    ltx2::Transformer transformer(gpu, kernels, weights,
                                  ltx2::TransformerShape{video_tokens, audio_tokens,
                                                         context_rows_valid, report.audio_context},
                                  options);
    const DType hidden = transformer.hidden_dtype();
    report.activation_bytes = transformer.activation_bytes();
    report.rank26_feed_forward = transformer.rank26_feed_forward();
    report.rank26_projections = transformer.rank26_projections();
    ahead.wait();

    // The output file, written as the results arrive, in its name order.
    std::vector<runtime::SafetensorsWriter::Entry> entries;
    for (const int b : request.blocks) {
        if (run_audio) {
            entries.push_back({block_name(b, "audio"), hidden, {audio_tokens, config.audio.dim}});
        }
        entries.push_back({block_name(b, "video"), hidden, {video_tokens, config.video.dim}});
    }
    for (int b = 0; request.chain_states && b < config.blocks; ++b) {
        if (run_audio) {
            entries.push_back({chain_name(b, "audio"), hidden, {audio_tokens, config.audio.dim}});
        }
        entries.push_back({chain_name(b, "video"), hidden, {video_tokens, config.video.dim}});
    }
    if (forward) {
        if (run_audio) {
            entries.push_back({"chain_audio", hidden, {audio_tokens, config.audio.dim}});
        }
        entries.push_back({"chain_video", hidden, {video_tokens, config.video.dim}});
        if (run_audio) {
            entries.push_back({"forward_audio", DType::f16, {audio_tokens, channels}});
        }
        entries.push_back({"forward_video", DType::f16, {video_tokens, channels}});
    }
    if (request.heads) {
        if (run_audio) {
            entries.push_back({"head_audio", DType::f16, {audio_tokens, channels}});
        }
        entries.push_back({"head_video", DType::f16, {video_tokens, channels}});
    }
    runtime::SafetensorsWriter writer(request.output, request.leftovers, entries);
    for (std::size_t i = 0; i < entries.size(); ++i) {
        require(writer.order()[i].name == entries[i].name,
                "the output's tensors would be written out of order");
    }

    gpu.set_timing(true);
    const auto started = std::chrono::steady_clock::now();
    transformer.begin_stage(ltx2::StreamStage{video_positions}, ltx2::StreamStage{audio_positions});
    runtime::CommandBuffer step = gpu.begin("transformer step");
    transformer.encode_step(step, video_step, audio_step);
    gpu.wait(gpu.commit(step));

    const auto write_output = [&](const runtime::Signal& signal, const std::string& name) {
        require_finite(signal, name);
        writer.write(hidden_bytes(signal));
    };
    for (const int b : request.blocks) {
        const runtime::Signal video = transformer.video();
        copy_into(input, tensor(input, block_name(b, "video"), {video_tokens, config.video.dim}),
                  video);
        if (run_audio) {
            copy_into(input,
                      tensor(input, block_name(b, "audio"), {audio_tokens, config.audio.dim}),
                      transformer.audio());
        }
        runtime::CommandBuffer commands = gpu.begin("transformer block " + std::to_string(b));
        transformer.encode_block(commands, b);
        gpu.wait(gpu.commit(commands));
        if (run_audio) {
            write_output(transformer.audio(), block_name(b, "audio"));
        }
        write_output(video, block_name(b, "video"));
    }

    // The heads write into these; they normalize and modulate the hidden states in place.
    const Buffer video_out =
        gpu.new_buffer(runtime::Signal::bytes(DType::f16, video_tokens, channels, 0),
                       runtime::Storage::shared, runtime::Residency::activations, "video output");
    Buffer audio_out;
    runtime::Signal audio_rows{};
    if (run_audio) {
        audio_out = gpu.new_buffer(runtime::Signal::bytes(DType::f16, audio_tokens, channels, 0),
                                   runtime::Storage::shared, runtime::Residency::activations,
                                   "audio output");
        audio_rows = runtime::Signal::in(audio_out, DType::f16, audio_tokens, channels, 0);
    }
    const runtime::Signal video_rows =
        runtime::Signal::in(video_out, DType::f16, video_tokens, channels, 0);
    const auto run_heads = [&](const char* label, const std::string& name) {
        runtime::CommandBuffer output = gpu.begin(label);
        transformer.encode_output(output, video_rows, audio_rows);
        gpu.wait(gpu.commit(output));
        if (run_audio) {
            write_output(audio_rows, name + "_audio");
        }
        write_output(video_rows, name + "_video");
    };

    // The listed blocks' and the step's times.
    for (const runtime::CommitTiming& timing : gpu.take_timings()) {
        const double seconds = timing.gpu_end - timing.gpu_start;
        if (timing.label == "transformer step") {
            report.step_seconds = seconds;
        } else if (timing.label.starts_with("transformer block ")) {
            report.block_seconds.push_back(seconds);
        }
    }

    if (forward) {
        const Buffer video_latent =
            upload(gpu, input, tensor(input, "video_latent", {video_tokens, channels}),
                   all_rows(video_tokens), channels, "video latent");
        Buffer audio_latent;
        runtime::TensorView audio_input{};
        if (run_audio) {
            audio_latent =
                upload(gpu, input, tensor(input, "audio_latent", {audio_tokens, channels}),
                       all_rows(audio_tokens), channels, "audio latent");
            audio_input = runtime::view(audio_latent, DType::f16, {audio_tokens, channels});
        }
        // Each forward runs from the inputs to the outputs: the step's AdaLN paths, patchify, the
        // blocks and the heads, in the stage begun before the first step. Only the last writes its
        // results, between the blocks and the heads, outside its time.
        for (int round = 0; round <= request.rounds; ++round) {
            const bool last_round = round == request.rounds;
            if (last_round && request.profile) {
                gpu.take_dispatch_timings();
                gpu.set_dispatch_timing(true);
            }
            const auto start = std::chrono::steady_clock::now();
            runtime::CommandBuffer prepare = gpu.begin("transformer forward step");
            transformer.encode_step(prepare, video_step, audio_step);
            transformer.encode_patchify(
                prepare, runtime::view(video_latent, DType::f16, {video_tokens, channels}),
                audio_input);
            std::uint64_t last = gpu.commit(prepare);
            // The streamed bind binds each block of the first forward ahead of its compute, and
            // the streamed transformer each block of every forward.
            ltx2::BlockHook* const hook = streamed ? &*streamed : nullptr;
            const ltx2::StreamedBindReport before =
                streamed ? streamed->report() : ltx2::StreamedBindReport{};
            for (int b = 0; b < config.blocks; ++b) {
                if (hook != nullptr) {
                    hook->before_block(b);
                }
                runtime::CommandBuffer commands =
                    gpu.begin("transformer forward block " + std::to_string(b));
                transformer.encode_block(commands, b);
                last = gpu.commit(commands);
                if (hook != nullptr) {
                    hook->after_commit(b, last);
                }
                if (last_round && request.chain_states) {
                    gpu.wait(last);
                    if (run_audio) {
                        writer.write(hidden_bytes(transformer.audio()));
                    }
                    writer.write(hidden_bytes(transformer.video()));
                }
            }
            gpu.wait(last);
            if (hook != nullptr) {
                hook->after_forward();
            }
            const auto blocks_done = std::chrono::steady_clock::now();
            if (last_round) {
                // The hidden states after the last block, before the heads change them.
                if (run_audio) {
                    write_output(transformer.audio(), "chain_audio");
                }
                write_output(transformer.video(), "chain_video");
            }
            const auto heads_start = std::chrono::steady_clock::now();
            runtime::CommandBuffer output = gpu.begin("transformer output");
            transformer.encode_output(output, video_rows, audio_rows);
            gpu.wait(gpu.commit(output));
            const auto done = std::chrono::steady_clock::now();
            report.forward_wall_seconds.push_back(
                std::chrono::duration<double>((blocks_done - start) + (done - heads_start))
                    .count());
            double gpu_seconds = 0.0;
            for (const runtime::CommitTiming& timing : gpu.take_timings()) {
                const double seconds = timing.gpu_end - timing.gpu_start;
                gpu_seconds += seconds;
                if (!last_round) {
                    continue;
                }
                if (timing.label == "transformer forward step") {
                    report.forward_step_seconds = seconds;
                } else if (timing.label == "transformer output") {
                    report.output_seconds = seconds;
                } else if (timing.label.starts_with("transformer forward block ")) {
                    report.forward_block_seconds.push_back(seconds);
                } else if (timing.label == "bind transformer block" ||
                           timing.label == "adapter fusion") {
                    report.forward_bind_seconds += seconds;
                }
            }
            report.forward_gpu_seconds.push_back(gpu_seconds);
            if (streamed) {
                const ltx2::StreamedBindReport& after = streamed->report();
                report.forward_read_seconds.push_back(after.read_seconds - before.read_seconds);
                report.forward_wait_seconds.push_back(after.wait_seconds - before.wait_seconds);
                report.forward_bind_host_seconds.push_back(after.bind_seconds -
                                                           before.bind_seconds);
            }
            if (last_round && request.profile) {
                gpu.set_dispatch_timing(false);
                // Timings come in commit order, each command buffer's in dispatch order.
                std::uint64_t commit = ~std::uint64_t{0};
                std::size_t position = 0;
                for (const runtime::DispatchTiming& timing : gpu.take_dispatch_timings()) {
                    position = timing.commit == commit ? position + 1 : 0;
                    commit = timing.commit;
                    if (timing.command_buffer.starts_with("transformer forward block ")) {
                        auto at = std::find_if(
                            report.block_profile.begin(), report.block_profile.end(),
                            [&](const TransformerBlockProfileEntry& e) {
                                return e.position == position && e.pipeline == timing.pipeline;
                            });
                        if (at == report.block_profile.end()) {
                            report.block_profile.push_back({position, timing.pipeline, 0, 0.0});
                            at = report.block_profile.end() - 1;
                        }
                        at->dispatches += 1;
                        at->gpu_seconds += timing.seconds;
                    }
                    auto entry = std::find_if(report.profile.begin(), report.profile.end(),
                                              [&](const TransformerProfileEntry& e) {
                                                  return e.pipeline == timing.pipeline;
                                              });
                    if (entry == report.profile.end()) {
                        report.profile.push_back({timing.pipeline, 0, 0.0});
                        entry = report.profile.end() - 1;
                    }
                    entry->dispatches += 1;
                    entry->gpu_seconds += timing.seconds;
                }
                std::sort(report.profile.begin(), report.profile.end(),
                          [](const TransformerProfileEntry& a, const TransformerProfileEntry& b) {
                              return a.gpu_seconds > b.gpu_seconds;
                          });
                std::sort(
                    report.block_profile.begin(), report.block_profile.end(),
                    [](const TransformerBlockProfileEntry& a,
                       const TransformerBlockProfileEntry& b) { return a.position < b.position; });
            }
        }
        if (run_audio) {
            write_output(audio_rows, "forward_audio");
        }
        write_output(video_rows, "forward_video");
        if (streamed) {
            report.block_read_seconds = streamed->report().read_seconds;
            report.block_wait_seconds = streamed->report().wait_seconds;
            report.block_bind_seconds = streamed->report().bind_seconds;
        }
    }
    report.weight_bytes = weights.bytes();

    if (request.heads) {
        copy_into(input, tensor(input, "head_video", {video_tokens, config.video.dim}),
                  transformer.video());
        if (run_audio) {
            copy_into(input, tensor(input, "head_audio", {audio_tokens, config.audio.dim}),
                      transformer.audio());
        }
        run_heads("transformer heads", "head");
    }
    writer.finish();
    report.run_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    for (const runtime::CommitTiming& timing : gpu.take_timings()) {
        if (timing.label == "transformer heads") {
            report.head_seconds = timing.gpu_end - timing.gpu_start;
        }
    }
    gpu.set_timing(false);
    report.peak_footprint = runtime::process_footprint().peak;
    return report;
}

}  // namespace kinomtl::dev
