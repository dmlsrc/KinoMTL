#include "dev/text_runs.hpp"

#include <cstddef>
#include <cstring>
#include <map>
#include <optional>
#include <span>

#include "engine/kernels/product.hpp"
#include "engine/models/ltx2/gemma.hpp"
#include "engine/models/ltx2/model_files.hpp"
#include "engine/models/ltx2/prompt.hpp"
#include "engine/models/ltx2/stations.hpp"
#include "engine/runtime/clock.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/process.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/text/tokenizer.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/model_files.hpp"

namespace kinomtl::dev {

namespace {

using runtime::Clock;
using runtime::seconds_since;

constexpr Require require("text run: ");

}  // namespace

TokenizeRunReport run_tokenize(const TokenizeRunRequest& request) {
    require(!std::filesystem::exists(request.output), request.output.string() + " already exists");
    const runtime::SafetensorsFile input(request.input);
    TokenizeRunReport report;
    const auto derive_start = Clock::now();
    const text::GemmaTokenizer tokenizer(
        text::derive_tokenizer(text::load_tokenizer_json(request.source)));
    report.derive_seconds = seconds_since(derive_start);

    const auto encode_start = Clock::now();
    std::map<std::string, std::vector<std::int32_t>> ids;
    for (const runtime::TensorInfo& tensor : input.tensors()) {
        if (!tensor.name.starts_with("prompt_")) {
            continue;
        }
        require(tensor.dtype == runtime::DType::u8 && tensor.shape.size() == 1,
                tensor.name + " must be U8 [bytes]");
        const std::span<const std::byte> bytes = input.bytes(tensor);
        const std::string prompt(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        const std::vector<int> encoded = tokenizer.encode(prompt, request.max_length);
        ids["ids_" + tensor.name.substr(7)] =
            std::vector<std::int32_t>(encoded.begin(), encoded.end());
    }
    report.encode_seconds = seconds_since(encode_start);
    require(!ids.empty(), request.input.string() + " holds no prompt_ tensor");
    report.prompts = ids.size();

    std::vector<runtime::TensorData> tensors;
    for (const auto& [name, values] : ids) {
        tensors.push_back({name,
                           runtime::DType::i32,
                           {static_cast<std::int64_t>(values.size())},
                           std::as_bytes(std::span(values))});
    }
    runtime::write_safetensors(request.output, request.leftovers, tensors,
                               {{"max_length", std::to_string(request.max_length)}});
    return report;
}

namespace {

std::string two_digits(int value) { return (value < 10 ? "0" : "") + std::to_string(value); }

// A float tensor of the input, any of F32, F16 and BF16, into a view of the hidden type.
void copy_state(const runtime::SafetensorsFile& input, const std::string& name,
                const runtime::TensorView& destination) {
    const runtime::TensorInfo& info = input.tensor(name);
    require(info.shape.size() == 2 && info.shape[0] == destination.dim(0) &&
                info.shape[1] == destination.dim(1),
            name + " must be [" + std::to_string(destination.dim(0)) + ", " +
                std::to_string(destination.dim(1)) + "]");
    const runtime::TensorView source =
        runtime::TensorView::dense(info.dtype, std::span<const std::int64_t>(info.shape), 0,
                                   runtime::HostBytes(input.bytes(info)));
    const std::vector<float> values = runtime::read_floats(source);
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (destination.dtype == runtime::DType::f32) {
            destination.host.store<float>(i, values[i]);
        } else {
            destination.host.store<_Float16>(i, static_cast<_Float16>(values[i]));
        }
    }
}

std::span<const std::byte> bytes_of(const runtime::TensorView& view) {
    return view.host.subspan(0, view.nbytes()).read();
}

}  // namespace

std::vector<int> tokenize_prompt(const std::filesystem::path& source, const std::string& prompt,
                                 std::size_t max_length) {
    const text::GemmaTokenizer tokenizer(text::derive_tokenizer(text::load_tokenizer_json(source)));
    return tokenizer.encode(prompt, max_length);
}

GemmaRunReport run_gemma(const GemmaRunRequest& request) {
    require(!std::filesystem::exists(request.output), request.output.string() + " already exists");
    const ltx2::GemmaFiles files(request.gemma);
    const ltx2::GemmaConfig config = request.generation == ltx2::ModelGeneration::ltx23
                                         ? ltx2::GemmaConfig::ltx23(files)
                                         : ltx2::GemmaConfig::ltx25(files);
    std::optional<runtime::SafetensorsFile> input;
    if (!request.input.empty()) {
        input.emplace(request.input);
    }
    GemmaRunReport report;
    std::vector<int> ids;
    std::int64_t tokens = 0;
    if (request.layers.empty()) {
        if (request.prompt) {
            ids = tokenize_prompt(request.gemma, *request.prompt, request.max_length);
        } else {
            require(input.has_value(), "a forward needs a prompt or the input's ids");
            const runtime::TensorInfo& info = input->tensor("ids");
            require(info.dtype == runtime::DType::i32 && info.shape.size() == 1,
                    "ids must be I32 [tokens]");
            const std::span<const std::byte> raw = input->bytes(info);
            ids.resize(raw.size() / 4);
            runtime::HostBytes(std::as_writable_bytes(std::span(ids))).copy_from(raw);
        }
        tokens = static_cast<std::int64_t>(ids.size());
    } else {
        require(input.has_value(), "layers run from the input's states");
        const runtime::TensorInfo& first = input->tensor("state_" + two_digits(request.layers[0]));
        require(first.shape.size() == 2, "the input states must be [tokens, hidden]");
        tokens = first.shape[0];
    }
    report.tokens = tokens;

    runtime::Gpu gpu;
    const kernels::ProductKernels kernels(gpu);
    ltx2::Gemma gemma(gpu, kernels, files, config, tokens,
                      {.hidden_states = request.hidden_states});
    std::vector<runtime::TensorData> tensors;
    std::vector<std::vector<std::byte>> layer_outputs;
    if (request.layers.empty()) {
        report.forward = gemma.forward(ids);
        const runtime::TensorView states = gemma.states(tokens);
        tensors.push_back({"states",
                           states.dtype,
                           {states.dim(0), states.dim(1), states.dim(2)},
                           bytes_of(states)});
        tensors.push_back({"ids", runtime::DType::i32, {tokens}, std::as_bytes(std::span(ids))});
    } else {
        const auto start = Clock::now();
        for (const int layer : request.layers) {
            require(layer >= 0 && layer < config.layers, "layer " + std::to_string(layer) +
                                                             " is outside the " +
                                                             std::to_string(config.layers));
            copy_state(*input, "state_" + two_digits(layer), gemma.state(layer, tokens));
            gemma.run_layer(layer, tokens);
            const runtime::TensorView out = layer + 1 < config.layers
                                                ? gemma.state(layer + 1, tokens)
                                                : gemma.last_output(tokens);
            const std::span<const std::byte> bytes = bytes_of(out);
            layer_outputs.emplace_back(bytes.begin(), bytes.end());
            tensors.push_back({"layer_" + two_digits(layer),
                               out.dtype,
                               {tokens, config.hidden},
                               std::span(layer_outputs.back())});
        }
        report.layers_seconds = seconds_since(start);
    }
    runtime::write_safetensors(request.output, request.leftovers, tensors);
    report.peak_footprint = runtime::process_footprint().peak;
    return report;
}

namespace {

// The extents of a float tensor of the input, [extents] or [1, extents].
std::vector<std::int64_t> input_shape(const runtime::TensorInfo& info, std::size_t rank) {
    std::vector<std::int64_t> shape = info.shape;
    if (shape.size() == rank + 1 && shape[0] == 1) {
        shape.erase(shape.begin());
    }
    require(shape.size() == rank &&
                (info.dtype == runtime::DType::f32 || info.dtype == runtime::DType::f16 ||
                 info.dtype == runtime::DType::bf16),
            info.name + " must be F32, F16 or BF16 of rank " + std::to_string(rank) +
                ", with a leading axis of 1 or without");
    return shape;
}

// A float tensor of the input, viewed in place on the CPU.
runtime::TensorView input_view(const runtime::SafetensorsFile& input [[clang::lifetimebound]],
                               const runtime::TensorInfo& info, std::size_t rank) {
    return runtime::TensorView::dense(info.dtype, input_shape(info, rank), 0,
                                      runtime::HostBytes(input.bytes(info)));
}

// A float tensor of the input bound on the GPU, viewed as its extents.
runtime::TensorView input_view(const runtime::BoundTensor& bound, const runtime::TensorInfo& info,
                               std::size_t rank) {
    return runtime::TensorView::dense(info.dtype, input_shape(info, rank), bound.view.address,
                                      bound.view.host);
}

}  // namespace

TextRunReport run_text(const TextRunRequest& request) {
    require(!std::filesystem::exists(request.output), request.output.string() + " already exists");
    std::error_code error;
    require(!std::filesystem::is_directory(request.transformer, error),
            request.transformer.string() +
                " is a folder; the text connectors are read from a native file that holds them, an "
                "LTX-2.3 checkpoint or LTX-2.5's transformer file, not a Diffusers transformer "
                "folder");
    const runtime::SafetensorsFile transformer(request.transformer);
    TextRunReport report;
    runtime::Gpu gpu;
    const kernels::ProductKernels kernels(gpu);
    if (request.prompt) {
        const ltx2::EncodedPrompt encoded =
            ltx2::encode_prompt(gpu, kernels, request.gemma, transformer, *request.prompt,
                                request.max_length, request.hidden_states);
        report.tokens = encoded.report.tokens;
        report.prompt = encoded.report;
        const ltx2::TextContext& c = encoded.context;
        const std::int64_t video_width = static_cast<std::int64_t>(c.video.size()) / 2 / c.rows;
        const std::int64_t audio_width = static_cast<std::int64_t>(c.audio.size()) / 2 / c.rows;
        ltx2::write_text_station(request.output, request.leftovers,
                                 runtime::view(c.video, runtime::DType::f16, {c.rows, video_width}),
                                 runtime::view(c.audio, runtime::DType::f16, {c.rows, audio_width}),
                                 request.prompt, ltx2::transformer_generation(transformer),
                                 request.gemma);
        report.peak_footprint = runtime::process_footprint().peak;
        return report;
    }

    require(!request.input.empty(), "the text run needs a prompt or an input");
    const runtime::SafetensorsFile input(request.input);
    ltx2::TextEncoderConfig config = ltx2::TextEncoderConfig::ltx(transformer);
    // LTX-2.5's feature projection is in its Gemma 4 file, LTX-2.3's in its checkpoint.
    const bool ltx23 = ltx2::transformer_generation(transformer) == ltx2::ModelGeneration::ltx23;
    const ltx2::GemmaFiles gemma_files(request.gemma);
    config.gemma_states =
        (ltx23 ? ltx2::GemmaConfig::ltx23(gemma_files) : ltx2::GemmaConfig::ltx25(gemma_files))
            .states();
    const runtime::SafetensorsFile& projection_file =
        ltx23 ? transformer : gemma_files.shards().front();
    const runtime::TensorInfo* states_info = input.find("states");
    const std::int64_t video_width = config.video.dim, audio_width = config.audio.dim;
    std::vector<runtime::TensorData> extra;
    runtime::Buffer video_projection, audio_projection;
    std::optional<ltx2::TextContext> context;
    if (states_info != nullptr) {
        const runtime::TensorView source = input_view(input, *states_info, 3);
        report.tokens = source.dim(1);
        // The states in a shared buffer as F32, which the projection reads on the GPU.
        const std::vector<float> values = runtime::read_floats(source);
        runtime::Buffer states = gpu.new_buffer(values.size() * 4, runtime::Storage::shared,
                                                runtime::Residency::activations, "input states");
        states.bytes().copy_from(std::as_bytes(std::span(values)).first(values.size() * 4));
        ltx2::TextEncoder encoder(gpu, kernels, projection_file, transformer, config, report.tokens,
                                  {.stream = request.hidden_states});
        const auto projection = [&](runtime::Buffer& buffer, std::int64_t width) {
            buffer = gpu.new_buffer(static_cast<std::size_t>(report.tokens * width) * 4,
                                    runtime::Storage::shared, runtime::Residency::activations,
                                    "projection");
            return runtime::view(buffer, runtime::DType::f32, {report.tokens, width});
        };
        const runtime::TensorView video = projection(video_projection, video_width);
        const runtime::TensorView audio = projection(audio_projection, audio_width);
        encoder.project(runtime::view(states, runtime::DType::f32,
                                      {source.dim(0), source.dim(1), source.dim(2)}),
                        video, audio);
        const double project_seconds = encoder.report().encode_seconds;
        context = encoder.connect(video, audio);
        report.encoder = encoder.report();
        report.encoder.encode_seconds += project_seconds;
        extra = {{"video_projection",
                  runtime::DType::f32,
                  {report.tokens, video_width},
                  bytes_of(video)},
                 {"audio_projection",
                  runtime::DType::f32,
                  {report.tokens, audio_width},
                  bytes_of(audio)}};
    } else {
        // Bound on the GPU, which converts them into the connectors' streams.
        const runtime::TensorInfo& video_info = input.tensor("video_projection");
        const runtime::TensorInfo& audio_info = input.tensor("audio_projection");
        const runtime::BoundTensor video_bound(gpu, input, video_info);
        const runtime::BoundTensor audio_bound(gpu, input, audio_info);
        const runtime::TensorView video = input_view(video_bound, video_info, 2);
        const runtime::TensorView audio = input_view(audio_bound, audio_info, 2);
        report.tokens = video.dim(0);
        ltx2::TextEncoder encoder(gpu, kernels, projection_file, transformer, config, report.tokens,
                                  {.stream = request.hidden_states});
        context = encoder.connect(video, audio);
        report.encoder = encoder.report();
    }
    ltx2::write_text_station(
        request.output, request.leftovers,
        runtime::view(context->video, runtime::DType::f16, {context->rows, video_width}),
        runtime::view(context->audio, runtime::DType::f16, {context->rows, audio_width}),
        std::nullopt, ltx2::transformer_generation(transformer), request.gemma, extra);
    report.peak_footprint = runtime::process_footprint().peak;
    return report;
}

}  // namespace kinomtl::dev
