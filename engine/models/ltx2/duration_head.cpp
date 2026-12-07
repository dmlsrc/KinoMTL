#include "engine/models/ltx2/duration_head.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/kernels/values.hpp"
#include "engine/layers/linear.hpp"
#include "engine/layers/weights.hpp"
#include "engine/models/ltx2/kernels/duration.h"
#include "engine/models/ltx2/kernels/duration.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/json.hpp"
#include "kinomtl/text/write.hpp"

namespace kinomtl::ltx2 {

namespace {

using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Signal;
using runtime::Storage;
using runtime::TensorView;
using Kind = text::JsonValue::Kind;

constexpr Require require("LTX duration head: ");

// The tensor whose name finds the head's prefix, and the head's own name.
constexpr std::string_view kAnchor = "video_input_proj.weight";
constexpr std::string_view kHead = "duration_head.";

// The tensors the head reads, under its prefix.
constexpr std::string_view kTensors[] = {
    "attention_pooler.cross_attn.in_proj_bias",
    "attention_pooler.cross_attn.in_proj_weight",
    "attention_pooler.cross_attn.out_proj.bias",
    "attention_pooler.cross_attn.out_proj.weight",
    "attention_pooler.query_tokens",
    "audio_input_proj.bias",
    "audio_input_proj.weight",
    "audio_modality_emb",
    "mlp_hidden.bias",
    "mlp_hidden.weight",
    "mlp_out.bias",
    "mlp_out.weight",
    "video_input_proj.bias",
    "video_input_proj.weight",
    "video_modality_emb",
};

// The prefix of the file's one head: duration_head., or a name ending in .duration_head.
std::string head_prefix(const runtime::SafetensorsFile& file) {
    std::vector<std::string> prefixes;
    for (const runtime::TensorInfo& tensor : file.tensors()) {
        const std::string_view name = tensor.name;
        if (!name.ends_with(kAnchor)) {
            continue;
        }
        const std::string_view prefix = name.substr(0, name.size() - kAnchor.size());
        if (prefix == kHead || prefix.ends_with("." + std::string(kHead))) {
            prefixes.emplace_back(prefix);
        }
    }
    const std::string path = file.path().string();
    require(!prefixes.empty(), path + " holds no duration head: no tensor " + std::string(kHead) +
                                   std::string(kAnchor));
    if (prefixes.size() > 1) {
        throw Error("LTX duration head: " + path + " holds " + std::to_string(prefixes.size()) +
                    " duration heads, under " + prefixes[0] + " and " + prefixes[1]);
    }
    return prefixes.front();
}

// An integer setting of the file's config that must equal the tensors' `value`, when it is there.
void agree(const text::JsonValue& config, std::string_view name, std::int64_t value,
           const std::string& path) {
    const text::JsonValue* setting = config.find(name);
    if (setting == nullptr) {
        return;
    }
    require(setting->is(Kind::integer) && setting->integer() == value,
            path + ": the config's " + std::string(name) + " is not the tensors' " +
                std::to_string(value));
}

// The widths from the tensors' shapes; the heads from the config, else 4.
DurationHeadConfig head_config(const runtime::SafetensorsFile& file, const std::string& prefix) {
    const std::string path = file.path().string();
    const auto shape = [&](std::string_view name) {
        const runtime::TensorInfo* info = file.find(prefix + std::string(name));
        require(info != nullptr, path + " has no tensor " + prefix + std::string(name));
        require(info->shape.size() == 2,
                path + ": " + prefix + std::string(name) + " must be a matrix");
        return info->shape;
    };
    const std::vector<std::int64_t> video = shape("video_input_proj.weight");
    const std::vector<std::int64_t> audio = shape("audio_input_proj.weight");
    const std::vector<std::int64_t> hidden = shape("mlp_hidden.weight");
    const std::vector<std::int64_t> query = shape("attention_pooler.query_tokens");
    DurationHeadConfig c;
    c.width = video[0];
    c.video_width = video[1];
    c.audio_width = audio[1];
    c.hidden = hidden[0];
    require(query[0] == 1, path + ": the head has " + std::to_string(query[0]) +
                               " query tokens, and KinoMTL's takes one");
    const auto found = file.metadata().find("config");
    if (found != file.metadata().end()) {
        const text::JsonValue root = text::parse_json(std::as_bytes(std::span(found->second)));
        if (const text::JsonValue* t = root.find("transformer"); t != nullptr) {
            agree(*t, "cross_attention_dim", c.video_width, path);
            agree(*t, "audio_cross_attention_dim", c.audio_width, path);
        }
        if (const text::JsonValue* d = root.find("duration_head"); d != nullptr) {
            agree(*d, "pooler_hidden_dim", c.width, path);
            agree(*d, "num_queries", 1, path);
            agree(*d, "mlp_hidden_dim", c.hidden, path);
            if (const text::JsonValue* heads = d->find("num_pooler_heads"); heads != nullptr) {
                require(heads->is(Kind::integer) && heads->integer() > 0,
                        path + ": num_pooler_heads must be a positive integer");
                c.heads = heads->integer();
            }
        }
    }
    const std::int64_t threads = duration::kThreads;
    require(c.width >= 1 && c.width <= threads && c.hidden >= 1 && c.hidden <= threads,
            path + ": the head's widths, " + std::to_string(c.width) + " and " +
                std::to_string(c.hidden) + ", must be 1 to " + std::to_string(threads));
    require(c.width % c.heads == 0 && threads % (c.width / c.heads) == 0,
            path + ": " + std::to_string(c.heads) + " heads of a width of " +
                std::to_string(c.width) + " do not give a head width dividing " +
                std::to_string(threads));
    return c;
}

// A view's extents.
std::vector<std::int64_t> shape_of(const TensorView& view) {
    std::vector<std::int64_t> shape;
    for (int axis = 0; axis < view.rank; ++axis) {
        shape.push_back(view.dim(axis));
    }
    return shape;
}

// Rows [first, first + count) of a dense view's first axis.
TensorView rows_of(const TensorView& view, std::int64_t first, std::int64_t count) {
    std::vector<std::int64_t> shape = shape_of(view);
    const std::int64_t row = view.numel() / shape[0];
    shape[0] = count;
    const std::size_t size = runtime::dtype_size(view.dtype);
    const auto offset = static_cast<std::size_t>(first * row) * size;
    return TensorView::dense(
        view.dtype, shape, view.address + offset,
        view.host.size() == 0
            ? runtime::HostBytes()
            : view.host.subspan(offset, static_cast<std::size_t>(count * row) * size));
}

}  // namespace

// The head's layers and its small tensors in F32, with their kernels.
struct DurationHead::Parts {
    explicit Parts(runtime::Gpu& gpu) : kernels(gpu), values(gpu) {}

    DurationKernels kernels;
    kernels::ValueKernels values;
    std::optional<layers::Linear> video;        // the video projection
    std::optional<layers::Linear> audio;        // the audio projection
    std::optional<layers::Linear> keys_values;  // in_proj's key and value rows
    Buffer small;  // the query token, in_proj's query rows, the tail, the modality embeddings
    TensorView query;
    TensorView query_weight;
    TensorView query_bias;
    TensorView video_embedding;
    TensorView audio_embedding;
    DurationTail tail;
};

std::vector<std::function<void()>> DurationHead::pipeline_builds(
    runtime::Gpu& gpu, const kernels::ProductKernels& products,
    const runtime::SafetensorsFile& file, DType streams) {
    const DurationHeadConfig c = head_config(file, head_prefix(file));
    layers::Linear::Options options;
    options.weights = DType::f32;
    return {
        [&gpu] { const DurationKernels kernels(gpu); },
        [&gpu] { const kernels::ValueKernels values(gpu); },
        [&products, c, options, streams] {
            (void)layers::Linear::build_for(products, c.video_width, c.width, true, options,
                                            streams, DType::f32);
        },
        [&products, c, options, streams] {
            (void)layers::Linear::build_for(products, c.audio_width, c.width, true, options,
                                            streams, DType::f32);
        },
        [&products, c, options] {
            (void)layers::Linear::build_for(products, c.width, 2 * c.width, true, options,
                                            DType::f32, DType::f32);
        },
    };
}

DurationHead::DurationHead(runtime::Gpu& gpu, const kernels::ProductKernels& products,
                           const runtime::SafetensorsFile& file)
    : gpu_(&gpu), products_(&products), parts_(std::make_unique<Parts>(gpu)) {
    const std::string prefix = head_prefix(file);
    config_ = head_config(file, prefix);
    const DurationHeadConfig& c = config_;
    std::set<std::string> used;
    for (const std::string_view name : kTensors) {
        used.insert(prefix + std::string(name));
    }
    const std::vector<std::string> unexpected = runtime::unused_tensors(file, prefix, used);
    require(unexpected.empty(), file.path().string() + " has " + std::to_string(unexpected.size()) +
                                    " tensors under " + prefix +
                                    " the head does not use, such as " +
                                    (unexpected.empty() ? std::string() : unexpected.front()));

    runtime::FileStage stage(gpu, file, Residency::weights);
    stage.read([&](const runtime::TensorInfo& tensor) { return used.contains(tensor.name); });
    const auto tensor = [&](std::string_view name, std::initializer_list<std::int64_t> shape) {
        return layers::float_tensor(stage, prefix + std::string(name), shape);
    };
    const std::int64_t w = c.width, h = c.hidden;
    const TensorView video_weight = tensor("video_input_proj.weight", {w, c.video_width});
    const TensorView video_bias = tensor("video_input_proj.bias", {w});
    const TensorView audio_weight = tensor("audio_input_proj.weight", {w, c.audio_width});
    const TensorView audio_bias = tensor("audio_input_proj.bias", {w});
    const TensorView in_weight = tensor("attention_pooler.cross_attn.in_proj_weight", {3 * w, w});
    const TensorView in_bias = tensor("attention_pooler.cross_attn.in_proj_bias", {3 * w});
    // PyTorch's packed in_proj: the query's rows, then the key's, then the value's.
    const TensorView kv_weight = rows_of(in_weight, w, 2 * w);
    const TensorView kv_bias = rows_of(in_bias, w, 2 * w);
    layers::Linear::Options options;
    options.weights = DType::f32;
    Parts& p = *parts_;
    p.video.emplace(gpu, products, video_weight, &video_bias, options,
                    "duration head: video projection");
    p.audio.emplace(gpu, products, audio_weight, &audio_bias, options,
                    "duration head: audio projection");
    p.keys_values.emplace(gpu, products, kv_weight, &kv_bias, options,
                          "duration head: keys and values");

    // The small tensors, each widened to F32 in its own place.
    const std::pair<TensorView, TensorView*> small[] = {
        {tensor("attention_pooler.query_tokens", {1, w}), &p.query},
        {rows_of(in_weight, 0, w), &p.query_weight},
        {rows_of(in_bias, 0, w), &p.query_bias},
        {tensor("attention_pooler.cross_attn.out_proj.weight", {w, w}), &p.tail.out_weight},
        {tensor("attention_pooler.cross_attn.out_proj.bias", {w}), &p.tail.out_bias},
        {tensor("mlp_hidden.weight", {h, w}), &p.tail.hidden_weight},
        {tensor("mlp_hidden.bias", {h}), &p.tail.hidden_bias},
        {tensor("mlp_out.weight", {1, h}), &p.tail.last_weight},
        {tensor("mlp_out.bias", {1}), &p.tail.last_bias},
        {tensor("video_modality_emb", {w}), &p.video_embedding},
        {tensor("audio_modality_emb", {w}), &p.audio_embedding},
    };
    std::size_t elements = 0;
    for (const auto& [source, destination] : small) {
        elements += static_cast<std::size_t>(source.numel());
    }
    p.small = gpu.new_buffer(elements * sizeof(float), Storage::gpu_only, Residency::weights,
                             "duration head: small tensors");
    runtime::CommandBuffer commands = gpu.begin("duration head: weights");
    p.video->prepare(commands);
    p.audio->prepare(commands);
    p.keys_values->prepare(commands);
    std::size_t offset = 0;
    for (const auto& [source, destination] : small) {
        const TensorView widened = runtime::view(p.small, DType::f32, shape_of(source), offset);
        kernels::encode_map(p.values, commands, source, widened);
        // The kernels read the query token and the output's weight as vectors.
        *destination = source.rank == 2 && source.dim(0) == 1
                           ? runtime::view(p.small, DType::f32, {source.dim(1)}, offset)
                           : widened;
        offset += static_cast<std::size_t>(source.numel()) * sizeof(float);
    }
    gpu.wait(gpu.commit(commands));
}

DurationHead::~DurationHead() = default;

DurationPrediction DurationHead::predict(const TensorView& video, const TensorView& audio) {
    const DurationHeadConfig& c = config_;
    const auto check = [](const TensorView& stream, std::int64_t width, const char* what) {
        require((stream.dtype == DType::f16 || stream.dtype == DType::f32) && stream.rank == 2 &&
                    stream.is_dense() && stream.dim(0) >= 1 && stream.dim(1) == width &&
                    stream.address != 0,
                std::string(what) + " must be dense F16 or F32 [rows, " + std::to_string(width) +
                    "] on the GPU, not " + stream.describe());
    };
    // The video stream, unless the prediction reads the audio alone.
    const bool with_video = video.rank != 0;
    if (with_video) {
        check(video, c.video_width, "the video stream");
    }
    check(audio, c.audio_width, "the audio stream");
    const std::int64_t video_rows = with_video ? video.dim(0) : 0;
    const std::int64_t tokens = video_rows + audio.dim(0);
    require(tokens <= duration::kMaxTokens, "the streams' " + std::to_string(tokens) +
                                                " rows exceed the head's " +
                                                std::to_string(duration::kMaxTokens));
    Parts& p = *parts_;
    runtime::Gpu& gpu = *gpu_;
    const auto bytes = [](std::int64_t count) { return static_cast<std::size_t>(count) * 4; };
    const Buffer sequence = gpu.new_buffer(bytes(tokens * c.width), Storage::gpu_only,
                                           Residency::activations, "duration head: tokens");
    const Buffer keys_values =
        gpu.new_buffer(bytes(tokens * 2 * c.width), Storage::gpu_only, Residency::activations,
                       "duration head: keys, values");
    const Buffer pooled = gpu.new_buffer(bytes(c.width), Storage::gpu_only, Residency::activations,
                                         "duration head: pooled");
    const Buffer result =
        gpu.new_buffer(bytes(2), Storage::shared, Residency::activations, "duration head: result");
    const auto signal = [](const TensorView& stream) {
        return Signal{.dtype = stream.dtype,
                      .length = stream.dim(0),
                      .channels = stream.dim(1),
                      .address = stream.address,
                      .host = stream.host};
    };
    const Signal all = Signal::in(sequence, DType::f32, tokens, c.width);
    Signal video_tokens = all;
    video_tokens.length = video_rows;
    Signal audio_tokens = all;
    audio_tokens.length = tokens - video_rows;
    audio_tokens.address += static_cast<std::uint64_t>(bytes(video_rows * c.width));
    audio_tokens.host = {};
    const TensorView sequence_view = runtime::view(sequence, DType::f32, {tokens, c.width});

    runtime::CommandBuffer commands = gpu.begin("duration head");
    if (with_video) {
        p.video->encode(*products_, commands, signal(video), video_tokens);
    }
    p.audio->encode(*products_, commands, signal(audio), audio_tokens);
    if (with_video) {
        encode_add_rows(p.kernels, commands, sequence_view, p.video_embedding, 0, video_rows);
    }
    encode_add_rows(p.kernels, commands, sequence_view, p.audio_embedding, video_rows,
                    tokens - video_rows);
    p.keys_values->encode(*products_, commands, all,
                          Signal::in(keys_values, DType::f32, tokens, 2 * c.width));
    const TensorView pooled_view = runtime::view(pooled, DType::f32, {c.width});
    encode_pool(p.kernels, commands, p.query, p.query_weight, p.query_bias,
                runtime::view(keys_values, DType::f32, {tokens, 2 * c.width}), pooled_view,
                c.heads);
    encode_tail(p.kernels, commands, pooled_view, p.tail, runtime::view(result, DType::f32, {2}));
    gpu.wait(gpu.commit(commands));
    const DurationPrediction prediction{result.bytes().load<float>(0),
                                        result.bytes().load<float>(1)};
    require(std::isfinite(prediction.log_seconds) && std::isfinite(prediction.seconds) &&
                prediction.seconds > 0.0,
            "the prediction is not finite: its log is " + text::toml_float(prediction.log_seconds));
    return prediction;
}

DurationFrames duration_frames(double seconds, FrameRate rate, const DurationBounds& bounds) {
    require(std::isfinite(seconds) && seconds > 0.0,
            "a predicted duration must be finite and positive, not " + text::toml_float(seconds));
    require(rate.numerator > 0 && rate.denominator > 0, "the frame rate must be positive");
    const double fps = static_cast<double>(rate.numerator) / static_cast<double>(rate.denominator);
    require(std::isfinite(bounds.min_seconds) && std::isfinite(bounds.max_seconds) &&
                bounds.min_seconds > 0.0 && bounds.max_seconds >= bounds.min_seconds &&
                bounds.max_seconds * fps <= 1e15,
            "the duration bounds must be finite, positive and ordered, not " +
                text::toml_float(bounds.min_seconds) + " to " +
                text::toml_float(bounds.max_seconds) + " seconds");
    // Python's round: to nearest, ties to even, as nearbyint rounds in the default mode.
    const auto frames_at = [&](double at) { return std::nearbyint(at * fps); };
    const auto min_frames =
        std::max<std::int64_t>(1, static_cast<std::int64_t>(frames_at(bounds.min_seconds)));
    const auto max_frames = static_cast<std::int64_t>(frames_at(bounds.max_seconds));
    // max(min_frames, min(round(seconds * fps), max_frames)), as the reference clamps.
    const std::int64_t clamped = std::max(
        min_frames,
        static_cast<std::int64_t>(std::min(frames_at(seconds), static_cast<double>(max_frames))));
    constexpr std::int64_t kGrid = 8;
    DurationFrames out;
    out.frames = (clamped - 1) / kGrid * kGrid + 1;
    if (out.frames < min_frames) {
        const std::int64_t up = out.frames + kGrid;
        if (up <= max_frames) {
            out.frames = up;
        } else {
            out.outside = true;
            if (std::llabs(up - clamped) < std::llabs(out.frames - clamped)) {
                out.frames = up;
            }
        }
    }
    out.clamped = seconds < bounds.min_seconds || seconds > bounds.max_seconds;
    return out;
}

}  // namespace kinomtl::ltx2
