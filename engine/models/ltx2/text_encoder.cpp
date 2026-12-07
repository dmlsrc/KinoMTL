#include "engine/models/ltx2/text_encoder.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <set>
#include <span>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "engine/kernels/attention.hpp"
#include "engine/kernels/rope.hpp"
#include "engine/layers/linear.hpp"
#include "engine/layers/weights.hpp"
#include "engine/models/ltx2/kernels/gemma.hpp"
#include "engine/models/ltx2/kernels/modulation.hpp"
#include "engine/models/ltx2/rope_grid.hpp"
#include "engine/runtime/clock.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/json.hpp"
#include "kinomtl/text/unicode.hpp"

namespace kinomtl::ltx2 {

namespace {

using layers::float_tensor;
using layers::Linear;
using layers::load_linear;
using runtime::Buffer;
using runtime::Clock;
using runtime::DType;
using runtime::FileStage;
using runtime::seconds_since;
using runtime::Signal;
using runtime::TensorInfo;
using runtime::TensorView;

// The feature projection's epsilon, fixed whatever norm_eps says.
constexpr float kFeatureEps = 1e-6f;

constexpr Require require("text encoder: ");

// The transformer config's settings, or the defaults where it has none.
int int_setting(const text::JsonValue& config, std::string_view name, int fallback) {
    const text::JsonValue* value = config.find(name);
    if (value == nullptr) {
        return fallback;
    }
    require(value->is(text::JsonValue::Kind::integer) && value->integer() > 0 &&
                value->integer() <= (1 << 20),
            std::string(name) + " must be a positive integer");
    return static_cast<int>(value->integer());
}

double float_setting(const text::JsonValue& config, std::string_view name, double fallback) {
    const text::JsonValue* value = config.find(name);
    if (value == nullptr) {
        return fallback;
    }
    require(value->is(text::JsonValue::Kind::integer) || value->is(text::JsonValue::Kind::real),
            std::string(name) + " must be numeric");
    // Neither NaN nor Infinity is a usable connector setting.
    require(std::isfinite(value->real()), std::string(name) + " must be finite");
    return value->real();
}

bool bool_setting(const text::JsonValue& config, std::string_view name, bool fallback) {
    const text::JsonValue* value = config.find(name);
    if (value == nullptr) {
        return fallback;
    }
    require(value->is(text::JsonValue::Kind::boolean), std::string(name) + " must be a boolean");
    return value->boolean();
}

// A text setting, or the default; anything but a string reads as empty, which matches nothing.
std::string text_setting(const text::JsonValue& config, std::string_view name,
                         std::string_view fallback) {
    const text::JsonValue* value = config.find(name);
    if (value == nullptr) {
        return std::string(fallback);
    }
    return value->is(text::JsonValue::Kind::string) ? value->string() : std::string();
}

}  // namespace

TextEncoderConfig TextEncoderConfig::ltx(const runtime::SafetensorsFile& transformer) {
    const std::string file = transformer.path().string();
    const auto found = transformer.metadata().find("config");
    require(found != transformer.metadata().end(), file + ": checkpoint metadata has no config");
    const text::JsonValue root = text::parse_json(std::as_bytes(std::span(found->second)));
    const text::JsonValue* t = root.find("transformer");
    require(t != nullptr && t->is(text::JsonValue::Kind::object),
            file + ": checkpoint has no transformer config");
    const text::JsonValue& s = *t;
    require(text::ascii_lower(text_setting(s, "rope_type", "split")) == "split",
            "only split connector RoPE is supported");
    require(text::ascii_lower(text_setting(s, "frequencies_precision", "float64")) == "float64",
            "only connector RoPE frequencies computed in float64 are supported");
    // Settings of LTX variants this encoder does not run.
    for (const auto& [name, value] : {std::pair{"use_embeddings_connector", true},
                                      std::pair{"caption_proj_before_connector", true},
                                      std::pair{"connector_norm_output", true},
                                      std::pair{"connector_apply_gated_attention", true},
                                      std::pair{"connector_ff_bias", true}}) {
        require(bool_setting(s, name, value) == value, std::string("only checkpoints with ") +
                                                           name + " " + (value ? "true" : "false") +
                                                           " are supported");
    }

    TextEncoderConfig c;
    c.gemma_hidden = int_setting(s, "caption_channels", 3840);
    c.video.dim = int_setting(s, "cross_attention_dim", 4096);
    c.audio.dim = int_setting(s, "audio_cross_attention_dim", 2048);
    c.video.heads = int_setting(s, "connector_num_attention_heads", 32);
    c.video.head_dim = int_setting(s, "connector_attention_head_dim", 128);
    c.audio.heads = int_setting(s, "audio_connector_num_attention_heads", c.video.heads);
    c.audio.head_dim =
        int_setting(s, "audio_connector_attention_head_dim",
                    s.find("connector_attention_head_dim") != nullptr ? c.video.head_dim : 64);
    c.video.blocks = int_setting(s, "connector_num_layers", 8);
    c.audio.blocks = int_setting(s, "audio_connector_num_layers", c.video.blocks);
    c.video.registers = c.audio.registers =
        int_setting(s, "connector_num_learnable_registers", 128);
    c.theta = float_setting(s, "positional_embedding_theta", 10000.0);
    c.eps = static_cast<float>(float_setting(s, "norm_eps", 1e-6));
    if (const text::JsonValue* max = s.find("connector_positional_embedding_max_pos")) {
        require(max->is(text::JsonValue::Kind::array) && max->array().size() == 1 &&
                    max->array()[0].is(text::JsonValue::Kind::integer) &&
                    max->array()[0].integer() > 0 && max->array()[0].integer() <= (1 << 20),
                "connector_positional_embedding_max_pos must be one positive integer, for the "
                "connectors' one position axis");
        c.max_position = static_cast<int>(max->array()[0].integer());
    }
    require(c.theta > 1.0 && std::isfinite(c.theta) && c.eps > 0.0f && std::isfinite(c.eps),
            "positional_embedding_theta and norm_eps must be positive and finite");
    c.video.prefix = "model.diffusion_model.video_embeddings_connector.";
    c.audio.prefix = "model.diffusion_model.audio_embeddings_connector.";

    for (const ConnectorConfig* connector : {&c.video, &c.audio}) {
        const std::string& p = connector->prefix;
        require(connector->heads * connector->head_dim == connector->dim,
                p + ": heads of " + std::to_string(connector->head_dim) +
                    " features must make up its width " + std::to_string(connector->dim));
        const TensorInfo* registers = transformer.find(p + "learnable_registers");
        require(
            registers != nullptr &&
                registers->shape == std::vector<std::int64_t>{connector->registers, connector->dim},
            p + "learnable_registers must be [" + std::to_string(connector->registers) + ", " +
                std::to_string(connector->dim) + "]");
        std::set<int> blocks;
        const std::string blocks_prefix = p + "transformer_1d_blocks.";
        for (const TensorInfo& info : transformer.tensors()) {
            if (std::string_view(info.name).starts_with(blocks_prefix)) {
                blocks.insert(std::stoi(info.name.substr(blocks_prefix.size())));
            }
        }
        require(static_cast<int>(blocks.size()) == connector->blocks && *blocks.begin() == 0 &&
                    *blocks.rbegin() == connector->blocks - 1,
                p + ": the checkpoint's blocks are not the " + std::to_string(connector->blocks) +
                    " its config names");
    }
    return c;
}

namespace {

// Each projection half's weight reads Gemma's states as transposed column blocks, one a state.
Linear::Options projection_options(const TextEncoderConfig& c) {
    return {Linear::Layout::nk_blocked, c.gemma_states};
}

}  // namespace

struct TextEncoder::Projection {
    // The features of the 188,160-wide input, Gemma's 49 states of 3,840, which each half's weight
    // reads as 49 transposed column blocks, one by each tap.
    Projection(runtime::Gpu& gpu, const TextEncoderConfig& c, std::int64_t max_tokens)
        : width(static_cast<std::int64_t>(c.gemma_hidden) * c.gemma_states),
          from_f32(gpu, c.gemma_hidden, DType::f32),
          from_f16(gpu, c.gemma_hidden, DType::f16),
          inverse(
              runtime::shared_buffer(gpu, static_cast<std::size_t>(c.gemma_states * max_tokens) * 4,
                                     runtime::Residency::activations, "projection inverse RMS")),
          video_features(
              runtime::shared_buffer(gpu, static_cast<std::size_t>(max_tokens * width) * 2,
                                     runtime::Residency::activations, "projection video features")),
          audio_features(runtime::shared_buffer(
              gpu, static_cast<std::size_t>(max_tokens * width) * 2,
              runtime::Residency::activations, "projection audio features")) {}

    std::int64_t width;
    GemmaFeatures from_f32, from_f16;
    Buffer inverse;                         // F32 [states * tokens]
    Buffer video_features, audio_features;  // FP16 [tokens, width]
};

struct TextEncoder::Connector {
    // One block's weights, bound from a stage that holds its tensors.
    struct Block {
        // A 16,384-wide output reads its weight as the checkpoint stores it, transposed, and a
        // 16,384-wide input reads four transposed column blocks, as the transformer's video
        // feed-forward does; narrower products read [K][N].
        Block(runtime::Gpu& gpu, const kernels::ProductKernels& kernels, const FileStage& stage,
              const ConnectorConfig& c, int index)
            : to_q(linear(gpu, kernels, stage, c, index, "attn1.to_q", c.dim, c.dim)),
              to_k(linear(gpu, kernels, stage, c, index, "attn1.to_k", c.dim, c.dim)),
              to_v(linear(gpu, kernels, stage, c, index, "attn1.to_v", c.dim, c.dim)),
              to_out(linear(gpu, kernels, stage, c, index, "attn1.to_out.0", c.dim, c.dim)),
              to_gate_logits(
                  linear(gpu, kernels, stage, c, index, "attn1.to_gate_logits", c.heads, c.dim)),
              ff_in(linear(gpu, kernels, stage, c, index, "ff.net.0.proj", 4 * std::int64_t{c.dim},
                           c.dim, ff_in_options(c))),
              ff_out(linear(gpu, kernels, stage, c, index, "ff.net.2", c.dim,
                            4 * std::int64_t{c.dim}, ff_out_options(c))),
              q_norm_source(float_tensor(stage, name(c, index, "attn1.q_norm.weight"), {c.dim})),
              k_norm_source(float_tensor(stage, name(c, index, "attn1.k_norm.weight"), {c.dim})),
              q_norm(norm_buffer(gpu, c, name(c, index, "attn1.q_norm"))),
              k_norm(norm_buffer(gpu, c, name(c, index, "attn1.k_norm"))) {}

        static Linear::Options ff_in_options(const ConnectorConfig& c) {
            return c.dim >= 4096 ? Linear::Options{Linear::Layout::nk, 1} : Linear::Options{};
        }
        static Linear::Options ff_out_options(const ConnectorConfig& c) {
            return c.dim >= 4096 ? Linear::Options{Linear::Layout::nk_blocked, 4}
                                 : Linear::Options{};
        }

        static Buffer norm_buffer(runtime::Gpu& gpu, const ConnectorConfig& c,
                                  const std::string& label) {
            return runtime::shared_buffer(gpu, static_cast<std::size_t>(c.dim) * 2,
                                          runtime::Residency::weights, label);
        }

        static std::string name(const ConnectorConfig& c, int index, const std::string& rest) {
            return c.prefix + "transformer_1d_blocks." + std::to_string(index) + "." + rest;
        }
        static Linear linear(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                             const FileStage& stage, const ConnectorConfig& c, int index,
                             const std::string& rest, std::int64_t out, std::int64_t in,
                             Linear::Options options = {}) {
            return load_linear(gpu, kernels, stage, name(c, index, rest), out, in, true, options);
        }
        std::array<const Linear*, 7> linears() const {
            return {&to_q, &to_k, &to_v, &to_out, &to_gate_logits, &ff_in, &ff_out};
        }

        // Encodes the norms' copies into FP16 and the linears' rearrangement; the stage must keep
        // the tensors until they complete.
        void prepare(runtime::CommandBuffer& commands, const kernels::ValueKernels& values,
                     const ConnectorConfig& c) const {
            kernels::encode_map(values, commands, q_norm_source,
                                runtime::view(q_norm, DType::f16, {c.dim}));
            kernels::encode_map(values, commands, k_norm_source,
                                runtime::view(k_norm, DType::f16, {c.dim}));
            for (const Linear* linear : linears()) {
                linear->prepare(commands);
            }
        }

        std::size_t bytes() const noexcept {
            std::size_t total = q_norm.size() + k_norm.size();
            for (const Linear* linear : linears()) {
                total += linear->weight_bytes();
            }
            return total;
        }

        Linear to_q, to_k, to_v, to_out, to_gate_logits, ff_in, ff_out;
        TensorView q_norm_source, k_norm_source;  // as the stage holds them
        Buffer q_norm, k_norm;                    // FP16 [dim], written as prepare() runs
    };

    Connector(runtime::Gpu& gpu, const ConnectorConfig& c, const TextEncoderConfig& encoder,
              DType stream_type)
        : config(c),
          rows(encoder.context_rows),
          type(stream_type),
          registers(runtime::shared_buffer(
              gpu,
              static_cast<std::size_t>(c.registers) * static_cast<std::size_t>(c.dim) *
                  dtype_size(stream_type),
              runtime::Residency::weights, c.prefix + "learnable_registers")),
          norm(gpu, c.dim, stream_type, DType::f16),
          rope(gpu, c.heads, c.head_dim, 1),
          attention(gpu, c.heads, c.head_dim),
          gate(gpu) {
        const auto activation = [&](DType dtype, std::int64_t columns, const char* what) {
            return runtime::shared_buffer(
                gpu, static_cast<std::size_t>(rows * columns) * dtype_size(dtype),
                runtime::Residency::activations, c.prefix + what);
        };
        stream = activation(type, c.dim, "stream");
        normalized = activation(DType::f16, c.dim, "normalized");
        q = activation(DType::f16, c.dim, "queries");
        k = activation(DType::f16, c.dim, "keys");
        v = activation(DType::f16, c.dim, "values");
        attended = activation(DType::f16, c.dim, "attended");
        logits = activation(DType::f16, c.heads, "gate logits");
        hidden = activation(DType::f16, 4 * std::int64_t{c.dim}, "feed-forward");
        unit = runtime::shared_buffer(gpu, static_cast<std::size_t>(c.dim) * 4,
                                      runtime::Residency::activations, c.prefix + "unit weight");
        for (int i = 0; i < c.dim; ++i) {
            unit.bytes().store<float>(static_cast<std::size_t>(i), 1.0f);
        }
        // Row r's one position, 2 r / max_position - 1 as LTX scales it, exact in F32 below
        // 2^24, and the split RoPE frequencies over the whole width, every pair turning.
        positions = runtime::shared_buffer(gpu, static_cast<std::size_t>(rows) * 4,
                                           runtime::Residency::activations, c.prefix + "positions");
        for (std::int64_t r = 0; r < rows; ++r) {
            positions.bytes().store<float>(
                r, static_cast<float>(r) / static_cast<float>(encoder.max_position) * 2.0f - 1.0f);
        }
        const RopeGrid frequencies = split_rope_grid(c.dim, 1, encoder.theta);
        require(frequencies.padding == 0 &&
                    frequencies.frequencies.size() == static_cast<std::size_t>(c.dim / 2),
                c.prefix + ": the split RoPE grid must turn every pair");
        grid = runtime::shared_buffer(gpu, frequencies.frequencies.size() * 4,
                                      runtime::Residency::activations, c.prefix + "RoPE grid");
        grid.bytes().copy_from(std::as_bytes(std::span(frequencies.frequencies))
                                   .first(frequencies.frequencies.size() * 4));
    }

    // Encodes the registers' copy from `source`, as a stage holds them, into the stream's type.
    void prepare_registers(runtime::CommandBuffer& commands, const kernels::ValueKernels& values,
                           const TensorView& source) const {
        kernels::encode_map(values, commands, source,
                            runtime::view(registers, type, {config.registers, config.dim}));
    }

    // Encodes rows [tokens, rows) of the stream: the registers tiled over every row from row 0
    // and taken from row `tokens` on, gathered on the GPU.
    void fill_registers(runtime::CommandBuffer& commands, const kernels::ValueKernels& values,
                        std::int64_t tokens) const {
        if (tokens >= rows) {
            return;
        }
        std::vector<std::uint32_t> sources(static_cast<std::size_t>(rows - tokens));
        for (std::int64_t r = tokens; r < rows; ++r) {
            sources[static_cast<std::size_t>(r - tokens)] =
                static_cast<std::uint32_t>(r % config.registers);
        }
        const std::size_t row_bytes = static_cast<std::size_t>(config.dim) * dtype_size(type);
        kernels::encode_map(values, commands,
                            runtime::view(registers, type, {config.registers, config.dim}),
                            runtime::view(stream, type, {rows - tokens, config.dim},
                                          static_cast<std::size_t>(tokens) * row_bytes),
                            {}, sources);
    }

    // One block over the stream, both norms unweighted, with n = rms_norm(x):
    //   x += to_out(gates * attention(rope(q_norm(to_q(n))), rope(k_norm(to_k(n))), to_v(n)))
    //   x += ff.net.2(gelu(ff.net.0(rms_norm(x))))
    void encode_block(runtime::CommandBuffer& commands, const kernels::ProductKernels& kernels,
                      const Block& block, float eps) const {
        const std::int64_t dim = config.dim;
        const Signal x = Signal::in(stream, type, rows, dim);
        const Signal n = Signal::in(normalized, DType::f16, rows, dim);
        const Signal queries = Signal::in(q, DType::f16, rows, dim);
        const Signal keys = Signal::in(k, DType::f16, rows, dim);
        const Signal values = Signal::in(v, DType::f16, rows, dim);
        const Signal output = Signal::in(attended, DType::f16, rows, dim);
        const Signal gate_logits = Signal::in(logits, DType::f16, rows, config.heads);
        const Signal inner = Signal::in(hidden, DType::f16, rows, 4 * dim);
        const TensorView ones = runtime::view(unit, DType::f32, {dim});
        const kernels::RopeAngles angles{positions.gpu_address(), 1, grid.gpu_address(), 1, 0};
        norm.encode(commands, x.rows(), ones, n.rows(), eps);
        block.to_gate_logits.encode(kernels, commands, n, gate_logits);
        block.to_v.encode(kernels, commands, n, values);
        block.to_q.encode(kernels, commands, n, queries);
        rope.encode(commands, queries.rows(), runtime::view(block.q_norm, DType::f16, {dim}),
                    queries.rows(), angles, eps);
        block.to_k.encode(kernels, commands, n, keys);
        rope.encode(commands, keys.rows(), runtime::view(block.k_norm, DType::f16, {dim}),
                    keys.rows(), angles, eps);
        attention.encode(commands, queries.rows(), keys.rows(), values.rows(), output.rows());
        gate.encode(commands, output.rows(), gate_logits.rows(), output.rows(), config.heads,
                    config.head_dim);
        block.to_out.encode(kernels, commands, output, x, {.residual = &x});
        norm.encode(commands, x.rows(), ones, n.rows(), eps);
        block.ff_in.encode(kernels, commands, n, inner, {.gelu = true});
        block.ff_out.encode(kernels, commands, inner, x, {.residual = &x});
    }

    // Jobs that build the product pipelines encode_block runs for a connector of `config` whose
    // stream is `stream_type`, its blocks' layers bound or not, for runtime::run_concurrently.
    static std::vector<std::function<void()>> pipeline_builds(
        const kernels::ProductKernels& kernels, const ConnectorConfig& config, DType stream_type) {
        const std::int64_t dim = config.dim, inner = 4 * dim;
        const Linear::Options in_options = Block::ff_in_options(config);
        const Linear::Options out_options = Block::ff_out_options(config);
        const std::int64_t heads = config.heads;
        const Signal any;
        return {
            [&kernels, dim, heads] {
                (void)Linear::build_for(kernels, dim, heads, true, {}, DType::f16, DType::f16);
            },
            [&kernels, dim] {
                (void)Linear::build_for(kernels, dim, dim, true, {}, DType::f16, DType::f16);
            },
            [&kernels, dim, stream_type, any] {
                (void)Linear::build_for(kernels, dim, dim, true, {}, DType::f16, stream_type,
                                        {.residual = &any});
            },
            [&kernels, dim, inner, in_options] {
                (void)Linear::build_for(kernels, dim, inner, true, in_options, DType::f16,
                                        DType::f16, {.gelu = true});
            },
            [&kernels, dim, inner, stream_type, out_options, any] {
                (void)Linear::build_for(kernels, inner, dim, true, out_options, DType::f16,
                                        stream_type, {.residual = &any});
            },
        };
    }

    // The final unweighted norm of the stream into `out`, FP16 [rows, dim].
    void encode_final_norm(runtime::CommandBuffer& commands, const Buffer& out, float eps) const {
        const std::int64_t dim = config.dim;
        norm.encode(commands, Signal::in(stream, type, rows, dim).rows(),
                    runtime::view(unit, DType::f32, {dim}),
                    runtime::view(out, DType::f16, {rows, dim}), eps);
    }

    ConnectorConfig config;
    std::int64_t rows;
    DType type;        // the residual stream's
    Buffer registers;  // [registers, dim], in the stream's type, written at the encoder's making
    Buffer stream;     // [rows, dim], the residual stream
    Buffer normalized, q, k, v, attended, logits, hidden;  // FP16
    Buffer unit, positions, grid;                          // F32
    GemmaNorm norm;                                        // unweighted, through the unit weight
    kernels::RmsNormRope rope;
    kernels::DenseAttention attention;
    HeadGate gate;
};

std::vector<std::function<void()>> TextEncoder::product_builds(
    const kernels::ProductKernels& kernels, const TextEncoderConfig& config, DType stream) {
    const std::int64_t width = static_cast<std::int64_t>(config.gemma_hidden) * config.gemma_states;
    const Linear::Options options = projection_options(config);
    std::vector<std::function<void()>> builds;
    for (const ConnectorConfig* c : {&config.video, &config.audio}) {
        for (std::function<void()>& build : Connector::pipeline_builds(kernels, *c, stream)) {
            builds.push_back(std::move(build));
        }
        const std::int64_t dim = c->dim;
        builds.emplace_back([&kernels, width, dim, options, stream] {
            (void)Linear::build_for(kernels, width, dim, true, options, DType::f16, stream);
        });
    }
    return builds;
}

std::vector<std::function<void()>> TextEncoder::pipeline_builds(
    runtime::Gpu& gpu, const kernels::ProductKernels& kernels, const TextEncoderConfig& config,
    DType stream) {
    // The kernels the projection and the connectors make, as they make them; the value passes
    // are Gemma's too, which come first.
    const int hidden = config.gemma_hidden;
    std::vector<std::function<void()>> builds = {
        [&gpu, hidden] { const GemmaFeatures features(gpu, hidden, DType::f32); },
        [&gpu, hidden] { const GemmaFeatures features(gpu, hidden, DType::f16); },
        [&gpu] { const HeadGate gate(gpu); },
    };
    for (const ConnectorConfig& c : {config.video, config.audio}) {
        builds.emplace_back(
            [&gpu, c, stream] { const GemmaNorm norm(gpu, c.dim, stream, DType::f16); });
        builds.emplace_back(
            [&gpu, c] { const kernels::RmsNormRope rope(gpu, c.heads, c.head_dim, 1); });
        builds.emplace_back(
            [&gpu, c] { const kernels::DenseAttention attention(gpu, c.heads, c.head_dim); });
    }
    for (std::function<void()>& build : product_builds(kernels, config, stream)) {
        builds.push_back(std::move(build));
    }
    return builds;
}

TextEncoder::TextEncoder(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                         const runtime::SafetensorsFile& gemma,
                         const runtime::SafetensorsFile& transformer,
                         const TextEncoderConfig& config, std::int64_t max_tokens,
                         const TextEncoderOptions& options)
    : gpu_(&gpu),
      kernels_(&kernels),
      gemma_(gemma),
      transformer_(transformer),
      config_(config),
      max_tokens_(max_tokens),
      values_(std::make_unique<kernels::ValueKernels>(gpu)),
      finite_(std::make_unique<kernels::FiniteCheck>(gpu, *values_, 2)) {
    require(max_tokens > 0 && max_tokens <= config.context_rows,
            "the encoder takes 1 to " + std::to_string(config.context_rows) + " tokens");
    require(options.stream == DType::f32 || options.stream == DType::f16,
            "the connectors' streams are F32 or FP16, not " +
                std::string(runtime::dtype_name(options.stream)));
    const auto start = Clock::now();
    projection_ = std::make_unique<Projection>(gpu, config_, max_tokens);
    video_ = std::make_unique<Connector>(gpu, config_.video, config_, options.stream);
    audio_ = std::make_unique<Connector>(gpu, config_.audio, config_, options.stream);
    // The registers now, a few rows each; the projection's halves and the connectors' blocks as
    // each encoding reaches them.
    {
        FileStage stage(gpu, transformer_, runtime::Residency::weights);
        const auto registers = [](const ConnectorConfig& c) {
            return c.prefix + "learnable_registers";
        };
        stage.read([&](const TensorInfo& t) {
            return t.name == registers(config_.video) || t.name == registers(config_.audio);
        });
        runtime::CommandBuffer commands = gpu.begin("text encoder: the registers");
        for (const Connector* connector : {video_.get(), audio_.get()}) {
            const ConnectorConfig& c = connector->config;
            connector->prepare_registers(commands, *values_,
                                         float_tensor(stage, registers(c), {c.registers, c.dim}));
        }
        gpu.wait(gpu.commit(commands));
    }
    // The projection's and the connectors' product pipelines, building at once beside the
    // encoding's first reads: Metal compiles one it has not cached in about 0.3 s.
    builds_.emplace(product_builds(kernels, config_, options.stream));
    report_.bind_seconds = seconds_since(start);
}

TextEncoder::~TextEncoder() = default;

void TextEncoder::check_states(const TensorView& states) const {
    const TextEncoderConfig& c = config_;
    require((states.dtype == DType::f32 || states.dtype == DType::f16) && states.rank == 3 &&
                states.is_dense() && states.dim(0) == c.gemma_states &&
                states.dim(2) == c.gemma_hidden && states.dim(1) > 0 &&
                states.dim(1) <= max_tokens_,
            "the states must be dense F32 or F16 [" + std::to_string(c.gemma_states) + ", 1 to " +
                std::to_string(max_tokens_) + ", " + std::to_string(c.gemma_hidden) + "], not " +
                states.describe());
}

void TextEncoder::project_into_streams(const TensorView& states) {
    check_states(states);
    const TextEncoderConfig& c = config_;
    const std::int64_t tokens = states.dim(1);
    Projection& p = *projection_;
    // The factors sqrt(width / 3840) exactly, as PyTorch's FP32 opmath applies them; MLX rounds
    // each to the BF16 features' type first (the video's 1.0328 to 1.03125).
    const auto factor = [&](int width) {
        return static_cast<float>(std::sqrt(static_cast<double>(width) / c.gemma_hidden));
    };
    for (const auto& [connector, name, features] :
         {std::tuple{video_.get(), "video_aggregate_embed", &p.video_features},
          std::tuple{audio_.get(), "audio_aggregate_embed", &p.audio_features}}) {
        const auto bind_start = Clock::now();
        const std::string prefix = c.projection_prefix + name;
        FileStage stage(*gpu_, gemma_, runtime::Residency::weights);
        stage.read([&](const TensorInfo& t) {
            return std::string_view(t.name).starts_with(prefix + ".");
        });
        const Linear weight = load_linear(*gpu_, *kernels_, stage, prefix, connector->config.dim,
                                          p.width, true, projection_options(c));
        report_.weight_bytes += weight.weight_bytes();
        runtime::CommandBuffer commands = gpu_->begin("text encoder: projection");
        weight.prepare(commands);
        // The features first, both halves', with the video half's weight.
        if (connector == video_.get()) {
            (states.dtype == DType::f32 ? p.from_f32 : p.from_f16)
                .encode(commands, states,
                        runtime::view(p.inverse, DType::f32, {c.gemma_states * tokens}),
                        runtime::view(p.video_features, DType::f16, {tokens, p.width}),
                        runtime::view(p.audio_features, DType::f16, {tokens, p.width}), kFeatureEps,
                        factor(c.video.dim), factor(c.audio.dim));
        }
        // The product reads what the rearrangement writes.
        commands.barrier();
        report_.bind_seconds += seconds_since(bind_start);
        weight.encode(
            *kernels_, commands, Signal::in(*features, DType::f16, tokens, p.width),
            Signal::in(connector->stream, connector->type, tokens, connector->config.dim));
        // The half's stage and weight go once its product has run.
        gpu_->wait(gpu_->commit(commands));
    }
}

TextContext TextEncoder::run_connectors(std::int64_t tokens) {
    TextContext out;
    out.rows = config_.context_rows;
    const auto context = [&](const ConnectorConfig& c, const char* label) {
        return gpu_->new_buffer(static_cast<std::size_t>(out.rows * c.dim) * 2,
                                runtime::Storage::shared, runtime::Residency::activations, label);
    };
    out.video = context(config_.video, "text context video");
    out.audio = context(config_.audio, "text context audio");
    {
        runtime::CommandBuffer commands = gpu_->begin("text encoder: the registers' rows");
        video_->fill_registers(commands, *values_, tokens);
        audio_->fill_registers(commands, *values_, tokens);
        gpu_->commit(commands);
    }
    // Each connector's blocks, the video's then the audio's, as Gemma streams its layers: block
    // i + 1's tensors are read into one of two stages while the GPU runs block i, each block's
    // weights bound just ahead of its compute and released after it.
    struct Step {
        const Connector* connector;
        int block;
        const Buffer* out;
    };
    std::vector<Step> steps;
    for (const auto& [connector, context_out] :
         {std::pair{video_.get(), &out.video}, std::pair{audio_.get(), &out.audio}}) {
        for (int b = 0; b < connector->config.blocks; ++b) {
            steps.push_back({connector, b, context_out});
        }
    }
    std::array<std::unique_ptr<FileStage>, 2> stages;
    std::array<std::uint64_t, 2> pending{};
    std::array<std::unique_ptr<Connector::Block>, 2> bound;
    const auto read = [&](std::size_t index) {
        const auto start = Clock::now();
        const std::size_t slot = index % 2;
        if (pending[slot] != 0) {
            gpu_->wait(pending[slot]);
            pending[slot] = 0;
        }
        if (!stages[slot]) {
            stages[slot] =
                std::make_unique<FileStage>(*gpu_, transformer_, runtime::Residency::weights);
        }
        const Step& step = steps[index];
        const std::string prefix = Connector::Block::name(step.connector->config, step.block, "");
        stages[slot]->read(
            [&](const TensorInfo& t) { return std::string_view(t.name).starts_with(prefix); });
        report_.bind_seconds += seconds_since(start);
    };
    read(0);
    std::uint64_t last = 0;
    for (std::size_t i = 0; i < steps.size(); ++i) {
        const std::size_t slot = i % 2;
        const Step& step = steps[i];
        const ConnectorConfig& c = step.connector->config;
        const auto bind_start = Clock::now();
        // The block two before, whose compute has finished, goes before this one's storage comes.
        bound[slot].reset();
        bound[slot] =
            std::make_unique<Connector::Block>(*gpu_, *kernels_, *stages[slot], c, step.block);
        report_.weight_bytes += bound[slot]->bytes();
        runtime::CommandBuffer commands = gpu_->begin("text encoder: connector block");
        bound[slot]->prepare(commands, *values_, c);
        // The block's products read what the rearrangement writes.
        commands.barrier();
        report_.bind_seconds += seconds_since(bind_start);
        step.connector->encode_block(commands, *kernels_, *bound[slot], config_.eps);
        if (step.block + 1 == c.blocks) {
            step.connector->encode_final_norm(commands, *step.out, config_.eps);
        }
        if (i + 1 == steps.size()) {
            finite_->encode(commands,
                            runtime::view(out.video, DType::f16, {out.rows, config_.video.dim}), 0);
            finite_->encode(commands,
                            runtime::view(out.audio, DType::f16, {out.rows, config_.audio.dim}), 1);
        }
        last = gpu_->commit(commands);
        pending[slot] = last;
        if (i + 1 < steps.size()) {
            read(i + 1);
        }
    }
    gpu_->wait(last);
    require(!finite_->first(0) && !finite_->first(1), "a text context value is not finite");
    return out;
}

TextContext TextEncoder::encode(const TensorView& states) {
    const auto start = Clock::now();
    report_.weight_bytes = 0;
    project_into_streams(states);
    TextContext out = run_connectors(states.dim(1));
    report_.encode_seconds = seconds_since(start);
    return out;
}

void TextEncoder::project(const TensorView& states, const TensorView& video,
                          const TensorView& audio) {
    const auto start = Clock::now();
    report_.weight_bytes = 0;
    check_states(states);
    const std::int64_t tokens = states.dim(1);
    for (const auto& [view, connector] :
         {std::pair{&video, video_.get()}, std::pair{&audio, audio_.get()}}) {
        const int dim = connector->config.dim;
        require(view->dtype == DType::f32 && view->rank == 2 && view->is_dense() &&
                    view->dim(0) == tokens && view->dim(1) == dim && view->address != 0,
                "a projection output must be F32 [" + std::to_string(tokens) + ", " +
                    std::to_string(dim) + "] on the GPU, not " + view->describe());
    }
    project_into_streams(states);
    runtime::CommandBuffer commands = gpu_->begin("text encoder: the projection's outputs");
    for (const auto& [view, connector] :
         {std::pair{&video, video_.get()}, std::pair{&audio, audio_.get()}}) {
        const int dim = connector->config.dim;
        kernels::encode_map(*values_, commands,
                            runtime::view(connector->stream, connector->type, {tokens, dim}),
                            *view);
    }
    gpu_->wait(gpu_->commit(commands));
    report_.encode_seconds = seconds_since(start);
}

TextContext TextEncoder::connect(const TensorView& video, const TensorView& audio) {
    const auto start = Clock::now();
    report_.weight_bytes = 0;
    const std::int64_t tokens = video.rank == 2 ? video.dim(0) : 0;
    runtime::CommandBuffer commands = gpu_->begin("text encoder: connector inputs");
    for (const auto& [view, connector] :
         {std::pair{&video, video_.get()}, std::pair{&audio, audio_.get()}}) {
        const int dim = connector->config.dim;
        require(view->rank == 2 && view->dim(0) == tokens && tokens > 0 && tokens <= max_tokens_ &&
                    view->dim(1) == dim && view->address != 0,
                "a connector input must be [1 to " + std::to_string(max_tokens_) + ", " +
                    std::to_string(dim) + "] on the GPU, with the other's rows, not " +
                    view->describe());
        kernels::encode_map(*values_, commands, *view,
                            runtime::view(connector->stream, connector->type, {tokens, dim}));
    }
    gpu_->commit(commands);
    TextContext out = run_connectors(tokens);
    report_.encode_seconds = seconds_since(start);
    return out;
}

}  // namespace kinomtl::ltx2
