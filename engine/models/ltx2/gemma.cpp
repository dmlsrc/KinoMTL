#include "engine/models/ltx2/gemma.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <set>
#include <span>
#include <string_view>
#include <system_error>
#include <vector>

#include "engine/kernels/rope.hpp"
#include "engine/layers/weights.hpp"
#include "engine/models/ltx2/kernels/gemma.hpp"
#include "engine/runtime/clock.hpp"
#include "kinomtl/error.hpp"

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

constexpr Require require("gemma: ");

// RoPE's inverse frequencies for heads of `dim` features: pair i turns at
// base^(-2 i / dim) / divisor for the first `active` pairs and not at all after, which is Gemma
// 4's proportional RoPE on its full-attention layers, and Gemma 3's linear scaling, the positions
// divided by `divisor`, on its; computed in double and narrowed. Dividing by a power of two
// commutes with the narrowing, so the angle is the scaled position's.
std::vector<float> inverse_frequencies(int dim, double base, int active, double divisor = 1.0) {
    std::vector<float> frequencies(static_cast<std::size_t>(dim / 2), 0.0f);
    for (int i = 0; i < active; ++i) {
        frequencies[static_cast<std::size_t>(i)] =
            static_cast<float>(1.0 / std::pow(base, 2.0 * i / dim) / divisor);
    }
    return frequencies;
}

// The vocabulary, widths, head counts and layers of the Gemma in `files` whose tensors start with
// config.prefix, every projection checked against them and against the generation's attention:
// a full-attention layer of a generation whose values are its keys has no value projection, every
// other layer has one.
GemmaConfig read_shapes(const GemmaFiles& files, GemmaConfig config) {
    const auto shape = [&](const std::string& name) {
        const TensorInfo* found = files.find(name);
        require(found != nullptr, files.location().string() + " has no tensor " + name);
        return found->shape;
    };
    const auto expect = [&](const std::string& name, std::vector<std::int64_t> wanted) {
        require(shape(name) == wanted, name + " is not the expected shape");
    };
    const std::vector<std::int64_t> embedding = shape(config.prefix + "embed_tokens.weight");
    require(embedding.size() == 2, "the embedding must be a matrix");
    config.vocab = static_cast<int>(embedding[0]);
    config.hidden = static_cast<int>(embedding[1]);
    std::set<int> layers;
    const std::string layers_prefix = config.prefix + "layers.";
    for (const runtime::SafetensorsFile& shard : files.shards()) {
        for (const TensorInfo& t : shard.tensors()) {
            if (std::string_view(t.name).starts_with(layers_prefix)) {
                layers.insert(std::stoi(t.name.substr(layers_prefix.size())));
            }
        }
    }
    require(!layers.empty() && *layers.begin() == 0 &&
                *layers.rbegin() == static_cast<int>(layers.size()) - 1,
            "the layers must be numbered from 0 without gaps");
    config.layers = static_cast<int>(layers.size());
    const std::int64_t h = config.hidden;
    // The heads' widths from their norms, the head counts from the projections, of the first
    // sliding layer and the first full-attention one.
    const auto rows = [&](const std::string& name) {
        const std::vector<std::int64_t> extents = shape(name);
        require(extents.size() == 2 && extents[1] == h,
                name + " must be a matrix of " + std::to_string(h) + " columns");
        return extents[0];
    };
    const auto width = [&](const std::string& name) {
        const std::vector<std::int64_t> extents = shape(name);
        require(extents.size() == 1 && extents[0] > 0, name + " must be a vector");
        return extents[0];
    };
    require(config.layers > 5, config.name + " has a full-attention layer every sixth");
    const std::string sliding = config.layer_prefix(0) + "self_attn.";
    const std::string global = config.layer_prefix(5) + "self_attn.";
    config.head_dim = static_cast<int>(width(sliding + "q_norm.weight"));
    config.global_head_dim = static_cast<int>(width(global + "q_norm.weight"));
    config.heads = static_cast<int>(rows(sliding + "q_proj.weight") / config.head_dim);
    config.kv_heads = static_cast<int>(rows(sliding + "k_proj.weight") / config.head_dim);
    config.global_kv_heads =
        static_cast<int>(rows(global + "k_proj.weight") / config.global_head_dim);
    config.intermediate = static_cast<int>(rows(config.layer_prefix(0) + "mlp.gate_proj.weight"));
    require(config.heads > 0 && config.kv_heads > 0 && config.global_kv_heads > 0 &&
                config.heads % config.kv_heads == 0 && config.heads % config.global_kv_heads == 0,
            "the key and value heads must divide the query heads");
    for (int layer = 0; layer < config.layers; ++layer) {
        const std::string p = config.layer_prefix(layer) + "self_attn.";
        const bool full = config.full_attention(layer);
        const std::int64_t dim = full ? config.global_head_dim : config.head_dim;
        const std::int64_t kv = full ? config.global_kv_heads : config.kv_heads;
        expect(p + "q_proj.weight", {config.heads * dim, h});
        expect(p + "k_proj.weight", {kv * dim, h});
        const bool values_from_keys = full && config.full_values_from_keys;
        require((files.find(p + "v_proj.weight") == nullptr) == values_from_keys,
                "layer " + std::to_string(layer) +
                    (values_from_keys ? " attends fully but has a value projection"
                                      : " has no value projection"));
    }
    expect(config.prefix + "norm.weight", {h});
    return config;
}

}  // namespace

GemmaFiles::GemmaFiles(const std::filesystem::path& location) : location_(location) {
    std::error_code error;
    if (std::filesystem::is_regular_file(location, error)) {
        require(location.extension() == ".safetensors",
                "a Gemma weight file must be .safetensors: " + location.string());
        shards_.emplace_back(location);
    } else {
        require(std::filesystem::is_directory(location, error),
                "no Gemma weights at " + location.string());
        std::vector<std::filesystem::path> found;
        for (const auto& entry : std::filesystem::directory_iterator(location, error)) {
            const std::string name = entry.path().filename().string();
            if (name.starts_with("model-") && name.ends_with(".safetensors")) {
                found.push_back(entry.path());
            }
        }
        require(!error, "cannot list " + location.string() + ": " + error.message());
        std::sort(found.begin(), found.end());
        const std::filesystem::path single = location / "model.safetensors";
        if (found.empty() && std::filesystem::is_regular_file(single, error)) {
            found.push_back(single);
        }
        require(!found.empty(), "no Gemma safetensors in " + location.string());
        for (const std::filesystem::path& path : found) {
            shards_.emplace_back(path);
        }
    }
    index();
}

GemmaFiles::GemmaFiles(const runtime::SafetensorsFile& file) : location_(file.path()) {
    shards_.push_back(file);
    index();
}

void GemmaFiles::index() {
    for (std::size_t s = 0; s < shards_.size(); ++s) {
        for (const TensorInfo& t : shards_[s].tensors()) {
            require(shard_by_name_.emplace(t.name, s).second,
                    t.name + " is in two of " + location_.string() + "'s shards");
        }
    }
}

const TensorInfo* GemmaFiles::find(std::string_view name) const {
    const auto found = shard_by_name_.find(name);
    return found == shard_by_name_.end() ? nullptr : shards_[found->second].find(name);
}

std::size_t GemmaFiles::shard_of(std::string_view name) const {
    const auto found = shard_by_name_.find(name);
    require(found != shard_by_name_.end(),
            location_.string() + " has no tensor " + std::string(name));
    return found->second;
}

std::span<const std::byte> GemmaFiles::bytes(std::string_view name) const {
    const runtime::SafetensorsFile& shard = shards_[shard_of(name)];
    return shard.bytes(shard.tensor(name));
}

std::string GemmaConfig::layer_prefix(int layer) const {
    return prefix + "layers." + std::to_string(layer) + ".";
}

GemmaConfig GemmaConfig::ltx23(const GemmaFiles& files) {
    GemmaConfig config;
    config.name = "Gemma 3";
    // Gemma 3's own folder names its text model under language_model., a text-only one does not.
    config.prefix = files.find("language_model.model.embed_tokens.weight") != nullptr
                        ? "language_model.model."
                        : "model.";
    config.full_rotary_fraction = 1.0;
    config.full_position_divisor = 8.0;  // rope_scaling: linear, factor 8, on full attention
    config.full_values_from_keys = false;
    config.norm_offset = 1.0f;
    config.attention_scale = 1.0f / 16.0f;  // query_pre_attn_scalar 256
    config.value_norm = false;
    config.layer_scalar = false;
    config.fp16_hidden_states = false;
    return read_shapes(files, config);
}

GemmaConfig GemmaConfig::ltx25(const GemmaFiles& files) {
    return read_shapes(files, GemmaConfig{});
}

GemmaStage::GemmaStage(runtime::Gpu& gpu, const GemmaFiles& files)
    : gpu_(&gpu), files_(&files), stages_(files.shards().size()) {}

GemmaStage::~GemmaStage() = default;

void GemmaStage::read(const std::string& prefix) {
    const auto selected = [&](const TensorInfo& t) {
        return std::string_view(t.name).starts_with(prefix);
    };
    const std::span<const runtime::SafetensorsFile> shards = files_->shards();
    for (std::size_t s = 0; s < shards.size(); ++s) {
        const std::span<const TensorInfo> tensors = shards[s].tensors();
        if (std::none_of(tensors.begin(), tensors.end(), selected)) {
            stages_[s].reset();  // its buffer goes back, so a slot holds about one layer
            continue;
        }
        if (!stages_[s]) {
            stages_[s] = std::make_unique<FileStage>(*gpu_, shards[s], runtime::Residency::weights);
        }
        stages_[s]->read(selected);
    }
}

TensorView GemmaStage::view(std::string_view name) const {
    const std::unique_ptr<FileStage>& stage = stages_.at(files_->shard_of(name));
    require(stage != nullptr, std::string(name) + " was not staged");
    return stage->view(name);
}

std::size_t GemmaStage::staged_bytes() const noexcept {
    std::size_t total = 0;
    for (const std::unique_ptr<FileStage>& stage : stages_) {
        total += stage ? stage->staged_bytes() : 0;
    }
    return total;
}

namespace {

// Whether layer `layer` has Gemma 4's full-attention heads, wider than its sliding ones.
bool wide_heads(const GemmaConfig& c, int layer) {
    return c.full_attention(layer) && c.global_head_dim > c.head_dim;
}

}  // namespace

GemmaLayerWeights::Shapes GemmaLayerWeights::shapes(const GemmaConfig& c, int layer) {
    // Square and narrower projections read [K][N]; Gemma 4's 8,192-wide full-attention query and
    // the 15,360-wide gate and up projections read their weights as stored, transposed; the wide
    // inputs, Gemma 4's full-attention output projection's 8,192 and the down projection's 15,360,
    // read transposed column blocks of 4,096 and 3,840. Gemma 3's full-attention layers have the
    // sliding layers' shapes, and their layouts.
    const bool full = c.full_attention(layer);
    const bool wide = wide_heads(c, layer);
    const std::int64_t dim = full ? c.global_head_dim : c.head_dim;
    const std::int64_t queries = std::int64_t{c.heads} * dim;
    const std::int64_t keys = std::int64_t{full ? c.global_kv_heads : c.kv_heads} * dim;
    Shapes s;
    s.q = {queries, c.hidden, wide ? Linear::Options{Linear::Layout::nk, 1} : Linear::Options{}};
    s.k = {keys, c.hidden, {}};
    if (!full || !c.full_values_from_keys) {
        s.v = Shape{keys, c.hidden, {}};
    }
    s.o = {c.hidden, queries,
           wide ? Linear::Options{Linear::Layout::nk_blocked, 2} : Linear::Options{}};
    s.gate = {c.intermediate, c.hidden, {Linear::Layout::nk, 1}};
    s.up = {c.intermediate, c.hidden, {Linear::Layout::nk, 1}};
    s.down = {c.hidden, c.intermediate, {Linear::Layout::nk_blocked, c.intermediate / c.hidden}};
    return s;
}

GemmaLayerWeights::GemmaLayerWeights(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                                     const kernels::ValueKernels& values, const GemmaStage& stage,
                                     const GemmaConfig& c, int layer)
    : GemmaLayerWeights(gpu, kernels, values, stage, c, layer, shapes(c, layer)) {}

GemmaLayerWeights::GemmaLayerWeights(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                                     const kernels::ValueKernels& values, const GemmaStage& stage,
                                     const GemmaConfig& c, int layer, const Shapes& shapes)
    : full(c.full_attention(layer)),
      q(load_linear(gpu, kernels, stage, c.layer_prefix(layer) + "self_attn.q_proj", shapes.q.out,
                    shapes.q.in, false, shapes.q.options)),
      k(load_linear(gpu, kernels, stage, c.layer_prefix(layer) + "self_attn.k_proj", shapes.k.out,
                    shapes.k.in, false, shapes.k.options)),
      o(load_linear(gpu, kernels, stage, c.layer_prefix(layer) + "self_attn.o_proj", shapes.o.out,
                    shapes.o.in, false, shapes.o.options)),
      gate(load_linear(gpu, kernels, stage, c.layer_prefix(layer) + "mlp.gate_proj",
                       shapes.gate.out, shapes.gate.in, false, shapes.gate.options)),
      up(load_linear(gpu, kernels, stage, c.layer_prefix(layer) + "mlp.up_proj", shapes.up.out,
                     shapes.up.in, false, shapes.up.options)),
      down(load_linear(gpu, kernels, stage, c.layer_prefix(layer) + "mlp.down_proj",
                       shapes.down.out, shapes.down.in, false, shapes.down.options)),
      values_(&values),
      offset_(c.norm_offset) {
    const std::string p = c.layer_prefix(layer);
    const int dim = full ? c.global_head_dim : c.head_dim;
    if (shapes.v) {
        v.emplace(load_linear(gpu, kernels, stage, p + "self_attn.v_proj", shapes.v->out,
                              shapes.v->in, false, shapes.v->options));
    }
    q_norm = runtime::shared_buffer(gpu, static_cast<std::size_t>(dim) * 2,
                                    runtime::Residency::weights, p + "q_norm");
    k_norm = runtime::shared_buffer(gpu, static_cast<std::size_t>(dim) * 2,
                                    runtime::Residency::weights, p + "k_norm");
    norm_copies_.emplace_back(float_tensor(stage, p + "self_attn.q_norm.weight", {dim}),
                              runtime::view(q_norm, DType::f16, {dim}));
    norm_copies_.emplace_back(float_tensor(stage, p + "self_attn.k_norm.weight", {dim}),
                              runtime::view(k_norm, DType::f16, {dim}));
    norms = runtime::shared_buffer(gpu, (4 * static_cast<std::size_t>(c.hidden)) * sizeof(float),
                                   runtime::Residency::weights, p + "norms");
    const std::array<const char*, 4> names = {"input_layernorm", "post_attention_layernorm",
                                              "pre_feedforward_layernorm",
                                              "post_feedforward_layernorm"};
    for (int n = 0; n < 4; ++n) {
        norm_copies_.emplace_back(
            float_tensor(stage, p + names[n] + ".weight", {c.hidden}),
            runtime::view(norms, DType::f32, {c.hidden},
                          static_cast<std::size_t>(n * c.hidden) * sizeof(float)));
    }
    // One value, which the layer's kernels take as an argument.
    scalar = c.layer_scalar ? runtime::read_floats(float_tensor(stage, p + "layer_scalar", {1}))[0]
                            : 1.0f;
}

void GemmaLayerWeights::prepare(runtime::CommandBuffer& commands) const {
    for (const auto& [source, destination] : norm_copies_) {
        kernels::encode_map(*values_, commands, source, destination,
                            {kernels::ValueMap::Operation::add, offset_});
    }
    for (const Linear* linear : {&q, &k, &o, &gate, &up, &down}) {
        linear->prepare(commands);
    }
    if (v) {
        v->prepare(commands);
    }
}

std::size_t GemmaLayerWeights::bytes() const noexcept {
    std::size_t total = q.weight_bytes() + k.weight_bytes() + o.weight_bytes() +
                        gate.weight_bytes() + up.weight_bytes() + down.weight_bytes() +
                        q_norm.size() + k_norm.size() + norms.size();
    return total + (v ? v->weight_bytes() : 0);
}

struct Gemma::Activations {
    Activations(runtime::Gpu& gpu, const GemmaConfig& c, std::int64_t max_tokens, DType hidden)
        : padded(CausalAttention::padded_rows(max_tokens)),
          norm(gpu, c.hidden, hidden, DType::f16),
          final(gpu, c.hidden, hidden, hidden),
          post(gpu, c.hidden, hidden),
          rope_sliding(gpu, 1, c.head_dim, 1),
          rope_full(gpu, 1, c.global_head_dim, 1),
          plain_sliding(gpu, 1, c.head_dim, 0),
          plain_full(gpu, 1, c.global_head_dim, 0),
          sliding(gpu, c.heads, c.kv_heads, c.head_dim),
          full(gpu, c.heads, c.global_kv_heads, c.global_head_dim) {
        const auto rows = [&](DType dtype, std::int64_t count, std::int64_t width,
                              const std::string& label) {
            return gpu.new_buffer(
                std::max<std::size_t>(static_cast<std::size_t>(count * width) * dtype_size(dtype),
                                      16),
                runtime::Storage::shared, runtime::Residency::activations, "gemma " + label);
        };
        const std::int64_t q_width =
            static_cast<std::int64_t>(c.heads) * std::max(c.head_dim, c.global_head_dim);
        states =
            rows(hidden, static_cast<std::int64_t>(c.states()) * max_tokens, c.hidden, "states");
        last = rows(hidden, max_tokens, c.hidden, "last output");
        mid = rows(hidden, max_tokens, c.hidden, "mid-layer stream");
        normalized = rows(DType::f16, max_tokens, c.hidden, "normalized");
        q = rows(DType::f16, padded, q_width, "queries");
        k = rows(DType::f16, padded, static_cast<std::int64_t>(c.kv_heads) * c.head_dim, "keys");
        v = rows(DType::f16, padded, static_cast<std::int64_t>(c.kv_heads) * c.head_dim, "values");
        k_full =
            rows(DType::f16, padded,
                 static_cast<std::int64_t>(c.global_kv_heads) * c.global_head_dim, "full keys");
        v_full =
            rows(DType::f16, padded,
                 static_cast<std::int64_t>(c.global_kv_heads) * c.global_head_dim, "full values");
        attended = rows(DType::f16, padded, q_width, "attention output");
        projected = rows(DType::f32, max_tokens, c.hidden, "sub-layer output");
        up = rows(DType::f32, max_tokens, c.intermediate, "up projection");
        gated = rows(DType::f16, max_tokens, c.intermediate, "gated");
        for (Buffer* buffer : {&k, &v, &k_full, &v_full}) {
            std::ranges::fill(buffer->bytes().write(), std::byte{0});
        }
        // Each row of a head-per-row view of the queries or keys, and the token it belongs to.
        const auto positions = [&](int heads, const std::string& label) {
            Buffer buffer = runtime::shared_buffer(
                gpu, (static_cast<std::size_t>(padded * heads)) * sizeof(float),
                runtime::Residency::activations, "gemma " + label + " positions");
            for (std::int64_t r = 0; r < padded * heads; ++r) {
                buffer.bytes().store<float>(static_cast<std::size_t>(r),
                                            static_cast<float>(r / heads));
            }
            return buffer;
        };
        q_positions = positions(c.heads, "query");
        k_positions = positions(c.kv_heads, "key");
        k_full_positions = positions(c.global_kv_heads, "full key");
        const auto grid = [&](const std::vector<float>& values, const std::string& label) {
            Buffer buffer =
                runtime::shared_buffer(gpu, (values.size()) * sizeof(float),
                                       runtime::Residency::activations, "gemma " + label);
            buffer.bytes().copy_from(std::as_bytes(std::span(values)));
            return buffer;
        };
        sliding_grid =
            grid(inverse_frequencies(c.head_dim, c.sliding_theta, c.head_dim / 2), "sliding RoPE");
        full_grid = grid(
            inverse_frequencies(c.global_head_dim, c.full_theta,
                                static_cast<int>(c.full_rotary_fraction * (c.global_head_dim / 2)),
                                c.full_position_divisor),
            "full RoPE");
        const auto ones = [&](int dim, const std::string& label) {
            Buffer buffer =
                gpu.new_buffer(static_cast<std::size_t>(dim) * 2, runtime::Storage::shared,
                               runtime::Residency::activations, "gemma " + label);
            for (int i = 0; i < dim; ++i) {
                buffer.bytes().store<_Float16>(static_cast<std::size_t>(i),
                                               static_cast<_Float16>(1.0f));
            }
            return buffer;
        };
        ones_sliding = ones(c.head_dim, "sliding value weight");
        ones_full = ones(c.global_head_dim, "full value weight");
    }

    std::size_t bytes() const noexcept {
        std::size_t total = 0;
        for (const Buffer* buffer : {&states,
                                     &last,
                                     &mid,
                                     &normalized,
                                     &q,
                                     &k,
                                     &v,
                                     &k_full,
                                     &v_full,
                                     &attended,
                                     &projected,
                                     &up,
                                     &gated,
                                     &q_positions,
                                     &k_positions,
                                     &k_full_positions,
                                     &sliding_grid,
                                     &full_grid,
                                     &ones_sliding,
                                     &ones_full,
                                     &final_weight}) {
            total += buffer->size();
        }
        return total;
    }

    std::int64_t padded;
    Buffer states, last, mid, normalized, q, k, v, k_full, v_full, attended, projected, up, gated;
    Buffer q_positions, k_positions, k_full_positions, sliding_grid, full_grid;
    Buffer ones_sliding, ones_full, final_weight;
    GemmaNorm norm;   // the stream into FP16 rows for the products
    GemmaNorm final;  // the stream into the last state
    GemmaResidualNorm post;
    kernels::RmsNormRope rope_sliding, rope_full;    // queries and keys, a head per row
    kernels::RmsNormRope plain_sliding, plain_full;  // values, unweighted, a head per row
    CausalAttention sliding, full;
};

std::vector<std::function<void()>> Gemma::product_builds(const kernels::ProductKernels& kernels,
                                                         const GemmaConfig& config) {
    std::vector<std::function<void()>> builds;
    std::set<bool> kinds;
    for (int layer = 0; layer < config.layers; ++layer) {
        if (!kinds.insert(config.full_attention(layer)).second) {
            continue;
        }
        const GemmaLayerWeights::Shapes s = GemmaLayerWeights::shapes(config, layer);
        const auto build = [&](const GemmaLayerWeights::Shape& shape, DType output,
                               layers::LinearEpilogue epilogue = {}) {
            builds.emplace_back([&kernels, shape, output, epilogue] {
                (void)Linear::build_for(kernels, shape.in, shape.out, false, shape.options,
                                        DType::f16, output, epilogue);
            });
        };
        build(s.q, DType::f16);
        build(s.k, DType::f16);
        if (s.v) {
            build(*s.v, DType::f16);
        }
        build(s.o, DType::f32);
        build(s.up, DType::f32);
        // The gate's epilogue takes the up rows at any address.
        build(s.gate, DType::f16, {.gelu = true, .gate = 1});
        build(s.down, DType::f32);
    }
    return builds;
}

std::vector<std::function<void()>> Gemma::pipeline_builds(runtime::Gpu& gpu,
                                                          const kernels::ProductKernels& kernels,
                                                          const GemmaConfig& config,
                                                          DType hidden_states) {
    // The kernels Activations makes, as it makes them; the value passes are the construction's
    // first.
    const GemmaConfig c = config;
    const DType h = hidden_states;
    std::vector<std::function<void()>> builds = {
        [&gpu] { const kernels::ValueKernels values(gpu); },
        [&gpu, c, h] { const GemmaNorm norm(gpu, c.hidden, h, DType::f16); },
        [&gpu, c, h] { const GemmaNorm final(gpu, c.hidden, h, h); },
        [&gpu, c, h] { const GemmaResidualNorm post(gpu, c.hidden, h); },
        [&gpu, c] { const kernels::RmsNormRope rope(gpu, 1, c.head_dim, 1); },
        [&gpu, c] { const kernels::RmsNormRope rope(gpu, 1, c.global_head_dim, 1); },
        [&gpu, c] { const kernels::RmsNormRope plain(gpu, 1, c.head_dim, 0); },
        [&gpu, c] { const kernels::RmsNormRope plain(gpu, 1, c.global_head_dim, 0); },
        [&gpu, c] { const CausalAttention sliding(gpu, c.heads, c.kv_heads, c.head_dim); },
        [&gpu, c] {
            const CausalAttention full(gpu, c.heads, c.global_kv_heads, c.global_head_dim);
        },
    };
    for (std::function<void()>& build : product_builds(kernels, config)) {
        builds.push_back(std::move(build));
    }
    return builds;
}

Gemma::Gemma(runtime::Gpu& gpu, const kernels::ProductKernels& kernels, const GemmaFiles& files,
             const GemmaConfig& config, std::int64_t max_tokens, const GemmaOptions& options)
    : gpu_(&gpu),
      kernels_(&kernels),
      files_(files),
      config_(config),
      max_tokens_(max_tokens),
      hidden_dtype_(options.hidden_states),
      values_(std::make_unique<kernels::ValueKernels>(gpu)),
      finite_(std::make_unique<kernels::FiniteCheck>(gpu, *values_)) {
    require(
        hidden_dtype_ == DType::f32 || hidden_dtype_ == DType::f16,
        "the hidden states are F32 or F16, not " + std::string(runtime::dtype_name(hidden_dtype_)));
    require(hidden_dtype_ == DType::f32 || config.fp16_hidden_states,
            config.name + "'s residual stream leaves FP16's range, so its hidden states are F32");
    require(max_tokens > 0, "the activations need room for a token");
    activations_ = std::make_unique<Activations>(gpu, config, max_tokens, hidden_dtype_);
    // The product pipelines of each kind of layer encode_layer runs, building at once beside the
    // forward's first reads: Metal compiles one it has not cached in about 0.3 s, and the layers
    // bind as the forward runs.
    builds_.emplace(product_builds(kernels, config));
    const std::string name = config.prefix + "norm.weight";
    const TensorInfo* norm = files_.find(name);
    require(norm != nullptr, files_.location().string() + " has no tensor " + name);
    require(norm->shape == std::vector<std::int64_t>{config.hidden},
            "the final norm must be [" + std::to_string(config.hidden) + "]");
    activations_->final_weight =
        runtime::shared_buffer(gpu, static_cast<std::size_t>(config.hidden) * sizeof(float),
                               runtime::Residency::weights, "gemma final norm");
    {
        // Converted on the GPU, offset added, queued before any forward; the runtime keeps the
        // binding until then.
        const runtime::BoundTensor bound(gpu, files_.shards()[files_.shard_of(name)], *norm);
        runtime::CommandBuffer commands = gpu.begin("gemma final norm");
        kernels::encode_map(*values_, commands, bound.view,
                            runtime::view(activations_->final_weight, DType::f32, {config.hidden}),
                            {kernels::ValueMap::Operation::add, config.norm_offset});
        gpu.commit(commands);
    }
}

Gemma::~Gemma() = default;

std::size_t Gemma::activation_bytes() const noexcept { return activations_->bytes(); }

TensorView Gemma::states(std::int64_t tokens) const {
    require(activations_->states.valid(), "the states were released");
    require(tokens > 0 && tokens <= max_tokens_,
            "the states hold 1 to " + std::to_string(max_tokens_) + " tokens");
    const std::int64_t shape[3] = {config_.states(), tokens, config_.hidden};
    return runtime::view(activations_->states, hidden_dtype_, shape);
}

TensorView Gemma::state(int slot, std::int64_t tokens) const {
    require(activations_->states.valid(), "the states were released");
    require(slot >= 0 && slot < config_.states(), "state slot " + std::to_string(slot) +
                                                      " is outside the " +
                                                      std::to_string(config_.states()));
    require(tokens > 0 && tokens <= max_tokens_,
            "the states hold 1 to " + std::to_string(max_tokens_) + " tokens");
    const std::size_t offset =
        static_cast<std::size_t>(slot * tokens * config_.hidden) * dtype_size(hidden_dtype_);
    const std::int64_t shape[2] = {tokens, config_.hidden};
    return runtime::view(activations_->states, hidden_dtype_, shape, offset);
}

runtime::Buffer Gemma::release_states() {
    require(activations_->states.valid(), "the states were released");
    return std::move(activations_->states);
}

TensorView Gemma::last_output(std::int64_t tokens) const {
    require(tokens > 0 && tokens <= max_tokens_,
            "the output holds 1 to " + std::to_string(max_tokens_) + " tokens");
    const std::int64_t shape[2] = {tokens, config_.hidden};
    return runtime::view(activations_->last, hidden_dtype_, shape);
}

// The embedding rows of the ids, times the embedding scale, written by the CPU into state 0
// straight from the file's mapping, which is read only where the ids point.
void Gemma::write_embedding(std::span<const int> ids) {
    const std::string name = config_.prefix + "embed_tokens.weight";
    const TensorInfo* table = files_.find(name);
    require(table != nullptr && table->dtype == DType::bf16, "the embedding table must be BF16");
    const runtime::HostBytes rows(files_.bytes(name));
    const auto tokens = static_cast<std::int64_t>(ids.size());
    const TensorView out = state(0, tokens);
    for (std::int64_t t = 0; t < tokens; ++t) {
        const int id = ids[static_cast<std::size_t>(t)];
        require(id >= 0 && id < config_.vocab, "token id " + std::to_string(id) +
                                                   " is outside the vocabulary of " +
                                                   std::to_string(config_.vocab));
        const auto row =
            rows.subspan(static_cast<std::size_t>(id) * config_.hidden * sizeof(std::uint16_t),
                         static_cast<std::size_t>(config_.hidden) * sizeof(std::uint16_t));
        for (int h = 0; h < config_.hidden; ++h) {
            const std::uint32_t bits = static_cast<std::uint32_t>(row.load<std::uint16_t>(h)) << 16;
            float value = std::bit_cast<float>(bits);
            value *= config_.embedding_scale;
            const std::size_t at = static_cast<std::size_t>(t * config_.hidden + h);
            if (hidden_dtype_ == DType::f32) {
                out.host.store<float>(at, value);
            } else {
                out.host.store<_Float16>(at, static_cast<_Float16>(value));
            }
        }
    }
}

// Zero the key and value rows past the tokens, which the attention reads as whole tiles.
void Gemma::clear_padding(std::int64_t tokens) {
    Activations& a = *activations_;
    for (const auto& [buffer, width] :
         {std::pair{&a.k, config_.kv_heads * config_.head_dim},
          std::pair{&a.v, config_.kv_heads * config_.head_dim},
          std::pair{&a.k_full, config_.global_kv_heads * config_.global_head_dim},
          std::pair{&a.v_full, config_.global_kv_heads * config_.global_head_dim}}) {
        const std::size_t from = static_cast<std::size_t>(tokens * width) * 2;
        std::ranges::fill(buffer->bytes().subspan(from).write(), std::byte{0});
    }
}

void Gemma::encode_layer(runtime::CommandBuffer& commands, const GemmaLayerWeights& w, int layer,
                         std::int64_t tokens) {
    const GemmaConfig& c = config_;
    Activations& a = *activations_;
    const kernels::ProductKernels& kernels = *kernels_;
    const std::int64_t hidden = c.hidden;
    const std::int64_t padded = CausalAttention::padded_rows(tokens);
    const int dim = w.full ? c.global_head_dim : c.head_dim;
    const int kv_heads = w.full ? c.global_kv_heads : c.kv_heads;
    const std::int64_t q_width = static_cast<std::int64_t>(c.heads) * dim;
    const std::int64_t kv_width = static_cast<std::int64_t>(kv_heads) * dim;
    const TensorView in = state(layer, tokens);
    const TensorView out = layer + 1 < c.layers ? state(layer + 1, tokens) : last_output(tokens);
    const auto weight = [&](int n) {
        const std::int64_t shape[1] = {hidden};
        return runtime::view(w.norms, DType::f32, shape,
                             static_cast<std::size_t>(n * hidden) * sizeof(float));
    };
    const Signal normalized = Signal::in(a.normalized, DType::f16, tokens, hidden);
    const Signal queries = Signal::in(a.q, DType::f16, tokens, q_width);
    const Buffer& key_buffer = w.full ? a.k_full : a.k;
    const Buffer& value_buffer = w.full ? a.v_full : a.v;
    const Signal keys = Signal::in(key_buffer, DType::f16, tokens, kv_width);
    const Signal values = Signal::in(value_buffer, DType::f16, tokens, kv_width);
    const kernels::RmsNormRope& rope = w.full ? a.rope_full : a.rope_sliding;
    const kernels::RmsNormRope& plain = w.full ? a.plain_full : a.plain_sliding;
    const Buffer& ones = w.full ? a.ones_full : a.ones_sliding;
    const Buffer& grid = w.full ? a.full_grid : a.sliding_grid;
    const Buffer& key_positions = w.full ? a.k_full_positions : a.k_positions;
    const auto heads_view = [&](const Buffer& buffer, std::int64_t heads) {
        return runtime::view(buffer, DType::f16, {tokens * heads, dim});
    };
    const auto padded_view = [&](const Buffer& buffer, std::int64_t width) {
        return runtime::view(buffer, DType::f16, {padded, width});
    };
    const TensorView head_weight_q = runtime::view(w.q_norm, DType::f16, {dim});
    const TensorView head_weight_k = runtime::view(w.k_norm, DType::f16, {dim});
    const TensorView unit = runtime::view(ones, DType::f16, {dim});

    // Attention: its input norm, the projections, per-head norms and RoPE, Gemma 4's value norm
    // or a full layer's values from its keys before their norm, then the post-attention norm into
    // the residual stream.
    a.norm.encode(commands, in, weight(0), normalized.rows(), c.eps);
    w.q.encode(kernels, commands, normalized, queries);
    w.k.encode(kernels, commands, normalized, keys);
    if (w.v) {
        w.v->encode(kernels, commands, normalized, values);
        if (c.value_norm) {
            plain.encode(commands, heads_view(value_buffer, kv_heads), unit,
                         heads_view(value_buffer, kv_heads), {}, c.eps);
        }
    } else {
        plain.encode(commands, heads_view(key_buffer, kv_heads), unit,
                     heads_view(value_buffer, kv_heads), {}, c.eps);
    }
    rope.encode(commands, heads_view(key_buffer, kv_heads), head_weight_k,
                heads_view(key_buffer, kv_heads),
                {key_positions.gpu_address(), 1, grid.gpu_address(), 1, 0}, c.eps);
    rope.encode(commands, heads_view(a.q, c.heads), head_weight_q, heads_view(a.q, c.heads),
                {a.q_positions.gpu_address(), 1, grid.gpu_address(), 1, 0}, c.eps);
    const CausalAttention& attention = w.full ? a.full : a.sliding;
    attention.encode(commands, padded_view(a.q, q_width), padded_view(key_buffer, kv_width),
                     padded_view(value_buffer, kv_width), padded_view(a.attended, q_width), tokens,
                     w.full ? std::numeric_limits<std::uint32_t>::max()
                            : static_cast<std::uint32_t>(c.sliding_window),
                     c.attention_scale);
    const Signal projected = Signal::in(a.projected, DType::f32, tokens, hidden);
    w.o.encode(kernels, commands, Signal::in(a.attended, DType::f16, tokens, q_width), projected);
    const TensorView mid = runtime::view(a.mid, hidden_dtype_, {tokens, hidden});
    a.post.encode(commands, projected.rows(), in, weight(1), mid, c.eps, 1.0f);

    // The feed-forward: GELU(gate) * up, down, then the post-feed-forward norm and the scalar.
    a.norm.encode(commands, mid, weight(2), normalized.rows(), c.eps);
    const Signal up = Signal::in(a.up, DType::f32, tokens, c.intermediate);
    const Signal gated = Signal::in(a.gated, DType::f16, tokens, c.intermediate);
    w.up.encode(kernels, commands, normalized, up);
    w.gate.encode(kernels, commands, normalized, gated,
                  {.gelu = true, .gate = a.up.gpu_address(), .gate_row_stride = c.intermediate});
    w.down.encode(kernels, commands, gated, projected);
    a.post.encode(commands, projected.rows(), mid, weight(3), out, c.eps, w.scalar);
}

void Gemma::encode_final_norm(runtime::CommandBuffer& commands, std::int64_t tokens) {
    const std::int64_t shape[1] = {config_.hidden};
    activations_->final.encode(
        commands, last_output(tokens),
        TensorView::dense(DType::f32, shape, activations_->final_weight.gpu_address(), nullptr),
        state(config_.layers, tokens), config_.eps);
}

GemmaReport Gemma::forward(std::span<const int> ids) {
    const auto tokens = static_cast<std::int64_t>(ids.size());
    require(tokens > 0 && tokens <= max_tokens_, std::to_string(tokens) +
                                                     " tokens; the activations hold 1 to " +
                                                     std::to_string(max_tokens_));
    GemmaReport report;
    report.tokens = tokens;
    const auto start = Clock::now();
    write_embedding(ids);
    clear_padding(tokens);

    std::array<std::unique_ptr<GemmaStage>, 2> stages;
    for (auto& stage : stages) {
        stage = std::make_unique<GemmaStage>(*gpu_, files_);
    }
    std::array<std::uint64_t, 2> pending{};
    std::array<std::unique_ptr<GemmaLayerWeights>, 2> bound;
    const auto read = [&](int layer) {
        const int s = layer % 2;
        if (pending[s] != 0) {
            const auto wait = Clock::now();
            gpu_->wait(pending[s]);
            report.wait_seconds += seconds_since(wait);
        }
        const auto at = Clock::now();
        stages[static_cast<std::size_t>(s)]->read(config_.layer_prefix(layer));
        report.read_seconds += seconds_since(at);
        report.staged_bytes += stages[static_cast<std::size_t>(s)]->staged_bytes();
    };
    read(0);
    std::uint64_t last = 0;
    for (int layer = 0; layer < config_.layers; ++layer) {
        const int s = layer % 2;
        const auto bind = Clock::now();
        runtime::CommandBuffer commands = gpu_->begin("gemma layer " + std::to_string(layer));
        bound[static_cast<std::size_t>(s)] = std::make_unique<GemmaLayerWeights>(
            *gpu_, *kernels_, *values_, *stages[static_cast<std::size_t>(s)], config_, layer);
        bound[static_cast<std::size_t>(s)]->prepare(commands);
        report.bind_seconds += seconds_since(bind);
        commands.barrier();
        encode_layer(commands, *bound[static_cast<std::size_t>(s)], layer, tokens);
        if (layer + 1 == config_.layers) {
            encode_final_norm(commands, tokens);
            finite_->encode(commands, states(tokens));
        }
        last = gpu_->commit(commands);
        pending[static_cast<std::size_t>(s)] = last;
        if (layer + 1 < config_.layers) {
            read(layer + 1);
        }
    }
    gpu_->wait(last);
    report.seconds = seconds_since(start);
    require(!finite_->first(), "a hidden state is not finite");
    return report;
}

void Gemma::run_layer(int layer, std::int64_t tokens) {
    require(layer >= 0 && layer < config_.layers,
            "layer " + std::to_string(layer) + " is outside the " + std::to_string(config_.layers));
    require(tokens > 0 && tokens <= max_tokens_, std::to_string(tokens) +
                                                     " tokens; the activations hold 1 to " +
                                                     std::to_string(max_tokens_));
    clear_padding(tokens);
    GemmaStage stage(*gpu_, files_);
    stage.read(config_.layer_prefix(layer));
    const GemmaLayerWeights weights(*gpu_, *kernels_, *values_, stage, config_, layer);
    runtime::CommandBuffer commands = gpu_->begin("gemma layer " + std::to_string(layer));
    weights.prepare(commands);
    commands.barrier();
    encode_layer(commands, weights, layer, tokens);
    gpu_->wait(gpu_->commit(commands));
}

}  // namespace kinomtl::ltx2
