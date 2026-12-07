#include "engine/models/ltx2/transformer_weights.hpp"

#include <chrono>
#include <cstddef>
#include <cstring>
#include <set>
#include <span>
#include <string_view>
#include <tuple>

#include "engine/layers/weights.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using layers::float_tensor;
using layers::Linear;
using layers::load_linear;
using layers::reload_linear;
using runtime::DType;
using runtime::TensorInfo;
using runtime::TensorView;

constexpr Require require;

AttentionShape attention_shape(int query_dim, int context_dim, const StreamConfig& heads) {
    return {query_dim, context_dim, heads.heads, heads.head_dim};
}

// A buffer the GPU writes a small tensor into as the weights' prepare() runs.
runtime::Buffer tensor_buffer(runtime::Gpu& gpu, const TensorView& source, DType dtype,
                              const std::string& label) {
    return runtime::shared_buffer(
        gpu, static_cast<std::size_t>(source.numel()) * runtime::dtype_size(dtype),
        runtime::Residency::weights, label);
}

// A vector as the one-row matrix the weight copy takes; a matrix as it is.
TensorView as_matrix(const TensorView& view) {
    if (view.rank == 2) {
        return view;
    }
    const std::int64_t row[2] = {1, view.numel()};
    return TensorView::dense(view.dtype, row, view.address, view.host);
}

// A table, embedding or norm weight into `destination` as the bind runs: fused there by an adapter
// that targets `key`, otherwise copied from the stage and converted on the GPU. A vector comes as
// its one-row matrix.
void prepare_tensor(const kernels::ProductKernels& kernels, runtime::CommandBuffer& commands,
                    kernels::WeightPreparation* preparation, const std::string& key,
                    const TensorView& source, const TensorView& destination) {
    if (preparation != nullptr &&
        preparation->prepare(key, source, kernels::dense_layout(source), destination)) {
        return;
    }
    kernels::encode_weight_copy(kernels, commands, source, destination);
}

const TensorInfo& info(const TransformerFiles& files, const std::string& name) {
    const TensorInfo* found = files.find(name);
    require(found != nullptr, files.location().string() + " has no tensor " + name);
    return *found;
}

// Commits a bind's `commands`, then the stage's pending adapter fusion behind them, waits for both
// and checks the fused weights; then takes back the stage's adapter factors for the next stage,
// and releases the stage. No factors without adapters.
std::unique_ptr<AdapterWeights::Factors> commit_stage(
    runtime::Gpu& gpu, runtime::CommandBuffer& commands,
    std::unique_ptr<AdapterWeights::Stage>& adapted) {
    std::uint64_t value = gpu.commit(commands);
    if (adapted && adapted->pending()) {
        auto fusion = gpu.begin("adapter fusion");
        adapted->encode(fusion);
        value = gpu.commit(fusion);
    }
    gpu.wait(value);
    std::unique_ptr<AdapterWeights::Factors> factors;
    if (adapted) {
        adapted->check();
        factors = adapted->take_factors();
    }
    adapted.reset();
    return factors;
}

}  // namespace

TransformerConfig TransformerConfig::ltx(const TransformerFiles& files) {
    TransformerConfig config;
    const std::string& p = config.prefix;
    const TensorInfo& patchify = info(files, p + "patchify_proj.weight");
    const TensorInfo& audio_patchify = info(files, p + "audio_patchify_proj.weight");
    require(patchify.shape.size() == 2 && audio_patchify.shape.size() == 2,
            "the patchify projections must be matrices");
    config.video.dim = static_cast<int>(patchify.shape[0]);
    config.latent_channels = static_cast<int>(patchify.shape[1]);
    config.audio.dim = static_cast<int>(audio_patchify.shape[0]);
    require(audio_patchify.shape[1] == config.latent_channels,
            "the audio patchify projection must read the video's latent channels");
    const std::string block = p + "transformer_blocks.0.";
    config.video.heads =
        static_cast<int>(info(files, block + "attn1.to_gate_logits.weight").shape[0]);
    config.audio.heads =
        static_cast<int>(info(files, block + "audio_attn1.to_gate_logits.weight").shape[0]);
    require(config.video.heads > 0 && config.video.dim % config.video.heads == 0 &&
                config.audio.heads > 0 && config.audio.dim % config.audio.heads == 0,
            "the attention heads must divide the stream widths");
    config.video.head_dim = config.video.dim / config.video.heads;
    config.audio.head_dim = config.audio.dim / config.audio.heads;
    config.video.ff_inner = static_cast<int>(info(files, block + "ff.net.0.proj.weight").shape[0]);
    config.audio.ff_inner =
        static_cast<int>(info(files, block + "audio_ff.net.0.proj.weight").shape[0]);
    config.video.ff_bias = files.find(block + "ff.net.0.proj.bias") != nullptr;
    config.audio.ff_bias = files.find(block + "audio_ff.net.0.proj.bias") != nullptr;
    config.timestep_features = static_cast<int>(
        info(files, p + "adaln_single.emb.timestep_embedder.linear_1.weight").shape[1]);
    config.keyframes = files.find(p + "keyframes_abs_pos_embedding") != nullptr;
    std::set<int> blocks;
    const std::string blocks_prefix = p + "transformer_blocks.";
    for (const TensorInfo& t : files.tensors()) {
        if (std::string_view(t.name).starts_with(blocks_prefix)) {
            blocks.insert(std::stoi(t.name.substr(blocks_prefix.size())));
        }
    }
    require(!blocks.empty() && *blocks.begin() == 0 &&
                *blocks.rbegin() == static_cast<int>(blocks.size()) - 1,
            "the transformer blocks must be numbered from 0 without gaps");
    config.blocks = static_cast<int>(blocks.size());
    return config;
}

std::string TransformerConfig::block_prefix(int index) const {
    return prefix + "transformer_blocks." + std::to_string(index) + ".";
}

bool audio_branch(const TransformerConfig& config, std::string_view name) {
    if (!name.starts_with(config.prefix)) {
        return false;
    }
    name.remove_prefix(config.prefix.size());
    constexpr std::string_view blocks = "transformer_blocks.";
    if (name.starts_with(blocks)) {
        // A block's: its audio sub-layers and tables, the A/V attentions and their tables.
        name.remove_prefix(blocks.size());
        const std::size_t dot = name.find('.');
        if (dot == std::string_view::npos) {
            return false;
        }
        name.remove_prefix(dot + 1);
        return name.starts_with("audio_") || name.starts_with("video_to_audio_attn.") ||
               name.starts_with("scale_shift_table_a2v_ca_");
    }
    // The audio patchify, AdaLN paths, output head and table, and the A/V AdaLN paths; the audio
    // text connector is the text encoder's, not the transformer's.
    return (name.starts_with("audio_") && !name.starts_with("audio_embeddings_connector.")) ||
           name.starts_with("av_ca_");
}

bool video_branch(const TransformerConfig& config, std::string_view name) {
    if (!name.starts_with(config.prefix)) {
        return false;
    }
    name.remove_prefix(config.prefix.size());
    constexpr std::string_view blocks = "transformer_blocks.";
    if (name.starts_with(blocks)) {
        // A block's: all but the audio stream's own sub-layers and tables.
        name.remove_prefix(blocks.size());
        const std::size_t dot = name.find('.');
        if (dot == std::string_view::npos) {
            return false;
        }
        name.remove_prefix(dot + 1);
        return !(name.starts_with("audio_attn1.") || name.starts_with("audio_attn2.") ||
                 name.starts_with("audio_ff.") || name == "audio_scale_shift_table" ||
                 name == "audio_prompt_scale_shift_table");
    }
    // All but the audio stream's own patchify, AdaLN paths, output head and table; the text
    // connectors are the text encoder's.
    return !(name.starts_with("audio_patchify_proj.") || name.starts_with("audio_adaln_single.") ||
             name.starts_with("audio_prompt_adaln_single.") ||
             name.starts_with("audio_proj_out.") || name == "audio_scale_shift_table" ||
             name.starts_with("video_embeddings_connector.") ||
             name.starts_with("audio_embeddings_connector."));
}

AttentionWeights::AttentionWeights(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                                   const runtime::TensorSource& stage, const std::string& prefix,
                                   const AttentionShape& s)
    : shape(s),
      to_q(load_linear(gpu, kernels, stage, prefix + "to_q", s.inner(), s.query_dim, true)),
      to_k(load_linear(gpu, kernels, stage, prefix + "to_k", s.inner(), s.context_dim, true)),
      to_v(load_linear(gpu, kernels, stage, prefix + "to_v", s.inner(), s.context_dim, true)),
      to_out(load_linear(gpu, kernels, stage, prefix + "to_out.0", s.query_dim, s.inner(), true)),
      to_gate_logits(
          load_linear(gpu, kernels, stage, prefix + "to_gate_logits", s.heads, s.query_dim, true)),
      kernels_(&kernels),
      q_norm_key_(prefix + "q_norm.weight"),
      k_norm_key_(prefix + "k_norm.weight"),
      q_norm_source_(float_tensor(stage, q_norm_key_, {s.inner()})),
      k_norm_source_(float_tensor(stage, k_norm_key_, {s.inner()})) {
    q_norm = tensor_buffer(gpu, q_norm_source_, DType::f16, prefix + "q_norm");
    k_norm = tensor_buffer(gpu, k_norm_source_, DType::f16, prefix + "k_norm");
}

void AttentionWeights::prepare(runtime::CommandBuffer& commands,
                               kernels::WeightPreparation* preparation) const {
    for (const Linear* linear : {&to_q, &to_k, &to_v, &to_out, &to_gate_logits}) {
        linear->prepare(commands, preparation);
    }
    // The norms' weights in FP16, fused by an adapter that updates them or copied.
    for (const auto& [key, source, norm] : {std::tuple{&q_norm_key_, &q_norm_source_, &q_norm},
                                            std::tuple{&k_norm_key_, &k_norm_source_, &k_norm}}) {
        prepare_tensor(*kernels_, commands, preparation, *key, as_matrix(*source),
                       runtime::view(*norm, DType::f16, {1, shape.inner()}));
    }
}

void AttentionWeights::rebind(const runtime::TensorSource& stage, const std::string& prefix) {
    reload_linear(to_q, stage, prefix + "to_q");
    reload_linear(to_k, stage, prefix + "to_k");
    reload_linear(to_v, stage, prefix + "to_v");
    reload_linear(to_out, stage, prefix + "to_out.0");
    reload_linear(to_gate_logits, stage, prefix + "to_gate_logits");
    q_norm_key_ = prefix + "q_norm.weight";
    k_norm_key_ = prefix + "k_norm.weight";
    q_norm_source_ = float_tensor(stage, q_norm_key_, {shape.inner()});
    k_norm_source_ = float_tensor(stage, k_norm_key_, {shape.inner()});
}

std::size_t AttentionWeights::bytes() const noexcept {
    return to_q.weight_bytes() + to_k.weight_bytes() + to_v.weight_bytes() + to_out.weight_bytes() +
           to_gate_logits.weight_bytes() + q_norm.size() + k_norm.size();
}

FeedForwardWeights::FeedForwardWeights(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                                       const runtime::TensorSource& stage,
                                       const std::string& prefix, const StreamConfig& stream,
                                       bool video)
    // The video feed-forward's 16,384-wide products: the up projection reads its weight as the
    // checkpoint stores it, transposed; the down projection reads four transposed column blocks
    // of its weight by four taps. The audio stream's products are [K][N].
    : up(load_linear(gpu, kernels, stage, prefix + "net.0.proj", stream.ff_inner, stream.dim,
                     stream.ff_bias, up_options(stream, video))),
      down(load_linear(gpu, kernels, stage, prefix + "net.2", stream.dim, stream.ff_inner,
                       stream.ff_bias, down_options(stream, video))) {}

Linear::Options FeedForwardWeights::up_options(const StreamConfig& stream, bool video) {
    (void)stream;
    return video ? Linear::Options{Linear::Layout::nk, 1} : Linear::Options{};
}

Linear::Options FeedForwardWeights::down_options(const StreamConfig& stream, bool video) {
    return video ? Linear::Options{Linear::Layout::nk_blocked, stream.ff_inner / stream.dim}
                 : Linear::Options{};
}

void FeedForwardWeights::prepare(runtime::CommandBuffer& commands,
                                 kernels::WeightPreparation* preparation) const {
    up.prepare(commands, preparation);
    down.prepare(commands, preparation);
}

void FeedForwardWeights::rebind(const runtime::TensorSource& stage, const std::string& prefix) {
    reload_linear(up, stage, prefix + "net.0.proj");
    reload_linear(down, stage, prefix + "net.2");
}

std::size_t FeedForwardWeights::bytes() const noexcept {
    return up.weight_bytes() + down.weight_bytes();
}

namespace {

// The tables' names after their block's prefix, in the order they are packed.
constexpr std::array<std::string_view, BlockTables::kCount> kTableNames = {
    "scale_shift_table",
    "prompt_scale_shift_table",
    "audio_scale_shift_table",
    "audio_prompt_scale_shift_table",
    "scale_shift_table_a2v_ca_audio",
    "scale_shift_table_a2v_ca_video",
};

// Points the tables at those of the block `prefix` names in `stage`, each checked against its rows
// and width; a table without rows, which weights without a branch leave out, at nothing.
void point_tables(BlockTables& tables, const runtime::TensorSource& stage,
                  const std::string& prefix) {
    for (int t = 0; t < BlockTables::kCount; ++t) {
        if (tables.rows[t] == 0) {
            continue;
        }
        tables.keys[t] = prefix + std::string(kTableNames[t]);
        tables.sources[t] = float_tensor(stage, tables.keys[t], {tables.rows[t], tables.widths[t]});
    }
}

// The tables' packing, each checked against the stage: their places in one F32 buffer, which the
// GPU fills as the block's prepare() runs. Without a branch, its tables have no rows: the audio's
// two or the video's two, and the A/V tables, which are both branches'.
BlockTables stage_tables(runtime::Gpu& gpu, const runtime::TensorSource& stage,
                         const std::string& prefix, const TransformerConfig& config,
                         AudioWeights audio, VideoWeights video) {
    const std::int64_t v = config.video.dim, a = config.audio.dim;
    const bool with_audio = audio == AudioWeights::bind, with_video = video == VideoWeights::bind;
    const auto rows_if = [](bool held, std::int64_t rows) { return held ? rows : std::int64_t{0}; };
    const std::array<std::pair<std::int64_t, std::int64_t>, BlockTables::kCount> extents = {
        {{rows_if(with_video, 9), v},
         {rows_if(with_video, 2), v},
         {rows_if(with_audio, 9), a},
         {rows_if(with_audio, 2), a},
         {rows_if(with_audio && with_video, 5), a},
         {rows_if(with_audio && with_video, 5), v}}};
    BlockTables out;
    std::int64_t floats = 0;
    for (int t = 0; t < BlockTables::kCount; ++t) {
        out.offsets[t] = floats;
        out.rows[t] = extents[t].first;
        out.widths[t] = extents[t].second;
        floats += extents[t].first * extents[t].second;
    }
    point_tables(out, stage, prefix);
    out.values =
        gpu.new_buffer(static_cast<std::size_t>(floats) * sizeof(float), runtime::Storage::shared,
                       runtime::Residency::weights, prefix + "tables");
    return out;
}

}  // namespace

TransformerBlockWeights::TransformerBlockWeights(runtime::Gpu& gpu,
                                                 const kernels::ProductKernels& kernels,
                                                 const runtime::TensorSource& stage,
                                                 const std::string& prefix,
                                                 const TransformerConfig& config,
                                                 AudioWeights audio, VideoWeights video)
    : tables(stage_tables(gpu, stage, prefix, config, audio, video)), kernels_(&kernels) {
    const bool with_audio = audio == AudioWeights::bind, with_video = video == VideoWeights::bind;
    if (with_video) {
        attn1.emplace(gpu, kernels, stage, prefix + "attn1.",
                      attention_shape(config.video.dim, config.video.dim, config.video));
        attn2.emplace(gpu, kernels, stage, prefix + "attn2.",
                      attention_shape(config.video.dim, config.video.dim, config.video));
        ff.emplace(gpu, kernels, stage, prefix + "ff.", config.video, true);
    }
    if (!with_audio) {
        return;
    }
    audio_attn1.emplace(gpu, kernels, stage, prefix + "audio_attn1.",
                        attention_shape(config.audio.dim, config.audio.dim, config.audio));
    audio_attn2.emplace(gpu, kernels, stage, prefix + "audio_attn2.",
                        attention_shape(config.audio.dim, config.audio.dim, config.audio));
    // Both A/V attentions have the audio stream's heads.
    if (with_video) {
        audio_to_video.emplace(gpu, kernels, stage, prefix + "audio_to_video_attn.",
                               attention_shape(config.video.dim, config.audio.dim, config.audio));
        video_to_audio.emplace(gpu, kernels, stage, prefix + "video_to_audio_attn.",
                               attention_shape(config.audio.dim, config.video.dim, config.audio));
    }
    audio_ff.emplace(gpu, kernels, stage, prefix + "audio_ff.", config.audio, false);
}

void TransformerBlockWeights::prepare(runtime::CommandBuffer& commands,
                                      kernels::WeightPreparation* preparation) const {
    // The attentions in the block's order: the video's, then the audio's and the A/V attentions,
    // those of the branches it holds.
    for (const std::optional<AttentionWeights>* attention :
         {&attn1, &attn2, &audio_attn1, &audio_attn2, &audio_to_video, &video_to_audio}) {
        if (attention->has_value()) {
            (*attention)->prepare(commands, preparation);
        }
    }
    for (const std::optional<FeedForwardWeights>* feed_forward : {&ff, &audio_ff}) {
        if (feed_forward->has_value()) {
            (*feed_forward)->prepare(commands, preparation);
        }
    }
    for (int t = 0; t < BlockTables::kCount; ++t) {
        if (tables.rows[t] == 0) {
            continue;
        }
        const auto offset = static_cast<std::size_t>(tables.offsets[t]) * sizeof(float);
        prepare_tensor(
            *kernels_, commands, preparation, tables.keys[t], tables.sources[t],
            runtime::view(tables.values, DType::f32, {tables.rows[t], tables.widths[t]}, offset));
    }
}

void TransformerBlockWeights::rebind(const runtime::TensorSource& stage,
                                     const std::string& prefix) {
    const std::pair<std::optional<AttentionWeights>*, const char*> attentions[] = {
        {&attn1, "attn1."},
        {&attn2, "attn2."},
        {&audio_attn1, "audio_attn1."},
        {&audio_attn2, "audio_attn2."},
        {&audio_to_video, "audio_to_video_attn."},
        {&video_to_audio, "video_to_audio_attn."}};
    for (const auto& [attention, name] : attentions) {
        if (attention->has_value()) {
            (*attention)->rebind(stage, prefix + name);
        }
    }
    if (ff) {
        ff->rebind(stage, prefix + "ff.");
    }
    if (audio_ff) {
        audio_ff->rebind(stage, prefix + "audio_ff.");
    }
    point_tables(tables, stage, prefix);
}

std::size_t TransformerBlockWeights::bytes() const noexcept {
    std::size_t total = tables.values.size();
    for (const std::optional<AttentionWeights>* attention :
         {&attn1, &attn2, &audio_attn1, &audio_attn2, &audio_to_video, &video_to_audio}) {
        total += attention->has_value() ? (*attention)->bytes() : 0;
    }
    return total + (ff ? ff->bytes() : 0) + (audio_ff ? audio_ff->bytes() : 0);
}

AdaLnWeights::AdaLnWeights(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                           const runtime::TensorSource& stage, const std::string& prefix,
                           int width_, int timestep_features, int count_)
    : AdaLnWeights(gpu, kernels, stage, prefix + "emb.timestep_embedder.linear_1",
                   prefix + "emb.timestep_embedder.linear_2", prefix + "linear", width_, width_,
                   timestep_features, count_) {}

AdaLnWeights::AdaLnWeights(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                           const runtime::TensorSource& stage, const std::string& linear_1_name,
                           const std::string& linear_2_name, const std::string& linear_name,
                           int embedding, int width_, int timestep_features, int count_)
    : width(width_),
      count(count_),
      linear_1(load_linear(gpu, kernels, stage, linear_1_name, embedding, timestep_features, true)),
      linear_2(load_linear(gpu, kernels, stage, linear_2_name, embedding, embedding, true)),
      linear(load_linear(gpu, kernels, stage, linear_name,
                         static_cast<std::int64_t>(count_) * width_, embedding, true)) {}

void AdaLnWeights::prepare(runtime::CommandBuffer& commands,
                           kernels::WeightPreparation* preparation) const {
    linear_1.prepare(commands, preparation);
    linear_2.prepare(commands, preparation);
    linear.prepare(commands, preparation);
}

std::size_t AdaLnWeights::bytes() const noexcept {
    return linear_1.weight_bytes() + linear_2.weight_bytes() + linear.weight_bytes();
}

TransformerGlobalWeights::TransformerGlobalWeights(runtime::Gpu& gpu,
                                                   const kernels::ProductKernels& kernels,
                                                   const runtime::TensorSource& stage,
                                                   const TransformerConfig& c, AudioWeights audio,
                                                   VideoWeights video)
    : kernels_(&kernels), prefix_(c.prefix) {
    const bool with_audio = audio == AudioWeights::bind, with_video = video == VideoWeights::bind;
    if (with_video) {
        patchify_proj.emplace(load_linear(gpu, kernels, stage, c.prefix + "patchify_proj",
                                          c.video.dim, c.latent_channels, true));
        adaln.emplace(gpu, kernels, stage, c.prefix + "adaln_single.", c.video.dim,
                      c.timestep_features, 9);
        prompt_adaln.emplace(gpu, kernels, stage, c.prefix + "prompt_adaln_single.", c.video.dim,
                             c.timestep_features, 2);
        proj_out.emplace(load_linear(gpu, kernels, stage, c.prefix + "proj_out", c.latent_channels,
                                     c.video.dim, true));
        output_table_source_ =
            float_tensor(stage, c.prefix + "scale_shift_table", {2, c.video.dim});
        output_table = tensor_buffer(gpu, output_table_source_, DType::f32, "output table");
        if (c.keyframes) {
            keyframes_source_ =
                float_tensor(stage, c.prefix + "keyframes_abs_pos_embedding", {1, c.video.dim});
            keyframes = tensor_buffer(gpu, keyframes_source_, DType::f16, "keyframe embedding");
        }
    }
    if (!with_audio) {
        return;
    }
    audio_patchify_proj.emplace(load_linear(gpu, kernels, stage, c.prefix + "audio_patchify_proj",
                                            c.audio.dim, c.latent_channels, true));
    audio_adaln.emplace(gpu, kernels, stage, c.prefix + "audio_adaln_single.", c.audio.dim,
                        c.timestep_features, 9);
    audio_prompt_adaln.emplace(gpu, kernels, stage, c.prefix + "audio_prompt_adaln_single.",
                               c.audio.dim, c.timestep_features, 2);
    if (with_video) {
        av_video_scale_shift.emplace(gpu, kernels, stage,
                                     c.prefix + "av_ca_video_scale_shift_adaln_single.",
                                     c.video.dim, c.timestep_features, 4);
        av_a2v_gate.emplace(gpu, kernels, stage, c.prefix + "av_ca_a2v_gate_adaln_single.",
                            c.video.dim, c.timestep_features, 1);
        av_audio_scale_shift.emplace(gpu, kernels, stage,
                                     c.prefix + "av_ca_audio_scale_shift_adaln_single.",
                                     c.audio.dim, c.timestep_features, 4);
        av_v2a_gate.emplace(gpu, kernels, stage, c.prefix + "av_ca_v2a_gate_adaln_single.",
                            c.audio.dim, c.timestep_features, 1);
    }
    audio_proj_out.emplace(load_linear(gpu, kernels, stage, c.prefix + "audio_proj_out",
                                       c.latent_channels, c.audio.dim, true));
    audio_output_table_source_ =
        float_tensor(stage, c.prefix + "audio_scale_shift_table", {2, c.audio.dim});
    audio_output_table =
        tensor_buffer(gpu, audio_output_table_source_, DType::f32, "audio output table");
}

std::vector<const AdaLnWeights*> TransformerGlobalWeights::adaln_paths() const {
    std::vector<const AdaLnWeights*> paths;
    const auto held = [&](const std::optional<AdaLnWeights>& path) {
        if (path) {
            paths.push_back(&*path);
        }
    };
    held(adaln);
    held(audio_adaln);
    held(prompt_adaln);
    held(audio_prompt_adaln);
    held(av_video_scale_shift);
    held(av_a2v_gate);
    held(av_audio_scale_shift);
    held(av_v2a_gate);
    return paths;
}

void TransformerGlobalWeights::prepare(runtime::CommandBuffer& commands,
                                       kernels::WeightPreparation* preparation) const {
    for (const std::optional<layers::Linear>* linear : {&patchify_proj, &audio_patchify_proj}) {
        if (linear->has_value()) {
            (*linear)->prepare(commands, preparation);
        }
    }
    for (const AdaLnWeights* weights : adaln_paths()) {
        weights->prepare(commands, preparation);
    }
    for (const std::optional<layers::Linear>* linear : {&proj_out, &audio_proj_out}) {
        if (linear->has_value()) {
            (*linear)->prepare(commands, preparation);
        }
    }
    // The output tables and the keyframe embedding, copied on the GPU or fused by an adapter.
    const auto shape = [](const TensorView& source) {
        return std::array{source.dim(0), source.dim(1)};
    };
    if (output_table.valid()) {
        prepare_tensor(*kernels_, commands, preparation, prefix_ + "scale_shift_table",
                       output_table_source_,
                       runtime::view(output_table, DType::f32, shape(output_table_source_)));
    }
    if (audio_output_table.valid()) {
        prepare_tensor(
            *kernels_, commands, preparation, prefix_ + "audio_scale_shift_table",
            audio_output_table_source_,
            runtime::view(audio_output_table, DType::f32, shape(audio_output_table_source_)));
    }
    if (keyframes.valid()) {
        prepare_tensor(*kernels_, commands, preparation, prefix_ + "keyframes_abs_pos_embedding",
                       keyframes_source_,
                       runtime::view(keyframes, DType::f16, shape(keyframes_source_)));
    }
}

std::size_t TransformerGlobalWeights::bytes() const noexcept {
    std::size_t total = (output_table.valid() ? output_table.size() : 0) +
                        (audio_output_table.valid() ? audio_output_table.size() : 0) +
                        (keyframes.valid() ? keyframes.size() : 0);
    for (const std::optional<layers::Linear>* linear :
         {&patchify_proj, &proj_out, &audio_patchify_proj, &audio_proj_out}) {
        total += linear->has_value() ? (*linear)->weight_bytes() : 0;
    }
    for (const AdaLnWeights* path : adaln_paths()) {
        total += path->bytes();
    }
    return total;
}

TransformerWeights::TransformerWeights(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                                       const TransformerFiles& files,
                                       const TransformerConfig& config, BindReport* report,
                                       BlockBind blocks,
                                       std::shared_ptr<const AdapterWeights> adapters,
                                       AudioWeights audio, VideoWeights video)
    : gpu_(&gpu),
      kernels_(&kernels),
      files_(files),
      config_(config),
      adapters_(std::move(adapters)),
      audio_(audio),
      video_(video),
      bind_(blocks) {
    require(has_audio() || has_video(),
            "transformer weights hold the video branch, the audio branch or both, not neither");
    // An adapter update to a feed-forward bias the transformer lacks binds every feed-forward
    // layer of that stream with a bias: zeros where no update lands.
    if (adapters_) {
        config_.video.ff_bias = config_.video.ff_bias || adapters_->adds_ff_bias(false);
        config_.audio.ff_bias = config_.audio.ff_bias || adapters_->adds_ff_bias(true);
    }
    if (adapters_) adapter_kernels_ = std::make_unique<kernels::AdapterFusion>(gpu);
    const auto start = std::chrono::steady_clock::now();
    const std::string blocks_prefix = config_.prefix + "transformer_blocks.";
    const std::string video_connector = config_.prefix + "video_embeddings_connector.";
    const std::string audio_connector = config_.prefix + "audio_embeddings_connector.";
    // One stage holds the part being bound, read straight from the disk; each part waits for its
    // GPU work before the next read replaces it.
    TransformerStage stage(gpu, files_, runtime::Residency::activations);
    const auto select_globals = [&](std::string_view name) {
        return !name.starts_with(blocks_prefix) && reads(name);
    };
    auto factors = start_adapter_factors(select_globals);
    stage.read([&](const TensorInfo& t) {
        const std::string_view name = t.name;
        return name.starts_with(config_.prefix) && !name.starts_with(blocks_prefix) &&
               !name.starts_with(video_connector) && !name.starts_with(audio_connector) &&
               reads(name);
    });
    std::size_t read_bytes = stage.staged_bytes();
    auto adapted = adapt_stage(stage, select_globals, {}, std::move(factors));
    global_ = std::make_unique<TransformerGlobalWeights>(
        gpu, kernels, adapted ? *adapted : static_cast<const runtime::TensorSource&>(stage),
        config_, audio_, video_);
    {
        runtime::CommandBuffer commands = gpu.begin("bind transformer globals");
        global_->prepare(commands, adapted.get());
        factors = commit_stage(gpu, commands, adapted);
    }
    if (blocks == BlockBind::now) {
        for (int i = 0; i < config_.blocks; ++i) {
            const std::string prefix = config_.block_prefix(i);
            const auto select = [&](std::string_view name) {
                return name.starts_with(prefix) && reads(name);
            };
            factors = start_adapter_factors(select, std::move(factors));
            stage.read([&](const TensorInfo& t) { return select(t.name); });
            read_bytes += stage.staged_bytes();
            adapted = adapt_stage(stage, select, {}, std::move(factors));
            runtime::CommandBuffer commands = gpu.begin("bind transformer block");
            bind_block(commands,
                       adapted ? *adapted : static_cast<const runtime::TensorSource&>(stage),
                       adapted.get());
            factors = commit_stage(gpu, commands, adapted);
        }
    }
    if (report != nullptr) {
        report->seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        report->weight_bytes = bytes();
        report->read_bytes = read_bytes;
    }
}

bool TransformerWeights::reads(std::string_view name) const {
    return (has_audio() || !audio_branch(config_, name)) &&
           (has_video() || !video_branch(config_, name));
}

std::unique_ptr<AdapterWeights::Stage> TransformerWeights::adapt_stage(
    const runtime::TensorSource& source, const std::function<bool(std::string_view)>& select,
    std::vector<runtime::Buffer> recycled, std::unique_ptr<AdapterWeights::Factors> factors) const {
    if (factors) factors->finish();
    return adapters_ ? std::make_unique<AdapterWeights::Stage>(
                           *gpu_, *kernels_, *adapter_kernels_, source, *adapters_, select,
                           std::move(recycled), true, std::move(factors))
                     : nullptr;
}

std::unique_ptr<AdapterWeights::Factors> TransformerWeights::start_adapter_factors(
    const std::function<bool(std::string_view)>& select,
    std::unique_ptr<AdapterWeights::Factors> recycled) const {
    if (!adapters_) return nullptr;
    if (!recycled) recycled = std::make_unique<AdapterWeights::Factors>(*gpu_);
    recycled->start(*adapters_, select);
    return recycled;
}

void TransformerWeights::bind_block(runtime::CommandBuffer& commands,
                                    const runtime::TensorSource& stage,
                                    kernels::WeightPreparation* preparation) {
    if (streams()) {
        const int index = next_;
        const std::string prefix = config_.block_prefix(index);
        // The storage holds no block whole until the rebind has checked every tensor.
        held_ = -1;
        if (blocks_.empty()) {
            blocks_.push_back(std::make_unique<TransformerBlockWeights>(
                *gpu_, *kernels_, stage, prefix, config_, audio_, video_));
        } else {
            blocks_.front()->rebind(stage, prefix);
        }
        blocks_.front()->prepare(commands, preparation);
        // The block's products read what the rearrangement writes.
        commands.barrier();
        held_ = index;
        next_ = (index + 1) % config_.blocks;
        return;
    }
    const int index = bound_blocks();
    require(index < config_.blocks, "every one of the transformer's " +
                                        std::to_string(config_.blocks) + " blocks is bound");
    std::unique_ptr<TransformerBlockWeights> block = std::move(ahead_);
    if (block) {
        block->rebind(stage, config_.block_prefix(index));
    } else {
        block = std::make_unique<TransformerBlockWeights>(
            *gpu_, *kernels_, stage, config_.block_prefix(index), config_, audio_, video_);
    }
    block->prepare(commands, preparation);
    // The block's products read what the rearrangement writes.
    commands.barrier();
    blocks_.push_back(std::move(block));
}

int TransformerWeights::next_block() const noexcept { return streams() ? next_ : bound_blocks(); }

void TransformerWeights::build_ahead(const runtime::TensorSource& stage, int block) {
    if (bind_ != BlockBind::later || ahead_ || bound_blocks() >= config_.blocks) {
        return;
    }
    ahead_ = std::make_unique<TransformerBlockWeights>(
        *gpu_, *kernels_, stage, config_.block_prefix(block), config_, audio_, video_);
}

const TransformerBlockWeights& TransformerWeights::block(int index) const {
    if (streams()) {
        require(index >= 0 && index == held_,
                "transformer block " + std::to_string(index) + " is not bound: the streamed " +
                    "weights hold " +
                    (held_ < 0 ? std::string("no block") : "block " + std::to_string(held_)));
        return *blocks_.front();
    }
    require(index >= 0 && index < bound_blocks(),
            "transformer block " + std::to_string(index) + " is not bound: " +
                std::to_string(bound_blocks()) + " of " + std::to_string(config_.blocks) + " are");
    return *blocks_[static_cast<std::size_t>(index)];
}

std::size_t TransformerWeights::bytes() const noexcept {
    std::size_t total = global_ != nullptr ? global_->bytes() : 0;
    for (const auto& block : blocks_) {
        total += block->bytes();
    }
    return total;
}

}  // namespace kinomtl::ltx2
