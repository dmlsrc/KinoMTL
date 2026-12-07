#include "engine/models/ltx2/transformer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/kernels/sparse_attention.h"
#include "engine/models/ltx2/kernels/coherence.h"
#include "engine/models/ltx2/kernels/coherence.hpp"
#include "engine/models/ltx2/kernels/rank26.hpp"
#include "engine/models/ltx2/kernels/rank26_projection.hpp"
#include "engine/models/ltx2/layer_tap.hpp"
#include "engine/models/ltx2/output_head.hpp"
#include "engine/models/ltx2/rope_grid.hpp"
#include "engine/models/ltx2/timestep.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/options.hpp"

namespace kinomtl::ltx2 {

namespace {

using kernels::DenseAttention;
using kernels::RopeAngles;
using runtime::Buffer;
using runtime::DType;
using runtime::Signal;
using runtime::TensorView;

constexpr Require require("transformer: ");

Buffer half_rows(runtime::Gpu& gpu, std::int64_t rows, std::int64_t width,
                 const std::string& label) {
    return runtime::shared_buffer(gpu, Signal::bytes(DType::f16, rows, width, 0),
                                  runtime::Residency::activations, label);
}

// Row k of a step's modulation rows for its first timestep, F32 [count, width].
std::uint64_t row_address(const Buffer& rows, int k, std::int64_t width) {
    return rows.gpu_address() + static_cast<std::uint64_t>(k * width) * sizeof(float);
}

Modulation row(const Buffer& rows, int k, std::int64_t width) {
    return {row_address(rows, k, width), 0, 0};
}

// `rows` of `first` onward of a signal, guards aside.
Signal slice(const Signal& signal, std::int64_t first, std::int64_t rows) {
    require(first >= 0 && rows >= 0 && first <= signal.length && rows <= signal.length - first,
            "a signal slice lies outside its rows");
    Signal out = signal;
    const std::size_t offset = Signal::bytes(signal.dtype, first, signal.channels, 0);
    out.length = rows;
    out.guard = 0;
    out.address += static_cast<std::uint64_t>(offset);
    if (out.host) {
        out.host = out.host.subspan(static_cast<std::size_t>(offset),
                                    Signal::bytes(signal.dtype, rows, signal.channels, 0));
    }
    return out;
}

TensorView norm_weight(const Buffer& weight [[clang::lifetimebound]], int width) {
    return runtime::view(weight, DType::f16, {width});
}

bool inside_tokens(const TokenRange& range, std::int64_t tokens) {
    return range.first >= 0 && range.count >= 0 && range.first <= tokens &&
           range.count <= tokens - range.first;
}

}  // namespace

struct Transformer::Keys {
    Signal k;
    Signal v;
};

struct Transformer::Stream {
    // With `rank26`, the feed-forward of steps of at least Rank26FeedForward::kMinRows tokens
    // runs through rank-26, so the dense products' hidden rows are only that many. The A/V
    // paths' weights are null for a stream of a transformer without the other, which runs no A/V
    // attention.
    Stream(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
           const StreamConfig& stream_config, int axes_, std::int64_t max_tokens_,
           std::int64_t max_context_, int max_heads, const AdaLnWeights& adaln_weights,
           const AdaLnWeights& prompt_weights, const AdaLnWeights* scale_shift_weights,
           const AdaLnWeights* gate_weights, double theta, bool rank26, DType hidden_,
           int max_timesteps_, const std::string& name, bool key_bias = false,
           bool key_weights = false, bool query_key_biases = false)
        : config(stream_config),
          axes(axes_),
          max_tokens(max_tokens_),
          max_context(max_context_),
          max_timesteps(max_timesteps_),
          hidden_dtype(hidden_),
          x(runtime::shared_buffer(gpu, Signal::bytes(hidden_, max_tokens_, stream_config.dim, 0),
                                   runtime::Residency::activations, name + " hidden")),
          normalized(half_rows(gpu, max_tokens_, stream_config.dim, name + " normalized")),
          q(half_rows(gpu, max_tokens_, stream_config.dim, name + " q")),
          k(half_rows(gpu, max_tokens_, stream_config.dim, name + " k")),
          v(half_rows(gpu, max_tokens_, stream_config.dim, name + " v")),
          logits(half_rows(gpu, max_tokens_, max_heads, name + " gate logits")),
          inter(half_rows(gpu,
                          rank26 ? std::min(max_tokens_, Rank26FeedForward::kMinRows) : max_tokens_,
                          stream_config.ff_inner, name + " feed-forward")),
          context_mod(half_rows(gpu, max_context_, stream_config.dim, name + " context")),
          context_k(half_rows(gpu, max_context_, stream_config.dim, name + " context k")),
          context_v(half_rows(gpu, max_context_, stream_config.dim, name + " context v")),
          positions(runtime::shared_buffer(gpu, static_cast<std::size_t>(max_tokens_ * axes_) * 4,
                                           runtime::Residency::activations, name + " positions")),
          token_rows(runtime::shared_buffer(gpu, static_cast<std::size_t>(max_tokens_) * 4,
                                            runtime::Residency::activations,
                                            name + " token timestep rows")),
          rows(runtime::shared_buffer(gpu,
                                      static_cast<std::size_t>(max_timesteps_) * 9 *
                                          static_cast<std::size_t>(stream_config.dim) * 4,
                                      runtime::Residency::activations, name + " modulation rows")),
          prompt_rows(
              runtime::shared_buffer(gpu, 2 * static_cast<std::size_t>(stream_config.dim) * 4,
                                     runtime::Residency::activations, name + " prompt rows")),
          av_rows(runtime::shared_buffer(gpu,
                                         static_cast<std::size_t>(max_timesteps_) * 4 *
                                             static_cast<std::size_t>(stream_config.dim) * 4,
                                         runtime::Residency::activations, name + " A/V rows")),
          av_gate(runtime::shared_buffer(gpu, static_cast<std::size_t>(stream_config.dim) * 4,
                                         runtime::Residency::activations, name + " A/V gate")),
          adaln(gpu, adaln_weights, max_timesteps_),
          prompt(gpu, prompt_weights, 1),
          rms(gpu, stream_config.dim, Modulate::Norm::rms, hidden_),
          plain(gpu, stream_config.dim, Modulate::Norm::none),
          self_norm(gpu, stream_config.heads, stream_config.head_dim, axes_),
          text_norm(gpu, stream_config.heads, stream_config.head_dim, 0),
          attention(gpu, stream_config.heads, stream_config.head_dim, key_bias, key_weights,
                    query_key_biases),
          head(gpu, stream_config.dim, max_timesteps_, hidden_) {
        if (scale_shift_weights != nullptr && gate_weights != nullptr) {
            cross_scale_shift.emplace(gpu, *scale_shift_weights, max_timesteps_);
            cross_gate.emplace(gpu, *gate_weights, 1);
        }
        const RopeGrid frequencies = split_rope_grid(stream_config.dim, axes_, theta);
        grid = runtime::shared_buffer(gpu, frequencies.frequencies.size() * 4,
                                      runtime::Residency::activations, name + " RoPE grid");
        grid.bytes().copy_from(std::as_bytes(std::span(frequencies.frequencies))
                                   .first(frequencies.frequencies.size() * 4));
        padding = frequencies.padding;
        if (rank26) {
            // Chunks no longer than the stream's tokens, rounded up to even.
            const std::int64_t chunk =
                std::min(Rank26FeedForward::kChunkRows, (max_tokens_ + 1) / 2 * 2);
            feed_forward = std::make_unique<Rank26FeedForward>(
                gpu, kernels, stream_config.dim, stream_config.ff_inner, chunk, hidden_);
        }
    }

    // A run of consecutive tokens that share a timestep.
    struct Run {
        std::int64_t first = 0;
        std::int64_t rows = 0;
        int timestep = 0;
    };

    const StreamConfig& config;
    int axes;
    std::int64_t max_tokens;
    std::int64_t max_context;
    int max_timesteps;
    std::int64_t tokens = 0;
    // The stage's distinct timesteps, and whether its tokens read rows of their own (token_rows),
    // or all the first; the runs of tokens that share one, in order; and the distinct mask
    // values they come from, in order of first appearance, none without a mask.
    int timesteps = 1;
    bool indexed = false;
    std::vector<Run> runs;
    std::vector<float> mask_values;
    std::int64_t context_tokens = 0;
    DType hidden_dtype;  // x's, TransformerOptions::hidden_states: F32, or F16
    TensorView context;
    // The step's prompt weights on the context rows, read by its text attention; none without.
    std::optional<TextWeights> text_weights;
    Buffer x, normalized, q, k, v, logits, inter, context_mod, context_k, context_v;
    Buffer positions;  // F32 [tokens, axes]: 2 * middle / max_position - 1
    Buffer grid;
    int padding = 0;
    Buffer token_rows;   // U32 [tokens]: each token's timestep, when indexed
    Buffer rows;         // F32 [timesteps, 9, width]: this block's rows for each timestep
    Buffer prompt_rows;  // F32 [2, width]: the text context's shift and scale
    Buffer av_rows;      // F32 [timesteps, 4, width]: the A/V attentions' scales and shifts
    Buffer av_gate;      // F32 [width]: the gate of the A/V attention into the stream
    AdaLn adaln, prompt;
    std::optional<AdaLn> cross_scale_shift, cross_gate;  // the A/V paths', with audio
    Modulate rms, plain;
    kernels::RmsNormRope self_norm, text_norm;
    kernels::DenseAttention attention;
    OutputHead head;
    std::unique_ptr<Rank26FeedForward> feed_forward;  // with rank-26
    std::unique_ptr<Rank26Projections> projections;   // with rank-26 projections

    std::int64_t width() const noexcept { return config.dim; }
    // Row k of `table`, [timesteps, count, width]: the first timestep's for every token, or each
    // token's own when indexed.
    Modulation modulation(const Buffer& table, int count, int k) const {
        return {row_address(table, k, width()), indexed ? count * width() : 0,
                indexed ? token_rows.gpu_address() : 0};
    }
    // Plans the stage's timesteps from its mask: none gives one timestep for every token; a mask
    // gives one for each distinct value, in order of first appearance, each token's row of them
    // written for the norms, and the runs of tokens that share one. A mask of one value runs as
    // the uniform stage it equals. `tokens` must be the stage's.
    void plan_mask(std::span<const float> mask, const std::string& name) {
        runs.clear();
        mask_values.clear();
        indexed = false;
        timesteps = 1;
        if (mask.empty()) {
            runs.push_back({0, tokens, 0});
            return;
        }
        require(static_cast<std::int64_t>(mask.size()) == tokens,
                "the " + name + " mask has " + std::to_string(mask.size()) + " values for " +
                    std::to_string(tokens) + " tokens");
        for (std::int64_t t = 0; t < tokens; ++t) {
            const float m = mask[static_cast<std::size_t>(t)];
            if (!(std::isfinite(m) && m >= 0.0f && m <= 1.0f)) {
                require(false, "the " + name + " mask must lie in [0, 1], not " +
                                   std::to_string(m) + " at token " + std::to_string(t));
            }
            const auto found = std::find(mask_values.begin(), mask_values.end(), m);
            const auto row = static_cast<int>(found - mask_values.begin());
            if (found == mask_values.end()) {
                require(row < max_timesteps, "the " + name + " mask has more than the " +
                                                 std::to_string(max_timesteps) +
                                                 " distinct values the transformer was made for");
                mask_values.push_back(m);
            }
            token_rows.bytes().store<std::uint32_t>(static_cast<std::size_t>(t),
                                                    static_cast<std::uint32_t>(row));
            if (runs.empty() || runs.back().timestep != row) {
                runs.push_back({t, 1, row});
            } else {
                ++runs.back().rows;
            }
        }
        timesteps = static_cast<int>(mask_values.size());
        indexed = timesteps > 1;
    }
    // A step's timesteps, times the multiplier `scale`: sigma's alone without a mask; with one,
    // each distinct mask value's, mask times sigma in FP32, in the plan's order.
    std::vector<float> step_timesteps(float sigma, float scale) const {
        if (mask_values.empty()) {
            return {sigma * scale};
        }
        std::vector<float> scaled;
        for (const float m : mask_values) {
            const float t = m * sigma;
            scaled.push_back(t * scale);
        }
        return scaled;
    }
    // Bytes from one timestep's rows of `count` to the next's.
    std::uint64_t timestep_bytes(int count) const noexcept {
        return static_cast<std::uint64_t>(count * width()) * sizeof(float);
    }
    Signal hidden() const { return Signal::in(x, hidden_dtype, tokens, config.dim, 0); }
    Signal normalized_rows(std::int64_t columns) const {
        return Signal::in(normalized, DType::f16, tokens, columns);
    }
    RopeAngles angles() const {
        return {positions.gpu_address(), axes, grid.gpu_address(), axes, padding};
    }
    // The time axis alone, axis 0 of each token's positions.
    RopeAngles time_angles(const Buffer& time_grid, int time_padding) const {
        return {positions.gpu_address(), axes, time_grid.gpu_address(), 1, time_padding};
    }
    std::size_t bytes() const noexcept {
        std::size_t total = 0;
        for (const Buffer* buffer :
             {&x, &normalized, &q, &k, &v, &logits, &inter, &context_mod, &context_k, &context_v,
              &positions, &grid, &token_rows, &rows, &prompt_rows, &av_rows, &av_gate}) {
            total += buffer->size();
        }
        return total + (feed_forward ? feed_forward->scratch_bytes() : 0) +
               (projections ? projections->scratch_bytes() : 0);
    }
};

// Temporal coherence: its kernels; a call's partial sums, one per grid position and head, for a
// grid of up to half the video tokens' positions, two frames or more; the gate rows times the gain,
// one per timestep; each block's record of the step, its CFI and gain; the step's call; and the
// grid last checked against the stage's positions.
struct Transformer::Coherence {
    Coherence(runtime::Gpu& gpu, std::int64_t max_tokens, int heads, int timesteps,
              std::int64_t width, int blocks)
        : kernels(gpu),
          partials(runtime::shared_buffer(
              gpu, static_cast<std::size_t>(std::max<std::int64_t>(max_tokens / 2, 1) * heads) * 4,
              runtime::Residency::activations, "coherence partials")),
          scaled(runtime::shared_buffer(gpu, static_cast<std::size_t>(timesteps * width) * 4,
                                        runtime::Residency::activations, "coherence gate rows")),
          records(runtime::shared_buffer(gpu, static_cast<std::size_t>(blocks) * 8,
                                         runtime::Residency::activations, "coherence records")) {}

    CoherenceKernels kernels;
    Buffer partials, scaled, records;
    std::optional<CoherenceStep> step;
    std::optional<VideoLatentShape> checked;

    std::size_t bytes() const noexcept { return partials.size() + scaled.size() + records.size(); }
};

namespace {

// A stage's positions for one stream, written as the RoPE kernel reads them: each axis's middle,
// over its largest position, mapped to [-1, 1], in FP32 as LTX computes it.
std::int64_t write_positions(const StreamStage& stage, std::span<const int> max_pos,
                             std::int64_t max_tokens, const Buffer& out, const std::string& name) {
    require(!max_pos.empty() && max_pos.size() <= 3, "a stream has one to three position axes");
    const auto axes = static_cast<int>(max_pos.size());
    require(!stage.positions.empty() && stage.positions.size() % (2 * axes) == 0,
            "the " + name + " positions must be [" + std::to_string(axes) + ", tokens, 2], not " +
                std::to_string(stage.positions.size()) + " values");
    const auto tokens = static_cast<std::int64_t>(stage.positions.size()) / (2 * axes);
    require(tokens <= max_tokens, "the stage has " + std::to_string(tokens) + " " + name +
                                      " tokens, more than the " + std::to_string(max_tokens) +
                                      " the transformer was made for");
    for (int a = 0; a < axes; ++a) {
        const auto largest = static_cast<float>(max_pos[a]);
        for (std::int64_t t = 0; t < tokens; ++t) {
            const auto at = static_cast<std::size_t>((a * tokens + t) * 2);
            const float middle = (stage.positions[at] + stage.positions[at + 1]) / 2.0f;
            const float fraction = middle / largest;
            out.bytes().store<float>(static_cast<std::size_t>(t * axes + a),
                                     fraction * 2.0f - 1.0f);
        }
    }
    return tokens;
}

void require_context(const TensorView& context, std::int64_t width, std::int64_t max_context,
                     const std::string& name) {
    require(context.dtype == DType::f16 && context.rank == 2 && context.is_dense() &&
                context.dim(1) == width && context.dim(0) > 0 && context.dim(0) <= max_context &&
                context.address % 16 == 0,
            "the " + name + " context must be dense, 16-byte aligned F16 [1 to " +
                std::to_string(max_context) + ", " + std::to_string(width) + "], not " +
                context.describe());
}

Signal signal_of(const TensorView& view, std::int64_t tokens, std::int64_t width,
                 const std::string& what) {
    require(view.dtype == DType::f16 && view.rank == 2 && view.is_dense() &&
                view.dim(0) == tokens && view.dim(1) == width,
            what + " must be dense F16 [" + std::to_string(tokens) + ", " + std::to_string(width) +
                "], not " + view.describe());
    Signal signal;
    signal.dtype = DType::f16;
    signal.length = tokens;
    signal.channels = width;
    signal.address = view.address;
    signal.host = view.host;
    return signal;
}

}  // namespace

Transformer::Transformer(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                         const TransformerWeights& weights, const TransformerShape& shape,
                         const TransformerOptions& options)
    : kernels_(&kernels),
      weights_(&weights),
      hidden_dtype_(options.hidden_states),
      table_rows_(gpu),
      head_gate_(gpu),
      marker_(gpu),
      cross_norm_(gpu, weights.config().audio.heads, weights.config().audio.head_dim, 1),
      cross_attention_(gpu, weights.config().audio.heads, weights.config().audio.head_dim) {
    const TransformerConfig& c = weights.config();
    require(shape.video_tokens >= 0 && shape.video_context >= 0 &&
                (shape.video_tokens > 0) == (shape.video_context > 0),
            "the shape gives the video both tokens and context rows, or neither, not " +
                std::to_string(shape.video_tokens) + " tokens and " +
                std::to_string(shape.video_context) + " rows");
    require(shape.audio_tokens >= 0 && shape.audio_context >= 0 &&
                (shape.audio_tokens > 0) == (shape.audio_context > 0),
            "the shape gives the audio both tokens and context rows, or neither, not " +
                std::to_string(shape.audio_tokens) + " tokens and " +
                std::to_string(shape.audio_context) + " rows");
    require(shape.video_tokens > 0 || shape.audio_tokens > 0,
            "the shape needs video tokens, audio tokens or both");
    require(
        hidden_dtype_ == DType::f32 || hidden_dtype_ == DType::f16,
        "the hidden states are F32 or F16, not " + std::string(runtime::dtype_name(hidden_dtype_)));
    // The A/V attentions rotate by the time axis over the larger of the two time ranges; both
    // streams' own rotations use the same range, so axis 0 of their positions serves as is.
    require(c.video_max_pos[0] == c.audio_max_pos, "the video and audio time ranges differ, " +
                                                       std::to_string(c.video_max_pos[0]) +
                                                       " and " + std::to_string(c.audio_max_pos));
    const int cross_inner = c.audio.heads * c.audio.head_dim;
    require(cross_inner <= c.video.dim && cross_inner <= c.audio.dim,
            "the A/V attentions are wider than a stream");
    const int max_heads = std::max(c.video.heads, c.audio.heads);
    const TransformerGlobalWeights& g = weights.global();
    const bool video_rank26 = options.rank26_feed_forward &&
                              Rank26FeedForward::supports(c.video.dim, c.video.ff_inner) &&
                              shape.video_tokens >= Rank26FeedForward::kMinRows;
    require(shape.video_timesteps >= 1, "the shape needs at least one video timestep, not " +
                                            std::to_string(shape.video_timesteps));
    require(shape.audio_timesteps >= 1, "the shape needs at least one audio timestep, not " +
                                            std::to_string(shape.audio_timesteps));
    const bool video = shape.video_tokens > 0;
    const bool audio = shape.audio_tokens > 0;
    require(!video || weights.has_video(),
            "a transformer with video tokens needs weights that hold the video branch");
    require(!audio || weights.has_audio(),
            "a transformer with audio tokens needs weights that hold the audio branch");
    // The A/V paths, which only a transformer of both streams runs.
    const bool both = video && audio;
    if (video) {
        video_ = std::make_unique<Stream>(
            gpu, kernels, c.video, 3, shape.video_tokens, shape.video_context, max_heads, *g.adaln,
            *g.prompt_adaln, both ? &*g.av_video_scale_shift : nullptr,
            both ? &*g.av_a2v_gate : nullptr, c.rope_theta, video_rank26, hidden_dtype_,
            shape.video_timesteps, "video", options.self_attention_bias, options.text_weights,
            options.self_attention_biases);
        self_bias_pipelines_ = options.self_attention_bias;
        if (options.self_attention_biases) {
            self_key_biases_buffer_ =
                gpu.new_buffer(static_cast<std::size_t>(shape.video_tokens) * sizeof(float),
                               runtime::Storage::gpu_only, runtime::Residency::activations,
                               "video self-attention key biases");
        }
    }
    if (audio) {
        audio_ = std::make_unique<Stream>(
            gpu, kernels, c.audio, 1, shape.audio_tokens, shape.audio_context, max_heads,
            *g.audio_adaln, *g.audio_prompt_adaln, both ? &*g.av_audio_scale_shift : nullptr,
            both ? &*g.av_v2a_gate : nullptr, c.rope_theta, false, hidden_dtype_,
            shape.audio_timesteps, "audio", false, options.text_weights);
    }
    text_weight_pipelines_ = options.text_weights;
    if (video && options.rank26_projections) {
        // The video tokens' projections: self and text attention's queries and self-attention's
        // keys and values, the self-attention's three in one call; a2v's queries and v2a's keys
        // and values, the keys and values in one call; the outputs into the hidden states.
        const std::int64_t inner = std::int64_t{c.video.heads} * c.video.head_dim;
        const Rank26Projections::Use uses[] = {{c.video.dim, inner, DType::f16, 3},
                                               {c.video.dim, cross_inner, DType::f16, 2},
                                               {inner, c.video.dim, hidden_dtype_, 1},
                                               {cross_inner, c.video.dim, hidden_dtype_, 1}};
        auto projections =
            std::make_unique<Rank26Projections>(gpu, kernels, uses, shape.video_tokens);
        if (!projections->empty()) {
            video_->projections = std::move(projections);
        }
    }
    const RopeGrid time = split_rope_grid(cross_inner, 1, c.rope_theta);
    cross_grid_ = runtime::shared_buffer(gpu, time.frequencies.size() * 4,
                                         runtime::Residency::activations, "A/V RoPE grid");
    cross_grid_.bytes().copy_from(
        std::as_bytes(std::span(time.frequencies)).first(time.frequencies.size() * 4));
    cross_padding_ = time.padding;
    if (options.sparse_attention) {
        require(video, "sparse attention is the video's, and the shape has no video tokens");
        require(
            c.video.head_dim == kernels::sparse_attention::kHeadDim,
            "sparse attention needs video heads of 128, not " + std::to_string(c.video.head_dim));
        sparse_ = std::make_unique<kernels::SparseAttention>(gpu, c.video.heads);
        sparse_scratch_ = std::make_unique<kernels::SparseAttentionScratch>(
            gpu, shape.video_tokens, c.video.heads, options.sparse_first_order);
        sparse_order_ =
            runtime::shared_buffer(gpu, static_cast<std::size_t>(shape.video_tokens) * 4,
                                   runtime::Residency::activations, "sparse attention order");
    }
    if (options.coherence) {
        require(video, "temporal coherence is the video's, and the shape has no video tokens");
        require(c.video.head_dim == static_cast<int>(coherence::kHeadDim),
                "temporal coherence needs video heads of " + std::to_string(coherence::kHeadDim) +
                    ", not " + std::to_string(c.video.head_dim));
        coherence_ = std::make_unique<Coherence>(gpu, shape.video_tokens, c.video.heads,
                                                 shape.video_timesteps, c.video.dim, c.blocks);
    }
}

Transformer::~Transformer() = default;

void Transformer::encode_sparse_order(runtime::CommandBuffer& commands,
                                      const VideoLatentShape& grid, std::int64_t tokens,
                                      const SparseRefinement& refinement) {
    require(sparse_ != nullptr, "the transformer was made without sparse attention");
    require(tokens > 0 && tokens <= video_->max_tokens,
            "a routing order of " + std::to_string(tokens) + " tokens is outside the shape's " +
                std::to_string(video_->max_tokens) + " video tokens");
    require(!refinement.first_order || sparse_scratch_->first_order(),
            "the first-order term needs a transformer made for it");
    sparse_->encode_order(commands, runtime::view(sparse_order_, DType::u32, {tokens}), grid.frames,
                          grid.height, grid.width);
    sparse_->build_for(tokens, refinement.first_order);
    sparse_order_tokens_ = tokens;
}

void Transformer::plan_self_attention_biases(std::span<const SelfAttentionBias> biases) {
    require(video_ && self_key_biases_buffer_.valid(),
            "multiple self-attention biases need a video transformer made with their pipelines "
            "(self_attention_biases)");
    require(biases.size() >= 2, "a single self-attention bias uses self_attention_bias");
    const std::int64_t tokens = video_->tokens;
    require(tokens <= std::numeric_limits<std::int32_t>::max(),
            "the stage has more video keys than the attention's 31-bit offsets reach");
    const TokenRange& queries = biases.front().queries;
    require(inside_tokens(queries, tokens),
            "the self-attention biases' queries must be the stage's video tokens");
    using kernels::attention::ScaledKeyBiasRange;
    self_key_bias_ranges_.reserve(biases.size());
    for (const SelfAttentionBias& bias : biases) {
        require(bias.queries == queries, "the self-attention biases must share one query range");
        require(bias.keys.count > 0 && inside_tokens(bias.keys, tokens),
                "a self-attention bias's key range must be nonempty and inside the stage");
        require(bias.value != 0.0f && std::fabs(bias.value) <= DenseAttention::kMaxKeyBias,
                "each self-attention bias must be nonzero, finite, and at most 128 in magnitude");
        self_key_bias_ranges_.push_back(
            {static_cast<std::uint32_t>(bias.keys.first),
             static_cast<std::uint32_t>(bias.keys.first + bias.keys.count),
             DenseAttention::scaled_key_bias(bias.value, video_->config.head_dim)});
    }
    std::ranges::sort(self_key_bias_ranges_, {}, &ScaledKeyBiasRange::first);
    const auto overlap = [](const ScaledKeyBiasRange& left, const ScaledKeyBiasRange& right) {
        return left.end > right.first;
    };
    require(
        std::ranges::adjacent_find(self_key_bias_ranges_, overlap) == self_key_bias_ranges_.end(),
        "the self-attention biases must cover disjoint key ranges");
    if (queries.count == 0) {
        return;
    }
    self_key_biases_ = DenseAttention::QueryKeyBiases{
        runtime::view(self_key_biases_buffer_, DType::f32, {tokens}), queries.first,
        queries.first + queries.count, self_key_bias_ranges_.front().first,
        self_key_bias_ranges_.back().end};
}

void Transformer::begin_stage(const StreamStage& video, const StreamStage& audio) {
    const TransformerConfig& c = weights_->config();
    stage_ = false;
    if (coherence_) {
        coherence_->step.reset();
        coherence_->checked.reset();
    }
    if (video_) {
        video_->tokens =
            write_positions(video, c.video_max_pos, video_->max_tokens, video_->positions, "video");
    } else {
        require(video.positions.empty() && video.mask.empty() && video.keyframes.empty(),
                "the transformer was made without video tokens, so its stages have no video");
    }
    if (audio_) {
        audio_->tokens = write_positions(audio, std::array{c.audio_max_pos}, audio_->max_tokens,
                                         audio_->positions, "audio");
    } else {
        require(audio.positions.empty() && audio.mask.empty(),
                "the transformer was made without audio tokens, so its stages have no audio");
    }
    require(audio.keyframes.empty(), "the keyframe marker marks video tokens only");
    require(video.keyframes.empty() || c.keyframes,
            "the keyframe marker needs LTX-2.5's transformer, which learns it");
    require(video.keyframes.size() <= 2, "the keyframe marker takes at most two runs of tokens");
    for (const TokenRange& range : video.keyframes) {
        require(range.first >= 0 && range.count >= 0 && range.first + range.count <= video_->tokens,
                "the marked tokens [" + std::to_string(range.first) + ", " +
                    std::to_string(range.first + range.count) + ") are outside the stage's " +
                    std::to_string(video_->tokens) + " video tokens");
    }
    keyframes_.assign(video.keyframes.begin(), video.keyframes.end());
    if (video_) {
        video_->plan_mask(video.mask, "video");
    }
    if (audio_) {
        audio_->plan_mask(audio.mask, "audio");
    }
    require(!audio.self_attention_bias && audio.self_attention_biases.empty(),
            "a self-attention bias biases the video's");
    self_bias_.reset();
    self_key_biases_.reset();
    self_key_bias_ranges_.clear();
    self_key_biases_encoded_ = false;
    require(!video.self_attention_bias || video.self_attention_biases.empty(),
            "a stage takes a single self-attention bias or multiple key biases");
    if (video.self_attention_bias) {
        const SelfAttentionBias& bias = *video.self_attention_bias;
        require(video_ && self_bias_pipelines_,
                "a self-attention bias needs a transformer made with its pipelines "
                "(self_attention_bias)");
        require(
            inside_tokens(bias.queries, video_->tokens) && inside_tokens(bias.keys, video_->tokens),
            "a self-attention bias's queries and keys must be the stage's video tokens");
        self_bias_ = bias;
    }
    if (!video.self_attention_biases.empty()) {
        plan_self_attention_biases(video.self_attention_biases);
    }
    stage_ = true;
}

void Transformer::encode_stage_attention_biases(runtime::CommandBuffer& commands) {
    require(stage_, "attention bias expansion needs a stage first (begin_stage)");
    if (self_key_biases_) {
        video_->attention.encode_key_biases(commands, self_key_biases_->score_biases,
                                            self_key_bias_ranges_);
        self_key_biases_encoded_ = true;
    }
}

void Transformer::encode_step(runtime::CommandBuffer& commands, const StreamStep& video,
                              const StreamStep& audio) {
    const TransformerConfig& c = weights_->config();
    require(stage_, "a step needs its stage first (begin_stage)");
    if (video_) {
        require_context(video.context, c.video.dim, video_->max_context, "video");
    } else {
        require(video.context.rank == 0,
                "the transformer was made without video tokens, so its steps take no video "
                "context");
    }
    if (audio_) {
        require_context(audio.context, c.audio.dim, audio_->max_context, "audio");
    } else {
        require(audio.context.rank == 0,
                "the transformer was made without audio tokens, so its steps take no audio "
                "context");
    }
    // Each stream's prompt weights, one per row of its context.
    const auto weights_of = [&](const StreamStep& step,
                                const char* name) -> std::optional<TextWeights> {
        if (step.text_weights == nullptr) {
            return std::nullopt;
        }
        const TextWeights& weights = *step.text_weights;
        const std::int64_t rows = step.context.dim(0);
        require(text_weight_pipelines_,
                std::string("prompt weights need a transformer made with their pipelines "
                            "(text_weights), for the ") +
                    name + " stream");
        require(weights.weights.dtype == DType::f32 && weights.weights.rank == 1 &&
                    weights.weights.is_dense() && weights.weights.dim(0) == rows,
                std::string("the ") + name + " stream's prompt weights must be dense F32 [" +
                    std::to_string(rows) + "], one per context row, not " +
                    weights.weights.describe());
        require(weights.weighted.first >= 0 && weights.weighted.count >= 0 &&
                    weights.weighted.first + weights.weighted.count <= rows,
                std::string("the ") + name + " stream's weighted rows must be its context's");
        return weights;
    };
    if (video_) {
        video_->context = video.context;
        video_->context_tokens = video.context.dim(0);
        video_->text_weights = weights_of(video, "video");
    }
    if (audio_) {
        audio_->context = audio.context;
        audio_->context_tokens = audio.context.dim(0);
        audio_->text_weights = weights_of(audio, "audio");
    }
    require(audio.sparse == nullptr, "sparse attention is the video's only");
    sparse_call_.reset();
    if (video.sparse != nullptr) {
        const SparseStep& sparse = *video.sparse;
        require(sparse_ != nullptr, "the transformer was made without sparse attention");
        require(sparse_order_tokens_ == video_->tokens,
                "a sparse step needs its stage's routing order of the step's " +
                    std::to_string(video_->tokens) + " video tokens");
        require(std::isfinite(sparse.tau), "a sparse step's tau must be finite");
        require(!sparse.refinement.first_order || sparse_scratch_->first_order(),
                "the first-order term needs a transformer made for it");
        dense_blocks_.assign(static_cast<std::size_t>(c.blocks), false);
        for (const std::int64_t layer : sparse.dense_layers) {
            require(layer >= 0 && layer < c.blocks, "dense layer " + std::to_string(layer) +
                                                        " is outside blocks 0 to " +
                                                        std::to_string(c.blocks - 1));
            dense_blocks_[static_cast<std::size_t>(layer)] = true;
        }
        sparse_call_ =
            kernels::SparseAttentionCall{.tau = sparse.tau,
                                         .error_routing = sparse.refinement.error_routing,
                                         .first_order = sparse.refinement.first_order};
    }
    require(audio.coherence == nullptr, "temporal coherence is the video's only");
    if (coherence_) {
        coherence_->step.reset();
    }
    if (video.coherence != nullptr) {
        const CoherenceStep& step = *video.coherence;
        require(coherence_ != nullptr, "the transformer was made without temporal coherence");
        require(
            std::isfinite(step.tau) && step.tau > 0.0,
            "a coherence step's tau must be finite and above 0, not " + std::to_string(step.tau));
        require(step.window == 0 || (step.window >= 3 && step.window % 2 == 1),
                "a coherence step's window is an odd number of latent frames from 3, or 0 for the "
                "whole clip, not " +
                    std::to_string(step.window));
        const VideoLatentShape& grid = step.grid;
        require(grid.frames >= 2 && grid.height > 0 && grid.width > 0 &&
                    grid.tokens() <= video_->tokens,
                "a coherence step's grid must hold two latent frames or more within the stage's " +
                    std::to_string(video_->tokens) + " video tokens, not " +
                    std::to_string(grid.frames) + " x " + std::to_string(grid.height) + " x " +
                    std::to_string(grid.width));
        if (coherence_->checked != grid) {
            check_coherence_grid(grid);
            coherence_->checked = grid;
        }
        coherence_->step = step;
    }
    // A stream's own paths take its tokens' timesteps; its prompt modulation its sigma, and its
    // A/V gate the other stream's. With one stream alone, the A/V paths have nothing to feed.
    std::vector<float> video_t;
    if (video_) {
        video_t = video_->step_timesteps(video.sigma, c.timestep_scale);
        const float video_prompt_t = video.sigma * c.timestep_scale;
        video_->adaln.encode(*kernels_, commands, video_t);
        video_->prompt.encode(*kernels_, commands, {&video_prompt_t, 1});
    }
    if (!audio_) {
        return;
    }
    const std::vector<float> audio_t = audio_->step_timesteps(audio.sigma, c.timestep_scale);
    const float audio_prompt_t = audio.sigma * c.timestep_scale;
    const float a2v_gate_t = audio.sigma * c.av_gate_scale;
    const float v2a_gate_t = video.sigma * c.av_gate_scale;
    if (video_) {
        video_->cross_scale_shift->encode(*kernels_, commands, video_t);
        video_->cross_gate->encode(*kernels_, commands, {&a2v_gate_t, 1});
    }
    audio_->adaln.encode(*kernels_, commands, audio_t);
    audio_->prompt.encode(*kernels_, commands, {&audio_prompt_t, 1});
    if (video_) {
        audio_->cross_scale_shift->encode(*kernels_, commands, audio_t);
        audio_->cross_gate->encode(*kernels_, commands, {&v2a_gate_t, 1});
    }
}

void Transformer::encode_patchify(runtime::CommandBuffer& commands, const TensorView& video_latent,
                                  const TensorView& audio_latent) {
    const TransformerConfig& c = weights_->config();
    require(stage_, "patchify needs a stage first (begin_stage)");
    require(video_ || video_latent.rank == 0,
            "the transformer was made without video tokens, so it patchifies no video latent");
    require(audio_ || audio_latent.rank == 0,
            "the transformer was made without audio tokens, so it patchifies no audio latent");
    const TransformerGlobalWeights& g = weights_->global();
    if (video_) {
        g.patchify_proj->encode(
            *kernels_, commands,
            signal_of(video_latent, video_->tokens, c.latent_channels, "the video latent"),
            video_->hidden());
    }
    if (!keyframes_.empty()) {
        const TokenRange none;
        const TokenRange& a = keyframes_[0];
        const TokenRange& b = keyframes_.size() > 1 ? keyframes_[1] : none;
        marker_.encode(commands, video_->hidden().rows(),
                       runtime::view(g.keyframes, DType::f16, {c.video.dim}), a.first, a.count,
                       b.first, b.count);
    }
    if (!audio_) {
        return;
    }
    g.audio_patchify_proj->encode(
        *kernels_, commands,
        signal_of(audio_latent, audio_->tokens, c.latent_channels, "the audio latent"),
        audio_->hidden());
}

void Transformer::encode_rows(runtime::CommandBuffer& commands, const BlockTables& tables) {
    const auto table = [&](int which, int first, int count) {
        const std::int64_t shape[2] = {count, tables.widths[which]};
        return TensorView::dense(
            DType::f32, shape,
            tables.address(which) + static_cast<std::uint64_t>(first * tables.widths[which]) * 4,
            nullptr);
    };
    const auto out = [](const Buffer& rows, int timesteps, int count, std::int64_t width) {
        const std::int64_t shape[3] = {timesteps, count, width};
        return TensorView::dense(DType::f32, shape, rows.gpu_address(), nullptr);
    };
    for (Stream* stream : {video_.get(), audio_.get()}) {
        if (stream == nullptr) {
            continue;
        }
        const bool video = stream == video_.get();
        const std::int64_t width = stream->width();
        table_rows_.encode(commands, table(video ? BlockTables::kVideo : BlockTables::kAudio, 0, 9),
                           stream->adaln.modulation(), 0,
                           out(stream->rows, stream->timesteps, 9, width));
        table_rows_.encode(
            commands, table(video ? BlockTables::kVideoPrompt : BlockTables::kAudioPrompt, 0, 2),
            stream->prompt.modulation(), 0, out(stream->prompt_rows, 1, 2, width));
        // The A/V attentions' rows, which a block of one stream alone does not run.
        if (!audio_ || !video_) {
            continue;
        }
        const int av = video ? BlockTables::kAvVideo : BlockTables::kAvAudio;
        table_rows_.encode(commands, table(av, 0, 4), stream->cross_scale_shift->modulation(), 0,
                           out(stream->av_rows, stream->timesteps, 4, width));
        table_rows_.encode(commands, table(av, 4, 1), stream->cross_gate->modulation(), 0,
                           out(stream->av_gate, 1, 1, width));
    }
}

void Transformer::project(runtime::CommandBuffer& commands, const Rank26Projections* projections,
                          const layers::Linear& linear, const Signal& input, const Signal& output,
                          std::uint64_t gate, const Signal* residual) const {
    if (projections != nullptr &&
        projections->encode(commands, linear.weights(), input, output, gate, residual)) {
        return;
    }
    linear.encode(*kernels_, commands, input, output, {.gate = gate, .residual = residual});
}

void Transformer::project_together(runtime::CommandBuffer& commands,
                                   const Rank26Projections* projections,
                                   std::span<const Projection> layers, const Signal& input) const {
    if (projections != nullptr) {
        // The call's weights as the projections read them; a call holds at most three layers.
        std::array<Rank26Projections::Layer, 3> views;
        require(layers.size() <= views.size(), "a call of more than three projections");
        for (std::size_t i = 0; i < layers.size(); ++i) {
            views[i] = {layers[i].linear->weights(), layers[i].output, layers[i].gate,
                        layers[i].residual};
        }
        if (projections->encode(commands, std::span(views).first(layers.size()), input)) {
            return;
        }
    }
    for (const Projection& layer : layers) {
        layer.linear->encode(*kernels_, commands, input, layer.output,
                             {.gate = layer.gate, .residual = layer.residual});
    }
}

void Transformer::encode_keys(runtime::CommandBuffer& commands, const AttentionWeights& weights,
                              const Signal& source, const Keys& keys, const RopeAngles& angles,
                              const kernels::RmsNormRope& norm,
                              const Rank26Projections* projections) {
    const Projection layers[] = {{&weights.to_k, keys.k}, {&weights.to_v, keys.v}};
    project_together(commands, projections, layers, source);
    encode_key_norm(commands, weights, keys, angles, norm);
}

void Transformer::encode_key_norm(runtime::CommandBuffer& commands, const AttentionWeights& weights,
                                  const Keys& keys, const RopeAngles& angles,
                                  const kernels::RmsNormRope& norm) {
    norm.encode(commands, keys.k.rows(), norm_weight(weights.k_norm, weights.shape.inner()),
                keys.k.rows(), angles, weights_->config().norm_eps);
}

// The queries come from `query`, the stream's normalized rows, which the attention's output then
// takes over: x += to_out(head gates * attention) * gate. The gate is the first timestep's row,
// and `gate_stride` bytes on each later timestep's, or 0 for one gate for every token. With
// `query_projected`, the stream's q rows already hold the queries. With a `coherence_block`, the
// step's temporal coherence gains the call's output (encode_coherence) through a copy of the gate
// rows times the gain: to_out has a bias, which scaling its input would leave unscaled. With an
// `output_tap`, a step the layer tap tapes copies the head-gated attention, to_out's input, under
// that name.
void Transformer::encode_attend(runtime::CommandBuffer& commands, const AttentionWeights& weights,
                                Stream& stream, const Signal& query, const Keys& keys,
                                const RopeAngles& angles, const kernels::RmsNormRope& norm,
                                const kernels::DenseAttention& attention, std::uint64_t gate,
                                std::uint64_t gate_stride, bool query_projected,
                                const kernels::SparseAttentionCall* sparse,
                                const kernels::DenseAttention::KeyBias* bias,
                                const kernels::DenseAttention::KeyWeights* key_weights,
                                int coherence_block, std::string_view output_tap,
                                const DenseAttention::QueryKeyBiases* key_biases) {
    const AttentionShape& shape = weights.shape;
    const Signal q = Signal::in(stream.q, DType::f16, query.length, shape.inner());
    const Signal logits = Signal::in(stream.logits, DType::f16, query.length, shape.heads);
    const Signal out = Signal::in(stream.normalized, DType::f16, query.length, shape.inner());
    const Rank26Projections* projections = stream.projections.get();
    if (!query_projected) {
        project(commands, projections, weights.to_q, query, q);
    }
    weights.to_gate_logits.encode(*kernels_, commands, query, logits);
    norm.encode(commands, q.rows(), norm_weight(weights.q_norm, shape.inner()), q.rows(), angles,
                weights_->config().norm_eps);
    const std::uint64_t scaled = coherence_block >= 0
                                     ? encode_coherence(commands, stream, weights, q, keys.k, gate,
                                                        gate_stride, coherence_block)
                                     : 0;
    if (sparse != nullptr) {
        sparse_->encode(commands, q.rows(), keys.k.rows(), keys.v.rows(),
                        runtime::view(sparse_order_, DType::u32, {query.length}), out.rows(),
                        *sparse, *sparse_scratch_);
    } else if (key_biases != nullptr) {
        attention.encode(commands, q.rows(), keys.k.rows(), keys.v.rows(), out.rows(), *key_biases);
    } else {
        attention.encode(commands, q.rows(), keys.k.rows(), keys.v.rows(), out.rows(), bias,
                         key_weights);
    }
    head_gate_.encode(commands, out.rows(), logits.rows(), out.rows(), shape.heads, shape.head_dim);
    if (!output_tap.empty() && tapping(stream)) {
        tap_->tap(commands, output_tap, out);
    }
    const Signal x = stream.hidden();
    // Timestep t's gate row: with coherence, the scaled copy's, but a conditioning timestep's when
    // the step keeps those; else the block's own.
    const auto gate_of = [&](int t) {
        const bool kept = scaled != 0 && coherence_->step->keep_conditions &&
                          !stream.mask_values.empty() &&
                          stream.mask_values[static_cast<std::size_t>(t)] != 1.0f;
        return scaled != 0 && !kept
                   ? scaled + static_cast<std::uint64_t>(t * stream.width()) * sizeof(float)
                   : gate + static_cast<std::uint64_t>(t) * gate_stride;
    };
    if (gate_stride == 0 || stream.runs.size() <= 1) {
        project(commands, projections, weights.to_out, out, x, gate_of(0), &x);
        return;
    }
    // Each run of tokens that share a timestep through that timestep's gate.
    for (const Stream::Run& run : stream.runs) {
        const Signal rows = slice(x, run.first, run.rows);
        project(commands, projections, weights.to_out, slice(out, run.first, run.rows), rows,
                gate_of(run.timestep), &rows);
    }
}

std::uint64_t Transformer::encode_coherence(runtime::CommandBuffer& commands, const Stream& stream,
                                            const AttentionWeights& weights, const Signal& q,
                                            const Signal& k, std::uint64_t gate,
                                            std::uint64_t gate_stride, int block) {
    Coherence& c = *coherence_;
    const CoherenceStep& step = *c.step;
    const CoherenceGrid grid{step.grid.frames, step.grid.height * step.grid.width};
    const std::int64_t heads = weights.shape.heads;
    const std::int64_t width = stream.width();
    const TensorView partials = runtime::view(c.partials, DType::f32, {grid.positions, heads});
    encode_coherence_partials(c.kernels, commands, q.rows(), k.rows(), grid, step.window, partials);
    // The block's gate rows, a row a timestep, `gate_stride` bytes apart.
    const std::int64_t rows_shape[2] = {stream.timesteps, width};
    TensorView rows = TensorView::dense(DType::f32, rows_shape, gate, {});
    rows.strides[0] = static_cast<std::int64_t>(gate_stride / sizeof(float));
    encode_coherence_finalize(
        c.kernels, commands, partials, grid, step.window, step.tau, rows,
        runtime::view(c.scaled, DType::f32, {stream.timesteps, width}),
        runtime::view(c.records, DType::f32, {2}, static_cast<std::size_t>(block) * 8));
    return c.scaled.gpu_address();
}

void Transformer::check_coherence_grid(const VideoLatentShape& grid) const {
    const runtime::HostBytes at = video_->positions.bytes();
    const std::int64_t positions = grid.height * grid.width;
    const auto value = [&](std::int64_t token, int axis) {
        return at.load<float>(static_cast<std::size_t>(token * video_->axes + axis));
    };
    std::int64_t wrong = 0;
    for (std::int64_t f = 0; f < grid.frames; ++f) {
        for (std::int64_t y = 0; y < grid.height; ++y) {
            for (std::int64_t x = 0; x < grid.width; ++x) {
                const std::int64_t token = f * positions + y * grid.width + x;
                wrong += value(token, 0) != value(f * positions, 0) ||
                         value(token, 1) != value(y * grid.width, 1) ||
                         value(token, 2) != value(x, 2);
            }
        }
        wrong += f > 0 && !(value(f * positions, 0) > value((f - 1) * positions, 0));
    }
    for (std::int64_t y = 1; y < grid.height; ++y) {
        wrong += !(value(y * grid.width, 1) > value((y - 1) * grid.width, 1));
    }
    for (std::int64_t x = 1; x < grid.width; ++x) {
        wrong += !(value(x, 2) > value(x - 1, 2));
    }
    require(wrong == 0, "a coherence step's grid of " + std::to_string(grid.frames) + " x " +
                            std::to_string(grid.height) + " x " + std::to_string(grid.width) +
                            " is not how the stage's video tokens begin: " + std::to_string(wrong) +
                            " of them break its frame-by-frame order of time, rows and columns");
}

std::optional<CoherenceGains> Transformer::coherence_gains() const {
    if (!coherence_ || !coherence_->step) {
        return std::nullopt;
    }
    const int blocks = weights_->config().blocks;
    const std::vector<float> records =
        runtime::read_floats(runtime::view(coherence_->records, DType::f32, {blocks, 2}));
    CoherenceGains out;
    out.tau = coherence_->step->tau;
    for (int block = 0; block < blocks; ++block) {
        out.cfi.push_back(records[static_cast<std::size_t>(2 * block)]);
        out.gains.push_back(records[static_cast<std::size_t>(2 * block + 1)]);
    }
    return out;
}

void Transformer::encode_self_attention(runtime::CommandBuffer& commands, Stream& stream,
                                        const AttentionWeights& weights,
                                        const kernels::SparseAttentionCall* sparse, int block) {
    const std::int64_t width = stream.width();
    const Signal normalized = stream.normalized_rows(width);
    stream.rms.encode(commands, stream.hidden().rows(), normalized.rows(),
                      stream.modulation(stream.rows, 9, 1), stream.modulation(stream.rows, 9, 0),
                      weights_->config().norm_eps);
    if (tapping(stream)) {
        tap_->tap(commands, "a1_in", normalized);
    }
    const int inner = weights.shape.inner();
    const Keys keys{Signal::in(stream.k, DType::f16, stream.tokens, inner),
                    Signal::in(stream.v, DType::f16, stream.tokens, inner)};
    // The queries, keys and values of the same rows in one call, sharing its left forms.
    const Projection layers[] = {
        {&weights.to_q, Signal::in(stream.q, DType::f16, normalized.length, inner)},
        {&weights.to_k, keys.k},
        {&weights.to_v, keys.v}};
    project_together(commands, stream.projections.get(), layers, normalized);
    encode_key_norm(commands, weights, keys, stream.angles(), stream.self_norm);
    // The stage's bias, the video's, on dense steps.
    std::optional<kernels::DenseAttention::KeyBias> bias;
    const DenseAttention::QueryKeyBiases* key_biases = nullptr;
    if (&stream == video_.get() && self_bias_) {
        require(sparse == nullptr, "a biased self-attention runs dense");
        bias = kernels::DenseAttention::KeyBias{
            .query_first = self_bias_->queries.first,
            .query_end = self_bias_->queries.first + self_bias_->queries.count,
            .key_first = self_bias_->keys.first,
            .key_end = self_bias_->keys.first + self_bias_->keys.count,
            .value = self_bias_->value};
    } else if (&stream == video_.get() && self_key_biases_) {
        require(sparse == nullptr, "a biased self-attention runs dense");
        require(self_key_biases_encoded_, "a stage's key biases need their expansion before use");
        key_biases = &*self_key_biases_;
    }
    encode_attend(commands, weights, stream, normalized, keys, stream.angles(), stream.self_norm,
                  stream.attention, row_address(stream.rows, 2, width), stream.timestep_bytes(9),
                  true, sparse, bias ? &*bias : nullptr, nullptr, block, "a1_out", key_biases);
}

void Transformer::encode_text_attention(runtime::CommandBuffer& commands, Stream& stream,
                                        const AttentionWeights& weights) {
    const std::int64_t width = stream.width();
    const float eps = weights_->config().norm_eps;
    const Signal normalized = stream.normalized_rows(width);
    stream.rms.encode(commands, stream.hidden().rows(), normalized.rows(),
                      stream.modulation(stream.rows, 9, 7), stream.modulation(stream.rows, 9, 6),
                      eps);
    const Signal context = Signal::in(stream.context_mod, DType::f16, stream.context_tokens, width);
    stream.plain.encode(commands, stream.context, context.rows(), row(stream.prompt_rows, 1, width),
                        row(stream.prompt_rows, 0, width), eps);
    if (tapping(stream)) {
        tap_->tap(commands, "a2_q", normalized);
        tap_->tap(commands, "a2_ctx", context, true);
    }
    const int inner = weights.shape.inner();
    const Keys keys{Signal::in(stream.context_k, DType::f16, stream.context_tokens, inner),
                    Signal::in(stream.context_v, DType::f16, stream.context_tokens, inner)};
    encode_keys(commands, weights, context, keys, {}, stream.text_norm, nullptr);
    std::optional<kernels::DenseAttention::KeyWeights> row_weights;
    if (stream.text_weights) {
        const TokenRange& weighted = stream.text_weights->weighted;
        row_weights = kernels::DenseAttention::KeyWeights{.weights = stream.text_weights->weights,
                                                          .first = weighted.first,
                                                          .end = weighted.first + weighted.count};
    }
    encode_attend(commands, weights, stream, normalized, keys, {}, stream.text_norm,
                  stream.attention, row_address(stream.rows, 8, width), stream.timestep_bytes(9),
                  false, nullptr, nullptr, row_weights ? &*row_weights : nullptr, -1, "a2_out");
}

// a2v adds audio context to the video and v2a video context to the audio, each from the other
// stream as it was before the other attention added to it. The A/V rows hold, in order, the a2v
// scale and shift, the v2a scale and shift, and the gate of the attention into the stream.
void Transformer::encode_av_attention(runtime::CommandBuffer& commands,
                                      const TransformerBlockWeights& weights) {
    Stream& video = *video_;
    Stream& audio = *audio_;
    const float eps = weights_->config().norm_eps;
    const std::int64_t video_width = video.width(), audio_width = audio.width();
    const Signal video_norm = video.normalized_rows(video_width);
    const Signal audio_norm = audio.normalized_rows(audio_width);
    const RopeAngles video_time = video.time_angles(cross_grid_, cross_padding_);
    const RopeAngles audio_time = audio.time_angles(cross_grid_, cross_padding_);
    const int inner = weights.audio_to_video->shape.inner();

    // a2v's keys and values, from the audio before v2a adds to it.
    audio.rms.encode(commands, audio.hidden().rows(), audio_norm.rows(),
                     audio.modulation(audio.av_rows, 4, 0), audio.modulation(audio.av_rows, 4, 1),
                     eps);
    const Keys a2v_keys{Signal::in(audio.k, DType::f16, audio.tokens, inner),
                        Signal::in(audio.v, DType::f16, audio.tokens, inner)};
    encode_keys(commands, *weights.audio_to_video, audio_norm, a2v_keys, audio_time, cross_norm_,
                nullptr);

    // v2a, its keys and values from the video before a2v adds to it.
    audio.rms.encode(commands, audio.hidden().rows(), audio_norm.rows(),
                     audio.modulation(audio.av_rows, 4, 2), audio.modulation(audio.av_rows, 4, 3),
                     eps);
    video.rms.encode(commands, video.hidden().rows(), video_norm.rows(),
                     video.modulation(video.av_rows, 4, 2), video.modulation(video.av_rows, 4, 3),
                     eps);
    const Keys v2a_keys{Signal::in(video.k, DType::f16, video.tokens, inner),
                        Signal::in(video.v, DType::f16, video.tokens, inner)};
    encode_keys(commands, *weights.video_to_audio, video_norm, v2a_keys, video_time, cross_norm_,
                video.projections.get());
    encode_attend(commands, *weights.video_to_audio, audio, audio_norm, v2a_keys, audio_time,
                  cross_norm_, cross_attention_, audio.av_gate.gpu_address(), 0);

    // a2v.
    video.rms.encode(commands, video.hidden().rows(), video_norm.rows(),
                     video.modulation(video.av_rows, 4, 0), video.modulation(video.av_rows, 4, 1),
                     eps);
    encode_attend(commands, *weights.audio_to_video, video, video_norm, a2v_keys, video_time,
                  cross_norm_, cross_attention_, video.av_gate.gpu_address(), 0);
}

void Transformer::encode_feed_forward(runtime::CommandBuffer& commands, Stream& stream,
                                      const FeedForwardWeights& weights) {
    const std::int64_t width = stream.width();
    const Signal x = stream.hidden();
    const Signal normalized = stream.normalized_rows(width);
    stream.rms.encode(commands, x.rows(), normalized.rows(), stream.modulation(stream.rows, 9, 4),
                      stream.modulation(stream.rows, 9, 3), weights_->config().norm_eps);
    // A taped step copies the input and the down projection's, which the dense products alone
    // hold for every token at once.
    const bool tap = tapping(stream);
    if (tap) {
        require(stream.runs.size() == 1,
                "the layer tap takes a step whose video tokens share one timestep, not " +
                    std::to_string(stream.runs.size()));
        tap_->tap(commands, "ff_in", normalized);
    }
    // Each run of tokens that share a timestep through that timestep's gate, the rank-26
    // products taking a run of at least their floor.
    for (const Stream::Run& run : stream.runs) {
        const std::uint64_t gate =
            row_address(stream.rows, 5, width) +
            static_cast<std::uint64_t>(run.timestep) * stream.timestep_bytes(9);
        const Signal rows = slice(x, run.first, run.rows);
        const Signal input = slice(normalized, run.first, run.rows);
        if (stream.feed_forward && run.rows >= Rank26FeedForward::kMinRows) {
            require(!tap,
                    "the layer tap needs the video feed-forward's dense products: rank26 off or "
                    "projections");
            stream.feed_forward->encode(commands, weights.up.weights(), weights.down.weights(),
                                        input, rows, gate, &rows);
            continue;
        }
        const Signal inter = Signal::in(stream.inter, DType::f16, run.rows, stream.config.ff_inner);
        weights.up.encode(*kernels_, commands, input, inter, {.gelu = true});
        if (tap) {
            tap_->tap(commands, "ff_h", inter);
        }
        weights.down.encode(*kernels_, commands, inter, rows, {.gate = gate, .residual = &rows});
    }
}

void Transformer::encode_block(runtime::CommandBuffer& commands, int index) {
    require(index >= 0 && index < weights_->config().blocks,
            "block " + std::to_string(index) + " is outside the " +
                std::to_string(weights_->config().blocks) + " blocks");
    require((video_ ? video_->tokens : audio_->tokens) > 0, "a block needs a step first");
    const TransformerBlockWeights& weights = weights_->block(index);
    encode_rows(commands, weights.tables);
    if (video_) {
        // The step's sparse video self-attention, but on the blocks that stay dense.
        const bool sparse =
            sparse_call_.has_value() && !dense_blocks_[static_cast<std::size_t>(index)];
        // The step's temporal coherence, on every block.
        encode_self_attention(commands, *video_, *weights.attn1, sparse ? &*sparse_call_ : nullptr,
                              coherence_ && coherence_->step ? index : -1);
        encode_text_attention(commands, *video_, *weights.attn2);
    }
    if (audio_) {
        encode_self_attention(commands, *audio_, *weights.audio_attn1);
        encode_text_attention(commands, *audio_, *weights.audio_attn2);
        if (video_) {
            encode_av_attention(commands, weights);
        }
    }
    if (video_) {
        encode_feed_forward(commands, *video_, *weights.ff);
    }
    if (audio_) {
        encode_feed_forward(commands, *audio_, *weights.audio_ff);
    }
}

void Transformer::encode_output(runtime::CommandBuffer& commands, const Signal& video_out,
                                const Signal& audio_out) {
    const TransformerConfig& c = weights_->config();
    require((video_ ? video_->tokens : audio_->tokens) > 0, "the output heads need a step first");
    const std::int64_t video_tokens = video_ ? video_->tokens : 0;
    const std::int64_t audio_tokens = audio_ ? audio_->tokens : 0;
    require(video_out.length == video_tokens && audio_out.length == audio_tokens,
            "the outputs must have the step's " + std::to_string(video_tokens) + " video and " +
                std::to_string(audio_tokens) + " audio tokens");
    const TransformerGlobalWeights& g = weights_->global();
    // FP16 hidden states are modulated in place; F32 ones into the normalized rows.
    const auto modulated = [](const Stream& stream) {
        return stream.hidden_dtype == DType::f16 ? stream.hidden()
                                                 : stream.normalized_rows(stream.width());
    };
    const auto token_rows = [](const Stream& stream) {
        return stream.indexed ? stream.token_rows.gpu_address() : std::uint64_t{0};
    };
    if (video_) {
        video_->head.encode(*kernels_, commands, *g.proj_out,
                            runtime::view(g.output_table, DType::f32, {2, c.video.dim}),
                            video_->adaln.embedded(), token_rows(*video_), video_->hidden(),
                            modulated(*video_), video_out, c.norm_eps);
        if (tapping(*video_)) {
            tap_->tap(commands, "out_in", modulated(*video_));
        }
    }
    if (!audio_) {
        return;
    }
    audio_->head.encode(*kernels_, commands, *g.audio_proj_out,
                        runtime::view(g.audio_output_table, DType::f32, {2, c.audio.dim}),
                        audio_->adaln.embedded(), token_rows(*audio_), audio_->hidden(),
                        modulated(*audio_), audio_out, c.norm_eps);
}

Signal Transformer::video() const {
    require(video_ != nullptr, "the transformer was made without video tokens");
    return video_->hidden();
}

Signal Transformer::audio() const {
    require(audio_ != nullptr, "the transformer was made without audio tokens");
    return audio_->hidden();
}

std::size_t Transformer::activation_bytes() const noexcept {
    return (video_ ? video_->bytes() : 0) + (audio_ ? audio_->bytes() : 0) + cross_grid_.size() +
           (sparse_scratch_ ? sparse_scratch_->bytes() + sparse_order_.size() : 0) +
           (coherence_ ? coherence_->bytes() : 0) + self_key_biases_buffer_.size();
}

int Transformer::blocks() const noexcept { return weights_->config().blocks; }

bool Transformer::tapping(const Stream& stream) const noexcept {
    return tap_ != nullptr && tap_->taping() && &stream == video_.get();
}

std::vector<std::int64_t> mask_runs(std::span<const float> mask) {
    std::vector<std::int64_t> runs;
    for (std::size_t t = 0; t < mask.size(); ++t) {
        if (t == 0 || mask[t] != mask[t - 1]) {
            runs.push_back(0);
        }
        ++runs.back();
    }
    return runs;
}

std::vector<std::function<void()>> Transformer::pipeline_builds(
    std::span<const StageRows> stages) const {
    return pipeline_builds(*kernels_, weights_->config(),
                           TransformerOptions{.rank26_feed_forward = rank26_feed_forward(),
                                              .rank26_projections = rank26_projections(),
                                              .hidden_states = hidden_dtype_},
                           video_ ? video_->max_tokens : 0, audio_ != nullptr, stages);
}

std::vector<std::function<void()>> Transformer::pipeline_builds(
    const kernels::ProductKernels& k, const TransformerConfig& c, const TransformerOptions& options,
    std::int64_t max_video_tokens, bool audio, std::span<const StageRows> stages) {
    const DType hidden = options.hidden_states;
    std::vector<std::function<void()>> jobs;
    std::set<std::string> planned;
    const auto once = [&](const std::string& key, std::function<void()> job) {
        if (planned.insert(key).second) {
            jobs.push_back(std::move(job));
        }
    };
    // A block layer's dense product from F16 rows, its gated ones adding into a residual.
    const auto dense = [&](std::int64_t in, std::int64_t out, bool bias,
                           const layers::Linear::Options& options, DType output, bool gelu,
                           bool gated) {
        const std::string key =
            "dense " + std::to_string(in) + " " + std::to_string(out) + " " + std::to_string(bias) +
            " " + std::to_string(static_cast<int>(options.layout)) + " " +
            std::to_string(options.input_blocks) + " " + std::to_string(static_cast<int>(output)) +
            " " + std::to_string(gelu) + std::to_string(gated);
        once(key, [&k, in, out, bias, options, output, gelu, gated] {
            const Signal residual;
            (void)layers::Linear::build_for(
                k, in, out, bias, options, DType::f16, output,
                {.gelu = gelu, .gate = gated ? 1u : 0u, .residual = gated ? &residual : nullptr});
        });
    };
    // A projection of `rows` video tokens, as project() and project_together() choose it: through
    // the rank-26 projections where their layout takes the rows, its dense product otherwise.
    // A layout layout() gives for rows up to the most video tokens is one the transformer's
    // projections were built with (its constructor).
    const bool projections = options.rank26_projections;
    const auto project = [&](bool through, std::int64_t rows, std::int64_t in, std::int64_t out,
                             DType output, bool gated) {
        const std::string_view axes =
            through ? Rank26Projections::layout(in, out, rows) : std::string_view();
        if (!axes.empty()) {
            once("rank26 " + std::string(axes) + " " + std::to_string(in) + " " +
                     std::to_string(out),
                 [&k, axes, in, out] { Rank26Projections::build_for(k, axes, in, out); });
            return;
        }
        dense(in, out, true, {}, output, false, gated);
    };
    // A global layer: biased, plain layout, from F16 rows.
    const auto linear = [&](std::int64_t in, std::int64_t out, DType output) {
        dense(in, out, true, {}, output, false, false);
    };
    const auto adaln = [&](std::int64_t width, int count, const std::string& name) {
        std::vector<std::function<void()>> builds =
            AdaLn::pipeline_builds(k, c.timestep_features, width, std::int64_t{count} * width);
        for (std::size_t i = 0; i < builds.size(); ++i) {
            once(name + " " + std::to_string(i), std::move(builds[i]));
        }
    };

    const StreamConfig& v = c.video;
    const StreamConfig& a = c.audio;
    const std::int64_t video_inner = std::int64_t{v.heads} * v.head_dim;
    const std::int64_t cross_inner = std::int64_t{a.heads} * a.head_dim;
    const bool feed_forward = options.rank26_feed_forward &&
                              Rank26FeedForward::supports(v.dim, v.ff_inner) &&
                              max_video_tokens >= Rank26FeedForward::kMinRows;
    for (const StageRows& stage : stages) {
        const std::int64_t tokens = stage.video_tokens;
        if (tokens > 0) {
            // The attentions' gated outputs and the feed-forward run on each run of tokens that
            // share a timestep, which is every token without a mask.
            const std::vector<std::int64_t> runs =
                stage.video_runs.size() > 1 ? stage.video_runs : std::vector<std::int64_t>{tokens};
            const auto gated_outputs = [&] {
                for (const std::int64_t run : runs) {
                    project(projections, run, video_inner, v.dim, hidden, true);
                }
            };
            // Video self-attention: queries, keys and values in one call, the gate logits, the
            // output.
            project(projections, tokens, v.dim, video_inner, DType::f16, false);
            dense(v.dim, v.heads, true, {}, DType::f16, false, false);
            gated_outputs();
            // Text attention: the context's keys and values dense, the queries and output
            // projected.
            if (stage.video_context > 0) {
                dense(v.dim, video_inner, true, {}, DType::f16, false, false);
            }
            project(projections, tokens, v.dim, video_inner, DType::f16, false);
            gated_outputs();
            // The feed-forward: rank-26 from its floor, dense below it.
            for (const std::int64_t run : runs) {
                if (feed_forward && run >= Rank26FeedForward::kMinRows) {
                    once("rank26 feed-forward",
                         [&k, &v] { Rank26FeedForward::build_for(k, v.dim, v.ff_inner); });
                } else {
                    dense(v.dim, v.ff_inner, v.ff_bias, FeedForwardWeights::up_options(v, true),
                          DType::f16, true, false);
                    dense(v.ff_inner, v.dim, v.ff_bias, FeedForwardWeights::down_options(v, true),
                          hidden, false, true);
                }
            }
        }
        if (!audio || stage.audio_tokens == 0) {
            continue;
        }
        // The audio's self and text attention, and its feed-forward, all dense.
        dense(a.dim, cross_inner, true, {}, DType::f16, false, false);
        dense(a.dim, a.heads, true, {}, DType::f16, false, false);
        dense(cross_inner, a.dim, true, {}, hidden, false, true);
        dense(a.dim, a.ff_inner, a.ff_bias, FeedForwardWeights::up_options(a, false), DType::f16,
              true, false);
        dense(a.ff_inner, a.dim, a.ff_bias, FeedForwardWeights::down_options(a, false), hidden,
              false, true);
        if (tokens == 0) {
            continue;
        }
        // a2v: the audio's keys and values dense, the video's queries and output projected; v2a:
        // the video's keys and values projected, the audio's queries and output dense.
        project(projections, tokens, v.dim, cross_inner, DType::f16, false);
        dense(v.dim, a.heads, true, {}, DType::f16, false, false);
        project(projections, tokens, cross_inner, v.dim, hidden, true);
    }
    // Patchify, the AdaLN paths and the output heads, of the streams it runs.
    const bool video = max_video_tokens > 0;
    if (video) {
        linear(c.latent_channels, v.dim, hidden);
        linear(v.dim, c.latent_channels, DType::f16);
        adaln(v.dim, 9, "video adaln");
        adaln(v.dim, 2, "video prompt");
    }
    if (audio) {
        linear(c.latent_channels, a.dim, hidden);
        linear(a.dim, c.latent_channels, DType::f16);
        if (video) {
            adaln(v.dim, 4, "video scale shift");
            adaln(v.dim, 1, "video gate");
        }
        adaln(a.dim, 9, "audio adaln");
        adaln(a.dim, 2, "audio prompt");
        if (video) {
            adaln(a.dim, 4, "audio scale shift");
            adaln(a.dim, 1, "audio gate");
        }
    }
    return jobs;
}

bool Transformer::rank26_feed_forward() const noexcept {
    return video_ != nullptr && video_->feed_forward != nullptr;
}

bool Transformer::rank26_projections() const noexcept {
    return video_ != nullptr && video_->projections != nullptr;
}

std::string_view Rank26Products::name() const noexcept {
    if (feed_forward) {
        return projections ? "all" : "feed-forward";
    }
    return projections ? "projections" : "off";
}

std::optional<Rank26Products> Rank26Products::parse(std::string_view name) noexcept {
    const Rank26Products all[] = {{false, false}, {true, false}, {false, true}, {true, true}};
    for (const Rank26Products products : all) {
        if (products.name() == name) {
            return products;
        }
    }
    return std::nullopt;
}

std::string_view SparseRefinement::name() const noexcept {
    if (error_routing) {
        return first_order ? "all" : "routing";
    }
    return first_order ? "first-order" : "off";
}

std::optional<SparseRefinement> SparseRefinement::parse(std::string_view name) noexcept {
    const SparseRefinement all[] = {{false, false}, {true, false}, {false, true}, {true, true}};
    for (const SparseRefinement refinement : all) {
        if (refinement.name() == name) {
            return refinement;
        }
    }
    return std::nullopt;
}

bool StageSparseAttention::active() const noexcept {
    return std::ranges::any_of(taus,
                               [](const std::optional<double>& tau) { return tau.has_value(); });
}

}  // namespace kinomtl::ltx2
