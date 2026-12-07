// LTX's joint audio-video transformer run over bound weights (transformer_weights.hpp): a stage's
// preparation (its RoPE positions and timestep plan), a step's (its AdaLN timestep paths, and
// patchify), the blocks, and the output heads. An instance holds the activations for up to the
// token counts it was made for. The hidden states live in shared memory, so a caller can write a
// block's input and read its output between command buffers.
//
// A stream's tokens share its timestep unless the stage gives them a denoise mask, as image
// conditioning does: then each token's timestep is its mask times the stream's sigma, the AdaLN
// paths run once for each distinct one, the norms' modulation reads each token's own rows, and
// the gated residuals run once for each run of consecutive tokens that share a mask value.
//
// A transformer made without audio tokens runs the video alone, as LTX's forward without audio:
// each block's video self-attention, text attention and feed-forward, without the audio's
// sub-layers or the A/V attentions. Its stages, steps, patchify and output heads take no audio:
// no positions, no context, no latent and an output of no tokens. One made without video tokens
// runs the audio alone in the same way, as LTX's audio-only model does for text to audio: the
// audio's sub-layers, with no video and no A/V attention.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "engine/kernels/attention.hpp"
#include "engine/kernels/product.hpp"
#include "engine/kernels/rope.hpp"
#include "engine/kernels/sparse_attention.hpp"
#include "engine/layers/linear.hpp"
#include "engine/models/ltx2/kernels/modulation.hpp"
#include "engine/models/ltx2/kernels/rank26_projection.hpp"
#include "engine/models/ltx2/latents.hpp"
#include "engine/models/ltx2/transformer_weights.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/ltx2/report.hpp"

namespace kinomtl::ltx2 {

class LayerTap;

// The most tokens a Transformer holds activations for: no audio tokens and no audio context rows
// for one that runs the video alone, no video tokens and no video context rows for one that runs
// the audio alone.
struct TransformerShape {
    std::int64_t video_tokens = 0;
    std::int64_t audio_tokens = 0;
    std::int64_t video_context = 0;  // valid text-context rows
    std::int64_t audio_context = 0;
    // The most distinct video timesteps a step gives: one for a uniform denoise mask, and one
    // more for each other mask value image conditions give.
    int video_timesteps = 1;
    // The same of the audio: one, or two for a chunk whose carried audio is held fixed.
    int audio_timesteps = 1;
};

// The rows a stage's forwards run their products on: its video and audio tokens and context
// rows, each at most the shape's.
struct StageRows {
    std::int64_t video_tokens = 0;
    std::int64_t audio_tokens = 0;
    std::int64_t video_context = 0;
    std::int64_t audio_context = 0;
    // The lengths of the runs of video tokens that share a timestep, in order, when the stage's
    // denoise mask gives several (mask_runs); empty when one timestep serves every token. The
    // gated products run on each run.
    std::vector<std::int64_t> video_runs;
};

// The lengths of the runs of consecutive equal values of a stage's denoise mask, in order: the
// runs of tokens a Transformer::begin_stage plans for it.
std::vector<std::int64_t> mask_runs(std::span<const float> mask);

// How a Transformer computes.
struct TransformerOptions {
    // The video feed-forward through AlphaTensor's rank-26 block products (kernels/rank26.hpp)
    // in steps of at least Rank26FeedForward::kMinRows video tokens; dense products otherwise,
    // and always for the audio.
    bool rank26_feed_forward = true;
    // The video stream's attention projections of its own tokens (self-attention's queries, keys,
    // values and output, text attention's queries and output, a2v's queries and output, v2a's
    // keys and values) through rank-26 block products where Rank26Projections::layout() takes
    // their rows; dense products otherwise.
    bool rank26_projections = false;
    // The hidden states' type, F32 or F16: the residual stream between sub-layers, what patchify
    // writes, what the attentions' and feed-forwards' residual adds read and write, and what the
    // norms and the output heads read. Every other activation is F16 either way. F16 is for
    // comparison runs.
    runtime::DType hidden_states = runtime::DType::f32;
    // Sparse video self-attention on the steps that ask for it (StreamStep::sparse): its kernels,
    // routing order and scratch for the shape's video tokens, and with `sparse_first_order` the
    // first-order term's buffers too.
    bool sparse_attention = false;
    bool sparse_first_order = false;
    // The video self-attention's biased pipelines, for stages that bias it
    // (StreamStage::self_attention_bias).
    bool self_attention_bias = false;
    // The video self-attention pipeline pair for several independently biased key ranges.
    bool self_attention_biases = false;
    // Both streams' text attention's weighted pipelines, for steps with prompt weights
    // (StreamStep::text_weights).
    bool text_weights = false;
    // Temporal coherence's kernels and buffers, for steps that take it (StreamStep::coherence).
    bool coherence = false;
};

// A step's sparse video self-attention, Sol-Attn (kernels/sparse_attention.hpp): `tau` and the
// refinements, routed in the order encode_sparse_order wrote, on every block but `dense_layers`.
struct SparseStep {
    double tau = 1.0;
    SparseRefinement refinement;
    std::span<const std::int64_t> dense_layers;
};

// A step's temporal coherence (kinomtl/ltx2/coherence.hpp) on the video self-attention of every
// block: its `tau`, above 0; its window in latent frames, odd from 3, or 0 for the whole clip, each
// frame measuring over the window's frames or the clip's when it has fewer (kernels/coherence.hpp);
// whether the gate rows of the conditioning tokens, those whose mask is below 1, keep their value;
// and the stage's latent grid, which its video tokens begin with frame by frame, as RoPE's
// positions place them.
struct CoherenceStep {
    double tau = 0.0;
    std::int64_t window = 9;
    bool keep_conditions = false;
    VideoLatentShape grid;
};

// What happens around each block of a forward that encodes every block into a command buffer of
// its own, as the denoiser's steps do: the streamed bind (streamed_bind.hpp) binds a block's
// weights ahead of its compute and reads the next block's while the GPU runs it.
class BlockHook {
   public:
    virtual ~BlockHook() = default;
    // Called before the block's command buffer opens, so preparation can submit its own work.
    virtual void before_block(int block) = 0;
    // Called once the block's command buffer is committed, with the commit's event value.
    virtual void after_commit(int block, std::uint64_t value) = 0;
    // Called once the forward's GPU work, every block's included, has completed.
    virtual void after_forward() {}
    // Cumulative host preparation/encoding time; a step takes the difference around its work.
    virtual double host_seconds() const noexcept { return 0.0; }
};

// A bias on the video self-attention's logits over a rectangle, every head, in every block: the
// queries `queries` attend to the keys `keys` with `value` added to their logits, in natural-log
// units, as the Lightricks reference's self-attention mask of e^value there
// (kernels::DenseAttention::KeyBias).
struct SelfAttentionBias {
    TokenRange queries;
    TokenRange keys;
    float value = 0.0f;

    bool operator==(const SelfAttentionBias&) const = default;
};

// One stream's inputs that every step of a stage shares: its tokens' layout, which the
// transformer turns into RoPE positions and a timestep plan once, at Transformer::begin_stage.
struct StreamStage {
    // Each token's start and end on each position axis, [axes, tokens, 2]: the video's time,
    // height and width, the audio's time; time in seconds and space in pixels, as LTX's latent
    // tools make them.
    std::span<const float> positions;
    // Each token's denoise mask, [tokens], in [0, 1]: 1 where the token is generated, 1 minus
    // the strength where it holds a condition; empty when every token is generated. A token's
    // timestep is its mask times the step's sigma, in FP32; sigma itself still feeds what LTX
    // gives the scalar, the prompt's modulation and the other stream's A/V gate.
    std::span<const float> mask = {};
    // The tokens LTX-2.5's learned keyframe marker marks, at most two runs: it is added to them
    // after the patchify projection. The video's only, and empty in a run without generated
    // keyframe slots.
    std::span<const TokenRange> keyframes = {};
    // A bias on its self-attention, for a transformer made with self_attention_bias; the video's
    // only, and its steps dense.
    std::optional<SelfAttentionBias> self_attention_bias = std::nullopt;
    // Two or more nonzero biases for dense video self-attention in place of self_attention_bias.
    // They share one query range and cover disjoint, nonempty key ranges.
    std::span<const SelfAttentionBias> self_attention_biases = {};
};

// Prompt weights on a stream's text attention (prompt_weights.hpp): each context row's weight,
// F32 [context tokens] on the GPU, added to that row's logits for every token in every head, in
// natural-log units (kernels::DenseAttention::KeyWeights); the rows outside `weighted` take none
// and are not read.
struct TextWeights {
    runtime::TensorView weights;
    TokenRange weighted;
};

// One stream's inputs to a step.
struct StreamStep {
    float sigma = 0.0f;  // the noise level of every token
    // The text conditioning's valid rows, FP16 [context tokens, width]. Masked rows take no part
    // in the attention, so they are left out. It must stay valid until the step's commands
    // complete.
    runtime::TensorView context;
    // The step's sparse self-attention, read while the step is encoded; null for a dense step.
    // The video's only.
    const SparseStep* sparse = nullptr;
    // The context's prompt weights, for a transformer made with text_weights; null for none. Read
    // while the step is encoded, its buffer valid until the step's commands complete.
    const TextWeights* text_weights = nullptr;
    // The step's temporal coherence, for a transformer made with it; null for none. Read while the
    // step is encoded. The video's only.
    const CoherenceStep* coherence = nullptr;
};

class Transformer {
   public:
    // Activations for up to `shape`'s tokens over `weights`, which must outlive this.
    Transformer(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                const TransformerWeights& weights, const TransformerShape& shape,
                const TransformerOptions& options = {});
    ~Transformer();
    Transformer(const Transformer&) = delete;
    Transformer& operator=(const Transformer&) = delete;

    // Starts a stage: writes its RoPE positions on the CPU and plans its timesteps, each token's
    // row of the mask's distinct values and the runs of tokens that share one, for every step
    // until the next stage. The commands of an earlier step must have completed. Throws
    // kinomtl::Error for inputs outside the shape, a stream for a transformer without it included,
    // and then leaves no stage begun.
    void begin_stage(const StreamStage& video, const StreamStage& audio = {});

    // Expands the stage's multiple key ranges into GPU biases before its first forward.
    // A stage with a single rectangle or without biases needs no dispatch.
    void encode_stage_attention_biases(runtime::CommandBuffer& commands);

    // Encodes a step of the begun stage: its AdaLN timestep paths, each distinct timestep's
    // sinusoid written on the CPU, so the commands of an earlier step must have completed.
    // Throws kinomtl::Error, before encoding anything, without a stage or for inputs outside the
    // shape.
    void encode_step(runtime::CommandBuffer& commands, const StreamStep& video,
                     const StreamStep& audio = {});

    // Encodes a stage's routing order for its sparse steps: `grid` along a 3-D Morton curve, then
    // the video's tokens after the grid, up to `tokens`, in their order; and builds the sparse
    // attention's pipeline for the count with `refinement`'s term. Needs
    // TransformerOptions::sparse_attention.
    void encode_sparse_order(runtime::CommandBuffer& commands, const VideoLatentShape& grid,
                             std::int64_t tokens, const SparseRefinement& refinement);

    // Encodes the patchify projections of the step's FP16 token-major latents, [tokens, latent
    // channels], into the hidden states.
    void encode_patchify(runtime::CommandBuffer& commands, const runtime::TensorView& video_latent,
                         const runtime::TensorView& audio_latent = {});

    // Encodes block `index` over the hidden states, in place.
    void encode_block(runtime::CommandBuffer& commands, int index);

    // Encodes both output heads into FP16 [tokens, latent channels]. They normalize and modulate
    // the hidden states in place.
    void encode_output(runtime::CommandBuffer& commands, const runtime::Signal& video_out,
                       const runtime::Signal& audio_out = {});

    // Whether the transformer was made with audio tokens, and so runs the audio stream; and with
    // video tokens, and so runs the video stream.
    bool has_audio() const noexcept { return audio_ != nullptr; }
    bool has_video() const noexcept { return video_ != nullptr; }

    // The step's hidden states, [tokens, width] in hidden_dtype(), in shared memory; each stream's
    // only for a transformer that has it.
    runtime::Signal video() const;
    runtime::Signal audio() const;
    // TransformerOptions::hidden_states: F32, or F16.
    runtime::DType hidden_dtype() const noexcept { return hidden_dtype_; }

    // Bytes of activation buffers this holds, the rank-26 scratch included.
    std::size_t activation_bytes() const noexcept;

    // The blocks a forward runs.
    int blocks() const noexcept;

    // Jobs that build the product pipelines the forwards of `stages` run, before their weights
    // bind: the blocks' dense and rank-26 products as each call's rows choose them, patchify,
    // the AdaLN paths and the output heads, each pipeline once. For runtime::run_concurrently on
    // any thread, ahead of the first step; they read this transformer and its weights, which must
    // outlive them. A stage of tokens that share several timesteps (image conditions) also runs
    // its gated products on each run of tokens, which build at their first encode.
    std::vector<std::function<void()>> pipeline_builds(std::span<const StageRows> stages) const;
    // The same before a transformer is made: its kernels, configuration and options, the most
    // video tokens its shape will hold, none when it runs the audio alone, and whether it runs
    // audio. The jobs read `kernels` and `config`, which must outlive them.
    static std::vector<std::function<void()>> pipeline_builds(
        const kernels::ProductKernels& kernels, const TransformerConfig& config,
        const TransformerOptions& options, std::int64_t max_video_tokens, bool audio,
        std::span<const StageRows> stages);

    // Whether the video feed-forward takes rank-26 in steps of at least
    // Rank26FeedForward::kMinRows tokens: the options asked for it, the stream's widths allow it
    // and the shape holds that many tokens.
    bool rank26_feed_forward() const noexcept;
    // Whether some video attention projection takes rank-26: the options asked for them and the
    // shape holds enough tokens for one (Rank26Projections::layout()).
    bool rank26_projections() const noexcept;

    // The last step's temporal coherence, once its GPU work has completed: its tau, and each
    // block's cross-frame intensity and gain as its blocks recorded them; none for a step without.
    std::optional<CoherenceGains> coherence_gains() const;

    // The layer tap (layer_tap.hpp) the forwards copy the video stream's projection inputs into
    // while it tapes a step, which the denoiser's steps begin and end; null for none. It must
    // outlive the forwards. A taped step needs the video feed-forward's dense products and one
    // timestep for every video token: its first block throws kinomtl::Error otherwise.
    void set_layer_tap(LayerTap* tap) noexcept { tap_ = tap; }
    LayerTap* layer_tap() const noexcept { return tap_; }

   private:
    struct Stream;
    struct Keys;
    struct Coherence;

    void plan_self_attention_biases(std::span<const SelfAttentionBias> biases);
    void encode_rows(runtime::CommandBuffer& commands, const BlockTables& tables);
    // The keys and values of `source`, in one call where `projections` take it, then the keys'
    // norm.
    void encode_keys(runtime::CommandBuffer& commands, const AttentionWeights& weights,
                     const runtime::Signal& source, const Keys& keys,
                     const kernels::RopeAngles& angles, const kernels::RmsNormRope& norm,
                     const Rank26Projections* projections);
    void encode_key_norm(runtime::CommandBuffer& commands, const AttentionWeights& weights,
                         const Keys& keys, const kernels::RopeAngles& angles,
                         const kernels::RmsNormRope& norm);
    // `linear` from `input` into `output` through `projections` where they take the call, through
    // its dense product otherwise; with a gate, output = residual + gate * (input W^T + b).
    void project(runtime::CommandBuffer& commands, const Rank26Projections* projections,
                 const layers::Linear& linear, const runtime::Signal& input,
                 const runtime::Signal& output, std::uint64_t gate = 0,
                 const runtime::Signal* residual = nullptr) const;
    // One layer of a call of several on the same input rows: output = input W^T + b, with a gate
    // and a residual as Rank26Projections::Layer takes them.
    struct Projection {
        const layers::Linear* linear = nullptr;
        runtime::Signal output;
        std::uint64_t gate = 0;
        const runtime::Signal* residual = nullptr;
    };
    // Layers of the same input rows through `projections` in one call, sharing its left forms,
    // where they take it; each through its dense product otherwise.
    void project_together(runtime::CommandBuffer& commands, const Rank26Projections* projections,
                          std::span<const Projection> layers, const runtime::Signal& input) const;
    void encode_attend(runtime::CommandBuffer& commands, const AttentionWeights& weights,
                       Stream& stream, const runtime::Signal& query, const Keys& keys,
                       const kernels::RopeAngles& angles, const kernels::RmsNormRope& norm,
                       const kernels::DenseAttention& attention, std::uint64_t gate,
                       std::uint64_t gate_stride, bool query_projected = false,
                       const kernels::SparseAttentionCall* sparse = nullptr,
                       const kernels::DenseAttention::KeyBias* bias = nullptr,
                       const kernels::DenseAttention::KeyWeights* key_weights = nullptr,
                       int coherence_block = -1, std::string_view output_tap = {},
                       const kernels::DenseAttention::QueryKeyBiases* key_biases = nullptr);
    // Whether `stream` is the video stream of a step the layer tap tapes.
    bool tapping(const Stream& stream) const noexcept;
    // The step's coherence on block `block`'s call from its normed queries `q` and keys `k`: the
    // gain into the block's record and its gate rows times the gain into the scaled copy, whose
    // address it returns, its rows a row of the stream's width apart.
    std::uint64_t encode_coherence(runtime::CommandBuffer& commands, const Stream& stream,
                                   const AttentionWeights& weights, const runtime::Signal& q,
                                   const runtime::Signal& k, std::uint64_t gate,
                                   std::uint64_t gate_stride, int block);
    // Refuses a coherence grid the stage's video tokens do not begin with, frame by frame, by their
    // RoPE positions: token f x rows x columns + y x columns + x at frame f's time, row y's height
    // and column x's width, each increasing.
    void check_coherence_grid(const VideoLatentShape& grid) const;
    void encode_self_attention(runtime::CommandBuffer& commands, Stream& stream,
                               const AttentionWeights& weights,
                               const kernels::SparseAttentionCall* sparse = nullptr,
                               int block = -1);
    void encode_text_attention(runtime::CommandBuffer& commands, Stream& stream,
                               const AttentionWeights& weights);
    void encode_av_attention(runtime::CommandBuffer& commands,
                             const TransformerBlockWeights& weights);
    void encode_feed_forward(runtime::CommandBuffer& commands, Stream& stream,
                             const FeedForwardWeights& weights);

    const kernels::ProductKernels* kernels_;
    const TransformerWeights* weights_;
    runtime::DType hidden_dtype_;
    std::unique_ptr<Stream> video_;
    std::unique_ptr<Stream> audio_;
    ModulationTable table_rows_;
    HeadGate head_gate_;
    KeyframeMarker marker_;
    std::vector<TokenRange> keyframes_;           // the stage's marked video tokens
    std::optional<SelfAttentionBias> self_bias_;  // the stage's video self-attention bias
    bool self_bias_pipelines_ = false;            // made with self_attention_bias
    runtime::Buffer self_key_biases_buffer_;      // F32 scores for multiple biased key ranges
    std::optional<kernels::DenseAttention::QueryKeyBiases> self_key_biases_;
    std::vector<kernels::attention::ScaledKeyBiasRange> self_key_bias_ranges_;
    bool self_key_biases_encoded_ = false;
    bool text_weight_pipelines_ = false;  // made with text_weights
    bool stage_ = false;                  // whether begin_stage completed
    // The A/V attentions: the audio stream's heads, rotated over the time axis alone.
    kernels::RmsNormRope cross_norm_;
    kernels::DenseAttention cross_attention_;
    runtime::Buffer cross_grid_;
    int cross_padding_ = 0;
    // Sparse video self-attention: its kernels, their scratch, the routing order and the tokens it
    // holds, and the step's call with the blocks that stay dense.
    std::unique_ptr<kernels::SparseAttention> sparse_;
    std::unique_ptr<kernels::SparseAttentionScratch> sparse_scratch_;
    runtime::Buffer sparse_order_;
    std::int64_t sparse_order_tokens_ = 0;
    std::optional<kernels::SparseAttentionCall> sparse_call_;
    std::vector<bool> dense_blocks_;
    // Temporal coherence: its kernels, its buffers and the step's call, with TransformerOptions::
    // coherence.
    std::unique_ptr<Coherence> coherence_;
    LayerTap* tap_ = nullptr;  // set_layer_tap
};

}  // namespace kinomtl::ltx2
