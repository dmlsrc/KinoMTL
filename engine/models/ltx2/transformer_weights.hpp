// LTX's joint audio-video transformer: its configuration, and its weights bound from a checkpoint,
// or a Diffusers transformer folder (transformer_files.hpp), into FP16 GPU-only storage. LTX-2.3
// and LTX-2.5 share the structure; 2.3's video feed-forward has biases and 2.5 adds a learned
// keyframe position embedding.
//
// The bind reads one block's tensors at a time from the disk into a stage (TransformerStage, a
// layers::ScaledStage over each file that holds some, which gives an FP8 checkpoint's F8 linears
// with their scales), from which the GPU converts them: it rearranges the linears' BF16 or F8
// weights into FP16 in the layouts their products run fastest in (kernels/linear.hpp), and copies
// their biases and the modulation tables, BF16, F16 or F32, into FP32 and the norm weights into
// FP16. So nothing of the 42 GB checkpoint stays in memory beside the 38
// GB of FP16 weights but the stage of one block, and nothing of it in the file cache. The
// conversion is the zero-copy rule's dtype-conversion exception, and the stage takes the place of
// the file cache's copy. The blocks can bind later instead, through the first forward
// (streamed_bind.hpp).
//
// Weights for a run without audio leave the audio branch out (AudioWeights::skip), and weights for
// a run without video, text to audio, the video branch (VideoWeights::skip): what a transformer
// made without a stream's tokens never runs is neither read nor bound.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/layers/linear.hpp"
#include "engine/models/ltx2/adapter_weights.hpp"
#include "engine/models/ltx2/transformer_files.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"

namespace kinomtl::ltx2 {

// One stream's widths.
struct StreamConfig {
    int dim = 0;  // model width, heads * head_dim
    int heads = 0;
    int head_dim = 0;
    int ff_inner = 0;  // feed-forward hidden width
    bool ff_bias = false;
};

struct TransformerConfig {
    int blocks = 48;
    StreamConfig video{4096, 32, 128, 16384, false};
    StreamConfig audio{2048, 32, 64, 8192, true};
    int latent_channels = 128;    // patchify input and output-head width, both streams
    int timestep_features = 256;  // the timestep sinusoid's width
    float norm_eps = 1e-6f;
    // RoPE and timestep constants, the same for LTX-2.3 and LTX-2.5: the largest position on
    // each axis (time in seconds, then height and width in pixels), the frequency base, and the
    // factors from a noise level to an AdaLN timestep.
    std::array<int, 3> video_max_pos{20, 2048, 2048};
    int audio_max_pos = 20;
    double rope_theta = 10000.0;
    float timestep_scale = 1000.0f;
    float av_gate_scale = 1000.0f;
    bool keyframes = false;  // LTX-2.5's learned keyframe position embedding
    std::string prefix = std::string(kTransformerPrefix);

    // LTX-2.3's or LTX-2.5's transformer, the generation-specific parts read from `files`.
    static TransformerConfig ltx(const TransformerFiles& files);

    // The start of every tensor name of block `index`, its trailing dot included.
    std::string block_prefix(int index) const;
};

// Whether the weights hold the audio branch, which only the audio stream and the A/V attentions
// run: the blocks' audio sub-layers, both A/V attentions and the audio and A/V tables, and the
// audio patchify, its AdaLN paths, the A/V AdaLN paths and the audio output head with its table.
enum class AudioWeights { bind, skip };

// Whether `name`, a tensor of the transformer `config` describes, belongs to the audio branch.
bool audio_branch(const TransformerConfig& config, std::string_view name);

// Whether the weights hold the video branch, which only the video stream and the A/V attentions
// run: every tensor of the transformer but the audio stream's own, which are the blocks' audio
// self-attention, text attention and feed-forward with their two tables, and the audio patchify,
// its AdaLN and prompt AdaLN paths and the audio output head with its table. The A/V attentions
// belong to both branches, and the text connectors to neither.
enum class VideoWeights { bind, skip };

// Whether `name`, a tensor of the transformer `config` describes, belongs to the video branch.
bool video_branch(const TransformerConfig& config, std::string_view name);

// One attention: query rows of `query_dim`, context rows of `context_dim`, `heads` heads of
// `head_dim`, projections, a per-head gate's logits, and RMSNorm over Q and K.
struct AttentionShape {
    int query_dim = 0;
    int context_dim = 0;
    int heads = 0;
    int head_dim = 0;
    int inner() const noexcept { return heads * head_dim; }
};

class AttentionWeights {
   public:
    AttentionWeights(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                     const runtime::TensorSource& stage, const std::string& prefix,
                     const AttentionShape& shape);
    // Encodes the weights' preparation, the norms' to FP16 among it, each offered to
    // `preparation` under its own name.
    void prepare(runtime::CommandBuffer& commands,
                 kernels::WeightPreparation* preparation = nullptr) const;
    // Points the weights at the attention `prefix` names in `stage`, checked as the constructor
    // checks them, keeping their storage: the next prepare() writes it from them.
    void rebind(const runtime::TensorSource& stage, const std::string& prefix);
    std::size_t bytes() const noexcept;

    AttentionShape shape;
    layers::Linear to_q, to_k, to_v, to_out, to_gate_logits;
    runtime::Buffer q_norm, k_norm;  // FP16 [inner], written as prepare() runs

   private:
    const kernels::ProductKernels* kernels_;
    std::string q_norm_key_, k_norm_key_;
    runtime::TensorView q_norm_source_, k_norm_source_;  // as the stage holds them
};

class FeedForwardWeights {
   public:
    FeedForwardWeights(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                       const runtime::TensorSource& stage, const std::string& prefix,
                       const StreamConfig& stream, bool video);
    void prepare(runtime::CommandBuffer& commands,
                 kernels::WeightPreparation* preparation = nullptr) const;
    // As AttentionWeights::rebind.
    void rebind(const runtime::TensorSource& stage, const std::string& prefix);
    std::size_t bytes() const noexcept;

    // How each product reads its weight, for a stream's feed-forward: the video's or the audio's.
    static layers::Linear::Options up_options(const StreamConfig& stream, bool video);
    static layers::Linear::Options down_options(const StreamConfig& stream, bool video);

    layers::Linear up;    // dim to ff_inner, GELU after it
    layers::Linear down;  // ff_inner to dim
};

// A block's FP32 modulation tables, each [rows][width] with rows packed one after another in this
// order: the video table [9][video], its prompt table [2][video], the audio table [9][audio], its
// prompt table [2][audio], the A/V tables [5][audio] and [5][video]. The GPU writes them as the
// block's prepare() runs: each copied from its staged source, or fused there by an adapter that
// targets it. Without the audio branch, its four tables have no rows and take no room; without the
// video branch, its four, the video's two and the A/V tables.
struct BlockTables {
    static constexpr int kVideo = 0, kVideoPrompt = 1, kAudio = 2, kAudioPrompt = 3, kAvAudio = 4,
                         kAvVideo = 5, kCount = 6;
    runtime::Buffer values;
    std::array<std::int64_t, kCount> offsets{};  // in floats
    std::array<std::int64_t, kCount> rows{};
    std::array<std::int64_t, kCount> widths{};
    std::array<std::string, kCount> keys;             // each table's tensor name
    std::array<runtime::TensorView, kCount> sources;  // each as the stage holds it
    std::uint64_t address(int table) const noexcept {
        return values.gpu_address() + static_cast<std::uint64_t>(offsets[table]) * 4;
    }
};

// A block's weights; without the audio branch (AudioWeights::skip), its audio sub-layers and A/V
// attentions are absent, and without the video branch (VideoWeights::skip) its video sub-layers
// and A/V attentions; `stage` need not hold the tensors of what is absent.
class TransformerBlockWeights {
   public:
    TransformerBlockWeights(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                            const runtime::TensorSource& stage, const std::string& prefix,
                            const TransformerConfig& config,
                            AudioWeights audio = AudioWeights::bind,
                            VideoWeights video = VideoWeights::bind);
    void prepare(runtime::CommandBuffer& commands,
                 kernels::WeightPreparation* preparation = nullptr) const;
    // Points the weights at the block `prefix` names in `stage`, every tensor checked as the
    // constructor checks it, keeping their storage: the next prepare() writes it from them.
    // Throws kinomtl::Error for a missing or misshapen tensor, which can leave the weights
    // pointing at two blocks' tensors.
    void rebind(const runtime::TensorSource& stage, const std::string& prefix);
    std::size_t bytes() const noexcept;

    // The video branch's, absent without it.
    std::optional<AttentionWeights> attn1, attn2;
    // The audio branch's, absent without it; the A/V attentions are both branches'.
    std::optional<AttentionWeights> audio_attn1, audio_attn2, audio_to_video, video_to_audio;
    std::optional<FeedForwardWeights> ff;        // the video branch's
    std::optional<FeedForwardWeights> audio_ff;  // the audio branch's
    BlockTables tables;

   private:
    const kernels::ProductKernels* kernels_;
};

// AdaLN's timestep path: linear_1 (sinusoid to the embedding's width), SiLU, linear_2, then SiLU
// and `linear` into `count` modulation rows of the width.
class AdaLnWeights {
   public:
    // The transformer's, under `prefix`: emb.timestep_embedder.linear_1 and linear_2, and linear;
    // its embedding as wide as its modulation rows.
    AdaLnWeights(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                 const runtime::TensorSource& stage, const std::string& prefix, int width,
                 int timestep_features, int count);
    // A path whose layers have other names, its embedding `embedding` wide, as the diffusion
    // video decoder's t_embedder and shared AdaLN are.
    AdaLnWeights(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                 const runtime::TensorSource& stage, const std::string& linear_1_name,
                 const std::string& linear_2_name, const std::string& linear_name, int embedding,
                 int width, int timestep_features, int count);
    void prepare(runtime::CommandBuffer& commands,
                 kernels::WeightPreparation* preparation = nullptr) const;
    std::size_t bytes() const noexcept;

    int width;
    int count;
    layers::Linear linear_1, linear_2, linear;
};

// What lies outside the blocks: patchify, the AdaLN timestep paths, the output heads and their
// tables, and LTX-2.5's keyframe embedding. The text connectors are not part of it. Without the
// audio branch (AudioWeights::skip), the audio's and the A/V parts are absent, and without the
// video branch (VideoWeights::skip), the video's and the A/V parts; `stage` need not hold the
// tensors of what is absent.
class TransformerGlobalWeights {
   public:
    TransformerGlobalWeights(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                             const runtime::TensorSource& stage, const TransformerConfig& config,
                             AudioWeights audio = AudioWeights::bind,
                             VideoWeights video = VideoWeights::bind);
    void prepare(runtime::CommandBuffer& commands,
                 kernels::WeightPreparation* preparation = nullptr) const;
    std::size_t bytes() const noexcept;

    // The video branch's, absent without it.
    std::optional<layers::Linear> patchify_proj, proj_out;
    std::optional<AdaLnWeights> adaln, prompt_adaln;
    // The audio branch's, absent without it; the A/V paths are both branches'.
    std::optional<layers::Linear> audio_patchify_proj, audio_proj_out;
    std::optional<AdaLnWeights> audio_adaln, audio_prompt_adaln;
    std::optional<AdaLnWeights> av_video_scale_shift, av_a2v_gate, av_audio_scale_shift,
        av_v2a_gate;
    // Written by the GPU as prepare() runs, copied from the stage or fused by an adapter.
    runtime::Buffer output_table;        // F32 [2][video], the video branch's
    runtime::Buffer audio_output_table;  // F32 [2][audio], the audio branch's
    runtime::Buffer keyframes;           // FP16 [video], LTX-2.5's, the video branch's

   private:
    // The AdaLN paths it holds, in the order they prepare.
    std::vector<const AdaLnWeights*> adaln_paths() const;

    const kernels::ProductKernels* kernels_;
    std::string prefix_;
    runtime::TensorView output_table_source_, audio_output_table_source_, keyframes_source_;
};

struct BindReport {
    double seconds = 0.0;
    std::size_t weight_bytes = 0;  // FP16 weights and norm weights, F32 tables; not biases
    // The tensors' bytes the bind read from the files into its stages, as they hold them.
    std::size_t read_bytes = 0;
};

// When the blocks bind: all of them before the constructor returns; later, one at a time in order
// through bind_block, as the streamed bind binds them through the first forward and keeps them; or
// in every forward, each through bind_block into the one block's storage the weights keep, just
// ahead of its compute, as the streamed transformer binds them (streamed_bind.hpp).
enum class BlockBind { now, later, every_forward };

class TransformerWeights {
   public:
    // Binds the global weights of the transformer in `files`, a native file or a Diffusers
    // folder alike, and, with BlockBind::now, every
    // block; with AudioWeights::skip, neither reads nor binds the audio branch, nor fuses an
    // adapter's targets there, and with VideoWeights::skip the same of the video branch. Throws
    // kinomtl::Error for weights without either branch, and for a missing or misshapen tensor,
    // naming it, before that part's GPU work. With BlockBind::later, `gpu` and `kernels` must
    // outlive this.
    TransformerWeights(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                       const TransformerFiles& files, const TransformerConfig& config,
                       BindReport* report = nullptr, BlockBind blocks = BlockBind::now,
                       std::shared_ptr<const AdapterWeights> adapters = {},
                       AudioWeights audio = AudioWeights::bind,
                       VideoWeights video = VideoWeights::bind);

    // Whether the weights hold the audio branch, and the video branch.
    bool has_audio() const noexcept { return audio_ == AudioWeights::bind; }
    bool has_video() const noexcept { return video_ == VideoWeights::bind; }
    // Whether the binds read tensor `name` of the files, by its native name, where it is the
    // transformer's: every one, but the audio branch's without it and the video branch's without
    // that. A bind reads a part's tensors that this passes, and fuses adapters into them alone.
    bool reads(std::string_view name) const;

    // Prepare a staged overlay before beginning its command buffer. Pass it to weight
    // preparation to register final destinations, the tables' included, then submit its fusion
    // before the first consumer. Retain it through completion and check its GPU status. With no
    // adapters, returns nullptr.
    std::unique_ptr<AdapterWeights::Stage> adapt_stage(
        const runtime::TensorSource& source, const std::function<bool(std::string_view)>& select,
        std::vector<runtime::Buffer> recycled = {},
        std::unique_ptr<AdapterWeights::Factors> factors = {}) const;

    // Start factor reads before the base read. A completed slot's factor storage may be reused.
    // With no adapters this returns nullptr without allocating a reader or buffer.
    std::unique_ptr<AdapterWeights::Factors> start_adapter_factors(
        const std::function<bool(std::string_view)>& select,
        std::unique_ptr<AdapterWeights::Factors> recycled = {}) const;

    // Binds block next_block() from `stage`, which holds its tensors (those whose names start
    // with its config().block_prefix): encodes into `commands` the GPU work that converts them
    // into the block's storage, except for the weights and tables `preparation` registers writers
    // for. Submit that work and any registered writes before the block's compute. The stage must
    // keep the tensors until that work completes. With BlockBind::every_forward the storage is
    // the one block's the weights keep: every command buffer runs after the work committed
    // before it, so the bind rewrites it only once the compute of the block it held is done.
    // Throws kinomtl::Error, before encoding anything, once every block is bound or for a missing
    // or misshapen tensor.
    void bind_block(runtime::CommandBuffer& commands, const runtime::TensorSource& stage,
                    kernels::WeightPreparation* preparation = nullptr);
    // The block bind_block binds next: the first one not bound, or with BlockBind::every_forward
    // the one after the block the storage holds, block 0 after the last and to begin with.
    int next_block() const noexcept;
    // With BlockBind::later: makes the storage of block next_block() before its bind, from the
    // tensors of `block` in `stage`, any block's since every block has the same shapes, so that
    // bind_block only points it at its own tensors, as the streamed bind does while the next
    // block's read is in flight. Its buffers keep the labels of the block it was made from. Does
    // nothing once that storage is made or every block is bound, or with the other ways to bind.
    void build_ahead(const runtime::TensorSource& stage, int block);
    // Whether the weights bind every block in every forward (BlockBind::every_forward).
    bool streams() const noexcept { return bind_ == BlockBind::every_forward; }

    const TransformerConfig& config() const noexcept { return config_; }
    const TransformerGlobalWeights& global() const noexcept { return *global_; }
    // Throws kinomtl::Error for a block that is not bound, which with BlockBind::every_forward is
    // any block but the one the storage holds.
    const TransformerBlockWeights& block(int index) const;
    // The blocks bound so far, from block 0; with BlockBind::every_forward, the blocks the
    // storage was made for: none before the first bind, one after.
    int bound_blocks() const noexcept { return static_cast<int>(blocks_.size()); }
    // The global weights' bytes and every block storage's: with BlockBind::every_forward, one
    // block's.
    std::size_t bytes() const noexcept;

   private:
    runtime::Gpu* gpu_;
    const kernels::ProductKernels* kernels_;
    TransformerFiles files_;
    TransformerConfig config_;
    std::shared_ptr<const AdapterWeights> adapters_;
    AudioWeights audio_;
    VideoWeights video_;
    std::unique_ptr<kernels::AdapterFusion> adapter_kernels_;
    std::unique_ptr<TransformerGlobalWeights> global_;
    std::vector<std::unique_ptr<TransformerBlockWeights>> blocks_;
    BlockBind bind_;
    std::unique_ptr<TransformerBlockWeights> ahead_;  // build_ahead's, for the next block
    // With BlockBind::every_forward: the block the storage holds, -1 for none, and the next.
    int held_ = -1;
    int next_ = 0;
};

}  // namespace kinomtl::ltx2
