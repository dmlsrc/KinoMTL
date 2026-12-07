// LTX's Gemma text encoders (after mlx-lm's MIT Gemma 3 and Gemma 4 topologies and Transformers'
// semantics): LTX-2.3's Gemma 3 12B and LTX-2.5's LTX-tuned Gemma 4. 48 decoder layers, every sixth
// with full attention and the rest with 256-wide sliding-window heads; four norms per layer; no
// logits. The forward's result is the 49 hidden states LTX's feature projection reads: the scaled
// embedding, the outputs of layers 0 to 46, and the final norm of layer 47's.
//
// The generations differ where GemmaConfig says. Gemma 4's full-attention layers have 512-wide
// heads, one shared key-and-value projection and partial RoPE; its layers an unweighted value norm
// and a learned scalar after them; its norms scale by their weights; its scores are not scaled.
// Gemma 3's full-attention layers have the sliding layers' heads and RoPE over every pair with the
// positions divided by 8; its norms scale by 1 plus their weights; its scores are scaled by
// 1/16; it has no value norm and no scalar. Gemma 4's weights are one file; Gemma 3's are a Hugging
// Face folder's shards, some layers split between two (GemmaFiles).
//
// The weights stream from the files through two stages: layer l + 1's tensors are read while the
// GPU runs layer l, each layer's linears rearranged into FP16 just ahead of its compute and
// released after it, so the forward costs about the files' read and holds two layers. The
// residual stream is F32 by default, as the transformer's is; the products read FP16 rows and
// accumulate in FP32.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/kernels/values.hpp"
#include "engine/layers/linear.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/ltx2/report.hpp"

namespace kinomtl::ltx2 {

// A Gemma's weights: one safetensors file, or the model-*.safetensors shards of a Hugging Face
// folder in name order (its model.safetensors when it has none).
class GemmaFiles {
   public:
    // Opens `location`. Throws kinomtl::Error for a path that is neither a .safetensors file nor a
    // folder, a folder without safetensors, or a tensor named in two shards.
    explicit GemmaFiles(const std::filesystem::path& location);
    // The one file `file`, already open.
    explicit GemmaFiles(const runtime::SafetensorsFile& file);

    const std::filesystem::path& location() const noexcept { return location_; }
    std::span<const runtime::SafetensorsFile> shards() const noexcept [[clang::lifetimebound]] {
        return shards_;
    }
    // The tensor `name`, or nullptr when no shard has it.
    const runtime::TensorInfo* find(std::string_view name) const;
    // The shard that holds `name`. Throws kinomtl::Error when none does.
    std::size_t shard_of(std::string_view name) const;
    // Its bytes through its shard's mapping.
    std::span<const std::byte> bytes(std::string_view name) const [[clang::lifetimebound]];

   private:
    void index();

    std::filesystem::path location_;
    std::vector<runtime::SafetensorsFile> shards_;
    std::map<std::string, std::size_t, std::less<>> shard_by_name_;
};

struct GemmaConfig {
    std::string name = "Gemma 4";
    int vocab = 262144;
    int hidden = 3840;
    int intermediate = 15360;
    int layers = 48;
    int heads = 16;
    int head_dim = 256;  // sliding layers
    int kv_heads = 8;
    int global_head_dim = 512;  // full-attention layers
    int global_kv_heads = 1;
    float eps = 1e-6f;
    int sliding_window = 1024;
    double sliding_theta = 10000.0;
    double full_theta = 1000000.0;
    // Of a full-attention head's pairs, the fraction RoPE turns (Gemma 4's proportional RoPE; the
    // rest stay as they are), and what its positions are divided by (Gemma 3's linear scaling).
    double full_rotary_fraction = 0.25;
    double full_position_divisor = 1.0;
    // Gemma 4's full-attention layers take their values from their keys, before the key norm.
    bool full_values_from_keys = true;
    // Added to every weighted norm's weight: Gemma 3's norms scale by 1 + w.
    float norm_offset = 0.0f;
    float attention_scale = 1.0f;  // Gemma 3's: query_pre_attn_scalar^(-1/2)
    bool value_norm = true;        // Gemma 4's unweighted norm over each value head
    bool layer_scalar = true;      // Gemma 4's learned scalar after each layer
    // Whether the residual stream fits FP16. Gemma 3's leaves its range in its later layers, by
    // more than ten times on real prompts, so its hidden states are F32 only.
    bool fp16_hidden_states = true;
    // The embedding's scale: sqrt(hidden) rounded to BF16, as Transformers casts it to the BF16
    // the model was trained in: 62 for 3,840.
    float embedding_scale = 62.0f;
    std::string prefix = "model.";

    // Every sixth layer, 5, 11, ..., 47, attends over all earlier tokens.
    bool full_attention(int layer) const noexcept { return (layer + 1) % 6 == 0; }
    // The states the forward returns: the embedding, each layer's output but the last's, and
    // the final norm.
    int states() const noexcept { return layers + 1; }
    std::string layer_prefix(int layer) const;

    // LTX-2.3's Gemma 3 and LTX-2.5's Gemma 4 of `files`: the vocabulary, widths, head counts and
    // layers from the tensors' shapes, every projection checked; the attention schedule, windows,
    // RoPE, scales and norms are the generation's. Throws kinomtl::Error, naming the tensor, for a
    // missing or misshapen one, or one the generation does not have.
    static GemmaConfig ltx23(const GemmaFiles& files);
    static GemmaConfig ltx25(const GemmaFiles& files);
};

// One layer's tensors, staged from each shard that holds some of them.
class GemmaStage : public runtime::TensorSource {
   public:
    GemmaStage(runtime::Gpu& gpu, const GemmaFiles& files);
    ~GemmaStage();
    GemmaStage(const GemmaStage&) = delete;
    GemmaStage& operator=(const GemmaStage&) = delete;

    // Stages the tensors whose names start with `prefix`, releasing the stages of the shards that
    // hold none. Throws kinomtl::Error when a read fails.
    void read(const std::string& prefix);
    // A dense view of a staged tensor. Throws kinomtl::Error for one the last read did not stage.
    runtime::TensorView view(std::string_view name) const [[clang::lifetimebound]] override;
    std::size_t staged_bytes() const noexcept;

   private:
    runtime::Gpu* gpu_;
    const GemmaFiles* files_;
    std::vector<std::unique_ptr<runtime::FileStage>> stages_;  // by shard; empty where none
};

// One decoder layer's weights: its linears in FP16, rearranged for their products, the per-head
// query and key norm weights in FP16, its four norm weights in F32 and its scalar; every norm
// weight with the configuration's offset added in F32.
class GemmaLayerWeights {
   public:
    // Binds layer `layer` from `stage`, which holds its tensors: reads the scalar now; the norm
    // weights' conversion and the linears' rearrangement wait for prepare(). Throws
    // kinomtl::Error for a missing or misshapen tensor.
    GemmaLayerWeights(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                      const kernels::ValueKernels& values, const GemmaStage& stage,
                      const GemmaConfig& config, int layer);

    // A linear's output and input features and how its product reads its weight.
    struct Shape {
        std::int64_t out = 0, in = 0;
        layers::Linear::Options options;
    };
    // Layer `layer`'s linears; v absent where a full layer's values are its keys.
    struct Shapes {
        Shape q, k, o, gate, up, down;
        std::optional<Shape> v;
    };
    static Shapes shapes(const GemmaConfig& config, int layer);
    // Encodes the norm weights' conversion, offset added, and the linears' rearrangement; the
    // stage must keep the tensors until they complete.
    void prepare(runtime::CommandBuffer& commands) const;
    std::size_t bytes() const noexcept;

    bool full;
    layers::Linear q, k, o, gate, up, down;
    std::optional<layers::Linear> v;  // absent where a full layer's values are its keys
    runtime::Buffer q_norm, k_norm;   // FP16 [head dim], written as prepare() runs
    // F32 [4][hidden]: the input, post-attention, pre-feed-forward and post-feed-forward norms,
    // written as prepare() runs.
    runtime::Buffer norms;
    float scalar = 1.0f;

   private:
    GemmaLayerWeights(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                      const kernels::ValueKernels& values, const GemmaStage& stage,
                      const GemmaConfig& config, int layer, const Shapes& shapes);

    const kernels::ValueKernels* values_;
    float offset_;
    // Each norm weight as the stage holds it, and where prepare() writes it.
    std::vector<std::pair<runtime::TensorView, runtime::TensorView>> norm_copies_;
};

struct GemmaOptions {
    // The residual stream's type, F32 or F16, and the states'. F16 is how an FP16 Gemma would
    // keep them, for comparisons, and Gemma 4's only.
    runtime::DType hidden_states = runtime::DType::f32;
};

class Gemma {
   public:
    // Activations for up to `max_tokens` tokens over the Gemma of `files`, which this keeps open.
    // Binds no layer: a forward reads each as it runs it. Throws kinomtl::Error for no tokens,
    // hidden states other than F32 and F16, and F16 ones for a Gemma whose stream leaves FP16.
    Gemma(runtime::Gpu& gpu, const kernels::ProductKernels& kernels, const GemmaFiles& files,
          const GemmaConfig& config, std::int64_t max_tokens, const GemmaOptions& options = {});
    ~Gemma();
    Gemma(const Gemma&) = delete;
    Gemma& operator=(const Gemma&) = delete;

    // The whole forward over the token ids, at positions 0 onward with no padding, into the
    // states. Throws kinomtl::Error for no ids, more than the activations hold, an id past the
    // vocabulary, a state that is not finite, or a GPU error.
    GemmaReport forward(std::span<const int> ids);
    // Waits for the product pipelines construction started building, which otherwise finish
    // beside the first run's reads, each before its first encode needs it.
    void wait_for_pipelines() {
        if (builds_) {
            builds_->wait();
        }
    }
    // Jobs that build every pipeline a Gemma of `config` with `hidden_states` makes and runs, on
    // `kernels`, for runtime::run_concurrently or a runtime::PipelineBatch started before it is
    // made: its kernels' first, made and dropped, then its products'.
    static std::vector<std::function<void()>> pipeline_builds(
        runtime::Gpu& gpu, const kernels::ProductKernels& kernels, const GemmaConfig& config,
        runtime::DType hidden_states);

    // Layer `layer` alone, bound from the files, on `input` written to state slot `layer` for
    // `tokens` tokens; its output lands in state slot layer + 1, or in last_output() for the last
    // layer. For validation runs.
    void run_layer(int layer, std::int64_t tokens);

    // The states [config().states(), tokens, hidden] of the last forward or layer run, in the
    // hidden states' type, in shared memory.
    runtime::TensorView states(std::int64_t tokens) const [[clang::lifetimebound]];
    // State slot `slot` alone, [tokens, hidden].
    runtime::TensorView state(int slot, std::int64_t tokens) const [[clang::lifetimebound]];
    // Gives up the buffer that holds the states, as states() views it from its start, so that
    // they outlive the model without a copy. The model can neither run nor view states after.
    runtime::Buffer release_states();
    // The last layer's output before the final norm, [tokens, hidden].
    runtime::TensorView last_output(std::int64_t tokens) const [[clang::lifetimebound]];

    const GemmaConfig& config() const noexcept { return config_; }
    runtime::DType hidden_dtype() const noexcept { return hidden_dtype_; }
    std::int64_t max_tokens() const noexcept { return max_tokens_; }
    std::size_t activation_bytes() const noexcept;

   private:
    struct Activations;

    // The product pipelines of each kind of layer encode_layer runs.
    static std::vector<std::function<void()>> product_builds(const kernels::ProductKernels& kernels,
                                                             const GemmaConfig& config);
    void write_embedding(std::span<const int> ids);
    void encode_layer(runtime::CommandBuffer& commands, const GemmaLayerWeights& weights, int layer,
                      std::int64_t tokens);
    void encode_final_norm(runtime::CommandBuffer& commands, std::int64_t tokens);
    void clear_padding(std::int64_t tokens);

    runtime::Gpu* gpu_;
    const kernels::ProductKernels* kernels_;
    GemmaFiles files_;
    GemmaConfig config_;
    std::int64_t max_tokens_;
    runtime::DType hidden_dtype_;
    std::unique_ptr<kernels::ValueKernels> values_;
    std::unique_ptr<kernels::FiniteCheck> finite_;  // the states, once a forward has run
    std::unique_ptr<Activations> activations_;
    // Its product pipelines, building beside its first layers' reads; last, so it goes first.
    std::optional<runtime::PipelineBatch> builds_;
};

}  // namespace kinomtl::ltx2
