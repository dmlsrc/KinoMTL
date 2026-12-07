// LTX's text conditioning after Gemma (Diffusers' LTX-2 semantics): the feature projection, each of
// Gemma's 49 states normalized per token and the stack projected to the video's and the audio's
// widths; then each stream's connector, its rows filled to 1,024 with learned registers, 8 blocks
// of gated self-attention with split RoPE over the rows and a GELU feed-forward, and a final
// unweighted RMSNorm. The result is the transformer's text context, every row valid.
//
// The projection's weights are in LTX-2.5's Gemma 4 file (LTX-2.3's checkpoint), the connectors'
// in its transformer file, whose metadata also gives the connectors' settings. They stream as
// Gemma's layers do: each encoding reads, binds, runs and releases the projection's video half,
// then its audio half, then each connector's blocks, block i + 1 read into one of two stages while
// the GPU runs block i. So the encoder holds one projection half and its stage, or two blocks and
// two stages, beside its activations, never the whole 6 GB. The connectors' residual streams are
// F32 by default, FP16 by option; their other activations are FP16.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/kernels/values.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/ltx2/report.hpp"

namespace kinomtl::ltx2 {

// One connector's settings.
struct ConnectorConfig {
    int dim = 0;  // heads * head_dim, the stream's text width
    int heads = 0;
    int head_dim = 0;
    int blocks = 0;
    int registers = 0;
    std::string prefix;  // its tensors' names start with this, the trailing dot included
};

struct TextEncoderConfig {
    int gemma_hidden = 3840;
    int gemma_states = 49;
    ConnectorConfig video;
    ConnectorConfig audio;
    double theta = 10000.0;   // RoPE's frequency base
    int max_position = 4096;  // RoPE's largest position
    float eps = 1e-6f;
    int context_rows = 1024;  // the connectors' output rows, registers filling the rest
    std::string projection_prefix = "text_embedding_projection.";

    // The connectors' settings from the transformer file's metadata, checked against its tensors'
    // shapes. Throws kinomtl::Error for missing or inconsistent settings or tensors, and for
    // settings of LTX variants the encoder does not run: connectors without head gates or
    // feed-forward biases, RoPE other than split with float64 frequencies, or no output norm.
    static TextEncoderConfig ltx(const runtime::SafetensorsFile& transformer);
};

// How the encoder runs.
struct TextEncoderOptions {
    // The connectors' residual streams, which the projection writes: F32 or FP16.
    runtime::DType stream = runtime::DType::f32;
};

// The text context the transformer reads: F16 rows, every one valid.
struct TextContext {
    runtime::Buffer video;  // [rows, video dim]
    runtime::Buffer audio;  // [rows, audio dim]
    std::int64_t rows = 0;
};

class TextEncoder {
   public:
    // An encoder for up to `max_tokens` prompt tokens over the feature projection in `gemma` and
    // the connectors in `transformer`, which this keeps open; it reads the connectors' registers
    // now and the rest as each encoding reaches it. Throws kinomtl::Error for a missing or
    // misshapen register tensor, naming it, or a stream type other than F32 and FP16.
    TextEncoder(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                const runtime::SafetensorsFile& gemma, const runtime::SafetensorsFile& transformer,
                const TextEncoderConfig& config, std::int64_t max_tokens,
                const TextEncoderOptions& options = {});
    ~TextEncoder();
    TextEncoder(const TextEncoder&) = delete;
    TextEncoder& operator=(const TextEncoder&) = delete;

    // The context from Gemma's states [49, tokens, 3840], F32 or F16, in new buffers of its own.
    // Throws kinomtl::Error for misshapen states, more tokens than the encoder was made for or
    // than the context holds, a missing or misshapen weight, naming it, an output that is not
    // finite, or a GPU error.
    TextContext encode(const runtime::TensorView& states);
    // Waits for the product pipelines construction started building, which otherwise finish
    // beside the first run's reads, each before its first encode needs it.
    void wait_for_pipelines() {
        if (builds_) {
            builds_->wait();
        }
    }
    // Jobs that build every pipeline an encoder of `config` with `stream` makes and runs, on
    // `kernels`, for runtime::run_concurrently or a runtime::PipelineBatch started before it is
    // made: its kernels', made and dropped, then its products'. The value passes are Gemma's
    // list's.
    static std::vector<std::function<void()>> pipeline_builds(
        runtime::Gpu& gpu, const kernels::ProductKernels& kernels, const TextEncoderConfig& config,
        runtime::DType stream);

    // For validation runs: the projection alone, its two outputs in `video` [tokens, video dim]
    // and `audio` [tokens, audio dim], F32; and the connectors alone from given projections,
    // F32, F16 or BF16 [tokens, dim]. Every view is dense on the GPU, which converts each into
    // and out of the connectors' streams.
    void project(const runtime::TensorView& states, const runtime::TensorView& video,
                 const runtime::TensorView& audio);
    TextContext connect(const runtime::TensorView& video, const runtime::TensorView& audio);

    const TextEncoderConfig& config() const noexcept { return config_; }
    const TextEncoderReport& report() const noexcept { return report_; }

   private:
    struct Connector;
    struct Projection;

    // The projection's and the connectors' product pipelines.
    static std::vector<std::function<void()>> product_builds(const kernels::ProductKernels& kernels,
                                                             const TextEncoderConfig& config,
                                                             runtime::DType stream);

    // Throws kinomtl::Error for states that are not dense F32 or F16 [49, 1 to max tokens, 3840].
    void check_states(const runtime::TensorView& states) const;
    // The projection of the states into the connectors' streams, rows [0, tokens), one half at
    // a time, each half's weight released once its product has run.
    void project_into_streams(const runtime::TensorView& states);
    // Fills the streams' other rows with registers and runs both connectors, their blocks
    // streamed, into a new context, returned once it has run and its values are checked.
    TextContext run_connectors(std::int64_t tokens);

    runtime::Gpu* gpu_;
    const kernels::ProductKernels* kernels_;
    runtime::SafetensorsFile gemma_;  // the projection's file
    runtime::SafetensorsFile transformer_;
    TextEncoderConfig config_;
    std::int64_t max_tokens_;
    std::unique_ptr<kernels::ValueKernels> values_;
    std::unique_ptr<kernels::FiniteCheck> finite_;  // the context's video, then its audio
    std::unique_ptr<Projection> projection_;
    std::unique_ptr<Connector> video_;
    std::unique_ptr<Connector> audio_;
    TextEncoderReport report_;
    // Its product pipelines, building beside its first reads; last, so it goes first.
    std::optional<runtime::PipelineBatch> builds_;
};

}  // namespace kinomtl::ltx2
