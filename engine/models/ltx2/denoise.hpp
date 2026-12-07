// LTX's denoising over a bound transformer: a stage noises its streams to its first noise level,
// then each step runs the transformer and updates both streams in place with the stage's sampler,
// drawing an ancestral step's renoise from the stage's own stream, video then audio. A conditioned
// video stream (image conditioning) carries each token's denoise mask and its clean latent: its
// noise, its steps' timesteps and their updates follow them, every draw covering all of its tokens.
// Over a transformer made without audio tokens, the video is the only stream: no audio is drawn,
// run or updated, as LTX denoises a request without audio. Over one made without video tokens, the
// audio is, as LTX denoises text to audio: its draws are then each draw's first. A frozen audio
// stream is run but held fixed, as LTX holds a frozen modality: the transformer reads it at sigma
// 0, and it is never noised, drawn for or updated. A frozen video stream is held so, and the audio
// denoised with it; its draws are then each draw's first.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "engine/kernels/noise.hpp"
#include "engine/kernels/sampler.hpp"
#include "engine/kernels/values.hpp"
#include "engine/models/ltx2/transformer.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/ltx2/coherence.hpp"
#include "kinomtl/ltx2/report.hpp"
#include "kinomtl/sampling.hpp"

namespace kinomtl::ltx2 {

// The streams a stage denoises: token-major F16 latents in memory the CPU can read, updated in
// place, each token's positions, and the text conditioning's valid rows. A conditioned video
// stream also gives its mask, F32 [video tokens] on the GPU with the clean latent beside it, and
// the same mask on the CPU, from which the transformer takes each token's timestep. Without audio,
// the audio latent and context are empty views (rank 0) and the audio positions empty; without
// video, the same of the video, with no mask, marked tokens or grid.
struct DenoiseStreams {
    runtime::TensorView video_latent;        // [video tokens, latent channels]
    runtime::TensorView audio_latent;        // [audio tokens, latent channels]
    std::span<const float> video_positions;  // [3, video tokens, 2]
    std::span<const float> audio_positions;  // [1, audio tokens, 2]
    runtime::TensorView video_context;       // F16 [rows, video width]
    runtime::TensorView audio_context;       // F16 [rows, audio width]
    const kernels::Conditioned* video_conditioned = nullptr;
    std::span<const float> video_mask = {};  // [video tokens], with video_conditioned
    // The video tokens LTX-2.5's keyframe marker marks (StreamStep::keyframes).
    std::span<const TokenRange> video_keyframes = {};
    // The stage's latent grid, which its video tokens begin with: a sparse stage routes its
    // tokens along this grid's Morton order (Transformer::encode_sparse_order).
    VideoLatentShape video_grid = {};
    // The audio stream held fixed: the transformer reads it at sigma 0, for its tokens'
    // timesteps, its prompt modulation and the video's A/V gate, whatever the step's sigma; its
    // latent is neither noised nor updated, and no noise is drawn for it.
    bool audio_frozen = false;
    // The video stream held fixed, as a frozen audio stream is: read at sigma 0, for its tokens'
    // timesteps, its prompt modulation and the audio's A/V gate, never noised, drawn for or
    // updated, so that the audio denoises with a video it cannot change. Not with conditions or
    // marked tokens, nor beside a frozen audio stream.
    bool video_frozen = false;
    // A conditioned audio stream, a chunk's whose carried audio is held fixed: its mask and clean
    // latent as a conditioned video stream gives them, the mask's 0s the held tokens'. Not with a
    // frozen stream, which holds every token.
    const kernels::Conditioned* audio_conditioned = nullptr;
    std::span<const float> audio_mask = {};  // [audio tokens], with audio_conditioned
    // A bias on the video self-attention (StreamStage::self_attention_bias).
    std::optional<SelfAttentionBias> video_attention_bias = std::nullopt;
    // Multiple biases on the video self-attention (StreamStage::self_attention_biases).
    std::vector<SelfAttentionBias> video_attention_biases = {};
    // Each stream's prompt weights on its context's rows, which its text attention reads
    // (StreamStep::text_weights); null for none. They must outlive the stage.
    const TextWeights* video_text_weights = nullptr;
    const TextWeights* audio_text_weights = nullptr;
};

// The steps of a stage's schedule a Denoiser::stage call runs: from step `first` up to `end`, which
// it does not include; an `end` of 0 runs to the schedule's last step.
struct StageSteps {
    std::size_t first = 0;
    std::size_t end = 0;
};

// A stage's temporal coherence (kinomtl/ltx2/coherence.hpp): each step's tau, 0 for a step without
// it, one a step or none for a stage without; the window in latent frames, odd from 3, or 0 for the
// whole clip; and whether the conditioning tokens' gate rows keep their value.
struct StageCoherenceSteps {
    std::vector<double> taus;
    std::int64_t window = kCoherenceFrames;
    bool keep_conditions = false;

    // Whether a step of the stage takes it.
    bool active() const noexcept;
};

class Denoiser {
   public:
    // Buffers for steps of up to `max_video_tokens` and `max_audio_tokens` tokens over
    // `transformer`, which must outlive this: no tokens of a stream the transformer runs without.
    Denoiser(runtime::Gpu& gpu, Transformer& transformer, std::int64_t max_video_tokens,
             std::int64_t max_audio_tokens, int latent_channels);

    // Starts a stage of `streams`: the transformer writes their positions and plans their
    // timesteps once (Transformer::begin_stage), for every step until the next stage. The GPU
    // must have finished the earlier stage's steps, as step() leaves it.
    void begin_stage(const DenoiseStreams& streams);

    // Noises the streams to `sigma` with the next draws of `stream`, video then audio, to start a
    // stage, a frozen audio stream excepted; waits for the GPU.
    void noise(const DenoiseStreams& streams, float sigma, kernels::NoiseStream& stream);

    // One step from `sigma` to `sigma_next` with `sampler`, of the stage begin_stage() began with
    // the same streams. A step that renoises draws video then audio from `transition`, a frozen
    // audio stream's excepted, which it leaves as it was. `hook`, if given, sees each block, and
    // the end of the forward once the step's GPU work has completed; `sparse`, if given, makes the
    // step's video self-attention sparse (StreamStep::sparse); `coherence`, if given, gains it
    // (StreamStep::coherence), and the timing holds each block's gain.
    // Waits for the GPU, and throws kinomtl::Error, naming the stream and the first value, when a
    // latent is not finite.
    StepTiming step(const DenoiseStreams& streams, Sampler sampler, float sigma, float sigma_next,
                    kernels::NoiseStream* transition, BlockHook* hook = nullptr,
                    const SparseStep* sparse = nullptr, const CoherenceStep* coherence = nullptr);

    // A stage's step as it ends: its index from 0, the stage's steps, its times.
    using StepObserver = std::function<void(std::size_t, std::size_t, const StepTiming&)>;

    // A stage: begin_stage(), noise() to its first sigma from `initial`, then every step of
    // `sigmas`, each shown to `on_step`, if given, as it ends. `hook`, if given, sees every step's
    // blocks, as step() shows them. A step `sparse` gives a tau runs its video self-attention
    // sparse, routed along the streams' video grid; its taus are one a step, or none for a dense
    // stage. A step `coherence` gives a tau above 0 runs temporal coherence over the streams'
    // video grid, which a frozen video stream takes none of. Returns each step's times.
    // With `steps`, it runs those steps of the schedule alone, noising only when they start at its
    // first: a stage run in parts continues from the latents and noise streams the part before
    // left, each part after begin_stage(), over a transformer bound for it, so that the parts
    // together run as the whole stage runs.
    std::vector<StepTiming> stage(const DenoiseStreams& streams, std::span<const float> sigmas,
                                  Sampler sampler, kernels::NoiseStream& initial,
                                  kernels::NoiseStream* transition, BlockHook* hook = nullptr,
                                  const StepObserver& on_step = {},
                                  const StageSparseAttention& sparse = {}, StageSteps steps = {},
                                  const StageCoherenceSteps& coherence = {});

    std::size_t buffer_bytes() const noexcept;

   private:
    runtime::Gpu& gpu_;
    Transformer& transformer_;
    kernels::SamplerKernels sampler_;
    int channels_;
    runtime::Buffer video_velocity_, audio_velocity_;
    runtime::Buffer video_noise_, audio_noise_;
    std::unique_ptr<kernels::ValueKernels> values_;
    std::unique_ptr<kernels::FiniteCheck> finite_;  // a step's video latent, then its audio
    // The layout begin_stage() planned, which a step's streams must name; none before it.
    std::optional<StreamStage> video_stage_, audio_stage_;
    bool expand_video_biases_ = false;  // once in the first step's setup commands
};

// Once the commands holding `check`'s scan of `latent`, [tokens, channels], into slot `slot`
// have completed: throws kinomtl::Error when the scan found an infinity or a NaN, naming `what`,
// the token and the channel.
void require_finite_latent(const kernels::FiniteCheck& check, int slot,
                           const runtime::TensorView& latent, const std::string& what);

}  // namespace kinomtl::ltx2
