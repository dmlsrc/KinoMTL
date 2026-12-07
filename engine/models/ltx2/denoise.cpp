#include "engine/models/ltx2/denoise.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "engine/kernels/sampler.hpp"
#include "engine/models/ltx2/layer_tap.hpp"
#include "engine/runtime/clock.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/sampling.hpp"
#include "kinomtl/text/numbers.hpp"

namespace kinomtl::ltx2 {

namespace {

using runtime::Buffer;
using runtime::Clock;
using runtime::DType;
using runtime::seconds_since;
using runtime::TensorView;

constexpr Require require("LTX denoise: ");

Buffer rows(runtime::Gpu& gpu, std::int64_t tokens, int channels, const std::string& label) {
    return gpu.new_buffer(static_cast<std::size_t>(tokens * channels) * 2, runtime::Storage::shared,
                          runtime::Residency::activations, label);
}

TensorView rows_view(const Buffer& buffer [[clang::lifetimebound]], std::int64_t tokens,
                     int channels) {
    return runtime::view(buffer, DType::f16, {tokens, channels});
}

runtime::Signal signal(const TensorView& view) {
    runtime::Signal out;
    out.dtype = view.dtype;
    out.length = view.dim(0);
    out.channels = view.dim(1);
    out.address = view.address;
    out.host = view.host;
    return out;
}

// A conditioned stream's mask on both sides, one value a token; and each stream exactly when the
// transformer runs it (`video`, `audio`).
void require_streams(const DenoiseStreams& streams, bool video, bool audio) {
    require(video ? streams.video_latent.rank == 2
                  : streams.video_latent.rank == 0 && streams.video_positions.empty() &&
                        streams.video_context.rank == 0 && streams.video_conditioned == nullptr &&
                        streams.video_mask.empty() && streams.video_keyframes.empty(),
            video ? "the transformer runs video, so the streams need a video latent"
                  : "the transformer was made without video tokens, so the streams have no video");
    const std::int64_t tokens = video ? streams.video_latent.dim(0) : 0;
    require(streams.video_conditioned == nullptr
                ? streams.video_mask.empty()
                : static_cast<std::int64_t>(streams.video_mask.size()) == tokens &&
                      streams.video_conditioned->mask.numel() == tokens,
            "a conditioned video stream needs its mask, one value for each of its " +
                std::to_string(tokens) + " tokens, on the CPU and the GPU, and only then");
    require(audio ? streams.audio_latent.rank == 2
                  : streams.audio_latent.rank == 0 && streams.audio_positions.empty() &&
                        streams.audio_context.rank == 0 && streams.audio_conditioned == nullptr &&
                        streams.audio_mask.empty(),
            audio ? "the transformer runs audio, so the streams need an audio latent"
                  : "the transformer was made without audio tokens, so the streams have no audio");
    const std::int64_t audio_tokens = audio ? streams.audio_latent.dim(0) : 0;
    require(streams.audio_conditioned == nullptr
                ? streams.audio_mask.empty()
                : static_cast<std::int64_t>(streams.audio_mask.size()) == audio_tokens &&
                      streams.audio_conditioned->mask.numel() == audio_tokens,
            "a conditioned audio stream needs its mask, one value for each of its " +
                std::to_string(audio_tokens) + " tokens, on the CPU and the GPU, and only then");
    require(streams.audio_conditioned == nullptr || !streams.audio_frozen,
            "a frozen audio stream holds every token fixed, so it takes no conditions");
    require(!streams.video_frozen ||
                (video && streams.video_conditioned == nullptr && streams.video_keyframes.empty()),
            "a frozen video stream holds every token fixed, so it takes no conditions or marked "
            "tokens");
    require(!streams.video_frozen || !streams.audio_frozen,
            "a stage with both streams frozen has nothing to denoise");
}

// A stream's layout as the transformer plans a stage of it.
StreamStage video_stage(const DenoiseStreams& streams) {
    return {streams.video_positions, streams.video_mask, streams.video_keyframes,
            streams.video_attention_bias, streams.video_attention_biases};
}
StreamStage audio_stage(const DenoiseStreams& streams) {
    return {streams.audio_positions, streams.audio_mask};
}

// Whether `layout` names the very values `planned` does: the same memory, not an equal copy.
bool same_layout(const std::optional<StreamStage>& planned, const StreamStage& layout) {
    const auto same = [](auto a, auto b) { return a.data() == b.data() && a.size() == b.size(); };
    return planned.has_value() && same(planned->positions, layout.positions) &&
           same(planned->mask, layout.mask) && same(planned->keyframes, layout.keyframes) &&
           planned->self_attention_bias == layout.self_attention_bias &&
           same(planned->self_attention_biases, layout.self_attention_biases);
}

}  // namespace

bool StageCoherenceSteps::active() const noexcept {
    return std::ranges::any_of(taus, [](double tau) { return tau != 0.0; });
}

void require_finite_latent(const kernels::FiniteCheck& check, int slot, const TensorView& latent,
                           const std::string& what) {
    require(latent.rank == 2 && latent.dim(1) > 0,
            what + " must be [tokens, channels], not " + latent.describe());
    if (const std::optional<std::int64_t> index = check.first(slot)) {
        throw Error("LTX denoise: " + what + " is not finite at token " +
                    std::to_string(*index / latent.dim(1)) + ", channel " +
                    std::to_string(*index % latent.dim(1)) +
                    "; the FP16 transformer's activations may have overflowed");
    }
}

Denoiser::Denoiser(runtime::Gpu& gpu, Transformer& transformer, std::int64_t max_video_tokens,
                   std::int64_t max_audio_tokens, int latent_channels)
    : gpu_(gpu),
      transformer_(transformer),
      sampler_(gpu),
      channels_(latent_channels),
      video_velocity_(max_video_tokens > 0
                          ? rows(gpu, max_video_tokens, latent_channels, "video velocity")
                          : Buffer()),
      audio_velocity_(max_audio_tokens > 0
                          ? rows(gpu, max_audio_tokens, latent_channels, "audio velocity")
                          : Buffer()),
      video_noise_(max_video_tokens > 0
                       ? rows(gpu, max_video_tokens, latent_channels, "video noise")
                       : Buffer()),
      audio_noise_(max_audio_tokens > 0
                       ? rows(gpu, max_audio_tokens, latent_channels, "audio noise")
                       : Buffer()),
      values_(std::make_unique<kernels::ValueKernels>(gpu)),
      finite_(std::make_unique<kernels::FiniteCheck>(gpu, *values_, 2)) {
    require(max_video_tokens >= 0 && (max_video_tokens > 0) == transformer.has_video(),
            "the denoiser holds video tokens exactly when its transformer runs video, not " +
                std::to_string(max_video_tokens) + " video tokens");
    require(max_audio_tokens >= 0 && (max_audio_tokens > 0) == transformer.has_audio(),
            "the denoiser holds audio tokens exactly when its transformer runs audio, not " +
                std::to_string(max_audio_tokens) + " audio tokens");
}

std::size_t Denoiser::buffer_bytes() const noexcept {
    return video_velocity_.size() + audio_velocity_.size() + video_noise_.size() +
           audio_noise_.size();
}

void Denoiser::begin_stage(const DenoiseStreams& streams) {
    require_streams(streams, transformer_.has_video(), transformer_.has_audio());
    video_stage_.reset();
    audio_stage_.reset();
    transformer_.begin_stage(video_stage(streams), audio_stage(streams));
    video_stage_ = video_stage(streams);
    audio_stage_ = audio_stage(streams);
    expand_video_biases_ = !streams.video_attention_biases.empty();
}

void Denoiser::noise(const DenoiseStreams& streams, float sigma, kernels::NoiseStream& stream) {
    const bool video = transformer_.has_video();
    const bool audio = transformer_.has_audio();
    require_streams(streams, video, audio);
    const std::int64_t video_tokens = video ? streams.video_latent.dim(0) : 0;
    const std::int64_t audio_tokens = audio ? streams.audio_latent.dim(0) : 0;
    require(video_tokens * channels_ * 2 <= static_cast<std::int64_t>(video_noise_.size()) &&
                audio_tokens * channels_ * 2 <= static_cast<std::int64_t>(audio_noise_.size()),
            "the streams have more tokens than the denoiser was made for");
    runtime::CommandBuffer commands = gpu_.begin("denoise: stage noise");
    const TensorView video_noise =
        video ? rows_view(video_noise_, video_tokens, channels_) : TensorView{};
    const TensorView audio_noise =
        audio ? rows_view(audio_noise_, audio_tokens, channels_) : TensorView{};
    // A frozen stream keeps its latent and takes no draw.
    const bool noised_video = video && !streams.video_frozen;
    const bool noised_audio = audio && !streams.audio_frozen;
    if (noised_video) {
        stream.normal(commands, video_noise);
    }
    if (noised_audio) {
        stream.normal(commands, audio_noise);
    }
    if (noised_video) {
        sampler_.encode_noise(commands, streams.video_latent, video_noise, sigma,
                              streams.video_latent, streams.video_conditioned);
    }
    if (noised_audio) {
        sampler_.encode_noise(commands, streams.audio_latent, audio_noise, sigma,
                              streams.audio_latent, streams.audio_conditioned);
    }
    gpu_.wait(gpu_.commit(commands));
}

StepTiming Denoiser::step(const DenoiseStreams& streams, Sampler sampler, float sigma,
                          float sigma_next, kernels::NoiseStream* transition, BlockHook* hook,
                          const SparseStep* sparse, const CoherenceStep* coherence) {
    const bool video = transformer_.has_video();
    const bool audio = transformer_.has_audio();
    require_streams(streams, video, audio);
    require(same_layout(video_stage_, video_stage(streams)) &&
                same_layout(audio_stage_, audio_stage(streams)),
            "a step's positions, mask and marked tokens must be the ones its stage began with "
            "(begin_stage)");
    require(coherence == nullptr || !streams.video_frozen,
            "temporal coherence steadies the video a stage denoises, and a frozen video stream is "
            "held as it is");
    const auto start = Clock::now();
    gpu_.take_timings();  // what earlier work left, so the step's own remain
    const double host_before = hook ? hook->host_seconds() : 0.0;
    std::uint64_t first_commit = 0;
    const kernels::StepCoefficients coefficients =
        kernels::StepCoefficients::of(sampler, sigma, sigma_next);
    require(!coefficients.renoises() || transition != nullptr,
            "an ancestral step that renoises needs its stage's noise stream");
    const std::int64_t video_tokens = video ? streams.video_latent.dim(0) : 0;
    const std::int64_t audio_tokens = audio ? streams.audio_latent.dim(0) : 0;
    require(video_tokens * channels_ * 2 <= static_cast<std::int64_t>(video_velocity_.size()) &&
                audio_tokens * channels_ * 2 <= static_cast<std::int64_t>(audio_velocity_.size()),
            "the streams have more tokens than the denoiser was made for");
    // A frozen stream is read at sigma 0 and left as it is.
    const bool stepped_video = video && !streams.video_frozen;
    const bool stepped_audio = audio && !streams.audio_frozen;

    {
        runtime::CommandBuffer commands = gpu_.begin("denoise: step");
        // Each stream's prompt weights go with its context, when the step has it.
        const auto weights_for = [](const TensorView& context, const TextWeights* weights) {
            return context.rank > 0 ? weights : nullptr;
        };
        transformer_.encode_step(
            commands,
            StreamStep{streams.video_frozen ? 0.0f : sigma, streams.video_context, sparse,
                       weights_for(streams.video_context, streams.video_text_weights), coherence},
            StreamStep{streams.audio_frozen ? 0.0f : sigma, streams.audio_context, nullptr,
                       weights_for(streams.audio_context, streams.audio_text_weights)});
        if (expand_video_biases_) {
            transformer_.encode_stage_attention_biases(commands);
        }
        transformer_.encode_patchify(commands, streams.video_latent, streams.audio_latent);
        first_commit = gpu_.commit(commands);
    }
    // The layer tap tapes the first step that denoises the video, each block's taps once its
    // commands complete and the output head's after the blocks.
    LayerTap* tap = transformer_.layer_tap();
    if (tap != nullptr && stepped_video) {
        tap->begin_step(video_tokens);
    }
    const int blocks = transformer_.blocks();
    for (int block = 0; block < blocks; ++block) {
        if (hook != nullptr) {
            hook->before_block(block);
        }
        runtime::CommandBuffer commands = gpu_.begin("denoise: block " + std::to_string(block));
        transformer_.encode_block(commands, block);
        const std::uint64_t value = gpu_.commit(commands);
        if (tap != nullptr) {
            tap->after_commit(block, value);
        }
        if (hook != nullptr) {
            hook->after_commit(block, value);
        }
    }
    const TensorView video_velocity =
        video ? rows_view(video_velocity_, video_tokens, channels_) : TensorView{};
    const TensorView audio_velocity =
        audio ? rows_view(audio_velocity_, audio_tokens, channels_) : TensorView{};
    runtime::CommandBuffer commands = gpu_.begin("denoise: update");
    transformer_.encode_output(commands, video ? signal(video_velocity) : runtime::Signal{},
                               audio ? signal(audio_velocity) : runtime::Signal{});
    TensorView video_noise, audio_noise;
    if (coefficients.renoises()) {
        if (stepped_video) {
            video_noise = rows_view(video_noise_, video_tokens, channels_);
            transition->normal(commands, video_noise);
        }
        if (stepped_audio) {
            audio_noise = rows_view(audio_noise_, audio_tokens, channels_);
            transition->normal(commands, audio_noise);
        }
    }
    if (stepped_video) {
        sampler_.encode_step(commands, streams.video_latent, video_velocity,
                             coefficients.renoises() ? &video_noise : nullptr, coefficients,
                             streams.video_latent, streams.video_conditioned);
    }
    if (stepped_audio) {
        sampler_.encode_step(commands, streams.audio_latent, audio_velocity,
                             coefficients.renoises() ? &audio_noise : nullptr, coefficients,
                             streams.audio_latent, streams.audio_conditioned);
    }
    if (stepped_video) {
        finite_->encode(commands, streams.video_latent, 0);
    }
    if (stepped_audio) {
        finite_->encode(commands, streams.audio_latent, 1);
    }
    const std::uint64_t updated = gpu_.commit(commands);
    if (tap != nullptr) {
        tap->after_commit(blocks, updated);
        tap->finish();
    }
    gpu_.wait(updated);
    expand_video_biases_ = false;
    if (hook != nullptr) {
        hook->after_forward();
    }
    if (stepped_video) {
        require_finite_latent(
            *finite_, 0, streams.video_latent,
            "the video latent after the step from sigma " + text::shortest(sigma));
    }
    if (stepped_audio) {
        require_finite_latent(
            *finite_, 1, streams.audio_latent,
            "the audio latent after the step from sigma " + text::shortest(sigma));
    }
    StepTiming timing;
    if (coherence != nullptr) {
        timing.coherence = transformer_.coherence_gains();
    }
    timing.wall_seconds = seconds_since(start);
    timing.bind_host_seconds = hook ? hook->host_seconds() - host_before : 0.0;
    std::vector<std::pair<double, double>> intervals;
    for (const runtime::CommitTiming& commit : gpu_.take_timings()) {
        // An earlier queued preload can finish after the initial take_timings(). Its execution
        // began outside this step, so it must not inflate the measured overlap or GPU subtotal.
        if (commit.value < first_commit) continue;
        timing.gpu_seconds += commit.gpu_end - commit.gpu_start;
        intervals.emplace_back(commit.gpu_start, commit.gpu_end);
        if (commit.label == "adapter fusion") {
            timing.adapter_gpu_seconds += commit.gpu_end - commit.gpu_start;
        }
    }
    std::ranges::sort(intervals);
    double gpu_busy = 0.0, end = 0.0;
    for (const auto& interval : intervals) {
        gpu_busy += std::max(0.0, interval.second - std::max(end, interval.first));
        end = std::max(end, interval.second);
    }
    timing.bind_overlap_lower_bound_seconds =
        std::max(0.0, timing.bind_host_seconds + gpu_busy - timing.wall_seconds);
    return timing;
}

std::vector<StepTiming> Denoiser::stage(const DenoiseStreams& streams,
                                        std::span<const float> sigmas, Sampler sampler,
                                        kernels::NoiseStream& initial,
                                        kernels::NoiseStream* transition, BlockHook* hook,
                                        const StepObserver& on_step,
                                        const StageSparseAttention& sparse, StageSteps steps,
                                        const StageCoherenceSteps& coherence) {
    require(sigmas.size() >= 2, "a schedule needs at least two noise levels");
    const std::size_t end = steps.end == 0 ? sigmas.size() - 1 : steps.end;
    require(steps.first < end && end < sigmas.size(),
            "a stage's steps run from one of its " + std::to_string(sigmas.size() - 1) +
                " steps to a later one, not from " + std::to_string(steps.first) + " to " +
                std::to_string(end));
    require(!sparse.active() || sparse.taus.size() + 1 == sigmas.size(),
            "a sparse stage gives one tau or none a step, " + std::to_string(sigmas.size() - 1) +
                " of them, not " + std::to_string(sparse.taus.size()));
    require(!sparse.active() || transformer_.has_video(),
            "sparse attention is the video's, and the transformer runs the audio alone");
    require(!coherence.active() || coherence.taus.size() + 1 == sigmas.size(),
            "a coherent stage gives one tau a step, " + std::to_string(sigmas.size() - 1) +
                " of them, not " + std::to_string(coherence.taus.size()));
    require(!coherence.active() || (transformer_.has_video() && !streams.video_frozen),
            "temporal coherence steadies the video a stage denoises, and this stage's is held or "
            "absent");
    begin_stage(streams);
    if (sparse.active()) {
        // The stage's routing order, which its steps' commands follow.
        runtime::CommandBuffer commands = gpu_.begin("denoise: routing order");
        transformer_.encode_sparse_order(commands, streams.video_grid, streams.video_latent.dim(0),
                                         sparse.refinement);
        gpu_.commit(commands);
    }
    if (steps.first == 0) {
        noise(streams, sigmas[0], initial);
    }
    std::vector<StepTiming> timings;
    for (std::size_t index = steps.first; index < end; ++index) {
        std::optional<SparseStep> sparse_step;
        if (sparse.active() && sparse.taus[index].has_value()) {
            sparse_step = SparseStep{*sparse.taus[index], sparse.refinement, sparse.dense_layers};
        }
        std::optional<CoherenceStep> coherence_step;
        if (coherence.active() && coherence.taus[index] != 0.0) {
            coherence_step = CoherenceStep{.tau = coherence.taus[index],
                                           .window = coherence.window,
                                           .keep_conditions = coherence.keep_conditions,
                                           .grid = streams.video_grid};
        }
        timings.push_back(step(streams, sampler, sigmas[index], sigmas[index + 1], transition, hook,
                               sparse_step ? &*sparse_step : nullptr,
                               coherence_step ? &*coherence_step : nullptr));
        if (on_step) {
            on_step(index, sigmas.size() - 1, timings.back());
        }
    }
    return timings;
}

}  // namespace kinomtl::ltx2
