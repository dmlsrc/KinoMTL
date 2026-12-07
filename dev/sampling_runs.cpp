#include "dev/sampling_runs.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "config/ltx2/adain_calibration.hpp"
#include "engine/kernels/counts.hpp"
#include "engine/kernels/noise.hpp"
#include "engine/kernels/product.hpp"
#include "engine/kernels/sampler.hpp"
#include "engine/models/ltx2/adain_stage.hpp"
#include "engine/models/ltx2/adapter_weights.hpp"
#include "engine/models/ltx2/conditioning.hpp"
#include "engine/models/ltx2/denoise.hpp"
#include "engine/models/ltx2/latent_adain.hpp"
#include "engine/models/ltx2/latents.hpp"
#include "engine/models/ltx2/spatial_upscaler.hpp"
#include "engine/models/ltx2/stations.hpp"
#include "engine/models/ltx2/transformer.hpp"
#include "engine/models/ltx2/transformer_files.hpp"
#include "engine/models/ltx2/transformer_weights.hpp"
#include "engine/runtime/clock.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/adain.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/sampling.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/version.hpp"

namespace kinomtl::dev {

namespace {

namespace ltx = ltx2;
using runtime::Buffer;
using runtime::Clock;
using runtime::DType;
using runtime::SafetensorsFile;
using runtime::seconds_since;
using runtime::TensorInfo;
using runtime::TensorView;

constexpr Require require;

const std::string& metadata(const SafetensorsFile& file, const std::string& key) {
    const auto found = file.metadata().find(key);
    require(found != file.metadata().end(), file.path().string() + " has no metadata " + key);
    return found->second;
}

std::uint64_t parse_unsigned(const std::string& text, const std::string& what) {
    const std::optional<std::uint64_t> value = text::unsigned_text(text);
    require(value.has_value(), what + " must be an unsigned integer, not " + text);
    return *value;
}

// Read as a float, not through a double: the metadata come from outside, and rounding twice can
// move a value.
float parse_float(const std::string& text, const std::string& what) {
    const std::optional<float> value = text::float_text(text);
    require(value.has_value(), what + " must be a number, not " + text);
    return *value;
}

std::string step_name(int step, const char* what) {
    return std::format("step_{:02d}_{}", step, what);
}

// A [rows, width] float tensor of `file`, rounded once to F16 into `out`.
void read_rows(const SafetensorsFile& file, const TensorInfo& info, runtime::HostBytes out) {
    require(info.dtype == DType::f16 || info.dtype == DType::bf16 || info.dtype == DType::f32,
            info.name + " must be F16, BF16 or F32");
    const std::span<const std::byte> bytes = file.bytes(info);
    if (info.dtype == DType::f16) {
        out.copy_from(bytes);
        return;
    }
    const TensorView view = TensorView::dense(info.dtype, info.shape, 0, runtime::HostBytes(bytes));
    const std::vector<float> values = runtime::read_floats(view);
    for (std::size_t i = 0; i < values.size(); ++i) {
        out.store<_Float16>(i, static_cast<_Float16>(values[i]));
    }
}

template <class T>
std::span<const std::byte> bytes_of(const std::vector<T>& values) {
    return std::as_bytes(std::span(values));
}

struct Step {
    ltx::VideoLatentShape shape;
    // The stage's video stream: the latent's tokens, then a block for each appended condition
    // when the stage is conditioned.
    ltx::ConditionedVideo stream;
    bool conditioned = false;
    int stage = 0;
    std::uint64_t transition = 0;
    float sigma = 0.0f;
    float sigma_next = 0.0f;
    const TensorInfo* video = nullptr;
    const TensorInfo* audio = nullptr;
};

}  // namespace

DenoiseRunReport run_denoise_steps(const DenoiseRunRequest& request) {
    require(!std::filesystem::exists(request.output),
            request.output.string() + " exists; the output must be a new file");
    const ltx::TransformerFiles checkpoint(request.checkpoint);
    const SafetensorsFile text_file(request.text);
    const SafetensorsFile input(request.input);
    const ltx::TransformerConfig config = ltx::TransformerConfig::ltx(checkpoint);
    const std::int64_t channels = config.latent_channels;

    const std::uint64_t seed = parse_unsigned(metadata(input, "seed"), "seed");
    const std::string& sampler_name = metadata(input, "sampler");
    require(sampler_name == "euler" || sampler_name == "ancestral",
            "sampler must be euler or ancestral, not " + sampler_name);
    const Sampler sampler = sampler_name == "euler" ? Sampler::euler : Sampler::ancestral;
    const std::string& rate = metadata(input, "fps");
    const std::size_t slash = rate.find('/');
    const double fps = static_cast<double>(parse_unsigned(rate.substr(0, slash), "fps")) /
                       static_cast<double>(slash == std::string::npos
                                               ? 1
                                               : parse_unsigned(rate.substr(slash + 1), "fps"));
    const auto count = static_cast<int>(parse_unsigned(metadata(input, "steps"), "steps"));
    // The noise stream's backend: torch-mps unless the input says mlx.
    const auto backend = input.metadata().find("noise_backend");
    const bool mlx_noise = backend != input.metadata().end() && backend->second == "mlx";
    require(backend == input.metadata().end() || mlx_noise || backend->second == "torch-mps",
            "noise_backend must be torch-mps or mlx, not " +
                (backend == input.metadata().end() ? std::string() : backend->second));
    require(count > 0 && count < 100, "steps must be 1 to 99");

    // Each stage's sidecar, and the conditions it gives the stage's stream.
    std::array<std::optional<ltx2::StageMediaConditioning>, 2> sidecars;
    for (const std::filesystem::path& path : request.media_conditioning) {
        ltx2::StageMediaConditioning sidecar = ltx2::read_media_conditioning(path);
        std::optional<ltx2::StageMediaConditioning>& slot = sidecars[sidecar.stage - 1];
        require(!slot.has_value(),
                "two media-conditioning sidecars for stage " + std::to_string(sidecar.stage));
        slot = std::move(sidecar);
    }
    const auto stage_conditions = [&](int stage, std::int64_t pixel_frames) {
        std::vector<ltx::StageCondition> conditions;
        if (const std::optional<ltx2::StageMediaConditioning>& sidecar = sidecars[stage - 1]) {
            for (const ltx2::StageMediaConditioning::Condition& condition : sidecar->conditions) {
                const std::int64_t frame = condition.last ? pixel_frames - 1 : condition.frame;
                conditions.push_back(
                    {frame, condition.strength,
                     frame == 0 && !condition.each_chunk && sidecar->anchor_first_frame});
            }
        }
        return conditions;
    };
    int video_timesteps = 1;
    for (const std::optional<ltx2::StageMediaConditioning>& sidecar : sidecars) {
        if (sidecar.has_value()) {
            video_timesteps =
                std::max(video_timesteps, 1 + static_cast<int>(sidecar->conditions.size()));
        }
    }

    DenoiseRunReport report;
    report.steps = count;
    std::vector<Step> steps(static_cast<std::size_t>(count));
    for (int k = 0; k < count; ++k) {
        Step& step = steps[static_cast<std::size_t>(k)];
        const std::string shape = metadata(input, step_name(k, "shape"));
        std::array<std::int64_t, 3> extents{};
        std::size_t start = 0;
        for (int axis = 0; axis < 3; ++axis) {
            const std::size_t comma = axis < 2 ? shape.find(',', start) : shape.size();
            require(comma != std::string::npos, step_name(k, "shape") + " must be F,H,W");
            extents[axis] = static_cast<std::int64_t>(
                parse_unsigned(shape.substr(start, comma - start), step_name(k, "shape")));
            start = comma + 1;
        }
        step.shape = {extents[0], extents[1], extents[2]};
        constexpr std::int64_t max_latent_frames =
            (std::numeric_limits<std::int64_t>::max() - 1) / ltx::kVideoTimeScale + 1;
        require(step.shape.frames >= 1 && step.shape.frames <= max_latent_frames,
                step_name(k, "shape") + " has an invalid temporal extent");
        const std::int64_t pixel_frames = (step.shape.frames - 1) * ltx::kVideoTimeScale + 1;
        step.stage = static_cast<int>(
            parse_unsigned(metadata(input, step_name(k, "stage")), step_name(k, "stage")));
        require(step.stage == 1 || step.stage == 2, step_name(k, "stage") + " must be 1 or 2");
        step.stream = ltx::condition_video(
            step.shape, fps, stage_conditions(step.stage, pixel_frames),
            ltx::generated_keyframe_frames(pixel_frames, request.generated_keyframes),
            request.mark_first_frame);
        require(request.generated_keyframes == 0 || config.keyframes,
                "LTX-2.3 does not provide generated-keyframe positions");
        require(!request.mark_first_frame || config.keyframes,
                "LTX-2.3 has no keyframe marker for frame 0");
        if (const std::optional<ltx2::StageMediaConditioning>& sidecar = sidecars[step.stage - 1]) {
            step.conditioned = true;
            for (std::size_t i = 0; i < sidecar->conditions.size(); ++i) {
                const ltx2::StageMediaConditioning::Condition& condition = sidecar->conditions[i];
                require(sidecar->channels == channels && condition.height == step.shape.height &&
                            condition.width == step.shape.width,
                        "the stage " + std::to_string(step.stage) + " media conditioning's " +
                            "condition " + std::to_string(i) + " is a " +
                            std::to_string(sidecar->channels) + "-channel " +
                            std::to_string(condition.height) + "x" +
                            std::to_string(condition.width) + " latent, not " +
                            step_name(k, "shape") + "'s " + std::to_string(channels) + "-channel " +
                            std::to_string(step.shape.height) + "x" +
                            std::to_string(step.shape.width));
            }
        }
        step.transition =
            parse_unsigned(metadata(input, step_name(k, "transition")), step_name(k, "transition"));
        step.sigma = parse_float(metadata(input, step_name(k, "sigma")), step_name(k, "sigma"));
        step.sigma_next =
            parse_float(metadata(input, step_name(k, "sigma_next")), step_name(k, "sigma_next"));
        step.video = &input.tensor(step_name(k, "video"));
        // A run without audio gives its steps none, and they denoise the video alone.
        step.audio = input.find(step_name(k, "audio"));
        require(step.video->shape == std::vector<std::int64_t>{step.stream.tokens, channels},
                step_name(k, "video") + " must be [" + std::to_string(step.stream.tokens) + ", " +
                    std::to_string(channels) + "]");
        require(
            step.audio == nullptr || (step.audio->shape.size() == 2 &&
                                      step.audio->shape[1] == channels && step.audio->shape[0] > 0),
            step_name(k, "audio") + " must be [audio tokens, " + std::to_string(channels) + "]");
        require((step.audio == nullptr) == (steps[0].audio == nullptr),
                "every step has its audio, or none does: " + step_name(0, "audio") + " and " +
                    step_name(k, "audio"));
        report.max_video_tokens = std::max(report.max_video_tokens, step.stream.tokens);
        if (step.audio != nullptr) {
            report.audio_tokens = std::max(report.audio_tokens, step.audio->shape[0]);
        }
    }

    runtime::Gpu gpu;
    gpu.set_timing(true);
    const kernels::ProductKernels kernels(gpu);
    const kernels::TorchMpsNormal normal(gpu);
    const kernels::MlxNormal mlx_normal(gpu);
    const ltx2::TextConditioning text =
        ltx2::read_text_conditioning(gpu, text_file, config.video.dim, config.audio.dim);
    report.context_rows = text.rows;
    const auto bind_start = Clock::now();
    std::shared_ptr<const ltx::AdapterWeights> adapters;
    if (!request.adapters.empty()) {
        std::vector<ltx::StageAdapter> selections;
        for (const std::filesystem::path& path : request.adapters) {
            selections.push_back({.path = path});
        }
        adapters = std::make_shared<const ltx::AdapterWeights>(
            checkpoint, selections,
            config.keyframes ? ltx::ModelGeneration::ltx25 : ltx::ModelGeneration::ltx23);
    }
    // Steps without audio need none of the audio branch's weights, and fuse no adapter there.
    const ltx::TransformerWeights weights(
        gpu, kernels, checkpoint, config, nullptr, ltx::BlockBind::now, adapters,
        report.audio_tokens > 0 ? ltx::AudioWeights::bind : ltx::AudioWeights::skip);
    report.bind_seconds = seconds_since(bind_start);
    ltx::Transformer transformer(
        gpu, kernels, weights,
        ltx::TransformerShape{report.max_video_tokens, report.audio_tokens, text.rows,
                              report.audio_tokens > 0 ? text.rows : 0, video_timesteps},
        ltx::TransformerOptions{.rank26_feed_forward = request.rank26_feed_forward,
                                .rank26_projections = request.rank26_projections});
    report.rank26_feed_forward = transformer.rank26_feed_forward();
    report.rank26_projections = transformer.rank26_projections();
    ltx::Denoiser denoiser(gpu, transformer, report.max_video_tokens, report.audio_tokens,
                           static_cast<int>(channels));
    Buffer video = gpu.new_buffer(static_cast<std::size_t>(report.max_video_tokens * channels) * 2,
                                  runtime::Storage::shared, runtime::Residency::activations,
                                  "step video latent");
    Buffer audio;
    if (report.audio_tokens > 0) {
        audio = gpu.new_buffer(static_cast<std::size_t>(report.audio_tokens * channels) * 2,
                               runtime::Storage::shared, runtime::Residency::activations,
                               "step audio latent");
    }
    // A conditioned step's mask and clean latent: zeros but where its stage's images are encoded.
    Buffer mask, clean;
    if (sidecars[0].has_value() || sidecars[1].has_value()) {
        mask = gpu.new_buffer(static_cast<std::size_t>(report.max_video_tokens) * sizeof(float),
                              runtime::Storage::shared, runtime::Residency::activations,
                              "step video mask");
        clean = gpu.new_buffer(static_cast<std::size_t>(report.max_video_tokens * channels) * 2,
                               runtime::Storage::shared, runtime::Residency::activations,
                               "step clean video latent");
    }

    // The outputs, held until every step has run, then written at once.
    std::vector<std::vector<_Float16>> latents;
    std::vector<std::vector<float>> positions;
    std::vector<runtime::TensorData> tensors;
    latents.reserve(static_cast<std::size_t>(2 * count));
    positions.reserve(static_cast<std::size_t>(2 * count));
    for (int k = 0; k < count; ++k) {
        const Step& step = steps[static_cast<std::size_t>(k)];
        const std::int64_t video_tokens = step.stream.tokens;
        const std::int64_t audio_tokens = step.audio != nullptr ? step.audio->shape[0] : 0;
        read_rows(input, *step.video, video.bytes());
        if (step.audio != nullptr) {
            read_rows(input, *step.audio, audio.bytes());
        }
        positions.push_back(step.stream.positions);
        positions.push_back(audio_tokens > 0 ? ltx::audio_positions(audio_tokens)
                                             : std::vector<float>());
        const std::vector<float>& video_positions = positions[positions.size() - 2];
        const std::vector<float>& audio_positions = positions.back();
        kernels::Conditioned conditioned;
        if (step.conditioned) {
            mask.bytes().copy_from(std::as_bytes(std::span(step.stream.mask))
                                       .first(step.stream.mask.size() * sizeof(float)));
            const auto rows = clean.bytes().subspan(
                0, static_cast<std::size_t>(video_tokens * channels) * sizeof(_Float16));
            std::ranges::fill(rows.write(), std::byte{0});
            const ltx2::StageMediaConditioning& sidecar = *sidecars[step.stage - 1];
            for (std::size_t i = 0; i < sidecar.conditions.size(); ++i) {
                const std::vector<float>& latent = sidecar.conditions[i].latent;
                const auto first =
                    rows.subspan(static_cast<std::size_t>(step.stream.first_rows[i] * channels) *
                                 sizeof(_Float16));
                for (std::size_t j = 0; j < latent.size(); ++j) {
                    first.store<_Float16>(j, static_cast<_Float16>(latent[j]));
                }
            }
            conditioned = {runtime::view(mask, DType::f32, {video_tokens}),
                           runtime::view(clean, DType::f16, {video_tokens, channels})};
        }
        const ltx::DenoiseStreams streams{
            runtime::view(video, DType::f16, {video_tokens, channels}),
            audio_tokens > 0 ? runtime::view(audio, DType::f16, {audio_tokens, channels})
                             : runtime::TensorView{},
            video_positions,
            audio_positions,
            runtime::view(text.video, DType::f16, {text.rows, config.video.dim}),
            audio_tokens > 0 ? runtime::view(text.audio, DType::f16, {text.rows, config.audio.dim})
                             : runtime::TensorView{},
            step.conditioned ? &conditioned : nullptr,
            step.conditioned ? std::span<const float>(step.stream.mask) : std::span<const float>(),
            step.stream.keyframes};
        std::unique_ptr<kernels::NoiseStream> transition;
        if (kernels::StepCoefficients::of(sampler, step.sigma, step.sigma_next).renoises()) {
            const std::uint64_t offset = std::span(ltx::kAncestralSeedOffsets)[step.stage - 1];
            require(seed <= ~std::uint64_t{0} - offset, "the stage's seed must fit 64 bits");
            const std::uint64_t per_transition =
                kernels::noise_blocks(video_tokens * channels) +
                (audio_tokens > 0 ? kernels::noise_blocks(audio_tokens * channels) : 0);
            // Each earlier transition drew video then, with audio, audio: a draw a stream,
            // per_transition blocks.
            const std::uint64_t draws = audio_tokens > 0 ? 2 : 1;
            transition = mlx_noise ? std::make_unique<kernels::NoiseStream>(
                                         mlx_normal, seed + offset,
                                         static_cast<std::int64_t>(draws * step.transition),
                                         step.transition * per_transition)
                                   : std::make_unique<kernels::NoiseStream>(
                                         normal, seed + offset, step.transition * per_transition);
        }
        // Each step runs from its own saved latents, so it is a stage of its own.
        denoiser.begin_stage(streams);
        report.timings.push_back(
            denoiser.step(streams, sampler, step.sigma, step.sigma_next, transition.get()));
        const auto video_out = video.bytes().values<_Float16>();
        latents.emplace_back(video_out.begin(), video_out.begin() + video_tokens * channels);
        tensors.push_back({step_name(k, "video"),
                           DType::f16,
                           {video_tokens, channels},
                           bytes_of(latents.back())});
        tensors.push_back({step_name(k, "video_positions"),
                           DType::f32,
                           {3, video_tokens, 2},
                           bytes_of(video_positions)});
        if (audio_tokens > 0) {
            const auto audio_out = audio.bytes().values<_Float16>();
            latents.emplace_back(audio_out.begin(), audio_out.begin() + audio_tokens * channels);
            tensors.push_back({step_name(k, "audio"),
                               DType::f16,
                               {audio_tokens, channels},
                               bytes_of(latents.back())});
            tensors.push_back({step_name(k, "audio_positions"),
                               DType::f32,
                               {1, audio_tokens, 2},
                               bytes_of(audio_positions)});
        }
        if (step.conditioned) {
            tensors.push_back({step_name(k, "video_mask"),
                               DType::f32,
                               {video_tokens},
                               bytes_of(step.stream.mask)});
        }
    }
    gpu.set_timing(false);
    runtime::write_safetensors(
        request.output, request.leftovers, tensors,
        {{"producer", std::string("kinomtl ") + version()},
         {"rank26",
          std::string(
              ltx::Rank26Products{report.rank26_feed_forward, report.rank26_projections}.name())}});
    return report;
}

UpscaleRunReport run_upscale(const UpscaleRunRequest& request) {
    require(!std::filesystem::exists(request.output),
            request.output.string() + " exists; the output must be a new file");
    const auto start = Clock::now();
    const SafetensorsFile input(request.input);
    const TensorInfo& info = input.tensor("video_latent");
    std::vector<std::int64_t> shape = info.shape;
    if (shape.size() == 5 && shape[0] == 1) {
        shape.erase(shape.begin());
    }
    require(shape.size() == 4, "video_latent must be [1, C, F, H, W] or [C, F, H, W]");
    const std::int64_t channels = shape[0];
    const ltx::VideoLatentShape latent{shape[1], shape[2], shape[3]};
    const std::int64_t tokens = latent.tokens();
    std::vector<_Float16> planar(static_cast<std::size_t>(channels * tokens));
    read_rows(input, info, runtime::HostBytes(std::as_writable_bytes(std::span(planar))));

    runtime::Gpu gpu;
    Buffer in = gpu.new_buffer(planar.size() * 2, runtime::Storage::shared,
                               runtime::Residency::activations, "upscale input");
    // Channels first to token-major: the transformer's layout, which the upscaler reads.
    for (std::int64_t c = 0; c < channels; ++c) {
        for (std::int64_t t = 0; t < tokens; ++t) {
            in.bytes().store<_Float16>(static_cast<std::size_t>(t * channels + c),
                                       planar[static_cast<std::size_t>(c * tokens + t)]);
        }
    }
    const std::int64_t out_tokens = 4 * tokens;
    Buffer out =
        gpu.new_buffer(static_cast<std::size_t>(out_tokens * channels) * 2,
                       runtime::Storage::shared, runtime::Residency::activations, "upscale output");
    {
        const SafetensorsFile upscaler_file(request.upscaler);
        const SafetensorsFile vae_file(request.vae);
        ltx2::SpatialUpscaler upscaler(gpu, upscaler_file, vae_file);
        upscaler.upscale(runtime::view(in, DType::f16, {tokens, channels}), latent.frames,
                         latent.height, latent.width,
                         runtime::view(out, DType::f16, {out_tokens, channels}));
    }
    const auto up = out.bytes().values<_Float16>();
    std::vector<_Float16> result(static_cast<std::size_t>(out_tokens * channels));
    for (std::int64_t t = 0; t < out_tokens; ++t) {
        for (std::int64_t c = 0; c < channels; ++c) {
            result[static_cast<std::size_t>(c * out_tokens + t)] = up[t * channels + c];
        }
    }
    const runtime::TensorData tensors[] = {
        {"video_latent",
         DType::f16,
         {1, channels, latent.frames, 2 * latent.height, 2 * latent.width},
         bytes_of(result)}};
    runtime::write_safetensors(request.output, request.leftovers, tensors,
                               {{"producer", std::string("kinomtl ") + version()}});
    UpscaleRunReport report;
    report.frames = latent.frames;
    report.height = latent.height;
    report.width = latent.width;
    report.seconds = seconds_since(start);
    return report;
}

namespace {

// A file's video_latent, [1, C, F, H, W] or [C, F, H, W], rounded once to F16 into a new shared
// buffer, token-major [F * H * W, C]; and its shape without the batch.
struct TokenLatent {
    std::vector<std::int64_t> shape;  // C, F, H, W
    Buffer buffer;

    std::int64_t channels() const { return shape[0]; }
    std::int64_t tokens() const { return shape[1] * shape[2] * shape[3]; }
    TensorView view() const [[clang::lifetimebound]] {
        return runtime::view(buffer, DType::f16, {tokens(), channels()});
    }
};

TokenLatent read_token_latent(runtime::Gpu& gpu, const std::filesystem::path& path) {
    const SafetensorsFile file(path);
    const TensorInfo& info = file.tensor("video_latent");
    TokenLatent latent{info.shape, {}};
    if (latent.shape.size() == 5 && latent.shape[0] == 1) {
        latent.shape.erase(latent.shape.begin());
    }
    require(latent.shape.size() == 4,
            path.string() + ": video_latent must be [1, C, F, H, W] or [C, F, H, W]");
    const std::int64_t channels = latent.channels(), tokens = latent.tokens();
    std::vector<_Float16> planar(static_cast<std::size_t>(channels * tokens));
    read_rows(file, info, runtime::HostBytes(std::as_writable_bytes(std::span(planar))));
    latent.buffer = gpu.new_buffer(planar.size() * 2, runtime::Storage::shared,
                                   runtime::Residency::activations, "adain " + path.string());
    // Channels first to token-major: the transformer's layout, which the restyle takes.
    for (std::int64_t c = 0; c < channels; ++c) {
        for (std::int64_t t = 0; t < tokens; ++t) {
            latent.buffer.bytes().store<_Float16>(static_cast<std::size_t>(t * channels + c),
                                                  planar[static_cast<std::size_t>(c * tokens + t)]);
        }
    }
    return latent;
}

}  // namespace

AdainRunReport run_adain(const AdainRunRequest& request) {
    require(!std::filesystem::exists(request.output),
            request.output.string() + " exists; the output must be a new file");
    const auto start = Clock::now();
    runtime::Gpu gpu;
    const TokenLatent reference = read_token_latent(gpu, request.reference);
    const TokenLatent latent = read_token_latent(gpu, request.latent);
    require(
        (request.region == 0.0f && !request.anchored) ||
            (reference.shape[1] == latent.shape[1] && 2 * reference.shape[2] == latent.shape[2] &&
             2 * reference.shape[3] == latent.shape[3]),
        std::string(request.anchored ? "anchored's map reads" : "the region levels read") +
            " the reference on half the latent's grid each side, in as many frames");
    AdainRunReport report;
    const ltx2::AdainGrid grid{latent.shape[1], latent.shape[2], latent.shape[3]};
    const config::ltx2::AdainCalibrationData& data = config::ltx2::adain_calibration();
    if (request.anchored) {
        const config::ltx2::AdainRefineCalibration* refine =
            config::ltx2::adain_refine_calibration(request.refiner, request.refiner_steps);
        require(refine != nullptr, "the AdaIN calibration lists no refine of " + request.refiner +
                                       " in " + std::to_string(request.refiner_steps) +
                                       (request.refiner_steps == 1 ? " step" : " steps"));
        // The request generate makes for --adain anchored on that refine, without a guard, which
        // reads the final a refine leaves.
        kinomtl::ltx2::AdainRequest adain;
        adain.anchored = *request.anchored;
        adain.anchored->texture = data.texture;
        adain.region = request.region;
        adain.region_window = request.region_window;
        adain.gauge = data.gauge;
        adain.calibration = {.target = refine->target,
                             .slope = refine->slope,
                             .offset = refine->offset,
                             .floor = data.floor,
                             .cap = data.cap,
                             .warning_level = refine->warning_level,
                             .region_share = refine->region_share};
        ltx2::AdainStage stage(gpu, adain);
        // The commits' GPU times, which the map's record reads, as generate collects them.
        gpu.set_timing(true);
        const ltx2::AdainStage::Chunk chunk{latent.view(), reference.view(), grid};
        kinomtl::ltx2::AdainReport restyle;
        report.notices =
            stage.restyle({&chunk, 1}, std::nullopt, adain.calibration.offset, restyle);
        report.adain.reference_tokens = reference.tokens();
        report.adain.latent_tokens = latent.tokens();
        report.adain.channels = latent.channels();
        report.adain.factor = static_cast<float>(restyle.factor);
        report.adain.largest_mean_shift = restyle.largest_mean_shift;
        report.adain.largest_mean_shift_channel = restyle.largest_mean_shift_channel;
        report.adain.mean_mean_shift = restyle.mean_mean_shift;
        report.adain.smallest_scale = restyle.smallest_scale.value_or(0.0);
        report.adain.largest_scale = restyle.largest_scale.value_or(0.0);
        report.reference_reading = restyle.gauge->stage1;
        report.latent_reading = restyle.gauge->upscaled;
        report.restyled_reading = restyle.gauge->start;
        report.anchored = restyle.anchored;
    } else {
        ltx2::LatentAdain adain(gpu);
        const ltx2::LatentAdain::Measured measured = adain.measure(latent.view(), reference.view());
        report.adain = adain.restyle(latent.view(), reference.view(), measured,
                                     {.level = request.factor,
                                      .spread = request.spread,
                                      .region = request.region,
                                      .window = request.region_window},
                                     &grid);
        report.reference_reading =
            kinomtl::ltx2::gauge_reading(data.gauge, report.adain.reference_means);
        report.latent_reading = kinomtl::ltx2::gauge_reading(data.gauge, report.adain.latent_means);
        report.restyled_reading =
            report.latent_reading + static_cast<double>(request.factor) *
                                        (report.reference_reading - report.latent_reading);
    }
    const std::int64_t channels = latent.channels(), tokens = latent.tokens();
    const auto restyled = latent.buffer.bytes().values<_Float16>();
    std::vector<_Float16> result(static_cast<std::size_t>(tokens * channels));
    for (std::int64_t t = 0; t < tokens; ++t) {
        for (std::int64_t c = 0; c < channels; ++c) {
            result[static_cast<std::size_t>(c * tokens + t)] = restyled[t * channels + c];
        }
    }
    const runtime::TensorData tensors[] = {
        {"video_latent",
         DType::f16,
         {1, channels, latent.shape[1], latent.shape[2], latent.shape[3]},
         bytes_of(result)}};
    runtime::write_safetensors(request.output, request.leftovers, tensors,
                               {{"producer", std::string("kinomtl ") + version()}});
    report.seconds = seconds_since(start);
    return report;
}

std::vector<double> run_gauge(std::span<const std::filesystem::path> latents) {
    require(!latents.empty(), "the gauge reads at least one latent");
    runtime::Gpu gpu;
    ltx2::LatentAdain adain(gpu);
    const kinomtl::ltx2::DetailGauge& gauge = config::ltx2::adain_calibration().gauge;
    std::vector<double> readings;
    for (const std::filesystem::path& path : latents) {
        const TokenLatent latent = read_token_latent(gpu, path);
        readings.push_back(kinomtl::ltx2::gauge_reading(gauge, adain.channel_means(latent.view())));
    }
    return readings;
}

void run_noise(const NoiseRunRequest& request) {
    require(!std::filesystem::exists(request.output),
            request.output.string() + " exists; the output must be a new file");
    require(!request.counts.empty(), "no draws to make");
    runtime::Gpu gpu;
    const kernels::TorchMpsNormal normal(gpu);
    const kernels::MlxNormal mlx_normal(gpu);
    kernels::NoiseStream stream =
        request.backend == NoiseBackend::mlx
            ? kernels::NoiseStream(mlx_normal, request.seed, request.draws, request.philox_blocks)
            : kernels::NoiseStream(normal, request.seed, request.philox_blocks);
    const kernels::NoisePatches patches{request.channels, request.frames, request.height,
                                        request.width, request.patch};
    const bool patched = request.patch != 0;
    const DType dtype = request.f16 ? DType::f16 : DType::f32;
    const kernels::NormalDraw draw{.mlx_values = request.f16 ? DType::f16 : DType::bf16,
                                   .patches = patched ? &patches : nullptr};
    std::vector<std::vector<std::byte>> draws;
    std::vector<runtime::TensorData> tensors;
    draws.reserve(request.counts.size());
    for (std::size_t i = 0; i < request.counts.size(); ++i) {
        const std::int64_t count = request.counts[i];
        require(count > 0, "each draw needs at least one normal");
        std::vector<std::int64_t> shape{count};
        if (patched) {
            require(request.height % request.patch == 0 && request.width % request.patch == 0 &&
                        count == kernels::checked_product({request.channels, request.frames,
                                                           request.height, request.width},
                                                          "a patchified draw's normals"),
                    "a patchified draw's count is its four sides' product, and its height and "
                    "width are multiples of its patch");
            shape = {
                request.frames * (request.height / request.patch) * (request.width / request.patch),
                count / (request.frames * (request.height / request.patch) *
                         (request.width / request.patch))};
        }
        const std::size_t bytes = static_cast<std::size_t>(count) * runtime::dtype_size(dtype);
        Buffer buffer = gpu.new_buffer(bytes, runtime::Storage::shared,
                                       runtime::Residency::activations, "noise draw");
        runtime::CommandBuffer commands = gpu.begin("noise run");
        stream.normal(commands, runtime::view(buffer, dtype, shape), draw);
        gpu.wait(gpu.commit(commands));
        const std::span<const std::byte> written = buffer.bytes().read();
        draws.emplace_back(written.begin(), written.begin() + static_cast<std::ptrdiff_t>(bytes));
        tensors.push_back({"draw_" + std::to_string(i), dtype, shape, draws.back()});
    }
    runtime::write_safetensors(request.output, request.leftovers, tensors,
                               {{"producer", std::string("kinomtl ") + version()},
                                {"seed", std::to_string(request.seed)},
                                {"philox_blocks", std::to_string(stream.philox_blocks())}});
}

}  // namespace kinomtl::dev
