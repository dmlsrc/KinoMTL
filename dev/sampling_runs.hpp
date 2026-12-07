// Validation runs of the recipe's sampling pieces, each from saved inputs: denoising steps, each
// from its own latents; the spatial upscaler on a saved latent; a latent's AdaIN to a reference,
// at a factor or anchored through the generation's AdaIN stage; and noise draws. The command line
// reaches them through `kinomtl-dev denoise`, `upscale`, `adain` and `noise`.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "engine/models/ltx2/latent_adain.hpp"
#include "kinomtl/leftovers.hpp"
#include "kinomtl/ltx2/adain.hpp"
#include "kinomtl/ltx2/report.hpp"
#include "kinomtl/sampling.hpp"

namespace kinomtl::dev {

struct DenoiseRunRequest {
    // An LTX-2.3 checkpoint, LTX-2.5's transformer file, or a Diffusers transformer folder of
    // either (ltx2::TransformerFiles).
    std::filesystem::path checkpoint;
    // A text station: the prompt tensors every step takes.
    std::filesystem::path text;
    // A safetensors file of steps. Its metadata names the run: `seed` (the request's), `sampler`
    // (euler or ancestral), `fps` (N or N/D) and `steps` (their count); and each step NN (two
    // digits): `step_NN_shape`, its video latent's frames, rows and columns as "F,H,W";
    // `step_NN_stage` (1 or 2) and `step_NN_transition` (its index in the stage's schedule);
    // `step_NN_sigma` and `step_NN_sigma_next`; optionally `noise_backend`, torch-mps (the
    // default) or mlx, the stage streams' backend. Its tensors are each step's latents before it,
    // `step_NN_video` [video tokens, 128] and `step_NN_audio` [audio tokens, 128], F16, BF16 or
    // F32, token-major; a run without audio gives no step its audio, and its steps denoise the
    // video alone. An ancestral step draws its renoise where the stage's stream (the seed plus
    // 10000 or 20000) stands at that transition, after the video and audio draws of every one
    // before it.
    std::filesystem::path input;
    // A new safetensors file: each step's latents after it, `step_NN_video` and `step_NN_audio`
    // (F16), and the positions it gave the transformer, `step_NN_video_positions` F32
    // [3, video tokens, 2] and `step_NN_audio_positions` F32 [1, audio tokens, 2], the audio's
    // only with audio; a conditioned step's mask too, `step_NN_video_mask` F32 [video tokens].
    std::filesystem::path output;
    bool rank26_feed_forward = true;
    // Media-conditioning sidecars, as `generate --save-media-conditioning` writes them
    // (read_media_conditioning), at most one for each stage. The stage a sidecar names runs
    // conditioned on its images as `generate` conditions it (models/ltx2/conditioning.hpp): each
    // of its steps' video holds the stream's tokens, the latent's and then one block for each
    // appended condition, and takes the stream's positions, masks and clean latent, the
    // encodings rounded to F16. Every draw covers the stream's tokens.
    std::vector<std::filesystem::path> media_conditioning = {};
    // The video attention projections through rank-26 block products where they pay; on, as
    // generate runs them.
    bool rank26_projections = true;
    // LTX-2.5's generated keyframe slots, as generate reserves them (--generated-keyframes): each
    // step's video then also holds a block for each slot after the conditions' blocks, at
    // generated_keyframe_frames() of the run's frames, and the keyframe marker marks latent frame
    // 0's tokens and the slots'.
    std::int64_t generated_keyframes = 0;
    // The keyframe marker on latent frame 0 in every step, slots or none, as generate's
    // --first-frame-marker always marks it.
    bool mark_first_frame = false;
    // Adapters fused into the weights as they bind, as generate fuses a stage's: each at strength
    // 1, in order. Steps without audio bind no audio weights, and so fuse no adapter target there,
    // as a run without audio does.
    std::vector<std::filesystem::path> adapters = {};
    // The output's leftovers host (kinomtl/leftovers.hpp); with none, nothing is registered.
    Leftovers* leftovers = nullptr;
};

struct DenoiseRunReport {
    int steps = 0;
    std::int64_t max_video_tokens = 0;
    std::int64_t audio_tokens = 0;
    std::int64_t context_rows = 0;
    bool rank26_feed_forward = false;
    bool rank26_projections = false;
    double bind_seconds = 0.0;
    std::vector<ltx2::StepTiming> timings;
};

// Throws kinomtl::Error for missing or misshapen inputs, an existing output, a step that is not
// finite, or a GPU error; a failed run leaves no output.
DenoiseRunReport run_denoise_steps(const DenoiseRunRequest& request);

struct UpscaleRunRequest {
    std::filesystem::path upscaler;
    // The latent statistics: an LTX-2.3 checkpoint or a conv VAE file.
    std::filesystem::path vae;
    // A safetensors file holding `video_latent`, normalized [1, C, F, H, W] or [C, F, H, W] in
    // F16, BF16 or F32, as a stage-1 station does.
    std::filesystem::path input;
    // A new safetensors file holding the upscaled `video_latent` [1, C, F, 2H, 2W], F16.
    std::filesystem::path output;
    // The output's leftovers host (kinomtl/leftovers.hpp); with none, nothing is registered.
    Leftovers* leftovers = nullptr;
};

struct UpscaleRunReport {
    std::int64_t frames = 0, height = 0, width = 0;  // the input latent's
    double seconds = 0.0;                            // binding, upscaling and writing
};

UpscaleRunReport run_upscale(const UpscaleRunRequest& request);

struct AdainRunRequest {
    // Safetensors files holding `video_latent`, [1, C, F, H, W] or [C, F, H, W] in F16, BF16 or
    // F32: the reference whose per-channel statistics the latent takes, such as a stage-1
    // station, and the latent restyled, such as upscale's output. Each is rounded once to F16.
    std::filesystem::path reference;
    std::filesystem::path latent;
    // A new safetensors file holding the restyled `video_latent`, F16 in the latent's shape.
    std::filesystem::path output;
    // The restyle's parts (ltx2::AdainParts): the shared push's factor, from 0 to 4; the spread's,
    // unset for the factor's; the region levels' strength, 0 for none, and window, which read the
    // two latents' grids, the reference half the latent's each side.
    float factor = 1.0f;
    std::optional<float> spread;
    float region = 0.0f;
    std::int64_t region_window = 5;
    // Anchored AdaIN (kinomtl/ltx2/adain.hpp, generate's --adain anchored) in place of the
    // factor: its detail, background and fallback, with the texture estimate of the calibration
    // file (config/ltx2/adain.json) in place of `texture`'s, the latent restyled as one chunk
    // through the generation's AdaIN stage (models/ltx2/adain_stage.hpp), its plan and forecast
    // from the gauge's readings on the calibration of the refine `refiner` runs in
    // `refiner_steps`: its target, prediction and warning level, and auto's floor and cap. It
    // takes no spread, its region levels are the factor's, and the reference must be on half the
    // latent's grid each side, in as many frames, which its map reads.
    std::optional<kinomtl::ltx2::AdainAnchored> anchored;
    std::string refiner = "sol25-adapter";
    std::int64_t refiner_steps = 1;
    // The output's leftovers host (kinomtl/leftovers.hpp); with none, nothing is registered.
    Leftovers* leftovers = nullptr;
};

struct AdainRunReport {
    // The restyle's statistics; an anchored run's, as its stage measured them: the tokens, the
    // channels, the mean shifts and the scales, its factor the tokens' mean, and no channel means.
    ltx2::LatentAdainReport adain;
    // The overdrive gauge's readings (config/ltx2/adain_calibration.hpp) of the reference, the
    // latent before the restyle and after it, from the statistics: the restyle moves the latent's
    // channel means by the factor, and the region levels average to zero. An anchored run's, as
    // its stage reads them: its start measured after a map, from the statistics for one factor.
    double reference_reading = 0.0;
    double latent_reading = 0.0;
    double restyled_reading = 0.0;
    // An anchored run's record, as generate's run log holds it (kinomtl::ltx2::AdainReport::
    // Anchored), and the notices its stage gave, as generate's console shows them.
    std::optional<kinomtl::ltx2::AdainReport::Anchored> anchored;
    std::vector<std::string> notices;
    double seconds = 0.0;  // reading, restyling and writing
};

// Throws kinomtl::Error for missing or misshapen inputs, an existing output, a refine the AdaIN
// calibration lists no numbers for, or what ltx2::LatentAdain::restyle or the AdaIN stage
// refuses.
AdainRunReport run_adain(const AdainRunRequest& request);

// The overdrive gauge's reading of each file's video_latent, [1, C, F, H, W] or [C, F, H, W] in
// F16, BF16 or F32, rounded once to F16: its channel means measured on the GPU and projected on
// the calibration's gauge. Throws kinomtl::Error for a missing or misshapen file.
std::vector<double> run_gauge(std::span<const std::filesystem::path> latents);

struct NoiseRunRequest {
    std::uint64_t seed = 0;
    std::uint64_t philox_blocks = 0;   // where the stream starts
    std::vector<std::int64_t> counts;  // each draw's normals, in order
    // A new safetensors file holding `draw_N` (N from 0), F32 [count] or with `f16` F16, and the
    // stream's position after them in its metadata, `philox_blocks`.
    std::filesystem::path output;
    // torch-mps, or MLX's keyed stream (kernels/noise.hpp).
    NoiseBackend backend = NoiseBackend::torch_mps;
    std::int64_t draws = 0;  // an MLX stream's draws before it: its key's splits
    // F16 draws: torch-mps's FP32 values rounded once, MLX's drawn in F16 as
    // mx.random.normal(shape, float16) draws them. Without, F32 values, MLX's BF16 ones.
    bool f16 = false;
    // Each draw as a [channels, frames, height, width] tensor patchified by `patch`
    // (kernels::NoisePatches): every count the product of the four sides, every tensor
    // [frames * height * width / patch^2, channels * patch^2]. With patch 0, normals in order.
    std::int64_t channels = 0, frames = 0, height = 0, width = 0, patch = 0;
    // The output's leftovers host (kinomtl/leftovers.hpp); with none, nothing is registered.
    Leftovers* leftovers = nullptr;
};

void run_noise(const NoiseRunRequest& request);

}  // namespace kinomtl::dev
