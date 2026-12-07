// The validation runs `kinomtl-dev denoise`, `upscale`, `adain` and `noise` make, each writing
// exactly what the components give its inputs. denoise, on a small checkpoint and a text station
// whose mask leaves two rows out: four steps from saved BF16 latents (two ancestral steps of stage
// 1, the second late in its schedule, and two of stage 2, its last among them) write the bits of
// Denoiser::step on the same latents rounded to F16, with each renoise drawn where its stage's
// stream stands at that transition, and the positions LTX's latent tools give. With two
// media-conditioning sidecars, stage 1 anchored at frame 0 with a keyframe at its last frame and
// stage 2 guided at frame 0, three steps write the bits of conditioned steps on the streams the
// sidecars make, by hand: their tokens, positions, masks and clean latents, every draw covering
// the stream; and the mask each took. A step whose video is not its stream's, encodings off their
// stage's latent grid or channels, and two sidecars for one stage are refused. Steps denoised
// with an adapter on video and audio weights, with audio and saved without it, write the bits of
// the same steps on the checkpoint with the adapter's change applied on the CPU. upscale, on a
// small upscaler: a channels-first BF16 latent upscales to the bits SpatialUpscaler gives its
// token-major F16 copy, written channels first. adain: a BF16 reference and an F32 latent without
// the batch restyle to the bits LatentAdain gives their F16 token-major copies, written channels
// first, with both sides' tokens reported; anchored, to the bits the generation's AdaIN stage
// gives them, with its readings, record and notices, a refine without numbers and a reference off
// half the latent's grid refused. noise: the draws of the stream from its offset, in order. An
// existing output is refused.
#include "dev/sampling_runs.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <iterator>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "config/ltx2/adain_calibration.hpp"
#include "engine/kernels/noise.hpp"
#include "engine/kernels/product.hpp"
#include "engine/kernels/sampler.hpp"
#include "engine/models/ltx2/adain_stage.hpp"
#include "engine/models/ltx2/conditioning.hpp"
#include "engine/models/ltx2/denoise.hpp"
#include "engine/models/ltx2/latent_adain.hpp"
#include "engine/models/ltx2/latents.hpp"
#include "engine/models/ltx2/spatial_upscaler.hpp"
#include "engine/models/ltx2/stations.hpp"
#include "engine/models/ltx2/transformer.hpp"
#include "engine/models/ltx2/transformer_weights.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/adain.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/sampling.hpp"
#include "tests/engine/models/ltx2/ltx_checkpoint.hpp"
#include "tests/engine/models/ltx2/upscaler_checkpoint.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using runtime::Buffer;
using runtime::DType;
namespace fs = std::filesystem;

constexpr test::LtxSizes kSizes{256, 2, 1024, 128, 2, 512, 32, 256, 2};
constexpr std::int64_t kContext = 9, kValidRows = 7, kAudioTokens = 5;
constexpr std::uint64_t kSeed = 99;

std::vector<std::uint16_t> f16_bits(const std::vector<std::uint16_t>& bf16) {
    std::vector<std::uint16_t> out(bf16.size());
    for (std::size_t i = 0; i < bf16.size(); ++i) {
        const auto value = static_cast<_Float16>(test::from_bf16(bf16[i]));
        out[i] = std::bit_cast<std::uint16_t>(value);
    }
    return out;
}

std::vector<std::uint16_t> tensor_bits(const runtime::SafetensorsFile& file,
                                       const std::string& name) {
    const std::span<const std::byte> bytes = file.bytes(file.tensor(name));
    std::vector<std::uint16_t> out(bytes.size() / 2);
    runtime::HostBytes(std::as_writable_bytes(std::span(out))).copy_from(bytes);
    return out;
}

// Whether the file's tensor `name` holds exactly `values`.
bool holds(const runtime::SafetensorsFile& file, const std::string& name,
           const std::vector<float>& values) {
    const std::span<const std::byte> bytes = file.bytes(file.tensor(name));
    return bytes.size() == values.size() * sizeof(float) &&
           std::ranges::equal(bytes, std::as_bytes(std::span(values)));
}

std::string step_prefix(std::size_t step) { return std::format("step_{:02d}_", step); }

// The small checkpoint, and a text station whose mask leaves two of its rows out.
struct Fixture {
    fs::path checkpoint;
    fs::path text;
    test::Stored video_encoding;
    test::Stored audio_encoding;
    std::vector<std::int32_t> mask;
};

Fixture write_fixture(const fs::path& directory) {
    Fixture fixture{directory / "ltx.safetensors",
                    directory / "text.safetensors",
                    test::normal_values(static_cast<std::size_t>(kContext * kSizes.video), 1.0f,
                                        DType::bf16, 32),
                    test::normal_values(static_cast<std::size_t>(kContext * kSizes.audio), 1.0f,
                                        DType::bf16, 33),
                    {1, 1, 0, 1, 1, 1, 0, 1, 1}};
    test::write_checkpoint(fixture.checkpoint, test::ltx_entries(kSizes, false, true), 31);
    const runtime::TensorData text[] = {
        {"video_encoding",
         DType::bf16,
         {1, kContext, kSizes.video},
         test::as_bytes(fixture.video_encoding.bits)},
        {"audio_encoding",
         DType::bf16,
         {1, kContext, kSizes.audio},
         test::as_bytes(fixture.audio_encoding.bits)},
        {"attention_mask", DType::i32, {1, kContext}, test::as_bytes(fixture.mask)},
    };
    runtime::write_safetensors(fixture.text, nullptr, text);
    return fixture;
}

struct StepSpec {
    ltx2::VideoLatentShape shape;
    int stage;
    int transition;
    float sigma, sigma_next;
    const char* sigma_text;
    const char* sigma_next_text;
    std::int64_t video_tokens;  // its stage's stream's
};

struct StepLatents {
    std::vector<test::Stored> videos, audios;
};

// A steps file of `specs`: each step's latents seeded BF16 normals, the videos from `seed` on and
// the audios from `seed` + 10 on; without `audio`, no step holds its audio.
StepLatents write_steps(const fs::path& path, std::span<const StepSpec> specs, std::uint64_t seed,
                        bool audio = true) {
    StepLatents latents;
    std::map<std::string, std::string, std::less<>> metadata = {
        {"seed", std::to_string(kSeed)},
        {"sampler", "ancestral"},
        {"fps", "24"},
        {"steps", std::to_string(specs.size())}};
    for (std::size_t k = 0; k < specs.size(); ++k) {
        const StepSpec& spec = specs[k];
        latents.videos.push_back(
            test::normal_values(static_cast<std::size_t>(spec.video_tokens * kSizes.latent), 1.0f,
                                DType::bf16, seed + k));
        latents.audios.push_back(
            test::normal_values(static_cast<std::size_t>(kAudioTokens * kSizes.latent), 1.0f,
                                DType::bf16, seed + 10 + k));
        const std::string prefix = step_prefix(k);
        metadata[prefix + "shape"] = std::to_string(spec.shape.frames) + "," +
                                     std::to_string(spec.shape.height) + "," +
                                     std::to_string(spec.shape.width);
        metadata[prefix + "stage"] = std::to_string(spec.stage);
        metadata[prefix + "transition"] = std::to_string(spec.transition);
        metadata[prefix + "sigma"] = spec.sigma_text;
        metadata[prefix + "sigma_next"] = spec.sigma_next_text;
    }
    std::vector<runtime::TensorData> tensors;
    for (std::size_t k = 0; k < specs.size(); ++k) {
        const std::string prefix = step_prefix(k);
        tensors.push_back({prefix + "video",
                           DType::bf16,
                           {specs[k].video_tokens, kSizes.latent},
                           test::as_bytes(latents.videos[k].bits)});
        if (!audio) {
            continue;
        }
        tensors.push_back({prefix + "audio",
                           DType::bf16,
                           {kAudioTokens, kSizes.latent},
                           test::as_bytes(latents.audios[k].bits)});
    }
    runtime::write_safetensors(path, nullptr, tensors, metadata);
    return latents;
}

// What a step runs on, bound directly: the checkpoint's weights, and the station's valid rows
// rounded to F16 as the transformer takes them.
struct Components {
    explicit Components(const Fixture& fixture)
        : conv1d(gpu),
          normal(gpu),
          checkpoint(fixture.checkpoint),
          weights(gpu, conv1d, checkpoint, ltx2::TransformerConfig::ltx(checkpoint)),
          video_context(gpu.new_buffer(static_cast<std::size_t>(kValidRows * kSizes.video) * 2,
                                       runtime::Storage::shared, runtime::Residency::activations,
                                       "video context")),
          audio_context(gpu.new_buffer(static_cast<std::size_t>(kValidRows * kSizes.audio) * 2,
                                       runtime::Storage::shared, runtime::Residency::activations,
                                       "audio context")) {
        std::int64_t row = 0;
        for (std::int64_t r = 0; r < kContext; ++r) {
            if (fixture.mask[static_cast<std::size_t>(r)] == 0) {
                continue;
            }
            for (std::int64_t n = 0; n < kSizes.video; ++n) {
                video_context.bytes().store<_Float16>(
                    static_cast<std::size_t>(row * kSizes.video + n),
                    static_cast<_Float16>(fixture.video_encoding.values[static_cast<std::size_t>(
                        r * kSizes.video + n)]));
            }
            for (std::int64_t n = 0; n < kSizes.audio; ++n) {
                audio_context.bytes().store<_Float16>(
                    static_cast<std::size_t>(row * kSizes.audio + n),
                    static_cast<_Float16>(fixture.audio_encoding.values[static_cast<std::size_t>(
                        r * kSizes.audio + n)]));
            }
            ++row;
        }
    }

    runtime::Gpu gpu;
    kernels::ProductKernels conv1d;
    kernels::TorchMpsNormal normal;
    runtime::SafetensorsFile checkpoint;
    ltx2::TransformerWeights weights;
    Buffer video_context;
    Buffer audio_context;
};

Buffer copy_to_gpu(runtime::Gpu& gpu, std::span<const std::byte> data, const char* label) {
    Buffer buffer = gpu.new_buffer(data.size(), runtime::Storage::shared,
                                   runtime::Residency::activations, label);
    buffer.bytes().copy_from(data);
    return buffer;
}

// The F16 bits of a step of `denoiser` from `video` and `audio`, F16 bits, with the video's
// `positions` and, for a conditioned stream, its `mask` and `clean` latent (F16 bits); the
// renoise drawn where the stage's stream stands at the step's transition, after the stream's and
// the audio's draws of each transition before it.
std::pair<std::vector<std::uint16_t>, std::vector<std::uint16_t>> step_directly(
    Components& c, ltx2::Denoiser& denoiser, const StepSpec& spec,
    const std::vector<std::uint16_t>& video, const std::vector<std::uint16_t>& audio,
    const std::vector<float>& positions, const std::vector<float>* mask = nullptr,
    const std::vector<std::uint16_t>* clean = nullptr) {
    const std::int64_t tokens = spec.video_tokens;
    Buffer video_buffer = copy_to_gpu(c.gpu, std::as_bytes(std::span(video)), "video");
    Buffer audio_buffer = copy_to_gpu(c.gpu, std::as_bytes(std::span(audio)), "audio");
    Buffer mask_buffer, clean_buffer;
    kernels::Conditioned conditioned;
    if (mask != nullptr) {
        mask_buffer = copy_to_gpu(c.gpu, std::as_bytes(std::span(*mask)), "mask");
        clean_buffer = copy_to_gpu(c.gpu, std::as_bytes(std::span(*clean)), "clean");
        conditioned = {runtime::view(mask_buffer, DType::f32, {tokens}),
                       runtime::view(clean_buffer, DType::f16, {tokens, kSizes.latent})};
    }
    const std::vector<float> audio_positions = ltx2::audio_positions(kAudioTokens);
    const ltx2::DenoiseStreams streams{
        runtime::view(video_buffer, DType::f16, {tokens, kSizes.latent}),
        runtime::view(audio_buffer, DType::f16, {kAudioTokens, kSizes.latent}),
        positions,
        audio_positions,
        runtime::view(c.video_context, DType::f16, {kValidRows, kSizes.video}),
        runtime::view(c.audio_context, DType::f16, {kValidRows, kSizes.audio}),
        mask != nullptr ? &conditioned : nullptr,
        mask != nullptr ? std::span<const float>(*mask) : std::span<const float>()};
    const std::uint64_t per_transition = kernels::noise_blocks(tokens * kSizes.latent) +
                                         kernels::noise_blocks(kAudioTokens * kSizes.latent);
    kernels::NoiseStream stream(c.normal,
                                kSeed + std::span(ltx2::kAncestralSeedOffsets)[spec.stage - 1],
                                static_cast<std::uint64_t>(spec.transition) * per_transition);
    denoiser.begin_stage(streams);
    denoiser.step(streams, Sampler::ancestral, spec.sigma, spec.sigma_next,
                  spec.sigma_next > 0.0f ? &stream : nullptr);
    const auto v = video_buffer.bytes().values<std::uint16_t>();
    const auto a = audio_buffer.bytes().values<std::uint16_t>();
    return {std::vector<std::uint16_t>(v.begin(), v.begin() + video.size()),
            std::vector<std::uint16_t>(a.begin(), a.begin() + audio.size())};
}

void check_denoise(const Fixture& fixture, const fs::path& directory) {
    const std::array<StepSpec, 4> specs = {{
        {{2, 2, 3}, 1, 0, 1.0f, 0.99375f, "1.0", "0.99375", 12},
        {{2, 2, 3}, 1, 6, 0.725f, 0.421875f, "0.725", "0.421875", 12},
        {{2, 4, 6}, 2, 1, 0.725f, 0.421875f, "0.725", "0.421875", 48},
        {{2, 4, 6}, 2, 2, 0.421875f, 0.0f, "0.421875", "0", 48},
    }};
    const fs::path input = directory / "steps.safetensors";
    const fs::path output = directory / "steps_out.safetensors";
    const StepLatents latents = write_steps(input, specs, 40);
    dev::run_denoise_steps({fixture.checkpoint, fixture.text, input, output, true});

    // The same steps from the components directly.
    Components c(fixture);
    ltx2::Transformer transformer(c.gpu, c.conv1d, c.weights,
                                  ltx2::TransformerShape{48, kAudioTokens, kValidRows, kValidRows});
    ltx2::Denoiser denoiser(c.gpu, transformer, 48, kAudioTokens, kSizes.latent);
    const runtime::SafetensorsFile result(output);
    for (std::size_t k = 0; k < std::size(specs); ++k) {
        const StepSpec& spec = specs[k];
        const std::vector<float> positions = ltx2::video_positions(spec.shape, 24.0);
        const auto [video, audio] =
            step_directly(c, denoiser, spec, f16_bits(latents.videos[k].bits),
                          f16_bits(latents.audios[k].bits), positions);
        const std::string prefix = step_prefix(k);
        KINOMTL_EXPECT(tensor_bits(result, prefix + "video") == video &&
                           tensor_bits(result, prefix + "audio") == audio,
                       "step " + std::to_string(k) + " writes the bits of its step");
        KINOMTL_EXPECT(holds(result, prefix + "video_positions", positions),
                       "step " + std::to_string(k) + " writes the video positions it used");
    }
    bool refused = false;
    try {
        dev::run_denoise_steps({fixture.checkpoint, fixture.text, input, output, true});
    } catch (const Error&) {
        refused = true;
    }
    KINOMTL_EXPECT(refused, "an existing output is refused");
}

void check_denoise_conditioned(const Fixture& fixture, const fs::path& directory) {
    using ltx2::StageCondition;
    constexpr std::int64_t channels = kSizes.latent;
    const ltx2::VideoLatentShape half{2, 2, 3}, full{2, 4, 6};
    // Stage 1 anchored at frame 0 at strength 0.75 and keyed at its last pixel frame, 8, at 0.5:
    // the latent's 12 tokens and 6 appended. Stage 2 guided at frame 0 at strength 1: 48 and 24.
    const std::vector<_Float16> anchor = test::normal_f16(6 * channels, 0.0f, 1.0f, 70);
    const std::vector<_Float16> keyframe = test::normal_f16(6 * channels, 0.0f, 1.0f, 71);
    const std::vector<_Float16> guide = test::normal_f16(24 * channels, 0.0f, 1.0f, 72);
    const std::vector<_Float16> narrow = test::normal_f16(6 * 4, 0.0f, 1.0f, 73);
    const auto encoding = [](const std::vector<_Float16>& values, std::int64_t width) {
        const std::int64_t shape[] = {static_cast<std::int64_t>(values.size()) / width, width};
        return runtime::TensorView::dense(DType::f16, shape, 0,
                                          runtime::HostBytes(std::as_bytes(std::span(values))));
    };
    const ltx2::MediaCondition stage1[] = {{"start.png", 0, 0.75, encoding(anchor, channels), 2, 3},
                                           {.source = "end.png",
                                            .strength = 0.5,
                                            .latent = encoding(keyframe, channels),
                                            .height = 2,
                                            .width = 3,
                                            .each_chunk = true,
                                            .last = true}};
    const ltx2::MediaCondition stage2[] = {{.source = "start.png",
                                            .latent = encoding(guide, channels),
                                            .height = 4,
                                            .width = 6,
                                            .each_chunk = true}};
    const fs::path sidecar1 = directory / "stage1_conditioning.safetensors";
    const fs::path sidecar2 = directory / "stage2_conditioning.safetensors";
    write_media_conditioning(sidecar1, nullptr, 1, stage1, "anchor", 9, 96, 64, 24.0);
    write_media_conditioning(sidecar2, nullptr, 2, stage2, "anchor", 9, 192, 128, 24.0);

    const std::array<StepSpec, 3> specs = {{
        {half, 1, 6, 0.725f, 0.421875f, "0.725", "0.421875", 18},
        {full, 2, 1, 0.725f, 0.421875f, "0.725", "0.421875", 72},
        {full, 2, 2, 0.421875f, 0.0f, "0.421875", "0", 72},
    }};
    const fs::path input = directory / "conditioned_steps.safetensors";
    const fs::path output = directory / "conditioned_steps_out.safetensors";
    const StepLatents latents = write_steps(input, specs, 80);
    dev::run_denoise_steps(
        {fixture.checkpoint, fixture.text, input, output, true, {sidecar1, sidecar2}});

    // Each stage's stream by hand: masks 1 - strength, clean latents the encodings.
    std::vector<float> mask1(18, 1.0f), mask2(72, 1.0f);
    std::fill(mask1.begin(), mask1.begin() + 6, 0.25f);
    std::fill(mask1.begin() + 12, mask1.end(), 0.5f);
    std::fill(mask2.begin() + 48, mask2.end(), 0.0f);
    std::vector<std::uint16_t> clean1(18 * channels, 0), clean2(72 * channels, 0);
    const runtime::HostBytes clean1_bytes(std::as_writable_bytes(std::span(clean1)));
    const runtime::HostBytes clean2_bytes(std::as_writable_bytes(std::span(clean2)));
    clean1_bytes.copy_from(std::as_bytes(std::span(anchor)));
    clean1_bytes.subspan(12 * channels * sizeof(std::uint16_t))
        .copy_from(std::as_bytes(std::span(keyframe)));
    clean2_bytes.subspan(48 * channels * sizeof(std::uint16_t))
        .copy_from(std::as_bytes(std::span(guide)));
    const StageCondition conditions1[] = {{0, 0.75, true}, {8, 0.5, false}};
    const StageCondition conditions2[] = {{0, 1.0, false}};
    const std::vector<float> positions1 = ltx2::condition_video(half, 24.0, conditions1).positions;
    const std::vector<float> positions2 = ltx2::condition_video(full, 24.0, conditions2).positions;

    Components c(fixture);
    ltx2::Transformer transformer(
        c.gpu, c.conv1d, c.weights,
        ltx2::TransformerShape{72, kAudioTokens, kValidRows, kValidRows, 3});
    ltx2::Denoiser denoiser(c.gpu, transformer, 72, kAudioTokens, kSizes.latent);
    const runtime::SafetensorsFile result(output);
    for (std::size_t k = 0; k < std::size(specs); ++k) {
        const StepSpec& spec = specs[k];
        const bool first = spec.stage == 1;
        const std::vector<float>& mask = first ? mask1 : mask2;
        const std::vector<float>& positions = first ? positions1 : positions2;
        const auto [video, audio] = step_directly(
            c, denoiser, spec, f16_bits(latents.videos[k].bits), f16_bits(latents.audios[k].bits),
            positions, &mask, first ? &clean1 : &clean2);
        const std::string prefix = step_prefix(k);
        KINOMTL_EXPECT(tensor_bits(result, prefix + "video") == video &&
                           tensor_bits(result, prefix + "audio") == audio,
                       "conditioned step " + std::to_string(k) +
                           " writes the bits of its step on its stage's stream");
        KINOMTL_EXPECT(
            holds(result, prefix + "video_positions", positions) &&
                holds(result, prefix + "video_mask", mask),
            "conditioned step " + std::to_string(k) + " writes the positions and the mask it took");
    }

    const fs::path refused_output = directory / "refused_out.safetensors";
    const auto refusal = [&](const fs::path& steps, std::vector<fs::path> sidecars) {
        try {
            dev::run_denoise_steps({fixture.checkpoint, fixture.text, steps, refused_output, true,
                                    std::move(sidecars)});
        } catch (const Error& error) {
            return fs::exists(refused_output) ? std::string("(an output)")
                                              : std::string(error.what());
        }
        return std::string("(none)");
    };
    // A stage-1 step holding the latent's 12 tokens, not its stream's 18.
    const StepSpec latent_only[] = {{half, 1, 6, 0.725f, 0.421875f, "0.725", "0.421875", 12}};
    const fs::path latent_steps = directory / "latent_only_steps.safetensors";
    write_steps(latent_steps, latent_only, 90);
    // Stage 1's grid in a stage-2 sidecar; 4-channel encodings.
    const ltx2::MediaCondition off_grid[] = {
        {"start.png", 0, 1.0, encoding(anchor, channels), 2, 3}};
    const ltx2::MediaCondition narrow_condition[] = {
        {"start.png", 0, 1.0, encoding(narrow, 4), 2, 3}};
    const fs::path off_grid_sidecar = directory / "off_grid_conditioning.safetensors";
    const fs::path narrow_sidecar = directory / "narrow_conditioning.safetensors";
    write_media_conditioning(off_grid_sidecar, nullptr, 2, off_grid, "guide", 9, 192, 128, 24.0);
    write_media_conditioning(narrow_sidecar, nullptr, 1, narrow_condition, "anchor", 9, 96, 64,
                             24.0);
    const auto says = [](const std::string& message, const char* part) {
        return message.find(part) != std::string::npos;
    };
    KINOMTL_EXPECT(says(refusal(latent_steps, {sidecar1}), "step_00_video must be [18, 32]") &&
                       says(refusal(input, {sidecar1, off_grid_sidecar}),
                            "condition 0 is a 32-channel 2x3 latent, not step_01_shape's "
                            "32-channel 4x6") &&
                       says(refusal(input, {narrow_sidecar, sidecar2}),
                            "condition 0 is a 4-channel 2x3 latent, not step_00_shape's "
                            "32-channel 2x3") &&
                       says(refusal(input, {sidecar1, sidecar1}),
                            "two media-conditioning sidecars for stage 1"),
                   "a step's video not its stream's, encodings off their stage's grid or "
                   "channels, two sidecars for one stage");
}

// An adapter's targets, by the checkpoint's native names without its prefix: two of the video's
// weights and one of the audio's.
const std::array<std::string, 3> kAdapterTargets = {"transformer_blocks.0.attn1.to_q",
                                                    "transformer_blocks.1.ff.net.0.proj",
                                                    "transformer_blocks.0.audio_attn1.to_q"};

bool adapter_target(const std::string& native) {
    return std::ranges::any_of(kAdapterTargets, [&](const std::string& target) {
        return native == test::kLtxPrefix + target + ".weight";
    });
}

// A rank-2 adapter on kAdapterTargets with no configuration, so fused at its direct strength:
// every A value 1/32 and every B value 1/16, a change of exactly 1/256 to each target weight.
void write_adapter(const fs::path& path, const runtime::SafetensorsFile& checkpoint) {
    std::vector<test::Entry> entries;
    std::map<std::string, float> fill;
    for (const runtime::TensorInfo& tensor : checkpoint.tensors()) {
        if (!adapter_target(tensor.name)) {
            continue;
        }
        // The native name without its prefix and its ".weight".
        std::string target = tensor.name.substr(test::kLtxPrefix.size());
        target.resize(target.size() - 7);
        entries.push_back({target + ".lora_A.weight", DType::f32, {2, tensor.shape[1]}});
        entries.push_back({target + ".lora_B.weight", DType::bf16, {tensor.shape[0], 2}});
        fill[target + ".lora_A.weight"] = 1.0f / 32;
        fill[target + ".lora_B.weight"] = 1.0f / 16;
    }
    test::write_checkpoint(path, std::move(entries), 51, fill);
}

// The checkpoint with that adapter's change applied on the CPU: each target weight plus 1/256,
// exact in F32.
void write_prefused(const fs::path& path, const runtime::SafetensorsFile& checkpoint) {
    std::vector<std::vector<float>> replaced;
    replaced.reserve(kAdapterTargets.size());
    std::vector<runtime::TensorData> data;
    for (const runtime::TensorInfo& tensor : checkpoint.tensors()) {
        if (!adapter_target(tensor.name)) {
            data.push_back({tensor.name, tensor.dtype, tensor.shape, checkpoint.bytes(tensor)});
            continue;
        }
        std::vector<float>& values =
            replaced.emplace_back(static_cast<std::size_t>(tensor.shape[0] * tensor.shape[1]));
        for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<float>(
                runtime::read_element(checkpoint.bytes(tensor), tensor.dtype, i) + 1.0 / 256);
        }
        data.push_back({tensor.name, DType::f32, tensor.shape, std::as_bytes(std::span(values))});
    }
    runtime::write_safetensors(path, nullptr, data);
}

// Whether two denoise outputs hold the same tensors, bit for bit.
bool same_tensors(const fs::path& a_path, const fs::path& b_path) {
    const runtime::SafetensorsFile a(a_path), b(b_path);
    if (a.tensors().size() != b.tensors().size()) {
        return false;
    }
    for (const runtime::TensorInfo& tensor : a.tensors()) {
        const runtime::TensorInfo* other = b.find(tensor.name);
        if (other == nullptr || other->dtype != tensor.dtype || other->shape != tensor.shape ||
            !std::ranges::equal(a.bytes(tensor), b.bytes(*other))) {
            return false;
        }
    }
    return true;
}

// Steps denoised with an adapter give the bits the same steps give on the checkpoint with the
// adapter's change applied, with audio and saved without it; the adapter changes the video.
void check_denoise_adapter(const Fixture& fixture, const fs::path& directory) {
    const fs::path adapter = directory / "adapter.safetensors";
    const fs::path prefused = directory / "ltx_prefused.safetensors";
    {
        const runtime::SafetensorsFile checkpoint(fixture.checkpoint);
        write_adapter(adapter, checkpoint);
        write_prefused(prefused, checkpoint);
    }
    const std::array<StepSpec, 2> specs = {{
        {{2, 2, 3}, 1, 6, 0.725f, 0.421875f, "0.725", "0.421875", 12},
        {{2, 4, 6}, 2, 2, 0.421875f, 0.0f, "0.421875", "0", 48},
    }};
    for (const bool audio : {true, false}) {
        const std::string form = audio ? "audio" : "video_only";
        const fs::path input = directory / ("adapter_steps_" + form + ".safetensors");
        write_steps(input, specs, 120, audio);
        const auto run = [&](const fs::path& checkpoint, bool adapted, const std::string& name) {
            const fs::path output = directory / (name + "_" + form + ".safetensors");
            dev::DenoiseRunRequest request{checkpoint, fixture.text, input, output, true};
            if (adapted) {
                request.adapters = {adapter};
            }
            dev::run_denoise_steps(request);
            return output;
        };
        const fs::path adapted = run(fixture.checkpoint, true, "adapted");
        const fs::path expected = run(prefused, false, "prefused");
        const fs::path plain = run(fixture.checkpoint, false, "plain");
        const runtime::SafetensorsFile adapted_file(adapted), plain_file(plain);
        KINOMTL_EXPECT(same_tensors(adapted, expected) &&
                           (adapted_file.find(step_prefix(0) + "audio") != nullptr) == audio,
                       "steps " + std::string(audio ? "with audio" : "saved without audio") +
                           " denoised with an adapter write the bits of the checkpoint with its "
                           "change applied");
        KINOMTL_EXPECT(tensor_bits(adapted_file, step_prefix(0) + "video") !=
                           tensor_bits(plain_file, step_prefix(0) + "video"),
                       "the adapter changes the steps' video");
    }
}

void check_upscale(const fs::path& directory) {
    using namespace test::upscaler;
    const Model model = make_model(61);
    const fs::path upscaler_path = directory / "upscaler.safetensors";
    const fs::path vae_path = directory / "vae.safetensors";
    write_files(upscaler_path, vae_path, model);
    const std::int64_t tokens = kFrames * kHeight * kWidth;
    const test::Stored latent =
        test::normal_values(static_cast<std::size_t>(kLatent * tokens), 1.0f, DType::bf16, 62);
    const fs::path input = directory / "stage1.safetensors";
    const fs::path output = directory / "upscaled.safetensors";
    const runtime::TensorData tensors[] = {{"video_latent",
                                            DType::bf16,
                                            {1, kLatent, kFrames, kHeight, kWidth},
                                            test::as_bytes(latent.bits)}};
    runtime::write_safetensors(input, nullptr, tensors);
    dev::run_upscale({upscaler_path, vae_path, input, output});

    runtime::Gpu gpu;
    Buffer in = gpu.new_buffer(static_cast<std::size_t>(tokens * kLatent) * 2,
                               runtime::Storage::shared, runtime::Residency::activations, "in");
    for (std::int64_t c = 0; c < kLatent; ++c) {
        for (std::int64_t t = 0; t < tokens; ++t) {
            in.bytes().store<_Float16>(
                static_cast<std::size_t>(t * kLatent + c),
                static_cast<_Float16>(latent.values[static_cast<std::size_t>(c * tokens + t)]));
        }
    }
    Buffer out = gpu.new_buffer(static_cast<std::size_t>(4 * tokens * kLatent) * 2,
                                runtime::Storage::shared, runtime::Residency::activations, "out");
    ltx2::SpatialUpscaler upscaler(gpu, runtime::SafetensorsFile(upscaler_path),
                                   runtime::SafetensorsFile(vae_path));
    upscaler.upscale(runtime::view(in, DType::f16, {tokens, kLatent}), kFrames, kHeight, kWidth,
                     runtime::view(out, DType::f16, {4 * tokens, kLatent}));
    const runtime::SafetensorsFile result(output);
    const runtime::TensorInfo& info = result.tensor("video_latent");
    const std::vector<std::int64_t> shape = {1, kLatent, kFrames, 2 * kHeight, 2 * kWidth};
    const std::vector<std::uint16_t> written = tensor_bits(result, "video_latent");
    const auto up = out.bytes().values<std::uint16_t>();
    bool same = info.dtype == DType::f16 && info.shape == shape;
    for (std::int64_t c = 0; same && c < kLatent; ++c) {
        for (std::int64_t t = 0; t < 4 * tokens; ++t) {
            same = same &&
                   written[static_cast<std::size_t>(c * 4 * tokens + t)] == up[t * kLatent + c];
        }
    }
    KINOMTL_EXPECT(same, "upscale writes, channels first, the bits the upscaler gives its input");
}

void check_adain(const fs::path& directory) {
    constexpr std::int64_t kChannels = 128, kFrames = 2, kRows = 3, kColumns = 4;
    constexpr std::int64_t kTokens = kFrames * kRows * kColumns;
    const test::Stored reference =
        test::normal_values(static_cast<std::size_t>(kChannels * kTokens), 1.3f, DType::bf16, 63);
    std::vector<float> latent(static_cast<std::size_t>(kChannels * 4 * kTokens));
    {
        const test::Stored drawn = test::normal_values(latent.size(), 0.7f, DType::f16, 64);
        for (std::size_t i = 0; i < latent.size(); ++i) {
            latent[i] = static_cast<float>(drawn.values[i]) + 0.25f;
        }
    }
    const fs::path reference_path = directory / "adain_stage1.safetensors";
    const fs::path latent_path = directory / "adain_upscaled.safetensors";
    const fs::path output = directory / "adain_restyled.safetensors";
    const runtime::TensorData reference_tensors[] = {{"video_latent",
                                                      DType::bf16,
                                                      {1, kChannels, kFrames, kRows, kColumns},
                                                      test::as_bytes(reference.bits)}};
    runtime::write_safetensors(reference_path, nullptr, reference_tensors);
    // Channels first without the batch, F32.
    const runtime::TensorData latent_tensors[] = {{"video_latent",
                                                   DType::f32,
                                                   {kChannels, kFrames, 2 * kRows, 2 * kColumns},
                                                   test::as_bytes(latent)}};
    runtime::write_safetensors(latent_path, nullptr, latent_tensors);
    const dev::AdainRunReport report = dev::run_adain(
        {.reference = reference_path, .latent = latent_path, .output = output, .factor = 0.5f});

    runtime::Gpu gpu;
    const std::int64_t tokens = 4 * kTokens;
    Buffer ref = gpu.new_buffer(static_cast<std::size_t>(kTokens * kChannels) * 2,
                                runtime::Storage::shared, runtime::Residency::activations, "ref");
    Buffer in = gpu.new_buffer(static_cast<std::size_t>(tokens * kChannels) * 2,
                               runtime::Storage::shared, runtime::Residency::activations, "in");
    for (std::int64_t c = 0; c < kChannels; ++c) {
        for (std::int64_t t = 0; t < kTokens; ++t) {
            ref.bytes().store<_Float16>(
                static_cast<std::size_t>(t * kChannels + c),
                static_cast<_Float16>(reference.values[static_cast<std::size_t>(c * kTokens + t)]));
        }
        for (std::int64_t t = 0; t < tokens; ++t) {
            in.bytes().store<_Float16>(
                static_cast<std::size_t>(t * kChannels + c),
                static_cast<_Float16>(latent[static_cast<std::size_t>(c * tokens + t)]));
        }
    }
    ltx2::LatentAdain adain(gpu);
    adain.restyle(runtime::view(in, DType::f16, {tokens, kChannels}),
                  runtime::view(ref, DType::f16, {kTokens, kChannels}), 0.5f);
    const runtime::SafetensorsFile result(output);
    const runtime::TensorInfo& info = result.tensor("video_latent");
    const std::vector<std::uint16_t> written = tensor_bits(result, "video_latent");
    const auto restyled = in.bytes().values<std::uint16_t>();
    bool same =
        info.dtype == DType::f16 &&
        info.shape == std::vector<std::int64_t>{1, kChannels, kFrames, 2 * kRows, 2 * kColumns};
    for (std::int64_t c = 0; same && c < kChannels; ++c) {
        for (std::int64_t t = 0; t < tokens; ++t) {
            same = same &&
                   written[static_cast<std::size_t>(c * tokens + t)] == restyled[t * kChannels + c];
        }
    }
    KINOMTL_EXPECT(same && report.adain.reference_tokens == kTokens &&
                       report.adain.latent_tokens == tokens && report.adain.factor == 0.5f,
                   "adain writes, channels first, the bits LatentAdain gives the token-major F16 "
                   "latent and reference, and reports both sides' tokens");
    KINOMTL_EXPECT(
        test::refused([&] {
            dev::run_adain({.reference = reference_path, .latent = latent_path, .output = output});
        }),
        "adain refuses an existing output");
}

// adain --anchored: a reference raised half a gauge unit above the latent's reading, so anchored
// pushes texture, restyles the latent to the bits the generation's AdaIN stage gives their F16
// token-major copies on sol25-adapter's calibration with the calibration file's texture estimate,
// written channels first, with the stage's readings, record and notices. A refine the calibration
// lists no numbers for, and a reference off half the latent's grid, are refused.
void check_adain_anchored(const fs::path& directory) {
    constexpr std::int64_t kChannels = 128, kFrames = 2, kRows = 4, kColumns = 6;
    constexpr std::int64_t kTokens = kFrames * kRows * kColumns, kLatentTokens = 4 * kTokens;
    const config::ltx2::AdainCalibrationData& data = config::ltx2::adain_calibration();
    // Channels-first F32 values, as the files hold them, and each channel's mean.
    const auto drawn = [](std::int64_t tokens, float scale, float shift, std::uint64_t seed) {
        const test::Stored values = test::normal_values(
            static_cast<std::size_t>(kChannels * tokens), scale, DType::f16, seed);
        std::vector<float> out(values.values.size());
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] = static_cast<float>(values.values[i]) + shift;
        }
        return out;
    };
    const auto reading = [&](const std::vector<float>& values, std::int64_t tokens) {
        std::vector<double> means(static_cast<std::size_t>(kChannels), 0.0);
        for (std::size_t i = 0; i < values.size(); ++i) {
            means[i / static_cast<std::size_t>(tokens)] +=
                static_cast<double>(static_cast<_Float16>(values[i])) / static_cast<double>(tokens);
        }
        return ltx2::gauge_reading(data.gauge, means);
    };
    std::vector<float> reference = drawn(kTokens, 1.1f, 0.0f, 71);
    const std::vector<float> latent = drawn(kLatentTokens, 0.7f, 0.25f, 72);
    // The reference moved along the gauge's direction to read half a unit above the latent.
    const double raise = reading(latent, kLatentTokens) + 0.5 - reading(reference, kTokens);
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const std::size_t c = i / static_cast<std::size_t>(kTokens);
        reference[i] += static_cast<float>(raise * (data.gauge.half[c] - data.gauge.full[c]));
    }
    const fs::path reference_path = directory / "anchored_stage1.safetensors";
    const fs::path latent_path = directory / "anchored_upscaled.safetensors";
    const fs::path output = directory / "anchored_restyled.safetensors";
    const runtime::TensorData reference_tensors[] = {{"video_latent",
                                                      DType::f32,
                                                      {1, kChannels, kFrames, kRows, kColumns},
                                                      test::as_bytes(reference)}};
    runtime::write_safetensors(reference_path, nullptr, reference_tensors);
    const runtime::TensorData latent_tensors[] = {{"video_latent",
                                                   DType::f32,
                                                   {1, kChannels, kFrames, 2 * kRows, 2 * kColumns},
                                                   test::as_bytes(latent)}};
    runtime::write_safetensors(latent_path, nullptr, latent_tensors);
    const ltx2::AdainAnchored anchored{.fallback = ltx2::AdainFallback::off};
    const dev::AdainRunReport report = dev::run_adain({.reference = reference_path,
                                                       .latent = latent_path,
                                                       .output = output,
                                                       .anchored = anchored});

    // The stage generate runs for --adain anchored, on the latents' F16 token-major copies.
    runtime::Gpu gpu;
    const auto token_major = [&](const std::vector<float>& values, std::int64_t tokens,
                                 const char* label) {
        Buffer buffer =
            gpu.new_buffer(static_cast<std::size_t>(tokens * kChannels) * 2,
                           runtime::Storage::shared, runtime::Residency::activations, label);
        for (std::int64_t c = 0; c < kChannels; ++c) {
            for (std::int64_t t = 0; t < tokens; ++t) {
                buffer.bytes().store<_Float16>(
                    static_cast<std::size_t>(t * kChannels + c),
                    static_cast<_Float16>(values[static_cast<std::size_t>(c * tokens + t)]));
            }
        }
        return buffer;
    };
    Buffer ref = token_major(reference, kTokens, "anchored reference");
    Buffer in = token_major(latent, kLatentTokens, "anchored latent");
    const config::ltx2::AdainRefineCalibration& refine =
        *config::ltx2::adain_refine_calibration("sol25-adapter", 1);
    ltx2::AdainRequest request;
    request.anchored = anchored;
    request.anchored->texture = data.texture;
    request.gauge = data.gauge;
    request.calibration = {.target = refine.target,
                           .slope = refine.slope,
                           .offset = refine.offset,
                           .floor = data.floor,
                           .cap = data.cap,
                           .warning_level = refine.warning_level,
                           .region_share = refine.region_share};
    ltx2::AdainStage stage(gpu, request);
    const ltx2::AdainStage::Chunk chunk{runtime::view(in, DType::f16, {kLatentTokens, kChannels}),
                                        runtime::view(ref, DType::f16, {kTokens, kChannels}),
                                        {kFrames, 2 * kRows, 2 * kColumns}};
    ltx2::AdainReport expected;
    const std::vector<std::string> notices =
        stage.restyle({&chunk, 1}, std::nullopt, request.calibration.offset, expected);
    const runtime::SafetensorsFile result(output);
    const std::vector<std::uint16_t> written = tensor_bits(result, "video_latent");
    const auto restyled = in.bytes().values<std::uint16_t>();
    bool same = written.size() == static_cast<std::size_t>(kLatentTokens * kChannels);
    for (std::int64_t c = 0; same && c < kChannels; ++c) {
        for (std::int64_t t = 0; t < kLatentTokens; ++t) {
            same = same && written[static_cast<std::size_t>(c * kLatentTokens + t)] ==
                               restyled[t * kChannels + c];
        }
    }
    KINOMTL_EXPECT(same && report.anchored && report.anchored->decision == "pushed" &&
                       expected.anchored->decision == "pushed" &&
                       report.anchored->gate_mean == expected.anchored->gate_mean &&
                       report.anchored->forecast == expected.anchored->forecast &&
                       report.adain.factor == static_cast<float>(expected.factor) &&
                       report.reference_reading == expected.gauge->stage1 &&
                       report.latent_reading == expected.gauge->upscaled &&
                       report.restyled_reading == expected.gauge->start &&
                       report.notices == notices && report.adain.latent_tokens == kLatentTokens &&
                       report.anchored->map_gpu_seconds > 0.0,
                   "adain --anchored writes, channels first, the bits the generation's AdaIN stage "
                   "gives, with its readings, record and notices, the map's GPU time among them");
    KINOMTL_EXPECT(test::refused([&] {
                       dev::run_adain({.reference = reference_path,
                                       .latent = latent_path,
                                       .output = directory / "anchored_three.safetensors",
                                       .anchored = anchored,
                                       .refiner_steps = 3});
                   }) &&
                       test::refused([&] {
                           dev::run_adain({.reference = latent_path,
                                           .latent = latent_path,
                                           .output = directory / "anchored_grid.safetensors",
                                           .anchored = anchored});
                       }),
                   "adain --anchored refuses a refine the calibration lists no numbers for, and a "
                   "reference off half the latent's grid");
}

void check_noise(const fs::path& directory) {
    const fs::path output = directory / "noise.safetensors";
    dev::run_noise({42, 3, {17, 9}, output});
    runtime::Gpu gpu;
    const kernels::TorchMpsNormal normal(gpu);
    kernels::NoiseStream stream(normal, 42, 3);
    const runtime::SafetensorsFile result(output);
    for (int i = 0; i < 2; ++i) {
        const std::int64_t count = i == 0 ? 17 : 9;
        Buffer buffer =
            gpu.new_buffer(static_cast<std::size_t>(count) * 4, runtime::Storage::shared,
                           runtime::Residency::activations, "draw");
        runtime::CommandBuffer commands = gpu.begin("noise run test");
        stream.normal(commands, runtime::view(buffer, DType::f32, {count}));
        gpu.wait(gpu.commit(commands));
        const std::span<const std::byte> written =
            result.bytes(result.tensor("draw_" + std::to_string(i)));
        KINOMTL_EXPECT(
            written.size() == static_cast<std::size_t>(count) * 4 &&
                std::ranges::equal(std::as_bytes(std::span(written)).first(written.size()),
                                   buffer.bytes().read().first(written.size())),
            "draw " + std::to_string(i) + " is the stream's next draw");
    }
    KINOMTL_EXPECT(result.metadata().at("philox_blocks") == std::to_string(stream.philox_blocks()),
                   "the file records where the stream stands after its draws");

    // MLX's stream drawn in F16 and patchified: F16 rows, the stream's own patchified draw.
    const fs::path patched = directory / "noise_patched.safetensors";
    dev::NoiseRunRequest request{7, 0, {3 * 2 * 8 * 12}, patched, NoiseBackend::mlx, 1};
    request.f16 = true;
    request.channels = 3;
    request.frames = 2;
    request.height = 8;
    request.width = 12;
    request.patch = 4;
    dev::run_noise(request);
    const kernels::MlxNormal mlx(gpu);
    kernels::NoiseStream keyed(mlx, 7, 1);
    Buffer buffer = gpu.new_buffer(576 * 2, runtime::Storage::shared,
                                   runtime::Residency::activations, "patched draw");
    const kernels::NoisePatches patches{3, 2, 8, 12, 4};
    runtime::CommandBuffer commands = gpu.begin("noise run test: patches");
    keyed.normal(commands, runtime::view(buffer, DType::f16, {12, 48}),
                 {.mlx_values = DType::f16, .patches = &patches});
    gpu.wait(gpu.commit(commands));
    const runtime::SafetensorsFile written(patched);
    const runtime::TensorInfo& tensor = written.tensor("draw_0");
    KINOMTL_EXPECT(tensor.dtype == DType::f16 &&
                       tensor.shape == std::vector<std::int64_t>({12, 48}) &&
                       std::ranges::equal(written.bytes(tensor), buffer.bytes().read()),
                   "an F16 patchified MLX draw is written as the stream's [12, 48] rows");
}

}  // namespace

int main() {
    return test::run("sampling_runs", [] {
        const test::TemporaryDirectory directory;
        const Fixture fixture = write_fixture(directory.path);
        check_denoise(fixture, directory.path);
        check_denoise_conditioned(fixture, directory.path);
        check_denoise_adapter(fixture, directory.path);
        check_upscale(directory.path);
        check_adain(directory.path);
        check_adain_anchored(directory.path);
        check_noise(directory.path);
    });
}
