// LTX's denoising on a small checkpoint: a stage is its noising, then each step a transformer
// forward and the sampler's update. Stage 1's eight ancestral steps and then stage 2's three Euler
// steps, through the Denoiser, give the bits of the same sequence written out step by step from the
// pieces it composes: the stage's start noises video then audio with the next draws of the run's
// stream; each renoising step draws video then audio from the stage's own stream, and the last step
// draws nothing. The streams end where those draws leave them. A stage's hook sees each block of
// every step's forward, in order, with its command buffer before the block and its commit after,
// and then the forward's end. A latent that is not finite fails the step, naming the stream. A
// conditioned stage, an anchor on latent frame 0 at strength 1 and a keyframe at strength 0.75
// appended, gives the bits of its steps written out with the mask and the clean latent, its draws
// covering the appended tokens too; the anchor's tokens end exactly clean. A stage with a generated
// keyframe slot gives the bits of its steps written out with the keyframe marker on latent frame
// 0's tokens and the slot's, and differs from the same stage unmarked. A stage with frozen audio
// gives the bits of its steps written out with the audio read at sigma 0 and never noised, drawn
// for or updated, its audio latent as it began. A sparse stage encodes its routing order once,
// before its first step, and runs the sparse kernels on each step its schedule gives a tau, on
// every block but its dense layers. A stage of the video alone draws, runs and updates the video
// alone, and a stage of the audio alone the audio alone, its noise the stream's first draw.
#include "engine/models/ltx2/denoise.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/kernels/noise.hpp"
#include "engine/kernels/product.hpp"
#include "engine/kernels/sampler.hpp"
#include "engine/kernels/values.hpp"
#include "engine/models/ltx2/conditioning.hpp"
#include "engine/models/ltx2/latents.hpp"
#include "engine/models/ltx2/transformer.hpp"
#include "engine/models/ltx2/transformer_weights.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/sampling.hpp"
#include "tests/engine/models/ltx2/ltx_checkpoint.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using kernels::NoiseStream;
using ltx2::DenoiseStreams;
using ltx2::Transformer;
using ltx2::TransformerShape;
using runtime::Buffer;
using runtime::DType;
using runtime::TensorView;
using test::upload;

constexpr test::LtxSizes kSizes{256, 2, 1024, 128, 2, 512, 32, 256, 2};
constexpr ltx2::VideoLatentShape kVideo{3, 2, 2};
constexpr std::int64_t kAudioTokens = 5, kContext = 9;
constexpr std::uint64_t kSeed = 7;

Buffer zeros(runtime::Gpu& gpu, std::int64_t tokens, const std::string& label) {
    Buffer buffer =
        gpu.new_buffer(static_cast<std::size_t>(tokens * kSizes.latent) * 2,
                       runtime::Storage::shared, runtime::Residency::activations, label);
    std::ranges::fill(buffer.bytes().write(), std::byte{0});
    return buffer;
}

TensorView rows(const Buffer& buffer, std::int64_t tokens) {
    return runtime::view(buffer, DType::f16, {tokens, kSizes.latent});
}

using test::snapshot;

struct Inputs {
    std::vector<float> video_positions = ltx2::video_positions(kVideo, 24.0);
    std::vector<float> audio_positions = ltx2::audio_positions(kAudioTokens);
    Buffer video_context, audio_context;
};

// The sequence written out: noising at sigmas[0] from `initial`, then each step's forward, draws
// and update, from the pieces the Denoiser composes; with `conditioned`, over the video stream's
// `video_tokens` and `positions`, each token's timestep from `mask`. Without an `audio` buffer,
// over a transformer made without audio, the video alone: its draws, forwards and updates; without
// a `video` buffer, over a transformer made without video, the audio alone. With `frozen_audio`,
// the audio is read at sigma 0 in every step and never noised, drawn for or updated; with
// `frozen_video`, the video so.
void by_hand(runtime::Gpu& gpu, Transformer& transformer, const kernels::SamplerKernels& sampler,
             const Inputs& in, const Buffer& video, const Buffer& audio,
             std::span<const float> sigmas, Sampler kind, NoiseStream& initial,
             NoiseStream* transition, const kernels::Conditioned* conditioned = nullptr,
             std::span<const float> mask = {}, std::span<const float> positions = {},
             std::int64_t video_tokens = kVideo.tokens(),
             std::span<const ltx2::TokenRange> keyframes = {}, bool frozen_audio = false,
             bool frozen_video = false) {
    const bool with_video = video.valid();
    const bool with_audio = audio.valid();
    const bool stepped_video = with_video && !frozen_video;
    const bool stepped_audio = with_audio && !frozen_audio;
    if (positions.empty() && with_video) {
        positions = in.video_positions;
    }
    Buffer video_noise = with_video ? zeros(gpu, video_tokens, "hand video noise") : Buffer();
    Buffer audio_noise = with_audio ? zeros(gpu, kAudioTokens, "hand audio noise") : Buffer();
    Buffer video_velocity = with_video ? zeros(gpu, video_tokens, "hand video velocity") : Buffer();
    Buffer audio_velocity = with_audio ? zeros(gpu, kAudioTokens, "hand audio velocity") : Buffer();
    {
        runtime::CommandBuffer commands = gpu.begin("hand: stage noise");
        if (stepped_video) {
            initial.normal(commands, rows(video_noise, video_tokens));
        }
        if (stepped_audio) {
            initial.normal(commands, rows(audio_noise, kAudioTokens));
        }
        if (stepped_video) {
            sampler.encode_noise(commands, rows(video, video_tokens),
                                 rows(video_noise, video_tokens), sigmas[0],
                                 rows(video, video_tokens), conditioned);
        }
        if (stepped_audio) {
            sampler.encode_noise(commands, rows(audio, kAudioTokens),
                                 rows(audio_noise, kAudioTokens), sigmas[0],
                                 rows(audio, kAudioTokens));
        }
        gpu.wait(gpu.commit(commands));
    }
    const TensorView video_context =
        with_video ? runtime::view(in.video_context, DType::f16, {kContext, kSizes.video})
                   : TensorView{};
    const TensorView audio_context =
        with_audio ? runtime::view(in.audio_context, DType::f16, {kContext, kSizes.audio})
                   : TensorView{};
    for (std::size_t s = 0; s + 1 < sigmas.size(); ++s) {
        // Each written-out step plans its stage afresh, which holds the denoiser's one plan a
        // stage to the bits of a plan a step.
        transformer.begin_stage(
            with_video ? ltx2::StreamStage{positions, mask, keyframes} : ltx2::StreamStage{},
            with_audio ? ltx2::StreamStage{in.audio_positions} : ltx2::StreamStage{});
        runtime::CommandBuffer commands = gpu.begin("hand: step");
        transformer.encode_step(commands,
                                ltx2::StreamStep{frozen_video ? 0.0f : sigmas[s], video_context},
                                ltx2::StreamStep{frozen_audio ? 0.0f : sigmas[s], audio_context});
        transformer.encode_patchify(commands, with_video ? rows(video, video_tokens) : TensorView{},
                                    with_audio ? rows(audio, kAudioTokens) : TensorView{});
        for (int block = 0; block < kSizes.blocks; ++block) {
            transformer.encode_block(commands, block);
        }
        runtime::Signal video_out, audio_out;
        if (with_video) {
            video_out = {DType::f16,
                         video_tokens,
                         kSizes.latent,
                         0,
                         video_velocity.gpu_address(),
                         video_velocity.bytes()};
        }
        if (with_audio) {
            audio_out = {DType::f16,
                         kAudioTokens,
                         kSizes.latent,
                         0,
                         audio_velocity.gpu_address(),
                         audio_velocity.bytes()};
        }
        transformer.encode_output(commands, video_out, audio_out);
        const kernels::StepCoefficients step =
            kernels::StepCoefficients::of(kind, sigmas[s], sigmas[s + 1]);
        const TensorView video_noise_view =
            with_video ? rows(video_noise, video_tokens) : TensorView{};
        const TensorView audio_noise_view =
            with_audio ? rows(audio_noise, kAudioTokens) : TensorView{};
        if (step.renoises()) {
            if (stepped_video) {
                transition->normal(commands, video_noise_view);
            }
            if (stepped_audio) {
                transition->normal(commands, audio_noise_view);
            }
        }
        if (stepped_video) {
            sampler.encode_step(commands, rows(video, video_tokens),
                                rows(video_velocity, video_tokens),
                                step.renoises() ? &video_noise_view : nullptr, step,
                                rows(video, video_tokens), conditioned);
        }
        if (stepped_audio) {
            sampler.encode_step(
                commands, rows(audio, kAudioTokens), rows(audio_velocity, kAudioTokens),
                step.renoises() ? &audio_noise_view : nullptr, step, rows(audio, kAudioTokens));
        }
        gpu.wait(gpu.commit(commands));
    }
}

struct Recorder : ltx2::BlockHook {
    std::vector<int> before, after;
    std::vector<std::uint64_t> values;
    int forwards = 0;  // the ends of forwards seen
    void before_block(int block) override { before.push_back(block); }
    void after_commit(int block, std::uint64_t value) override {
        after.push_back(block);
        values.push_back(value);
    }
    void after_forward() override { ++forwards; }
};

}  // namespace

int main() {
    return test::run("denoise", [] {
        const test::TemporaryDirectory directory;
        const std::filesystem::path path = directory.path / "ltx.safetensors";
        test::write_checkpoint(path, test::ltx_entries(kSizes, false, true), 2026);
        runtime::Gpu gpu;
        const kernels::ProductKernels kernels(gpu);
        const runtime::SafetensorsFile file(path);
        const ltx2::TransformerWeights weights(gpu, kernels, file,
                                               ltx2::TransformerConfig::ltx(file));
        // Room for a conditioned stream: an appended frame's tokens and three timesteps.
        constexpr std::int64_t kStreamTokens = 16;
        Transformer transformer(
            gpu, kernels, weights,
            TransformerShape{kStreamTokens, kAudioTokens, kContext, kContext, 3});
        const kernels::TorchMpsNormal normal(gpu);
        const kernels::SamplerKernels sampler(gpu);
        ltx2::Denoiser denoiser(gpu, transformer, kStreamTokens, kAudioTokens, kSizes.latent);

        Inputs in;
        in.video_context = upload(
            gpu, test::normal_f16(static_cast<std::size_t>(kContext * kSizes.video), 0.0f, 1.0f, 3),
            "video context");
        in.audio_context = upload(
            gpu, test::normal_f16(static_cast<std::size_t>(kContext * kSizes.audio), 0.0f, 1.0f, 4),
            "audio context");
        const std::int64_t video_tokens = kVideo.tokens();
        Buffer video = zeros(gpu, video_tokens, "video latent");
        Buffer audio = zeros(gpu, kAudioTokens, "audio latent");
        const DenoiseStreams streams{
            rows(video, video_tokens),
            rows(audio, kAudioTokens),
            in.video_positions,
            in.audio_positions,
            runtime::view(in.video_context, DType::f16, {kContext, kSizes.video}),
            runtime::view(in.audio_context, DType::f16, {kContext, kSizes.audio})};

        NoiseStream initial(normal, kSeed);
        NoiseStream stage1(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
        Recorder recorder;
        const auto stage1_times = denoiser.stage(streams, ltx2::kStage1Sigmas, Sampler::ancestral,
                                                 initial, &stage1, &recorder);
        const std::vector<std::uint16_t> video_after_1 = snapshot<std::uint16_t>(video);
        const std::vector<std::uint16_t> audio_after_1 = snapshot<std::uint16_t>(audio);
        denoiser.stage(streams, ltx2::kStage2Sigmas, Sampler::euler, initial, nullptr);

        Buffer hand_video = zeros(gpu, video_tokens, "hand video");
        Buffer hand_audio = zeros(gpu, kAudioTokens, "hand audio");
        NoiseStream hand_initial(normal, kSeed);
        NoiseStream hand_stage1(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
        by_hand(gpu, transformer, sampler, in, hand_video, hand_audio, ltx2::kStage1Sigmas,
                Sampler::ancestral, hand_initial, &hand_stage1);
        KINOMTL_EXPECT(snapshot<std::uint16_t>(hand_video) == video_after_1 &&
                           snapshot<std::uint16_t>(hand_audio) == audio_after_1,
                       "stage 1 gives the bits of its steps written out");
        by_hand(gpu, transformer, sampler, in, hand_video, hand_audio, ltx2::kStage2Sigmas,
                Sampler::euler, hand_initial, nullptr);
        KINOMTL_EXPECT(snapshot<std::uint16_t>(hand_video) == snapshot<std::uint16_t>(video) &&
                           snapshot<std::uint16_t>(hand_audio) == snapshot<std::uint16_t>(audio),
                       "stage 2 gives the bits of its steps written out");

        const std::uint64_t video_blocks = kernels::noise_blocks(video_tokens * kSizes.latent);
        const std::uint64_t audio_blocks = kernels::noise_blocks(kAudioTokens * kSizes.latent);
        KINOMTL_EXPECT(
            initial.draws() == 4 && initial.philox_blocks() == 2 * (video_blocks + audio_blocks),
            "the run's stream drew each stage's video and audio once");
        KINOMTL_EXPECT(
            stage1.draws() == 14 && stage1.philox_blocks() == 7 * (video_blocks + audio_blocks),
            "stage 1's stream drew video and audio at each of its seven renoising "
            "steps, and nothing at the last");
        KINOMTL_EXPECT(stage1_times.size() == 8, "stage 1 ran eight steps");
        bool ordered = recorder.before.size() == static_cast<std::size_t>(8 * kSizes.blocks) &&
                       recorder.after == recorder.before;
        for (std::size_t i = 0; i < recorder.before.size(); ++i) {
            ordered = ordered &&
                      recorder.before[i] ==
                          static_cast<int>(i % static_cast<std::size_t>(kSizes.blocks)) &&
                      (i == 0 || recorder.values[i] > recorder.values[i - 1]);
        }
        KINOMTL_EXPECT(ordered,
                       "the hook saw every step's blocks once each, in order, "
                       "each committed after the one before");
        KINOMTL_EXPECT(recorder.forwards == 8,
                       "the hook saw the end of each of the eight steps' forwards once, not " +
                           std::to_string(recorder.forwards) + " ends");

        // A stage in two parts, the second taking up the latents and noise streams the first left,
        // as a stage that rebinds its transformer between segments runs: the whole stage's bits.
        {
            Buffer parts_video = zeros(gpu, video_tokens, "two-part video");
            Buffer parts_audio = zeros(gpu, kAudioTokens, "two-part audio");
            const DenoiseStreams parts{rows(parts_video, video_tokens),
                                       rows(parts_audio, kAudioTokens),
                                       in.video_positions,
                                       in.audio_positions,
                                       streams.video_context,
                                       streams.audio_context};
            NoiseStream parts_initial(normal, kSeed);
            NoiseStream parts_stage(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
            const auto first = denoiser.stage(parts, ltx2::kStage1Sigmas, Sampler::ancestral,
                                              parts_initial, &parts_stage, nullptr, {}, {}, {0, 3});
            const auto rest = denoiser.stage(parts, ltx2::kStage1Sigmas, Sampler::ancestral,
                                             parts_initial, &parts_stage, nullptr, {}, {}, {3, 0});
            KINOMTL_EXPECT(first.size() == 3 && rest.size() == 5 &&
                               snapshot<std::uint16_t>(parts_video) == video_after_1 &&
                               snapshot<std::uint16_t>(parts_audio) == audio_after_1 &&
                               parts_initial.draws() == 2 && parts_stage.draws() == 14,
                           "stage 1 run as steps 0 to 2, then 3 to 7, gives the whole stage's "
                           "bits from the same draws");
            test::expect_refused(
                [&] {
                    denoiser.stage(parts, ltx2::kStage1Sigmas, Sampler::ancestral, parts_initial,
                                   &parts_stage, nullptr, {}, {}, {5, 5});
                },
                "a part with no steps", "to a later one");
        }

        // A given schedule: two steps, from a level below 1 to one above 0, as written out.
        {
            constexpr float kGiven[] = {0.9f, 0.5f, 0.2f};
            Buffer given_video = zeros(gpu, video_tokens, "given-schedule video");
            Buffer given_audio = zeros(gpu, kAudioTokens, "given-schedule audio");
            const DenoiseStreams given{rows(given_video, video_tokens),
                                       rows(given_audio, kAudioTokens),
                                       in.video_positions,
                                       in.audio_positions,
                                       streams.video_context,
                                       streams.audio_context};
            NoiseStream given_initial(normal, kSeed);
            NoiseStream given_stage(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
            const auto given_times = denoiser.stage(given, kGiven, Sampler::ancestral,
                                                    given_initial, &given_stage, nullptr);
            Buffer hand_given_video = zeros(gpu, video_tokens, "hand given-schedule video");
            Buffer hand_given_audio = zeros(gpu, kAudioTokens, "hand given-schedule audio");
            NoiseStream hand_given_initial(normal, kSeed);
            NoiseStream hand_given_stage(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
            by_hand(gpu, transformer, sampler, in, hand_given_video, hand_given_audio, kGiven,
                    Sampler::ancestral, hand_given_initial, &hand_given_stage);
            KINOMTL_EXPECT(given_times.size() == 2 &&
                               snapshot<std::uint16_t>(hand_given_video) ==
                                   snapshot<std::uint16_t>(given_video) &&
                               snapshot<std::uint16_t>(hand_given_audio) ==
                                   snapshot<std::uint16_t>(given_audio),
                           "a given schedule runs one step a level after its first, as written "
                           "out");
        }

        // Frozen audio, held fixed as LTX holds a frozen modality: a stage gives the bits of its
        // steps written out with the audio read at sigma 0 and never noised, drawn for or updated;
        // the audio latent ends as it began, bit for bit, the streams draw the video's noise
        // alone, and the video ends elsewhere than beside audio that is denoised with it.
        {
            constexpr float kFrozen[] = {0.9f, 0.5f, 0.2f};
            Buffer frozen_video = zeros(gpu, video_tokens, "frozen-audio video");
            Buffer frozen_audio = upload(gpu, audio_after_1, "frozen audio");
            DenoiseStreams frozen{rows(frozen_video, video_tokens),
                                  rows(frozen_audio, kAudioTokens),
                                  in.video_positions,
                                  in.audio_positions,
                                  streams.video_context,
                                  streams.audio_context};
            frozen.audio_frozen = true;
            NoiseStream frozen_initial(normal, kSeed);
            NoiseStream frozen_stage(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
            denoiser.stage(frozen, kFrozen, Sampler::ancestral, frozen_initial, &frozen_stage);
            Buffer hand_frozen_video = zeros(gpu, video_tokens, "hand frozen-audio video");
            Buffer hand_frozen_audio = upload(gpu, audio_after_1, "hand frozen audio");
            NoiseStream hand_frozen_initial(normal, kSeed);
            NoiseStream hand_frozen_stage(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
            by_hand(gpu, transformer, sampler, in, hand_frozen_video, hand_frozen_audio, kFrozen,
                    Sampler::ancestral, hand_frozen_initial, &hand_frozen_stage, nullptr, {}, {},
                    video_tokens, {}, true);
            KINOMTL_EXPECT(snapshot<std::uint16_t>(hand_frozen_video) ==
                                   snapshot<std::uint16_t>(frozen_video) &&
                               snapshot<std::uint16_t>(frozen_audio) == audio_after_1 &&
                               snapshot<std::uint16_t>(hand_frozen_audio) == audio_after_1,
                           "frozen audio: the steps written out with the audio at sigma 0, the "
                           "audio latent as it began");
            const std::uint64_t blocks = kernels::noise_blocks(video_tokens * kSizes.latent);
            KINOMTL_EXPECT(
                frozen_initial.draws() == 1 && frozen_initial.philox_blocks() == blocks &&
                    frozen_stage.draws() == 2 && frozen_stage.philox_blocks() == 2 * blocks,
                "frozen audio: the streams drew the video's noise alone");
            Buffer stepped_video = zeros(gpu, video_tokens, "stepped-audio video");
            Buffer stepped_audio = upload(gpu, audio_after_1, "stepped audio");
            const DenoiseStreams stepped{rows(stepped_video, video_tokens),
                                         rows(stepped_audio, kAudioTokens),
                                         in.video_positions,
                                         in.audio_positions,
                                         streams.video_context,
                                         streams.audio_context};
            NoiseStream stepped_initial(normal, kSeed);
            NoiseStream stepped_stage(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
            denoiser.stage(stepped, kFrozen, Sampler::ancestral, stepped_initial, &stepped_stage);
            KINOMTL_EXPECT(
                snapshot<std::uint16_t>(stepped_video) != snapshot<std::uint16_t>(frozen_video),
                "frozen audio changes the video from audio denoised beside it");
        }

        // Frozen video, the mirror: a stage gives the bits of its steps written out with the video
        // read at sigma 0 and never noised, drawn for or updated; the video latent ends as it
        // began, bit for bit, the streams draw the audio's noise alone, and the audio ends
        // elsewhere than beside video that is denoised with it.
        {
            constexpr float kFrozen[] = {0.9f, 0.5f, 0.2f};
            Buffer frozen_video = upload(gpu, video_after_1, "frozen video");
            Buffer frozen_audio = zeros(gpu, kAudioTokens, "frozen-video audio");
            DenoiseStreams frozen{rows(frozen_video, video_tokens),
                                  rows(frozen_audio, kAudioTokens),
                                  in.video_positions,
                                  in.audio_positions,
                                  streams.video_context,
                                  streams.audio_context};
            frozen.video_frozen = true;
            NoiseStream frozen_initial(normal, kSeed);
            NoiseStream frozen_stage(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
            denoiser.stage(frozen, kFrozen, Sampler::ancestral, frozen_initial, &frozen_stage);
            Buffer hand_frozen_video = upload(gpu, video_after_1, "hand frozen video");
            Buffer hand_frozen_audio = zeros(gpu, kAudioTokens, "hand frozen-video audio");
            NoiseStream hand_frozen_initial(normal, kSeed);
            NoiseStream hand_frozen_stage(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
            by_hand(gpu, transformer, sampler, in, hand_frozen_video, hand_frozen_audio, kFrozen,
                    Sampler::ancestral, hand_frozen_initial, &hand_frozen_stage, nullptr, {}, {},
                    video_tokens, {}, false, true);
            KINOMTL_EXPECT(snapshot<std::uint16_t>(hand_frozen_audio) ==
                                   snapshot<std::uint16_t>(frozen_audio) &&
                               snapshot<std::uint16_t>(frozen_video) == video_after_1 &&
                               snapshot<std::uint16_t>(hand_frozen_video) == video_after_1,
                           "frozen video: the steps written out with the video at sigma 0, the "
                           "video latent as it began");
            const std::uint64_t blocks = kernels::noise_blocks(kAudioTokens * kSizes.latent);
            KINOMTL_EXPECT(
                frozen_initial.draws() == 1 && frozen_initial.philox_blocks() == blocks &&
                    frozen_stage.draws() == 2 && frozen_stage.philox_blocks() == 2 * blocks,
                "frozen video: the streams drew the audio's noise alone");
            Buffer stepped_video = upload(gpu, video_after_1, "stepped video");
            Buffer stepped_audio = zeros(gpu, kAudioTokens, "stepped-video audio");
            const DenoiseStreams stepped{rows(stepped_video, video_tokens),
                                         rows(stepped_audio, kAudioTokens),
                                         in.video_positions,
                                         in.audio_positions,
                                         streams.video_context,
                                         streams.audio_context};
            NoiseStream stepped_initial(normal, kSeed);
            NoiseStream stepped_stage(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
            denoiser.stage(stepped, kFrozen, Sampler::ancestral, stepped_initial, &stepped_stage);
            KINOMTL_EXPECT(
                snapshot<std::uint16_t>(stepped_audio) != snapshot<std::uint16_t>(frozen_audio),
                "frozen video changes the audio from video denoised beside it");
            // Both streams frozen leave nothing to denoise.
            DenoiseStreams both = frozen;
            both.audio_frozen = true;
            test::expect_refused([&] { denoiser.begin_stage(both); }, "both streams frozen");
            // A frozen video takes no conditions or marked tokens, which would change its tokens:
            // conditions of every token at strength 1, its mask on the CPU and the GPU.
            const std::vector<float> held_mask(static_cast<std::size_t>(video_tokens), 0.0f);
            const Buffer held_mask_buffer = upload(gpu, held_mask, "frozen-video mask");
            const Buffer held_clean = upload(gpu, video_after_1, "frozen-video clean latent");
            const kernels::Conditioned held{
                runtime::view(held_mask_buffer, DType::f32, {video_tokens}),
                rows(held_clean, video_tokens)};
            DenoiseStreams with_conditions = frozen;
            with_conditions.video_conditioned = &held;
            with_conditions.video_mask = held_mask;
            test::expect_refused([&] { denoiser.begin_stage(with_conditions); },
                                 "a frozen video with conditions",
                                 "takes no conditions or marked tokens");
            const ltx2::TokenRange marked[] = {{.first = 0, .count = 4}};
            DenoiseStreams with_marks = frozen;
            with_marks.video_keyframes = marked;
            test::expect_refused([&] { denoiser.begin_stage(with_marks); },
                                 "a frozen video with marked tokens",
                                 "takes no conditions or marked tokens");
        }

        // Without audio: over a transformer made without audio tokens, stage 1 denoises the
        // video alone, as written out, drawing the video's noise only, and ends elsewhere than
        // the video beside audio does.
        {
            Transformer alone(gpu, kernels, weights,
                              TransformerShape{kStreamTokens, 0, kContext, 0, 3});
            ltx2::Denoiser silent(gpu, alone, kStreamTokens, 0, kSizes.latent);
            Buffer alone_video = zeros(gpu, video_tokens, "video alone");
            const DenoiseStreams video_only{
                rows(alone_video, video_tokens), {}, in.video_positions, {},
                streams.video_context,           {}};
            NoiseStream alone_initial(normal, kSeed);
            NoiseStream alone_stage1(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
            silent.stage(video_only, ltx2::kStage1Sigmas, Sampler::ancestral, alone_initial,
                         &alone_stage1);
            Buffer hand_alone = zeros(gpu, video_tokens, "hand video alone");
            NoiseStream hand_alone_initial(normal, kSeed);
            NoiseStream hand_alone_stage1(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
            by_hand(gpu, alone, sampler, in, hand_alone, Buffer(), ltx2::kStage1Sigmas,
                    Sampler::ancestral, hand_alone_initial, &hand_alone_stage1);
            const std::vector<std::uint16_t> alone_after_1 = snapshot<std::uint16_t>(alone_video);
            KINOMTL_EXPECT(snapshot<std::uint16_t>(hand_alone) == alone_after_1,
                           "stage 1 without audio gives the bits of its steps written out");
            const std::uint64_t blocks = kernels::noise_blocks(video_tokens * kSizes.latent);
            KINOMTL_EXPECT(alone_initial.draws() == 1 && alone_initial.philox_blocks() == blocks &&
                               alone_stage1.draws() == 7 &&
                               alone_stage1.philox_blocks() == 7 * blocks,
                           "without audio, the run's stream drew the video once and stage 1's "
                           "stream the video at each of its seven renoising steps");
            KINOMTL_EXPECT(alone_after_1 != video_after_1,
                           "the video alone ends elsewhere than beside audio");
            test::expect_refused(
                [&] {
                    const ltx2::Denoiser both(gpu, alone, kStreamTokens, kAudioTokens,
                                              kSizes.latent);
                },
                "audio tokens over a transformer without audio",
                "audio tokens exactly when its transformer runs audio");
            test::expect_refused([&] { silent.begin_stage(streams); },
                                 "audio streams over a transformer without audio",
                                 "so the streams have no audio");
        }

        // Without video: over a transformer made without video tokens, as text to audio runs it,
        // stage 1 denoises the audio alone, as written out, its noise the run's stream's first
        // draw and its renoising stage 1's stream's, and ends elsewhere than the audio beside video
        // does.
        {
            Transformer sound(gpu, kernels, weights,
                              TransformerShape{0, kAudioTokens, 0, kContext});
            ltx2::Denoiser voiced(gpu, sound, 0, kAudioTokens, kSizes.latent);
            Buffer sound_audio = zeros(gpu, kAudioTokens, "audio alone");
            const DenoiseStreams audio_only{{}, rows(sound_audio, kAudioTokens),
                                            {}, in.audio_positions,
                                            {}, streams.audio_context};
            NoiseStream sound_initial(normal, kSeed);
            NoiseStream sound_stage1(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
            voiced.stage(audio_only, ltx2::kStage1Sigmas, Sampler::ancestral, sound_initial,
                         &sound_stage1);
            Buffer hand_sound = zeros(gpu, kAudioTokens, "hand audio alone");
            NoiseStream hand_sound_initial(normal, kSeed);
            NoiseStream hand_sound_stage1(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
            by_hand(gpu, sound, sampler, in, Buffer(), hand_sound, ltx2::kStage1Sigmas,
                    Sampler::ancestral, hand_sound_initial, &hand_sound_stage1);
            const std::vector<std::uint16_t> sound_after_1 = snapshot<std::uint16_t>(sound_audio);
            KINOMTL_EXPECT(snapshot<std::uint16_t>(hand_sound) == sound_after_1,
                           "stage 1 without video gives the bits of its steps written out, its "
                           "audio noise the stream's first draw");
            const std::uint64_t blocks = kernels::noise_blocks(kAudioTokens * kSizes.latent);
            KINOMTL_EXPECT(sound_initial.draws() == 1 && sound_initial.philox_blocks() == blocks &&
                               sound_stage1.draws() == 7 &&
                               sound_stage1.philox_blocks() == 7 * blocks,
                           "without video, the run's stream drew the audio once and stage 1's "
                           "stream the audio at each of its seven renoising steps");
            KINOMTL_EXPECT(sound_after_1 != audio_after_1,
                           "the audio alone ends elsewhere than beside video");
            test::expect_refused(
                [&] {
                    const ltx2::Denoiser both(gpu, sound, kStreamTokens, kAudioTokens,
                                              kSizes.latent);
                },
                "video tokens over a transformer without video",
                "video tokens exactly when its transformer runs video");
            test::expect_refused([&] { voiced.begin_stage(streams); },
                                 "video streams over a transformer without video",
                                 "so the streams have no video");
            test::expect_refused(
                [&] {
                    NoiseStream again(normal, kSeed);
                    const std::optional<double> tau = 1.0;
                    ltx2::StageSparseAttention sparse;
                    sparse.taus.assign(8, tau);
                    voiced.stage(audio_only, ltx2::kStage1Sigmas, Sampler::euler, again, nullptr,
                                 nullptr, {}, sparse);
                },
                "sparse attention over a transformer without video",
                "sparse attention is the video's");
        }

        // A negative infinity in a latent fails, found on the GPU, naming the stream and where.
        video.bytes().store<std::uint16_t>(3 * kSizes.latent + 5, 0xFC00);
        const kernels::ValueKernels values(gpu);
        const kernels::FiniteCheck check(gpu, values);
        {
            runtime::CommandBuffer commands = gpu.begin("scan the video latent");
            check.encode(commands, rows(video, video_tokens));
            gpu.wait(gpu.commit(commands));
        }
        bool named = false;
        try {
            ltx2::require_finite_latent(check, 0, rows(video, video_tokens), "the video latent");
        } catch (const Error& error) {
            named = std::string(error.what())
                        .find(
                            "the video latent is not finite at token 3, "
                            "channel 5") != std::string::npos;
        }
        KINOMTL_EXPECT(named, "an infinite latent value is named by stream, token and channel");

        // A conditioned stage: an anchor at strength 1 on latent frame 0's four tokens, then a
        // keyframe at strength 0.75 at frame 8, its four tokens appended.
        const ltx2::StageCondition conditions[] = {{0, 1.0, true}, {8, 0.75, false}};
        const ltx2::ConditionedVideo stream = ltx2::condition_video(kVideo, 24.0, conditions);
        KINOMTL_EXPECT(stream.tokens == kStreamTokens, "an appended frame's tokens");
        const std::vector<_Float16> clean_values = test::normal_f16(
            static_cast<std::size_t>(kStreamTokens * kSizes.latent), 0.0f, 1.0f, 11);
        const Buffer clean = upload(gpu, clean_values, "clean latent");
        const Buffer mask = upload(gpu, stream.mask, "mask");
        const kernels::Conditioned conditioned{runtime::view(mask, DType::f32, {kStreamTokens}),
                                               rows(clean, kStreamTokens)};
        Buffer conditioned_video = zeros(gpu, kStreamTokens, "conditioned video");
        Buffer conditioned_audio = zeros(gpu, kAudioTokens, "conditioned audio");
        const DenoiseStreams conditioned_streams{
            rows(conditioned_video, kStreamTokens),
            rows(conditioned_audio, kAudioTokens),
            stream.positions,
            in.audio_positions,
            runtime::view(in.video_context, DType::f16, {kContext, kSizes.video}),
            runtime::view(in.audio_context, DType::f16, {kContext, kSizes.audio}),
            &conditioned,
            stream.mask};
        NoiseStream conditioned_initial(normal, kSeed);
        NoiseStream conditioned_stage(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
        denoiser.stage(conditioned_streams, ltx2::kStage1Sigmas, Sampler::ancestral,
                       conditioned_initial, &conditioned_stage);
        Buffer hand_conditioned = zeros(gpu, kStreamTokens, "hand conditioned video");
        Buffer hand_conditioned_audio = zeros(gpu, kAudioTokens, "hand conditioned audio");
        NoiseStream hand_conditioned_initial(normal, kSeed);
        NoiseStream hand_conditioned_stage(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
        by_hand(gpu, transformer, sampler, in, hand_conditioned, hand_conditioned_audio,
                ltx2::kStage1Sigmas, Sampler::ancestral, hand_conditioned_initial,
                &hand_conditioned_stage, &conditioned, stream.mask, stream.positions,
                kStreamTokens);
        KINOMTL_EXPECT(snapshot<std::uint16_t>(hand_conditioned) ==
                               snapshot<std::uint16_t>(conditioned_video) &&
                           snapshot<std::uint16_t>(hand_conditioned_audio) ==
                               snapshot<std::uint16_t>(conditioned_audio),
                       "a conditioned stage gives the bits of its steps written out");
        test::expect_refused(
            [&] { denoiser.step(streams, Sampler::euler, 0.725f, 0.421875f, nullptr); },
            "a step with another stage's streams", "must be the ones its stage began with");
        KINOMTL_EXPECT(conditioned_initial.philox_blocks() ==
                           kernels::noise_blocks(kStreamTokens * kSizes.latent) + audio_blocks,
                       "the stage's draw covers the appended tokens");
        const auto final_bits = conditioned_video.bytes().values<std::uint16_t>();
        const auto clean_bits = clean.bytes().values<std::uint16_t>();
        KINOMTL_EXPECT(std::equal(final_bits.begin(), final_bits.begin() + 4 * kSizes.latent,
                                  clean_bits.begin()),
                       "the anchor's tokens at strength 1 end exactly clean");
        KINOMTL_EXPECT(!std::equal(final_bits.begin() + 12 * kSizes.latent,
                                   final_bits.begin() + 16 * kSizes.latent,
                                   clean_bits.begin() + 12 * kSizes.latent),
                       "the keyframe's tokens at strength 0.75 are denoised, not held");

        // A generated keyframe slot at pixel frame 8, its four tokens after the latent's, the
        // keyframe marker on latent frame 0's tokens and on the slot's.
        const std::vector<std::int64_t> slot_frames = ltx2::generated_keyframe_frames(17, 1);
        const ltx2::ConditionedVideo slotted = ltx2::condition_video(kVideo, 24.0, {}, slot_frames);
        KINOMTL_EXPECT(slotted.tokens == kStreamTokens && slotted.keyframes.size() == 2,
                       "a slot's tokens after the latent's, two marked runs");
        const auto slot_stage = [&](Buffer& video_out, Buffer& audio_out,
                                    std::span<const ltx2::TokenRange> keyframes) {
            const DenoiseStreams slot_streams{
                rows(video_out, kStreamTokens),
                rows(audio_out, kAudioTokens),
                slotted.positions,
                in.audio_positions,
                runtime::view(in.video_context, DType::f16, {kContext, kSizes.video}),
                runtime::view(in.audio_context, DType::f16, {kContext, kSizes.audio}),
                nullptr,
                {},
                keyframes};
            NoiseStream slot_initial(normal, kSeed);
            NoiseStream slot_stage1(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
            denoiser.stage(slot_streams, ltx2::kStage1Sigmas, Sampler::ancestral, slot_initial,
                           &slot_stage1);
        };
        Buffer slot_video = zeros(gpu, kStreamTokens, "slot video");
        Buffer slot_audio = zeros(gpu, kAudioTokens, "slot audio");
        slot_stage(slot_video, slot_audio, slotted.keyframes);
        Buffer hand_slot_video = zeros(gpu, kStreamTokens, "hand slot video");
        Buffer hand_slot_audio = zeros(gpu, kAudioTokens, "hand slot audio");
        NoiseStream hand_slot_initial(normal, kSeed);
        NoiseStream hand_slot_stage(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
        by_hand(gpu, transformer, sampler, in, hand_slot_video, hand_slot_audio,
                ltx2::kStage1Sigmas, Sampler::ancestral, hand_slot_initial, &hand_slot_stage,
                nullptr, {}, slotted.positions, kStreamTokens, slotted.keyframes);
        KINOMTL_EXPECT(
            snapshot<std::uint16_t>(hand_slot_video) == snapshot<std::uint16_t>(slot_video) &&
                snapshot<std::uint16_t>(hand_slot_audio) == snapshot<std::uint16_t>(slot_audio),
            "a stage with a slot gives the bits of its steps written out, marked");
        Buffer unmarked_video = zeros(gpu, kStreamTokens, "unmarked video");
        Buffer unmarked_audio = zeros(gpu, kAudioTokens, "unmarked audio");
        slot_stage(unmarked_video, unmarked_audio, {});
        KINOMTL_EXPECT(
            snapshot<std::uint16_t>(unmarked_video) != snapshot<std::uint16_t>(slot_video),
            "the keyframe marker changes the stage");

        // A sparse stage: the routing order of the streams' grid once, before its first step,
        // then sparse video self-attention on each step its schedule gives a tau, on every block
        // but its dense layers, one selection a sparse block; the other steps dense. The grid is
        // one key block, so the selection is what tells the steps apart. A schedule of another
        // length is refused before the stage draws.
        {
            Transformer routed(gpu, kernels, weights,
                               TransformerShape{kStreamTokens, kAudioTokens, kContext, kContext, 3},
                               ltx2::TransformerOptions{.sparse_attention = true});
            ltx2::Denoiser sparse_denoiser(gpu, routed, kStreamTokens, kAudioTokens, kSizes.latent);
            Buffer sparse_video = zeros(gpu, video_tokens, "sparse video");
            Buffer sparse_audio = zeros(gpu, kAudioTokens, "sparse audio");
            DenoiseStreams sparse_streams{rows(sparse_video, video_tokens),
                                          rows(sparse_audio, kAudioTokens),
                                          in.video_positions,
                                          in.audio_positions,
                                          streams.video_context,
                                          streams.audio_context};
            sparse_streams.video_grid = kVideo;
            ltx2::StageSparseAttention schedule;
            schedule.taus = {std::nullopt, 1.0,          std::nullopt, 1.25,
                             std::nullopt, std::nullopt, std::nullopt, 1.5};
            schedule.dense_layers = {1};
            std::vector<std::vector<std::string>> pipelines;
            NoiseStream sparse_initial(normal, kSeed);
            NoiseStream sparse_stage(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
            gpu.set_dispatch_timing(true);
            sparse_denoiser.stage(
                sparse_streams, ltx2::kStage1Sigmas, Sampler::ancestral, sparse_initial,
                &sparse_stage, nullptr,
                [&](std::size_t, std::size_t, const ltx2::StepTiming&) {
                    std::vector<std::string> names;
                    for (const runtime::DispatchTiming& dispatch : gpu.take_dispatch_timings()) {
                        names.push_back(dispatch.pipeline);
                    }
                    pipelines.push_back(std::move(names));
                },
                schedule);
            gpu.set_dispatch_timing(false);
            std::string seen;
            for (const std::vector<std::string>& step : pipelines) {
                const auto count = [&](std::string_view name) {
                    return std::ranges::count_if(step, [&](const std::string& pipeline) {
                        return pipeline.starts_with(name);
                    });
                };
                seen += std::format("[order {} select {}]", count("morton_order"),
                                    count("sparse_attention_select"));
            }
            KINOMTL_EXPECT(seen ==
                               "[order 1 select 0][order 0 select 1][order 0 select 0]"
                               "[order 0 select 1][order 0 select 0][order 0 select 0]"
                               "[order 0 select 0][order 0 select 1]",
                           "the order once, then a selection on each step with a tau, block 0's "
                           "alone: " +
                               seen);
            ltx2::StageSparseAttention short_schedule;
            short_schedule.taus = {1.0, 1.0, 1.0};
            NoiseStream short_initial(normal, kSeed);
            bool refused = false;
            try {
                sparse_denoiser.stage(sparse_streams, ltx2::kStage1Sigmas, Sampler::ancestral,
                                      short_initial, nullptr, nullptr, {}, short_schedule);
            } catch (const Error& error) {
                refused = std::string(error.what())
                              .find(
                                  "a sparse stage gives one tau or none a step, 8 of them, "
                                  "not 3") != std::string::npos;
            }
            KINOMTL_EXPECT(refused && short_initial.draws() == 0,
                           "a schedule of another length is refused before the stage draws");
        }
    });
}
