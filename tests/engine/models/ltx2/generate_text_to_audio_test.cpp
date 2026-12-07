// Text to audio (generate.hpp, generate_video off) on small LTX-2.5 and LTX-2.3 checkpoints and a
// text station of random values. A run is one audio-only stage on stage 1's distilled schedule:
// eight steps, no stage 2, no video tokens, with the generation's sampler, LTX-2.5's ancestral and
// LTX-2.3's deterministic. Its latents, the final ones, labeled stage 1 and final, hold the audio
// latent alone, and are the bits of the same stage composed by hand: weights without the video
// branch, a transformer and a denoiser of the audio alone over the station's audio context, the
// run's stream at the seed drawing the audio as its first and only draw, and stage 1's stream at
// the seed plus 10000 its renoise at each of seven steps. The run binds the audio's own weights
// alone. Streamed through every forward, it gives the same bits. A decode restart of its latents
// reads the audio alone and writes them again bit for bit; one of latents without the audio is
// refused, as is a run with video of its audio-only latents. An adapter fuses into the audio's own
// tensors alone: the run gives the bits of a checkpoint with its audio target fused on the CPU,
// and its video target, which no checked weight could take, is left unfused, where a run with
// video fusing it is refused. An automatic duration for it predicts from the audio stream alone.
// Everything of the video and of stage 2 is refused with it, as is an M4A for a run with video.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "engine/kernels/noise.hpp"
#include "engine/kernels/product.hpp"
#include "engine/models/ltx2/denoise.hpp"
#include "engine/models/ltx2/duration_head.hpp"
#include "engine/models/ltx2/latents.hpp"
#include "engine/models/ltx2/stations.hpp"
#include "engine/models/ltx2/transformer.hpp"
#include "engine/models/ltx2/transformer_weights.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/generate.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/sampling.hpp"
#include "tests/engine/models/ltx2/duration_head_fixture.hpp"
#include "tests/engine/models/ltx2/ltx_checkpoint.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;
using runtime::DType;

constexpr test::LtxSizes kSizes{256, 2, 1024, 128, 2, 512, 128, 256, 2};
constexpr std::int64_t kContext = 9;
constexpr std::int64_t kFrames = 9;
constexpr std::uint64_t kSeed = 3;

runtime::TensorView rows(std::vector<_Float16>& values, std::int64_t width) {
    const std::int64_t shape[] = {kContext, width};
    return runtime::TensorView::dense(runtime::DType::f16, shape, 0,
                                      runtime::HostBytes(std::as_bytes(std::span(values))));
}

// The audio latent of a station, token-major [T, 128], as F16 bits.
std::vector<std::uint16_t> station_audio(const fs::path& path) {
    const runtime::SafetensorsFile file(path);
    const runtime::TensorInfo& info = file.tensor("audio_latent");
    const std::int64_t frames = info.shape[2];
    const runtime::HostBytes bytes(file.bytes(info));
    std::vector<std::uint16_t> out(static_cast<std::size_t>(frames * 128));
    // [1, 8, T, 16] into [T, 8 * 16].
    for (std::int64_t c = 0; c < 8; ++c) {
        for (std::int64_t t = 0; t < frames; ++t) {
            for (std::int64_t m = 0; m < 16; ++m) {
                out[static_cast<std::size_t>((t * 8 + c) * 16 + m)] =
                    bytes.load<std::uint16_t>(static_cast<std::size_t>((c * frames + t) * 16 + m));
            }
        }
    }
    return out;
}

std::string metadata(const fs::path& path, const std::string& key) {
    const runtime::SafetensorsFile file(path);
    const auto found = file.metadata().find(key);
    return found == file.metadata().end() ? std::string("absent") : found->second;
}

// The stage composed by hand: weights without the video branch, a transformer and denoiser of the
// audio alone over the station's audio context, the run's stream and stage 1's.
std::vector<std::uint16_t> by_hand(const fs::path& checkpoint, const fs::path& station,
                                   std::int64_t audio_tokens) {
    runtime::Gpu gpu;
    const kernels::ProductKernels kernels(gpu);
    const runtime::SafetensorsFile file(checkpoint);
    const ltx2::TransformerConfig config = ltx2::TransformerConfig::ltx(file);
    const ltx2::TransformerWeights weights(gpu, kernels, file, config, nullptr,
                                           ltx2::BlockBind::now, {}, ltx2::AudioWeights::bind,
                                           ltx2::VideoWeights::skip);
    const ltx2::TextConditioning text = ltx2::read_text_conditioning(
        gpu, runtime::SafetensorsFile(station), kSizes.video, kSizes.audio);
    ltx2::Transformer transformer(gpu, kernels, weights,
                                  ltx2::TransformerShape{0, audio_tokens, 0, text.rows});
    ltx2::Denoiser denoiser(gpu, transformer, 0, audio_tokens, kSizes.latent);
    runtime::Buffer audio =
        gpu.new_buffer(static_cast<std::size_t>(audio_tokens * 128) * 2, runtime::Storage::shared,
                       runtime::Residency::activations, "hand audio latent");
    std::ranges::fill(audio.bytes().write(), std::byte{0});
    const std::vector<float> positions = ltx2::audio_positions(audio_tokens);
    const ltx2::DenoiseStreams streams{
        {}, runtime::view(audio, DType::f16, {audio_tokens, 128}),           {}, positions,
        {}, runtime::view(text.audio, DType::f16, {text.rows, kSizes.audio})};
    const kernels::TorchMpsNormal normal(gpu);
    kernels::NoiseStream initial(normal, kSeed);
    kernels::NoiseStream stage1(normal, kSeed + ltx2::kAncestralSeedOffsets[0]);
    denoiser.stage(streams, ltx2::kStage1Sigmas, Sampler::ancestral, initial, &stage1);
    const auto values = audio.bytes().values<std::uint16_t>();
    return {values.begin(), values.begin() + audio_tokens * 128};
}

void check_runs(const fs::path& directory, const fs::path& checkpoint, const fs::path& ltx23,
                const fs::path& station) {
    ltx2::GenerateRequest request;
    request.transformer = checkpoint;
    request.text_conditioning = station;
    request.generate_video = false;
    request.stages = 1;
    request.frames = kFrames;
    request.seed = kSeed;
    request.final_latents = directory / "t2a.safetensors";
    const ltx2::GenerateReport report = ltx2::run_generate(request);
    const std::int64_t audio_tokens = ltx2::audio_latent_frames(kFrames, 24.0);
    KINOMTL_EXPECT(report.stage1_steps.size() == 8 && report.stage2_steps.empty() &&
                       report.stage1_video_tokens == 0 && report.audio_tokens == audio_tokens &&
                       report.stage1_sampler == "ancestral",
                   "a text-to-audio run is eight ancestral steps of the audio alone, no stage 2");
    const runtime::SafetensorsFile latents(request.final_latents);
    KINOMTL_EXPECT(latents.find("video_latent") == nullptr &&
                       latents.tensor("audio_latent").shape ==
                           std::vector<std::int64_t>({1, 8, audio_tokens, 16}) &&
                       metadata(request.final_latents, "stage") == "1" &&
                       metadata(request.final_latents, "final") == "true",
                   "its latents, stage 1's and final, hold the audio latent alone");
    const std::int64_t elements = audio_tokens * 128;
    KINOMTL_EXPECT(
        metadata(request.final_latents, "initial_noise_draws") == "1" &&
            metadata(request.final_latents, "initial_noise_elements") == std::to_string(elements),
        "the run's stream drew the audio alone, its first and only draw");
    KINOMTL_EXPECT(report.stage_noise[0] && report.stage_noise[0]->draws == 7 &&
                       report.stage_noise[0]->elements == 7 * elements &&
                       report.stage_noise[0]->seed == kSeed + ltx2::kAncestralSeedOffsets[0],
                   "stage 1's stream, the seed plus 10000, drew the audio at each of seven steps");
    KINOMTL_EXPECT(
        station_audio(request.final_latents) == by_hand(checkpoint, station, audio_tokens),
        "the run's audio latent is the bits of the stage composed by hand");
    {
        runtime::Gpu gpu;
        const kernels::ProductKernels kernels(gpu);
        const runtime::SafetensorsFile file(checkpoint);
        const ltx2::TransformerWeights own(gpu, kernels, file, ltx2::TransformerConfig::ltx(file),
                                           nullptr, ltx2::BlockBind::now, {},
                                           ltx2::AudioWeights::bind, ltx2::VideoWeights::skip);
        KINOMTL_EXPECT(
            report.weight_bytes == own.bytes(),
            "the run binds the audio's own weights alone: " + std::to_string(report.weight_bytes) +
                " bytes, not " + std::to_string(own.bytes()));
    }

    ltx2::GenerateRequest streamed = request;
    streamed.stream_transformer = true;
    streamed.final_latents = directory / "t2a_streamed.safetensors";
    const ltx2::GenerateReport streamed_report = ltx2::run_generate(streamed);
    KINOMTL_EXPECT(streamed_report.stream_transformer && station_audio(streamed.final_latents) ==
                                                             station_audio(request.final_latents),
                   "streamed through every forward, the audio alone gives the same bits");

    ltx2::GenerateRequest older = request;
    older.transformer = ltx23;
    older.final_latents = directory / "t2a_ltx23.safetensors";
    const ltx2::GenerateReport older_report = ltx2::run_generate(older);
    KINOMTL_EXPECT(older_report.stage1_sampler == "deterministic" && !older_report.stage_noise[0] &&
                       older_report.stage1_steps.size() == 8,
                   "LTX-2.3's text to audio samples deterministically, with no renoise stream");

    // A decode restart reads the audio alone and writes it again; no M4A here, as the checkpoint
    // has no audio VAE.
    ltx2::GenerateRequest decode;
    decode.transformer = checkpoint;
    decode.generate_video = false;
    decode.stages = 1;
    decode.frames = kFrames;
    decode.restart = ltx2::GenerateRequest::Restart::decode;
    decode.restart_latents = request.final_latents;
    decode.final_latents = directory / "t2a_again.safetensors";
    const ltx2::GenerateReport decoded = ltx2::run_generate(decode);
    KINOMTL_EXPECT(decoded.stage1_steps.empty() && decoded.initial_noise &&
                       decoded.initial_noise->draws == 1 &&
                       station_audio(decode.final_latents) == station_audio(request.final_latents),
                   "a decode restart reads the audio alone and writes its latents again");
    ltx2::GenerateRequest silent_station = decode;
    {
        runtime::Gpu gpu;
        runtime::Buffer video =
            gpu.new_buffer(static_cast<std::size_t>(8 * 128) * 2, runtime::Storage::shared,
                           runtime::Residency::activations, "video latent");
        std::ranges::fill(video.bytes().write(), std::byte{0});
        ltx2::write_latent_station(directory / "video_only.safetensors", nullptr,
                                   runtime::view(video, DType::f16, {8, 128}), {2, 2, 2}, nullptr,
                                   {});
    }
    silent_station.restart_latents = directory / "video_only.safetensors";
    silent_station.final_latents = directory / "t2a_silent.safetensors";
    test::expect_refused([&] { ltx2::run_generate(silent_station); },
                         "a text-to-audio decode of latents without audio", "no audio_latent");
    ltx2::GenerateRequest pictured = decode;
    pictured.generate_video = true;
    pictured.width = pictured.height = 64;
    pictured.final_latents = directory / "t2a_pictured.safetensors";
    test::expect_refused([&] { ltx2::run_generate(pictured); },
                         "a run with video decoding audio-only latents", "no video_latent");
}

// An adapter on block 0's audio self-attention query and on its video one. The audio target's
// factors are dyadic, B A = 2 / (16 * 32) at alpha over rank 1, so at strength 0.5 its weight
// gains exactly 1/512 in F32 before the bind's one cast to F16, as the CPU-fused checkpoint's F32
// weight does. The video target's A is infinite, which the fused-weight check refuses wherever it
// is fused. `base` is the run of check_runs, without the adapter.
void check_adapter(const fs::path& directory, const fs::path& checkpoint,
                   const test::Checkpoint& fixture, const fs::path& station, const fs::path& base) {
    const std::string audio_target = "transformer_blocks.0.audio_attn1.to_q";
    const std::string video_target = "transformer_blocks.0.attn1.to_q";
    const fs::path adapter = directory / "adapter.safetensors";
    test::write_checkpoint(
        adapter,
        {{audio_target + ".lora_A.weight", DType::f32, {2, kSizes.audio}},
         {audio_target + ".lora_B.weight", DType::bf16, {kSizes.audio, 2}},
         {video_target + ".lora_A.weight", DType::f32, {2, kSizes.video}},
         {video_target + ".lora_B.weight", DType::bf16, {kSizes.video, 2}}},
        2033,
        {{audio_target + ".lora_A.weight", 1.0f / 32},
         {audio_target + ".lora_B.weight", 1.0f / 16},
         {video_target + ".lora_A.weight", std::numeric_limits<float>::infinity()},
         {video_target + ".lora_B.weight", 1.0f / 16}},
        {{"model_version", "LTX-2.5"},
         {"lora_adapter_metadata", R"({"peft_type":"LORA","r":2,"lora_alpha":2})"}});
    ltx2::GenerateRequest request;
    request.transformer = checkpoint;
    request.text_conditioning = station;
    request.generate_video = false;
    request.stages = 1;
    request.frames = kFrames;
    request.seed = kSeed;
    request.adapters = {{.path = adapter, .strength = 0.5}};
    request.final_latents = directory / "t2a_adapted.safetensors";
    const ltx2::GenerateReport report = ltx2::run_generate(request);

    const fs::path fused = directory / "ltx25_fused.safetensors";
    {
        const runtime::SafetensorsFile file(checkpoint);
        const std::string name = test::kLtxPrefix + audio_target + ".weight";
        std::vector<float> values;
        for (const double original : fixture.values.at(name)) {
            values.push_back(static_cast<float>(original + 1.0 / 512));
        }
        std::vector<runtime::TensorData> data;
        for (const runtime::TensorInfo& tensor : file.tensors()) {
            data.push_back(tensor.name == name
                               ? runtime::TensorData{tensor.name, DType::f32, tensor.shape,
                                                     std::as_bytes(std::span(values))}
                               : runtime::TensorData{tensor.name, tensor.dtype, tensor.shape,
                                                     file.bytes(tensor)});
        }
        runtime::write_safetensors(fused, nullptr, data);
    }
    ltx2::GenerateRequest prefused = request;
    prefused.transformer = fused;
    prefused.adapters.clear();
    prefused.final_latents = directory / "t2a_prefused.safetensors";
    ltx2::run_generate(prefused);
    const std::vector<std::uint16_t> adapted = station_audio(request.final_latents);
    KINOMTL_EXPECT(report.adapters.size() == 1 && adapted != station_audio(base) &&
                       adapted == station_audio(prefused.final_latents),
                   "an adapter fuses into the audio's own tensor, the bits of the CPU-fused "
                   "checkpoint, and leaves its video target unfused");
    // A run with video fuses that video target, and the check refuses it.
    ltx2::GenerateRequest pictured = request;
    pictured.generate_video = true;
    pictured.width = pictured.height = 64;
    pictured.final_latents = directory / "t2a_adapted_pictured.safetensors";
    test::expect_refused([&] { ltx2::run_generate(pictured); },
                         "a run with video fusing the infinite video target", "not finite");
}

void check_duration(const fs::path& directory, const fs::path& checkpoint,
                    const fs::path& station) {
    const test::DurationHeadFixture head =
        test::make_duration_head({kSizes.video, kSizes.audio, 32, 4, 24}, 13);
    const std::vector<runtime::TensorData> tensors = test::duration_tensors(head, "duration_head.");
    const fs::path file = directory / "head.safetensors";
    runtime::write_safetensors(file, nullptr, tensors);
    ltx2::SharedConditioning shared;
    ltx2::GenerateRequest request;
    request.transformer = checkpoint;
    request.text_conditioning = station;
    request.generate_video = false;
    request.shared = &shared;
    const ltx2::DurationReport report = ltx2::predict_duration(request, {file, 0.1, 30.0});

    runtime::Gpu gpu;
    const ltx2::TextConditioning text = ltx2::read_text_conditioning(
        gpu, runtime::SafetensorsFile(station), kSizes.video, kSizes.audio);
    const runtime::SafetensorsFile head_file(file);
    const kernels::ProductKernels products(gpu);
    ltx2::DurationHead model(gpu, products, head_file);
    const runtime::TensorView audio =
        runtime::view(text.audio, DType::f16, {text.rows, kSizes.audio});
    const ltx2::DurationPrediction alone = model.predict({}, audio);
    const ltx2::DurationPrediction both =
        model.predict(runtime::view(text.video, DType::f16, {text.rows, kSizes.video}), audio);
    KINOMTL_EXPECT(report.log_seconds == alone.log_seconds && alone.log_seconds != both.log_seconds,
                   "a text-to-audio run's duration is the head's for the audio stream alone");
}

void check_refusals(const fs::path& directory, const fs::path& checkpoint,
                    const fs::path& station) {
    ltx2::GenerateRequest base;
    base.transformer = checkpoint;
    base.text_conditioning = station;
    base.generate_video = false;
    base.stages = 1;
    base.frames = kFrames;
    base.final_latents = directory / "refused.safetensors";
    const auto refused = [&](const std::function<void(ltx2::GenerateRequest&)>& change,
                             const std::string& what, const std::string& saying) {
        ltx2::GenerateRequest request = base;
        change(request);
        test::expect_refused([&] { ltx2::run_generate(request); }, what, saying);
    };
    refused([](auto& r) { r.generate_audio = false; }, "text to audio without audio",
            "without it there is nothing to generate");
    refused([&](auto& r) { r.images = {{directory / "image.png", 0, 1.0, 1.0}}; },
            "text to audio with an image", "conditions no video frame");
    refused([](auto& r) { r.generated_keyframes = 1; }, "text to audio with generated keyframes",
            "conditions no video frame");
    refused([](auto& r) { r.mark_first_frame = true; }, "text to audio with the first-frame marker",
            "conditions no video frame");
    refused([](auto& r) { r.hdr = ltx2::HdrAuthoring::srgb_linear; }, "text to audio in HDR",
            "has no video to make HDR");
    refused([](auto& r) { r.stages = 2; }, "text to audio of two stages", "one audio stage");
    refused([](auto& r) { r.refiner = ltx2::RefinerStage{.transformer = "refiner"}; },
            "text to audio with a refiner", "no stage 2 to run, refine or restart");
    refused([](auto& r) { r.stage2_sigmas = {0.9f, 0.0f}; }, "text to audio with stage 2's sigmas",
            "no stage 2");
    refused([](auto& r) { r.stage2_sampler = Sampler::euler; },
            "text to audio with stage 2's sampler", "no stage 2");
    refused([](auto& r) { r.adain.factor = 0.5; }, "text to audio with AdaIN",
            "has no stage 2, whose upscaled latent AdaIN restyles");
    refused(
        [&](auto& r) {
            r.restart = ltx2::GenerateRequest::Restart::stage2;
            r.restart_latents = directory / "t2a.safetensors";
            r.final_latents = directory / "restarted.safetensors";
        },
        "a stage-2 restart of text to audio", "no stage 2 to run, refine or restart");
    refused([](auto& r) { r.stop_after_stage1 = true; }, "a text-to-audio draft",
            "a draft stops a run with video after stage 1");
    refused([](auto& r) { r.stage1_sparse_attention.taus.assign(8, 1.0); },
            "text to audio with stage 1's sparse attention", "no video self-attention");
    refused([&](auto& r) { r.video = directory / "t2a.mp4"; }, "text to audio with an MP4",
            "writes no video or frames");
    refused([&](auto& r) { r.frames_out = directory / "t2a_frames.safetensors"; },
            "text to audio with frames", "writes no video or frames");
    refused([&](auto& r) { r.vae_frames = directory / "t2a_vae_frames"; },
            "text to audio with PNG frames", "writes no video or frames");
    refused(
        [&](auto& r) {
            r.generate_video = true;
            r.stages = 2;
            r.m4a = directory / "pictured.m4a";
        },
        "an M4A for a run with video", "an M4A is a text-to-audio run's");
}

}  // namespace

int main() {
    return test::run("generate_text_to_audio", [] {
        const test::TemporaryDirectory directory;
        const fs::path checkpoint = directory.path / "ltx25.safetensors";
        const test::Checkpoint fixture =
            test::write_checkpoint(checkpoint, test::ltx_entries(kSizes, false, true), 2031);
        const fs::path ltx23 = directory.path / "ltx23.safetensors";
        test::write_checkpoint(ltx23, test::ltx_entries(kSizes, true, false), 2032);
        const fs::path station = directory.path / "text.safetensors";
        std::vector<_Float16> video =
            test::normal_f16(static_cast<std::size_t>(kContext * kSizes.video), 0.0f, 1.0f, 5);
        std::vector<_Float16> audio =
            test::normal_f16(static_cast<std::size_t>(kContext * kSizes.audio), 0.0f, 1.0f, 6);
        ltx2::write_text_station(station, nullptr, rows(video, kSizes.video),
                                 rows(audio, kSizes.audio), "a kettle comes to the boil",
                                 ltx2::ModelGeneration::ltx25, {});
        check_runs(directory.path, checkpoint, ltx23, station);
        check_adapter(directory.path, checkpoint, fixture, station,
                      directory.path / "t2a.safetensors");
        check_duration(directory.path, checkpoint, station);
        check_refusals(directory.path, checkpoint, station);
    });
}
