// A run whose stage 2 a refiner runs (generate.hpp, refiner.hpp), on small transformers: an
// LTX-2.5-shaped run (keyframe embedding, no feed-forward biases) refined by an LTX-2.3-shaped
// transformer from a Diffusers folder, and by another LTX-2.5-shaped native file.
//
// A refined run equals its draft finished by a stage-2 restart, bit for bit, with the run's own
// text, the refiner's own station and the refiner's prompt encoded with a Gemma 3 and an LTX-2.3
// connectors checkpoint; it binds the refiner though stage 1 left the same profile bound, the
// draft binds stage 1 alone and the restart stage 2 alone, as transformer_binds counts for the
// plan. Its stage is the recipe's: its video latent equals the one composed by
// hand from the same parts (the upscaler, the restyle to the stage-1 latent, the noise drawn on
// from the stage-1 station, one step of the refiner over the video at the run's frame rate, beside
// stage 1's audio held fixed), and its audio latent is stage 1's, bit for bit. Each of the
// request's fields changes the latents, and only it: the refiner against the run's own transformer,
// the restyle at 1 against 0, a stage-2 adapter against none, the refiner's own text against the
// run's; and the audio isolated, the video alone as composed by hand, the audio stage 1's too; a
// run without audio runs isolated. A streamed refiner gives the bound one's bits. A stage-2 restart
// may drop the refiner, which gives the run's own stage 2. The refusals: a refiner whose latents
// are not the run's width, generated keyframes with a refiner that has no keyframe embedding, an
// HDR run, a single-stage run, a connectors checkpoint of another generation than the refiner's,
// and the run's own text of other widths than the refiner reads; a draft and a decode restart with
// a refiner whose files do not exist run, opening nothing of it. Several seeds share the refiner's
// text, reading or encoding it once. A run stopped in each of the refiner's phases leaves nothing
// behind. The refiner's stage builds no pipeline: the run's early batch built them. Image
// conditions, an anchor on frame 0 and an appended frame, condition the refiner's stage as any
// stage 2: the whole run equals its draft and restart, the stage-2 media-conditioning sidecar is
// written, and the anchored frame's final tokens are the image's stage-2 encoding. Stage-2 sparse
// attention runs in the refiner's stage, differs from the dense one, and its pipelines are built
// ahead. A stage-2 restart that changes the refiner takes the new one, giving the whole run with
// it. A refiner of LTX-2.5's shape without the keyframe embedding is LTX-2.5's: its label, its
// sampler, its adapters' generation and its connectors. The run's own distilled stage 2 restyles
// its upscaled latent at the request's AdaIN factor, past 1 too, and with its spread and region
// levels, as the stage composed by hand, and not at 0; a factor outside 0 to 4, an even window,
// auto without a gauge and a restyle for a run of one stage are refused. The gauge alone reads a
// one-token stage-1 latent. Auto picks its factor
// from the gauge's readings, which the channel means give, and runs as that factor runs; the
// guard warns past its level, and its retry runs stage 2 again from the same start, as a run at
// the lower push; in a run of two chunks each step's live event names the chunk and the attempt
// it ran in, as the report does, and an adapter on stage 2's first step alone binds again in
// each chunk and in the retry, as transformer_binds counts. Its audio frozen or isolated,
// the distilled stage 2 is the one composed by hand, its audio stage 1's, its noise the video's
// alone; refined, the audio is denoised with the video, by the refiner's stage too.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

#include "engine/kernels/noise.hpp"
#include "engine/kernels/product.hpp"
#include "engine/kernels/sparse_attention.hpp"
#include "engine/media/png_sequence.hpp"
#include "engine/models/ltx2/conditioning.hpp"
#include "engine/models/ltx2/denoise.hpp"
#include "engine/models/ltx2/latent_adain.hpp"
#include "engine/models/ltx2/latents.hpp"
#include "engine/models/ltx2/spatial_upscaler.hpp"
#include "engine/models/ltx2/stations.hpp"
#include "engine/models/ltx2/transformer.hpp"
#include "engine/models/ltx2/transformer_files.hpp"
#include "engine/models/ltx2/transformer_weights.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/generate.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/sampling.hpp"
#include "tests/engine/models/ltx2/diffusion_vae_fixture.hpp"
#include "tests/engine/models/ltx2/encoder_vae_fixture.hpp"
#include "tests/engine/models/ltx2/ltx_checkpoint.hpp"
#include "tests/engine/models/ltx2/prompt_fixture.hpp"
#include "tests/engine/models/ltx2/transformer_binds.hpp"
#include "tests/engine/models/ltx2/upscaler_checkpoint.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/files.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using ltx2::GenerateRequest;
using ltx2::RefinerStage;
namespace fs = std::filesystem;

// The connectors' widths (text_encoder_fixture.hpp), so that a prompt's context fits.
constexpr test::LtxSizes kSizes{256, 2, 1024, 128, 2, 512, 128, 256, 2};
constexpr std::int64_t kContext = 9;
constexpr std::int64_t kSide = 128, kFrames = 9;

struct Fixture {
    fs::path directory;
    fs::path run;            // LTX-2.5-shaped native transformer
    fs::path refiner;        // LTX-2.3-shaped Diffusers folder
    fs::path other_refiner;  // LTX-2.5-shaped native file, the run's generation
    // LTX-2.5-shaped Diffusers folder without the keyframe embedding, as NVIDIA's for LTX-2.5 is
    fs::path sol25;
    fs::path upscaler, vae;
    fs::path station, refiner_station;
    test::TextModel text23;  // Gemma 3 folder and LTX-2.3 connectors checkpoint
    test::TextModel text25;  // for the wrong-generation refusal
    fs::path adapter;
};

runtime::TensorView rows(std::vector<_Float16>& values, std::int64_t width) {
    const std::int64_t shape[] = {kContext, width};
    return runtime::TensorView::dense(runtime::DType::f16, shape, 0,
                                      runtime::HostBytes(std::as_bytes(std::span(values))));
}

void write_station(const fs::path& path, std::uint64_t seed, ltx2::ModelGeneration generation) {
    std::vector<_Float16> video =
        test::normal_f16(static_cast<std::size_t>(kContext * kSizes.video), 0.0f, 1.0f, seed);
    std::vector<_Float16> audio =
        test::normal_f16(static_cast<std::size_t>(kContext * kSizes.audio), 0.0f, 1.0f, seed + 1);
    ltx2::write_text_station(path, nullptr, rows(video, kSizes.video), rows(audio, kSizes.audio),
                             "a paper boat", generation, {});
}

Fixture make_fixture(const fs::path& directory) {
    Fixture f;
    f.directory = directory;
    f.run = directory / "run25.safetensors";
    test::write_checkpoint(f.run, test::ltx_entries(kSizes, false, true), 2041);
    f.refiner = directory / "refiner23";
    test::write_native_and_diffusers(directory / "refiner23.safetensors", f.refiner, kSizes, true,
                                     false, 2042, 2);
    f.other_refiner = directory / "other25.safetensors";
    test::write_checkpoint(f.other_refiner, test::ltx_entries(kSizes, false, true), 2043);
    f.sol25 = directory / "sol25";
    test::write_native_and_diffusers(directory / "sol25.safetensors", f.sol25, kSizes, false, false,
                                     2046, 2);
    f.upscaler = directory / "upscaler.safetensors";
    f.vae = directory / "vae.safetensors";
    test::upscaler::write_files(f.upscaler, f.vae, test::upscaler::make_model(2027, kSizes.latent));
    f.station = directory / "text.safetensors";
    write_station(f.station, 3, ltx2::ModelGeneration::ltx25);
    f.refiner_station = directory / "refiner_text.safetensors";
    write_station(f.refiner_station, 7, ltx2::ModelGeneration::ltx23);
    fs::create_directories(directory / "text23");
    f.text23 = test::write_text_model(directory / "text23", ltx2::ModelGeneration::ltx23);
    fs::create_directories(directory / "text25");
    f.text25 = test::write_text_model(directory / "text25", ltx2::ModelGeneration::ltx25);
    // An adapter on a block-0 linear of the refiner, dyadic so its fusion is exact.
    f.adapter = directory / "adapter.safetensors";
    test::write_checkpoint(
        f.adapter,
        {{"transformer_blocks.0.attn1.to_q.lora_A.weight", runtime::DType::f32, {2, kSizes.video}},
         {"transformer_blocks.0.attn1.to_q.lora_B.weight",
          runtime::DType::bf16,
          {kSizes.video, 2}}},
        1604,
        {{"transformer_blocks.0.attn1.to_q.lora_A.weight", 1.0f / 32},
         {"transformer_blocks.0.attn1.to_q.lora_B.weight", 1.0f / 16}},
        {{"model_version", "LTX-2.3"},
         {"lora_adapter_metadata", R"({"peft_type":"LORA","r":2,"lora_alpha":2})"}});
    return f;
}

// The run's request, unrefined: the station, the upscaler, the VAE's statistics.
GenerateRequest base_request(const Fixture& f) {
    GenerateRequest request;
    request.transformer = f.run;
    request.text_conditioning = f.station;
    request.spatial_upscaler = f.upscaler;
    request.video_vae = f.vae;
    request.audio_vae = f.vae;
    request.width = kSide;
    request.height = kSide;
    request.frames = kFrames;
    return request;
}

// The request refined by SoL's recipe: its schedule, sampler and restyle, stage 1's audio frozen
// beside the video as the configuration asks at auto, the refiner from the folder.
GenerateRequest refined_request(const Fixture& f) {
    GenerateRequest request = base_request(f);
    request.stage2_sigmas = {0.725f, 0.0f};
    request.stage2_sampler = Sampler::euler;
    request.adain.factor = 1.0;
    request.refiner_audio = ltx2::RefinerAudio::frozen;
    request.refiner = RefinerStage{.transformer = f.refiner};
    return request;
}

// The refiner's prompt, as the recipe encodes it for an LTX-2.5 run.
void encode_for_refiner(GenerateRequest& request, const Fixture& f) {
    request.refiner->prompt = "a paper boat";
    request.refiner->text_encoder = f.text23.gemma;
    request.refiner->text_connectors = f.text23.transformer;
}

// A run of `request` into fresh outputs under `name`: its stage-1 and final latents.
struct Ran {
    fs::path stage1, final;
    ltx2::GenerateReport report;
};

Ran run(GenerateRequest request, const fs::path& directory, const std::string& name) {
    Ran out;
    out.stage1 = request.restart == GenerateRequest::Restart::none
                     ? directory / (name + "_stage1.safetensors")
                     : fs::path();
    out.final = directory / (name + "_final.safetensors");
    request.stage1_latents = out.stage1;
    request.final_latents = out.final;
    out.report = ltx2::run_generate(request);
    return out;
}

Ran restart(GenerateRequest request, const fs::path& stage1, const fs::path& directory,
            const std::string& name) {
    request.restart = GenerateRequest::Restart::stage2;
    request.restart_latents = stage1;
    return run(std::move(request), directory, name);
}

// A station's tensor's bytes.
std::vector<std::byte> tensor_bytes(const fs::path& path, const std::string& name) {
    const runtime::SafetensorsFile file(path);
    const runtime::TensorInfo& info = file.tensor(name);
    const std::span<const std::byte> bytes = file.bytes(info);
    return {bytes.begin(), bytes.end()};
}

bool same(const fs::path& a, const fs::path& b, const std::string& name) {
    return tensor_bytes(a, name) == tensor_bytes(b, name);
}

// A stage 2 composed by hand from its parts, from the stage-1 station of a run: the upscaler, the
// restyle at `adain` (none at 0), or of `parts` when given, its spread and region levels too, the
// noise drawn on where the station left the stream, one Euler
// step of `transformer` from 0.725 over the video alone, or with `frozen_audio` beside the
// station's audio latent held fixed (DenoiseStreams::audio_frozen), at the run's frame rate, with
// the text station `text_station` as its text. Its video latent, token-major F16.
std::vector<_Float16> composed(const Fixture& f, const fs::path& stage1_path,
                               const fs::path& transformer_path, const fs::path& text_station,
                               float adain, bool frozen_audio = false,
                               const ltx2::AdainParts* parts = nullptr) {
    runtime::Gpu gpu;
    const kernels::ProductKernels kernels(gpu);
    const ltx2::VideoLatentShape half = ltx2::video_latent_shape(kFrames, kSide / 2, kSide / 2);
    const ltx2::VideoLatentShape full = ltx2::video_latent_shape(kFrames, kSide, kSide);
    const runtime::SafetensorsFile station(stage1_path);
    runtime::Buffer stage1 =
        test::shared(gpu, static_cast<std::size_t>(half.tokens() * 128) * 2, "composed stage 1");
    const runtime::TensorView stage1_view =
        runtime::view(stage1, runtime::DType::f16, {half.tokens(), 128});
    // Stage 1's audio, frozen: read from the station and held as it is.
    const std::int64_t audio_tokens = frozen_audio ? ltx2::audio_latent_frames(kFrames, 24.0) : 0;
    runtime::Buffer audio =
        frozen_audio
            ? test::shared(gpu, static_cast<std::size_t>(audio_tokens * 128) * 2, "composed audio")
            : runtime::Buffer();
    const runtime::TensorView audio_view =
        frozen_audio ? runtime::view(audio, runtime::DType::f16, {audio_tokens, 128})
                     : runtime::TensorView{};
    ltx2::read_latent_station(station, "stage-1", half, stage1_view,
                              frozen_audio ? &audio_view : nullptr, nullptr, false);
    runtime::Buffer stage2 =
        test::shared(gpu, static_cast<std::size_t>(full.tokens() * 128) * 2, "composed stage 2");
    const runtime::TensorView stage2_view =
        runtime::view(stage2, runtime::DType::f16, {full.tokens(), 128});
    {
        const runtime::SafetensorsFile upscaler_file(f.upscaler);
        const runtime::SafetensorsFile vae_file(f.vae);
        ltx2::SpatialUpscaler upscaler(gpu, upscaler_file, vae_file);
        upscaler.upscale(stage1_view, half.frames, half.height, half.width, stage2_view);
    }
    if (parts != nullptr) {
        ltx2::LatentAdain restyle(gpu);
        const ltx2::AdainGrid grid{full.frames, full.height, full.width};
        restyle.restyle(stage2_view, stage1_view, restyle.measure(stage2_view, stage1_view), *parts,
                        &grid);
    } else if (adain > 0.0f) {
        ltx2::LatentAdain(gpu).restyle(stage2_view, stage1_view, adain);
    }
    const ltx2::TransformerFiles files(transformer_path);
    const ltx2::TransformerConfig config = ltx2::TransformerConfig::ltx(files);
    const ltx2::TransformerWeights weights(
        gpu, kernels, files, config, nullptr, ltx2::BlockBind::now, {},
        frozen_audio ? ltx2::AudioWeights::bind : ltx2::AudioWeights::skip);
    const runtime::SafetensorsFile text_file(text_station);
    const ltx2::TextConditioning text =
        ltx2::read_text_conditioning(gpu, text_file, config.video.dim, config.audio.dim);
    ltx2::Transformer transformer(gpu, kernels, weights,
                                  ltx2::TransformerShape{full.tokens(), audio_tokens, text.rows,
                                                         frozen_audio ? text.rows : 0});
    ltx2::Denoiser denoiser(gpu, transformer, full.tokens(), audio_tokens, config.latent_channels);
    const ltx2::ConditionedVideo stream = ltx2::condition_video(full, 24.0, {});
    const std::vector<float> audio_positions =
        frozen_audio ? ltx2::audio_positions(audio_tokens) : std::vector<float>();
    const ltx2::DenoiseStreams streams{
        stage2_view,
        audio_view,
        stream.positions,
        audio_positions,
        runtime::view(text.video, runtime::DType::f16, {text.rows, config.video.dim}),
        frozen_audio ? runtime::view(text.audio, runtime::DType::f16, {text.rows, config.audio.dim})
                     : runtime::TensorView{},
        nullptr,
        {},
        stream.keyframes,
        full,
        frozen_audio};
    const std::optional<ltx2::NoiseState> at =
        ltx2::station_noise(station.metadata(), stage1_path.string());
    const kernels::TorchMpsNormal normal(gpu);
    kernels::NoiseStream initial(normal, 42, at->philox_blocks, at->draws, at->elements);
    const float sigmas[] = {0.725f, 0.0f};
    denoiser.stage(streams, sigmas, Sampler::euler, initial, nullptr);
    return test::snapshot<_Float16>(stage2);
}

// The video latent of a final station, token-major F16.
std::vector<_Float16> final_video(const fs::path& path) {
    runtime::Gpu gpu;
    const ltx2::VideoLatentShape full = ltx2::video_latent_shape(kFrames, kSide, kSide);
    runtime::Buffer video =
        test::shared(gpu, static_cast<std::size_t>(full.tokens() * 128) * 2, "final video");
    ltx2::read_latent_station(runtime::SafetensorsFile(path), "final", full,
                              runtime::view(video, runtime::DType::f16, {full.tokens(), 128}),
                              nullptr, nullptr, false);
    return test::snapshot<_Float16>(video);
}

void check_draft_and_restart(const Fixture& f, const fs::path& out) {
    // The refiner of the run's generation with the run's own text; the LTX-2.3 folder with its
    // station; and with its prompt.
    GenerateRequest own = refined_request(f);
    own.refiner->transformer = f.other_refiner;
    GenerateRequest station = refined_request(f);
    station.refiner->text_conditioning = f.refiner_station;
    GenerateRequest prompted = refined_request(f);
    encode_for_refiner(prompted, f);
    // Each run's binds: the refiner's stage binds the refiner, though stage 1 left the same
    // profile bound; a draft binds stage 1 alone, and a stage-2 restart stage 2 alone.
    const test::StageBinds each_once{1, 1}, stage1_once{1, 0}, stage2_once{0, 1};
    for (const auto& [label, request] :
         {std::pair{"own text", own}, {"refiner station", station}, {"refiner prompt", prompted}}) {
        const std::string name(label);
        test::StageBinds whole_loads{}, draft_loads{}, restart_loads{};
        GenerateRequest counted = request;
        counted.events = test::count_loads(whole_loads);
        const Ran whole = run(counted, out, name + "_whole");
        GenerateRequest draft = request;
        draft.stop_after_stage1 = true;
        draft.stage1_latents = out / (name + "_draft_stage1.safetensors");
        draft.events = test::count_loads(draft_loads);
        ltx2::run_generate(draft);
        counted.events = test::count_loads(restart_loads);
        const Ran finished = restart(counted, draft.stage1_latents, out, name + "_restart");
        GenerateRequest resumed = request;
        resumed.restart = GenerateRequest::Restart::stage2;
        KINOMTL_EXPECT(same(whole.stage1, draft.stage1_latents, "video_latent") &&
                           same(whole.final, finished.final, "video_latent") &&
                           same(whole.final, finished.final, "audio_latent"),
                       name + ": a refined run equals its draft finished by a stage-2 restart");
        KINOMTL_EXPECT(
            whole_loads == each_once && test::counted_binds(request) == whole_loads &&
                draft_loads == stage1_once && test::counted_binds(draft) == draft_loads &&
                restart_loads == stage2_once && test::counted_binds(resumed) == restart_loads,
            name +
                ": the refiner's stage binds the refiner, a draft stage 1 alone and "
                "a stage-2 restart stage 2 alone, as transformer_binds counts");
        KINOMTL_EXPECT(whole.report.refiner && whole.report.refiner->text_source ==
                                                   (name == "own text"          ? "run"
                                                    : name == "refiner station" ? "station"
                                                                                : "encoded"),
                       name + ": the report names where the refiner's text came from");
    }
}

void check_recipe(const Fixture& f, const fs::path& out) {
    GenerateRequest request = refined_request(f);
    request.refiner->text_conditioning = f.refiner_station;
    const Ran refined = run(request, out, "recipe");
    KINOMTL_EXPECT(composed(f, refined.stage1, f.refiner, f.refiner_station, 1.0f, true) ==
                       final_video(refined.final),
                   "the refiner's stage is the upscale, the restyle, the noise and one step of "
                   "the refiner over the video, stage 1's audio frozen beside it");
    KINOMTL_EXPECT(same(refined.stage1, refined.final, "audio_latent"),
                   "the refined run's audio latent is stage 1's, bit for bit");
    const runtime::SafetensorsFile final_station(refined.final);
    const auto& metadata = final_station.metadata();
    KINOMTL_EXPECT(metadata.contains("refiner_transformer") &&
                       metadata.at("refiner_generation") == "LTX-2.3" &&
                       metadata.at("generation") == "LTX-2.5",
                   "the final station says another transformer refined it");
    const ltx2::RefinerReport& r = *refined.report.refiner;
    const std::optional<ltx2::AdainReport>& a = refined.report.adain;
    KINOMTL_EXPECT(r.generation == "LTX-2.3" && r.audio == "frozen" &&
                       refined.report.stage2_audio == "frozen" && a && a->factor == 1.0 &&
                       a->seconds > 0.0 && a->smallest_scale > 0.0 && r.bind_seconds > 0.0 &&
                       r.weight_bytes > 0 && refined.report.stage2_steps.size() == 1,
                   "the report holds the restyle, the refiner's bind and its one step");

    // Each field changes the latents, and only it.
    const auto final_of = [&](GenerateRequest changed, const std::string& name) {
        return tensor_bytes(restart(std::move(changed), refined.stage1, out, name).final,
                            "video_latent");
    };
    const std::vector<std::byte> reference = final_of(request, "field_reference");
    KINOMTL_EXPECT(reference == tensor_bytes(refined.final, "video_latent"),
                   "the restart reproduces the refined run");
    GenerateRequest unrefined = request;
    unrefined.refiner.reset();
    KINOMTL_EXPECT(final_of(unrefined, "field_unrefined") != reference,
                   "the refiner's transformer changes the latents from the run's own");
    GenerateRequest no_adain = request;
    no_adain.adain.factor = 0.0;
    KINOMTL_EXPECT(final_of(no_adain, "field_adain") != reference, "the restyle changes them");
    GenerateRequest adapted = request;
    adapted.adapters = {{.path = f.adapter, .stage1_strength = 0.0, .stage2_strength = 1.0}};
    KINOMTL_EXPECT(final_of(adapted, "field_adapter") != reference,
                   "a stage-2 adapter fused into the refiner changes them");
    GenerateRequest run_text = request;
    run_text.refiner->text_conditioning.clear();
    KINOMTL_EXPECT(final_of(run_text, "field_text") != reference,
                   "the refiner's own text changes them from the run's");
    GenerateRequest streamed = request;
    streamed.stream_transformer = true;
    KINOMTL_EXPECT(final_of(streamed, "field_streamed") == reference,
                   "a streamed refiner gives the bound one's bits");
    // The video alone when the audio is isolated: NVIDIA's recipe composed by hand, a video other
    // than with the audio frozen beside it, the audio stage 1's either way.
    GenerateRequest isolated = request;
    isolated.refiner_audio = ltx2::RefinerAudio::isolated;
    const Ran alone = restart(isolated, refined.stage1, out, "field_isolated");
    KINOMTL_EXPECT(composed(f, refined.stage1, f.refiner, f.refiner_station, 1.0f) ==
                           final_video(alone.final) &&
                       tensor_bytes(alone.final, "video_latent") != reference &&
                       same(alone.final, refined.stage1, "audio_latent") &&
                       alone.report.refiner->audio == "isolated" &&
                       alone.report.stage2_audio == "isolated",
                   "isolated, the refiner's stage runs the video alone, the audio stage 1's");
    // Refined, the refiner's audio branch denoises the audio with the video: an audio latent other
    // than stage 1's, and a video other than the frozen audio's.
    GenerateRequest both = request;
    both.refiner_audio = ltx2::RefinerAudio::refined;
    const Ran together = restart(both, refined.stage1, out, "field_refined");
    KINOMTL_EXPECT(!same(together.final, refined.stage1, "audio_latent") &&
                       tensor_bytes(together.final, "video_latent") != reference &&
                       together.report.refiner->audio == "refined" &&
                       together.report.stage2_audio == "refined",
                   "refined, the refiner's stage denoises the audio with the video");
    // A run without audio has nothing to freeze, and runs isolated.
    GenerateRequest silent = refined_request(f);
    silent.refiner->text_conditioning = f.refiner_station;
    silent.generate_audio = false;
    GenerateRequest silent_draft = silent;
    silent_draft.stop_after_stage1 = true;
    silent_draft.stage1_latents = out / "silent_draft_stage1.safetensors";
    ltx2::run_generate(silent_draft);
    const Ran frozen_silent = restart(silent, silent_draft.stage1_latents, out, "silent_frozen");
    silent.refiner_audio = ltx2::RefinerAudio::isolated;
    const Ran isolated_silent =
        restart(silent, silent_draft.stage1_latents, out, "silent_isolated");
    KINOMTL_EXPECT(same(frozen_silent.final, isolated_silent.final, "video_latent") &&
                       frozen_silent.report.refiner->audio == "isolated" &&
                       frozen_silent.report.stage2_audio == "isolated",
                   "a run without audio runs its refiner's stage isolated, frozen or not");
}

void check_refusals(const Fixture& f, const fs::path& out) {
    const auto refuse = [&](GenerateRequest request, const std::string& what,
                            const std::string& saying) {
        request.final_latents = out / "refused_final.safetensors";
        request.stage1_latents = out / "refused_stage1.safetensors";
        test::expect_refused([&] { ltx2::run_generate(request); }, what, saying);
        KINOMTL_EXPECT(!fs::exists(request.final_latents) && !fs::exists(request.stage1_latents),
                       what + ": nothing written");
    };
    const fs::path narrow = out / "narrow.safetensors";
    test::LtxSizes narrow_sizes = kSizes;
    narrow_sizes.latent = 64;
    test::write_checkpoint(narrow, test::ltx_entries(narrow_sizes, true, false), 2044);
    GenerateRequest latent = refined_request(f);
    latent.refiner->transformer = narrow;
    refuse(latent, "a refiner of other latent widths", "has latents 64 wide");
    GenerateRequest keyframes = refined_request(f);
    keyframes.generated_keyframes = 1;
    keyframes.frames = 17;
    refuse(keyframes, "generated keyframes with a refiner without the embedding",
           "has no keyframe embedding");
    GenerateRequest hdr = refined_request(f);
    hdr.hdr = ltx2::HdrAuthoring::acescct;
    refuse(hdr, "an HDR run", "runs no HDR");
    GenerateRequest single = refined_request(f);
    single.stages = 1;
    single.spatial_upscaler.clear();
    refuse(single, "a single-stage run", "a run of one stage has none");
    GenerateRequest generation = refined_request(f);
    generation.refiner->prompt = "a paper boat";
    generation.refiner->text_encoder = f.text25.gemma;
    generation.refiner->text_connectors = f.text25.transformer;
    refuse(generation, "connectors of another generation", "holds LTX-2.5's text connectors");
    const fs::path wide = out / "wide";
    test::LtxSizes wide_sizes = kSizes;
    wide_sizes.video = 512;
    wide_sizes.video_ff = 2048;
    test::write_native_and_diffusers(out / "wide.safetensors", wide, wide_sizes, true, false, 2045,
                                     1);
    GenerateRequest widths = refined_request(f);
    widths.refiner->transformer = wide;
    refuse(widths, "the run's own text of other widths", "which the run's own text");

    // A draft and a decode restart open nothing of a refiner.
    GenerateRequest draft = refined_request(f);
    draft.refiner->transformer = out / "missing_refiner";
    draft.stop_after_stage1 = true;
    draft.stage1_latents = out / "missing_draft_stage1.safetensors";
    ltx2::run_generate(draft);
    GenerateRequest decode;
    decode.transformer = f.run;
    decode.refiner = RefinerStage{.transformer = out / "missing_refiner"};
    decode.video_vae = f.vae;
    decode.restart = GenerateRequest::Restart::decode;
    decode.restart_latent_stage = 1;
    decode.restart_latents = draft.stage1_latents;
    decode.width = kSide;
    decode.height = kSide;
    decode.frames = kFrames;
    decode.generate_audio = false;
    decode.wav.clear();
    decode.text_conditioning_output.clear();
    // Writes the latents again, which needs no VAE decoder.
    decode.stage1_latents = out / "missing_decode_stage1.safetensors";
    ltx2::run_generate(decode);
    KINOMTL_EXPECT(fs::exists(decode.stage1_latents),
                   "a draft and a decode restart run with a refiner whose files do not exist");
}

void check_seeds_and_stops(const Fixture& f, const fs::path& out) {
    // Two seeds: the second uploads the refiner's encoded text.
    GenerateRequest request = refined_request(f);
    encode_for_refiner(request, f);
    ltx2::SharedConditioning shared;
    request.shared = &shared;
    std::vector<std::string> phases;
    request.events = [&](const ltx2::GenerateEvent& event) {
        if (event.kind == ltx2::GenerateEvent::Kind::started) {
            phases.emplace_back(event.name);
        }
    };
    run(request, out, "seed_1");
    const bool encoded = std::ranges::contains(phases, "LTX-2: encode refiner prompt");
    phases.clear();
    request.seed = 43;
    run(request, out, "seed_2");
    KINOMTL_EXPECT(encoded && shared.refiner_text.has_value() &&
                       std::ranges::contains(phases, "LTX-2: shared refiner text conditioning") &&
                       !std::ranges::contains(phases, "LTX-2: encode refiner prompt"),
                   "the second seed takes the refiner's text the first encoded");

    // A run stopped in each of the refiner's phases, as it starts, leaves nothing behind.
    for (const std::string phase :
         {"LTX-2: encode refiner prompt", "LTX-2: restyle upscaled latent",
          "LTX-2: load refiner transformer", "LTX-2: refiner stage 2"}) {
        GenerateRequest stopped = refined_request(f);
        encode_for_refiner(stopped, f);
        std::stop_source source;
        stopped.stop = source.get_token();
        stopped.events = [&](const ltx2::GenerateEvent& event) {
            if (event.kind == ltx2::GenerateEvent::Kind::started && event.name == phase) {
                source.request_stop();
            }
        };
        stopped.final_latents = out / "stopped_final.safetensors";
        stopped.video.clear();
        bool canceled = false;
        try {
            ltx2::run_generate(stopped);
        } catch (const Canceled&) {
            canceled = true;
        }
        KINOMTL_EXPECT(canceled && !fs::exists(stopped.final_latents),
                       "a run stopped as " + phase + " starts is canceled and writes nothing");
    }

    // No product pipeline builds in a stage-2 restart's refiner bind and stage: its early batch,
    // which builds nothing of the run's own transformer, built the
    // refiner's own products. The small kernel families its transformer makes build theirs as
    // they are made, as every transformer's do, from the shader cache the batch filled.
    GenerateRequest counted = refined_request(f);
    encode_for_refiner(counted, f);
    std::uint64_t at_bind = 0, at_end = 0;
    counted.events = [&](const ltx2::GenerateEvent& event) {
        if (event.kind == ltx2::GenerateEvent::Kind::started &&
            event.name == "LTX-2: load refiner transformer") {
            at_bind = runtime::pipeline_builds("product");
        }
        if (event.kind == ltx2::GenerateEvent::Kind::ended &&
            event.name == "LTX-2: refiner stage 2") {
            at_end = runtime::pipeline_builds("product");
        }
    };
    // A stage-2 restart, which builds nothing for the run's own stage 1.
    restart(counted, out / "seed_1_stage1.safetensors", out, "counted");
    KINOMTL_EXPECT(at_bind > 0 && at_end == at_bind,
                   "the refiner's bind and stage build no product pipeline, " +
                       std::to_string(at_end - at_bind) + " built");
}

// Two PNG stills of `side` pixels, each a different gradient, through KinoMTL's own writer.
std::vector<fs::path> write_stills(const fs::path& directory, std::int64_t side) {
    runtime::Gpu gpu;
    const auto count = static_cast<std::size_t>(2 * side * side * 3);
    runtime::Buffer frames = test::shared(gpu, count * 2, "stills");
    std::size_t i = 0;
    for (std::int64_t f = 0; f < 2; ++f) {
        for (std::int64_t y = 0; y < side; ++y) {
            for (std::int64_t x = 0; x < side; ++x) {
                for (std::int64_t c = 0; c < 3; ++c) {
                    const double phase =
                        0.41 * static_cast<double>(f) + 0.013 * static_cast<double>(x) +
                        0.019 * static_cast<double>(y) + 0.31 * static_cast<double>(c);
                    frames.bytes().store<_Float16>(
                        i++, static_cast<_Float16>(1.6 * (phase - std::floor(phase)) - 0.8));
                }
            }
        }
    }
    const fs::path folder = directory / "stills";
    media::PngSequence sequence(folder, nullptr, side, side, 2, {24, 1});
    sequence.append(runtime::view(frames, runtime::DType::f16, {2, side, side, 3}));
    sequence.finish();
    return {folder / media::PngSequence::file_name(0, 2),
            folder / media::PngSequence::file_name(1, 2)};
}

void check_chunk_images(const Fixture& f, const fs::path& vae, const std::vector<fs::path>& stills,
                        const fs::path& out) {
    GenerateRequest legacy = base_request(f);
    legacy.video_vae = vae;
    legacy.generate_audio = false;
    legacy.stages = 1;
    legacy.width = legacy.height = 64;
    legacy.frames = 41;
    legacy.stage1_sigmas = {1.0f, 0.0f};
    legacy.chunks = GenerateRequest::Chunks{.frames = 33, .carry_frames = 17, .blend_frames = 0};
    legacy.images = {{stills[0], -1, 0.8, 1.0}, {stills[1], 24, 0.6, 1.0}};
    legacy.reference_image = GenerateRequest::ReferenceImage{stills[1], 0.7};
    legacy.reference_attention_bias = {2.0, -1.0};
    legacy.final_latents = out / "legacy_reference_image.safetensors";
    const ltx2::GenerateReport old = ltx2::run_generate(legacy);

    GenerateRequest unified = legacy;
    unified.reference_image.reset();
    unified.reference_attention_bias.clear();
    unified.images.push_back({.path = stills[1],
                              .stage1_strength = 0.7,
                              .stage2_strength = 0.7,
                              .each_chunk = true,
                              .attention_bias = {2.0, -1.0}});
    unified.final_latents = out / "unified_reference_image.safetensors";
    const ltx2::GenerateReport equivalent = ltx2::run_generate(unified);
    KINOMTL_EXPECT(same(legacy.final_latents, unified.final_latents, "video_latent") &&
                       old.chunks.size() == 2 && old.chunks[0].reference_attention_bias == 2.0 &&
                       old.chunks[1].reference_attention_bias == -1.0 &&
                       old.stage1_video_tokens == equivalent.stage1_video_tokens,
                   "one biased local frame-zero guide preserves the legacy reference image's "
                   "bits and carried frames beside clip-time images");

    unified.images.push_back({.path = stills[0],
                              .frame = -1,
                              .stage1_strength = 0.5,
                              .each_chunk = true,
                              .attention_bias = {0.75}});
    unified.images.push_back({.path = stills[0], .each_chunk = true, .last = true});
    unified.final_latents = out / "chunk_images.safetensors";
    const ltx2::GenerateReport placed = ltx2::run_generate(unified);
    // First chunk owns frame 24 even though it is inside the second chunk's carried prefix.
    const auto matches = [&](std::size_t chunk, std::size_t record, std::int64_t frame,
                             bool each_chunk, bool last, double strength, double bias) {
        return std::ranges::any_of(placed.images, [&](const auto& image) {
            return image.stage == 1 && image.chunk == chunk && image.record == record &&
                   image.frame == frame && image.each_chunk == each_chunk && image.last == last &&
                   !image.anchor && image.strength == strength && image.attention_bias == bias;
        });
    };
    KINOMTL_EXPECT(
        placed.images.size() == 8 && matches(0, 0, -1, false, false, 0.8, 0.0) &&
            matches(0, 1, 24, false, false, 0.6, 0.0) && matches(0, 2, 0, true, false, 0.7, 2.0) &&
            matches(1, 2, 0, true, false, 0.7, -1.0) && matches(0, 3, -1, true, false, 0.5, 0.75) &&
            matches(1, 3, -1, true, false, 0.5, 0.75) && matches(0, 4, 32, true, true, 1.0, 0.0) &&
            matches(1, 4, 24, true, true, 1.0, 0.0),
        "clip-time guides reach their owning chunk, and local guides repeat with "
        "their signed positions, bias, and each actual final frame");

    unified.final_latents = out / "refused_chunk_images.safetensors";
    unified.images.back().last = false;
    unified.images.back().frame = 32;
    KINOMTL_EXPECT(
        test::thrown([&] { ltx2::run_generate(unified); }).contains("outside chunk 2's 25 frames"),
        "a local frame past the end of a short final chunk is refused");
    unified.images.back().each_chunk = false;
    unified.images.back().frame = 24;
    KINOMTL_EXPECT(test::thrown([&] {
                       ltx2::run_generate(unified);
                   }).contains("two clip-time image conditions on frame 24"),
                   "two clip-time images cannot condition the same output frame");
}

void check_images(const Fixture& f, const fs::path& out) {
    const test::upscaler::Model statistics = test::upscaler::make_model(2027, kSizes.latent);
    const fs::path vae = out / "encoder_vae.safetensors";
    test::write_encoder_vae(vae, statistics, 78);
    const std::vector<fs::path> stills = write_stills(out, kSide);
    GenerateRequest request = refined_request(f);
    request.video_vae = vae;
    request.images = {{stills[0], 0, 1.0, 1.0}, {stills[1], 8, 0.8, 0.9}};
    request.images[0].attention_bias = {2.0};
    request.images[1].attention_bias = {-1.0};
    request.stage2_conditioning = out / "images_stage2_conditioning.safetensors";
    const Ran whole = run(request, out, "images_whole");
    GenerateRequest draft = request;
    draft.stop_after_stage1 = true;
    draft.stage2_conditioning.clear();
    draft.stage1_latents = out / "images_draft_stage1.safetensors";
    ltx2::run_generate(draft);
    GenerateRequest finish = request;
    finish.stage2_conditioning = out / "images_restart_stage2_conditioning.safetensors";
    const Ran finished = restart(finish, draft.stage1_latents, out, "images_restart");
    KINOMTL_EXPECT(same(whole.final, finished.final, "video_latent"),
                   "with images, a refined run equals its draft finished by a stage-2 restart");
    KINOMTL_EXPECT(whole.report.images.size() == 4 && whole.report.images[0].anchor &&
                       whole.report.images[0].attention_bias == 2.0 &&
                       whole.report.images[1].strength == 0.8 &&
                       whole.report.images[3].strength == 0.9 &&
                       finished.report.images.size() == 2 && finished.report.images[1].stage == 2 &&
                       finished.report.images[1].attention_bias == -1.0,
                   "image placements record independent stage strengths and each image's bias, "
                   "including the frame-zero anchor");
    GenerateRequest one_bias = finish;
    one_bias.images[0].attention_bias.clear();
    one_bias.stage2_conditioning.clear();
    const Ran unboosted_anchor = restart(one_bias, draft.stage1_latents, out, "unboosted_anchor");
    KINOMTL_EXPECT(!same(whole.final, unboosted_anchor.final, "video_latent"),
                   "changing only the frame-zero anchor's key bias changes generated video");
    KINOMTL_EXPECT(fs::exists(request.stage2_conditioning),
                   "the refiner's stage writes its stage-2 media-conditioning sidecar");
    // The anchored frame 0: its final tokens are the image's stage-2 encoding at strength 1.
    const runtime::SafetensorsFile sidecar(request.stage2_conditioning);
    const runtime::TensorInfo& encoded = sidecar.tensor("condition_0_latent");
    const runtime::SafetensorsFile station(whole.final);
    const runtime::TensorInfo& latent = station.tensor("video_latent");
    const std::int64_t channels = latent.shape[1], frames = latent.shape[2],
                       plane = latent.shape[3] * latent.shape[4];
    std::size_t differing = 0;
    for (std::int64_t c = 0; c < channels; ++c) {
        for (std::int64_t t = 0; t < plane; ++t) {
            const double kept =
                runtime::read_element(station.bytes(latent), latent.dtype,
                                      static_cast<std::size_t>(c * frames * plane + t));
            const double image = runtime::read_element(sidecar.bytes(encoded), encoded.dtype,
                                                       static_cast<std::size_t>(c * plane + t));
            differing += kept != image;
        }
    }
    KINOMTL_EXPECT(encoded.shape == std::vector<std::int64_t>(
                                        {1, channels, 1, latent.shape[3], latent.shape[4]}) &&
                       differing == 0,
                   "the anchored frame's final tokens are the image's stage-2 encoding, " +
                       std::to_string(differing) + " differ");
    check_chunk_images(f, vae, stills, out);
}

void check_sparse(const Fixture& f, const fs::path& out) {
    // At 512 by 256, stage 2's latent is 2 x 8 x 16, four key blocks, which tau 1 can leave out.
    GenerateRequest request = refined_request(f);
    request.width = 512;
    request.height = 256;
    GenerateRequest draft = request;
    draft.stop_after_stage1 = true;
    draft.stage1_latents = out / "sparse_draft_stage1.safetensors";
    ltx2::run_generate(draft);
    const Ran dense = restart(request, draft.stage1_latents, out, "sparse_dense");
    GenerateRequest sparse = request;
    sparse.stage2_sparse_attention.dense_layers = {1};
    sparse.stage2_sparse_attention.taus = {1.0};
    // The restart runs no stage 1, so what Sol-Attn builds before the refiner binds, its early
    // batch built for the refiner's stage; the stage itself builds only what its transformer's own
    // kernel family makes as it is made (from the shader cache the batch filled), as one family
    // made for its tokens does.
    std::uint64_t at_start = 0, at_bind = 0, at_end = 0;
    sparse.events = [&](const ltx2::GenerateEvent& event) {
        const std::uint64_t now = runtime::pipeline_builds("sparse_attention");
        if (event.kind == ltx2::GenerateEvent::Kind::started && at_start == 0) {
            at_start = now + 1;  // + 1 marks it taken
        }
        if (event.kind == ltx2::GenerateEvent::Kind::started &&
            event.name == "LTX-2: load refiner transformer") {
            at_bind = now;
        }
        if (event.kind == ltx2::GenerateEvent::Kind::ended &&
            event.name == "LTX-2: refiner stage 2") {
            at_end = now;
        }
    };
    const Ran routed = restart(sparse, draft.stage1_latents, out, "sparse_routed");
    KINOMTL_EXPECT(!same(dense.final, routed.final, "video_latent"),
                   "stage-2 sparse attention in the refiner's stage changes its latents");
    std::uint64_t family = 0;
    {
        runtime::Gpu gpu;
        const std::uint64_t before = runtime::pipeline_builds("sparse_attention");
        const kernels::SparseAttention one(gpu, kSizes.video_heads);
        one.build_for(2 * 8 * 16, false);
        family = runtime::pipeline_builds("sparse_attention") - before;
    }
    KINOMTL_EXPECT(at_bind > at_start - 1 && at_end - at_bind <= family,
                   "the early batch builds the refiner's sparse attention, " +
                       std::to_string(at_bind - (at_start - 1)) +
                       " built before its bind, and its stage only its family's own " +
                       std::to_string(family) + ", " + std::to_string(at_end - at_bind) + " built");
}

void check_changed_refiner(const Fixture& f, const fs::path& out) {
    // A draft made for the folder refiner, finished by a restart with the other one.
    GenerateRequest request = refined_request(f);
    GenerateRequest draft = request;
    draft.stop_after_stage1 = true;
    draft.stage1_latents = out / "changed_draft_stage1.safetensors";
    ltx2::run_generate(draft);
    GenerateRequest other = request;
    other.refiner->transformer = f.other_refiner;
    const Ran changed = restart(other, draft.stage1_latents, out, "changed_restart");
    const Ran whole = run(other, out, "changed_whole");
    KINOMTL_EXPECT(changed.report.refiner &&
                       changed.report.refiner->transformer == f.other_refiner.string() &&
                       changed.report.refiner->generation == "LTX-2.5" &&
                       same(changed.final, whole.final, "video_latent"),
                   "a restart that changes the refiner takes the new one, as a whole run with it");
}

// A refiner of LTX-2.5's shape without the keyframe embedding is LTX-2.5's by its files: its
// label, its stage's sampler when the request names none, its adapters' generation and its
// prompt's connectors are LTX-2.5's; LTX-2.3's connectors are refused for it.
void check_generation(const Fixture& f, const fs::path& out) {
    GenerateRequest request = refined_request(f);
    request.refiner->transformer = f.sol25;
    request.stage2_sampler.reset();
    request.refiner->prompt = "a paper boat";
    request.refiner->text_encoder = f.text25.gemma;
    request.refiner->text_connectors = f.text25.transformer;
    request.adapters = {{.path = f.adapter, .stage1_strength = 0.0, .stage2_strength = 1.0}};
    GenerateRequest draft = request;
    draft.stop_after_stage1 = true;
    draft.stage1_latents = out / "generation_draft_stage1.safetensors";
    ltx2::run_generate(draft);
    const Ran refined = restart(request, draft.stage1_latents, out, "generation");
    const ltx2::GenerateReport& r = refined.report;
    const auto placed = std::ranges::find_if(
        r.adapters, [](const ltx2::AdapterReceipt& receipt) { return receipt.stage == 2; });
    KINOMTL_EXPECT(r.refiner && r.refiner->generation == "LTX-2.5" &&
                       r.refiner->text_source == "encoded" && r.stage2_sampler == "ancestral" &&
                       placed != r.adapters.end() && placed->generation_mismatch == true,
                   "a refiner without the keyframe embedding and video feed-forward biases is "
                   "LTX-2.5's: its label, its sampler, its adapters' generation, its connectors");
    GenerateRequest connectors = request;
    connectors.refiner->text_encoder = f.text23.gemma;
    connectors.refiner->text_connectors = f.text23.transformer;
    connectors.final_latents = out / "generation_refused_final.safetensors";
    connectors.restart = GenerateRequest::Restart::stage2;
    connectors.restart_latents = draft.stage1_latents;
    test::expect_refused([&] { ltx2::run_generate(connectors); },
                         "LTX-2.3's connectors for an LTX-2.5 refiner",
                         "holds LTX-2.3's text connectors");
}

// The run's own distilled stage 2 restyles its upscaled latent too: at a factor, past 1 among them,
// it is the stage composed by hand from the upscaler, the restyle at that factor, the noise and the
// step of the run's transformer; at 0 it has no restyle and no record of one; with a spread and
// region levels of their own, it is the stage composed with those parts. A factor outside 0 to 4,
// and one for a run of one stage, which has no upscale, are refused.
void check_distilled_adain(const Fixture& f, const fs::path& out) {
    GenerateRequest request = base_request(f);
    request.generate_audio = false;
    request.stage2_sigmas = {0.725f, 0.0f};
    request.stage2_sampler = Sampler::euler;
    GenerateRequest draft = request;
    draft.stop_after_stage1 = true;
    draft.stage1_latents = out / "distilled_adain_draft_stage1.safetensors";
    ltx2::run_generate(draft);
    for (const float factor : {1.0f, 0.5f, 0.0f, 2.5f}) {
        GenerateRequest restyled = request;
        restyled.adain.factor = factor;
        const std::string name = "distilled_adain_" + std::to_string(factor);
        const Ran ran = restart(restyled, draft.stage1_latents, out, name);
        const std::optional<ltx2::AdainReport>& a = ran.report.adain;
        KINOMTL_EXPECT(
            composed(f, draft.stage1_latents, f.run, f.station, factor) == final_video(ran.final) &&
                !ran.report.refiner && (factor > 0.0f ? a && a->factor == factor : !a),
            "the distilled stage 2 at AdaIN " + std::to_string(factor) +
                " is the upscale, the restyle, the noise and the run's own step");
    }
    // The spread and the region levels each with a strength of their own, at a shared push of 0
    // too.
    for (const ltx2::AdainParts parts :
         {ltx2::AdainParts{.level = 2.0f, .spread = 0.5f, .region = 2.0f, .window = 3},
          ltx2::AdainParts{.level = 0.0f, .region = 1.5f, .window = 15}}) {
        GenerateRequest restyled = request;
        restyled.adain.factor = parts.level;
        restyled.adain.spread = parts.spread;
        restyled.adain.region = parts.region;
        restyled.adain.region_window = parts.window;
        const std::string name = "distilled_adain_parts_" + std::to_string(parts.window);
        const Ran ran = restart(restyled, draft.stage1_latents, out, name);
        const std::optional<ltx2::AdainReport>& a = ran.report.adain;
        KINOMTL_EXPECT(composed(f, draft.stage1_latents, f.run, f.station, 0.0f, false, &parts) ==
                               final_video(ran.final) &&
                           a && a->factor == parts.level && a->spread == parts.spread &&
                           a->region == parts.region && a->region_window == parts.window,
                       "the distilled stage 2 with a spread and region levels in a window of " +
                           std::to_string(parts.window) + " is the stage composed with them");
    }
    GenerateRequest outside = request;
    outside.adain.factor = 4.5;
    outside.final_latents = out / "adain_refused_final.safetensors";
    test::expect_refused([&] { ltx2::run_generate(outside); }, "a factor above 4",
                         "must be 0 to 4");
    GenerateRequest window = request;
    window.adain.region = 1.0;
    window.adain.region_window = 4;
    window.final_latents = out / "adain_window_final.safetensors";
    test::expect_refused([&] { ltx2::run_generate(window); }, "an even region window",
                         "an odd number of tokens from 3 to 15");
    GenerateRequest blind = request;
    blind.adain.automatic = true;
    blind.final_latents = out / "adain_blind_final.safetensors";
    test::expect_refused([&] { ltx2::run_generate(blind); }, "auto without a gauge",
                         "auto and the guard read the gauge");
    // A request that neither restyles nor reads is checked as whole: a guard alone without the
    // gauge it reads, and a negative factor, are refused, not left out.
    GenerateRequest guarded = request;
    guarded.adain = ltx2::AdainRequest{.guard = ltx2::AdainGuard::retry};
    guarded.final_latents = out / "adain_guarded_final.safetensors";
    test::expect_refused([&] { ltx2::run_generate(guarded); }, "a guard without a gauge",
                         "auto and the guard read the gauge");
    GenerateRequest negative = request;
    negative.adain = ltx2::AdainRequest{.factor = -0.5};
    negative.final_latents = out / "adain_negative_final.safetensors";
    test::expect_refused([&] { ltx2::run_generate(negative); }, "a negative factor",
                         "the shared push's factor must be 0 to 4");
    GenerateRequest single = request;
    single.adain.factor = 1.0;
    single.stages = 1;
    single.spatial_upscaler.clear();
    single.final_latents = out / "adain_single_final.safetensors";
    test::expect_refused([&] { ltx2::run_generate(single); }, "a restyle without an upscale",
                         "a run of one stage has no upscale");
}

// A gauge for the small model's 128 channels: the full-size encoding at 0, the half-size one a
// pattern, so that random latents read values of their own.
ltx2::DetailGauge test_gauge() {
    ltx2::DetailGauge gauge{std::vector<double>(128, 0.0), std::vector<double>(128, 0.0)};
    for (std::size_t c = 0; c < 128; ++c) {
        gauge.half[c] = 0.05 * static_cast<double>(static_cast<int>(c % 9) - 4) + 0.01;
    }
    return gauge;
}

// A station's video latent's channel means, read on the CPU in double: the reference for the
// gauge's GPU readings.
std::vector<double> station_means(const fs::path& path) {
    const runtime::SafetensorsFile file(path);
    const runtime::TensorInfo& info = file.tensor("video_latent");
    const auto values = runtime::HostBytes(file.bytes(info)).values<_Float16>();
    const auto channels = static_cast<std::size_t>(info.shape[1]);
    const auto per_channel =
        static_cast<std::size_t>(info.shape[2] * info.shape[3] * info.shape[4]);
    std::vector<double> means(channels, 0.0);
    for (std::size_t c = 0; c < channels; ++c) {
        double sum = 0.0;
        for (std::size_t i = 0; i < per_channel; ++i) {
            sum += static_cast<double>(values[c * per_channel + i]);
        }
        means[c] = sum / static_cast<double>(per_channel);
    }
    return means;
}

// The gauge alone, at factor 0, on one frame at 64 by 64, whose stage-1 latent is one token: the
// readings need the channel means alone, where a restyle would need two tokens for each channel's
// deviation, so the run completes with the stations' channel means' readings and no scales.
void check_gauge_alone(const Fixture& f, const fs::path& out) {
    GenerateRequest request = base_request(f);
    request.width = 64;
    request.height = 64;
    request.frames = 1;
    request.adain.gauge = test_gauge();
    request.adain.guard = ltx2::AdainGuard::warn;
    const Ran ran = run(request, out, "gauge_alone");
    const std::optional<ltx2::AdainReport>& a = ran.report.adain;
    const auto near = [](double x, double y) { return std::fabs(x - y) <= 2e-4; };
    const ltx2::DetailGauge& gauge = *request.adain.gauge;
    KINOMTL_EXPECT(
        a && a->factor == 0.0 && a->gauge && a->gauge->final && !a->smallest_scale &&
            !a->largest_scale &&
            near(a->gauge->stage1, ltx2::gauge_reading(gauge, station_means(ran.stage1))) &&
            near(*a->gauge->final, ltx2::gauge_reading(gauge, station_means(ran.final))),
        "the gauge reads a one-token stage-1 latent and the final from their channel "
        "means, with no scales");
}

// Auto and the guard, on the distilled stage 2 in one Euler step with its audio refined. Auto's
// factor is choose_adain_factor's for the gauge's readings, the stage-1 latent's and the final's
// those of their channel means read on the CPU, the start's moved by the factor; a run at that
// factor gives its latents. The guard reads the final: within its level nothing, past it a warning
// at warn, and at retry stage 2 once more from the same start at the push the measured final asks
// for, whose latents, video and audio, equal a run at that push; a retry that cannot lower the
// push keeps the final, and a guard with no level reads it alone.
void check_adain_auto_and_guard(const Fixture& f, const fs::path& out) {
    GenerateRequest request = base_request(f);
    request.stage2_sigmas = {0.725f, 0.0f};
    request.stage2_sampler = Sampler::euler;
    request.adain.calibration = {.slope = 0.7, .offset = 0.05, .floor = 0.0};
    GenerateRequest draft = request;
    draft.stop_after_stage1 = true;
    draft.stage1_latents = out / "adain_guard_draft_stage1.safetensors";
    ltx2::run_generate(draft);
    const auto near = [](double a, double b) { return std::fabs(a - b) <= 2e-4; };
    // The gauge, turned around if the stage-1 latent reads lower than the upscaled one on it, so
    // that the shared push raises the start's reading, as on LTX's own latents; its readings turn
    // with it.
    ltx2::DetailGauge gauge = test_gauge();
    request.adain.gauge = gauge;
    request.adain.factor = 1.0;
    const Ran probe = restart(request, draft.stage1_latents, out, "adain_guard_probe");
    double upscaled = probe.report.adain->gauge->upscaled;
    double stage1 = probe.report.adain->gauge->stage1;
    if (stage1 <= upscaled) {
        for (double& value : gauge.half) {
            value = -value;
        }
        request.adain.gauge = gauge;
        upscaled = -upscaled;
        stage1 = -stage1;
    }
    KINOMTL_EXPECT(near(stage1, ltx2::gauge_reading(gauge, station_means(draft.stage1_latents))),
                   "the gauge's reading of the stage-1 latent is its channel means'");

    // Auto, its target where the line puts factor 1.5.
    GenerateRequest automatic = request;
    automatic.adain.automatic = true;
    automatic.adain.calibration.target = 0.05 + 0.7 * (upscaled + 1.5 * (stage1 - upscaled));
    const Ran picked = restart(automatic, draft.stage1_latents, out, "adain_auto");
    const ltx2::AdainReport& p = *picked.report.adain;
    const ltx2::AdainChoice choice =
        ltx2::choose_adain_factor(upscaled, stage1, automatic.adain.calibration, 0.05);
    KINOMTL_EXPECT(
        p.automatic && p.factor == choice.factor && near(p.factor, 1.5) &&
            p.target == automatic.adain.calibration.target && near(p.gauge->start, choice.start) &&
            p.limit.empty() &&
            near(*p.gauge->final, ltx2::gauge_reading(gauge, station_means(picked.final))),
        "auto picks the factor for its target from the gauge's readings, and the "
        "final's reading is its channel means'");
    GenerateRequest at = request;
    at.adain.factor = p.factor;
    const Ran given = restart(at, draft.stage1_latents, out, "adain_auto_given");
    KINOMTL_EXPECT(same(given.final, picked.final, "video_latent") &&
                       same(given.final, picked.final, "audio_latent"),
                   "auto's run is the run at the factor it picked");
    // A restart that replays the saved run's offset sends the same request: auto picks the same
    // factor from the same start, and the latents are the saved run's.
    const Ran replayed = restart(automatic, draft.stage1_latents, out, "adain_auto_replayed");
    KINOMTL_EXPECT(replayed.report.adain->factor == p.factor &&
                       same(replayed.final, picked.final, "video_latent") &&
                       same(replayed.final, picked.final, "audio_latent"),
                   "the saved run's offset again picks its factor and gives its latents");

    // The final at factor 2, read with the guard off, then guarded at levels about it.
    GenerateRequest pushed = request;
    pushed.adain.factor = 2.0;
    const Ran plain = restart(pushed, draft.stage1_latents, out, "adain_guard_off");
    const double final = *plain.report.adain->gauge->final;
    const auto guarded = [&](ltx2::AdainGuard guard, double level, const std::string& name,
                             std::vector<std::string>& warnings, double factor = 2.0) {
        GenerateRequest r = pushed;
        r.adain.factor = factor;
        if (name == "adain_guard_retry") {
            r.stage2_start_output = out / "guard_start.safetensors";
        }
        r.adain.guard = guard;
        r.adain.calibration.warning_level = level;
        r.adain.calibration.target = final - 0.2;
        r.events = [&warnings](const ltx2::GenerateEvent& event) {
            if (event.kind == ltx2::GenerateEvent::Kind::warning) {
                warnings.emplace_back(event.message);
            }
        };
        return restart(r, draft.stage1_latents, out, name);
    };
    std::vector<std::string> within, warned;
    const Ran under = guarded(ltx2::AdainGuard::warn, final + 0.05, "adain_guard_within", within);
    const Ran past = guarded(ltx2::AdainGuard::warn, final - 0.05, "adain_guard_warned", warned);
    KINOMTL_EXPECT(under.report.adain->guard == "within" && within.empty() &&
                       past.report.adain->guard == "warned" && warned.size() == 1 &&
                       warned[0].contains("past the guard's warning level") &&
                       same(past.final, plain.final, "video_latent"),
                   "the guard warns past its level and leaves the final as it is");

    std::vector<std::string> retried_warnings;
    const Ran retried =
        guarded(ltx2::AdainGuard::retry, final - 0.05, "adain_guard_retry", retried_warnings);
    const ltx2::AdainReport& r = *retried.report.adain;
    KINOMTL_EXPECT(r.guard == "retried" && r.first && r.first->factor == 2.0 &&
                       r.first->final == final && r.factor < 2.0 && r.target == final - 0.2 &&
                       retried.report.stage2_steps.size() == 2 &&
                       retried.report.stage2_steps[0].attempt == 0 &&
                       retried.report.stage2_steps[1].attempt == 1 && !retried_warnings.empty(),
                   "the guard's retry runs stage 2 again at a lower push, the first attempt "
                   "recorded, each step marked with its attempt");
    GenerateRequest supplied = request;
    supplied.stage2_start = out / "guard_start.safetensors";
    supplied.spatial_upscaler.clear();
    const Ran replay = restart(supplied, draft.stage1_latents, out, "guard_start_replay");
    KINOMTL_EXPECT(replay.report.stage2_start == "supplied" && !replay.report.adain &&
                       replay.report.upscale_seconds == 0.0 &&
                       same(retried.final, replay.final, "video_latent") &&
                       same(retried.final, replay.final, "audio_latent"),
                   "the saved start of the accepted guard attempt exactly replays both streams");
    GenerateRequest lower = request;
    lower.adain.factor = r.factor;
    const Ran direct = restart(lower, draft.stage1_latents, out, "adain_guard_direct");
    KINOMTL_EXPECT(same(retried.final, direct.final, "video_latent") &&
                       same(retried.final, direct.final, "audio_latent"),
                   "the retry starts from the same upscaled latent, audio and noise: its latents "
                   "are the run's at its push");

    std::vector<std::string> kept_warnings;
    const Ran kept =
        guarded(ltx2::AdainGuard::retry, -10.0, "adain_guard_kept", kept_warnings, 0.0);
    GenerateRequest no_level = pushed;
    no_level.adain.guard = ltx2::AdainGuard::retry;
    const Ran unread = restart(no_level, draft.stage1_latents, out, "adain_guard_unread");
    KINOMTL_EXPECT(kept.report.adain->guard == "kept" && kept_warnings.size() == 1 &&
                       kept.report.stage2_steps.size() == 1 &&
                       unread.report.adain->guard == "unread" &&
                       same(unread.final, plain.final, "video_latent"),
                   "a retry with no lower push keeps the final, and a guard without a level reads "
                   "it alone");
}

// Each step's live event names the chunk and the attempt it ran in, as the report records them:
// a run of two chunks whose guard retries stage 2 runs stage 1's step in each chunk, then stage
// 2's in each chunk, then the retry's in each.
void check_live_steps(const Fixture& f, const fs::path& out) {
    GenerateRequest request = base_request(f);
    request.generate_audio = false;
    request.frames = 33;
    request.chunks = GenerateRequest::Chunks{.frames = 25, .carry_frames = 17, .blend_frames = 17};
    request.video_vae = out / "preview_vae.safetensors";
    test::diffusion_vae::write_model(request.video_vae, 7, {}, kSizes.latent);
    request.video_decoder = ltx2::VideoDecoderKind::diffusion;
    request.stage1_sigmas = {1.0f, 0.0f};
    request.stage2_sigmas = {0.725f, 0.0f};
    request.stage1_sampler = Sampler::euler;
    request.stage2_sampler = Sampler::euler;
    request.adain.gauge = test_gauge();
    request.adain.factor = 2.0;
    request.adain.calibration.floor = 0.0;
    // The gauge turned so that the stage-1 latent reads above the upscaled one: a retry lowers
    // the push, and a target and a level far below any reading ask for one.
    const ltx2::AdainReport control = *run(request, out, "live_control").report.adain;
    if (control.gauge->stage1 <= control.gauge->upscaled) {
        for (double& value : request.adain.gauge->half) {
            value = -value;
        }
    }
    request.adain.guard = ltx2::AdainGuard::retry;
    request.adain.calibration.warning_level = -1000.0;
    request.adain.calibration.target = -1000.0;
    std::vector<std::array<std::int64_t, 3>> live;
    request.events = [&](const ltx2::GenerateEvent& event) {
        if (event.kind == ltx2::GenerateEvent::Kind::step) {
            live.push_back({event.stage, event.timing.chunk, event.timing.attempt});
        }
    };
    request.decode_intermediates = ltx2::IntermediateDecode::frames;
    const fs::path previews = out / "chunk_previews";
    request.intermediates = previews;
    request.stage2_upscaled_output = out / "chunks_upscaled.safetensors";
    request.stage2_start_output = out / "chunks_start.safetensors";
    const Ran retried = run(request, out, "live_retried");
    std::vector<std::array<std::int64_t, 3>> recorded;
    for (const int stage : {1, 2}) {
        for (const auto& step :
             stage == 1 ? retried.report.stage1_steps : retried.report.stage2_steps) {
            recorded.push_back({stage, step.chunk, step.attempt});
        }
    }
    const std::vector<std::array<std::int64_t, 3>> expected = {{1, 0, 0}, {1, 1, 0}, {2, 0, 0},
                                                               {2, 1, 0}, {2, 0, 1}, {2, 1, 1}};
    KINOMTL_EXPECT(
        retried.report.adain->guard == "retried" && recorded == expected && live == recorded,
        "each step's event names its chunk and attempt, as the report does");
    // With an adapter on the first of two stage-2 steps alone, each chunk's stage 2 binds it and
    // then the transformer alone, as the guard's retry does again, all as transformer_binds counts
    // for the plan: stage 1 binds once, and stage 2 four times and the retry four more.
    {
        GenerateRequest adapted = request;
        adapted.decode_intermediates = ltx2::IntermediateDecode::off;
        adapted.intermediates.clear();
        adapted.stage2_upscaled_output.clear();
        adapted.stage2_start_output.clear();
        adapted.stage2_sigmas = {0.725f, 0.421875f, 0.0f};
        adapted.adapters = {
            {.path = f.adapter, .stage1_strength = 0.0, .stage2_steps = {1.0, 0.0}}};
        test::StageBinds loads{};
        adapted.events = test::count_loads(loads);
        const Ran rebound = run(adapted, out, "live_rebound");
        const ltx2::TransformerBinds binds = ltx2::transformer_binds(adapted);
        const test::StageBinds rebinding{1, 8};
        KINOMTL_EXPECT(rebound.report.adain->guard == "retried" && loads == rebinding &&
                           test::counted_binds(adapted, true) == loads && binds.stage2 == 4 &&
                           binds.retry == 4,
                       "each chunk binds stage 2's segments, its retry too, as transformer_binds "
                       "counts");
    }
    request.events = {};
    request.stage2_upscaled_output.clear();
    request.stage2_start = request.stage2_start_output;
    request.stage2_start_output = out / "chunk_copy.safetensors";
    request.intermediates = out / "replay_previews";
    const Ran replay = restart(request, retried.stage1, out, "chunk_start_replay");
    KINOMTL_EXPECT(
        retried.report.stage2_start == "computed" && !replay.report.adain &&
            same(retried.final, replay.final, "video_latent") &&
            same(request.stage2_start, request.stage2_start_output, "chunk_2.video_latent"),
        "the accepted per-chunk starts exactly replay a chunked refine");
    const runtime::SafetensorsFile start(request.stage2_start);
    KINOMTL_EXPECT(!start.find("video_latent") && start.find("chunk_1.video_latent") &&
                       start.metadata().at("chunk_carried_latent_frames") == "0,3",
                   "chunk starts include their individual overlap rows");
    KINOMTL_EXPECT(fs::exists(previews / "stage2_upscaled_frames" / "manifest.json") &&
                       !fs::exists(request.intermediates / "stage2_upscaled_frames"),
                   "only a computed upscale has an upscaled preview");
    for (const char* stage : {"stage1_frames", "stage2_start_frames"}) {
        for (int i = 0; i < request.frames; ++i) {
            const auto frame = fs::path(stage) / media::PngSequence::file_name(i, request.frames);
            const auto original = test::file_text(previews / frame);
            KINOMTL_EXPECT(
                !original.empty() && original == test::file_text(request.intermediates / frame),
                "retry and replay show the same draft and accepted start at " + frame.string());
        }
    }
}

// The run's own distilled stage 2 with its audio frozen or isolated: each is the stage composed by
// hand from the upscaler, the restyle, the noise and the run's transformer's step over the video,
// beside stage 1's audio held fixed or alone; its audio latent stays stage 1's, its noise is drawn
// for the video alone, one draw fewer than refined, and a whole run equals its draft finished by a
// stage-2 restart. Neither builds a product pipeline after the early batch: counted from the
// restyle's end, since the restyle waits for the batch, which a restart's bind runs beside, to the
// end of stage 2; in a whole run that span holds the making of isolated's transformer of its own,
// without audio over the weights stage 1 bound. Refined, the engine's default, denoises the audio
// too.
void check_distilled_audio(const Fixture& f, const fs::path& out) {
    GenerateRequest request = base_request(f);
    request.stage2_sigmas = {0.725f, 0.0f};
    request.stage2_sampler = Sampler::euler;
    GenerateRequest draft = request;
    draft.stop_after_stage1 = true;
    draft.stage1_latents = out / "distilled_audio_draft_stage1.safetensors";
    ltx2::run_generate(draft);
    request.adain.factor = 1.0;
    const Ran refined = restart(request, draft.stage1_latents, out, "distilled_audio_refined");
    KINOMTL_EXPECT(!same(refined.final, draft.stage1_latents, "audio_latent") &&
                       refined.report.stage2_audio == "refined" && !refined.report.refiner,
                   "refined, the distilled stage 2 denoises the audio with the video");
    // Records the product pipeline builds at the restyle's end and at stage 2's.
    const auto counting = [](std::uint64_t& restyled, std::uint64_t& ended) {
        return [&restyled, &ended](const ltx2::GenerateEvent& event) {
            if (event.kind == ltx2::GenerateEvent::Kind::ended &&
                event.name == "LTX-2: restyle upscaled latent") {
                restyled = runtime::pipeline_builds("product");
            }
            if (event.kind == ltx2::GenerateEvent::Kind::ended &&
                event.name == "LTX-2: distilled stage 2") {
                ended = runtime::pipeline_builds("product");
            }
        };
    };
    for (const ltx2::RefinerAudio mode :
         {ltx2::RefinerAudio::frozen, ltx2::RefinerAudio::isolated}) {
        const std::string name(ltx2::refiner_audio_name(mode));
        GenerateRequest held = request;
        held.refiner_audio = mode;
        std::uint64_t restyled = 0, ended = 0;
        held.events = counting(restyled, ended);
        const Ran ran = restart(held, draft.stage1_latents, out, "distilled_audio_" + name);
        KINOMTL_EXPECT(composed(f, draft.stage1_latents, f.run, f.station, 1.0f,
                                mode == ltx2::RefinerAudio::frozen) == final_video(ran.final) &&
                           same(ran.final, draft.stage1_latents, "audio_latent") &&
                           tensor_bytes(ran.final, "video_latent") !=
                               tensor_bytes(refined.final, "video_latent") &&
                           ran.report.stage2_audio == name,
                       name + ": the distilled stage 2 composed by hand, the audio stage 1's");
        KINOMTL_EXPECT(
            ran.report.initial_noise && refined.report.initial_noise &&
                ran.report.initial_noise->draws + 1 == refined.report.initial_noise->draws,
            name + ": stage 2 draws the video's noise alone");
        GenerateRequest whole = held;
        std::uint64_t whole_restyled = 0, whole_ended = 0;
        whole.events = counting(whole_restyled, whole_ended);
        const Ran ran_whole = run(whole, out, "distilled_audio_whole_" + name);
        KINOMTL_EXPECT(same(ran_whole.final, ran.final, "video_latent") &&
                           same(ran_whole.final, ran.final, "audio_latent"),
                       name + ": a whole run equals its draft finished by a stage-2 restart");
        KINOMTL_EXPECT(restyled > 0 && ended == restyled && whole_restyled > 0 &&
                           whole_ended == whole_restyled,
                       name + ": stage 2 builds no product pipeline after the early batch, " +
                           std::to_string(ended - restyled) + " in a restart and " +
                           std::to_string(whole_ended - whole_restyled) + " in a whole run");
    }
}

}  // namespace

int main() {
    return test::run("generate_refiner", [] {
        const test::TemporaryDirectory directory;
        const Fixture fixture = make_fixture(directory.path);
        const fs::path out = directory.path / "out";
        fs::create_directories(out);
        check_draft_and_restart(fixture, out);
        check_recipe(fixture, out);
        check_refusals(fixture, out);
        check_seeds_and_stops(fixture, out);
        check_images(fixture, out);
        check_sparse(fixture, out);
        check_changed_refiner(fixture, out);
        check_generation(fixture, out);
        check_distilled_adain(fixture, out);
        check_gauge_alone(fixture, out);
        check_adain_auto_and_guard(fixture, out);
        check_live_steps(fixture, out);
        check_distilled_audio(fixture, out);
    });
}
