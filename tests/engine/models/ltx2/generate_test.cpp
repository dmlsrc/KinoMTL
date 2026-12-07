// A run stopped through its stop token (generate.hpp), on a small LTX-2.5 checkpoint and a text
// station of random values: stopped before it starts, it reports nothing; stopped at stage 1's
// first step, its last event is that step's; stopped as stage 1 ends, it starts no other phase
// and writes no stage-1 latents. Each throws kinomtl::Canceled and leaves nothing beside its
// inputs. The upscaler a run reads after stage 1 is missing, so one that went on would fail with
// another error. Unconditional runs accept an empty prompt or its saved station, and reject
// nonempty prompts and stations. Each stage runs the distilled schedule unless the request
// gives one, one step a level after its first; a schedule of fewer than two levels, or of
// levels that are not finite, from 0 to 1 and each below the one before, is refused. A draft runs
// stage 1 alone, without the upscaler, which is missing for it: its stage-1 latents are the whole
// run's, and a stage-2 restart of them gives the whole run's final latents, bit for bit; a draft
// that asks for final latents, or restarts, is refused. The same holds with sparse self-attention
// on both stages, whose final latents differ from the dense run's. One stage at the output size
// runs without the upscaler too: its latents, labeled stage 1 and final, are the stage-1 latents
// of the whole run twice its size, which a stage-2 restart of them finishes, bit for bit. Seeds
// share their text conditioning: the first run reads the station and keeps it, the next uploads it,
// and its latents are its seed's. A chunked run warns when its audio slips at its seams, and the
// restarts of a video restart of it read the audio at the length its stations hold
// (check_held_audio_length). A clip of N chunks reads only the first N - 1 chunk prompts, and
// warns about the rest (check_unreached_chunk_prompts). An automatic duration reads the station and
// keeps it, then gives
// the duration head's prediction for it and the frames within the bounds; the run after it uploads
// the kept text and renders those frames. A prediction without the text's keeping, a restart's, and
// one by a head of other widths are refused. An HDR run is refused before it starts without an EXR
// on frame 0, with PNG frames, or with its MP4 but no EXR frames, and an SDR run with EXR frames;
// once the images are read, an EXR in an SDR run, an EXR whose samples are not all finite, and
// ACEScct codes outside [0, 1] are refused, and an EXR with nothing above SDR white warns. An HDR
// conversion, through a narrow LTX encoder and a 160 x 96 SDR clip that both stages fit by padding:
// its reference block at each stage, twice the base tokens, recorded with the latent's shape, and
// the stage-1 media-conditioning sidecar holding the reference; both stages' references, and a
// stage-2 restart's, encoded before any transformer binds; a draft and a stage-2 restart of
// it, which encodes the reference again at full size, give the whole run's latents bit for bit,
// as do one stage at half the size, which is the whole run's stage 1, and its stage-2 restart at
// twice that size; LTX-2.5's conversion counts positions at no more than 30 fps, so a draft at 60
// fps is the one at 30 fps; and a conversion without --hdr, with images, generated keyframes or
// audio, or with more frames than its reference, is refused. An audio restart of a two-stage run's
// final latents holds their video bit for bit and generates the audio again, the same at the same
// seed and other audio at another. A run of a frozen video file, a clip cropped to the run's size,
// holds the encoder's latent of the clip bit for bit at any seed, writes the clip's own track with
// the new audio and decodes no frame. Each is refused with two stages or without audio. Temporal
// coherence records each block's gain on the steps its windows give a tau, and a draft and its
// stage-2 restart with it give the whole run's latents (check_coherence).
#include "kinomtl/ltx2/generate.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

#include "engine/kernels/image.hpp"
#include "engine/kernels/noise.hpp"
#include "engine/kernels/product.hpp"
#include "engine/media/audio_reader.hpp"
#include "engine/media/exr_file.hpp"
#include "engine/media/png_sequence.hpp"
#include "engine/media/video_writer.hpp"
#include "engine/models/ltx2/audio_encoder.hpp"
#include "engine/models/ltx2/conditioning.hpp"
#include "engine/models/ltx2/conv_video_encoder.hpp"
#include "engine/models/ltx2/denoise.hpp"
#include "engine/models/ltx2/diffusion_video_decoder.hpp"
#include "engine/models/ltx2/duration_head.hpp"
#include "engine/models/ltx2/latents.hpp"
#include "engine/models/ltx2/reference_encoding.hpp"
#include "engine/models/ltx2/stations.hpp"
#include "engine/models/ltx2/transformer.hpp"
#include "engine/models/ltx2/transformer_files.hpp"
#include "engine/models/ltx2/transformer_weights.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/coherence.hpp"
#include "kinomtl/ltx2/events.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/ltx2/sigma_window.hpp"
#include "tests/engine/models/ltx2/audio_encoder_fixture.hpp"
#include "tests/engine/models/ltx2/diffusion_vae_fixture.hpp"
#include "tests/engine/models/ltx2/duration_head_fixture.hpp"
#include "tests/engine/models/ltx2/encoder_vae_fixture.hpp"
#include "tests/engine/models/ltx2/ltx_checkpoint.hpp"
#include "tests/engine/models/ltx2/upscaler_checkpoint.hpp"
#include "tests/engine/models/ltx2/vae_fixture.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using Kind = ltx2::GenerateEvent::Kind;
namespace fs = std::filesystem;

constexpr test::LtxSizes kSizes{256, 2, 1024, 128, 2, 512, 128, 256, 2};
constexpr std::int64_t kContext = 9;

// An event as it was reported; its name and prompt do not outlive the run.
struct Seen {
    Kind kind;
    ltx2::Phase phase;
    int stage;
    std::int64_t step;
};

struct Outcome {
    bool canceled = false;
    std::string error;  // another failure's message
    std::vector<Seen> events;
};

// `request` run with a stop requested at the first event `stop_at` picks, or before the run
// without one.
Outcome run(ltx2::GenerateRequest request,
            const std::function<bool(const ltx2::GenerateEvent&)>& stop_at) {
    std::stop_source source;
    if (!stop_at) {
        source.request_stop();
    }
    request.stop = source.get_token();
    Outcome outcome;
    request.events = [&](const ltx2::GenerateEvent& event) {
        outcome.events.push_back({event.kind, event.phase, event.stage, event.step});
        if (stop_at && stop_at(event)) {
            source.request_stop();
        }
    };
    try {
        ltx2::run_generate(request);
    } catch (const Canceled&) {
        outcome.canceled = true;
    } catch (const std::exception& error) {
        outcome.error = error.what();
    }
    return outcome;
}

// What the directory holds besides the run's inputs.
std::string left_beside(const fs::path& directory, const std::vector<fs::path>& inputs) {
    std::string names;
    for (const auto& entry : fs::directory_iterator(directory)) {
        bool input = false;
        for (const fs::path& path : inputs) {
            input = input || entry.path() == path;
        }
        if (!input) {
            names += " " + entry.path().filename().string();
        }
    }
    return names;
}

// Whether two latent stations hold the same latents, bit for bit, the audio when either has it.
bool same_latents(const fs::path& a_path, const fs::path& b_path) {
    const runtime::SafetensorsFile a(a_path), b(b_path);
    for (const std::string key : {"video_latent", "audio_latent"}) {
        if (key == "audio_latent" && a.find(key) == nullptr && b.find(key) == nullptr) {
            continue;
        }
        const auto& x = a.tensor(key);
        const auto& y = b.tensor(key);
        if (x.shape != y.shape || x.dtype != y.dtype ||
            !std::ranges::equal(a.bytes(x), b.bytes(y))) {
            return false;
        }
    }
    return true;
}

// A run builds pipelines only for the parts it runs, the builds it starts ahead included, as the
// kernel libraries that only one part uses count them: a stage-1 run with audio builds the
// vocoder's ahead of any decode, the same run without audio none of them; a decode restart of its
// latents builds none
// of text encoding's and denoising's (dense attention, RoPE and the sampler), which the run did.
void check_builds_by_part(const ltx2::GenerateRequest& base) {
    const test::TemporaryDirectory directory;
    const std::array<std::string_view, 6> libraries = {
        "ltx2_vocoder", "attention",        "rope",
        "sampler",      "sparse_attention", "ltx2_diffusion_decoder"};
    // Each library's builds during `request`'s run.
    const auto builds = [&](const ltx2::GenerateRequest& request) {
        std::array<std::uint64_t, 6> counts{};
        for (std::size_t i = 0; i < libraries.size(); ++i) {
            counts[i] = runtime::pipeline_builds(libraries[i]);
        }
        ltx2::run_generate(request);
        for (std::size_t i = 0; i < libraries.size(); ++i) {
            counts[i] = runtime::pipeline_builds(libraries[i]) - counts[i];
        }
        return counts;
    };
    ltx2::GenerateRequest audio = base;
    audio.stop_after_stage1 = true;
    audio.generate_audio = true;
    audio.final_latents.clear();
    audio.stage1_latents = directory.path / "audio_stage1.safetensors";
    // No output: the checkpoint has no VAE, and the vocoder's pipelines build ahead of a decode.
    audio.video.clear();
    const std::array<std::uint64_t, 6> with_audio = builds(audio);
    KINOMTL_EXPECT(with_audio[0] > 0, "a run with audio builds the vocoder's pipelines");
    KINOMTL_EXPECT(with_audio[4] == 0,
                   "a run without sparse attention builds none of Sol-Attn's "
                   "pipelines, " +
                       std::to_string(with_audio[4]) + " built");

    ltx2::GenerateRequest quiet = audio;
    quiet.generate_audio = false;
    quiet.stage1_latents = directory.path / "quiet_stage1.safetensors";
    const std::array<std::uint64_t, 6> without = builds(quiet);
    KINOMTL_EXPECT(without[0] == 0 && without[1] > 0 && without[2] > 0 && without[3] > 0,
                   "a run without audio builds none of the vocoder's pipelines, " +
                       std::to_string(without[0]) + " built, and builds the denoising's");
    // Stage 1 sparse on its eight steps, which builds Sol-Attn's.
    ltx2::GenerateRequest sparse = quiet;
    sparse.stage1_sparse_attention.taus.assign(8, 1.0);
    sparse.stage1_sparse_attention.dense_layers = {1};
    sparse.stage1_latents = directory.path / "sparse_stage1.safetensors";
    KINOMTL_EXPECT(builds(sparse)[4] > 0,
                   "a run with sparse attention builds Sol-Attn's pipelines");

    // The small diffusion VAE, which the checkpoint lacks a decoder for: named by a run that
    // decodes no video, which builds none of its pipelines.
    const fs::path vae = directory.path / "diffusion_vae.safetensors";
    test::diffusion_vae::write_model(vae, 7, {}, kSizes.latent);
    ltx2::GenerateRequest undecoded = quiet;
    undecoded.video_vae = vae;
    undecoded.video_decoder = ltx2::VideoDecoderKind::diffusion;
    undecoded.stage1_latents = directory.path / "undecoded_stage1.safetensors";
    const std::uint64_t decoder_builds = builds(undecoded)[5];
    KINOMTL_EXPECT(decoder_builds == 0,
                   "a run that decodes no video builds none of the diffusion decoder's "
                   "pipelines, " +
                       std::to_string(decoder_builds) + " built");

    // A decode restart of a small station with that VAE.
    const ltx2::VideoLatentShape shape{2, 2, 2};
    const std::vector<_Float16> values =
        test::normal_f16(static_cast<std::size_t>(shape.tokens() * kSizes.latent), 0.0f, 1.0f, 43);
    {
        runtime::Gpu gpu;
        runtime::Buffer latent = gpu.new_buffer(values.size() * 2, runtime::Storage::shared,
                                                runtime::Residency::activations, "test latent");
        latent.bytes().copy_from(std::as_bytes(std::span(values)));
        ltx2::write_latent_station(
            directory.path / "station.safetensors", nullptr,
            runtime::view(latent, runtime::DType::f16, {shape.tokens(), kSizes.latent}), shape,
            nullptr, {});
    }
    ltx2::GenerateRequest decode;
    decode.transformer = base.transformer;
    decode.video_vae = vae;
    decode.video_decoder = ltx2::VideoDecoderKind::diffusion;
    decode.restart = ltx2::GenerateRequest::Restart::decode;
    decode.restart_latents = directory.path / "station.safetensors";
    decode.width = 64;
    decode.height = 64;
    decode.frames = 9;
    decode.generate_audio = false;
    decode.frames_out = directory.path / "frames.safetensors";
    const std::array<std::uint64_t, 6> decoded = builds(decode);
    KINOMTL_EXPECT(decoded[1] == 0 && decoded[2] == 0 && decoded[3] == 0,
                   "a decode restart builds none of the text encoding's or denoising's "
                   "pipelines: " +
                       std::to_string(decoded[1] + decoded[2] + decoded[3]) + " built");
}

// A draft beside the whole run of `base` at `width` by `height`, whose upscaler is missing, and
// the draft finished by a stage-2 restart; failures name the run by `label`. A run with sparse
// self-attention is also compared with the same run dense.
void check_draft(const ltx2::GenerateRequest& base, std::int64_t width, std::int64_t height,
                 const std::string& label) {
    const test::TemporaryDirectory directory;
    const fs::path upscaler = directory.path / "upscaler.safetensors";
    const fs::path vae = directory.path / "vae.safetensors";
    test::upscaler::write_files(upscaler, vae, test::upscaler::make_model(2027, kSizes.latent));

    ltx2::GenerateRequest whole = base;
    whole.width = width;
    whole.height = height;
    whole.video.clear();
    whole.spatial_upscaler = upscaler;
    whole.video_vae = vae;
    whole.stage1_latents = directory.path / "whole_stage1.safetensors";
    whole.final_latents = directory.path / "whole.safetensors";
    ltx2::run_generate(whole);

    ltx2::GenerateRequest draft = whole;
    draft.spatial_upscaler = base.spatial_upscaler;
    draft.stop_after_stage1 = true;
    draft.stage1_latents = directory.path / "draft_stage1.safetensors";
    draft.final_latents.clear();
    bool upscaled = false;
    draft.events = [&](const ltx2::GenerateEvent& event) {
        upscaled = upscaled || event.phase == ltx2::Phase::upscale;
    };
    const ltx2::GenerateReport report = ltx2::run_generate(draft);
    KINOMTL_EXPECT(!upscaled && !report.stage1_steps.empty() && report.stage2_steps.empty() &&
                       report.initial_noise.has_value(),
                   label + ": a draft runs stage 1 and no upscale or stage 2");
    KINOMTL_EXPECT(same_latents(draft.stage1_latents, whole.stage1_latents),
                   label + ": a draft's stage-1 latents are the whole run's");

    ltx2::GenerateRequest finish = whole;
    finish.restart = ltx2::GenerateRequest::Restart::stage2;
    finish.restart_latents = draft.stage1_latents;
    finish.stage1_latents.clear();
    finish.final_latents = directory.path / "finished.safetensors";
    ltx2::run_generate(finish);
    KINOMTL_EXPECT(same_latents(finish.final_latents, whole.final_latents),
                   label +
                       ": a draft finished by a stage-2 restart has the whole run's final "
                       "latents");
    if (whole.stage1_sparse_attention.active() || whole.stage2_sparse_attention.active()) {
        ltx2::GenerateRequest dense = whole;
        dense.stage1_sparse_attention = {};
        dense.stage2_sparse_attention = {};
        dense.stage1_latents = directory.path / "dense_stage1.safetensors";
        dense.final_latents = directory.path / "dense.safetensors";
        ltx2::run_generate(dense);
        KINOMTL_EXPECT(!same_latents(dense.final_latents, whole.final_latents),
                       label + ": sparse self-attention changes the final latents");
    }
    if (whole.coherence != ltx2::CoherenceRequest{}) {
        ltx2::GenerateRequest plain = whole;
        plain.coherence = {};
        plain.stage1_latents = directory.path / "plain_stage1.safetensors";
        plain.final_latents = directory.path / "plain.safetensors";
        ltx2::run_generate(plain);
        KINOMTL_EXPECT(!same_latents(plain.stage1_latents, whole.stage1_latents) &&
                           !same_latents(plain.final_latents, whole.final_latents),
                       label + ": temporal coherence changes both stages' latents");
    }

    const auto refusal = [](const ltx2::GenerateRequest& request) {
        try {
            ltx2::run_generate(request);
        } catch (const Error& error) {
            return std::string(error.what());
        }
        return std::string();
    };
    ltx2::GenerateRequest with_final = draft;
    with_final.stage1_latents = directory.path / "again_stage1.safetensors";
    with_final.final_latents = directory.path / "again.safetensors";
    ltx2::GenerateRequest restarted = finish;
    restarted.final_latents = directory.path / "again.safetensors";
    restarted.stop_after_stage1 = true;
    KINOMTL_EXPECT(refusal(with_final).contains("a draft runs no stage 2") &&
                       refusal(restarted).contains("a draft runs stage 1, and a restart starts "
                                                   "after it"),
                   "a draft that asks for final latents, or restarts, is refused");
}

// Temporal coherence on both stages of `base` at 128 by 128, stage 1 from the levels at or below
// 0.99 and stage 2 on every step: each step a stage's window gives a tau records each block's gain,
// 1 or more, and no other step records one; a draft and its stage-2 restart give the whole run's
// latents bit for bit, which differ from the run's without coherence (check_draft). Requests no run
// can take are refused before it starts: a window that holds no step of its stage, the refine's on
// a run of one stage, an even window, a negative strength, and a tau past FP32's range.
void check_coherence(const ltx2::GenerateRequest& base) {
    const test::TemporaryDirectory directory;
    const fs::path upscaler = directory.path / "upscaler.safetensors";
    const fs::path vae = directory.path / "vae.safetensors";
    test::upscaler::write_files(upscaler, vae, test::upscaler::make_model(2027, kSizes.latent));
    ltx2::GenerateRequest coherent = base;
    coherent.coherence.stage1 = {
        .strength = 4.0, .sigma_window = ltx2::parse_sigma_window("0.99:0", ltx2::BandValue::tau)};
    coherent.coherence.stage2 = {.strength = 2.0};
    ltx2::GenerateRequest whole = coherent;
    whole.width = 128;
    whole.height = 128;
    whole.video.clear();
    whole.spatial_upscaler = upscaler;
    whole.video_vae = vae;
    whole.stage1_latents = directory.path / "stage1.safetensors";
    whole.final_latents = directory.path / "final.safetensors";
    const ltx2::GenerateReport report = ltx2::run_generate(whole);
    const auto gains_of = [](const std::vector<ltx2::StepTiming>& steps) {
        std::vector<double> taus;
        bool gained = true;
        for (const ltx2::StepTiming& step : steps) {
            taus.push_back(step.coherence ? step.coherence->tau : 0.0);
            if (step.coherence) {
                gained = gained &&
                         step.coherence->gains.size() == static_cast<std::size_t>(kSizes.blocks) &&
                         std::ranges::all_of(step.coherence->gains,
                                             [](float gain) { return gain >= 1.0f; });
            }
        }
        return std::pair{taus, gained};
    };
    const auto [stage1, stage1_gained] = gains_of(report.stage1_steps);
    const auto [stage2, stage2_gained] = gains_of(report.stage2_steps);
    KINOMTL_EXPECT(stage1 == (std::vector<double>{0, 0, 4, 4, 4, 4, 4, 4}) &&
                       stage2 == (std::vector<double>{2, 2, 2}) && stage1_gained && stage2_gained,
                   "each step a window gives a tau records each block's gain, and no other "
                   "step does");
    check_draft(coherent, 128, 128, "coherent");

    const auto refusal = [&](const std::function<void(ltx2::GenerateRequest&)>& change) {
        ltx2::GenerateRequest request = whole;
        request.stage1_latents = directory.path / "refused_stage1.safetensors";
        request.final_latents = directory.path / "refused.safetensors";
        change(request);
        return test::thrown([&] { ltx2::run_generate(request); });
    };
    KINOMTL_EXPECT(
        refusal([](ltx2::GenerateRequest& r) {
            r.coherence.stage1.sigma_window =
                ltx2::parse_sigma_window("0.2:0.1", ltx2::BandValue::tau);
        }).contains("stage 1's sigma window 0.2:0.1 holds no level a step starts from") &&
            refusal([](ltx2::GenerateRequest& r) {
                r.stages = 1;
                r.spatial_upscaler.clear();
                r.final_latents = r.stage1_latents;
                r.stage1_latents.clear();
            })
                .contains("temporal coherence's stage-2 strength takes stage 2's steps, and a run "
                          "of one stage has none") &&
            refusal([](ltx2::GenerateRequest& r) {
                r.coherence.frames = 8;
            }).contains("an odd number of latent frames from 3") &&
            refusal([](ltx2::GenerateRequest& r) {
                r.coherence.stage2.strength = -1.0;
            }).contains("stage 2's strength, tau, is a finite number from 0") &&
            refusal([](ltx2::GenerateRequest& r) {
                r.coherence.stage2.strength = 1e39;
            }).contains("stage 2's tau at step 1, 1e+39, is past FP32's range"),
        "requests no run can take are refused before it starts");
}

// One stage at `width` by `height`, without the upscaler, which is missing for it, beside the whole
// run twice its size: its latents, in the final station labeled stage 1 and final, are that run's
// stage-1 latents, and a stage-2 restart of them at twice the size gives that run's final
// latents, bit for bit. One stage with a draft's stop, stage-1 latents or a stage-2 restart is
// refused.
void check_single_stage(const ltx2::GenerateRequest& base, std::int64_t width,
                        std::int64_t height) {
    const test::TemporaryDirectory directory;
    const fs::path upscaler = directory.path / "upscaler.safetensors";
    const fs::path vae = directory.path / "vae.safetensors";
    test::upscaler::write_files(upscaler, vae, test::upscaler::make_model(2027, kSizes.latent));

    ltx2::GenerateRequest whole = base;
    whole.width = 2 * width;
    whole.height = 2 * height;
    whole.video.clear();
    whole.spatial_upscaler = upscaler;
    whole.video_vae = vae;
    whole.stage1_latents = directory.path / "whole_stage1.safetensors";
    whole.final_latents = directory.path / "whole.safetensors";
    ltx2::run_generate(whole);

    ltx2::GenerateRequest single = base;
    single.width = width;
    single.height = height;
    single.video.clear();
    single.stages = 1;
    single.stage1_latents.clear();
    single.final_latents = directory.path / "single.safetensors";
    bool upscaled = false;
    single.events = [&](const ltx2::GenerateEvent& event) {
        upscaled = upscaled || event.phase == ltx2::Phase::upscale;
    };
    const ltx2::GenerateReport report = ltx2::run_generate(single);
    KINOMTL_EXPECT(!upscaled && !report.stage1_steps.empty() && report.stage2_steps.empty() &&
                       report.initial_noise.has_value(),
                   "one stage runs stage 1 and no upscale or stage 2");
    KINOMTL_EXPECT(same_latents(single.final_latents, whole.stage1_latents),
                   "one stage's latents are the stage-1 latents of a run twice its size");
    const runtime::SafetensorsFile station(single.final_latents);
    const auto label = [&](const std::string& key) {
        const auto found = station.metadata().find(key);
        return found == station.metadata().end() ? std::string("absent") : found->second;
    };
    KINOMTL_EXPECT(label("stage") == "1" && label("final") == "true",
                   "one stage labels its latents stage 1 and final, not stage " + label("stage") +
                       " and final " + label("final"));

    ltx2::GenerateRequest finish = whole;
    finish.restart = ltx2::GenerateRequest::Restart::stage2;
    finish.restart_latents = single.final_latents;
    finish.stage1_latents.clear();
    finish.final_latents = directory.path / "finished.safetensors";
    ltx2::run_generate(finish);
    KINOMTL_EXPECT(same_latents(finish.final_latents, whole.final_latents),
                   "one stage refined by a stage-2 restart at twice its size has the final latents "
                   "of a run that size");

    const auto refusal = [](const ltx2::GenerateRequest& request) {
        try {
            ltx2::run_generate(request);
        } catch (const Error& error) {
            return std::string(error.what());
        }
        return std::string();
    };
    ltx2::GenerateRequest drafted = single;
    drafted.final_latents = directory.path / "drafted.safetensors";
    drafted.stop_after_stage1 = true;
    ltx2::GenerateRequest staged = single;
    staged.final_latents = directory.path / "staged.safetensors";
    staged.stage1_latents = directory.path / "staged_stage1.safetensors";
    ltx2::GenerateRequest restarted = finish;
    restarted.final_latents = directory.path / "restarted.safetensors";
    restarted.stages = 1;
    ltx2::GenerateRequest off_grid = whole;
    off_grid.height = 96;
    off_grid.stage1_latents.clear();
    off_grid.final_latents = directory.path / "off_grid.safetensors";
    const std::string size_error = refusal(off_grid);
    KINOMTL_EXPECT(
        size_error.contains("multiples of 64"),
        "a two-stage run refuses a half-size draft off the 32-pixel grid: " + size_error);
    KINOMTL_EXPECT(refusal(drafted).contains("a run is one or the other") &&
                       refusal(staged).contains("writes its latents to the final station") &&
                       refusal(restarted).contains("a stage-2 restart runs two stages"),
                   "one stage with a draft's stop, stage-1 latents or a stage-2 restart is "
                   "refused");
}

// Whether two latent stations hold `key` bit for bit.
bool same_tensor(const fs::path& a_path, const fs::path& b_path, const std::string& key) {
    const runtime::SafetensorsFile a(a_path), b(b_path);
    const auto& x = a.tensor(key);
    const auto& y = b.tensor(key);
    return x.shape == y.shape && x.dtype == y.dtype && std::ranges::equal(a.bytes(x), b.bytes(y));
}

// An audio restart of a two-stage run's final latents: one stage at their size that holds their
// video as it is, bit for bit, and generates the audio again, the same at the same seed and other
// audio at another; refused with two stages, beside a frozen video file, and without audio.
void check_audio_restart(const ltx2::GenerateRequest& base, std::int64_t width,
                         std::int64_t height) {
    const test::TemporaryDirectory directory;
    const fs::path upscaler = directory.path / "upscaler.safetensors";
    const fs::path vae = directory.path / "vae.safetensors";
    test::upscaler::write_files(upscaler, vae, test::upscaler::make_model(2027, kSizes.latent));
    ltx2::GenerateRequest whole = base;
    whole.width = 2 * width;
    whole.height = 2 * height;
    whole.video.clear();
    whole.generate_audio = true;
    whole.spatial_upscaler = upscaler;
    whole.video_vae = vae;
    whole.stage1_latents.clear();
    whole.final_latents = directory.path / "whole.safetensors";
    ltx2::run_generate(whole);

    ltx2::GenerateRequest again = whole;
    again.restart = ltx2::GenerateRequest::Restart::audio;
    again.restart_latents = whole.final_latents;
    again.stages = 1;
    again.spatial_upscaler.clear();
    again.seed = whole.seed + 1;
    again.final_latents = directory.path / "again.safetensors";
    ltx2::run_generate(again);
    KINOMTL_EXPECT(same_tensor(again.final_latents, whole.final_latents, "video_latent") &&
                       !same_tensor(again.final_latents, whole.final_latents, "audio_latent"),
                   "an audio restart holds the video bit for bit and generates other audio");
    ltx2::GenerateRequest repeat = again;
    repeat.final_latents = directory.path / "repeat.safetensors";
    ltx2::run_generate(repeat);
    KINOMTL_EXPECT(same_latents(repeat.final_latents, again.final_latents),
                   "an audio restart at the same seed gives the same audio");

    const auto refusal = [](ltx2::GenerateRequest request) {
        try {
            ltx2::run_generate(request);
        } catch (const Error& error) {
            return std::string(error.what());
        }
        return std::string();
    };
    ltx2::GenerateRequest two = again;
    two.stages = 2;
    two.spatial_upscaler = upscaler;
    two.final_latents = directory.path / "two.safetensors";
    ltx2::GenerateRequest file = again;
    file.frozen_video = ltx2::GenerateRequest::FrozenVideo{.path = directory.path / "clip.mp4"};
    file.final_latents = directory.path / "file.safetensors";
    ltx2::GenerateRequest silent = again;
    silent.generate_audio = false;
    silent.final_latents = directory.path / "silent.safetensors";
    KINOMTL_EXPECT(refusal(two).contains("an audio restart is one stage at its video's size") &&
                       refusal(file).contains("a frozen video file is a run of its own") &&
                       refusal(silent).contains("holds a video and generates its audio"),
                   "an audio restart in two stages, beside a frozen video file or without audio "
                   "is refused");
}

// A video restart of a two-stage run's final latents: their audio held in both stages, bit for bit
// in the restart's stage-1 and final latents, while the run generates another video at another
// seed and the same video at the same; in one stage too, and of a draft's stage-1 latents, whose
// audio stage 2 never refined. A clip longer than the saved audio holds
// the audio at its own length, as a chunked run's stitched audio is held. Refused: stage 2's audio
// refined, chunks, no audio, and a station without audio.
void check_video_restart(const ltx2::GenerateRequest& base, std::int64_t width,
                         std::int64_t height) {
    const test::TemporaryDirectory directory;
    const fs::path upscaler = directory.path / "upscaler.safetensors";
    const fs::path vae = directory.path / "vae.safetensors";
    test::upscaler::write_files(upscaler, vae, test::upscaler::make_model(2027, kSizes.latent));
    ltx2::GenerateRequest whole = base;
    whole.width = 2 * width;
    whole.height = 2 * height;
    whole.video.clear();
    whole.generate_audio = true;
    whole.spatial_upscaler = upscaler;
    whole.video_vae = vae;
    whole.stage1_latents.clear();
    whole.final_latents = directory.path / "whole.safetensors";
    ltx2::run_generate(whole);

    ltx2::GenerateRequest again = whole;
    again.restart = ltx2::GenerateRequest::Restart::video;
    again.restart_latents = whole.final_latents;
    again.refiner_audio = ltx2::RefinerAudio::frozen;
    again.seed = whole.seed + 1;
    again.stage1_latents = directory.path / "again_stage1.safetensors";
    again.final_latents = directory.path / "again.safetensors";
    ltx2::run_generate(again);
    KINOMTL_EXPECT(same_tensor(again.stage1_latents, whole.final_latents, "audio_latent") &&
                       same_tensor(again.final_latents, whole.final_latents, "audio_latent") &&
                       !same_tensor(again.final_latents, whole.final_latents, "video_latent"),
                   "a video restart holds the audio bit for bit through both stages and generates "
                   "another video");
    ltx2::GenerateRequest repeat = again;
    repeat.stage1_latents.clear();
    repeat.final_latents = directory.path / "repeat.safetensors";
    ltx2::run_generate(repeat);
    KINOMTL_EXPECT(same_latents(repeat.final_latents, again.final_latents),
                   "a video restart at the same seed gives the same video");

    ltx2::GenerateRequest one = again;
    one.stages = 1;
    one.width = width;
    one.height = height;
    one.spatial_upscaler.clear();
    one.stage1_latents.clear();
    one.final_latents = directory.path / "one.safetensors";
    ltx2::run_generate(one);
    KINOMTL_EXPECT(same_tensor(one.final_latents, whole.final_latents, "audio_latent"),
                   "a video restart of one stage holds the audio bit for bit");

    // A draft's stage-1 latents, whose audio stage 2 never refined: held as they are.
    ltx2::GenerateRequest draft = whole;
    draft.stop_after_stage1 = true;
    draft.final_latents.clear();
    draft.stage1_latents = directory.path / "draft_stage1.safetensors";
    ltx2::run_generate(draft);
    ltx2::GenerateRequest drafted = one;
    drafted.restart_latents = draft.stage1_latents;
    drafted.restart_latent_stage = 1;
    drafted.final_latents = directory.path / "drafted.safetensors";
    ltx2::run_generate(drafted);
    KINOMTL_EXPECT(same_tensor(drafted.final_latents, draft.stage1_latents, "audio_latent") &&
                       !same_tensor(draft.stage1_latents, whole.final_latents, "audio_latent"),
                   "a video restart of stage-1 latents holds stage 1's audio bit for bit");

    // Eight frames more than the saved run's: a third more audio latents than the station holds.
    ltx2::GenerateRequest longer = one;
    longer.frames = whole.frames + 8;
    longer.final_latents = directory.path / "longer.safetensors";
    ltx2::run_generate(longer);
    KINOMTL_EXPECT(same_tensor(longer.final_latents, whole.final_latents, "audio_latent"),
                   "a clip longer than the saved audio holds that audio at its own length");

    const auto refusal = [](ltx2::GenerateRequest request) {
        try {
            ltx2::run_generate(request);
        } catch (const Error& error) {
            return std::string(error.what());
        }
        return std::string();
    };
    ltx2::GenerateRequest refined = again;
    refined.refiner_audio = ltx2::RefinerAudio::refined;
    refined.stage1_latents.clear();
    refined.final_latents = directory.path / "refined.safetensors";
    ltx2::GenerateRequest chunked = one;
    chunked.chunks = ltx2::GenerateRequest::Chunks{.frames = 9, .carry_frames = 1};
    chunked.final_latents = directory.path / "chunked.safetensors";
    ltx2::GenerateRequest silent = one;
    silent.generate_audio = false;
    silent.final_latents = directory.path / "silent.safetensors";
    ltx2::GenerateRequest mute = whole;
    mute.generate_audio = false;
    mute.final_latents = directory.path / "mute.safetensors";
    ltx2::run_generate(mute);
    ltx2::GenerateRequest unheld = one;
    unheld.restart_latents = mute.final_latents;
    unheld.final_latents = directory.path / "unheld.safetensors";
    KINOMTL_EXPECT(refusal(refined).contains("holds its audio in stage 2 too") &&
                       refusal(chunked).contains("holds its audio whole") &&
                       refusal(silent).contains("holds an audio and generates its video") &&
                       refusal(unheld).contains("no audio_latent tensor"),
                   "a video restart with stage 2's audio refined, in chunks, without audio or of "
                   "latents without audio is refused");
}

// A chunked run whose seam advance is not a whole number of audio latent frames: 33 frames in
// chunks of 25 carrying 17 at 24 fps advance 8 frames at the seam, 8.33 audio latent frames, and
// their audio 9. The run warns of it before it denoises, and its stitched audio holds 36 latent
// frames, not the clip's 35. A video restart holds that audio whole and saves it so, and the
// restarts of its bundle read the audio at the station's length: a decode restart, which saves it
// again bit for bit, and a stage-2 restart at twice the size. A station of another frame rate in
// its place, or one that records no rate and holds other than the clip's length, is refused.
void check_held_audio_length(const ltx2::GenerateRequest& base) {
    const test::TemporaryDirectory directory;
    const fs::path upscaler = directory.path / "upscaler.safetensors";
    const fs::path vae = directory.path / "vae.safetensors";
    test::upscaler::write_files(upscaler, vae, test::upscaler::make_model(2027, kSizes.latent));
    ltx2::GenerateRequest chunked = base;
    chunked.width = chunked.height = 64;
    chunked.video.clear();
    chunked.generate_audio = true;
    chunked.stages = 1;
    chunked.stage1_sigmas = {1.0f, 0.0f};
    chunked.frames = 33;
    chunked.chunks =
        ltx2::GenerateRequest::Chunks{.frames = 25, .carry_frames = 17, .blend_frames = 17};
    chunked.stage1_latents.clear();
    chunked.final_latents = directory.path / "chunked.safetensors";
    std::vector<std::string> warnings;
    chunked.events = [&warnings](const ltx2::GenerateEvent& event) {
        if (event.kind == Kind::warning) {
            warnings.emplace_back(event.message);
        }
    };
    ltx2::run_generate(chunked);
    const auto audio_rows = [](const fs::path& path) {
        return runtime::SafetensorsFile(path).tensor("audio_latent").shape[2];
    };
    KINOMTL_EXPECT(audio_rows(chunked.final_latents) == 36 &&
                       ltx2::audio_latent_frames(33, 24.0) == 35 && warnings.size() == 1 &&
                       warnings.front().starts_with(
                           "the chunks' audio slips against their video at the seam: each "
                           "chunk's window advances 8 frames, 8.33 audio latent frames at 24 fps, "
                           "and its audio 9"),
                   "a chunked run whose seam is not whole warns, and its stitched audio holds 36 "
                   "latent frames: " +
                       (warnings.empty() ? std::string("no warning") : warnings.front()));

    ltx2::GenerateRequest held = chunked;
    held.events = nullptr;
    held.chunks.reset();
    held.restart = ltx2::GenerateRequest::Restart::video;
    held.restart_latents = chunked.final_latents;
    held.restart_latent_stage = 1;
    held.seed = chunked.seed + 1;
    held.final_latents = directory.path / "held.safetensors";
    ltx2::run_generate(held);
    KINOMTL_EXPECT(same_tensor(held.final_latents, chunked.final_latents, "audio_latent"),
                   "a video restart holds and saves the chunked run's 36 audio latent frames");

    ltx2::GenerateRequest decode = held;
    decode.restart = ltx2::GenerateRequest::Restart::decode;
    decode.restart_latents = held.final_latents;
    decode.text_conditioning.clear();
    decode.final_latents = directory.path / "decoded.safetensors";
    const std::string decoded = test::thrown([&] { ltx2::run_generate(decode); });
    ltx2::GenerateRequest refine = held;
    refine.restart = ltx2::GenerateRequest::Restart::stage2;
    refine.restart_latents = held.final_latents;
    refine.width = refine.height = 128;
    refine.stages = 2;
    refine.spatial_upscaler = upscaler;
    refine.video_vae = vae;
    refine.final_latents = directory.path / "refined.safetensors";
    const std::string refined = test::thrown([&] { ltx2::run_generate(refine); });
    KINOMTL_EXPECT(decoded == "none" && refined == "none" &&
                       same_tensor(decode.final_latents, held.final_latents, "audio_latent") &&
                       audio_rows(refine.final_latents) == 36,
                   "the video restart's decode and stage-2 restart read its 36 audio latent "
                   "frames: " +
                       decoded + "; " + refined);

    // A station of the same video made at 30 fps, whose 28 audio latent frames cover 33 frames
    // at that rate, supplied in place of the bundle's: its audio is on another clock, and both
    // restarts refuse it, as they refuse a station that records no rate and holds other than the
    // clip's 35, as another tool's can.
    ltx2::GenerateRequest faster = chunked;
    faster.events = nullptr;
    faster.chunks.reset();
    faster.frame_rate = {30, 1};
    faster.final_latents = directory.path / "at30.safetensors";
    ltx2::run_generate(faster);
    const runtime::SafetensorsFile saved(held.final_latents);
    std::vector<runtime::TensorData> tensors;
    for (const char* name : {"video_latent", "audio_latent"}) {
        const runtime::TensorInfo& info = saved.tensor(name);
        tensors.push_back({name, info.dtype, info.shape, saved.bytes(info)});
    }
    const fs::path unrated = directory.path / "unrated.safetensors";
    runtime::write_safetensors(unrated, nullptr, tensors);
    const auto restarted = [&](ltx2::GenerateRequest request, const fs::path& latents,
                               const char* name) {
        request.restart_latents = latents;
        request.final_latents = directory.path / name;
        return test::thrown([&] { ltx2::run_generate(request); });
    };
    const std::string clock =
        "' audio_latent is [1, 8, 28, 16], made at 30/1 fps, not the "
        "run's [1, 8, 35, 16] at 24/1 fps";
    const std::string foreign_decode =
        restarted(decode, faster.final_latents, "foreign.safetensors");
    const std::string foreign_refine =
        restarted(refine, faster.final_latents, "foreign_refined.safetensors");
    const std::string unrated_decode = restarted(decode, unrated, "unrated_decoded.safetensors");
    KINOMTL_EXPECT(audio_rows(faster.final_latents) == 28 && foreign_decode.contains(clock) &&
                       foreign_refine.contains(clock) &&
                       unrated_decode.contains(
                           "' audio_latent is [1, 8, 36, 16], not the run's [1, 8, 35, 16]"),
                   "a station made at 30 fps, or one that records no rate, refused at a 24 fps "
                   "run's restart: " +
                       foreign_decode + "; " + foreign_refine + "; " + unrated_decode);
}

// A WAV of 16-bit PCM, `samples` interleaved over `channels` at `rate`, written byte by byte.
fs::path write_pcm_wav(const fs::path& path, const std::vector<std::int16_t>& samples, int channels,
                       int rate) {
    std::string bytes;
    const auto put = [&bytes](std::uint32_t value, int count) {
        for (int i = 0; i < count; ++i) {
            bytes.push_back(static_cast<char>((value >> (8 * i)) & 0xFFu));
        }
    };
    const auto data = static_cast<std::uint32_t>(samples.size() * 2);
    const auto frame_bytes = static_cast<std::uint32_t>(channels * 2);
    bytes += "RIFF";
    put(36 + data, 4);
    bytes += "WAVEfmt ";
    put(16, 4);
    put(1, 2);
    put(static_cast<std::uint32_t>(channels), 2);
    put(static_cast<std::uint32_t>(rate), 4);
    put(static_cast<std::uint32_t>(rate) * frame_bytes, 4);
    put(frame_bytes, 2);
    put(16, 2);
    bytes += "data";
    put(data, 4);
    for (const std::int16_t sample : samples) {
        put(static_cast<std::uint16_t>(sample), 2);
    }
    std::ofstream(path, std::ios::binary) << bytes;
    return path;
}

// A run of a frozen audio file: the file's samples read and encoded by the audio VAE's encoder (a
// small one whose latent is the transformer's 8 channels of 16 bins), its first frames held in
// both stages, bit for bit the encoder's latent of those samples, beside a video another seed
// draws anew; the MP4's sound and the WAV the samples as read, and no audio decoded. Refused: a
// restart, a frozen video beside it, chunks, stage 2's audio refined, three channels, and samples
// whose latent is shorter than the clip's.
void check_frozen_audio(const ltx2::GenerateRequest& base, const fs::path& directory) {
    ltx2::AudioEncoderConfig small = ltx2::AudioEncoderConfig::ltx();
    small.base_channels = 8;
    small.res_blocks = 1;
    const test::audio_encoder::Model model = test::audio_encoder::make_model(small, 3031);
    const fs::path audio_vae = directory / "frozen_audio_vae.safetensors";
    test::audio_encoder::write_checkpoint(audio_vae, model);
    // Two seconds of stereo at 44.1 kHz: a tone on each side with a little noise.
    constexpr int kRate = 44100;
    constexpr std::int64_t kFileFrames = 2 * kRate;
    std::vector<std::int16_t> pcm(static_cast<std::size_t>(kFileFrames) * 2);
    const std::vector<_Float16> noise = test::normal_f16(pcm.size(), 0.0f, 0.02f, 41);
    for (std::size_t i = 0; i < pcm.size(); ++i) {
        const double t = static_cast<double>(i / 2) / kRate;
        const double tone = 0.25 * std::sin(2.0 * 3.14159265358979 * (i % 2 ? 660.0 : 440.0) * t);
        pcm[i] = static_cast<std::int16_t>(
            std::lround(32767.0 * (tone + static_cast<double>(noise[i]))));
    }
    const fs::path wav = write_pcm_wav(directory / "frozen_voice.wav", pcm, 2, kRate);
    // 17 frames at 24 fps last 31237.5 samples at 44.1 kHz, rounded up; they take 18 latents.
    constexpr std::int64_t kSamples = 31238;
    constexpr std::int64_t kTokens = 18;

    // The encoder's latent of those samples, channels first as a station holds it.
    std::vector<_Float16> expected(static_cast<std::size_t>(kTokens) * 128);
    {
        runtime::Gpu gpu;
        const runtime::SafetensorsFile file(audio_vae);
        const ltx2::AudioEncoderConfig config = ltx2::AudioEncoderConfig::ltx(file);
        ltx2::AudioEncoder encoder(gpu, file, config, {});
        std::vector<float> samples(static_cast<std::size_t>(kSamples) * 2);
        for (std::size_t i = 0; i < samples.size(); ++i) {
            samples[i] = static_cast<float>(pcm[i]) / 32768.0f;
        }
        const runtime::Buffer waveform = test::upload(gpu, samples, "frozen audio samples");
        const std::int64_t frames =
            config.latent_frames(config.mel_frames(config.resampled_frames(kSamples, kRate)));
        const runtime::Buffer latent =
            test::shared(gpu, static_cast<std::size_t>(frames) * 128 * 2, "frozen audio latent");
        encoder.encode(runtime::view(waveform, runtime::DType::f32, {kSamples, 2}), kRate,
                       runtime::view(latent, runtime::DType::f16, {frames, 128}));
        KINOMTL_EXPECT(frames >= kTokens, "the samples encode at least the clip's latents");
        for (std::int64_t t = 0; t < kTokens; ++t) {
            for (std::int64_t c = 0; c < 8; ++c) {
                for (std::int64_t m = 0; m < 16; ++m) {
                    expected[static_cast<std::size_t>((c * kTokens + t) * 16 + m)] =
                        latent.bytes().load<_Float16>(
                            static_cast<std::size_t>(t * 128 + c * 16 + m));
                }
            }
        }
    }
    const auto held_audio = [&](const fs::path& path) {
        const runtime::SafetensorsFile station(path);
        const auto& audio = station.tensor("audio_latent");
        return audio.shape == std::vector<std::int64_t>({1, 8, kTokens, 16}) &&
               audio.dtype == runtime::DType::f16 &&
               std::ranges::equal(station.bytes(audio), std::as_bytes(std::span(expected)));
    };

    // One stage, its MP4 and WAV: the sound the file's samples. The checkpoint has no conv video
    // decoder, so the MP4's frames are the small diffusion decoder's.
    const fs::path diffusion_vae = directory / "frozen_audio_diffusion_vae.safetensors";
    test::diffusion_vae::write_model(diffusion_vae, 7, {}, kSizes.latent);
    ltx2::GenerateRequest held = base;
    held.video_vae = diffusion_vae;
    held.video_decoder = ltx2::VideoDecoderKind::diffusion;
    held.frames = 17;
    held.stages = 1;
    held.generate_audio = true;
    held.spatial_upscaler.clear();
    held.audio_vae = audio_vae;
    held.frozen_audio = ltx2::GenerateRequest::FrozenAudio{
        .path = wav, .samples = kSamples, .sample_rate = kRate, .channels = 2};
    held.stage1_latents.clear();
    held.video = directory / "frozen_audio.mp4";
    held.wav = directory / "frozen_audio.wav";
    held.final_latents = directory / "frozen_audio_run.safetensors";
    std::vector<ltx2::Phase> phases;
    held.events = [&phases](const ltx2::GenerateEvent& event) {
        if (event.kind == Kind::started) {
            phases.push_back(event.phase);
        }
    };
    ltx2::run_generate(held);
    KINOMTL_EXPECT(held_audio(held.final_latents),
                   "the run's audio latent is the encoder's latent of the file's samples, bit for "
                   "bit");
    const auto saw = [&phases](ltx2::Phase phase) {
        return std::ranges::find(phases, phase) != phases.end();
    };
    KINOMTL_EXPECT(saw(ltx2::Phase::encode_audio) && saw(ltx2::Phase::decode_video) &&
                       !saw(ltx2::Phase::decode_audio),
                   "the sound encoded, the video decoded, and no audio decoded");
    // The sound the MP4 and the WAV carry: the samples as read, as long as the clip.
    for (const fs::path& path : {held.video, held.wav}) {
        const media::AudioInfo info =
            media::probe_audio(path, std::numeric_limits<double>::infinity());
        std::vector<float> read(static_cast<std::size_t>(info.frames * info.channels));
        if (info.frames > 0) {
            media::read_audio(path, info.frames, read);
        }
        bool same = info.sample_rate == kRate && info.channels == 2 && info.frames > 0 &&
                    info.frames <= kSamples && kSamples - info.frames <= 1;
        for (std::size_t i = 0; same && i < read.size(); ++i) {
            same = read[i] == static_cast<float>(pcm[i]) / 32768.0f;
        }
        KINOMTL_EXPECT(same, path.filename().string() + " holds the file's samples as read: " +
                                 std::to_string(info.frames) + " frames at " +
                                 std::to_string(info.sample_rate) + " Hz");
    }

    // Two stages: the audio held through both, beside another video at another seed.
    const fs::path upscaler = directory / "frozen_audio_upscaler.safetensors";
    const fs::path vae = directory / "frozen_audio_upscaler_vae.safetensors";
    test::upscaler::write_files(upscaler, vae, test::upscaler::make_model(2027, kSizes.latent));
    ltx2::GenerateRequest two = held;
    two.events = nullptr;
    two.video_decoder = ltx2::VideoDecoderKind::conv;
    two.stages = 2;
    two.width = 128;
    two.height = 128;
    two.spatial_upscaler = upscaler;
    two.video_vae = vae;
    two.refiner_audio = ltx2::RefinerAudio::frozen;
    two.video.clear();
    two.wav.clear();
    two.stage1_latents = directory / "frozen_audio_two_stage1.safetensors";
    two.final_latents = directory / "frozen_audio_two.safetensors";
    ltx2::run_generate(two);
    ltx2::GenerateRequest reseeded = two;
    reseeded.seed = two.seed + 1;
    reseeded.stage1_latents.clear();
    reseeded.final_latents = directory / "frozen_audio_reseeded.safetensors";
    ltx2::run_generate(reseeded);
    KINOMTL_EXPECT(held_audio(two.stage1_latents) && held_audio(two.final_latents) &&
                       held_audio(reseeded.final_latents) &&
                       !same_tensor(reseeded.final_latents, two.final_latents, "video_latent"),
                   "two stages hold the audio, and another seed draws another video beside it");

    const auto refused = [&](ltx2::GenerateRequest request, std::string_view saying,
                             const std::string& what) {
        request.events = nullptr;
        request.video = directory / "frozen_audio_refused.mp4";
        request.wav.clear();
        request.final_latents = directory / "frozen_audio_refused.safetensors";
        const Outcome outcome = run(request, [](const ltx2::GenerateEvent&) { return false; });
        KINOMTL_EXPECT(outcome.error.find(saying) != std::string::npos,
                       what + " is refused, saying " + std::string(saying) + ": " + outcome.error);
    };
    auto restarted = held;
    restarted.restart = ltx2::GenerateRequest::Restart::video;
    restarted.restart_latents = held.final_latents;
    refused(restarted, "a frozen audio file is a run of its own", "a frozen audio file's restart");
    auto beside = held;
    beside.frozen_video = ltx2::GenerateRequest::FrozenVideo{.path = directory / "clip.mp4"};
    refused(beside, "a frozen audio file is a run of its own", "a frozen video beside it");
    auto chunked = held;
    chunked.chunks = ltx2::GenerateRequest::Chunks{.frames = 9, .carry_frames = 1};
    refused(chunked, "holds its audio whole", "a frozen audio file in chunks");
    auto refined = two;
    refined.refiner_audio = ltx2::RefinerAudio::refined;
    refined.stage1_latents.clear();
    refused(refined, "holds its audio in stage 2 too", "stage 2's audio refined");
    auto surround = held;
    surround.frozen_audio->channels = 3;
    refused(surround, "one or two channels", "three channels");
    auto brief = held;
    brief.frozen_audio->samples = 2000;
    refused(brief, "encode 2 audio latents, fewer than the 18", "samples too few for the clip");
}

// Two seeds' drafts sharing their text conditioning, beside a run of the second seed alone.
void check_shared_text(const ltx2::GenerateRequest& base) {
    const test::TemporaryDirectory directory;
    ltx2::GenerateRequest draft = base;
    draft.width = draft.height = 128;
    draft.video.clear();
    draft.stop_after_stage1 = true;
    ltx2::SharedConditioning shared;
    std::vector<std::string> loads;  // the text phases a run starts
    const auto run_seed = [&](std::uint64_t seed, ltx2::SharedConditioning* with,
                              const char* name) {
        ltx2::GenerateRequest request = draft;
        request.seed = seed;
        request.shared = with;
        request.stage1_latents = directory.path / name;
        loads.clear();
        request.events = [&loads](const ltx2::GenerateEvent& event) {
            if (event.kind == Kind::started && event.phase == ltx2::Phase::load_text) {
                loads.emplace_back(event.name);
            }
        };
        ltx2::run_generate(request);
        return request.stage1_latents;
    };
    run_seed(1, &shared, "first.safetensors");
    const std::vector<std::string> read = {"LTX-2: load text conditioning"};
    const bool kept = shared.text.has_value() && loads == read;
    const fs::path second = run_seed(2, &shared, "second.safetensors");
    const std::vector<std::string> uploaded = {"LTX-2: shared text conditioning"};
    const bool reused = loads == uploaded;
    const fs::path alone = run_seed(2, nullptr, "alone.safetensors");
    KINOMTL_EXPECT(kept && reused && same_latents(second, alone),
                   "the first seed keeps its text conditioning, the next uploads it, and its "
                   "latents are its own seed's");
}

void check_predicted_duration(const ltx2::GenerateRequest& base) {
    const test::TemporaryDirectory directory;
    const test::DurationHeadFixture head =
        test::make_duration_head({kSizes.video, kSizes.audio, 32, 4, 24}, 11);
    const std::vector<runtime::TensorData> tensors = test::duration_tensors(head, "duration_head.");
    const fs::path file = test::write_duration_head(directory, "head.safetensors", tensors);
    ltx2::SharedConditioning shared;
    ltx2::GenerateRequest request = base;
    request.shared = &shared;
    std::vector<std::string> phases;
    std::optional<ltx2::DurationReport> ended;
    request.events = [&](const ltx2::GenerateEvent& event) {
        if (event.kind == Kind::started) {
            phases.emplace_back(event.name);
        } else if (event.kind == Kind::ended && event.phase == ltx2::Phase::predict_duration &&
                   event.duration != nullptr) {
            ended = *event.duration;
        }
    };
    // 0.1 to 0.4 s at 24 fps: 2 to 10 frames, so 1 or 9 on the grid.
    const ltx2::DurationReport report = ltx2::predict_duration(request, {file, 0.1, 0.4});

    runtime::Gpu gpu;
    const ltx2::TextConditioning text = ltx2::read_text_conditioning(
        gpu, runtime::SafetensorsFile(base.text_conditioning), kSizes.video, kSizes.audio);
    const runtime::SafetensorsFile head_file(file);
    const kernels::ProductKernels products(gpu);
    ltx2::DurationHead model(gpu, products, head_file);
    const ltx2::DurationPrediction direct =
        model.predict(runtime::view(text.video, runtime::DType::f16, {text.rows, kSizes.video}),
                      runtime::view(text.audio, runtime::DType::f16, {text.rows, kSizes.audio}));
    const ltx2::DurationFrames frames =
        ltx2::duration_frames(direct.seconds, base.frame_rate, {0.1, 0.4});
    KINOMTL_EXPECT(report.log_seconds == direct.log_seconds && report.seconds == direct.seconds &&
                       report.frames == frames.frames && report.clamped == frames.clamped &&
                       report.min_seconds == 0.1 && report.max_seconds == 0.4 &&
                       report.head == file.string() && ended && ended->frames == report.frames,
                   "the head's prediction for the station, its frames within the bounds, reported "
                   "as the phase ends");
    KINOMTL_EXPECT(phases == std::vector<std::string>(
                                 {"LTX-2: load text conditioning", "LTX-2: predict duration"}) &&
                       shared.text.has_value(),
                   "the station read and kept, then the prediction");

    ltx2::GenerateRequest run = base;
    run.shared = &shared;
    run.frames = report.frames;
    run.width = run.height = 128;
    run.video.clear();
    run.stop_after_stage1 = true;
    run.stage1_latents = directory.path / "auto_stage1.safetensors";
    std::vector<std::string> loads;
    run.events = [&loads](const ltx2::GenerateEvent& event) {
        if (event.kind == Kind::started && event.phase == ltx2::Phase::load_text) {
            loads.emplace_back(event.name);
        }
    };
    ltx2::run_generate(run);
    const runtime::SafetensorsFile latents(run.stage1_latents);
    const ltx2::VideoLatentShape shape = ltx2::video_latent_shape(report.frames, 64, 64);
    KINOMTL_EXPECT(loads == std::vector<std::string>({"LTX-2: shared text conditioning"}) &&
                       latents.tensor("video_latent").shape[2] == shape.frames,
                   "the run after it uploads the kept text and renders the predicted frames");

    ltx2::GenerateRequest unkept = base;
    KINOMTL_EXPECT(test::thrown([&] {
                       (void)ltx2::predict_duration(unkept, {file});
                   }).contains("keeps its text conditioning for the run that follows"),
                   "a prediction whose text is not kept is refused");
    ltx2::GenerateRequest restart = request;
    restart.restart = ltx2::GenerateRequest::Restart::stage2;
    KINOMTL_EXPECT(test::thrown([&] {
                       (void)ltx2::predict_duration(restart, {file});
                   }).contains("a restart takes the frames its run recorded"),
                   "a restart's prediction is refused");
    const test::DurationHeadFixture wide =
        test::make_duration_head({kSizes.video + 8, kSizes.audio, 32, 4, 24}, 12);
    const std::vector<runtime::TensorData> wide_tensors =
        test::duration_tensors(wide, "duration_head.");
    const fs::path wide_file =
        test::write_duration_head(directory, "wide.safetensors", wide_tensors);
    KINOMTL_EXPECT(
        test::thrown([&] { (void)ltx2::predict_duration(request, {wide_file}); })
            .contains("the duration head takes streams " + std::to_string(kSizes.video + 8) +
                      " and " + std::to_string(kSizes.audio) + " wide"),
        "a head of other widths is refused");
}

runtime::TensorView rows(std::vector<_Float16>& values, std::int64_t width) {
    const std::int64_t shape[] = {kContext, width};
    return runtime::TensorView::dense(runtime::DType::f16, shape, 0,
                                      runtime::HostBytes(std::as_bytes(std::span(values))));
}

// Chunk prompts no chunk takes: chunk k > 0 takes prompt min(k, P), so a clip of N chunks takes its
// first N - 1 at most, and the run reads or encodes those alone and warns about the rest. Two
// chunks from a station that holds chunk prompt 1 alone read it and need no text encoder for chunk
// prompt 2, and one chunk reads neither.
void check_unreached_chunk_prompts(const ltx2::GenerateRequest& base) {
    const test::TemporaryDirectory directory;
    std::vector<_Float16> video =
        test::normal_f16(static_cast<std::size_t>(kContext * kSizes.video), 0.0f, 1.0f, 51);
    std::vector<_Float16> audio =
        test::normal_f16(static_cast<std::size_t>(kContext * kSizes.audio), 0.0f, 1.0f, 52);
    const std::string prefix = ltx2::chunk_prompt_prefix(1);
    const std::vector<std::int32_t> mask(static_cast<std::size_t>(kContext), 1);
    const runtime::TensorData extra[] = {
        {prefix + "video_encoding",
         runtime::DType::f16,
         {1, kContext, kSizes.video},
         test::as_bytes(video)},
        {prefix + "audio_encoding",
         runtime::DType::f16,
         {1, kContext, kSizes.audio},
         test::as_bytes(audio)},
        {prefix + "attention_mask", runtime::DType::i32, {1, kContext}, test::as_bytes(mask)}};
    const fs::path station = directory.path / "chunked_text.safetensors";
    ltx2::write_text_station(station, nullptr, rows(video, kSizes.video), rows(audio, kSizes.audio),
                             "a paper boat", ltx2::ModelGeneration::ltx25, {}, extra,
                             {{"chunk_prompt_1", "the boat drifts"}});
    ltx2::GenerateRequest request = base;
    request.text_conditioning = station;
    request.width = request.height = 128;
    request.video.clear();
    request.generate_audio = false;
    request.stop_after_stage1 = true;
    request.chunks =
        ltx2::GenerateRequest::Chunks{.frames = 25,
                                      .carry_frames = 17,
                                      .blend_frames = 17,
                                      .prompts = {"the boat drifts", "the boat sinks"}};
    std::vector<std::string> texts, warnings;
    request.events = [&](const ltx2::GenerateEvent& event) {
        if (event.kind == Kind::started &&
            (event.phase == ltx2::Phase::load_text || event.phase == ltx2::Phase::encode_prompt)) {
            texts.emplace_back(event.name);
        } else if (event.kind == Kind::warning) {
            warnings.emplace_back(event.message);
        }
    };
    // 33 frames in chunks of 25 carrying 17: two chunks, the second taking chunk prompt 1.
    request.frames = 33;
    request.stage1_latents = directory.path / "two_stage1.safetensors";
    const std::string two = test::thrown([&] { ltx2::run_generate(request); });
    const std::vector<std::string> two_texts = {"LTX-2: load text conditioning",
                                                "LTX-2: load chunk prompt 1"};
    const std::vector<std::string> two_warnings = {
        "the clip runs as 2 chunks, which take the run's prompt and chunk prompt 1: chunk prompt "
        "2 reaches no chunk and is neither read nor encoded"};
    KINOMTL_EXPECT(two == "none" && texts == two_texts && warnings == two_warnings,
                   "two chunks read chunk prompt 1 alone and warn about chunk prompt 2: " + two);
    // 25 frames: one chunk, which takes the run's prompt alone.
    texts.clear();
    warnings.clear();
    request.frames = 25;
    request.stage1_latents = directory.path / "one_stage1.safetensors";
    const std::string one = test::thrown([&] { ltx2::run_generate(request); });
    const std::vector<std::string> one_texts = {"LTX-2: load text conditioning"};
    const std::vector<std::string> one_warnings = {
        "the clip runs as one chunk, which takes the run's prompt: chunk prompts 1 to 2 reach no "
        "chunk and are neither read nor encoded"};
    KINOMTL_EXPECT(one == "none" && texts == one_texts && warnings == one_warnings,
                   "one chunk reads no chunk prompt and warns about both: " + one);
}

}  // namespace

// An 8 x 8 EXR, every sample `value` but the first, which is `first`.
fs::path write_plate(const fs::path& path, float value, float first) {
    std::vector<_Float16> rows(8 * 8 * 3, static_cast<_Float16>(value));
    rows[0] = static_cast<_Float16>(first);
    KINOMTL_EXPECT(media::write_exr(path, std::as_bytes(std::span(rows)), 8, 8,
                                    media::kRec709Chromaticities, "Linear sRGB")
                       .empty(),
                   "the plate is written");
    return path;
}

void check_hdr(const ltx2::GenerateRequest& base, const fs::path& directory) {
    const fs::path dim = write_plate(directory / "dim.exr", 0.5f, 0.9f);
    const fs::path broken = write_plate(directory / "broken.exr", 2.0f, std::nanf(""));
    const fs::path over = write_plate(directory / "over.exr", 0.5f, 1.5f);
    const auto refused = [](const ltx2::GenerateRequest& request, std::string_view saying,
                            const std::string& what) {
        const Outcome outcome = run(request, [](const ltx2::GenerateEvent&) { return false; });
        KINOMTL_EXPECT(outcome.error.find(saying) != std::string::npos,
                       what + " is refused, saying " + std::string(saying) + ": " + outcome.error);
    };
    auto hdr = base;
    hdr.hdr = ltx2::HdrAuthoring::srgb_linear;
    hdr.video = directory / "hdr.mp4";
    hdr.exr_frames = directory / "hdr_exr";
    refused(hdr, "native HDR is image-to-video from an EXR on frame 0",
            "an HDR run without images");
    hdr.images = {{dim, 0, 1.0, 1.0}};
    auto pngs = hdr;
    pngs.vae_frames = directory / "hdr_pngs";
    refused(pngs, "PNG frames would show an HDR run's codes as SDR", "an HDR run with PNG frames");
    auto bare = hdr;
    bare.exr_frames.clear();
    refused(bare, "writes its EXR frames too", "an HDR run's MP4 without its EXR frames");
    auto sdr = base;
    sdr.exr_frames = directory / "sdr_exr";
    refused(sdr, "EXR and HEIC frames are an HDR run's", "an SDR run with EXR frames");
    auto exr_in_sdr = base;
    exr_in_sdr.images = {{dim, 0, 1.0, 1.0}};
    refused(exr_in_sdr, "an EXR image condition needs an HDR run", "an EXR in an SDR run");
    auto nan = hdr;
    nan.images = {{broken, 0, 1.0, 1.0}};
    refused(nan, "samples must all be finite", "an EXR with a NaN sample");
    auto codes = hdr;
    codes.hdr = ltx2::HdrAuthoring::acescct;
    codes.images = {{over, 0, 1.0, 1.0}};
    refused(codes, "ACEScct EXR codes must be in [0, 1]", "ACEScct codes above 1");
    const Outcome warned =
        run(hdr, [](const ltx2::GenerateEvent& event) { return event.kind == Kind::warning; });
    KINOMTL_EXPECT(warned.canceled && std::ranges::any_of(warned.events,
                                                          [](const Seen& seen) {
                                                              return seen.kind == Kind::warning;
                                                          }),
                   "an EXR with nothing above SDR white warns, and the run goes on to its stop" +
                       (warned.error.empty() ? "" : ": " + warned.error));
}

// An SDR clip of `frames` frames of `width` x `height` through KinoMTL's own writer, each frame a
// different pattern of gradients.
fs::path write_clip(const fs::path& path, std::int64_t frames, std::int64_t width,
                    std::int64_t height, double phase_shift = 0.0) {
    runtime::Gpu gpu;
    const auto count = static_cast<std::size_t>(frames * width * height * 3);
    runtime::Buffer buffer = gpu.new_buffer(count * 2, runtime::Storage::shared,
                                            runtime::Residency::activations, "clip frames");
    std::size_t i = 0;
    for (std::int64_t f = 0; f < frames; ++f) {
        for (std::int64_t y = 0; y < height; ++y) {
            for (std::int64_t x = 0; x < width; ++x) {
                for (std::int64_t c = 0; c < 3; ++c) {
                    const double phase = phase_shift + 0.37 * static_cast<double>(f) +
                                         0.011 * static_cast<double>(x) +
                                         0.017 * static_cast<double>(y) +
                                         0.29 * static_cast<double>(c);
                    const double value = 2.0 * (phase - std::floor(phase)) - 1.0;
                    buffer.bytes().store<_Float16>(i++, static_cast<_Float16>(0.8 * value));
                }
            }
        }
    }
    media::VideoWriter writer(gpu, path, nullptr, width, height, {24, 1});
    writer.append(runtime::view(buffer, runtime::DType::f16, {frames, height, width, 3}));
    writer.finish();
    return path;
}

// Reconstruct a later chunk's input with a fractional guide starting at zero in the noisy
// stream. The normal stream resumes after the first chunk's draw, and its already-generated
// overlapping frames are held beside the matching window of the clean full-clip guide.
void check_chunked_reference(ltx2::GenerateRequest request, const fs::path& clip,
                             const fs::path& vae, const fs::path& directory) {
    request.video.clear();
    request.stage1_latents.clear();
    request.width = request.height = 64;
    request.frames = 41;
    request.frame_rate = {24, 1};
    request.stages = 1;
    request.stage1_sigmas = {0.5f, 0.0f};
    request.stage1_sampler = Sampler::euler;
    request.generate_audio = false;
    request.noise_backend = NoiseBackend::torch_mps;
    request.rank26_feed_forward = request.rank26_projections = false;
    request.video_vae = vae;
    request.chunks =
        ltx2::GenerateRequest::Chunks{.frames = 33, .carry_frames = 17, .blend_frames = 0};
    request.reference_video =
        ltx2::GenerateRequest::ReferenceVideo{.path = clip, .strength = 0.5, .stage = 1};
    request.stage1_conditioning = directory / "chunk_reference.safetensors";
    request.final_latents = directory / "chunked.safetensors";
    const ltx2::GenerateReport report = ltx2::run_generate(request);
    KINOMTL_EXPECT(report.reference_videos.size() == 2 && report.reference_videos[0].chunk == 0 &&
                       report.reference_videos[0].reference_tokens == 20 &&
                       report.reference_videos[1].chunk == 1 &&
                       report.reference_videos[1].reference_tokens == 16,
                   "each chunk reports its own window of the full reference encoding");

    runtime::Gpu gpu;
    const kernels::ProductKernels kernels(gpu);
    // Clip latent frames 0..5, first chunk 0..4, second 2..5 with 2..4 held.
    constexpr ltx2::VideoLatentShape clip_grid{6, 2, 2};
    constexpr ltx2::VideoLatentShape window_grid{4, 2, 2};
    constexpr std::size_t width = kSizes.latent;
    constexpr std::size_t frame_tokens = 4;
    constexpr std::size_t start = 2 * frame_tokens;
    constexpr std::size_t carried = 3 * frame_tokens;
    constexpr std::size_t row_bytes = width * sizeof(_Float16);
    constexpr std::size_t frame_bytes = frame_tokens * row_bytes;
    runtime::Buffer actual = test::shared(gpu, clip_grid.tokens() * width * 2, "stitched latent");
    const runtime::TensorView actual_rows =
        runtime::view(actual, runtime::DType::f16, {clip_grid.tokens(), width});
    const runtime::SafetensorsFile final(request.final_latents);
    ltx2::read_latent_station(final, "chunked reference output", clip_grid, actual_rows, nullptr,
                              nullptr, false);
    const auto stitched = actual_rows.host;
    const runtime::SafetensorsFile encoded(request.stage1_conditioning);
    const auto reference =
        runtime::HostBytes(encoded.bytes(encoded.tensor("condition_0_latent"))).values<float>();
    const ltx2::ConditionedVideo stream =
        ltx2::condition_video(window_grid, 24.0, {}, {}, false, 0.5, 3);
    std::vector<_Float16> clean(static_cast<std::size_t>(stream.tokens) * width);
    std::ranges::copy(stitched.subspan(start * row_bytes, carried * row_bytes).values<_Float16>(),
                      clean.begin());
    for (std::size_t token = 0; token < static_cast<std::size_t>(window_grid.tokens()); ++token) {
        for (std::size_t channel = 0; channel < width; ++channel) {
            clean[(static_cast<std::size_t>(window_grid.tokens()) + token) * width + channel] =
                static_cast<_Float16>(reference[channel * clip_grid.tokens() + start + token]);
        }
    }
    const runtime::Buffer clean_buffer =
        test::upload(gpu, clean, "reference window's clean values");
    const runtime::Buffer mask = test::upload(gpu, stream.mask, "reference window's mask");
    const kernels::Conditioned condition = {
        runtime::view(mask, runtime::DType::f32, {stream.tokens}),
        runtime::view(clean_buffer, runtime::DType::f16, {stream.tokens, width})};
    const std::vector<_Float16> zeros(clean.size());
    runtime::Buffer expected = test::upload(gpu, zeros, "zero starting latent");
    const runtime::TensorView expected_rows =
        runtime::view(expected, runtime::DType::f16, {stream.tokens, width});
    const runtime::SafetensorsFile context(request.text_conditioning);
    const ltx2::TextConditioning text =
        ltx2::read_text_conditioning(gpu, context, kSizes.video, kSizes.audio);
    const ltx2::TransformerFiles files(request.transformer);
    const ltx2::TransformerConfig config = ltx2::TransformerConfig::ltx(files);
    const ltx2::TransformerWeights weights(gpu, kernels, files, config, nullptr,
                                           ltx2::BlockBind::now, {}, ltx2::AudioWeights::skip);
    ltx2::Transformer transformer(gpu, kernels, weights, {stream.tokens, 0, text.rows, 0, 3},
                                  {.rank26_feed_forward = false, .rank26_projections = false});
    ltx2::Denoiser denoiser(gpu, transformer, stream.tokens, 0, kSizes.latent);
    const kernels::TorchMpsNormal normal(gpu);
    const std::int64_t drawn = 2 * 5 * frame_tokens * width;
    kernels::NoiseStream noise(normal, request.seed, kernels::noise_blocks(drawn), 1, drawn);
    const ltx2::DenoiseStreams inputs{
        .video_latent = expected_rows,
        .video_positions = stream.positions,
        .video_context = runtime::view(text.video, runtime::DType::f16, {text.rows, kSizes.video}),
        .video_conditioned = &condition,
        .video_mask = stream.mask,
        .video_grid = window_grid};
    denoiser.stage(inputs, request.stage1_sigmas, Sampler::euler, noise, nullptr);
    const auto expected_frame = expected_rows.host.subspan(carried * row_bytes, frame_bytes);
    const auto actual_frame = stitched.subspan(stitched.size() - frame_bytes, frame_bytes);
    KINOMTL_EXPECT(
        std::ranges::equal(expected_frame.values<_Float16>(), actual_frame.values<_Float16>()),
        "the final chunk denoises beside the correct causal guide window, mixed as "
        "a clean condition over zero-start reference rows at fractional strength");
}

// A fractional SDR guide in stage 2 coexists with an image anchor, generated keyframe slots,
// and held stage-2 audio; it leaves stage 1's latents as they were, and re-encoding it on a
// supplied-start restart gives the whole run's stage 2.
void check_reference_video(const ltx2::GenerateRequest& base, const fs::path& directory) {
    const test::upscaler::Model statistics = test::upscaler::make_model(2027, kSizes.latent);
    const fs::path upscaler = directory / "upscaler.safetensors";
    test::upscaler::write_files(upscaler, directory / "statistics.safetensors", statistics);
    const fs::path vae = directory / "encoder.safetensors";
    test::write_encoder_vae(vae, statistics, 77);
    const fs::path clip = write_clip(directory / "reference.mp4", 41, 160, 96);
    const fs::path stills = directory / "stills";
    {
        const std::vector<_Float16> pixels(32 * 32 * 3, static_cast<_Float16>(0.4));
        const std::int64_t shape[] = {1, 32, 32, 3};
        media::PngSequence writer(stills, nullptr, 32, 32, 1, {24, 1});
        writer.append(runtime::TensorView::dense(
            runtime::DType::f16, shape, 0, runtime::HostBytes(std::as_bytes(std::span(pixels)))));
        writer.finish();
    }

    ltx2::GenerateRequest whole = base;
    whole.video.clear();
    whole.width = whole.height = 64;
    whole.frame_rate = {48, 1};
    whole.stage1_sigmas = {1.0f, 0.0f};
    whole.stage2_sigmas = {0.55f, 0.0f};
    whole.refiner.emplace().transformer = base.transformer;
    whole.refiner_audio = ltx2::RefinerAudio::frozen;
    whole.video_vae = vae;
    whole.spatial_upscaler = upscaler;
    whole.images = {{stills / media::PngSequence::file_name(0, 1), 0, 1.0, 1.0}};
    whole.generated_keyframes = 1;
    whole.reference_video = ltx2::GenerateRequest::ReferenceVideo{
        .path = clip, .strength = 0.5, .stage = 2, .filter = ltx2::ReferenceFilter::lanczos};
    whole.stage1_latents = directory / "stage1.safetensors";
    whole.final_latents = directory / "guided.safetensors";
    whole.stage2_conditioning = directory / "stage2_conditioning.safetensors";
    whole.stage2_start_output = directory / "start.safetensors";
    const ltx2::GenerateReport guided = ltx2::run_generate(whole);
    KINOMTL_EXPECT(guided.references.empty() && guided.reference_videos.size() == 1 &&
                       guided.reference_videos[0].stage == 2 &&
                       guided.reference_videos[0].filter == ltx2::ReferenceFilter::lanczos &&
                       guided.reference_videos[0].reference_tokens == 8 &&
                       guided.stage1_video_tokens == 3 && guided.stage2_video_tokens == 20 &&
                       guided.position_fps == 48.0 && guided.stage2_audio == "frozen",
                   "the SDR guide appends stage-2 video tokens beside the generated slot at the "
                   "run's frame rate, with stage-2 audio frozen");
    const runtime::SafetensorsFile sidecar(whole.stage2_conditioning);
    const runtime::SafetensorsFile guided_latents(whole.final_latents);
    const runtime::SafetensorsFile stage1_latents(whole.stage1_latents);
    KINOMTL_EXPECT(
        sidecar.metadata().at("condition_0_family") == "image" &&
            sidecar.metadata().at("condition_1_family") == "reference-video" &&
            sidecar.tensor("condition_1_latent").shape ==
                std::vector<std::int64_t>({1, 128, 2, 2, 2}) &&
            guided_latents.tensor("video_latent").shape ==
                std::vector<std::int64_t>({1, 128, 2, 2, 2}) &&
            guided_latents.tensor("generated_keyframes").shape ==
                std::vector<std::int64_t>({1, 128, 1, 2, 2}) &&
            std::ranges::equal(guided_latents.bytes(guided_latents.tensor("audio_latent")),
                               stage1_latents.bytes(stage1_latents.tensor("audio_latent"))),
        "the sidecar keeps both media encodings, while only generated latents and "
        "the held audio go in the final station");

    ltx2::GenerateRequest zero = whole;
    zero.reference_video->path = directory / "missing.mp4";
    zero.reference_video->strength = 0.0;
    zero.stage1_latents = directory / "zero_stage1.safetensors";
    zero.final_latents = directory / "zero.safetensors";
    zero.stage2_conditioning.clear();
    zero.stage2_start_output.clear();
    const ltx2::GenerateReport unconditioned = ltx2::run_generate(zero);
    KINOMTL_EXPECT(unconditioned.reference_videos.empty() &&
                       unconditioned.stage2_video_tokens == 12 &&
                       same_latents(whole.stage1_latents, zero.stage1_latents) &&
                       !same_latents(whole.final_latents, zero.final_latents),
                   "stage-2 guidance changes the refine and leaves the draft alone; at strength 0 "
                   "it takes no tokens and reads no guide source");

    ltx2::GenerateRequest finish = whole;
    finish.restart = ltx2::GenerateRequest::Restart::stage2;
    finish.restart_latents = whole.stage1_latents;
    finish.stage2_start = whole.stage2_start_output;
    finish.stage1_latents.clear();
    finish.stage2_conditioning.clear();
    finish.stage2_start_output.clear();
    finish.spatial_upscaler.clear();
    finish.final_latents = directory / "restarted.safetensors";
    const ltx2::GenerateReport resumed = ltx2::run_generate(finish);
    KINOMTL_EXPECT(resumed.stage2_start == "supplied" && resumed.reference_videos.size() == 1 &&
                       resumed.reference_videos[0].stage == 2 &&
                       same_latents(whole.final_latents, finish.final_latents),
                   "a stage-2 restart re-encodes its selected guide and refines the supplied "
                   "start exactly as the whole run did");
    const fs::path unchanged = finish.final_latents;
    auto bilinear = finish;
    bilinear.reference_video->filter = ltx2::ReferenceFilter::bilinear;
    bilinear.final_latents = directory / "bilinear.safetensors";
    bilinear.stage2_conditioning = directory / "bilinear_guide.safetensors";
    ltx2::run_generate(bilinear);
    KINOMTL_EXPECT(
        !same_tensor(whole.stage2_conditioning, bilinear.stage2_conditioning, "condition_1_latent"),
        "the filter choice changes the actual encoded guide from the same source");
    finish.reference_video->path = write_clip(directory / "other.mp4", 41, 160, 96, 0.41);
    finish.final_latents = directory / "other.safetensors";
    ltx2::run_generate(finish);
    KINOMTL_EXPECT(!same_latents(unchanged, finish.final_latents),
                   "changing the guide's pixels changes the video at the same strength, seed, "
                   "noise state, audio, and stage-2 start");

    check_chunked_reference(base, clip, vae, directory);
}

void check_conversion(const ltx2::GenerateRequest& base, const fs::path& directory) {
    const test::upscaler::Model statistics = test::upscaler::make_model(2027, kSizes.latent);
    const fs::path upscaler = directory / "conversion_upscaler.safetensors";
    test::upscaler::write_files(upscaler, directory / "conversion_statistics.safetensors",
                                statistics);
    const fs::path vae = directory / "conversion_vae.safetensors";
    test::write_encoder_vae(vae, statistics, 77);
    const fs::path clip = write_clip(directory / "reference.mp4", 9, 160, 96);

    ltx2::GenerateRequest whole = base;
    whole.width = whole.height = 128;
    whole.video.clear();
    whole.generate_audio = false;
    whole.hdr = ltx2::HdrAuthoring::srgb_linear;
    whole.hdr_reference = ltx2::GenerateRequest::HdrReference{
        .path = clip, .strength = 0.75, .fit = ltx2::ReferenceFit::pad, .adapter = {}};
    whole.spatial_upscaler = upscaler;
    whole.video_vae = vae;
    whole.stage1_latents = directory / "conversion_stage1.safetensors";
    whole.final_latents = directory / "conversion.safetensors";
    whole.stage1_conditioning = directory / "conversion_stage1_conditioning.safetensors";
    // The phases each run starts, and whether every reference encode, `count` of them, starts
    // before the first transformer binds, so that the full-size encode never runs beside bound
    // weights.
    std::vector<ltx2::Phase> started;
    whole.events = [&started](const ltx2::GenerateEvent& event) {
        if (event.kind == Kind::started) {
            started.push_back(event.phase);
        }
    };
    const auto references_first = [&started](std::ptrdiff_t count) {
        const auto bind = std::ranges::find(started, ltx2::Phase::load_transformer);
        return bind != started.end() &&
               std::count(started.begin(), bind, ltx2::Phase::encode_reference) == count &&
               std::ranges::count(started, ltx2::Phase::encode_reference) == count;
    };
    const ltx2::GenerateReport report = ltx2::run_generate(whole);
    const bool whole_first = references_first(2);
    using Shape = std::array<std::int64_t, 5>;
    const bool receipts =
        report.references.size() == 2 && report.references[0].stage == 1 &&
        report.references[0].latent_shape == Shape{1, 128, 2, 2, 2} &&
        report.references[0].base_tokens == 8 && report.references[0].reference_tokens == 8 &&
        report.references[0].total_tokens == 16 && report.references[0].strength == 0.75 &&
        report.references[0].path == clip.string() && report.references[1].stage == 2 &&
        report.references[1].latent_shape == Shape{1, 128, 2, 4, 4} &&
        report.references[1].reference_tokens == 32 && report.references[1].total_tokens == 64;
    KINOMTL_EXPECT(receipts && report.stage1_video_tokens == 16 &&
                       report.stage2_video_tokens == 64 && report.position_fps == 24.0,
                   "a conversion's reference block at both stages, twice the base tokens, "
                   "recorded");
    const runtime::SafetensorsFile sidecar(whole.stage1_conditioning);
    const auto family = sidecar.metadata().find("condition_0_family");
    KINOMTL_EXPECT(family != sidecar.metadata().end() && family->second == "hdr-reference" &&
                       sidecar.tensor("condition_0_latent").shape ==
                           std::vector<std::int64_t>({1, 128, 2, 2, 2}),
                   "the stage-1 media-conditioning sidecar holds the reference's latent");

    // A draft, then a stage-2 restart of it, which encodes the reference at full size again.
    ltx2::GenerateRequest draft = whole;
    draft.stop_after_stage1 = true;
    draft.stage1_latents = directory / "conversion_draft_stage1.safetensors";
    draft.final_latents.clear();
    draft.stage1_conditioning.clear();
    ltx2::run_generate(draft);
    ltx2::GenerateRequest finish = whole;
    finish.restart = ltx2::GenerateRequest::Restart::stage2;
    finish.restart_latents = draft.stage1_latents;
    finish.stage1_latents.clear();
    finish.stage1_conditioning.clear();
    finish.final_latents = directory / "conversion_finished.safetensors";
    started.clear();
    ltx2::run_generate(finish);
    KINOMTL_EXPECT(same_latents(draft.stage1_latents, whole.stage1_latents) &&
                       same_latents(finish.final_latents, whole.final_latents),
                   "a conversion's draft and its stage-2 restart give the whole run's latents");
    KINOMTL_EXPECT(whole_first && references_first(1),
                   "a conversion encodes both stages' references, and its stage-2 restart stage "
                   "2's, before any transformer binds");

    // One stage at half the size, LTX-2.5's conversion layout, is the whole run's stage 1, its
    // reference fitted to that size; a stage-2 restart at twice that size encodes the reference
    // at full size and finishes the whole run.
    ltx2::GenerateRequest single = whole;
    single.width = single.height = 64;
    single.stages = 1;
    single.spatial_upscaler.clear();
    single.stage1_latents.clear();
    single.stage1_conditioning.clear();
    single.final_latents = directory / "conversion_single.safetensors";
    const ltx2::GenerateReport single_report = ltx2::run_generate(single);
    ltx2::GenerateRequest doubled = finish;
    doubled.restart_latents = single.final_latents;
    doubled.final_latents = directory / "conversion_doubled.safetensors";
    const ltx2::GenerateReport doubled_report = ltx2::run_generate(doubled);
    const bool references = single_report.references.size() == 1 &&
                            single_report.references[0].latent_shape == Shape{1, 128, 2, 2, 2} &&
                            doubled_report.references.size() == 1 &&
                            doubled_report.references[0].stage == 2 &&
                            doubled_report.references[0].latent_shape == Shape{1, 128, 2, 4, 4};
    KINOMTL_EXPECT(references && same_latents(single.final_latents, whole.stage1_latents) &&
                       same_latents(doubled.final_latents, whole.final_latents),
                   "a one-stage conversion is the whole run's stage 1, and its stage-2 restart at "
                   "twice the size finishes it");

    // LTX-2.5's conversion counts positions at no more than 30 fps.
    const auto at_rate = [&](std::int64_t fps, const char* name) {
        ltx2::GenerateRequest request = draft;
        request.frame_rate = {fps, 1};
        request.stage1_latents = directory / name;
        const ltx2::GenerateReport rated = ltx2::run_generate(request);
        return std::pair{request.stage1_latents, rated.position_fps};
    };
    const auto [fast, fast_fps] = at_rate(60, "conversion_60fps_stage1.safetensors");
    const auto [slow, slow_fps] = at_rate(30, "conversion_30fps_stage1.safetensors");
    const runtime::SafetensorsFile fast_file(fast), slow_file(slow);
    const auto& fast_video = fast_file.tensor("video_latent");
    const auto& slow_video = slow_file.tensor("video_latent");
    KINOMTL_EXPECT(fast_fps == 30.0 && slow_fps == 30.0 &&
                       std::ranges::equal(fast_file.bytes(fast_video), slow_file.bytes(slow_video)),
                   "an LTX-2.5 conversion at 60 fps counts its positions at 30, as one at 30 fps");

    const auto refused = [&](ltx2::GenerateRequest request, std::string_view saying,
                             const std::string& what) {
        request.stage1_latents = directory / "conversion_refused_stage1.safetensors";
        const Outcome outcome = run(request, [](const ltx2::GenerateEvent&) { return false; });
        KINOMTL_EXPECT(outcome.error.find(saying) != std::string::npos,
                       what + " is refused, saying " + std::string(saying) + ": " + outcome.error);
    };
    auto sdr = draft;
    sdr.hdr.reset();
    refused(sdr, "an HDR conversion is an HDR run", "a conversion without --hdr");
    auto with_image = draft;
    with_image.images = {{clip, 0, 1.0, 1.0}};
    refused(with_image, "conditions on its reference video alone", "a conversion with an image");
    auto with_slots = draft;
    with_slots.generated_keyframes = 1;
    refused(with_slots, "conditions on its reference video alone",
            "a conversion with generated keyframes");
    auto with_audio = draft;
    with_audio.generate_audio = true;
    refused(with_audio, "an HDR conversion is video-only", "a conversion with audio");
    auto longer = draft;
    longer.frames = 17;
    refused(longer, "covers 9 of the run's 17 frames", "a conversion longer than its reference");
}

// A run of a frozen video file, a 160 x 96 clip of 17 frames at 24 fps cropped to 64 x 64: its
// video latent is the encoder's latent of the clip, bit for bit, at either seed, so that the one
// stage held it as it is, beside audio of each seed's own, and no frame is decoded. (The checkpoint
// has no audio decoder, so the run writes no MP4; remux_test checks the clip's track written with
// a sound track.) Refused with two stages, a first-frame marker, saved frames or no audio.
void check_frozen_video(const ltx2::GenerateRequest& base, const fs::path& directory) {
    const test::upscaler::Model statistics = test::upscaler::make_model(2027, kSizes.latent);
    const fs::path vae = directory / "frozen_vae.safetensors";
    test::write_encoder_vae(vae, statistics, 78);
    const fs::path clip = write_clip(directory / "frozen.mp4", 17, 160, 96);

    ltx2::GenerateRequest held = base;
    held.frames = 17;
    held.stages = 1;
    held.generate_audio = true;
    held.spatial_upscaler.clear();
    held.video_vae = vae;
    held.stage1_latents.clear();
    held.frozen_video =
        ltx2::GenerateRequest::FrozenVideo{.path = clip, .fit = ltx2::ReferenceFit::crop};
    held.video.clear();
    held.final_latents = directory / "frozen_run.safetensors";
    std::vector<ltx2::Phase> phases;
    held.events = [&phases](const ltx2::GenerateEvent& event) {
        if (event.kind == Kind::started) {
            phases.push_back(event.phase);
        }
    };
    ltx2::run_generate(held);

    // The encoder's latent of the clip, channels first as a station holds it.
    std::vector<_Float16> expected;
    {
        runtime::Gpu gpu;
        const runtime::SafetensorsFile vae_file(vae);
        ltx2::ReferenceEncoder encoder(gpu, vae_file);
        constexpr std::int64_t kTokens = 3 * 2 * 2;
        runtime::Buffer latent = gpu.new_buffer(kTokens * 128 * 2, runtime::Storage::shared,
                                                runtime::Residency::activations, "frozen latent");
        encoder.encode(clip, 17, 64, 64, std::nullopt, kernels::ReferenceFit::crop,
                       runtime::view(latent, runtime::DType::f16, {3, 2, 2, 128}));
        // Later commits run after the encoder's.
        runtime::CommandBuffer after = gpu.begin("frozen latent read");
        gpu.wait(gpu.commit(after));
        expected.resize(kTokens * 128);
        for (std::int64_t t = 0; t < kTokens; ++t) {
            for (std::int64_t c = 0; c < 128; ++c) {
                expected[static_cast<std::size_t>(c * kTokens + t)] =
                    latent.bytes().load<_Float16>(static_cast<std::size_t>(t * 128 + c));
            }
        }
    }
    {
        const runtime::SafetensorsFile station(held.final_latents);
        const auto& video = station.tensor("video_latent");
        KINOMTL_EXPECT(
            video.shape == std::vector<std::int64_t>({1, 128, 3, 2, 2}) &&
                video.dtype == runtime::DType::f16 &&
                std::ranges::equal(station.bytes(video), std::as_bytes(std::span(expected))),
            "the frozen run's video latent is the encoder's latent of the clip, bit "
            "for bit");
    }
    ltx2::GenerateRequest reseeded = held;
    reseeded.seed = held.seed + 1;
    reseeded.events = nullptr;
    reseeded.final_latents = directory / "frozen_reseeded.safetensors";
    ltx2::run_generate(reseeded);
    KINOMTL_EXPECT(same_tensor(reseeded.final_latents, held.final_latents, "video_latent") &&
                       !same_tensor(reseeded.final_latents, held.final_latents, "audio_latent"),
                   "another seed holds the same video and generates other audio");
    const auto saw = [&phases](ltx2::Phase phase) {
        return std::ranges::find(phases, phase) != phases.end();
    };
    KINOMTL_EXPECT(saw(ltx2::Phase::encode_video) && saw(ltx2::Phase::denoise) &&
                       !saw(ltx2::Phase::upscale) && !saw(ltx2::Phase::decode_video),
                   "the clip encoded and held through one stage, and no frame decoded");

    const auto refused = [&](ltx2::GenerateRequest request, std::string_view saying,
                             const std::string& what) {
        request.events = nullptr;
        request.video = directory / "frozen_refused.mp4";
        request.final_latents = directory / "frozen_refused.safetensors";
        const Outcome outcome = run(request, [](const ltx2::GenerateEvent&) { return false; });
        KINOMTL_EXPECT(outcome.error.find(saying) != std::string::npos,
                       what + " is refused, saying " + std::string(saying) + ": " + outcome.error);
    };
    auto two = held;
    two.stages = 2;
    refused(two, "a run of a frozen video is one stage at its video's size",
            "a frozen video in two stages");
    auto marked = held;
    marked.mark_first_frame = true;
    refused(marked, "holds its video as it is and conditions nothing of it",
            "a frozen video with a first-frame marker");
    auto framed = held;
    framed.frames_out = directory / "frozen_frames";
    refused(framed, "a run of a frozen video file decodes no frame",
            "a frozen video with saved frames");
    auto silent = held;
    silent.generate_audio = false;
    refused(silent, "holds a video and generates its audio", "a frozen video without audio");
}

namespace {

// A decode restart with --video-vae diffusion, on a small diffusion VAE file of the run's latent
// width: the run decodes with the diffusion decoder, its noise a fresh stream
// at the run's seed on its stream, its sharpening and its tiles as the request gives them; its
// frames are the decoder's own on the same latent, the frames file names the decoder, the phase is
// named for it, and the report holds its plan and where its noise ended.
void check_diffusion_decode(const fs::path& checkpoint, const fs::path& directory) {
    const fs::path vae = directory / "diffusion_vae.safetensors";
    test::diffusion_vae::write_model(vae, 7, {}, kSizes.latent);
    const ltx2::VideoLatentShape shape{2, 2, 2};
    const std::int64_t channels = kSizes.latent;
    const std::vector<_Float16> values =
        test::normal_f16(static_cast<std::size_t>(shape.tokens() * channels), 0.0f, 1.0f, 41);
    runtime::Gpu gpu;
    runtime::Buffer latent = gpu.new_buffer(values.size() * 2, runtime::Storage::shared,
                                            runtime::Residency::activations, "test latent");
    latent.bytes().copy_from(std::as_bytes(std::span(values)));
    const runtime::TensorView tokens =
        runtime::view(latent, runtime::DType::f16, {shape.tokens(), channels});
    const fs::path station = directory / "diffusion_latents.safetensors";
    ltx2::write_latent_station(station, nullptr, tokens, shape, nullptr, {});

    ltx2::GenerateRequest request;
    request.transformer = checkpoint;
    request.video_vae = vae;
    request.restart = ltx2::GenerateRequest::Restart::decode;
    request.restart_latents = station;
    request.width = 64;
    request.height = 64;
    request.frames = 9;
    request.generate_audio = false;
    request.frames_out = directory / "diffusion_frames.safetensors";
    request.video_decoder = ltx2::VideoDecoderKind::diffusion;
    request.diffusion_decode = {.sharpen = 1.0, .sharpen_radius = 2.0};
    request.seed = 5;
    request.noise_backend = NoiseBackend::mlx;
    std::string phase;
    request.events = [&](const ltx2::GenerateEvent& event) {
        if (event.phase == ltx2::Phase::decode_video && event.kind == Kind::ended) {
            phase = event.name;
        }
    };
    const ltx2::GenerateReport report = ltx2::run_generate(request);
    KINOMTL_EXPECT(phase == "LTX-2: diffusion VAE decode",
                   "a diffusion decode's phase names its decoder: " + phase);
    KINOMTL_EXPECT(report.diffusion_decode.has_value() && report.decode_tiles == 1 &&
                       report.diffusion_decode->tile_frames == 0 &&
                       report.diffusion_decode->temporal_tiles == 1 &&
                       report.diffusion_decode->noise.backend == kMlxBackend &&
                       report.diffusion_decode->noise.seed == 5 &&
                       report.diffusion_decode->noise.draws == 1,
                   "a diffusion decode reports its plan and where its noise ended");

    // The decoder itself on the same latent, with the run's seed, stream, sharpening and tiles.
    ltx2::DiffusionVideoDecoder::Options options;
    options.seed = 5;
    options.noise = NoiseBackend::mlx;
    options.sharpening = request.diffusion_decode;
    options.tiles = request.decode_options;
    const runtime::SafetensorsFile file(vae);
    ltx2::DiffusionVideoDecoder decoder(gpu, file, options);
    struct Frames : ltx2::FrameSink {
        std::vector<std::uint16_t> bits;
        void consume(const runtime::TensorView& frames, std::int64_t) override {
            const auto data = frames.host.values<std::uint16_t>();
            bits.insert(bits.end(), data.begin(), data.begin() + frames.numel());
        }
    } expected;
    decoder.decode(ltx2::channels_first_view(tokens, shape.frames, shape.height, shape.width),
                   expected);
    const runtime::SafetensorsFile written(request.frames_out);
    const auto written_bits = runtime::HostBytes(written.bytes(written.tensor("frames")));
    bool same = written_bits.size() == expected.bits.size() * 2;
    for (std::size_t i = 0; same && i < expected.bits.size(); ++i) {
        same = written_bits.load<std::uint16_t>(i) == expected.bits[i];
    }
    KINOMTL_EXPECT(same, "a diffusion decode restart writes the decoder's own frames");
    KINOMTL_EXPECT(written.metadata().at("decoder") == "LTX diffusion video decoder",
                   "the frames file names the diffusion decoder");

    // Tiles a decode restart replays under automatic tiling: the decode takes them where their
    // buffers fit the memory it may take, over the one pass it plans itself; where they do not, it
    // plans its own, with a warning.
    const ltx2::DiffusionTilePlan tiled{16, 8, 96, 32};
    const auto tiles_of = [](const ltx2::DiffusionTilePlan& plan) {
        return ltx2::DiffusionTiles{.tile_frames = plan.tile_frames,
                                    .overlap_frames = plan.overlap_frames,
                                    .tile_pixels = plan.tile_pixels,
                                    .overlap_pixels = plan.overlap_pixels};
    };
    const auto plan_of = [](const ltx2::GenerateReport& r) {
        return r.diffusion_decode ? ltx2::DiffusionTilePlan{r.diffusion_decode->tile_frames,
                                                            r.diffusion_decode->overlap_frames,
                                                            r.diffusion_decode->tile_pixels,
                                                            r.diffusion_decode->overlap_pixels}
                                  : ltx2::DiffusionTilePlan{-1, -1, -1, -1};
    };
    std::vector<std::string> warnings;
    ltx2::GenerateRequest replayed = request;
    replayed.frames_out = directory / "replayed_frames.safetensors";
    replayed.diffusion_decode.replay = tiles_of(tiled);
    replayed.events = [&](const ltx2::GenerateEvent& event) {
        if (event.kind == Kind::warning) {
            warnings.emplace_back(event.message);
        }
    };
    KINOMTL_EXPECT(plan_of(ltx2::run_generate(replayed)) == tiled && warnings.empty(),
                   "a decode restart decodes with the tiles it replays where they fit");
    // The larger of the two plans replayed under a budget that only the smaller one's fits.
    const std::size_t one_bytes = decoder.buffer_bytes(2, 2, 2, {});
    const std::size_t tiled_bytes = decoder.buffer_bytes(2, 2, 2, tiled);
    if (KINOMTL_EXPECT(one_bytes != tiled_bytes,
                       "one pass and the tiles need different buffers on this latent")) {
        const std::size_t budget = std::min(one_bytes, tiled_bytes);
        const ltx2::DiffusionTilePlan larger =
            one_bytes > tiled_bytes ? ltx2::DiffusionTilePlan{} : tiled;
        replayed.frames_out = directory / "squeezed_frames.safetensors";
        replayed.diffusion_decode.replay = tiles_of(larger);
        replayed.decode_options.memory_budget = budget;
        replayed.hdr = ltx2::HdrAuthoring::srgb_linear;
        replayed.exr_frames = directory / "squeezed_exr";
        struct ExrWriter : Leftovers {
            bool staged = false;
            int add(Leftovers::Kind kind, const fs::path&, const fs::path&) override {
                staged |= kind == Leftovers::Kind::directory;
                return -1;
            }
            void withdraw(int) noexcept override {}
        } writer;
        replayed.leftovers = &writer;
        bool writer_open_at_fallback = false;
        replayed.events = [&](const ltx2::GenerateEvent& event) {
            if (event.kind == Kind::warning) {
                warnings.emplace_back(event.message);
                writer_open_at_fallback = writer.staged;
            }
        };
        const ltx2::DiffusionTilePlan own = decoder.plan(2, 2, 2, budget);
        warnings.clear();
        KINOMTL_EXPECT(
            plan_of(ltx2::run_generate(replayed)) == own && !(own == larger) &&
                warnings.size() == 1 &&
                warnings.front().starts_with("Diffusion decode: the saved run's tiles, ") &&
                warnings.front().contains("the decoder plans its own"),
            "replayed tiles that do not fit give way to the decoder's own plan, with a warning");
        KINOMTL_EXPECT(writer_open_at_fallback && fs::is_directory(replayed.exr_frames),
                       "the replay budget is checked after opening the HDR frame writer");
    }
}

}  // namespace

int main() {
    return test::run("generate", [] {
        const test::TemporaryDirectory directory;
        const fs::path checkpoint = directory.path / "ltx.safetensors";
        test::write_checkpoint(checkpoint, test::ltx_entries(kSizes, false, true), 2026);
        const fs::path station = directory.path / "text.safetensors";
        std::vector<_Float16> video =
            test::normal_f16(static_cast<std::size_t>(kContext * kSizes.video), 0.0f, 1.0f, 3);
        std::vector<_Float16> audio =
            test::normal_f16(static_cast<std::size_t>(kContext * kSizes.audio), 0.0f, 1.0f, 4);
        ltx2::write_text_station(station, nullptr, rows(video, kSizes.video),
                                 rows(audio, kSizes.audio), "a paper boat",
                                 ltx2::ModelGeneration::ltx25, {});
        const fs::path empty_station = directory.path / "empty_text.safetensors";
        ltx2::write_text_station(empty_station, nullptr, rows(video, kSizes.video),
                                 rows(audio, kSizes.audio), "", ltx2::ModelGeneration::ltx25, {});
        const std::vector<fs::path> inputs = {checkpoint, station, empty_station};
        {
            const test::TemporaryDirectory diffusion;
            check_diffusion_decode(checkpoint, diffusion.path);
        }

        ltx2::GenerateRequest request;
        request.transformer = checkpoint;
        request.text_conditioning = station;
        request.spatial_upscaler = directory.path / "missing_upscaler.safetensors";
        request.width = 64;
        request.height = 64;
        request.frames = 9;
        request.video = directory.path / "run.mp4";
        request.stage1_latents = directory.path / "run_stage1.safetensors";

        const Outcome before = run(request, {});
        KINOMTL_EXPECT(before.canceled && before.events.empty(),
                       "a run stopped before it starts reports nothing and is canceled" +
                           (before.error.empty() ? "" : ": " + before.error));

        auto unconditional = request;
        unconditional.unconditional = true;
        unconditional.text_conditioning.clear();
        unconditional.prompt = "";
        unconditional.text_encoder = directory.path / "missing_text_encoder.safetensors";
        const Outcome empty_prompt = run(unconditional, {});
        KINOMTL_EXPECT(empty_prompt.canceled && empty_prompt.events.empty(),
                       "an unconditional empty prompt is admitted without a text station" +
                           (empty_prompt.error.empty() ? "" : ": " + empty_prompt.error));
        unconditional.prompt = "a paper boat";
        const Outcome nonempty_prompt = run(unconditional, {});
        KINOMTL_EXPECT(!nonempty_prompt.canceled &&
                           nonempty_prompt.error.find("an unconditional prompt must be empty") !=
                               std::string::npos,
                       "an unconditional request rejects a nonempty prompt");

        unconditional = request;
        unconditional.unconditional = true;
        const Outcome nonempty_station =
            run(unconditional, [](const ltx2::GenerateEvent&) { return false; });
        KINOMTL_EXPECT(!nonempty_station.canceled &&
                           nonempty_station.error.find("needs the empty prompt's station") !=
                               std::string::npos,
                       "an unconditional request rejects a nonempty prompt's station");
        unconditional.text_conditioning = empty_station;
        const Outcome saved_empty_prompt = run(unconditional, [](const ltx2::GenerateEvent& event) {
            return event.kind == Kind::step && event.stage == 1 && event.step == 0;
        });
        KINOMTL_EXPECT(
            saved_empty_prompt.canceled && !saved_empty_prompt.events.empty() &&
                saved_empty_prompt.events.back().kind == Kind::step,
            "an unconditional request denoises with the empty prompt's station" +
                (saved_empty_prompt.error.empty() ? "" : ": " + saved_empty_prompt.error));

        const Outcome step = run(request, [](const ltx2::GenerateEvent& event) {
            return event.kind == Kind::step && event.stage == 1 && event.step == 0;
        });
        KINOMTL_EXPECT(step.canceled && !step.events.empty() &&
                           step.events.back().kind == Kind::step && step.events.back().stage == 1 &&
                           step.events.back().step == 0,
                       "a run stopped at stage 1's first step ends after it" +
                           (step.error.empty() ? "" : ": " + step.error));

        const Outcome phase = run(request, [](const ltx2::GenerateEvent& event) {
            return event.kind == Kind::ended && event.phase == ltx2::Phase::denoise &&
                   event.stage == 1;
        });
        KINOMTL_EXPECT(
            phase.canceled && !phase.events.empty() && phase.events.back().kind == Kind::ended &&
                phase.events.back().phase == ltx2::Phase::denoise && phase.events.back().stage == 1,
            "a run stopped as stage 1 ends starts no other phase" +
                (phase.error.empty() ? "" : ": " + phase.error));

        // Each stage's schedule: the distilled one by default, else the request's, which runs one
        // step a level after its first.
        KINOMTL_EXPECT(std::ranges::equal(ltx2::stage_sigmas(request, 1), ltx2::kStage1Sigmas) &&
                           std::ranges::equal(ltx2::stage_sigmas(request, 2), ltx2::kStage2Sigmas),
                       "the distilled schedules by default");
        auto scheduled = request;
        scheduled.stage1_sigmas = {1.0f, 0.725f, 0.0f};
        const Outcome given = run(scheduled, [](const ltx2::GenerateEvent& event) {
            return event.kind == Kind::ended && event.phase == ltx2::Phase::denoise &&
                   event.stage == 1;
        });
        const auto stage1_steps = std::ranges::count_if(given.events, [](const Seen& seen) {
            return seen.kind == Kind::step && seen.stage == 1;
        });
        KINOMTL_EXPECT(given.canceled && stage1_steps == 2,
                       "a given stage-1 schedule of three levels runs two steps, not " +
                           std::to_string(stage1_steps) +
                           (given.error.empty() ? "" : ": " + given.error));
        const std::pair<const char*, std::vector<float>> wrong[] = {
            {"one level", {1.0f}},
            {"a level repeated", {1.0f, 1.0f}},
            {"a level that rises", {1.0f, 0.5f, 0.6f}},
            {"a level above 1", {1.5f, 0.0f}},
            {"a NaN", {1.0f, std::nanf(""), 0.0f}}};
        for (const auto& [what, levels] : wrong) {
            scheduled.stage2_sigmas = levels;
            bool refused = false;
            try {
                ltx2::stage_sigmas(scheduled, 2);
            } catch (const Error& error) {
                refused = std::string(error.what()).contains("stage 2's sigmas");
            }
            KINOMTL_EXPECT(refused, std::string("a stage-2 schedule with ") + what + " is refused");
        }
        const std::string left = left_beside(directory.path, inputs);
        KINOMTL_EXPECT(left.empty(),
                       "the stopped runs leave nothing beside their inputs; left:" + left);

        check_builds_by_part(request);
        // At 128 by 128, stage 1's latent is two by two.
        check_draft(request, 128, 128, "dense");
        // Sparse self-attention on both stages, with both refinements, so that the draft makes the
        // first-order term's buffers for stage 1 alone and the restart for stage 2 alone. At 512
        // by 256, stage 2's latent is 2 x 8 x 16, four key blocks, which tau 1 can leave out.
        ltx2::GenerateRequest sparse = request;
        for (ltx2::StageSparseAttention* stage :
             {&sparse.stage1_sparse_attention, &sparse.stage2_sparse_attention}) {
            stage->dense_layers = {1};
            stage->refinement = {.error_routing = true, .first_order = true};
        }
        sparse.stage1_sparse_attention.taus.assign(8, 1.0);
        sparse.stage2_sparse_attention.taus = {1.0, 1.25, 1.5};
        check_draft(sparse, 512, 256, "sparse");
        // Both axes have an odd latent size. The one-stage run and its doubled restart agree.
        check_single_stage(request, 96, 32);
        check_coherence(request);
        check_audio_restart(request, 64, 64);
        check_video_restart(request, 64, 64);
        check_held_audio_length(request);
        check_shared_text(request);
        check_unreached_chunk_prompts(request);
        check_predicted_duration(request);
        check_hdr(request, directory.path);
        {
            const test::TemporaryDirectory reference_video;
            check_reference_video(request, reference_video.path);
        }
        check_conversion(request, directory.path);
        check_frozen_video(request, directory.path);
        check_frozen_audio(request, directory.path);
    });
}
