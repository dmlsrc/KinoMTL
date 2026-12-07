#include "kinomtl/ltx2/generate.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/audio/onset.hpp"
#include "engine/kernels/attention.hpp"
#include "engine/kernels/hdr.hpp"
#include "engine/kernels/noise.hpp"
#include "engine/kernels/product.hpp"
#include "engine/kernels/sampler.hpp"
#include "engine/kernels/sparse_attention.hpp"
#include "engine/kernels/values.hpp"
#include "engine/media/audio_reader.hpp"
#include "engine/media/image_reader.hpp"
#include "engine/media/m4a_writer.hpp"
#include "engine/media/remux.hpp"
#include "engine/media/wav_writer.hpp"
#include "engine/models/ltx2/adain_stage.hpp"
#include "engine/models/ltx2/audio_decode.hpp"
#include "engine/models/ltx2/audio_encoder.hpp"
#include "engine/models/ltx2/chunk_exposure.hpp"
#include "engine/models/ltx2/chunk_seams.hpp"
#include "engine/models/ltx2/chunks.hpp"
#include "engine/models/ltx2/conditioning.hpp"
#include "engine/models/ltx2/conv_video_decoder.hpp"
#include "engine/models/ltx2/denoise.hpp"
#include "engine/models/ltx2/diffusion_video_decoder.hpp"
#include "engine/models/ltx2/duration_head.hpp"
#include "engine/models/ltx2/frame_writer.hpp"
#include "engine/models/ltx2/image_encoding.hpp"
#include "engine/models/ltx2/kernels/coherence.hpp"
#include "engine/models/ltx2/kernels/vae.hpp"
#include "engine/models/ltx2/kernels/vocoder.hpp"
#include "engine/models/ltx2/latents.hpp"
#include "engine/models/ltx2/layer_tap.hpp"
#include "engine/models/ltx2/model_files.hpp"
#include "engine/models/ltx2/prompt.hpp"
#include "engine/models/ltx2/reference_encoding.hpp"
#include "engine/models/ltx2/spatial_upscaler.hpp"
#include "engine/models/ltx2/stations.hpp"
#include "engine/models/ltx2/streamed_bind.hpp"
#include "engine/models/ltx2/text_encoder.hpp"
#include "engine/models/ltx2/transformer.hpp"
#include "engine/models/ltx2/transformer_files.hpp"
#include "engine/models/ltx2/transformer_weights.hpp"
#include "engine/runtime/clock.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/process.hpp"
#include "engine/runtime/safetensors.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/coherence.hpp"
#include "kinomtl/ltx2/hdr_recipe.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/sampling.hpp"
#include "kinomtl/staged_file.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/version.hpp"

namespace kinomtl::ltx2 {

namespace {

using runtime::Buffer;
using runtime::Clock;
using runtime::DType;
using runtime::SafetensorsFile;
using runtime::seconds_since;
using runtime::TensorView;

constexpr Require require("generate: ");

// Refuses, before anything loads, a run from a Diffusers transformer folder that needs what only a
// native file holds and names no other file for it: the VAEs, which a native LTX-2.3 checkpoint
// gives the run unnamed, and the text connectors of a prompt it encodes.
void require_folder_sources(const GenerateRequest& request, const TransformerFiles& transformer) {
    if (!transformer.diffusers()) {
        return;
    }
    require((!request.generate_video || !request.video_vae.empty()) &&
                (!request.generate_audio || !request.audio_vae.empty()),
            request.transformer.string() +
                " is a Diffusers transformer folder, which holds no VAE; a run from it names its "
                "video VAE when it generates video, and its audio VAE when it generates audio");
    require(!request.prompt.has_value() || !request.connectors.empty(),
            request.transformer.string() +
                " is a Diffusers transformer folder, which holds no text connectors; a run from it "
                "that encodes a prompt takes them from a native checkpoint of its generation "
                "(connectors)");
}

// The checkpoint whose text connectors, and for LTX-2.3 feature projection, encode the prompts of
// `transformer`: `request.connectors`, opened into `opened`, when it names one, else the
// transformer's own native file.
const SafetensorsFile& connectors_file(const GenerateRequest& request,
                                       const TransformerFiles& transformer,
                                       std::optional<SafetensorsFile>& opened) {
    if (!request.connectors.empty()) {
        return opened ? *opened : opened.emplace(request.connectors);
    }
    require_folder_sources(request, transformer);
    return transformer.shards().front();
}

Buffer latent_buffer(runtime::Gpu& gpu, std::int64_t tokens, const char* label) {
    Buffer buffer =
        gpu.new_buffer(static_cast<std::size_t>(tokens * 128) * 2, runtime::Storage::shared,
                       runtime::Residency::activations, label);
    std::ranges::fill(buffer.bytes().write(), std::byte{0});
    return buffer;
}

void require_new(const std::filesystem::path& path) {
    require(path.empty() || !std::filesystem::exists(path),
            path.string() + " exists; outputs must be new files");
}

// A token-major F16 view of `rows` rows of a latent buffer from row `first`, [rows, 128], or
// [height, width, 128] for one frame of a latent grid.
TensorView latent_rows(const Buffer& buffer [[clang::lifetimebound]], std::int64_t first,
                       std::int64_t rows) {
    const std::int64_t shape[] = {rows, 128};
    const auto offset = static_cast<std::size_t>(first * 128) * 2;
    return runtime::view(buffer, DType::f16, shape, offset);
}

TensorView latent_frame(const Buffer& buffer [[clang::lifetimebound]], std::int64_t first,
                        std::int64_t height, std::int64_t width) {
    const std::int64_t shape[] = {height, width, 128};
    const auto offset = static_cast<std::size_t>(first * 128) * 2;
    return runtime::view(buffer, DType::f16, shape, offset);
}

// A noise stream where it stands.
NoiseState state_of(const kernels::NoiseStream& stream) {
    return {stream.backend_name(), stream.profile(),  stream.seed(),
            stream.draws(),        stream.elements(), stream.philox_blocks()};
}

// A decode's frames passed on, each batch an advance of its phase.
class TimedSink : public FrameSink {
   public:
    TimedSink(FrameSink& inner, std::function<void(double units)> advanced)
        : inner_(inner), advanced_(std::move(advanced)) {}
    void consume(const runtime::TensorView& frames, std::int64_t first_frame) override {
        inner_.consume(frames, first_frame);
        advanced_(static_cast<double>(frames.dim(0)));
    }

   private:
    FrameSink& inner_;
    std::function<void(double units)> advanced_;
};

// A stage's conditioned video stream on the GPU: its mask, and its clean latent, zeros but where
// the stage's images are encoded into it.
struct ConditionedBuffers {
    Buffer mask;
    Buffer clean;
    kernels::Conditioned conditioned;
};

ConditionedBuffers conditioned_buffers(runtime::Gpu& gpu, const ConditionedVideo& stream,
                                       const std::string& label) {
    ConditionedBuffers out;
    out.mask = gpu.new_buffer(stream.mask.size() * sizeof(float), runtime::Storage::shared,
                              runtime::Residency::activations, label + " mask");
    out.mask.bytes().copy_from(
        std::as_bytes(std::span(stream.mask)).first(stream.mask.size() * sizeof(float)));
    out.clean = latent_buffer(gpu, stream.tokens, (label + " clean latent").c_str());
    out.conditioned = {runtime::view(out.mask, DType::f32, {stream.tokens}),
                       latent_rows(out.clean, 0, stream.tokens)};
    return out;
}

// A station written again under the run's own name, as a restart writes again what it read: a copy,
// which appears only when whole.
void copy_station(const std::filesystem::path& from, const std::filesystem::path& to,
                  Leftovers* leftovers) {
    StagedFile staged(to, leftovers);
    // Over the empty partial that holds the name.
    std::filesystem::copy_file(from, staged.temporary(),
                               std::filesystem::copy_options::overwrite_existing);
    staged.publish();
}

// The first `bytes` of a CPU-visible buffer, copied for the next seed's run.
std::vector<std::byte> host_copy(const Buffer& buffer, std::size_t bytes) {
    const std::span<const std::byte> view = buffer.bytes().subspan(0, bytes).read();
    return {view.begin(), view.end()};
}

// What text conditioning is, as the runs of several seeds compare it: its prompt or station, the
// text encoder, the transformer and the connectors checkpoint. `Text`'s keys alone.
SharedConditioning::Text text_key(const std::optional<std::string>& prompt,
                                  const std::filesystem::path& text_conditioning,
                                  const std::filesystem::path& text_encoder,
                                  const std::filesystem::path& transformer,
                                  const std::filesystem::path& connectors, bool prompt_weights) {
    return {.prompt = prompt,
            .text_conditioning = text_conditioning,
            .text_encoder = text_encoder,
            .transformer = transformer,
            .connectors = connectors,
            .prompt_weights = prompt_weights};
}

// Whether `kept` is the text conditioning `key` names.
bool same_text(const SharedConditioning::Text& kept, const SharedConditioning::Text& key) {
    return kept.prompt == key.prompt && kept.text_conditioning == key.text_conditioning &&
           kept.text_encoder == key.text_encoder && kept.transformer == key.transformer &&
           kept.connectors == key.connectors && kept.prompt_weights == key.prompt_weights;
}

// `text`, the text conditioning `key` names, kept for the runs after it.
SharedConditioning::Text kept_text(SharedConditioning::Text key, const TextConditioning& text,
                                   std::int64_t video_width, std::int64_t audio_width,
                                   const std::optional<PromptReport>& prompt_report) {
    const auto bytes = [&](std::int64_t width) {
        return static_cast<std::size_t>(text.rows * width) * sizeof(_Float16);
    };
    key.rows = text.rows;
    key.video = host_copy(text.video, bytes(video_width));
    key.audio = host_copy(text.audio, bytes(audio_width));
    key.video_weights = text.video_weights.values;
    key.audio_weights = text.audio_weights.values;
    key.prompt_report = prompt_report;
    return key;
}

// `encoded`'s context as a text conditioning, with its prompt weights.
TextConditioning encoded_text(runtime::Gpu& gpu, EncodedPrompt& encoded) {
    TextConditioning text;
    text.video = std::move(encoded.context.video);
    text.audio = std::move(encoded.context.audio);
    text.rows = encoded.context.rows;
    set_text_weights(gpu, text, std::move(encoded.weights.video), std::move(encoded.weights.audio));
    return text;
}

// The run's own text conditioning's key.
SharedConditioning::Text run_text_key(const GenerateRequest& request) {
    return text_key(request.prompt, request.text_conditioning, request.text_encoder,
                    request.transformer, request.connectors, request.prompt_weights);
}

// The transformer's view of a stream's prompt weights over `rows` context rows; none without.
std::optional<TextWeights> weights_view(const StreamWeights& weights, std::int64_t rows) {
    if (weights.values.empty()) {
        return std::nullopt;
    }
    return TextWeights{.weights = runtime::view(weights.buffer, DType::f32, {rows}),
                       .weighted = {weights.first, weights.end - weights.first}};
}

// Both streams' views of a text's prompt weights.
struct TextWeightViews {
    std::optional<TextWeights> video;
    std::optional<TextWeights> audio;
};

TextWeightViews weights_views(const TextConditioning& text) {
    return {weights_view(text.video_weights, text.rows),
            weights_view(text.audio_weights, text.rows)};
}

// The text conditioning another seed's run kept, uploaded for this one.
TextConditioning upload_text(runtime::Gpu& gpu, const SharedConditioning::Text& kept,
                             std::int64_t video_width, std::int64_t audio_width) {
    const auto bytes = [&](std::int64_t width) {
        return static_cast<std::size_t>(kept.rows * width) * sizeof(_Float16);
    };
    require(kept.rows > 0 && kept.video.size() == bytes(video_width) &&
                kept.audio.size() == bytes(audio_width),
            "the shared text conditioning does not fit the transformer");
    TextConditioning text;
    text.rows = kept.rows;
    const auto upload = [&](const std::vector<std::byte>& from, const char* label) {
        Buffer buffer = gpu.new_buffer(from.size(), runtime::Storage::shared,
                                       runtime::Residency::activations, label);
        buffer.bytes().copy_from(from);
        return buffer;
    };
    text.video = upload(kept.video, "video context");
    text.audio = upload(kept.audio, "audio context");
    set_text_weights(gpu, text, kept.video_weights, kept.audio_weights);
    return text;
}

// An HDR run's authoring as the kernels name it.
kernels::HdrAuthoring kernel_authoring(HdrAuthoring authoring) {
    switch (authoring) {
        case HdrAuthoring::srgb_linear:
            break;
        case HdrAuthoring::acescg:
            return kernels::HdrAuthoring::acescg;
        case HdrAuthoring::acescct:
            return kernels::HdrAuthoring::acescct;
    }
    return kernels::HdrAuthoring::srgb_linear;
}

// The first `count` F32 samples of `pages`, page-aligned storage from runtime::allocate_pages
// that must hold them.
std::span<float> page_floats(const runtime::Pages& pages, std::size_t count) {
    require(pages.length >= count * sizeof(float), "pages of " + std::to_string(pages.length) +
                                                       " bytes hold fewer than " +
                                                       std::to_string(count) + " samples");
    // allocate_pages gives page-aligned storage, which the check above sizes.
#pragma clang unsafe_buffer_usage begin
    return {static_cast<float*>(pages.memory.get()), count};
#pragma clang unsafe_buffer_usage end
}

// A reference video's fit as the kernels name it.
kernels::ReferenceFit kernel_fit(ReferenceFit fit) {
    return fit == ReferenceFit::crop ? kernels::ReferenceFit::crop : kernels::ReferenceFit::pad;
}

// Linear light of an ACEScct code (S-2016-001).
double acescct_light(double code) {
    return code > 0.155251141552511 ? std::exp2(code * 17.52 - 9.72)
                                    : (code - 0.0729055341958355) / 10.5402377416545;
}

}  // namespace

std::span<const float> stage_sigmas(const GenerateRequest& request, int stage) {
    require(stage == 1 || stage == 2, "a schedule belongs to stage 1 or 2");
    const std::vector<float>& given = stage == 1 ? request.stage1_sigmas : request.stage2_sigmas;
    if (given.empty()) {
        return stage == 1 ? std::span<const float>(kStage1Sigmas)
                          : std::span<const float>(kStage2Sigmas);
    }
    const std::string which = "stage " + std::to_string(stage) + "'s sigmas ";
    require(given.size() >= 2, which + "need at least two levels, one more than its steps");
    for (std::size_t i = 0; i < given.size(); ++i) {
        require(std::isfinite(given[i]) && given[i] >= 0.0f && given[i] <= 1.0f,
                which + "must be finite and from 0 to 1");
        require(i == 0 || given[i] < given[i - 1], which + "must decrease strictly at FP32");
    }
    return given;
}

void check_conv_decode_tiles(std::int64_t frames,
                             const std::optional<GenerateRequest::Chunks>& chunks,
                             const VideoDecodeOptions& options) {
    if (!options.tile_frames || *options.tile_frames == 0) {
        return;
    }
    // The latents the decoder takes, as run_generate decodes them.
    const std::vector<ChunkLayout> whole = {{.frames = frames}};
    const std::vector<ChunkLayout> layouts =
        chunks ? plan_chunks(frames, chunks->frames, chunks->carry_frames, chunks->blend_frames)
               : whole;
    const bool decode_chunks = layouts.size() > 1 && chunks->decode == ChunkDecode::chunks;
    for (const ChunkLayout& latent : decode_chunks ? layouts : whole) {
        (void)plan_temporal_tiles(latent.latent_frames(), ConvDecoderConfig::ltx().time_scale(),
                                  *options.tile_frames, options.overlap_frames);
    }
}

TransformerBinds transformer_binds(const GenerateRequest& request) {
    using Restart = GenerateRequest::Restart;
    TransformerBinds binds;
    if (request.restart == Restart::decode) {
        return binds;
    }
    const bool stage1_only = request.stop_after_stage1 || request.stages == 1;
    const std::size_t chunks =
        request.chunks ? plan_chunks(request.frames, request.chunks->frames,
                                     request.chunks->carry_frames, request.chunks->blend_frames)
                             .size()
                       : 1;
    // The profile bound, none before the first bind. Every chunk's pass over a stage's segments
    // binds where a segment's profile is not the one bound, as run_generate's stage loops do.
    std::optional<std::vector<StageAdapter>> bound;
    const auto pass = [&](const std::vector<AdapterSegment>& segments) {
        std::int64_t count = 0;
        for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
            for (const AdapterSegment& segment : segments) {
                if (bound != segment.profile) {
                    ++count;
                    bound = segment.profile;
                }
            }
        }
        return count;
    };
    if (request.restart != Restart::stage2) {
        binds.stage1 = pass(adapter_segments(request.adapters, 1, stage_sigmas(request, 1)));
    }
    if (stage1_only) {
        return binds;
    }
    const std::vector<AdapterSegment> stage2 =
        adapter_segments(request.adapters, 2, stage_sigmas(request, 2));
    // A refiner's stage binds the refiner, whatever stage 1 left bound.
    if (request.refiner) {
        bound.reset();
    }
    binds.stage2 = pass(stage2);
    // The guard's retry runs every chunk's stage 2 again from the binding the first run left.
    if (request.stage2_start.empty() && request.adain.gauge &&
        request.adain.guard == AdainGuard::retry && request.adain.calibration.warning_level) {
        binds.retry = pass(stage2);
    }
    return binds;
}

GenerateReport run_generate(const GenerateRequest& request) {
    using Restart = GenerateRequest::Restart;
    const auto started = Clock::now();
    GenerateReport report;
    using Kind = GenerateEvent::Kind;
    const auto emit = [&](const GenerateEvent& event) {
        if (request.events) {
            request.events(event);
        }
    };
    // A stop, where no GPU work is in flight: the writers' destructors remove what they were
    // writing as the run unwinds.
    const auto check_stop = [&] {
        if (request.stop.stop_requested()) {
            throw Canceled("generate: stopped");
        }
    };
    // A phase's start, its advances and its end, named as the run log and the console name it;
    // a phase that does not count its work counts "it". A stopped run starts no phase.
    const auto start_phase = [&](Phase phase, std::string_view name, int stage = 0,
                                 std::optional<std::int64_t> total = {},
                                 std::string_view unit = "it") {
        check_stop();
        emit({.kind = Kind::started,
              .phase = phase,
              .name = name,
              .stage = stage,
              .total = total,
              .unit = unit});
    };
    const auto advance_phase = [&](Phase phase, std::string_view name, int stage, double units) {
        emit(
            {.kind = Kind::advanced, .phase = phase, .name = name, .stage = stage, .units = units});
    };
    const auto end_phase = [&](Phase phase, std::string_view name, int stage, double seconds,
                               std::int64_t count = 0) {
        emit({.kind = Kind::ended,
              .phase = phase,
              .name = name,
              .stage = stage,
              .seconds = seconds,
              .count = count});
    };
    const bool resume = request.restart == Restart::stage2;
    const bool decode_only = request.restart == Restart::decode;
    // A draft runs stage 1 alone and decodes its latents at half size.
    const bool draft = request.stop_after_stage1;
    // One stage runs stage 1 at the output size, and its latents are the run's final latents.
    const bool single = request.stages == 1;
    // A draft or one stage ends after stage 1, with no upscaler and no stage 2.
    const bool stage1_only = draft || single;
    // A stage-2 restart's start read from a file (GenerateRequest::stage2_start), in place of the
    // upscaler's latent restyled by AdaIN.
    const bool supplied_start = !request.stage2_start.empty();
    const bool previews = request.decode_intermediates != IntermediateDecode::off;
    // Text to audio: one stage of the audio alone, with no video latent, decode or frame.
    const bool audio_only = !request.generate_video;
    // An audio restart holds the video of the latents it reads (the frozen video) and generates
    // their audio again; a run of a frozen video file holds the file's frames so. Either is one
    // stage at its video's size, the video read at sigma 0 and never changed.
    const bool audio_restart = request.restart == Restart::audio;
    const bool frozen_file = request.frozen_video.has_value();
    const bool frozen = audio_restart || frozen_file;
    // A video restart holds the audio of the latents it reads, in both stages, while the run
    // generates a video to it from noise; a run of a frozen audio file holds the file's sound so.
    const bool video_restart = request.restart == Restart::video;
    const bool frozen_audio_file = request.frozen_audio.has_value();
    const bool held_audio = video_restart || frozen_audio_file;
    const std::filesystem::path* const outputs[] = {&request.video,
                                                    &request.m4a,
                                                    &request.wav,
                                                    &request.stage1_latents,
                                                    &request.final_latents,
                                                    &request.frames_out,
                                                    &request.vae_frames,
                                                    &request.exr_frames,
                                                    &request.heic_frames,
                                                    &request.text_conditioning_output,
                                                    &request.stage1_conditioning,
                                                    &request.stage2_conditioning,
                                                    &request.stage2_upscaled_output,
                                                    &request.stage2_start_output,
                                                    &request.intermediates};
    for (const std::filesystem::path* output : outputs) {
        require_new(*output);
        for (const std::filesystem::path* other : outputs) {
            require(output == other || output->empty() ||
                        output->lexically_normal() != other->lexically_normal(),
                    "two outputs are both " + output->string());
        }
    }
    require(!request.video.empty() || !request.m4a.empty() || !request.wav.empty() ||
                !request.stage1_latents.empty() || !request.final_latents.empty() ||
                !request.frames_out.empty() || !request.vae_frames.empty() ||
                !request.exr_frames.empty() || !request.text_conditioning_output.empty() ||
                !request.stage2_start_output.empty() || !request.stage2_upscaled_output.empty() ||
                previews,
            "nothing to write: no video, M4A, WAV, latents, text conditioning or frames");
    // Text to audio is the audio half alone in its one stage: nothing of the video's and nothing
    // of stage 2's.
    if (audio_only) {
        const std::string t2a = "a text-to-audio run (generate_video off) ";
        require(request.generate_audio,
                t2a + "generates the audio, and without it there is nothing to generate");
        require(
            request.images.empty() && request.generated_keyframes == 0 && !request.mark_first_frame,
            t2a +
                "conditions no video frame: no images, generated keyframes or first-frame "
                "marker");
        require(!request.hdr && !request.hdr_reference, t2a + "has no video to make HDR");
        require(request.restart != Restart::stage2 && !request.refiner && request.stages == 1 &&
                    request.stage2_sigmas.empty() && !request.stage2_sampler,
                t2a +
                    "is one audio stage on stage 1's schedule, with no stage 2 to run, refine "
                    "or restart");
        // AdaIN restyles stage 2's upscaled latent, which a decode restart ignores.
        require(!request.adain.restyles() || decode_only,
                t2a + "has no stage 2, whose upscaled latent AdaIN restyles");
        require(!draft, t2a +
                            "is its one audio stage, decoded; a draft stops a run with video "
                            "after stage 1");
        require(
            !request.stage1_sparse_attention.active() && !request.stage2_sparse_attention.active(),
            t2a + "has no video self-attention to make sparse");
        require(request.video.empty() && request.frames_out.empty() && request.vae_frames.empty() &&
                    request.exr_frames.empty() && request.heic_frames.empty(),
                t2a + "writes no video or frames; its audio goes into the M4A");
    } else {
        require(request.m4a.empty(),
                "an M4A is a text-to-audio run's; a run with video writes its audio into the "
                "MP4's track");
    }
    if (frozen) {
        const std::string held = audio_restart ? "an audio restart " : "a run of a frozen video ";
        require(request.generate_audio && request.generate_video,
                held + "holds a video and generates its audio, so it runs both");
        require(request.stages == 1 && !request.stop_after_stage1,
                held + "is one stage at its video's size");
        require(
            request.images.empty() && request.generated_keyframes == 0 &&
                !request.mark_first_frame && !request.reference_image && !request.hdr &&
                !request.hdr_reference && !request.chunks && !request.refiner &&
                !request.adain.restyles(),
            held +
                "holds its video as it is and conditions nothing of it: no images, generated "
                "keyframes, first-frame marker, reference image, HDR, chunks, refiner or AdaIN");
        require(!frozen_file || request.restart == Restart::none,
                "a frozen video file is a run of its own, not a restart");
    }
    if (frozen_file) {
        require(request.frames_out.empty() && request.vae_frames.empty(),
                "a run of a frozen video file decodes no frame: its MP4 passes the file's own "
                "video track through with the new audio");
    }
    if (held_audio) {
        const std::string held =
            video_restart ? "a video restart " : "a run of a frozen audio file ";
        require(request.generate_audio && request.generate_video,
                held + "holds an audio and generates its video, so it runs both");
        require(!request.chunks && !request.hdr && !request.hdr_reference,
                held + "holds its audio whole and generates an SDR video: no chunks or HDR");
        require(single || request.refiner_audio == RefinerAudio::frozen,
                held + "holds its audio in stage 2 too: stage 2's audio frozen");
    }
    if (frozen_audio_file) {
        const GenerateRequest::FrozenAudio& sound = *request.frozen_audio;
        require(request.restart == Restart::none && !frozen_file,
                "a frozen audio file is a run of its own: no restart, and no frozen video beside "
                "it");
        require(sound.samples > 0 && sound.sample_rate > 0 &&
                    (sound.channels == 1 || sound.channels == 2),
                "a frozen audio file's sound is one or two channels of samples at a positive "
                "rate");
    }
    // A refiner runs stage 2 in place of the run's transformer; a draft and a decode restart run
    // no stage 2 and open nothing of it.
    const RefinerStage* const refiner =
        request.refiner && !stage1_only && !decode_only ? &*request.refiner : nullptr;
    require(!request.refiner || decode_only || draft || !single,
            "a refiner runs stage 2, and a run of one stage has none");
    require(!request.adain.restyles() || decode_only || draft || !single,
            "AdaIN restyles the upscaled latent, and a run of one stage has no upscale");
    // Stage 2's AdaIN, its restyle or its gauge readings, when the run runs a stage 2. Its request
    // is checked whole whether or not it asks for either, so that a guard without the gauge it
    // reads, or a factor below 0, is refused rather than left out.
    const bool refines = !stage1_only && !decode_only && !audio_only;
    // A supplied start is stage 2's start as it is: nothing upscales or restyles it.
    require(
        !supplied_start || resume,
        "a stage-2 start is read by a stage-2 restart, in place of the upscale and AdaIN of the "
        "stage-1 latents it reads");
    require(
        (request.stage2_upscaled_output.empty() && request.stage2_start_output.empty()) || refines,
        "stage 2's upscaled latent and start are written by a run that runs stage 2");
    require(
        !supplied_start || request.stage2_upscaled_output.empty(),
        "a run with a supplied stage-2 start upscales nothing, so it writes no upscaled latent");
    require(previews == !request.intermediates.empty(),
            "decoding intermediates needs both an output directory and a format");
    require(!previews || refines, "only a two-stage video run has intermediate stages to decode");
    const bool upscales = refines && !supplied_start;
    const bool adain_runs =
        upscales && (request.adain.restyles() || request.adain.gauge.has_value());
    if (refines) {
        check_adain_request(request.adain);
    }
    if (refiner != nullptr) {
        require(!request.hdr, "a refiner's stage runs no HDR; an HDR run keeps its own stage 2");
        require(!refiner->transformer.empty(), "a refiner names its transformer");
        require(!refiner->text_conditioning.empty() || !refiner->prompt ||
                    (!refiner->text_encoder.empty() && !refiner->text_connectors.empty()),
                "a refiner's prompt is encoded with its text encoder and the connectors of a "
                "checkpoint of its generation, both named");
    }
    // An HDR run writes HDR frames, and its MP4 with its EXR frames.
    require(request.hdr || (request.exr_frames.empty() && request.heic_frames.empty()),
            "EXR and HEIC frames are an HDR run's (--hdr)");
    require(!request.hdr || request.vae_frames.empty(),
            "PNG frames would show an HDR run's codes as SDR; it writes EXR frames instead");
    require(!request.hdr || request.video.empty() || !request.exr_frames.empty(),
            "an HDR run that writes its MP4 writes its EXR frames too");
    require(request.heic_frames.empty() || !request.exr_frames.empty(),
            "an HDR run's HEIC frames come with its EXR frames");
    // An HDR conversion converts its SDR reference video alone and video-only, the recipe
    // Lightricks publishes with each SDR-to-HDR IC-LoRA.
    const bool conversion = request.hdr_reference.has_value();
    require(!conversion || request.hdr,
            "an HDR conversion is an HDR run (--hdr), which says what its EXR frames hold");
    require(!conversion || (request.images.empty() && request.generated_keyframes == 0),
            "an HDR conversion conditions on its reference video alone: no images or generated "
            "keyframes");
    require(!conversion || !request.generate_audio, "an HDR conversion is video-only");
    // Only stages that denoise generated SDR video can take a clip guide. A restart or draft
    // may carry a choice for a different stage without opening its source.
    std::array<bool, 2> guide_stages{};
    if (request.reference_video && !decode_only) {
        const GenerateRequest::ReferenceVideo& guide = *request.reference_video;
        require(!request.hdr && !conversion, "reference video guidance is for SDR generation");
        require(!audio_only && !frozen, "reference video guidance needs a video to generate");
        require(guide.strength >= 0.0 && guide.strength <= 1.0,
                "reference video strength must be between 0 and 1");
        require(guide.stage >= 0 && guide.stage <= 2,
                "reference video stage must be 0 (both), 1, or 2");
        require(!single || guide.stage != 2, "a single-stage run has no stage 2 for a guide");
        guide_stages = {guide.strength > 0.0 && !resume && guide.stage != 2,
                        guide.strength > 0.0 && !stage1_only && guide.stage != 1};
    }
    // The chunks the clip runs as (GenerateRequest::chunks): one of the whole clip without them,
    // or for a clip that fits in one.
    const std::vector<ChunkLayout> chunk_layouts =
        request.chunks ? plan_chunks(request.frames, request.chunks->frames,
                                     request.chunks->carry_frames, request.chunks->blend_frames)
                       : std::vector<ChunkLayout>{{.frames = request.frames}};
    const bool chunked = chunk_layouts.size() > 1;
    const bool decode_chunks = chunked && request.chunks->decode == ChunkDecode::chunks;
    const std::size_t chunk_count = chunk_layouts.size();
    if (chunked) {
        const std::string why = "a chunked run (" + std::to_string(chunk_count) + " chunks) ";
        require(!audio_only, why + "chunks its video; text to audio has none");
        require(!conversion, why + "has no HDR conversion, whose reference video runs whole");
        require(request.generated_keyframes == 0,
                why + "plans no generated keyframe slots; run the clip whole for them");
    }
    // A chunk's prompt: 0 for the run's, k for chunk prompt k.
    const std::size_t given_prompts = request.chunks ? request.chunks->prompts.size() : 0;
    const std::size_t taken_prompts = chunk_prompts_taken(given_prompts, chunk_count);
    const auto chunk_prompt = [taken_prompts](std::size_t chunk) {
        return std::min(chunk, taken_prompts);
    };
    require(request.reference_attention_bias.empty() || request.reference_image,
            "an attention bias toward the reference image needs a reference image");
    require(!request.reference_image || !conversion,
            "an HDR conversion conditions on its reference video alone, without a reference "
            "image");
    require(!request.reference_image || !audio_only,
            "a text-to-audio run has no video for a reference image");
    // Keep the legacy reference after all explicit image records, in its original token order.
    std::vector<GenerateRequest::Image> image_records = request.images;
    if (const auto& legacy = request.reference_image) {
        image_records.push_back({.path = legacy->path,
                                 .stage1_strength = legacy->strength,
                                 .stage2_strength = legacy->strength,
                                 .each_chunk = true,
                                 .attention_bias = request.reference_attention_bias});
    }
    const auto image_bias = [](std::span<const double> values, std::size_t chunk) {
        return values.empty() ? 0.0 : values[std::min(chunk, values.size() - 1)];
    };
    for (const GenerateRequest::Image& image : image_records) {
        for (const double bias : image.attention_bias) {
            require(std::isfinite(bias) && std::abs(bias) <= kernels::DenseAttention::kMaxKeyBias,
                    image.path.string() + " has an image attention bias outside +/-" +
                        text::shortest(kernels::DenseAttention::kMaxKeyBias));
        }
    }
    // LTX-2.5's native HDR is image-to-video from an EXR on frame 0.
    if (request.hdr && !decode_only && !conversion) {
        require(
            std::ranges::any_of(request.images,
                                [&](const GenerateRequest::Image& image) {
                                    return !image.each_chunk &&
                                           (image.last ? request.frames == 1 : image.frame == 0);
                                }),
            "LTX-2.5 native HDR is image-to-video from an EXR on frame 0, which sets the "
            "ACEScct working signal; a run from a prompt or SDR images alone stays SDR");
    }
    if (decode_only) {
        require(!request.prompt && request.text_conditioning.empty(),
                "a decode restart reads no prompt tensors");
        require(request.text_conditioning_output.empty() && request.stage2_conditioning.empty(),
                "a decode restart writes no text conditioning and encodes no image");
        // One stage's latents are final, whichever latent stage reads them.
        require((request.restart_latent_stage == 1 && !single ? request.final_latents
                                                              : request.stage1_latents)
                    .empty(),
                "a decode restart writes again only the latents it reads");
    } else {
        require(request.text_conditioning.empty() == request.prompt.has_value(),
                "the prompt tensors come from a text station or a prompt, one of them");
        require(!request.unconditional || !request.prompt || request.prompt->empty(),
                "an unconditional prompt must be empty");
        require(request.text_conditioning_output.empty() || request.prompt || resume,
                "the text conditioning is saved by a run that encodes its prompt");
        require(stage1_only || supplied_start || !request.spatial_upscaler.empty(),
                "the two-stage recipe needs the spatial upscaler");
    }
    require(request.stages == 1 || request.stages == 2,
            "a run has one denoising stage or two, not " + std::to_string(request.stages));
    require(!single || !draft,
            "one stage runs stage 1 at the output size, and a draft stops after a half-size stage "
            "1: a run is one or the other");
    require(!single || request.restart != Restart::stage2,
            "a stage-2 restart runs two stages; a single-stage run's refines it at twice its size");
    require(!single || (request.stage1_latents.empty() && request.stage2_conditioning.empty()),
            "one stage writes its latents to the final station, and encodes no stage-2 media "
            "conditioning");
    require(!draft || request.restart == Restart::none,
            "a draft runs stage 1, and a restart starts after it");
    require(!draft || (request.final_latents.empty() && request.stage2_conditioning.empty()),
            "a draft runs no stage 2, so it writes no final latents and no stage-2 media "
            "conditioning");
    require(!request.prompt || !request.text_encoder.empty(),
            "a prompt is encoded with the text encoder, LTX-2.5's Gemma 4 file or LTX-2.3's "
            "Gemma 3 folder, which is missing");
    require(request.restart == Restart::none ||
                (!request.restart_latents.empty() &&
                 (request.stage1_conditioning.empty() || video_restart)),
            "a restart reads a latents station, and only a video restart runs stage 1 from noise "
            "and encodes its images there");
    require(request.stage1_conditioning.empty() || !request.images.empty() || conversion ||
                guide_stages[0],
            "the stage-1 media-conditioning sidecar needs images or a reference for that stage");
    require(request.stage2_conditioning.empty() || !request.images.empty() || conversion ||
                guide_stages[1],
            "the stage-2 media-conditioning sidecar needs images or a reference for that stage");
    require(request.frame_rate.numerator > 0 && request.frame_rate.denominator > 0,
            "the frame rate must be positive");
    const std::span<const float> stage1_sigmas = stage_sigmas(request, 1);
    const std::span<const float> stage2_sigmas = stage_sigmas(request, 2);
    const double fps = static_cast<double>(request.frame_rate.numerator) /
                       static_cast<double>(request.frame_rate.denominator);
    const VideoLatentShape full = video_latent_shape(request.frames, request.height, request.width);
    require(single || (full.height % 2 == 0 && full.width % 2 == 0),
            "a two-stage run needs both sides to be multiples of 64 because stage 1 runs at half "
            "size (got " +
                std::to_string(request.width) + " x " + std::to_string(request.height) + ")");
    const VideoLatentShape first =
        single ? full : VideoLatentShape{full.frames, full.height / 2, full.width / 2};
    // Each chunk's audio, and the stitched audio latent's frames, the whole clip's for one chunk;
    // none in a run without audio, which denoises the video alone: no audio tokens, noise or A/V
    // attention, and stations without audio. A chunk's stages run its own audio tokens.
    // A restart of one chunk takes its audio's frames from the station it reads. A chunked run's
    // stitched audio parts from the clip's time at every seam whose advance is not a whole number
    // of audio latent frames (chunks.hpp), up to a latent frame a seam, 5 frames short at 721
    // frames in 113/25 chunks at 24 fps; a video restart of it holds that audio whole, however many
    // frames its run made, and saves it so. A decode or stage-2 restart reads its run's own audio
    // at the station's length when the station records the run's frame rate, as every station a
    // run writes does, and at the clip's otherwise (restart_audio_frames), so that a station made
    // at another rate, as one --restart-latents names can be, is still refused. An audio restart
    // makes its audio again for the clip's frames, and a chunked restart replays its run's chunks,
    // whose audio its station holds.
    const std::vector<ChunkAudio> chunk_audio = [&] {
        std::vector<ChunkAudio> audio = request.generate_audio
                                            ? plan_chunk_audio(chunk_layouts, fps)
                                            : std::vector<ChunkAudio>{};
        if (request.restart != Restart::none && !audio_restart && !chunked && !audio.empty()) {
            const SafetensorsFile station(request.restart_latents);
            const std::string label =
                (request.source_generation ? "LTX-" + *request.source_generation + " "
                                           : std::string()) +
                "stage-" + std::to_string(resume ? 1 : request.restart_latent_stage);
            audio.front().frames = video_restart
                                       ? station_audio_frames(station, label)
                                       : restart_audio_frames(station, label, request.frame_rate,
                                                              audio.front().frames);
        }
        return audio;
    }();
    const std::int64_t audio_tokens = stitched_audio_frames(chunk_audio);
    std::int64_t most_chunk_audio = 0;
    for (const ChunkAudio& audio : chunk_audio) {
        most_chunk_audio = std::max(most_chunk_audio, audio.frames);
    }
    // A chunked run warns before it denoises when its audio parts from its video at the seams.
    if (chunked && !chunk_audio.empty() && !decode_only) {
        if (const std::optional<std::string> warning =
                chunk_audio_slip_warning(chunk_layouts, chunk_audio, request.frame_rate)) {
            emit({.kind = Kind::warning, .message = *warning});
        }
    }
    // The image placements, in each chunk's author order. The local frame stays signed.
    struct ChunkImage {
        std::size_t record;
        std::int64_t frame;
        bool anchor;
        double bias;
    };
    std::vector<std::vector<ChunkImage>> chunk_images(chunk_count);
    std::set<std::int64_t> output_frames;
    for (std::size_t i = 0; i < image_records.size(); ++i) {
        const GenerateRequest::Image& image = image_records[i];
        const auto place = [&](std::size_t chunk, std::int64_t frame, bool anchor) {
            chunk_images[chunk].push_back(
                {i, frame, anchor, image_bias(image.attention_bias, chunk)});
        };
        if (image.each_chunk) {
            for (std::size_t chunk = 0; chunk < chunk_count; ++chunk) {
                const std::int64_t frames = chunk_layouts[chunk].frames;
                const std::int64_t local = image.last ? frames - 1 : image.frame;
                require(local < frames, image.path.string() + " conditions local frame " +
                                            std::to_string(local) + ", outside chunk " +
                                            std::to_string(chunk + 1) + "'s " +
                                            std::to_string(frames) + " frames");
                place(chunk, local, false);
            }
            continue;
        }
        const std::int64_t frame = image.last ? request.frames - 1 : image.frame;
        if (frame < 0) {
            place(0, frame, false);
            continue;
        }
        const std::optional<ChunkFrame> owner = chunk_of_frame(chunk_layouts, frame);
        require(owner.has_value(), image.path.string() + " conditions frame " +
                                       std::to_string(frame) + ", outside the clip's " +
                                       std::to_string(request.frames) + " frames");
        require(output_frames.insert(frame).second,
                "two clip-time image conditions on frame " + std::to_string(frame));
        place(owner->chunk, owner->local, frame == 0 && request.anchor_first_frame);
    }
    // A chunk's conditions at a stage, in author order at the stage's strengths.
    const auto chunk_conditions = [&](std::size_t chunk, int stage) {
        std::vector<StageCondition> conditions;
        for (const ChunkImage& placed : chunk_images[chunk]) {
            const GenerateRequest::Image& image = image_records[placed.record];
            conditions.push_back({placed.frame,
                                  stage == 1 ? image.stage1_strength : image.stage2_strength,
                                  placed.anchor});
        }
        return conditions;
    };
    // LTX-2.5's generated keyframe slots, at the same pixel frames in both stages.
    const std::vector<std::int64_t> keyframe_frames =
        generated_keyframe_frames(request.frames, request.generated_keyframes);
    // A decode restart decodes the latents it reads, at the size of the stage that wrote them; a
    // run that ends after stage 1, its stage-1 latents: a draft's at half size, one stage's at the
    // output size.
    const bool decode_stage1 = decode_only ? request.restart_latent_stage == 1 : stage1_only;
    const VideoLatentShape& decoded = decode_stage1 ? first : full;
    const bool half_decode = decode_stage1 && !single;
    const std::int64_t out_width = half_decode ? request.width / 2 : request.width;
    const std::int64_t out_height = half_decode ? request.height / 2 : request.height;
    const bool encodes_images = !image_records.empty() && !decode_only;
    const bool encodes_reference =
        (conversion && !decode_only) || guide_stages[0] || guide_stages[1];
    report.audio_tokens = audio_tokens;

    check_stop();
    // The transformer, a native file or a Diffusers folder; its prompts' connectors, opened when a
    // prompt is encoded.
    const TransformerFiles transformer_files(request.transformer);
    require_folder_sources(request, transformer_files);
    std::optional<SafetensorsFile> connectors;
    const TransformerConfig config = TransformerConfig::ltx(transformer_files);
    require(config.latent_channels == 128 && config.latent_channels == kAudioChannels * kAudioBins,
            "the transformer's latents must be 128 wide");
    // The generation its files give (transformer_generation): what its recipes, its adapters and
    // its HDR follow. The keyframe embedding, which a fine-tune of LTX-2.5 may lack, stands only
    // for itself: the marker and the slots.
    const ModelGeneration generation = transformer_generation(transformer_files);
    const bool ltx25 = generation == ModelGeneration::ltx25;
    report.generation = "LTX-" + std::string(generation_name(generation));
    if (const auto declared = transformer_files.metadata().find("model_version");
        declared != transformer_files.metadata().end()) {
        report.model_version = declared->second;
    }
    report.keyframe_frames = keyframe_frames;
    require(keyframe_frames.empty() || config.keyframes,
            "the transformer has no keyframe embedding, so it provides no generated-keyframe "
            "positions");
    require(!request.mark_first_frame || config.keyframes,
            "the transformer has no keyframe embedding, so it has no keyframe marker for frame 0");
    require(!request.hdr || ltx25 || conversion,
            report.generation +
                "'s HDR is the SDR-to-HDR conversion of a reference video (--hdr-reference) with "
                "its LogC3 adapter; native HDR is LTX-2.5's");
    // An HDR run works in its generation's signal: LTX-2.3's conversion in ARRI LogC3 of Rec.709
    // light, LTX-2.5's in ACEScct of ACEScg light.
    const kernels::HdrWorking hdr_working =
        ltx25 ? kernels::HdrWorking::acescct : kernels::HdrWorking::logc3;
    // The rate the video positions count time at: an LTX-2.5 conversion's no more than its
    // IC-LoRA was trained at; the audio, the stations and the outputs keep the run's own.
    const double position_fps =
        conversion && ltx25 ? std::min(fps, kHdrConversionPositionFps) : fps;
    report.position_fps = position_fps;
    const auto reference_strength = [&](int stage) -> std::optional<double> {
        if (conversion) {
            return request.hdr_reference->strength;
        }
        return guide_stages[stage - 1] ? std::optional(request.reference_video->strength)
                                       : std::nullopt;
    };
    // The refiner's transformer and configuration, opened as the run's are, before any GPU work;
    // its own text, when it has one: a station, or its prompt with its connectors checkpoint.
    std::optional<TransformerFiles> refiner_files;
    std::optional<TransformerConfig> refiner_config;
    std::optional<SafetensorsFile> refiner_connectors;
    const bool refiner_station = refiner != nullptr && !refiner->text_conditioning.empty();
    const bool refiner_prompt = refiner != nullptr && !refiner_station && refiner->prompt;
    // Stage 2's audio as it runs (GenerateRequest::refiner_audio), whatever runs the stage; a run
    // without audio runs it on the video alone. Its audio tokens: stage 1's, refined or held
    // frozen, or none for the video alone.
    const RefinerAudio stage2_audio =
        audio_tokens > 0 ? request.refiner_audio : RefinerAudio::isolated;
    const std::int64_t stage2_audio_tokens =
        stage2_audio == RefinerAudio::isolated ? 0 : audio_tokens;
    // The most audio tokens each stage's forward holds: its largest chunk's, the clip's for one.
    const std::int64_t stage1_audio_capacity = audio_tokens > 0 ? most_chunk_audio : 0;
    const std::int64_t stage2_audio_capacity = stage2_audio_tokens > 0 ? most_chunk_audio : 0;
    if (!stage1_only && !decode_only) {
        report.stage2_audio = refiner_audio_name(stage2_audio);
    }
    // A chunked run's stage-2 exposure as it runs or, for a draft or a decode, as the run resolved
    // it, which a restart replays.
    if (chunked) {
        report.chunk_exposure = std::string(chunk_exposure_name(request.chunks->exposure));
    }
    // Stage 2's transformer's generation: the refiner's, as its files give it, or the run's.
    ModelGeneration stage2_generation = generation;
    if (refiner != nullptr) {
        refiner_files.emplace(refiner->transformer);
        refiner_config = TransformerConfig::ltx(*refiner_files);
        const TransformerConfig& rc = *refiner_config;
        const std::string name = "the refiner " + refiner->transformer.string();
        require(rc.latent_channels == config.latent_channels,
                name + " has latents " + std::to_string(rc.latent_channels) +
                    " wide, and the run's are " + std::to_string(config.latent_channels));
        require(keyframe_frames.empty() || rc.keyframes,
                name + " has no keyframe embedding, so it refines no generated keyframe slots");
        const ModelGeneration refiner_generation = transformer_generation(*refiner_files);
        stage2_generation = refiner_generation;
        if (refiner_prompt) {
            refiner_connectors.emplace(refiner->text_connectors);
            require(transformer_generation(*refiner_connectors) == refiner_generation,
                    refiner->text_connectors.string() + " holds LTX-" +
                        std::string(generation_name(transformer_generation(*refiner_connectors))) +
                        "'s text connectors, and " + name + " is LTX-" +
                        std::string(generation_name(refiner_generation)) + "'s");
            const TextEncoderConfig encoder = TextEncoderConfig::ltx(*refiner_connectors);
            require(encoder.video.dim == rc.video.dim &&
                        (stage2_audio_tokens == 0 || encoder.audio.dim == rc.audio.dim),
                    refiner->text_connectors.string() + "'s connectors write text " +
                        std::to_string(encoder.video.dim) + " and " +
                        std::to_string(encoder.audio.dim) + " wide, not the refiner's " +
                        std::to_string(rc.video.dim) + " and " + std::to_string(rc.audio.dim));
        } else if (!refiner_station) {
            require(rc.video.dim == config.video.dim &&
                        (stage2_audio_tokens == 0 || rc.audio.dim == config.audio.dim),
                    name + " reads text " + std::to_string(rc.video.dim) + " and " +
                        std::to_string(rc.audio.dim) +
                        " wide, which the run's own text conditioning is not");
        }
        report.refiner =
            RefinerReport{.transformer = refiner->transformer.string(),
                          .generation = "LTX-" + std::string(generation_name(refiner_generation)),
                          .text_source = refiner_station  ? "station"
                                         : refiner_prompt ? "encoded"
                                                          : "run",
                          .audio = std::string(refiner_audio_name(stage2_audio))};
    }
    // Stage 2's transformer: the refiner's, or the run's.
    const TransformerConfig& stage2_config = refiner != nullptr ? *refiner_config : config;
    // Each chunk's latent grid at a stage: stage 1's at half size, or at the output size as the
    // only stage; stage 2's at the output size. One chunk's is the clip's.
    const auto chunk_grid = [&](std::size_t chunk, int stage) {
        const VideoLatentShape& clip = stage == 1 ? first : full;
        return VideoLatentShape{chunk_layouts[chunk].latent_frames(), clip.height, clip.width};
    };
    // Each chunk's stream at each stage, its carried latent frames held fixed; a text-to-audio
    // run's stages have no video stream, so no video tokens. A refiner's stream is built for its
    // transformer: LTX-2.5's keyframe marker and slots only when it has the keyframe embedding.
    std::vector<ConditionedVideo> stage1_streams, stage2_streams;
    std::int64_t most_stage1 = 0, most_stage2 = 0;
    for (std::size_t chunk = 0; chunk < chunk_count; ++chunk) {
        const std::int64_t carried = chunk_layouts[chunk].carried_latents();
        stage1_streams.push_back(
            audio_only ? ConditionedVideo{}
                       : condition_video(chunk_grid(chunk, 1), position_fps,
                                         chunk_conditions(chunk, 1), keyframe_frames,
                                         request.mark_first_frame, reference_strength(1), carried));
        stage2_streams.push_back(
            audio_only
                ? ConditionedVideo{}
                : condition_video(chunk_grid(chunk, 2), position_fps, chunk_conditions(chunk, 2),
                                  stage2_config.keyframes
                                      ? std::span<const std::int64_t>(keyframe_frames)
                                      : std::span<const std::int64_t>(),
                                  request.mark_first_frame && stage2_config.keyframes,
                                  reference_strength(2), carried));
        most_stage1 = std::max(most_stage1, stage1_streams.back().tokens);
        most_stage2 = std::max(most_stage2, stage2_streams.back().tokens);
    }
    // The first chunk's streams: the clip's when it runs as one, whose slots they hold.
    const ConditionedVideo& stage1_stream = stage1_streams.front();
    const ConditionedVideo& stage2_stream = stage2_streams.front();
    report.stage1_video_tokens = most_stage1;
    report.stage2_video_tokens = most_stage2;
    // Like the original reference-image bias, image biases apply to generated base queries. An
    // anchor and carried frames can supply keys while their held rows stay unbiased as queries.
    const auto attention_biases = [&](std::size_t chunk, int stage,
                                      const ConditionedVideo& stream) {
        std::vector<SelfAttentionBias> ranges;
        const VideoLatentShape grid = chunk_grid(chunk, stage);
        const std::int64_t frame_tokens = grid.width * grid.height;
        const auto& placements = chunk_images[chunk];
        for (std::size_t image = 0; image < placements.size(); ++image) {
            if (const auto bias = static_cast<float>(placements[image].bias); bias != 0.0f) {
                ranges.push_back({.keys = {stream.first_rows[image], frame_tokens}, .value = bias});
            }
        }
        if (ranges.empty()) {
            return ranges;
        }
        std::int64_t first_generated = 0;
        while (first_generated < stream.base_tokens &&
               stream.mask[static_cast<std::size_t>(first_generated)] == 0.0f) {
            ++first_generated;
        }
        if (first_generated == stream.base_tokens) {
            return std::vector<SelfAttentionBias>();
        }
        // Adjacent keys with one value still fit the original rectangular bias.
        std::ranges::sort(ranges, {},
                          [](const SelfAttentionBias& bias) { return bias.keys.first; });
        std::size_t count = 0;
        for (const SelfAttentionBias& range : ranges) {
            if (count > 0) {
                SelfAttentionBias& last = ranges[count - 1];
                if (last.value == range.value &&
                    last.keys.first + last.keys.count == range.keys.first) {
                    last.keys.count += range.keys.count;
                    continue;
                }
            }
            ranges[count++] = range;
            ranges[count - 1].queries = {first_generated, stream.base_tokens - first_generated};
        }
        ranges.resize(count);
        return ranges;
    };
    struct BiasPipelines {
        bool one = false;
        bool multiple = false;
    };
    std::array<std::vector<std::vector<SelfAttentionBias>>, 2> stage_biases;
    std::array<BiasPipelines, 2> bias_pipelines{};
    const auto stage_denoises = [&](int stage) {
        return !decode_only && (stage == 1 ? !resume : !stage1_only);
    };
    for (int stage : {1, 2}) {
        if (!stage_denoises(stage)) {
            continue;
        }
        auto& all = stage_biases[stage - 1];
        BiasPipelines& needed = bias_pipelines[stage - 1];
        const auto& streams = stage == 1 ? stage1_streams : stage2_streams;
        for (std::size_t chunk = 0; chunk < chunk_count; ++chunk) {
            const auto& applied = all.emplace_back(attention_biases(chunk, stage, streams[chunk]));
            needed.one |= applied.size() == 1;
            needed.multiple |= applied.size() > 1;
            for (const ChunkImage& placed : chunk_images[chunk]) {
                const auto& image = image_records[placed.record];
                report.images.push_back(
                    {.record = placed.record,
                     .stage = stage,
                     .chunk = chunked ? std::optional(chunk) : std::nullopt,
                     .frame = placed.frame,
                     .each_chunk = image.each_chunk,
                     .last = image.last,
                     .anchor = placed.anchor,
                     .strength = stage == 1 ? image.stage1_strength : image.stage2_strength,
                     .attention_bias = placed.bias});
            }
        }
        const auto& sparse =
            stage == 1 ? request.stage1_sparse_attention : request.stage2_sparse_attention;
        require(
            !(needed.one || needed.multiple) || !sparse.active(),
            "image attention bias needs dense self-attention in stage " + std::to_string(stage));
    }
    // Unset, each stage's sampler is the generation's, or for a conversion deterministic Euler, as
    // Lightricks samples its HDR IC-LoRAs.
    const Sampler generation_sampler = ltx25 && !conversion ? Sampler::ancestral : Sampler::euler;
    // A refiner's stage, unset, samples as its own generation does.
    const Sampler stage2_generation_sampler =
        refiner != nullptr
            ? (stage2_generation == ModelGeneration::ltx25 ? Sampler::ancestral : Sampler::euler)
            : generation_sampler;
    const std::array samplers = {request.stage1_sampler.value_or(generation_sampler),
                                 request.stage2_sampler.value_or(stage2_generation_sampler)};
    const auto name = [](Sampler sampler) {
        return sampler == Sampler::ancestral ? "ancestral" : "deterministic";
    };
    report.stage1_sampler = name(samplers[0]);
    report.stage2_sampler = name(samplers[1]);
    // Each stage the run denoises, its schedule; empty for one it does not.
    const std::span<const float> denoised1 =
        stage_denoises(1) ? stage1_sigmas : std::span<const float>();
    const std::span<const float> denoised2 =
        stage_denoises(2) ? stage2_sigmas : std::span<const float>();
    // Each stage's adapters, for the stages the run denoises: its profile over its schedule, whose
    // weights give its receipts, and its steps grouped by the profile each runs with. A stage
    // binds its segments' profiles in turn, rebinding where an entry's sigma window or list of
    // strengths starts, stops or changes the entry; without either, a stage has one segment,
    // whose profile is the stage's.
    check_adapter_sigma_windows(request.adapters, denoised1, denoised2);
    check_adapter_step_lists(request.adapters, denoised1, denoised2);
    // Each stage's temporal coherence over its schedule, for the stages the run denoises: each
    // step's tau, none for a stage it does not denoise. It steadies the video a run generates.
    check_coherence_request(request.coherence, denoised1, denoised2);
    const auto coherence_steps = [&](int stage, std::span<const float> sigmas) {
        StageCoherenceSteps steps{
            .window = request.coherence.frames,
            .keep_conditions = request.coherence.conditions == CoherenceConditions::keep};
        if (!sigmas.empty()) {
            steps.taus = request.coherence.stage(stage).step_taus(sigmas);
        }
        return steps;
    };
    const std::array<StageCoherenceSteps, 2> coherence = {coherence_steps(1, denoised1),
                                                          coherence_steps(2, denoised2)};
    require(request.coherence.stage2.strength == 0.0 || decode_only || draft || !single,
            "temporal coherence's stage-2 strength takes stage 2's steps, and a run of one stage "
            "has none");
    require((!coherence[0].active() && !coherence[1].active()) || (!audio_only && !frozen),
            "temporal coherence steadies the video a run generates: text to audio has none, and "
            "a frozen video is held as it is");
    require(request.layer_tap.empty() || (!audio_only && !frozen && !decode_only),
            "the layer tap tapes a step that denoises the video: text to audio, a frozen video and "
            "a decode restart have none");
    require(request.layer_tap.empty() || !request.rank26_feed_forward,
            "the layer tap needs the video feed-forward's dense products: rank26 off or "
            "projections");
    // A stage the run does not denoise takes neither, so its lists of strengths need not fit a
    // schedule it never runs.
    const auto profile_of = [&](int stage, std::span<const float> sigmas) {
        return sigmas.empty() ? std::vector<StageAdapter>()
                              : adapter_profile_for_stage(request.adapters, stage, sigmas);
    };
    const auto segments_of = [&](int stage, std::span<const float> sigmas) {
        return sigmas.empty() ? std::vector<AdapterSegment>()
                              : adapter_segments(request.adapters, stage, sigmas);
    };
    const std::array<std::vector<StageAdapter>, 2> adapter_profiles = {profile_of(1, denoised1),
                                                                       profile_of(2, denoised2)};
    const std::array<std::vector<AdapterSegment>, 2> stage_segments = {segments_of(1, denoised1),
                                                                       segments_of(2, denoised2)};
    std::array<std::shared_ptr<const AdapterWeights>, 2> adapter_weights;
    if (!decode_only) {
        for (int stage = resume ? 2 : 1; stage <= (stage1_only ? 1 : 2); ++stage) {
            const auto& profile = adapter_profiles[stage - 1];
            if (guide_stages[stage - 1]) {
                for (const StageAdapter& adapter : profile) {
                    check_reference_video_adapter(adapter.path, stage);
                }
            }
            // A refiner's stage places its profile on the refiner's own tensors.
            const bool refined = stage == 2 && refiner != nullptr;
            if (stage == 2 && !refined && adapter_profiles[0] == profile && adapter_weights[0]) {
                adapter_weights[1] = adapter_weights[0];
            } else if (!profile.empty()) {
                adapter_weights[stage - 1] = std::make_shared<AdapterWeights>(
                    refined ? *refiner_files : transformer_files, profile,
                    refined ? stage2_generation : generation, request.check_adapter_weights,
                    request.stop);
            }
        }
    }
    // A segment's weights, made once: the stage's own for its profile, as every segment's is
    // without windows; the run's transformer's or, for a refiner's stage, the refiner's.
    std::array<
        std::vector<std::pair<std::vector<StageAdapter>, std::shared_ptr<const AdapterWeights>>>, 2>
        segment_weights;
    const auto weights_for =
        [&](int stage,
            const std::vector<StageAdapter>& profile) -> std::shared_ptr<const AdapterWeights> {
        if (profile.empty()) {
            return nullptr;
        }
        if (profile == adapter_profiles[stage - 1]) {
            return adapter_weights[stage - 1];
        }
        const bool refined = stage == 2 && refiner != nullptr;
        auto& made = segment_weights[refined ? 1 : 0];
        for (const auto& [own, weights] : made) {
            if (own == profile) {
                return weights;
            }
        }
        made.emplace_back(profile, std::make_shared<AdapterWeights>(
                                       refined ? *refiner_files : transformer_files, profile,
                                       refined ? stage2_generation : generation,
                                       request.check_adapter_weights, request.stop));
        return made.back().second;
    };
    const auto report_adapters = [&](int stage) {
        if (const auto& weights = adapter_weights[stage - 1]) {
            for (AdapterReceipt receipt : weights->receipts()) {
                receipt.stage = stage;
                report.adapters.push_back(std::move(receipt));
                emit({.kind = Kind::adapter,
                      .phase = Phase::load_transformer,
                      .stage = stage,
                      .adapter = &report.adapters.back()});
            }
        }
        // A conversion's IC-LoRA fits the transformer whole before the stage denoises.
        if (conversion && !request.hdr_reference->adapter.empty()) {
            check_hdr_adapter_placement(report.adapters, request.hdr_reference->adapter, stage);
        }
    };
    const std::filesystem::path& vae_path =
        request.video_vae.empty() ? request.transformer : request.video_vae;
    const std::filesystem::path& audio_path =
        request.audio_vae.empty() ? request.transformer : request.audio_vae;

    runtime::Gpu gpu;
    gpu.set_timing(true);
    // The layer tap's tape, its directory checked before anything loads; each stage's transformer
    // takes it, and the first step that denoises the video fills it.
    std::optional<LayerTap> layer_tap;
    if (!request.layer_tap.empty()) {
        layer_tap.emplace(gpu, request.layer_tap, request.layer_tap_rows);
    }
    // The latents live through both stages and the decodes; the transformer only through the
    // stages. Each stage's video stream holds its latent's tokens, then the tokens its
    // conditions append, zeros, which the stage drops when it ends. A text-to-audio run has the
    // audio latent alone.
    // A chunk's stage runs in these, sized for the largest chunk's streams. The clip's latents,
    // stitched from the chunks', are its own when it runs as one chunk; with several, buffers of
    // their own, which each chunk's stage writes its latents into after those it carried in.
    Buffer stage1_video =
        audio_only ? Buffer() : latent_buffer(gpu, most_stage1, "stage 1 video latent");
    Buffer stage2_video =
        audio_only ? Buffer() : latent_buffer(gpu, most_stage2, "stage 2 video latent");
    Buffer audio =
        audio_tokens > 0 ? latent_buffer(gpu, most_chunk_audio, "audio latent") : Buffer();
    Buffer stitched1, stitched2, stitched_audio;
    std::vector<Buffer> preview_upscaled, preview_start;
    if (chunked) {
        stitched1 = latent_buffer(gpu, first.tokens(), "stage 1 stitched video latent");
        stitched2 = latent_buffer(gpu, full.tokens(), "stage 2 stitched video latent");
        stitched_audio =
            audio_tokens > 0 ? latent_buffer(gpu, audio_tokens, "stitched audio latent") : Buffer();
    }
    const Buffer& clip1 = chunked ? stitched1 : stage1_video;
    const Buffer& clip2 = chunked ? stitched2 : stage2_video;
    const Buffer& clip_audio = chunked ? stitched_audio : audio;
    const TensorView stage1_view =
        audio_only ? TensorView{} : latent_rows(clip1, 0, first.tokens());
    const TensorView stage2_view = audio_only ? TensorView{} : latent_rows(clip2, 0, full.tokens());
    const TensorView audio_view = audio_tokens > 0
                                      ? runtime::view(clip_audio, DType::f16, {audio_tokens, 128})
                                      : TensorView{};
    const TensorView* const audio_station = audio_tokens > 0 ? &audio_view : nullptr;
    // The slots' tokens after each stage, a latent of one frame per slot.
    const TensorView stage1_slots =
        audio_only
            ? TensorView{}
            : latent_rows(stage1_video, stage1_stream.slots.first, stage1_stream.slots.count);
    const TensorView stage2_slots =
        audio_only
            ? TensorView{}
            : latent_rows(stage2_video, stage2_stream.slots.first, stage2_stream.slots.count);
    const bool slots = !keyframe_frames.empty();

    // A restart's latents first, read and checked: stage 1's for stage 2, with the audio and the
    // slots stage 2 refines; or the latents a decode reads.
    std::optional<NoiseState> resumed;
    if (request.restart != Restart::none) {
        const int latent_stage = resume ? 1 : request.restart_latent_stage;
        const std::string stage_name = "stage-" + std::to_string(latent_stage);
        const std::string phase = "LTX-2: load " + stage_name + " latents";
        const auto load_start = Clock::now();
        start_phase(Phase::load_latents, phase, latent_stage);
        const SafetensorsFile station(request.restart_latents);
        // The latents' generation, when the saved run records it, and their stage.
        const std::string label =
            (request.source_generation ? "LTX-" + *request.source_generation + " "
                                       : std::string()) +
            stage_name;
        const bool from_stage1 = latent_stage == 1;
        // A run with audio reads the station's audio, which its stage 2 refines or its decode
        // decodes; one without leaves any there unread. A text-to-audio run's decode reads the
        // audio alone. An audio restart reads the video alone, into the latent its one stage
        // holds, and generates the audio again.
        if (audio_restart) {
            read_latent_station(station, label, first, stage1_view, nullptr, nullptr, false);
        } else if (video_restart) {
            // The audio alone, which the stages hold, beside a video generated from noise.
            read_latent_station(station, label, first, TensorView{}, audio_station, nullptr, false);
        } else {
            read_latent_station(station, label, from_stage1 ? first : full,
                                from_stage1 ? stage1_view : stage2_view, audio_station,
                                slots ? (from_stage1 ? &stage1_slots : &stage2_slots) : nullptr,
                                resume);
        }
        resumed = station_noise(station.metadata(), station.path().string());
        end_phase(Phase::load_latents, phase, latent_stage, seconds_since(load_start));
        // Stage 2 draws its noise on from where stage 1 left the stream, with either generator.
        require(!resume || resumed.has_value(),
                station.path().string() + ": the " + label +
                    " latents record no noise position for stage 2 to resume from; generate stage "
                    "1 again with this version");
    }
    // A restart writes again what it read, so the bundle it writes can be restarted in turn.
    const auto write_again = [&](const std::filesystem::path& from, const std::filesystem::path& to,
                                 Phase kind, int stage, const std::string& phase) {
        if (to.empty()) {
            return;
        }
        const auto save_start = Clock::now();
        start_phase(kind, phase, stage);
        copy_station(from, to, request.leftovers);
        end_phase(kind, phase, stage, seconds_since(save_start));
    };
    // A frozen video file's frames, encoded into the latent its one stage holds.
    if (frozen_file) {
        const auto encode_start = Clock::now();
        const char* const name = "LTX-2: encode the frozen video";
        start_phase(Phase::encode_video, name, 1, request.frames, "frame");
        {
            const SafetensorsFile vae_file(vae_path);
            ReferenceEncoder encoder(gpu, vae_file);
            const std::int64_t shape[] = {first.frames, first.height, first.width, 128};
            encoder.encode(request.frozen_video->path, request.frames, request.width,
                           request.height, std::nullopt, kernel_fit(request.frozen_video->fit),
                           runtime::view(stage1_video, DType::f16, shape));
        }
        end_phase(Phase::encode_video, name, 1, seconds_since(encode_start), request.frames);
    }
    // A frozen audio file's sound: its samples read into pages the GPU reads, encoded by the audio
    // VAE's encoder, and the latent's first frames, those a clip of the run's frames takes, held
    // by both stages. The samples are the MP4's sound, in place of a decode.
    std::optional<runtime::Pages> sound_pages;
    if (frozen_audio_file) {
        const auto encode_start = Clock::now();
        const char* const name = "LTX-2: encode the frozen audio";
        start_phase(Phase::encode_audio, name, 1);
        const GenerateRequest::FrozenAudio& sound = *request.frozen_audio;
        const auto values_read =
            static_cast<std::size_t>(sound.samples) * static_cast<std::size_t>(sound.channels);
        sound_pages = runtime::allocate_pages(values_read * sizeof(float));
        media::read_audio(sound.path, sound.samples, page_floats(*sound_pages, values_read));
        {
            const SafetensorsFile audio_file(audio_path);
            const AudioEncoderConfig encoder_config = AudioEncoderConfig::ltx(audio_file);
            const std::int64_t encoded = encoder_config.latent_frames(encoder_config.mel_frames(
                encoder_config.resampled_frames(sound.samples, sound.sample_rate)));
            require(encoded >= audio_tokens,
                    sound.path.string() + ": its " + std::to_string(sound.samples) +
                        " samples encode " + std::to_string(encoded) +
                        " audio latents, fewer than the " + std::to_string(audio_tokens) +
                        " the clip's frames take");
            AudioEncoder encoder(gpu, audio_file, encoder_config, {});
            const Buffer pcm =
                gpu.wrap_memory(runtime::HostBytes(sound_pages->bytes()), sound_pages->memory,
                                runtime::Residency::activations, "frozen audio samples");
            const Buffer latent = latent_buffer(gpu, encoded, "frozen audio latent");
            encoder.encode(runtime::view(pcm, DType::f32, {sound.samples, sound.channels}),
                           sound.sample_rate, latent_rows(latent, 0, encoded));
            const kernels::ValueKernels values(gpu);
            runtime::CommandBuffer commands = gpu.begin("frozen audio into the held latent");
            kernels::encode_map(values, commands, latent_rows(latent, 0, audio_tokens), audio_view);
            gpu.wait(gpu.commit(commands));
        }
        end_phase(Phase::encode_audio, name, 1, seconds_since(encode_start));
    }
    if (decode_only) {
        report.initial_noise = resumed;
        write_again(
            request.restart_latents,
            request.restart_latent_stage == 1 && !single ? request.stage1_latents
                                                         : request.final_latents,
            Phase::save_latents, request.restart_latent_stage,
            "LTX-2: save stage " + std::to_string(request.restart_latent_stage) + " latents");
    }

    // The text another seed's run kept, when it is this run's own: the same prompt or station, text
    // encoder and transformer. A restart shares nothing.
    std::optional<SharedConditioning::Text>* const kept =
        request.shared != nullptr && request.restart == Restart::none ? &request.shared->text
                                                                      : nullptr;
    const bool reused =
        kept != nullptr && kept->has_value() && same_text(**kept, run_text_key(request));
    const bool encodes_prompt = !reused && request.prompt.has_value();
    // A refiner's own text, kept as the run's is, under the refiner's transformer and connectors.
    const SharedConditioning::Text refiner_key =
        refiner != nullptr
            ? text_key(refiner_prompt ? refiner->prompt : std::nullopt, refiner->text_conditioning,
                       refiner_prompt ? refiner->text_encoder : std::filesystem::path(),
                       refiner->transformer,
                       refiner_prompt ? refiner->text_connectors : std::filesystem::path(),
                       request.prompt_weights)
            : SharedConditioning::Text{};
    std::optional<SharedConditioning::Text>* const refiner_kept =
        kept != nullptr && (refiner_station || refiner_prompt) ? &request.shared->refiner_text
                                                               : nullptr;
    const bool refiner_reused = refiner_kept != nullptr && refiner_kept->has_value() &&
                                same_text(**refiner_kept, refiner_key);
    const bool encodes_refiner_prompt = refiner_prompt && !refiner_reused;
    // Stage 2 runs on a transformer made for it alone: the refiner's, or the run's own made again
    // without audio tokens when stage 2 runs the video alone after a stage 1 with audio.
    const bool own_stage2 =
        !stage1_only && (refiner != nullptr || stage2_audio_tokens != audio_tokens);
    const auto transformer_bias_pipelines = [&](int stage) {
        BiasPipelines needed = bias_pipelines[stage - 1];
        if (stage == 1 && !own_stage2) {
            needed.one |= bias_pipelines[1].one;
            needed.multiple |= bias_pipelines[1].multiple;
        }
        return needed;
    };

    // The product family of the prompt and the denoising, made now. First, every pipeline the
    // prompt's encoding will run, when the run encodes one; then every pipeline the stages will
    // run, built while the prompt encodes; with them, the pipelines of the kernel families the
    // decoding will make, built and dropped so that their own builds find them compiled. A run
    // builds only for the parts it runs: a decode restart nothing here, a run without audio
    // nothing for audio. Cold, these are seconds of compiles; warm, a few milliseconds.
    // The run's transformer runs both stages, or stage 1 alone when stage 2 has a transformer of
    // its own or a run stops after stage 1; it is made for the most tokens of the stages it runs.
    const std::int64_t most_video =
        stage1_only || own_stage2 ? most_stage1 : std::max(most_stage1, most_stage2);
    const TransformerOptions transformer_options{.rank26_feed_forward = request.rank26_feed_forward,
                                                 .rank26_projections = request.rank26_projections};
    // The audio decode's options, which the early builds and the decode share.
    const AudioDecodeOptions audio_options{};
    std::optional<kernels::ProductKernels> denoise_kernels;
    std::optional<runtime::PipelineBatch> ahead;
    if (!decode_only) {
        denoise_kernels.emplace(gpu);
        std::vector<std::function<void()>> jobs;
        if (encodes_prompt) {
            jobs = prompt_pipeline_builds(gpu, *denoise_kernels, request.text_encoder,
                                          connectors_file(request, transformer_files, connectors));
        }
        // The refiner's prompt, encoded after the run's.
        if (encodes_refiner_prompt) {
            for (std::function<void()>& build : prompt_pipeline_builds(
                     gpu, *denoise_kernels, refiner->text_encoder, *refiner_connectors)) {
                jobs.push_back(std::move(build));
            }
        }
        // The stages' rows, each chunk's, once each; the text context's come later, and choose no
        // product but by being.
        const auto add_rows = [](std::vector<StageRows>& to, StageRows rows) {
            const bool known = std::ranges::any_of(to, [&](const StageRows& other) {
                return other.video_tokens == rows.video_tokens &&
                       other.audio_tokens == rows.audio_tokens &&
                       other.video_context == rows.video_context &&
                       other.audio_context == rows.audio_context &&
                       other.video_runs == rows.video_runs;
            });
            if (!known) {
                to.push_back(std::move(rows));
            }
        };
        std::vector<StageRows> stages, stage2_rows;
        for (std::size_t chunk = 0; chunk < chunk_count; ++chunk) {
            const std::int64_t chunk_audio_tokens =
                audio_tokens > 0 ? chunk_audio[chunk].frames : 0;
            if (!resume) {
                const ConditionedVideo& stream = stage1_streams[chunk];
                add_rows(stages, {stream.tokens, chunk_audio_tokens, stream.tokens > 0 ? 1 : 0,
                                  chunk_audio_tokens > 0 ? 1 : 0, mask_runs(stream.mask)});
            }
            const ConditionedVideo& stream = stage2_streams[chunk];
            const std::int64_t stage2_chunk_audio =
                stage2_audio_tokens > 0 ? chunk_audio_tokens : 0;
            add_rows(stage2_rows, {stream.tokens, stage2_chunk_audio, 1,
                                   stage2_chunk_audio > 0 ? 1 : 0, mask_runs(stream.mask)});
        }
        if (!stage1_only && !own_stage2) {
            for (StageRows& rows : stage2_rows) {
                add_rows(stages, std::move(rows));
            }
        }
        if (!stages.empty()) {
            for (std::function<void()>& build :
                 Transformer::pipeline_builds(*denoise_kernels, config, transformer_options,
                                              most_video, audio_tokens > 0, stages)) {
                jobs.push_back(std::move(build));
            }
        }
        // Stage 2's own transformer's, for its stage alone: the refiner's, or the run's for the
        // video alone.
        if (own_stage2) {
            for (std::function<void()>& build : Transformer::pipeline_builds(
                     *denoise_kernels, refiner != nullptr ? *refiner_config : config,
                     transformer_options, most_stage2, stage2_audio_tokens > 0, stage2_rows)) {
                jobs.push_back(std::move(build));
            }
        }
        // Stage 2's restyle's, and its gauge readings'.
        if (adain_runs) {
            for (std::function<void()>& build : LatentAdain::pipeline_builds(gpu)) {
                jobs.push_back(std::move(build));
            }
        }
        // Sol-Attn's kernels, made and dropped, and its attention for each sparse stage's video
        // tokens, each on its own transformer's heads: stage 1's on the run's, stage 2's on the
        // refiner's when it runs stage 2.
        struct SparseStage {
            int heads;
            std::int64_t tokens;
            bool first_order;
        };
        std::vector<SparseStage> sparse_stages;
        const auto add_sparse = [&](int heads, std::int64_t tokens, bool first_order) {
            const bool known = std::ranges::any_of(sparse_stages, [&](const SparseStage& stage) {
                return stage.heads == heads && stage.tokens == tokens &&
                       stage.first_order == first_order;
            });
            if (!known) {
                sparse_stages.push_back({heads, tokens, first_order});
            }
        };
        for (std::size_t chunk = 0; chunk < chunk_count; ++chunk) {
            if (!resume && request.stage1_sparse_attention.active()) {
                add_sparse(config.video.heads, stage1_streams[chunk].tokens,
                           request.stage1_sparse_attention.refinement.first_order);
            }
            if (!stage1_only && request.stage2_sparse_attention.active()) {
                add_sparse(stage2_config.video.heads, stage2_streams[chunk].tokens,
                           request.stage2_sparse_attention.refinement.first_order);
            }
        }
        for (const SparseStage& stage : sparse_stages) {
            jobs.emplace_back([&gpu, stage] {
                const kernels::SparseAttention sparse(gpu, stage.heads);
                sparse.build_for(stage.tokens, stage.first_order);
            });
        }
        // Temporal coherence's kernels, made and dropped, so that each coherent stage's
        // transformer finds them compiled.
        if (coherence[0].active() || coherence[1].active()) {
            jobs.emplace_back([&gpu] { const CoherenceKernels built(gpu); });
        }
        // The diffusion decoder's construction, when the run decodes with it. A file that does
        // not hold one builds nothing here; the decode reports it, after the stages have saved
        // their latents.
        const bool decodes_video = !request.video.empty() || !request.frames_out.empty() ||
                                   !request.vae_frames.empty() || !request.exr_frames.empty();
        if ((decodes_video || previews) && request.video_decoder == VideoDecoderKind::diffusion) {
            try {
                const SafetensorsFile vae_file(vae_path);
                for (std::function<void()>& build :
                     DiffusionVideoDecoder::pipeline_builds(gpu, *denoise_kernels, vae_file)) {
                    jobs.push_back(std::move(build));
                }
            } catch (const Error&) {
            }
        }
        // The video self-attention's biased pipelines, on each transformer that runs a stage.
        const auto biased_attention = [&](const TransformerConfig& c, BiasPipelines needed) {
            if (needed.one || needed.multiple) {
                jobs.emplace_back([&gpu, heads = c.video.heads, dim = c.video.head_dim, needed] {
                    const kernels::DenseAttention attention(gpu, heads, dim, needed.one, false,
                                                            needed.multiple);
                });
            }
        };
        biased_attention(config, transformer_bias_pipelines(1));
        if (own_stage2) {
            biased_attention(stage2_config, transformer_bias_pipelines(2));
        }
        // The text attention's weighted pipelines, each stream's, on each transformer that runs a
        // stage.
        if (request.prompt_weights) {
            const auto weighted_attention = [&](const TransformerConfig& c, bool audio) {
                const auto build = [&](const StreamConfig& stream) {
                    jobs.emplace_back([&gpu, heads = stream.heads, dim = stream.head_dim] {
                        const kernels::DenseAttention attention(gpu, heads, dim, false, true);
                    });
                };
                if (!audio_only) {
                    build(c.video);
                }
                if (audio) {
                    build(c.audio);
                }
            };
            weighted_attention(config, audio_tokens > 0);
            if (refiner != nullptr && !stage1_only) {
                weighted_attention(*refiner_config, stage2_audio_tokens > 0);
            }
        }
        // The upscaler runs on the conv decoders' kernels too.
        const bool convolutions = request.video_decoder != VideoDecoderKind::diffusion ||
                                  audio_tokens > 0 || upscales || encodes_images ||
                                  encodes_reference;
        jobs.emplace_back([&gpu, convolutions] { const VaeKernels vae(gpu, convolutions); });
        if (audio_tokens > 0) {
            jobs.emplace_back([&gpu] { const VocoderKernels vocoder(gpu); });
            for (std::function<void()>& build :
                 audio_pipeline_builds(*denoise_kernels, audio_options)) {
                jobs.push_back(std::move(build));
            }
        }
        ahead.emplace(std::move(jobs));
    }

    // A text station's prompt weights apply to a run that reads prompt weights; another leaves
    // them out, and a warning names the station.
    const auto station_weights = [&](TextConditioning& read, const std::string& station) {
        if (request.prompt_weights || !has_text_weights(read)) {
            return;
        }
        set_text_weights(gpu, read, {}, {});
        emit({.kind = Kind::warning,
              .message = station +
                         " holds prompt weights, which apply only with prompt weights on; this "
                         "run leaves them out"});
    };
    const auto text_start = Clock::now();
    TextConditioning text;
    if (reused) {
        start_phase(Phase::load_text, "LTX-2: shared text conditioning");
        text = upload_text(gpu, **kept, config.video.dim, config.audio.dim);
        report.prompt = (*kept)->prompt_report;
        end_phase(Phase::load_text, "LTX-2: shared text conditioning", 0,
                  seconds_since(text_start));
    } else if (request.prompt) {
        start_phase(Phase::encode_prompt, "LTX-2: encode prompt");
        // On the family whose early batch builds its pipelines; a run without one has its own.
        std::optional<kernels::ProductKernels> own_kernels;
        const kernels::ProductKernels& text_kernels =
            denoise_kernels ? *denoise_kernels : own_kernels.emplace(gpu);
        EncodedPrompt encoded = encode_prompt(
            gpu, text_kernels, request.text_encoder,
            connectors_file(request, transformer_files, connectors), *request.prompt, kPromptTokens,
            DType::f32, denoise_kernels.has_value(), request.prompt_weights);
        text = encoded_text(gpu, encoded);
        report.prompt = encoded.report;
        emit({.kind = Kind::ended,
              .phase = Phase::encode_prompt,
              .name = "LTX-2: encode prompt",
              .seconds = report.prompt->seconds,
              .prompt = &*report.prompt});
    } else if (!decode_only) {
        start_phase(Phase::load_text, "LTX-2: load text conditioning");
        const SafetensorsFile text_file(request.text_conditioning);
        if (const std::optional<std::string> warning =
                check_text_conditioning(text_file, generation, request.unconditional)) {
            emit({.kind = Kind::warning, .message = *warning});
        }
        text = read_text_conditioning(gpu, text_file, config.video.dim, config.audio.dim);
        station_weights(text, request.text_conditioning.string());
        end_phase(Phase::load_text, "LTX-2: load text conditioning", 0, seconds_since(text_start));
        if (resume) {
            write_again(request.text_conditioning, request.text_conditioning_output,
                        Phase::save_text, 0, "LTX-2: save text conditioning");
        }
    }
    if (kept != nullptr && !reused) {
        *kept = kept_text(run_text_key(request), text, config.video.dim, config.audio.dim,
                          report.prompt);
    }
    report.context_rows = text.rows;
    // The chunk prompts' text, before stage 1 too: each prompt another seed's run kept, the run's
    // text station's encoding of it, or encoded once with the run's text encoder and connectors;
    // chunk prompt k is chunk_texts[k - 1]. Only the prompts a chunk takes: chunk k > 0 takes
    // prompt min(k, P) (chunk_prompt), so a clip of N chunks takes the first N - 1 at most
    // (chunk_prompts_taken, by which the run's plan shows them too), and the rest are neither read
    // nor encoded.
    std::vector<TextConditioning> chunk_texts;
    std::int64_t most_rows = text.rows;
    // The run's text station, which holds a chunked run's chunk prompts beside its own.
    std::optional<SafetensorsFile> run_station;
    if (!request.text_conditioning.empty() && taken_prompts > 0 && !decode_only) {
        run_station.emplace(request.text_conditioning);
    }
    // Whether the run's station holds an encoding of chunk prompt k (from 1) of `prompt`, read as
    // this run reads it: its weights read when the run reads prompt weights, its text as written
    // otherwise.
    const auto stationed = [&](std::size_t k, const std::string& prompt) {
        if (!run_station) {
            return false;
        }
        const std::string prefix = chunk_prompt_prefix(k);
        const auto& metadata = run_station->metadata();
        const auto text = metadata.find(prefix.substr(0, prefix.size() - 1));
        const auto weights = metadata.find(kPromptWeightsMetadata);
        const bool weighted = weights != metadata.end() && weights->second == "true";
        return run_station->find(prefix + "video_encoding") != nullptr && text != metadata.end() &&
               text->second == prompt && weighted == request.prompt_weights;
    };
    if (given_prompts > 0 && !decode_only) {
        require(!refiner_station && !refiner_prompt,
                "a refiner with text of its own refines every chunk with it, so chunk prompts "
                "need a refiner that takes the run's text");
        if (taken_prompts < given_prompts) {
            const auto named = [](std::size_t first, std::size_t last) {
                return first == last ? "chunk prompt " + std::to_string(first)
                                     : "chunk prompts " + std::to_string(first) + " to " +
                                           std::to_string(last);
            };
            const bool one = taken_prompts + 1 == given_prompts;
            emit({.kind = Kind::warning,
                  .message = (chunk_count == 1 ? std::string("the clip runs as one chunk, which "
                                                             "takes the run's prompt")
                                               : "the clip runs as " + std::to_string(chunk_count) +
                                                     " chunks, which take the run's prompt and " +
                                                     named(1, taken_prompts)) +
                             ": " + named(taken_prompts + 1, given_prompts) +
                             (one ? " reaches no chunk and is" : " reach no chunk and are") +
                             " neither read nor encoded"});
        }
        std::vector<SharedConditioning::Text>* const kept_chunks =
            request.shared != nullptr && request.restart == Restart::none
                ? &request.shared->chunk_texts
                : nullptr;
        for (std::size_t p = 0; p < taken_prompts; ++p) {
            const std::string& prompt = request.chunks->prompts[p];
            const SharedConditioning::Text key =
                text_key(prompt, {}, request.text_encoder, request.transformer, request.connectors,
                         request.prompt_weights);
            const auto start = Clock::now();
            const std::string phase = "LTX-2: encode chunk prompt " + std::to_string(p + 1);
            const SharedConditioning::Text* const shared =
                kept_chunks == nullptr ? nullptr : [&]() -> const SharedConditioning::Text* {
                for (const SharedConditioning::Text& one : *kept_chunks) {
                    if (same_text(one, key)) {
                        return &one;
                    }
                }
                return nullptr;
            }();
            if (shared != nullptr) {
                start_phase(Phase::load_text, phase);
                chunk_texts.push_back(
                    upload_text(gpu, *shared, config.video.dim, config.audio.dim));
                end_phase(Phase::load_text, phase, 0, seconds_since(start));
            } else if (stationed(p + 1, prompt)) {
                const std::string load = "LTX-2: load chunk prompt " + std::to_string(p + 1);
                start_phase(Phase::load_text, load);
                chunk_texts.push_back(read_text_conditioning(gpu, *run_station, config.video.dim,
                                                             config.audio.dim,
                                                             chunk_prompt_prefix(p + 1)));
                station_weights(chunk_texts.back(), request.text_conditioning.string());
                end_phase(Phase::load_text, load, 0, seconds_since(start));
            } else {
                require(!request.text_encoder.empty(),
                        "chunk prompt " + std::to_string(p + 1) +
                            " is encoded with the run's text encoder, which is missing, as the "
                            "run's text station holds no encoding of it");
                start_phase(Phase::encode_prompt, phase);
                std::optional<kernels::ProductKernels> own_kernels;
                const kernels::ProductKernels& text_kernels =
                    denoise_kernels ? *denoise_kernels : own_kernels.emplace(gpu);
                EncodedPrompt encoded = encode_prompt(
                    gpu, text_kernels, request.text_encoder,
                    connectors_file(request, transformer_files, connectors), prompt, kPromptTokens,
                    DType::f32, denoise_kernels.has_value(), request.prompt_weights);
                const TextConditioning& made = chunk_texts.emplace_back(encoded_text(gpu, encoded));
                emit({.kind = Kind::ended,
                      .phase = Phase::encode_prompt,
                      .name = phase,
                      .seconds = encoded.report.seconds,
                      .prompt = &encoded.report});
                if (kept_chunks != nullptr) {
                    kept_chunks->push_back(
                        kept_text(key, made, config.video.dim, config.audio.dim, encoded.report));
                }
            }
            most_rows = std::max(most_rows, chunk_texts.back().rows);
        }
    }
    // A run of a prompt saves its encoding as a text station when asked, a shared one among them,
    // and a chunked run each chunk prompt's beside it, for a stage-2 restart to read, recording the
    // generation of the connectors that encoded them and the text encoder the run names.
    if (request.prompt && !request.text_conditioning_output.empty()) {
        const auto save_start = Clock::now();
        start_phase(Phase::save_text, "LTX-2: save text conditioning");
        std::vector<runtime::TensorData> extra;
        std::map<std::string, std::string, std::less<>> extra_metadata;
        // Each text's prompt weights beside its encodings, and the mark of a run that read them.
        const auto add_weights = [&](const TextConditioning& weighted, const std::string& prefix) {
            for (const auto& [stream, tensor] :
                 {std::pair{&weighted.video_weights, kVideoPromptWeightsTensor},
                  std::pair{&weighted.audio_weights, kAudioPromptWeightsTensor}}) {
                if (!stream->values.empty()) {
                    extra.push_back({prefix + std::string(tensor),
                                     DType::f32,
                                     {1, weighted.rows},
                                     std::as_bytes(std::span(stream->values))});
                }
            }
        };
        if (request.prompt_weights) {
            extra_metadata.emplace(kPromptWeightsMetadata, "true");
        }
        add_weights(text, "");
        std::vector<std::vector<std::int32_t>> masks;
        masks.reserve(chunk_texts.size());
        for (std::size_t k = 1; k <= chunk_texts.size(); ++k) {
            const TextConditioning& chunk = chunk_texts[k - 1];
            const std::string prefix = chunk_prompt_prefix(k);
            const TensorView video =
                runtime::view(chunk.video, DType::f16, {chunk.rows, config.video.dim});
            const TensorView audio =
                runtime::view(chunk.audio, DType::f16, {chunk.rows, config.audio.dim});
            const std::vector<std::int32_t>& mask =
                masks.emplace_back(static_cast<std::size_t>(chunk.rows), 1);
            extra.push_back({prefix + "video_encoding",
                             DType::f16,
                             {1, chunk.rows, config.video.dim},
                             video.host.subspan(0, video.nbytes()).read()});
            extra.push_back({prefix + "audio_encoding",
                             DType::f16,
                             {1, chunk.rows, config.audio.dim},
                             audio.host.subspan(0, audio.nbytes()).read()});
            extra.push_back({prefix + "attention_mask",
                             DType::i32,
                             {1, chunk.rows},
                             std::as_bytes(std::span(mask))});
            add_weights(chunk, prefix);
            extra_metadata.emplace(prefix.substr(0, prefix.size() - 1),
                                   request.chunks->prompts[k - 1]);
        }
        write_text_station(
            request.text_conditioning_output, request.leftovers,
            runtime::view(text.video, DType::f16, {text.rows, config.video.dim}),
            runtime::view(text.audio, DType::f16, {text.rows, config.audio.dim}), request.prompt,
            transformer_generation(connectors_file(request, transformer_files, connectors)),
            request.text_encoder, extra, extra_metadata);
        end_phase(Phase::save_text, "LTX-2: save text conditioning", 0, seconds_since(save_start));
    }
    report.text_seconds = seconds_since(text_start);
    // The refiner's own text, before stage 1, so that no text encoder loads between the stages:
    // another seed's, its station read, or its prompt encoded with its text encoder and the
    // connectors of its connectors checkpoint.
    TextConditioning refiner_text;
    if (refiner_station || refiner_prompt) {
        const TransformerConfig& rc = *refiner_config;
        const auto refiner_start = Clock::now();
        if (refiner_reused) {
            const char* const phase = "LTX-2: shared refiner text conditioning";
            start_phase(Phase::load_text, phase, 2);
            refiner_text = upload_text(gpu, **refiner_kept, rc.video.dim, rc.audio.dim);
            report.refiner->prompt = (*refiner_kept)->prompt_report;
            end_phase(Phase::load_text, phase, 2, seconds_since(refiner_start));
        } else if (refiner_station) {
            const char* const phase = "LTX-2: load refiner text conditioning";
            start_phase(Phase::load_text, phase, 2);
            const SafetensorsFile text_file(refiner->text_conditioning);
            if (const std::optional<std::string> warning =
                    check_text_conditioning(text_file, stage2_generation, request.unconditional)) {
                emit({.kind = Kind::warning, .message = *warning});
            }
            refiner_text = read_text_conditioning(gpu, text_file, rc.video.dim, rc.audio.dim);
            station_weights(refiner_text, refiner->text_conditioning.string());
            end_phase(Phase::load_text, phase, 2, seconds_since(refiner_start));
        } else {
            const char* const phase = "LTX-2: encode refiner prompt";
            start_phase(Phase::encode_prompt, phase, 2);
            EncodedPrompt encoded = encode_prompt(
                gpu, *denoise_kernels, refiner->text_encoder, *refiner_connectors, *refiner->prompt,
                kPromptTokens, DType::f32, true, request.prompt_weights);
            refiner_text = encoded_text(gpu, encoded);
            report.refiner->prompt = encoded.report;
            emit({.kind = Kind::ended,
                  .phase = Phase::encode_prompt,
                  .name = phase,
                  .stage = 2,
                  .seconds = report.refiner->prompt->seconds,
                  .prompt = &*report.refiner->prompt});
        }
        if (refiner_kept != nullptr && !refiner_reused) {
            *refiner_kept = kept_text(refiner_key, refiner_text, rc.video.dim, rc.audio.dim,
                                      report.refiner->prompt);
        }
        report.refiner->text_seconds = seconds_since(refiner_start);
        report.refiner->context_rows = refiner_text.rows;
    } else if (refiner != nullptr) {
        report.refiner->context_rows = text.rows;
    }
    // The transformer's views of the texts' prompt weights, which the stages' streams point to.
    const TextWeightViews run_weights = weights_views(text);
    std::vector<TextWeightViews> chunk_weights;
    for (const TextConditioning& chunk : chunk_texts) {
        chunk_weights.push_back(weights_views(chunk));
    }
    const TextWeightViews refiner_weights = weights_views(refiner_text);
    if (resume) {
        write_again(request.restart_latents, request.stage1_latents, Phase::save_latents, 1,
                    "LTX-2: save stage 1 latents");
    }

    // distilled_latent_metadata() for the latents after each stage, with the run's own beside it.
    const auto station_metadata = [&](int stage, const kernels::NoiseStream& initial) {
        // One stage's latents are final.
        auto metadata = distilled_latent_metadata(stage, stage == 2 || single, initial);
        metadata.emplace("producer", std::string("kinomtl ") + version());
        metadata.emplace("generation", report.generation);
        metadata.emplace("sampler", stage == 1 ? report.stage1_sampler : report.stage2_sampler);
        metadata.emplace("fps", std::to_string(request.frame_rate.numerator) + "/" +
                                    std::to_string(request.frame_rate.denominator));
        // Latents a refiner refined say so, under keys a decode restart does not read.
        if (stage == 2 && refiner != nullptr) {
            metadata.emplace("refiner_transformer", refiner->transformer.string());
            metadata.emplace("refiner_generation", report.refiner->generation);
        }
        return metadata;
    };
    // The metadata of stage 2's input, its upscaled latent or its start (`artifact`): the producer,
    // the generation, whose latents a supplied start must be, the frame rate, and for a chunked run
    // its chunks' latent frames in the clip's, so that a script can place each chunk's tensor.
    const auto stage2_station_metadata = [&](std::string_view artifact) {
        std::map<std::string, std::string, std::less<>> metadata = {
            {"artifact", std::string(artifact)},
            {"schema_version", "1"},
            {"producer", std::string("kinomtl ") + version()},
            {"generation", report.generation},
            {"fps", std::to_string(request.frame_rate.numerator) + "/" +
                        std::to_string(request.frame_rate.denominator)}};
        if (chunked) {
            std::string firsts, frames, carried;
            for (const ChunkLayout& layout : chunk_layouts) {
                const std::string_view comma = firsts.empty() ? "" : ",";
                firsts += std::string(comma) + std::to_string(layout.first_latent());
                frames += std::string(comma) + std::to_string(layout.latent_frames());
                carried += std::string(comma) + std::to_string(layout.carried_latents());
            }
            metadata.emplace("chunks", std::to_string(chunk_count));
            metadata.emplace("chunk_first_latent_frames", firsts);
            metadata.emplace("chunk_latent_frames", frames);
            metadata.emplace("chunk_carried_latent_frames", carried);
        }
        if (!keyframe_frames.empty()) {
            std::string indices;
            for (const auto frame : keyframe_frames) {
                indices += (indices.empty() ? "" : ",") + std::to_string(frame);
            }
            metadata.emplace("keyframe_indices", indices);
        }
        if (report.adain && artifact == "ltx2_stage2_start") {
            metadata.emplace("adain_factor", text::shortest(report.adain->factor));
        }
        return metadata;
    };

    // Decode each image record once. Each stage encodes the image at its size, and every routed
    // placement uses that same encoding.
    std::vector<media::DecodedImage> images;
    std::optional<ConditionedBuffers> stage1_conditioned, stage2_conditioned;
    const auto images_start = Clock::now();
    if (encodes_images) {
        for (const GenerateRequest::Image& image : image_records) {
            const std::filesystem::path& path = image.path;
            images.push_back(media::read_image(path));
            const media::DecodedImage& decoded = images.back();
            const std::string name = path.string();
            require(decoded.exr || !request.hdr,
                    "an HDR run's images are EXRs, whose samples --hdr describes; " + name +
                        " is not one");
            require(!decoded.exr || request.hdr,
                    "an EXR image condition needs an HDR run (--hdr), which says what its samples "
                    "hold: " +
                        name);
            if (!decoded.exr) {
                continue;
            }
            const media::SampleRange range = media::sample_range(decoded);
            require(range.finite, "an EXR condition's samples must all be finite: " + name);
            const bool codes = request.hdr == HdrAuthoring::acescct;
            require(!codes || (range.lowest >= 0.0f && range.highest <= 1.0f),
                    "ACEScct EXR codes must be in [0, 1]: " + name);
            // The condition sets the run's exposure: one with nothing above SDR white gives an
            // HDR run SDR content.
            const double peak = codes ? acescct_light(range.highest) : range.highest;
            if (peak <= 1.001) {
                const std::string warning =
                    "EXR condition " + name + " peaks at " + std::to_string(peak) +
                    " in linear light, nothing above SDR reference white: the run keeps the "
                    "condition's exposure, so its HDR outputs will hold SDR content; expand the "
                    "still to an HDR plate first";
                emit({.kind = Kind::warning, .message = warning});
            }
        }
    }
    report.images_seconds = seconds_since(images_start);
    // Each stage's image encodings at its own size, one frame's tokens per record.
    std::array<Buffer, 2> stage_media;
    // A guided SDR stage's whole causal encoding. The denoising streams take slices from it.
    std::array<Buffer, 2> stage_references;
    const auto save_conditioning = [&](int stage, const VideoLatentShape& grid,
                                       const std::filesystem::path& sidecar,
                                       std::span<const MediaCondition> media) {
        const auto save_start = Clock::now();
        const std::string save =
            "LTX-2: save stage " + std::to_string(stage) + " media conditioning";
        start_phase(Phase::save_conditioning, save, stage);
        write_media_conditioning(sidecar, request.leftovers, stage, media,
                                 request.anchor_first_frame ? "anchor" : "guide", request.frames,
                                 grid.width * kVideoSpaceScale, grid.height * kVideoSpaceScale,
                                 fps);
        end_phase(Phase::save_conditioning, save, stage, seconds_since(save_start));
    };
    const auto encode_images = [&](int stage, const VideoLatentShape& grid) {
        const auto start = Clock::now();
        const std::string name = "LTX-2: encode stage " + std::to_string(stage) +
                                 (images.size() == 1 ? " image" : " images");
        start_phase(Phase::encode_images, name, stage, static_cast<std::int64_t>(images.size()),
                    "image");
        const SafetensorsFile vae_file(vae_path);
        ImageEncoder encoder(gpu, vae_file);
        const std::int64_t width = grid.width * kVideoSpaceScale;
        const std::int64_t height = grid.height * kVideoSpaceScale;
        const std::int64_t rows = grid.height;
        const std::int64_t columns = grid.width;
        const std::int64_t frame = rows * columns;
        Buffer& encodings = stage_media[static_cast<std::size_t>(stage - 1)];
        encodings = latent_buffer(gpu, static_cast<std::int64_t>(images.size()) * frame,
                                  ("stage " + std::to_string(stage) + " media encodings").c_str());
        std::vector<MediaCondition> media;
        for (std::size_t i = 0; i < images.size(); ++i) {
            const auto first = static_cast<std::int64_t>(i) * frame;
            std::optional<kernels::HdrAuthoring> authoring;
            if (request.hdr) {
                authoring = kernel_authoring(*request.hdr);
            }
            encoder.encode(images[i], width, height, latent_frame(encodings, first, rows, columns),
                           authoring);
            if (i < request.images.size()) {
                const GenerateRequest::Image& image = request.images[i];
                media.push_back(
                    {.source = image.path,
                     .frame = image.last && !image.each_chunk ? request.frames - 1 : image.frame,
                     .strength = stage == 1 ? image.stage1_strength : image.stage2_strength,
                     .latent = latent_rows(encodings, first, frame),
                     .height = rows,
                     .width = columns,
                     .hdr = images[i].exr ? request.hdr : std::nullopt,
                     .each_chunk = image.each_chunk,
                     .last = image.last});
            }
            advance_phase(Phase::encode_images, name, stage, 1.0);
        }
        const double seconds = seconds_since(start);
        report.images_seconds += seconds;
        end_phase(Phase::encode_images, name, stage, seconds,
                  static_cast<std::int64_t>(images.size()));
        return media;
    };
    const auto encode_media = [&](int stage, const VideoLatentShape& grid,
                                  const std::filesystem::path& sidecar) {
        std::vector<MediaCondition> media;
        if (encodes_images) {
            media = encode_images(stage, grid);
        }
        if (!sidecar.empty()) {
            if (guide_stages[stage - 1]) {
                const GenerateRequest::ReferenceVideo& guide = *request.reference_video;
                media.push_back(
                    {.source = guide.path,
                     .strength = guide.strength,
                     .latent = latent_rows(stage_references[stage - 1], 0, grid.tokens()),
                     .height = grid.height,
                     .width = grid.width,
                     .reference = MediaCondition::Reference::sdr,
                     .frames = grid.frames});
            }
            save_conditioning(stage, grid, sidecar, media);
        }
    };
    const kernels::ValueKernels values(gpu);
    // Encode the whole reference at the stage's size before the transformer binds. HDR conversion
    // starts both the clean and noisy streams from the encoding. SDR guidance uses it as the
    // clean latent alone, with a zero starting latent for the appended tokens.
    const auto encode_reference = [&](int stage, const ConditionedVideo& stream,
                                      std::optional<ConditionedBuffers>& hdr_conditions,
                                      const Buffer& video, const VideoLatentShape& grid,
                                      const std::filesystem::path& sidecar) {
        const auto start = Clock::now();
        const std::string name = "LTX-2: encode stage " + std::to_string(stage) +
                                 (conversion ? " HDR reference video" : " SDR reference video");
        start_phase(Phase::encode_reference, name, stage, request.frames, "frame");
        const std::filesystem::path& source =
            conversion ? request.hdr_reference->path : request.reference_video->path;
        const double strength =
            conversion ? request.hdr_reference->strength : request.reference_video->strength;
        const ReferenceFit fit =
            conversion ? request.hdr_reference->fit : request.reference_video->fit;
        const ReferenceFilter filter =
            conversion ? ReferenceFilter::bilinear : request.reference_video->filter;
        const std::int64_t width = grid.width * kVideoSpaceScale;
        const std::int64_t height = grid.height * kVideoSpaceScale;
        Buffer& guide = stage_references[stage - 1];
        if (conversion) {
            hdr_conditions = conditioned_buffers(gpu, stream, "stage " + std::to_string(stage));
        } else {
            guide = latent_buffer(gpu, grid.tokens(), "SDR reference video latent");
        }
        const Buffer& encoding = conversion ? hdr_conditions->clean : guide;
        const std::int64_t first_row = conversion ? stream.reference.first : 0;
        {
            const SafetensorsFile vae_file(vae_path);
            ReferenceEncoder encoder(gpu, vae_file);
            const std::int64_t shape[] = {grid.frames, grid.height, grid.width, 128};
            encoder.encode(source, request.frames, width, height,
                           conversion ? std::optional(hdr_working) : std::nullopt, kernel_fit(fit),
                           runtime::view(encoding, DType::f16, shape,
                                         static_cast<std::size_t>(first_row * 128) * 2),
                           filter);
        }
        if (conversion) {
            runtime::CommandBuffer commands =
                gpu.begin("place the HDR reference in the stage latent");
            kernels::encode_map(values, commands, latent_rows(encoding, first_row, grid.tokens()),
                                latent_rows(video, first_row, grid.tokens()));
            gpu.wait(gpu.commit(commands));
        }
        const double seconds = seconds_since(start);
        report.reference_seconds += seconds;
        end_phase(Phase::encode_reference, name, stage, seconds, request.frames);
        auto& receipts = conversion ? report.references : report.reference_videos;
        const auto& streams = stage == 1 ? stage1_streams : stage2_streams;
        for (std::size_t chunk = 0; chunk < chunk_count; ++chunk) {
            const ConditionedVideo& window = streams[chunk];
            receipts.push_back({.stage = stage,
                                .path = source.string(),
                                .strength = strength,
                                .latent_shape = {1, 128, chunk_layouts[chunk].latent_frames(),
                                                 grid.height, grid.width},
                                .base_tokens = window.base_tokens,
                                .reference_tokens = window.reference.count,
                                .total_tokens = window.tokens,
                                .chunk = chunked ? std::optional(chunk) : std::nullopt,
                                .fit = fit,
                                .filter = filter});
        }
        if (conversion && !sidecar.empty()) {
            const std::array media = {
                MediaCondition{.source = source,
                               .strength = strength,
                               .latent = latent_rows(encoding, first_row, grid.tokens()),
                               .height = grid.height,
                               .width = grid.width,
                               .reference = MediaCondition::Reference::hdr,
                               .frames = grid.frames}};
            save_conditioning(stage, grid, sidecar, media);
        }
    };
    if (!resume && !decode_only && (conversion || guide_stages[0])) {
        encode_reference(1, stage1_stream, stage1_conditioned, stage1_video, first,
                         request.stage1_conditioning);
    }
    // Stage 2's reference too, at full size, before any transformer binds: the
    // encoder holds the whole clip, and stage 1's weights, which stage 2 reuses, would stay bound
    // beside it. The upscaler or supplied start fills the base tokens independently.
    if (!stage1_only && !decode_only && (conversion || guide_stages[1])) {
        encode_reference(2, stage2_stream, stage2_conditioned, stage2_video, full,
                         request.stage2_conditioning);
    }
    if (!resume && (encodes_images || guide_stages[0])) {
        encode_media(1, first, request.stage1_conditioning);
    }
    // A chunk's conditioned stream at a stage, when its mask holds anything but 1s: its mask, and
    // its clean latent, the encodings of the images placed in this chunk, its SDR
    // guide window, and the latents it carries in, the clip's before its own in `clip`.
    const auto chunk_conditioned = [&](std::size_t chunk, int stage, const ConditionedVideo& stream,
                                       const Buffer& clip) -> std::optional<ConditionedBuffers> {
        if (std::ranges::all_of(stream.mask, [](float m) { return m == 1.0f; })) {
            return std::nullopt;
        }
        ConditionedBuffers buffers = conditioned_buffers(
            gpu, stream, "stage " + std::to_string(stage) + " chunk " + std::to_string(chunk));
        const VideoLatentShape grid = chunk_grid(chunk, stage);
        const std::int64_t frame = grid.height * grid.width;
        const Buffer& encodings = stage_media[static_cast<std::size_t>(stage - 1)];
        runtime::CommandBuffer commands = gpu.begin("chunk conditions");
        const std::vector<ChunkImage>& placed = chunk_images[chunk];
        for (std::size_t j = 0; j < placed.size(); ++j) {
            kernels::encode_map(
                values, commands,
                latent_rows(encodings, static_cast<std::int64_t>(placed[j].record) * frame, frame),
                latent_rows(buffers.clean, stream.first_rows[j], frame));
        }
        if (stream.reference.count > 0) {
            // Take the chunk's window after encoding the full clip, keeping causal history.
            kernels::encode_map(
                values, commands,
                latent_rows(stage_references[stage - 1],
                            chunk_layouts[chunk].first_latent() * frame, stream.reference.count),
                latent_rows(buffers.clean, stream.reference.first, stream.reference.count));
        }
        if (stream.carried.count > 0) {
            kernels::encode_map(values, commands,
                                latent_rows(clip, chunk_layouts[chunk].first_latent() * frame,
                                            stream.carried.count),
                                latent_rows(buffers.clean, 0, stream.carried.count));
        }
        gpu.wait(gpu.commit(commands));
        return buffers;
    };

    if (!decode_only) {
        const kernels::ProductKernels& kernels = *denoise_kernels;
        const kernels::TorchMpsNormal torch_normal(gpu);
        const kernels::MlxNormal mlx_normal(gpu);
        const auto noise_stream = [&](std::uint64_t seed) {
            return request.noise_backend == NoiseBackend::mlx
                       ? kernels::NoiseStream(mlx_normal, seed)
                       : kernels::NoiseStream(torch_normal, seed);
        };
        // The global weights now; the blocks through the first stage's first forward, each read
        // while the GPU runs the one before and bound ahead of its compute, or with
        // stream_transformer through every forward, into one block's storage.
        // The stages this run denoises with sparse self-attention, whose transformer holds the
        // sparse kernels, and their first-order term's buffers if one asks for it.
        const bool stage1_sparse = !resume && request.stage1_sparse_attention.active();
        const bool stage2_sparse = !stage1_only && request.stage2_sparse_attention.active();
        const bool sparse_first_order =
            (stage1_sparse && request.stage1_sparse_attention.refinement.first_order) ||
            (stage2_sparse && request.stage2_sparse_attention.refinement.first_order);
        std::unique_ptr<TransformerWeights> weights;
        std::unique_ptr<StreamedBind> streamed;
        StreamedBindReport counted;  // what the report holds of the streamed bind's times
        std::unique_ptr<Transformer> transformer;
        std::unique_ptr<Denoiser> denoiser;
        // Stage 2's text context: the refiner's own, or the run's.
        const TextConditioning& stage2_text =
            refiner_station || refiner_prompt ? refiner_text : text;
        // Makes the stage's transformer and denoiser over the bound weights: the run's for stage 1
        // and, without a refiner, stage 2, or for stage 2 alone when that has a transformer of its
        // own (own_stage2); the refiner's for its stage 2. The earlier ones are dropped first.
        const auto make_transformer = [&](int stage) {
            denoiser.reset();
            transformer.reset();
            const bool refiner_stage = stage == 2 && refiner != nullptr;
            const bool alone = stage == 2 && own_stage2;
            const TransformerConfig& bound_config = refiner_stage ? *refiner_config : config;
            const std::int64_t video_tokens = alone ? most_stage2 : most_video;
            const std::int64_t audio_count =
                stage == 2 ? stage2_audio_capacity : stage1_audio_capacity;
            const std::int64_t rows = refiner_stage ? stage2_text.rows : most_rows;
            // A distinct timestep for each condition's mask value. The audio's carried tokens
            // use its second timestep.
            const bool reference = conversion || guide_stages[stage - 1] ||
                                   (stage == 1 && !own_stage2 && guide_stages[1]);
            const BiasPipelines biases = transformer_bias_pipelines(stage);
            transformer = std::make_unique<Transformer>(
                gpu, kernels, *weights,
                TransformerShape{.video_tokens = video_tokens,
                                 .audio_tokens = audio_count,
                                 .video_context = video_tokens > 0 ? rows : 0,
                                 .audio_context = audio_count > 0 ? rows : 0,
                                 .video_timesteps = 1 + static_cast<int>(image_records.size()) +
                                                    (reference ? 1 : 0) + (chunked ? 1 : 0),
                                 .audio_timesteps = chunked && audio_count > 0 ? 2 : 1},
                TransformerOptions{
                    .rank26_feed_forward = transformer_options.rank26_feed_forward,
                    .rank26_projections = transformer_options.rank26_projections,
                    .sparse_attention =
                        alone ? stage2_sparse : stage1_sparse || (!own_stage2 && stage2_sparse),
                    .sparse_first_order = sparse_first_order,
                    .self_attention_bias = biases.one,
                    .self_attention_biases = biases.multiple,
                    .text_weights = request.prompt_weights,
                    .coherence =
                        alone ? coherence[1].active()
                              : coherence[0].active() || (!own_stage2 && coherence[1].active())});
            denoiser = std::make_unique<Denoiser>(gpu, *transformer, video_tokens, audio_count,
                                                  bound_config.latent_channels);
            transformer->set_layer_tap(layer_tap ? &*layer_tap : nullptr);
            report.rank26_feed_forward = transformer->rank26_feed_forward();
            report.rank26_projections = transformer->rank26_projections();
            report.activation_bytes =
                std::max(report.activation_bytes,
                         transformer->activation_bytes() + denoiser->buffer_bytes());
        };
        // Binds the stage's weights, then makes its transformer: the run's for stage 1 and,
        // without a refiner, stage 2; the refiner's for its stage 2.
        // The adapters of the weights bound now, a segment's profile.
        std::vector<StageAdapter> bound_profile;
        // `profile`'s adapters bound, a stage's first segment's for its own bind, which reports
        // the stage's adapters, or, for a rebind `within` the stage, those of its segment from
        // that step.
        const auto bind_transformer = [&](int stage, const std::vector<StageAdapter>& profile,
                                          std::optional<std::size_t> within = std::nullopt) {
            // All prior stage work has finished. Drop every borrower before its weights, so a
            // different profile, or the refiner, starts without holding two full models.
            denoiser.reset();
            transformer.reset();
            streamed.reset();
            weights.reset();
            check_stop();
            const bool refiner_stage = stage == 2 && refiner != nullptr;
            const TransformerFiles& files = refiner_stage ? *refiner_files : transformer_files;
            const TransformerConfig& bound_config = refiner_stage ? *refiner_config : config;
            const std::int64_t video_tokens = stage == 2 && own_stage2 ? most_stage2 : most_video;
            const std::int64_t audio_count = stage == 2 ? stage2_audio_tokens : audio_tokens;
            const std::string phase =
                (refiner_stage ? std::string("LTX-2: load refiner transformer")
                               : "LTX-2: load stage " + std::to_string(stage) + " transformer") +
                (within ? " for step " + std::to_string(*within + 1) : "");
            const auto start = Clock::now();
            start_phase(Phase::load_transformer, phase, stage);
            if (!within) {
                report_adapters(stage);
            }
            check_stop();
            // A run without audio neither reads nor binds the audio branch, which it never runs,
            // and nor does a stage 2 of the video alone; a text-to-audio run the video branch.
            weights = std::make_unique<TransformerWeights>(
                gpu, kernels, files, bound_config, nullptr,
                request.stream_transformer ? BlockBind::every_forward : BlockBind::later,
                weights_for(stage, profile),
                audio_count > 0 ? AudioWeights::bind : AudioWeights::skip,
                video_tokens > 0 ? VideoWeights::bind : VideoWeights::skip);
            streamed = std::make_unique<StreamedBind>(gpu, files, *weights);
            counted = {};
            bound_profile = profile;
            report.stream_transformer = weights->streams();
            const double seconds = seconds_since(start);
            if (refiner_stage) {
                report.refiner->bind_seconds += seconds;
            } else {
                report.bind_seconds += seconds;
            }
            end_phase(Phase::load_transformer, phase, stage, seconds);
            make_transformer(stage);
        };
        // A stage-2 restart with a refiner binds nothing of the run's transformer.
        if (!resume) {
            bind_transformer(1, stage_segments[0].front().profile);
        } else if (refiner == nullptr) {
            bind_transformer(2, stage_segments[1].front().profile);
        }
        // After a stage: the weights' bytes, and the times the streamed bind added since the
        // last count, which a streamed transformer keeps adding to through both stages.
        const auto bound = [&] {
            report.weight_bytes = weights->bytes();
            const StreamedBindReport& now = streamed->report();
            report.block_read_seconds += now.read_seconds - counted.read_seconds;
            report.block_wait_seconds += now.wait_seconds - counted.wait_seconds;
            report.block_bind_seconds += now.bind_seconds - counted.bind_seconds;
            report.adapter_prepare_seconds +=
                now.adapter_prepare_seconds - counted.adapter_prepare_seconds;
            report.adapter_encode_seconds +=
                now.adapter_encode_seconds - counted.adapter_encode_seconds;
            counted = now;
        };

        // One stream draws each stage's initial noise, video then, in a run with audio, audio; a
        // text-to-audio run's audio alone, the stream's first draw. An ancestral stage draws its
        // renoise from its own. A stage-2 restart resumes the stream where its station records
        // stage 1 left it, under the run's seed and backend.
        kernels::NoiseStream initial = [&] {
            if (!resume) {
                return noise_stream(request.seed);
            }
            const NoiseState& at = *resumed;
            return request.noise_backend == NoiseBackend::mlx
                       ? kernels::NoiseStream(mlx_normal, request.seed, at.draws, at.philox_blocks,
                                              at.elements)
                       : kernels::NoiseStream(torch_normal, request.seed, at.philox_blocks,
                                              at.draws, at.elements);
        }();
        // A chunk's ancestral stream at a stage: the stage's seed and offset plus the chunk's
        // index, as the reference advances its ancestral seed chunk by chunk; the first chunk's
        // the stage's own.
        const auto chunk_noise = [&](int stage,
                                     std::size_t chunk) -> std::unique_ptr<kernels::NoiseStream> {
            if (samplers[stage - 1] != Sampler::ancestral) {
                return nullptr;
            }
            const std::uint64_t offset = std::span(kAncestralSeedOffsets)[stage - 1] + chunk;
            require(request.seed <= ~std::uint64_t{0} - offset,
                    "the stage's ancestral seed, seed + " + std::to_string(offset) +
                        ", must fit 64 bits");
            return std::make_unique<kernels::NoiseStream>(noise_stream(request.seed + offset));
        };

        // Each step as it ends, under its stage, with the chunk and the attempt it runs in, as the
        // report records them; the GPU has finished it.
        std::string stage_phase;
        int stage_number = 0;
        std::int64_t step_chunk = 0;
        std::int64_t step_attempt = 0;
        const auto step_line = [&](std::size_t step, std::size_t steps, const StepTiming& timing) {
            StepTiming placed = timing;
            placed.chunk = step_chunk;
            placed.attempt = step_attempt;
            emit({.kind = Kind::step,
                  .phase = Phase::denoise,
                  .name = stage_phase,
                  .stage = stage_number,
                  .total = static_cast<std::int64_t>(steps),
                  .unit = "step",
                  .step = static_cast<std::int64_t>(step),
                  .timing = placed});
            check_stop();
        };

        // A chunk's carried audio held fixed: its mask, 0 for the tokens it carries in, and its
        // clean latent, the clip's audio before its own; none for a chunk that carries no audio.
        struct AudioConditions {
            std::vector<float> mask;
            Buffer mask_buffer;
            Buffer clean;
            kernels::Conditioned conditioned;
        };
        const auto audio_conditions = [&](std::size_t chunk) -> std::optional<AudioConditions> {
            const ChunkAudio& part = chunk_audio[chunk];
            if (part.carried_in == 0) {
                return std::nullopt;
            }
            AudioConditions out;
            out.mask.assign(static_cast<std::size_t>(part.frames), 1.0f);
            std::fill_n(out.mask.begin(), part.carried_in, 0.0f);
            out.mask_buffer =
                gpu.new_buffer(out.mask.size() * sizeof(float), runtime::Storage::shared,
                               runtime::Residency::activations, "chunk audio mask");
            out.mask_buffer.bytes().copy_from(
                std::as_bytes(std::span(out.mask)).first(out.mask.size() * sizeof(float)));
            out.clean = latent_buffer(gpu, part.frames, "chunk audio clean latent");
            runtime::CommandBuffer commands = gpu.begin("chunk audio conditions");
            kernels::encode_map(values, commands,
                                latent_rows(clip_audio, part.first, part.carried_in),
                                latent_rows(out.clean, 0, part.carried_in));
            gpu.wait(gpu.commit(commands));
            out.conditioned = {runtime::view(out.mask_buffer, DType::f32, {part.frames}),
                               latent_rows(out.clean, 0, part.frames)};
            return out;
        };
        // A chunk's streams at a stage: its video latent's rows in `video`, its positions, its
        // conditions with their mask, its keyframe tokens and its latent grid, beside its audio in
        // the audio working buffer, with its own positions and conditions, and its text, the
        // run's or its chunk prompt's; a text-to-audio run's, the audio alone.
        const auto chunk_streams = [&](std::size_t chunk, int stage, const Buffer& video,
                                       const ConditionedVideo& stream,
                                       const std::optional<ConditionedBuffers>& conditioned,
                                       const VideoLatentShape& grid,
                                       std::span<const float> audio_positions,
                                       const std::optional<AudioConditions>& audio_conditioned) {
            const std::size_t prompt = chunk_prompt(chunk);
            const TextConditioning& context = prompt == 0 ? text : chunk_texts[prompt - 1];
            const TextWeightViews& weights = prompt == 0 ? run_weights : chunk_weights[prompt - 1];
            const std::int64_t audio_frames = audio_tokens > 0 ? chunk_audio[chunk].frames : 0;
            DenoiseStreams streams{
                audio_only ? TensorView{} : latent_rows(video, 0, stream.tokens),
                audio_frames > 0 ? latent_rows(audio, 0, audio_frames) : TensorView{},
                stream.positions,
                audio_positions,
                audio_only
                    ? TensorView{}
                    : runtime::view(context.video, DType::f16, {context.rows, config.video.dim}),
                audio_frames > 0
                    ? runtime::view(context.audio, DType::f16, {context.rows, config.audio.dim})
                    : TensorView{},
                conditioned ? &conditioned->conditioned : nullptr,
                conditioned ? std::span<const float>(stream.mask) : std::span<const float>(),
                stream.keyframes,
                audio_only ? VideoLatentShape{} : grid};
            if (audio_conditioned) {
                streams.audio_conditioned = &audio_conditioned->conditioned;
                streams.audio_mask = audio_conditioned->mask;
            }
            streams.video_text_weights = weights.video ? &*weights.video : nullptr;
            streams.audio_text_weights = weights.audio ? &*weights.audio : nullptr;
            // A frozen video is held as it is while the audio denoises with it, and a held audio
            // so while the video denoises with it; stage 2 sets its own audio's.
            streams.video_frozen = frozen;
            streams.audio_frozen = held_audio && audio_frames > 0;
            const auto& biases = stage_biases[stage - 1][chunk];
            if (biases.size() == 1) {
                streams.video_attention_bias = biases.front();
            } else if (!biases.empty()) {
                streams.video_attention_biases = biases;
            }
            return streams;
        };
        // A chunk's latents after those it carried in, video and, when the stage wrote them, audio,
        // from the working buffers into the clip's; nothing to copy for one chunk, whose working
        // buffers are the clip's.
        const auto stitch_chunk = [&](std::size_t chunk, int stage, const Buffer& video,
                                      const Buffer& clip, bool with_audio) {
            if (!chunked) {
                return;
            }
            const ConditionedVideo& stream =
                stage == 1 ? stage1_streams[chunk] : stage2_streams[chunk];
            const VideoLatentShape grid = chunk_grid(chunk, stage);
            const std::int64_t frame = grid.height * grid.width;
            const std::int64_t own = stream.base_tokens - stream.carried.count;
            runtime::CommandBuffer commands = gpu.begin("chunk latents into the clip's");
            kernels::encode_map(
                values, commands, latent_rows(video, stream.carried.count, own),
                latent_rows(
                    clip, chunk_layouts[chunk].first_latent() * frame + stream.carried.count, own));
            if (with_audio) {
                const ChunkAudio& part = chunk_audio[chunk];
                kernels::encode_map(
                    values, commands,
                    latent_rows(audio, part.carried_in, part.frames - part.carried_in),
                    latent_rows(clip_audio, part.first + part.carried_in,
                                part.frames - part.carried_in));
            }
            gpu.wait(gpu.commit(commands));
        };
        // Zeros `tokens` rows of a working buffer from row 0.
        const auto zero_rows = [&](runtime::CommandBuffer& commands, const Buffer& buffer,
                                   std::int64_t first, std::int64_t tokens) {
            if (tokens > 0) {
                kernels::encode_fill_zero(values, commands,
                                          latent_rows(buffer, first, tokens).address, tokens * 64);
            }
        };
        for (std::size_t chunk = 0; chunk < chunk_count; ++chunk) {
            report.chunks.push_back(
                {.frames = chunk_layouts[chunk].frames,
                 .start = chunk_layouts[chunk].start,
                 .carried_in = chunk_layouts[chunk].carried_in,
                 .blend_out = chunk_layouts[chunk].blend_out,
                 .audio_frames = audio_tokens > 0 ? chunk_audio[chunk].frames : 0,
                 .audio_carried_in = audio_tokens > 0 ? chunk_audio[chunk].carried_in : 0,
                 .prompt = chunk_prompt(chunk),
                 .reference_attention_bias = image_bias(request.reference_attention_bias, chunk)});
        }
        if (!chunked) {
            report.chunks.clear();
        }
        // A chunk's stage name: the stage's, and the chunk's place for several.
        const auto chunk_phase = [&](std::string stage_name, std::size_t chunk) {
            if (chunked) {
                stage_name +=
                    ", chunk " + std::to_string(chunk + 1) + " of " + std::to_string(chunk_count);
            }
            return stage_name;
        };

        if (!resume) {
            const auto stage1_start = Clock::now();
            stage_number = 1;
            for (std::size_t chunk = 0; chunk < chunk_count; ++chunk) {
                const auto chunk_start = Clock::now();
                const ConditionedVideo& stream = stage1_streams[chunk];
                stage_phase = chunk_phase("LTX-2: distilled stage 1", chunk);
                step_chunk = static_cast<std::int64_t>(chunk);
                step_attempt = 0;
                start_phase(Phase::denoise, stage_phase, 1,
                            static_cast<std::int64_t>(stage1_sigmas.size() - 1), "step");
                // A later chunk starts from zeros, as the first does, over what the chunk before
                // it left in the working buffers.
                if (chunk > 0) {
                    runtime::CommandBuffer commands = gpu.begin("chunk stage start");
                    zero_rows(commands, stage1_video, 0, stream.tokens);
                    if (audio_tokens > 0) {
                        zero_rows(commands, audio, 0, chunk_audio[chunk].frames);
                    }
                    gpu.wait(gpu.commit(commands));
                }
                // An HDR conversion's conditions are the stage's own, its one chunk's.
                std::optional<ConditionedBuffers> own_conditions;
                if (!conversion && (encodes_images || guide_stages[0] || chunked)) {
                    own_conditions = chunk_conditioned(chunk, 1, stream, clip1);
                }
                const std::optional<ConditionedBuffers>& conditions =
                    conversion ? stage1_conditioned : own_conditions;
                const std::vector<float> audio_positions =
                    audio_tokens > 0 ? ltx2::audio_positions(chunk_audio[chunk].frames)
                                     : std::vector<float>();
                const std::optional<AudioConditions> audio_conditioned =
                    audio_tokens > 0 ? audio_conditions(chunk) : std::nullopt;
                const std::unique_ptr<kernels::NoiseStream> stage1_noise = chunk_noise(1, chunk);
                const DenoiseStreams stage1 =
                    chunk_streams(chunk, 1, stage1_video, stream, conditions, chunk_grid(chunk, 1),
                                  audio_positions, audio_conditioned);
                // Each segment over its profile's weights, rebound where the profile changes.
                std::vector<StepTiming> steps;
                for (const AdapterSegment& segment : stage_segments[0]) {
                    if (segment.profile != bound_profile) {
                        bound();
                        bind_transformer(1, segment.profile, segment.first);
                    }
                    const std::vector<StepTiming> part = denoiser->stage(
                        stage1, stage1_sigmas, samplers[0], initial, stage1_noise.get(),
                        streamed.get(), step_line, request.stage1_sparse_attention,
                        {segment.first, segment.end}, coherence[0]);
                    steps.insert(steps.end(), part.begin(), part.end());
                }
                for (StepTiming& step : steps) {
                    step.chunk = static_cast<std::int64_t>(chunk);
                }
                report.stage1_steps.insert(report.stage1_steps.end(), steps.begin(), steps.end());
                if (stage1_noise) {
                    report.stage_noise[0] = state_of(*stage1_noise);
                }
                stitch_chunk(chunk, 1, stage1_video, clip1, audio_tokens > 0);
                const double seconds = seconds_since(chunk_start);
                if (chunked) {
                    report.chunks[chunk].stage1_seconds = seconds;
                }
                end_phase(Phase::denoise, stage_phase, 1, seconds,
                          static_cast<std::int64_t>(steps.size()));
            }
            report.stage1_seconds = seconds_since(stage1_start);
            bound();
            // One stage's latents are the run's final latents, in the final station.
            const std::filesystem::path& stage1_station =
                single ? request.final_latents : request.stage1_latents;
            if (!stage1_station.empty()) {
                const auto save_start = Clock::now();
                start_phase(Phase::save_latents, "LTX-2: save stage 1 latents", 1);
                write_latent_station(stage1_station, request.leftovers, stage1_view, first,
                                     audio_station, station_metadata(1, initial),
                                     slots ? &stage1_slots : nullptr);
                end_phase(Phase::save_latents, "LTX-2: save stage 1 latents", 1,
                          seconds_since(save_start));
            }
        }

        if (stage1_only) {
            // A draft or one stage ends here, its noise stream where stage 1 left it; its stage-1
            // latents decode below, a draft's at half size.
            report.initial_noise = state_of(initial);
        } else {
            const std::int64_t half_frame = first.height * first.width;
            const std::int64_t full_frame = full.height * full.width;
            // Each chunk's stage-1 latent upscaled on its own, as the reference upsamples each
            // chunk: one chunk's straight into the stage-2 buffer, several into buffers of their
            // own, which each chunk's stage 2 starts from.
            std::vector<Buffer> upscaled(chunk_count);
            const auto chunk_upscaled = [&](std::size_t chunk) {
                return chunked ? latent_rows(upscaled[chunk], 0,
                                             chunk_layouts[chunk].latent_frames() * full_frame)
                               : stage2_view;
            };
            const auto chunk_stage1 = [&](std::size_t chunk) {
                return chunked
                           ? latent_rows(clip1, chunk_layouts[chunk].first_latent() * half_frame,
                                         chunk_layouts[chunk].latent_frames() * half_frame)
                           : stage1_view;
            };
            if (chunked) {
                for (std::size_t chunk = 0; chunk < chunk_count; ++chunk) {
                    upscaled[chunk] =
                        latent_buffer(gpu, chunk_layouts[chunk].latent_frames() * full_frame,
                                      "upscaled chunk video latent");
                }
            }
            // Stage 2's input, each chunk's latent on its own under its own name in a chunked run:
            // its start, or before AdaIN its upscaled latent, in the buffers the chunks start
            // from, read or captured as a Stage2Station.
            const auto stage2_parts = [&] {
                std::vector<LatentPart> parts;
                for (std::size_t chunk = 0; chunk < chunk_count; ++chunk) {
                    parts.push_back({chunked ? chunk_latent_name(chunk + 1) : "video_latent",
                                     chunk_grid(chunk, 2), chunk_upscaled(chunk)});
                }
                return parts;
            };
            // Keep the rows the decoder will read after the transformer has released its weights.
            // A chunk decode keeps each complete window. A whole-clip decode keeps each timestamp
            // once, using the same ownership of carried frames as the final latent.
            const auto capture_preview = [&](std::vector<Buffer>& saved) {
                if (!previews) {
                    return;
                }
                if (saved.empty()) {
                    const std::size_t count = decode_chunks ? chunk_count : 1;
                    for (std::size_t i = 0; i < count; ++i) {
                        const auto tokens =
                            decode_chunks ? chunk_grid(i, 2).tokens() : full.tokens();
                        saved.push_back(latent_buffer(gpu, tokens, "stage 2 preview"));
                    }
                }
                for (std::size_t i = 0; i < chunk_count; ++i) {
                    const ChunkLayout& layout = chunk_layouts[i];
                    const auto skip = decode_chunks ? 0 : layout.carried_latents();
                    const auto first = decode_chunks ? 0 : layout.first_latent() + skip;
                    const auto rows = (layout.latent_frames() - skip) * full_frame;
                    const auto output =
                        latent_rows(saved[decode_chunks ? i : 0], first * full_frame, rows);
                    const auto input = chunk_upscaled(i);
                    const auto offset =
                        static_cast<std::size_t>(skip * full_frame * 128) * sizeof(_Float16);
                    output.host.copy_from(input.host.subspan(offset, output.nbytes()).read());
                }
            };
            if (supplied_start) {
                // The start read in place of the upscaler's latent restyled by AdaIN: the
                // upscaler is not read, and nothing restyles or measures what was read.
                const auto load_start = Clock::now();
                const char* const phase = "LTX-2: load stage-2 start";
                start_phase(Phase::load_latents, phase, 2);
                read_stage2_start(SafetensorsFile(request.stage2_start), stage2_parts(),
                                  slots ? &stage2_slots : nullptr,
                                  stage2_station_metadata("ltx2_stage2_start"));
                end_phase(Phase::load_latents, phase, 2, seconds_since(load_start));
                report.stage2_start = "supplied";
                write_again(request.stage2_start, request.stage2_start_output, Phase::save_latents,
                            2, "LTX-2: save stage 2's start");
            } else {
                const auto upscale_start = Clock::now();
                start_phase(Phase::upscale, "LTX-2: upscale video latent");
                {
                    const SafetensorsFile upscaler_file(request.spatial_upscaler);
                    const SafetensorsFile vae_file(vae_path);
                    SpatialUpscaler upscaler(gpu, upscaler_file, vae_file);
                    for (std::size_t chunk = 0; chunk < chunk_count; ++chunk) {
                        upscaler.upscale(chunk_stage1(chunk), chunk_layouts[chunk].latent_frames(),
                                         first.height, first.width, chunk_upscaled(chunk));
                    }
                    // The slots upsampled as a video of one frame per slot, to seed stage 2's.
                    if (slots) {
                        upscaler.upscale(stage1_slots,
                                         static_cast<std::int64_t>(keyframe_frames.size()),
                                         first.height, first.width, stage2_slots);
                    }
                }
                report.upscale_seconds = seconds_since(upscale_start);
                end_phase(Phase::upscale, "LTX-2: upscale video latent", 0, report.upscale_seconds);
                report.stage2_start = "computed";
                capture_preview(preview_upscaled);
                if (!request.stage2_upscaled_output.empty()) {
                    const auto save_start = Clock::now();
                    const char* const phase = "LTX-2: save stage 2's upscaled latent";
                    start_phase(Phase::save_latents, phase, 2);
                    Stage2Station(stage2_parts(), slots ? &stage2_slots : nullptr)
                        .write(request.stage2_upscaled_output, request.leftovers,
                               stage2_station_metadata("ltx2_stage2_upscaled"));
                    end_phase(Phase::save_latents, phase, 2, seconds_since(save_start));
                }
            }
            // Stage 2's AdaIN (GenerateRequest::adain): each chunk's upscaled latent restyled
            // toward its own stage-1 latent at one shared push for the clip, before anything
            // conditions or noises it, the slots staying as upscaled; with a gauge and nothing to
            // restyle, only measured for the gauge's readings. A guard that may retry keeps each
            // chunk's upscaled latent as it was, to restyle again.
            std::optional<AdainStage> adain;
            std::vector<AdainStage::Chunk> adain_chunks;
            const bool may_retry = adain_runs && request.adain.guard == AdainGuard::retry &&
                                   request.adain.calibration.warning_level.has_value();
            std::vector<Buffer> upscaled_kept;
            // Every chunk measured and restyled at `factor`, a retry's, else the request's push,
            // the final predicted from `offset`, into report.adain under a phase of its own.
            const auto run_adain = [&](std::optional<double> factor, double offset,
                                       std::string_view phase) {
                const auto adain_start = Clock::now();
                start_phase(Phase::restyle_latent, phase, 2);
                AdainReport restyle;
                for (const std::string& notice :
                     adain->restyle(adain_chunks, factor, offset, restyle)) {
                    emit({.kind = Kind::warning, .message = notice});
                }
                if (restyle.automatic || restyle.anchored || factor) {
                    restyle.target = request.adain.calibration.target;
                }
                restyle.guard = std::string(adain_guard_name(request.adain.guard));
                restyle.seconds = seconds_since(adain_start);
                report.adain = std::move(restyle);
                emit({.kind = Kind::ended,
                      .phase = Phase::restyle_latent,
                      .name = phase,
                      .stage = 2,
                      .seconds = report.adain->seconds,
                      .adain = &*report.adain});
            };
            if (adain_runs) {
                // The early batch built the restyle's pipelines; it finishes before they are made.
                ahead->wait();
                adain.emplace(gpu, request.adain);
                for (std::size_t chunk = 0; chunk < chunk_count; ++chunk) {
                    const ChunkLayout& layout = chunk_layouts[chunk];
                    AdainStage::Chunk own{
                        chunk_upscaled(chunk), chunk_stage1(chunk),
                        AdainGrid{layout.latent_frames(), full.height, full.width}};
                    // A chunk of several: its stage-1 latent with the clip's frame before it and
                    // the frame after it, where the clip has them, which the anchored map's
                    // persistence reads, so that the chunk's gate is the clip's on every frame.
                    if (chunked) {
                        own.context = {
                            .before = layout.first_latent() > 0 ? 1 : 0,
                            .after = layout.first_latent() + layout.latent_frames() < first.frames
                                         ? 1
                                         : 0};
                        own.context_stage1 = latent_rows(
                            clip1, (layout.first_latent() - own.context.before) * half_frame,
                            (layout.latent_frames() + own.context.before + own.context.after) *
                                half_frame);
                    }
                    adain_chunks.push_back(own);
                }
                if (may_retry) {
                    runtime::CommandBuffer commands = gpu.begin("AdaIN: upscaled latents kept");
                    for (const AdainStage::Chunk& chunk : adain_chunks) {
                        const std::int64_t tokens = chunk.upscaled.dim(0);
                        upscaled_kept.push_back(
                            latent_buffer(gpu, tokens, "upscaled latent kept for AdaIN's guard"));
                        kernels::encode_map(values, commands, chunk.upscaled,
                                            latent_rows(upscaled_kept.back(), 0, tokens));
                    }
                    gpu.wait(gpu.commit(commands));
                }
                run_adain(std::nullopt, request.adain.calibration.offset,
                          request.adain.restyles() ? "LTX-2: restyle upscaled latent"
                                                   : "LTX-2: measure upscaled latent");
            }
            // Capture before conditioning can change the stream. A guard can select a later
            // attempt, so publish its station only after that decision.
            std::optional<Stage2Station> captured_start;
            const auto publish_start = [&] {
                const auto begin = Clock::now();
                const char* phase = "LTX-2: save stage 2's start";
                start_phase(Phase::save_latents, phase, 2);
                captured_start->write(request.stage2_start_output, request.leftovers,
                                      stage2_station_metadata("ltx2_stage2_start"));
                captured_start.reset();
                end_phase(Phase::save_latents, phase, 2, seconds_since(begin));
            };
            const auto capture_start = [&] {
                capture_preview(preview_start);
                if (!supplied_start && !request.stage2_start_output.empty()) {
                    captured_start.emplace(stage2_parts(), slots ? &stage2_slots : nullptr);
                    if (!may_retry) {
                        publish_start();
                    }
                }
            };
            capture_start();
            // Stage 1's conditions are dropped with its appended tokens; stage 2's images are
            // encoded at full size, as its reference already is.
            stage1_conditioned.reset();
            stage_references[0] = Buffer();
            if (encodes_images || guide_stages[1]) {
                encode_media(2, full, request.stage2_conditioning);
            }

            // The refiner's transformer in place of the run's, which, with its borrowers and its
            // stage-1 adapters, is gone before the refiner's binds.
            const std::size_t stage1_weight_bytes = report.weight_bytes;
            const std::vector<StageAdapter>& stage2_profile = stage_segments[1].front().profile;
            if (refiner != nullptr) {
                adapter_weights[0].reset();
                segment_weights[0].clear();
                bind_transformer(2, stage2_profile);
            } else {
                // Stage 1's last segment's weights serve stage 2 when it starts with their profile.
                const bool rebind = !resume && bound_profile != stage2_profile;
                if (rebind) {
                    bind_transformer(2, stage2_profile);
                } else if (!resume) {
                    report_adapters(2);
                    // The video alone over the same weights: a transformer made without audio.
                    if (own_stage2) {
                        make_transformer(2);
                    }
                }
            }
            const auto stage2_start = Clock::now();
            stage_number = 2;
            // The run's audio: refined with the video, chunk by chunk from the clip's, each chunk's
            // carried audio already refined by the chunk before it; frozen beside it, read at
            // sigma 0 and never noised or written; or left out, the audio latent then neither
            // noised, read nor written. Frozen or left out, it stays stage 1's.
            const bool frozen = stage2_audio == RefinerAudio::frozen && stage2_audio_tokens > 0;
            // What stage 2 starts from, kept for a guard's retry: a run of one chunk's stage-2
            // stream as conditioned (its appended tokens, the slots and an HDR conversion's
            // reference among them), the clip's audio when stage 2 refines it, and the noise
            // stream. A chunked run's stage 2 starts each chunk from its upscaled latent, kept
            // with the rest of AdaIN's.
            Buffer stream_kept, audio_kept;
            std::optional<kernels::NoiseStream> noise_kept;
            const bool audio_refined = stage2_audio_tokens > 0 && !frozen;
            if (may_retry) {
                runtime::CommandBuffer commands = gpu.begin("AdaIN: stage 2's start kept");
                if (!chunked) {
                    stream_kept = latent_buffer(gpu, stage2_stream.tokens,
                                                "stage 2 stream kept for AdaIN's guard");
                    kernels::encode_map(values, commands,
                                        latent_rows(stage2_video, 0, stage2_stream.tokens),
                                        latent_rows(stream_kept, 0, stage2_stream.tokens));
                }
                if (audio_refined) {
                    audio_kept = latent_buffer(gpu, audio_tokens, "audio kept for AdaIN's guard");
                    kernels::encode_map(values, commands, audio_view,
                                        runtime::view(audio_kept, DType::f16, {audio_tokens, 128}));
                }
                gpu.wait(gpu.commit(commands));
                noise_kept = initial;
            }
            // Each chunk after the first keeps the exposure its stage-2 start gives its new frames
            // (chunk_exposure.hpp), unless the run turns that off.
            std::optional<ExposureKeeper> exposure_keeper;
            if (chunked && !audio_only && request.chunks->exposure == ChunkExposure::keep) {
                exposure_keeper.emplace(gpu, 128);
            }
            // Every chunk's stage 2, under phases named with `retry` after the stage's name, its
            // steps recorded with their chunk and the attempt, the first 0.
            std::int64_t attempt = -1;
            const auto refine = [&](std::string_view retry) {
                ++attempt;
                for (std::size_t chunk = 0; chunk < chunk_count; ++chunk) {
                    const auto chunk_start = Clock::now();
                    const ConditionedVideo& stream = stage2_streams[chunk];
                    stage_phase = chunk_phase(refiner != nullptr ? "LTX-2: refiner stage 2"
                                                                 : "LTX-2: distilled stage 2",
                                              chunk) +
                                  std::string(retry);
                    step_chunk = static_cast<std::int64_t>(chunk);
                    step_attempt = attempt;
                    start_phase(Phase::denoise, stage_phase, 2,
                                static_cast<std::int64_t>(stage2_sigmas.size() - 1), "step");
                    // A chunk's stage 2 starts from its upscaled latent and zeros for its appended
                    // tokens, its audio from the clip's.
                    if (chunked) {
                        runtime::CommandBuffer commands = gpu.begin("chunk stage start");
                        kernels::encode_map(values, commands, chunk_upscaled(chunk),
                                            latent_rows(stage2_video, 0, stream.base_tokens));
                        zero_rows(commands, stage2_video, stream.base_tokens,
                                  stream.tokens - stream.base_tokens);
                        if (stage2_audio_tokens > 0) {
                            const ChunkAudio& part = chunk_audio[chunk];
                            kernels::encode_map(values, commands,
                                                latent_rows(clip_audio, part.first, part.frames),
                                                latent_rows(audio, 0, part.frames));
                        }
                        gpu.wait(gpu.commit(commands));
                    }
                    std::optional<ConditionedBuffers> own_conditions;
                    if (!conversion && (encodes_images || guide_stages[1] || chunked)) {
                        own_conditions = chunk_conditioned(chunk, 2, stream, clip2);
                    }
                    const std::optional<ConditionedBuffers>& conditions =
                        conversion ? stage2_conditioned : own_conditions;
                    const std::vector<float> audio_positions =
                        stage2_audio_tokens > 0 ? ltx2::audio_positions(chunk_audio[chunk].frames)
                                                : std::vector<float>();
                    const std::optional<AudioConditions> audio_conditioned =
                        stage2_audio_tokens > 0 && !frozen ? audio_conditions(chunk) : std::nullopt;
                    const std::unique_ptr<kernels::NoiseStream> stage2_noise =
                        chunk_noise(2, chunk);
                    DenoiseStreams stage2 =
                        chunk_streams(chunk, 2, stage2_video, stream, conditions,
                                      chunk_grid(chunk, 2), audio_positions, audio_conditioned);
                    // A refiner's own text.
                    if (refiner != nullptr && (refiner_station || refiner_prompt)) {
                        stage2.video_text_weights =
                            refiner_weights.video ? &*refiner_weights.video : nullptr;
                        stage2.audio_text_weights =
                            refiner_weights.audio ? &*refiner_weights.audio : nullptr;
                        stage2.video_context =
                            runtime::view(stage2_text.video, DType::f16,
                                          {stage2_text.rows, refiner_config->video.dim});
                        if (stage2_audio_tokens > 0) {
                            stage2.audio_context =
                                runtime::view(stage2_text.audio, DType::f16,
                                              {stage2_text.rows, refiner_config->audio.dim});
                        }
                    }
                    if (stage2_audio_tokens == 0) {
                        stage2.audio_latent = TensorView{};
                        stage2.audio_positions = {};
                        stage2.audio_context = TensorView{};
                    }
                    stage2.audio_frozen = frozen;
                    std::vector<StepTiming> steps;
                    for (const AdapterSegment& segment : stage_segments[1]) {
                        if (segment.profile != bound_profile) {
                            bound();
                            bind_transformer(2, segment.profile, segment.first);
                        }
                        const std::vector<StepTiming> part = denoiser->stage(
                            stage2, stage2_sigmas, samplers[1], initial, stage2_noise.get(),
                            streamed.get(), step_line, request.stage2_sparse_attention,
                            {segment.first, segment.end}, coherence[1]);
                        steps.insert(steps.end(), part.begin(), part.end());
                    }
                    for (StepTiming& step : steps) {
                        step.chunk = static_cast<std::int64_t>(chunk);
                        step.attempt = attempt;
                    }
                    report.stage2_steps.insert(report.stage2_steps.end(), steps.begin(),
                                               steps.end());
                    if (stage2_noise) {
                        report.stage_noise[1] = state_of(*stage2_noise);
                    }
                    // A later chunk's new frames, refined beside the frames it carries in, kept at
                    // the exposure their start gives them, as the earlier chunk's output there
                    // measures the refine's own change.
                    if (exposure_keeper && chunk > 0 && stream.carried.count > 0) {
                        const std::int64_t frame = full.height * full.width;
                        report.chunks[chunk].exposure_shift = exposure_keeper->keep(
                            latent_rows(stage2_video, 0, stream.base_tokens), chunk_upscaled(chunk),
                            latent_rows(clip2, chunk_layouts[chunk].first_latent() * frame,
                                        stream.carried.count),
                            frame, stream.carried.count / frame);
                    }
                    stitch_chunk(chunk, 2, stage2_video, clip2, stage2_audio_tokens > 0 && !frozen);
                    const double seconds = seconds_since(chunk_start);
                    if (chunked) {
                        report.chunks[chunk].stage2_seconds += seconds;
                    }
                    end_phase(Phase::denoise, stage_phase, 2, seconds,
                              static_cast<std::int64_t>(steps.size()));
                }
            };
            refine("");
            // The guard: the final latent read on the gauge, then a warning, or stage 2 once more
            // from the same start at the shared push the measured final asks for.
            if (adain && request.adain.gauge) {
                const AdainGuard guard = request.adain.guard;
                // The final's reading into report.adain under a phase of its own; returns it.
                const auto read_final = [&](std::string_view phase) {
                    const auto read_start = Clock::now();
                    start_phase(Phase::read_gauge, phase, 2);
                    const double final = adain->read(stage2_view);
                    report.adain->gauge->final = final;
                    const AdainStage::Verdict verdict = adain->judge(*report.adain, final);
                    report.adain->warning_level = verdict.level;
                    report.adain->guard = guard == AdainGuard::off     ? "off"
                                          : !verdict.level             ? "unread"
                                          : !verdict.past              ? "within"
                                          : verdict.retry              ? "retried"
                                          : guard == AdainGuard::retry ? "kept"
                                                                       : "warned";
                    emit({.kind = Kind::ended,
                          .phase = Phase::read_gauge,
                          .name = phase,
                          .stage = 2,
                          .seconds = seconds_since(read_start),
                          .adain = &*report.adain});
                    return verdict;
                };
                const AdainStage::Verdict verdict =
                    read_final("LTX-2: read the final latent's gauge");
                const double final = *report.adain->gauge->final;
                if (verdict.past && guard != AdainGuard::off) {
                    const std::string& provisional = request.adain.calibration.provisional;
                    const std::string past = std::format(
                        "AdaIN: the final latent reads {:.2f} on the gauge, past the guard's "
                        "warning level {:.2f} for this refine{}, where a one-step refine draws a "
                        "fine grid on smooth surfaces",
                        final, *verdict.level,
                        provisional.empty() ? "" : " (provisional: " + provisional + ")");
                    if (verdict.retry) {
                        emit({.kind = Kind::warning,
                              .message = std::format(
                                  "{}: stage 2 runs again at shared push {:.3g}, picked for "
                                  "the target {:g} from this final, in place of {:.3g}",
                                  past, *verdict.retry, request.adain.calibration.target,
                                  report.adain->factor)});
                        // Stage 2's start as it was: a run of one chunk's stream, every chunk's
                        // upscaled latent over it, the audio and the noise stream.
                        {
                            runtime::CommandBuffer commands = gpu.begin("AdaIN: stage 2's start");
                            if (!chunked) {
                                kernels::encode_map(
                                    values, commands,
                                    latent_rows(stream_kept, 0, stage2_stream.tokens),
                                    latent_rows(stage2_video, 0, stage2_stream.tokens));
                            }
                            for (std::size_t chunk = 0; chunk < chunk_count; ++chunk) {
                                const TensorView& own = adain_chunks[chunk].upscaled;
                                kernels::encode_map(
                                    values, commands,
                                    latent_rows(upscaled_kept[chunk], 0, own.dim(0)), own);
                            }
                            if (audio_refined) {
                                kernels::encode_map(
                                    values, commands,
                                    runtime::view(audio_kept, DType::f16, {audio_tokens, 128}),
                                    audio_view);
                            }
                            gpu.wait(gpu.commit(commands));
                        }
                        initial = *noise_kept;
                        const AdainReport::Attempt first{.factor = report.adain->factor,
                                                         .start = report.adain->gauge->start,
                                                         .final = final};
                        run_adain(*verdict.retry, verdict.offset,
                                  "LTX-2: restyle upscaled latent, guard retry");
                        report.adain->first = first;
                        capture_start();
                        refine(", guard retry");
                        const AdainStage::Verdict again =
                            read_final("LTX-2: read the final latent's gauge, guard retry");
                        report.adain->guard = "retried";
                        if (again.past) {
                            emit({.kind = Kind::warning,
                                  .message = std::format(
                                      "AdaIN: after the guard's retry the final latent still "
                                      "reads {:.2f} on the gauge, past {:.2f}",
                                      *report.adain->gauge->final, *again.level)});
                        }
                    } else if (guard == AdainGuard::retry) {
                        emit({.kind = Kind::warning,
                              .message = past + ", and no lower shared push lowers the start's "
                                                "reading, so the guard keeps it"});
                    } else if (report.adain->anchored) {
                        emit({.kind = Kind::warning,
                              .message = past + anchored_guard_advice(*report.adain->anchored,
                                                                      report.adain->factor)});
                    } else {
                        emit({.kind = Kind::warning,
                              .message = past +
                                         "; a lower --adain, or --adain auto, keeps it under, "
                                         "and --adain-guard retry refines again at once"});
                    }
                }
            }
            if (captured_start) {
                publish_start();
            }
            bound();
            if (refiner != nullptr) {
                // The run's weights are stage 1's; the refiner's its own.
                report.refiner->weight_bytes = report.weight_bytes;
                report.weight_bytes = stage1_weight_bytes;
            }
            report.initial_noise = state_of(initial);
            report.stage2_seconds = seconds_since(stage2_start);
            if (!request.final_latents.empty()) {
                const auto save_start = Clock::now();
                start_phase(Phase::save_latents, "LTX-2: save stage 2 latents", 2);
                write_latent_station(request.final_latents, request.leftovers, stage2_view, full,
                                     audio_station, station_metadata(2, initial),
                                     slots ? &stage2_slots : nullptr);
                end_phase(Phase::save_latents, "LTX-2: save stage 2 latents", 2,
                          seconds_since(save_start));
            }
        }
    }
    gpu.take_timings();
    require(!layer_tap || layer_tap->done(), "the run denoised no video step for the layer tap");

    // The audio first: its models are small, and its samples go into the MP4's track, or a
    // text-to-audio run's M4A.
    std::optional<DecodedAudio> decoded_audio;
    // A frozen audio file's sound as read, which the MP4 and the WAV carry in place of a decode.
    std::optional<media::AudioSamples> held_sound;
    if (sound_pages) {
        const GenerateRequest::FrozenAudio& sound = *request.frozen_audio;
        held_sound = media::AudioSamples{
            sound_pages->memory,
            page_floats(*sound_pages, static_cast<std::size_t>(sound.samples * sound.channels)),
            sound.samples, sound.channels, sound.sample_rate};
        report.audio_samples = sound.samples;
        report.audio_channels = sound.channels;
        report.audio_sample_rate = sound.sample_rate;
        if (!request.wav.empty()) {
            media::write_wav(request.wav, request.leftovers, *held_sound);
        }
    }
    const bool wants_audio =
        request.generate_audio && !frozen_audio_file &&
        (!request.video.empty() || !request.m4a.empty() || !request.wav.empty());
    if (wants_audio) {
        const auto audio_start = Clock::now();
        start_phase(Phase::decode_audio, "LTX-2: audio decode and vocoder");
        const SafetensorsFile audio_file(audio_path);
        AudioDecodeReport audio_report;
        if (chunked) {
            // Each chunk's audio decoded on its own, from its rows of the clip's, then joined on
            // the clip's time (stitch_audio).
            std::vector<DecodedAudio> parts;
            for (const ChunkAudio& part : chunk_audio) {
                const TensorView rows = latent_rows(clip_audio, part.first, part.frames);
                parts.push_back(decode_audio(
                    gpu, audio_file, audio_channels_first_view(rows, kAudioChannels, kAudioBins),
                    audio_options, audio_report));
            }
            gpu.finish();
            decoded_audio.emplace(stitch_audio(gpu, parts, chunk_layouts, request.frame_rate));
        } else {
            decoded_audio.emplace(decode_audio(
                gpu, audio_file, audio_channels_first_view(audio_view, kAudioChannels, kAudioBins),
                audio_options, audio_report));
        }
        report.onset =
            audio::repair_onset(decoded_audio->data(), decoded_audio->samples,
                                decoded_audio->channels, decoded_audio->sample_rate, request.onset);
        report.audio_samples = decoded_audio->samples;
        report.audio_channels = decoded_audio->channels;
        report.audio_sample_rate = decoded_audio->sample_rate;
        if (!request.wav.empty()) {
            media::write_wav(request.wav, request.leftovers, decoded_audio->media_samples());
        }
        if (!request.m4a.empty()) {
            media::write_m4a(request.m4a, request.leftovers, decoded_audio->media_samples());
        }
        report.audio_seconds = seconds_since(audio_start);
        end_phase(Phase::decode_audio, "LTX-2: audio decode and vocoder", 0, report.audio_seconds);
    }

    // A frozen video file's own track, passed through, with the new audio: no frame is decoded.
    if (frozen_file && !request.video.empty()) {
        const auto mux_start = Clock::now();
        const char* const name = "LTX-2: the frozen video's track with the new audio";
        start_phase(Phase::mux_video, name);
        media::remux_with_audio(request.frozen_video->path, request.video, request.leftovers,
                                decoded_audio->media_samples());
        report.video_seconds = seconds_since(mux_start);
        end_phase(Phase::mux_video, name, 0, report.video_seconds);
    }
    const bool writes_final_video =
        !frozen_file && (!request.video.empty() || !request.frames_out.empty() ||
                         !request.vae_frames.empty() || !request.exr_frames.empty());
    if (writes_final_video || previews) {
        const auto video_start = Clock::now();
        const bool diffusion = request.video_decoder == VideoDecoderKind::diffusion;
        const char* const what =
            diffusion ? (request.video.empty() ? "LTX-2: diffusion VAE decode"
                                               : "LTX-2: diffusion VAE decode and HEVC encode")
                      : (request.video.empty() ? "LTX-2: VAE decode"
                                               : "LTX-2: VAE decode and HEVC encode");
        if (writes_final_video) {
            start_phase(Phase::decode_video, what, 0, request.frames, "frame");
        }
        const SafetensorsFile vae_file(vae_path);
        // The conv decoder, or the diffusion decoder with its noise a fresh stream at the run's
        // seed on its noise stream; the tiles in decode_options serve both.
        std::optional<ConvVideoDecoder> conv;
        std::optional<DiffusionVideoDecoder> diffusion_decoder;
        if (diffusion) {
            diffusion_decoder.emplace(
                gpu, vae_file,
                DiffusionVideoDecoder::Options{.tiles = request.decode_options,
                                               .sharpening = request.diffusion_decode,
                                               .seed = request.seed,
                                               .noise = request.noise_backend});
        } else {
            conv.emplace(gpu, vae_file, ConvDecoderConfig::ltx(), request.decode_options);
        }
        // The frames of `buffers`' latent of `grid` decoded to `output`, with the recorded
        // diffusion tiles `replay` when they fit.
        const auto render_frames = [&](std::span<const Buffer> buffers,
                                       const VideoLatentShape& grid, FrameOutputs output,
                                       std::string_view phase, const DiffusionTiles* replay) {
            output.leftovers = request.leftovers;
            output.count = request.frames;
            output.rate = request.frame_rate;
            output.quality = request.encode_quality;
            output.decoder = diffusion ? "LTX diffusion video decoder" : "LTX conv video decoder";
            FrameWriter writer = open_frame_writer(gpu, output);
            // HDR frame writers allocate staging buffers. Check replay and plan any fallback
            // against the same budget after those buffers are live.
            std::optional<std::size_t> sampled_budget;
            std::optional<DiffusionTilePlan> replayed;
            if (replay != nullptr) {
                const DiffusionTilePlan plan{replay->tile_frames, replay->overlap_frames,
                                             replay->tile_pixels, replay->overlap_pixels};
                const std::size_t budget = diffusion_decoder->memory_budget();
                sampled_budget = budget;
                if (diffusion_decoder->addressable(grid.frames, grid.height, grid.width, plan) &&
                    diffusion_decoder->buffer_bytes(grid.frames, grid.height, grid.width, plan) <=
                        budget) {
                    replayed = plan;
                } else {
                    std::string tiles = plan.one_pass() ? "one pass" : "";
                    if (plan.tile_frames > 0) {
                        tiles = std::format("{}-frame tiles overlapping by {}", plan.tile_frames,
                                            plan.overlap_frames);
                    }
                    if (plan.tile_pixels > 0) {
                        tiles += std::format("{}{}-pixel tiles overlapping by {}",
                                             tiles.empty() ? "" : " and ", plan.tile_pixels,
                                             plan.overlap_pixels);
                    }
                    emit({.kind = Kind::warning,
                          .message = std::format(
                              "Diffusion decode: the saved run's tiles, {}, do not fit the {} MiB "
                              "this decode may take; the decoder plans its own, so the frames "
                              "can differ from the saved run's",
                              tiles, budget >> 20)});
                }
            }
            TimedSink timed(writer, [&](double units) {
                advance_phase(Phase::decode_video, phase, 0, units);
                check_stop();
            });
            const auto decode = [&](const TensorView& rows, std::int64_t frames, FrameSink& sink) {
                const TensorView latent =
                    channels_first_view(rows, frames, grid.height, grid.width);
                if (diffusion) {
                    diffusion_decoder->decode(latent, sink, replayed ? &*replayed : nullptr,
                                              sampled_budget);
                } else {
                    conv->decode(latent, sink);
                }
            };
            if (decode_chunks) {
                ChunkSeams seams(gpu, timed, output.height, output.width,
                                 request.chunks->blend_frames);
                const std::int64_t plane = grid.height * grid.width;
                for (std::size_t i = 0; i < chunk_count; ++i) {
                    const ChunkLayout& chunk = chunk_layouts[i];
                    seams.begin(chunk);
                    const bool whole = buffers.size() == 1;
                    const auto rows = latent_rows(buffers[whole ? 0 : i],
                                                  whole ? chunk.first_latent() * plane : 0,
                                                  chunk.latent_frames() * plane);
                    decode(rows, chunk.latent_frames(), seams);
                }
                seams.finish();
            } else {
                decode(latent_rows(buffers.front(), 0, grid.tokens()), grid.frames, timed);
            }
            require(writer.written() == request.frames,
                    "the decoder handed out " + std::to_string(writer.written()) + " of " +
                        std::to_string(request.frames) + " frames");
            writer.finish();
        };
        if (writes_final_video) {
            std::optional<media::AudioSamples> track = held_sound;
            if (decoded_audio) {
                track = decoded_audio->media_samples();
            }
            std::optional<HdrOutputs> hdr;
            if (request.hdr) {
                hdr = HdrOutputs{hdr_working, kernel_authoring(*request.hdr), request.exr_frames,
                                 request.heic_frames};
            }
            const Buffer& final = decode_stage1 ? clip1 : clip2;
            const auto& replay = request.diffusion_decode.replay;
            const bool try_replay =
                diffusion && replay && !decode_chunks && !request.decode_options.tile_frames;
            render_frames(std::span(&final, 1), decoded,
                          {.frames = request.frames_out,
                           .video = request.video,
                           .pngs = request.vae_frames,
                           .width = out_width,
                           .height = out_height,
                           .audio = track ? &*track : nullptr,
                           .hdr = hdr},
                          what, try_replay ? &*replay : nullptr);
            if (diffusion) {
                const DiffusionVideoDecoder::Memory& memory = diffusion_decoder->memory();
                const DiffusionVideoDecoder::NoiseState& noise = diffusion_decoder->noise_state();
                const bool mlx = noise.backend == NoiseBackend::mlx;
                report.decode_tiles = memory.tiles;
                report.diffusion_decode = GenerateReport::DiffusionDecode{
                    .tile_frames = memory.plan.tile_frames,
                    .overlap_frames = memory.plan.overlap_frames,
                    .tile_pixels = memory.plan.tile_pixels,
                    .overlap_pixels = memory.plan.overlap_pixels,
                    .temporal_tiles = memory.temporal_tiles,
                    .row_tiles = memory.row_tiles,
                    .column_tiles = memory.column_tiles,
                    .noise = {mlx ? kMlxBackend : kTorchMpsBackend,
                              mlx ? kMlxProfile : kTorchMpsProfile, noise.seed, noise.draws,
                              noise.elements, noise.philox_blocks}};
            } else {
                report.decode_tiles = conv->memory().tiles;
            }
            report.video_seconds = seconds_since(video_start);
            emit({.kind = Kind::ended,
                  .phase = Phase::decode_video,
                  .name = what,
                  .seconds = report.video_seconds,
                  .count = request.frames,
                  .tiles = report.decode_tiles});
        }
        if (previews) {
            StagedFile directory(request.intermediates, request.leftovers,
                                 StagedFile::Kind::directory);
            const auto preview = [&](std::string_view name, const VideoLatentShape& grid,
                                     std::span<const Buffer> buffers, int scale) {
                const auto started = Clock::now();
                const std::string phase = "LTX-2: decode intermediate " + std::string(name);
                start_phase(Phase::decode_video, phase, 0, request.frames, "frame");
                const std::filesystem::path stem = directory.temporary() / name;
                FrameOutputs output;
                output.width = request.width / scale;
                output.height = request.height / scale;
                if (request.decode_intermediates != IntermediateDecode::frames) {
                    output.video = stem.string() + ".mp4";
                }
                const bool frames = request.decode_intermediates != IntermediateDecode::video;
                if (request.hdr) {
                    output.hdr = HdrOutputs{hdr_working, kernel_authoring(*request.hdr), {}, {}};
                    if (frames) {
                        output.hdr->exr = stem.string() + "_frames";
                    }
                } else if (frames) {
                    output.pngs = stem.string() + "_frames";
                }
                render_frames(buffers, grid, std::move(output), phase, nullptr);
                end_phase(Phase::decode_video, phase, 0, seconds_since(started), request.frames);
            };
            preview("stage1", first, std::span(&clip1, 1), 2);
            if (!supplied_start) {
                preview("stage2_upscaled", full, preview_upscaled, 1);
            }
            preview("stage2_start", full, preview_start, 1);
            directory.publish();
        }
    }
    gpu.set_timing(false);
    report.total_seconds = seconds_since(started);
    report.peak_footprint = runtime::process_footprint().peak;
    return report;
}

DurationReport predict_duration(const GenerateRequest& request, const DurationRequest& duration) {
    using Kind = GenerateEvent::Kind;
    require(request.shared != nullptr,
            "an automatic duration keeps its text conditioning for the run that follows");
    require(request.restart == GenerateRequest::Restart::none,
            "a restart takes the frames its run recorded");
    require(request.text_conditioning.empty() == request.prompt.has_value(),
            "the prompt tensors come from a text station or a prompt, one of them");
    require(!request.prompt || !request.text_encoder.empty(),
            "a prompt is encoded with the text encoder, LTX-2.5's Gemma 4 file, which is missing");
    const auto emit = [&](const GenerateEvent& event) {
        if (request.events) {
            request.events(event);
        }
    };
    const auto start_phase = [&](Phase phase, std::string_view name) {
        if (request.stop.stop_requested()) {
            throw Canceled("generate: stopped");
        }
        emit({.kind = Kind::started, .phase = phase, .name = name});
    };
    runtime::Gpu gpu;
    const TransformerFiles transformer_files(request.transformer);
    require_folder_sources(request, transformer_files);
    std::optional<SafetensorsFile> connectors;
    const TransformerConfig config = TransformerConfig::ltx(transformer_files);
    require(transformer_generation(transformer_files) == ModelGeneration::ltx25,
            "the duration head is LTX-2.5's, and " + request.transformer.string() +
                " holds LTX-2.3's transformer");
    // One product family for the prompt and the head, and every pipeline they will run, built
    // while the prompt encodes or the station loads: the prompt's first, which it needs first.
    const kernels::ProductKernels products(gpu);
    const SafetensorsFile head_file(duration.head);
    std::vector<std::function<void()>> jobs;
    if (request.prompt) {
        jobs = prompt_pipeline_builds(gpu, products, request.text_encoder,
                                      connectors_file(request, transformer_files, connectors));
    }
    for (std::function<void()>& build :
         DurationHead::pipeline_builds(gpu, products, head_file, DType::f16)) {
        jobs.push_back(std::move(build));
    }
    runtime::PipelineBatch ahead(std::move(jobs));
    const auto text_start = Clock::now();
    TextConditioning text;
    std::optional<PromptReport> prompt_report;
    if (request.prompt) {
        start_phase(Phase::encode_prompt, "LTX-2: encode prompt");
        EncodedPrompt encoded =
            encode_prompt(gpu, products, request.text_encoder,
                          connectors_file(request, transformer_files, connectors), *request.prompt,
                          kPromptTokens, DType::f32, true, request.prompt_weights);
        text = encoded_text(gpu, encoded);
        prompt_report = encoded.report;
        emit({.kind = Kind::ended,
              .phase = Phase::encode_prompt,
              .name = "LTX-2: encode prompt",
              .seconds = prompt_report->seconds,
              .prompt = &*prompt_report});
    } else {
        start_phase(Phase::load_text, "LTX-2: load text conditioning");
        const SafetensorsFile text_file(request.text_conditioning);
        if (const std::optional<std::string> warning =
                check_text_conditioning(text_file, ModelGeneration::ltx25, request.unconditional)) {
            emit({.kind = Kind::warning, .message = *warning});
        }
        text = read_text_conditioning(gpu, text_file, config.video.dim, config.audio.dim);
        // Its prompt weights go to the run with its text, when the run reads prompt weights.
        if (!request.prompt_weights && has_text_weights(text)) {
            set_text_weights(gpu, text, {}, {});
            emit({.kind = Kind::warning,
                  .message = request.text_conditioning.string() +
                             " holds prompt weights, which apply only with prompt weights on; "
                             "this run leaves them out"});
        }
        emit({.kind = Kind::ended,
              .phase = Phase::load_text,
              .name = "LTX-2: load text conditioning",
              .seconds = seconds_since(text_start)});
    }
    request.shared->text =
        kept_text(run_text_key(request), text, config.video.dim, config.audio.dim, prompt_report);

    start_phase(Phase::predict_duration, "LTX-2: predict duration");
    const auto start = Clock::now();
    DurationReport report;
    report.head = duration.head.string();
    report.min_seconds = duration.min_seconds;
    report.max_seconds = duration.max_seconds;
    {
        DurationHead head(gpu, products, head_file);
        require(head.config().video_width == config.video.dim &&
                    head.config().audio_width == config.audio.dim,
                "the duration head takes streams " + std::to_string(head.config().video_width) +
                    " and " + std::to_string(head.config().audio_width) +
                    " wide, and the transformer's are " + std::to_string(config.video.dim) +
                    " and " + std::to_string(config.audio.dim));
        // Text to audio predicts from the audio stream alone, as its run attends to it alone.
        const DurationPrediction prediction =
            head.predict(request.generate_video
                             ? runtime::view(text.video, DType::f16, {text.rows, config.video.dim})
                             : TensorView{},
                         runtime::view(text.audio, DType::f16, {text.rows, config.audio.dim}));
        report.log_seconds = prediction.log_seconds;
        report.seconds = prediction.seconds;
    }
    const DurationFrames frames = duration_frames(report.seconds, request.frame_rate,
                                                  {duration.min_seconds, duration.max_seconds});
    report.frames = frames.frames;
    report.clamped = frames.clamped;
    report.outside = frames.outside;
    report.run_seconds = seconds_since(start);
    emit({.kind = Kind::ended,
          .phase = Phase::predict_duration,
          .name = "LTX-2: predict duration",
          .seconds = report.run_seconds,
          .count = report.frames,
          .duration = &report});
    return report;
}

}  // namespace kinomtl::ltx2
