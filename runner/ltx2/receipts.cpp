#include "runner/ltx2/receipts.hpp"

#include <cstddef>
#include <filesystem>
#include <initializer_list>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "config/fingerprints.hpp"
#include "config/ltx2/options.hpp"
#include "config/ltx2/refiner.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/sampling.hpp"
#include "kinomtl/version.hpp"

namespace kinomtl::runner::ltx2 {

namespace {

using text::Value;

text::Value integers(std::initializer_list<std::int64_t> values) {
    text::Value out = text::Value::make_array();
    for (const std::int64_t value : values) {
        out.items().push_back(text::Value::from_integer(value));
    }
    return out;
}

// A noise stream where the run left it.
text::Value noise_value(const kinomtl::ltx2::NoiseState& state) {
    text::Value out;
    out.set("backend", Value::from_string(state.backend));
    out.set("compatibility_profile", Value::from_string(state.profile));
    out.set("seed", text::Value::from_integer(state.seed));
    out.set("draws", text::Value::from_integer(state.draws));
    out.set("elements", text::Value::from_integer(state.elements));
    out.set("philox_blocks", text::Value::from_integer(state.philox_blocks));
    out.set("philox_block_width", text::Value::from_integer(4));
    return out;
}

// A stage's sparse attention as the receipt holds it: null for a dense stage.
text::Value sparse_attention_value(const kinomtl::ltx2::StageSparseAttention& stage) {
    if (!stage.active()) {
        return text::Value::make_null();
    }
    text::Value taus = text::Value::make_array();
    for (const std::optional<double>& tau : stage.taus) {
        taus.items().push_back(tau ? text::Value::from_real(*tau) : text::Value::make_null());
    }
    text::Value layers = text::Value::make_array();
    for (const std::int64_t layer : stage.dense_layers) {
        layers.items().push_back(text::Value::from_integer(layer));
    }
    text::Value value;
    value.set("method", text::Value::from_string("sol-attn"));
    value.set("token_order", text::Value::from_string("morton"));
    value.set("taus", std::move(taus));
    value.set("dense_layers", std::move(layers));
    value.set("refinement", text::Value::from_string(stage.refinement.name()));
    return value;
}

// An HDR run's block: what its EXRs hold, its working signal,
// the dtype it decodes in, and its recipe, LTX-2.5's native one or a conversion's.
text::Value hdr_block(const kinomtl::ltx2::GenerateRequest& request,
                      kinomtl::ltx2::ModelGeneration generation,
                      const kinomtl::ltx2::HdrConversion* conversion) {
    namespace ltx = kinomtl::ltx2;
    const bool ltx23 = generation == ltx::ModelGeneration::ltx23;
    const bool converts = request.hdr_reference.has_value();
    const Value transfer = Value::from_string(ltx23 ? "logc3" : "acescct");
    const auto path_or_null = [](const std::filesystem::path& path) {
        return path.empty() ? Value::make_null() : Value::from_string(path.string());
    };
    const auto real_or_null = [](const std::optional<double>& value) {
        return value ? Value::from_real(*value) : Value::make_null();
    };
    text::Value recipe;
    recipe.set("producer",
               Value::from_string(std::string(!converts ? std::string_view("ltx25-native")
                                              : ltx23   ? ltx::kLtx23HdrProducer
                                                        : ltx::kLtx25HdrProducer)));
    recipe.set("working_transfer", transfer);
    recipe.set("semantic_anchor", Value::from_string(converts ? "hdr-adapter" : "exr-condition"));
    recipe.set("adapter_path",
               conversion ? path_or_null(conversion->adapter_path) : Value::make_null());
    recipe.set("reference_downscale_factor",
               conversion ? Value::from_integer(conversion->reference_downscale_factor)
                          : Value::make_null());
    recipe.set("stage_1_strength",
               conversion ? Value::from_real(conversion->stage1_strength) : Value::make_null());
    recipe.set("stage_2_strength",
               conversion ? real_or_null(conversion->stage2_strength) : Value::make_null());
    recipe.set("scene_embedding",
               conversion ? path_or_null(conversion->scene_embedding) : Value::make_null());
    recipe.set("stages", Value::from_integer(request.stages));
    recipe.set("conditioning_fps_cap",
               conversion ? real_or_null(conversion->conditioning_fps_cap) : Value::make_null());
    text::Value hdr;
    hdr.set("authoring",
            Value::from_string(std::string(kinomtl::ltx2::hdr_authoring_name(*request.hdr))));
    hdr.set("working_transfer", transfer);
    hdr.set("working_primaries", Value::from_string(ltx23 ? "rec709" : "acescg"));
    hdr.set("decode_dtype", Value::from_string("float16"));
    hdr.set("recipe", std::move(recipe));
    return hdr;
}

// The video decoder, as the request chose it: its kind and, for the diffusion decoder, its noise,
// a fresh stream at the run's seed, and its sharpening; and from the run's report what it did,
// its tile plan and where its noise stream ended, null when it decoded no video.
text::Value video_decoder_block(const kinomtl::ltx2::GenerateRequest& request,
                                const kinomtl::ltx2::GenerateReport& report) {
    text::Value decoder;
    decoder.set("kind", Value::from_string(
                            std::string(kinomtl::ltx2::video_decoder_name(request.video_decoder))));
    if (request.video_decoder == kinomtl::ltx2::VideoDecoderKind::diffusion) {
        const bool mlx = request.noise_backend == NoiseBackend::mlx;
        decoder.set("noise_seed", text::Value::from_integer(request.seed));
        decoder.set("noise_backend", Value::from_string(mlx ? kMlxBackend : kTorchMpsBackend));
        decoder.set("noise_compatibility_profile",
                    Value::from_string(mlx ? kMlxProfile : kTorchMpsProfile));
        decoder.set("sharpen", Value::from_real(request.diffusion_decode.sharpen));
        decoder.set("sharpen_radius_pixels",
                    Value::from_real(request.diffusion_decode.sharpen_radius));
        text::Value plan = text::Value::make_null();
        text::Value noise_end = text::Value::make_null();
        if (report.diffusion_decode) {
            const auto& d = *report.diffusion_decode;
            plan = text::Value();
            plan.set("tile_frames", text::Value::from_integer(d.tile_frames));
            plan.set("overlap_frames", text::Value::from_integer(d.overlap_frames));
            plan.set("tile_pixels", text::Value::from_integer(d.tile_pixels));
            plan.set("overlap_pixels", text::Value::from_integer(d.overlap_pixels));
            plan.set("temporal_tiles",
                     text::Value::from_integer(static_cast<std::int64_t>(d.temporal_tiles)));
            plan.set("row_tiles",
                     text::Value::from_integer(static_cast<std::int64_t>(d.row_tiles)));
            plan.set("column_tiles",
                     text::Value::from_integer(static_cast<std::int64_t>(d.column_tiles)));
            noise_end = noise_value(d.noise);
        }
        decoder.set("tile_plan", std::move(plan));
        decoder.set("noise_end_state", std::move(noise_end));
    }
    return decoder;
}

// Each encoded reference's contribution to the stage's sequence and attention sizes.
text::Value reference_receipts(
    std::span<const kinomtl::ltx2::GenerateReport::ReferenceReceipt> references, bool sdr) {
    text::Value out = text::Value::make_array();
    for (const auto& r : references) {
        const double ratio =
            static_cast<double>(r.total_tokens) / static_cast<double>(r.base_tokens);
        const auto& [batch, channels, frames, height, width] = r.latent_shape;
        text::Value receipt;
        receipt.set("stage", Value::from_integer(r.stage));
        receipt.set("path", Value::from_string(r.path));
        receipt.set("strength", Value::from_real(r.strength));
        receipt.set("latent_shape", integers({batch, channels, frames, height, width}));
        receipt.set("base_tokens", Value::from_integer(r.base_tokens));
        receipt.set("reference_tokens", Value::from_integer(r.reference_tokens));
        receipt.set("total_tokens", Value::from_integer(r.total_tokens));
        receipt.set("sequence_length_ratio", Value::from_real(ratio));
        receipt.set("self_attention_pair_ratio", Value::from_real(ratio * ratio));
        if (sdr) {
            receipt.set("input_signal", Value::from_string("sdr"));
            receipt.set("filter", Value::from_string(
                                      std::string(kinomtl::ltx2::reference_filter_name(r.filter))));
            receipt.set("fit", Value::from_string(
                                   r.fit == kinomtl::ltx2::ReferenceFit::crop ? "crop" : "pad"));
            if (r.chunk) {
                receipt.set("chunk", Value::from_integer(*r.chunk));
            }
        }
        out.items().push_back(std::move(receipt));
    }
    return out;
}

text::Value image_receipts(const kinomtl::ltx2::GenerateReport& report,
                           const kinomtl::ltx2::GenerateRequest& request, const Value& effective) {
    Value out = Value::make_array();
    auto& records = out.items();
    const Value* configured = effective.find("images");
    records.reserve(request.images.size());
    for (std::size_t index = 0; index < request.images.size(); ++index) {
        const auto& image = request.images.at(index);
        const Value* position = configured != nullptr && index < configured->items().size()
                                    ? configured->items().at(index).find("frame_index")
                                    : nullptr;
        Value record;
        record.set("path", Value::from_string(image.path.string()));
        record.set("frame_index",
                   position != nullptr
                       ? *position
                       : Value::from_string(image.last ? "last" : std::to_string(image.frame)));
        record.set("each_chunk", Value::from_bool(image.each_chunk));
        record.set("stage1_strength", Value::from_real(image.stage1_strength));
        record.set("stage2_strength", Value::from_real(image.stage2_strength));
        Value biases = Value::make_array();
        for (const double bias : image.attention_bias) {
            biases.items().push_back(Value::from_real(bias));
        }
        record.set("attention_bias", std::move(biases));
        record.set("placements", Value::make_array());
        records.push_back(std::move(record));
    }
    for (const auto& image : report.images) {
        // The split reference-image engine input is still available to direct engine callers.
        // Runner requests use the unified records.
        if (image.record >= records.size()) {
            continue;
        }
        Value placement;
        placement.set("stage", Value::from_integer(image.stage));
        if (image.chunk) {
            placement.set("chunk", Value::from_integer(*image.chunk));
        }
        placement.set("local_frame", Value::from_integer(image.frame));
        placement.set("anchor", Value::from_bool(image.anchor));
        placement.set("strength", Value::from_real(image.strength));
        placement.set("attention_bias", Value::from_real(image.attention_bias));
        records.at(image.record).find("placements")->items().push_back(std::move(placement));
    }
    return out;
}

text::Value sigma_list(std::span<const float> sigmas) {
    text::Value out = text::Value::make_array();
    for (const float sigma : sigmas) {
        out.items().push_back(text::Value::from_real(static_cast<double>(sigma)));
    }
    return out;
}

}  // namespace

text::Value generation_receipt(const kinomtl::ltx2::GenerateReport& report,
                               const kinomtl::ltx2::GenerateRequest& request,
                               const text::Value& effective,
                               kinomtl::ltx2::ModelGeneration generation,
                               const kinomtl::ltx2::HdrConversion* conversion,
                               const config::ltx2::RestartPlan* source) {
    namespace ltx = kinomtl::ltx2;
    text::Value g;
    g.set("kinomtl_version", Value::from_string(version()));
    // KinoMTL's own: how frame 0 was marked, which its configuration block leaves out and its
    // restarts read back.
    g.set("first_frame_marker",
          Value::from_string(request.mark_first_frame ? "always" : "with-slots"));
    g.set("model_generation", Value::from_string(generation_name(generation)));
    if (!report.model_version.empty()) {
        g.set("model_version", Value::from_string(report.model_version));
    }
    g.set("seed", text::Value::from_integer(request.seed));
    if (request.hdr) {
        g.set("hdr", hdr_block(request, generation, conversion));
    }
    if (!report.references.empty()) {
        g.set("hdr_reference_conditioning", reference_receipts(report.references, false));
    }
    if (!report.reference_videos.empty()) {
        g.set("reference_video_conditioning", reference_receipts(report.reference_videos, true));
    }
    if (!request.images.empty() && !report.images.empty()) {
        g.set("image_conditioning", image_receipts(report, request, effective));
    }
    const bool mlx = request.noise_backend == NoiseBackend::mlx;
    g.set("noise_backend", Value::from_string(mlx ? kMlxBackend : kTorchMpsBackend));
    g.set("noise_compatibility_profile", Value::from_string(mlx ? kMlxProfile : kTorchMpsProfile));
    g.set("initial_noise_state",
          report.initial_noise ? noise_value(*report.initial_noise) : text::Value::make_null());
    // Text to audio decodes no video.
    g.set("video_decoder",
          request.generate_video ? video_decoder_block(request, report) : text::Value::make_null());
    text::Value samplers;
    for (int stage = 1; stage <= 2; ++stage) {
        text::Value record;
        const text::Value* requested = effective.find("stage" + std::to_string(stage) + "_sampler");
        record.set("requested", requested != nullptr ? *requested : Value::from_string("auto"));
        const std::string effective_sampler =
            stage == 1 ? report.stage1_sampler : report.stage2_sampler;
        record.set("effective", Value::from_string(effective_sampler));
        // An ancestral stage's seed is its plan's, whether it ran or a restart started after it;
        // where its stream stopped only when it ran.
        record.set("noise_seed",
                   effective_sampler == "ancestral"
                       ? text::Value::from_integer(static_cast<__int128>(request.seed) +
                                                   std::span(ltx::kAncestralSeedOffsets)[stage - 1])
                       : text::Value::make_null());
        const std::optional<kinomtl::ltx2::NoiseState>& noise =
            std::span(report.stage_noise)[stage - 1];
        record.set("noise_state", noise ? noise_value(*noise) : text::Value::make_null());
        samplers.set("stage_" + std::to_string(stage), std::move(record));
    }
    g.set("samplers", std::move(samplers));
    g.set("stage_1_sigmas", sigma_list(ltx::stage_sigmas(request, 1)));
    g.set("stage_2_sigmas", sigma_list(ltx::stage_sigmas(request, 2)));
    // Where each stage's schedule came from (config::ltx2::sigma_source), and both stages' source
    // when they share one, else "per-stage".
    const std::string first = config::ltx2::sigma_source(effective, 1);
    const std::string second = config::ltx2::sigma_source(effective, 2);
    g.set("stage_1_sigma_source", text::Value::from_string(first));
    g.set("stage_2_sigma_source", text::Value::from_string(second));
    g.set("sigma_source", text::Value::from_string(first == second ? first : "per-stage"));
    // The refiner's noise preset that set stage 2's schedule, and its level; null when none did.
    g.set("refiner_noise", config::ltx2::refiner_noise_record(effective));
    // The run's audio in stage 2 as it ran; null for a run without a stage 2.
    g.set("stage_2_audio", report.stage2_audio.empty()
                               ? text::Value::make_null()
                               : text::Value::from_string(report.stage2_audio));
    text::Value sparse;
    sparse.set("stage_1", sparse_attention_value(request.stage1_sparse_attention));
    sparse.set("stage_2", sparse_attention_value(request.stage2_sparse_attention));
    g.set("sparse_attention", std::move(sparse));
    text::Value keyframes = text::Value::make_array();
    for (const std::int64_t frame : report.keyframe_frames) {
        keyframes.items().push_back(text::Value::from_integer(frame));
    }
    g.set("generated_keyframe_indices", std::move(keyframes));
    // The run's layout: its stages, and the stage whose latents its video decodes, stage 1's in
    // one stage, in a draft and in a decode restart of stage 1's latents.
    const bool stage1_decoded =
        request.stages == 1 || request.stop_after_stage1 ||
        (request.restart == kinomtl::ltx2::GenerateRequest::Restart::decode &&
         request.restart_latent_stage == 1);
    g.set("stages", text::Value::from_integer(request.stages));
    g.set("decoded_latent_stage", Value::from_string(stage1_decoded ? "stage-1" : "stage-2"));
    // Stage 1's latents decode at stage 1's size, half the output size unless stage 1 is the only
    // stage. Text to audio has no video.
    const int scale = stage1_decoded && request.stages == 2 ? 2 : 1;
    g.set("video_shape",
          request.generate_video
              ? integers({1, 3, request.frames, request.height / scale, request.width / scale})
              : text::Value::make_null());
    g.set("audio_latent_length_policy", Value::from_string("coverage-ceil"));
    g.set("audio_latent_shape",
          request.generate_audio
              ? integers({1, ltx::kAudioChannels, report.audio_tokens, ltx::kAudioBins})
              : text::Value::make_null());
    g.set("audio_shape", report.audio_samples > 0
                             ? integers({1, report.audio_channels, report.audio_samples})
                             : text::Value::make_null());
    g.set("audio_sample_rate", report.audio_sample_rate > 0
                                   ? text::Value::from_integer(report.audio_sample_rate)
                                   : text::Value::make_null());
    std::map<std::filesystem::path, std::string> fingerprints;
    text::Value components;
    const auto component = [&](const char* kind, const std::filesystem::path& source) {
        const std::filesystem::path path =
            std::filesystem::absolute(source.empty() ? request.transformer : source);
        auto found = fingerprints.find(path);
        if (found == fingerprints.end()) {
            found = fingerprints.emplace(path, config::component_fingerprint(path)).first;
        }
        text::Value record;
        record.set("source_path", Value::from_string(path.string()));
        record.set("source_fingerprint", Value::from_string(found->second));
        components.set(kind, std::move(record));
    };
    component("transformer", request.transformer);
    component("connector", request.connectors);
    if (request.generate_video) {
        component("video_vae", request.video_vae);
    }
    if (!report.reference_videos.empty()) {
        component("reference_video", report.reference_videos.front().path);
        component("reference_video_encoder", request.video_vae);
    }
    if (!request.spatial_upscaler.empty()) {
        component("spatial_upscaler", request.spatial_upscaler);
    }
    if (request.prompt) {
        component("text_encoder", request.text_encoder);
        component("text_projection", generation == kinomtl::ltx2::ModelGeneration::ltx25
                                         ? request.text_encoder
                                         : request.connectors);
    }
    if (report.audio_samples > 0) {
        component("audio_vae", request.audio_vae);
        component("vocoder", request.audio_vae);
    }
    // A refiner's stage's: its transformer and, for its own prompt, its text encoder, connectors
    // and feature projection (LTX-2.3's, in its connectors checkpoint); its station otherwise.
    if (report.refiner && request.refiner) {
        const kinomtl::ltx2::RefinerStage& refiner = *request.refiner;
        component("refiner_transformer", refiner.transformer);
        if (report.refiner->text_source == "encoded") {
            component("refiner_text_encoder", refiner.text_encoder);
            component("refiner_connector", refiner.text_connectors);
            component("refiner_text_projection", refiner.text_connectors);
        } else if (report.refiner->text_source == "station") {
            component("refiner_text_conditioning", refiner.text_conditioning);
        }
    }
    g.set("components", std::move(components));
    // A restart records where it started, the saved run's model generation, and the stage that
    // produced the selected latents. A single-stage source writes its final latents at stage 1.
    if (request.restart != kinomtl::ltx2::GenerateRequest::Restart::none) {
        using Restart = kinomtl::ltx2::GenerateRequest::Restart;
        const std::string_view mode = request.restart == Restart::decode  ? "restart-decode"
                                      : request.restart == Restart::audio ? "restart-audio"
                                      : request.restart == Restart::video ? "restart-video"
                                                                          : "restart-stage-2";
        const bool source_stage1 =
            request.restart == Restart::stage2 || (source != nullptr && source->source_stages == 1);
        const int latent_stage = source_stage1 ? 1 : request.restart_latent_stage;
        g.set("execution_mode", Value::from_string(std::string(mode)));
        g.set("source_latent_stage", Value::from_string("stage-" + std::to_string(latent_stage)));
        g.set("source_model_generation", text::Value::string_or_null(request.source_generation));
    }
    return g;
}

}  // namespace kinomtl::runner::ltx2
