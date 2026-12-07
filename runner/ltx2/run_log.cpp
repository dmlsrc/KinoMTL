#include "runner/ltx2/run_log.hpp"

#include <algorithm>
#include <filesystem>
#include <set>
#include <system_error>
#include <utility>

#include "config/fingerprints.hpp"
#include "config/ltx2/adapter_report.hpp"
#include "config/ltx2/report.hpp"
#include "kinomtl/ltx2/coherence.hpp"
#include "runner/ltx2/receipts.hpp"

namespace kinomtl::runner::ltx2 {

namespace {

using text::Value;

text::Value named_paths(const Named& entries) {
    text::Value out;
    for (const auto& [name, path] : entries) {
        out.set(name, text::Value::from_string(path.string()));
    }
    return out;
}

text::Value named_texts(const std::map<std::string, std::string>& entries) {
    text::Value out;
    for (const auto& [name, value] : entries) {
        out.set(name, Value::from_string(value));
    }
    return out;
}

// The partial directories beside `destination`, DESTINATION.partial-HEX, that hold at least one
// file: an unfinished PNG sequence keeps its whole frames there (media/png_sequence.hpp).
std::set<std::filesystem::path> partial_directories(const std::filesystem::path& destination) {
    std::set<std::filesystem::path> found;
    const std::filesystem::path parent =
        destination.has_parent_path() ? destination.parent_path() : ".";
    const std::string prefix = destination.filename().string() + ".partial-";
    std::error_code error;
    for (const auto& entry : std::filesystem::directory_iterator(parent, error)) {
        std::error_code ignored;
        if (entry.path().filename().string().starts_with(prefix) && entry.is_directory(ignored) &&
            !std::filesystem::is_empty(entry.path(), ignored)) {
            found.insert(entry.path());
        }
    }
    return found;
}

// Whether the planned output `name` is a directory of frames with a manifest: the PNGs, or an HDR
// run's EXR or HEIC frames.
bool frame_directory(std::string_view name) {
    return name == "vae_frames" || name == "exr_frames" || name == "heic_frames";
}

}  // namespace

text::Value report_value(const kinomtl::ltx2::GenerateReport& report,
                         const kinomtl::ltx2::GenerateRequest& request) {
    text::Value r;
    r.set("generation", Value::from_string(report.generation));
    r.set("stage1_sampler", Value::from_string(report.stage1_sampler));
    r.set("stage2_sampler", Value::from_string(report.stage2_sampler));
    r.set("rank26", Value::from_string(kinomtl::ltx2::Rank26Products{report.rank26_feed_forward,
                                                                     report.rank26_projections}
                                           .name()));
    r.set("stream_transformer", text::Value::from_bool(report.stream_transformer));
    r.set("stage1_video_tokens", text::Value::from_integer(report.stage1_video_tokens));
    r.set("stage2_video_tokens", text::Value::from_integer(report.stage2_video_tokens));
    r.set("audio_tokens", text::Value::from_integer(report.audio_tokens));
    r.set("context_rows", text::Value::from_integer(report.context_rows));
    if (report.prompt) {
        r.set("prompt", config::ltx2::prompt_report(*report.prompt));
    }
    r.set("text_seconds", text::Value::from_real(report.text_seconds));
    if (!request.images.empty()) {
        r.set("images_seconds", text::Value::from_real(report.images_seconds));
    }
    if (!report.reference_videos.empty()) {
        r.set("reference_seconds", text::Value::from_real(report.reference_seconds));
    }
    r.set("bind_seconds", text::Value::from_real(report.bind_seconds));
    r.set("weight_bytes", text::Value::from_integer(report.weight_bytes));
    r.set("activation_bytes", text::Value::from_integer(report.activation_bytes));
    r.set("block_read_seconds", text::Value::from_real(report.block_read_seconds));
    r.set("block_wait_seconds", text::Value::from_real(report.block_wait_seconds));
    r.set("block_bind_seconds", text::Value::from_real(report.block_bind_seconds));
    r.set("adapter_prepare_seconds", text::Value::from_real(report.adapter_prepare_seconds));
    r.set("adapter_encode_seconds", text::Value::from_real(report.adapter_encode_seconds));
    for (const auto& [key, steps] : {std::pair{"stage1_steps", &report.stage1_steps},
                                     {"stage2_steps", &report.stage2_steps}}) {
        text::Value list = text::Value::make_array();
        for (const kinomtl::ltx2::StepTiming& step : *steps) {
            text::Value record;
            record.set("wall_seconds", text::Value::from_real(step.wall_seconds));
            record.set("gpu_seconds", text::Value::from_real(step.gpu_seconds));
            record.set("adapter_gpu_seconds", text::Value::from_real(step.adapter_gpu_seconds));
            record.set("bind_host_seconds", text::Value::from_real(step.bind_host_seconds));
            record.set("bind_overlap_lower_bound_seconds",
                       text::Value::from_real(step.bind_overlap_lower_bound_seconds));
            // Temporal coherence: the step's chunk and attempt, its tau, its gains' spread and each
            // block's CFI and gain.
            if (step.coherence) {
                const kinomtl::ltx2::CoherenceGains& c = *step.coherence;
                const kinomtl::ltx2::GainSpread spread = kinomtl::ltx2::gain_spread(c.gains);
                text::Value coherence;
                coherence.set("chunk", text::Value::from_integer(step.chunk));
                coherence.set("attempt", text::Value::from_integer(step.attempt));
                coherence.set("tau", text::Value::from_real(c.tau));
                coherence.set("gain_min", text::Value::from_real(spread.least));
                coherence.set("gain_median", text::Value::from_real(spread.median));
                coherence.set("gain_max", text::Value::from_real(spread.largest));
                text::Value cfi = text::Value::make_array();
                text::Value gains = text::Value::make_array();
                for (std::size_t block = 0; block < c.gains.size(); ++block) {
                    cfi.items().push_back(text::Value::from_real(c.cfi[block]));
                    gains.items().push_back(text::Value::from_real(c.gains[block]));
                }
                coherence.set("cfi", std::move(cfi));
                coherence.set("gains", std::move(gains));
                record.set("coherence", std::move(coherence));
            }
            list.items().push_back(std::move(record));
        }
        r.set(key, std::move(list));
    }
    // Each window on the clip, its audio, prompt, compatible scalar bias, and stage timings.
    if (!report.chunks.empty()) {
        std::vector<std::optional<double>> chunk_biases;
        chunk_biases.reserve(report.chunks.size());
        for (const auto& chunk : report.chunks) {
            chunk_biases.emplace_back(chunk.reference_attention_bias);
        }
        for (const auto& image : report.images) {
            if (image.chunk && image.attention_bias != 0.0) {
                auto& bias = chunk_biases.at(*image.chunk);
                if (bias && *bias != image.attention_bias) {
                    if (*bias == 0.0) {
                        bias = image.attention_bias;
                    } else {
                        bias.reset();
                    }
                }
            }
        }
        Value list = Value::make_array({});
        for (std::size_t index = 0; index < report.chunks.size(); ++index) {
            const auto& chunk = report.chunks.at(index);
            Value record;
            record.set("frames", Value::from_integer(chunk.frames));
            record.set("start", Value::from_integer(chunk.start));
            record.set("carried_in", Value::from_integer(chunk.carried_in));
            record.set("blend_out", Value::from_integer(chunk.blend_out));
            record.set("audio_frames", Value::from_integer(chunk.audio_frames));
            record.set("audio_carried_in", Value::from_integer(chunk.audio_carried_in));
            record.set("prompt", Value::from_integer(static_cast<std::int64_t>(chunk.prompt)));
            if (const auto& bias = chunk_biases.at(index)) {
                record.set("reference_attention_bias", Value::from_real(*bias));
            }
            record.set("stage1_seconds", Value::from_real(chunk.stage1_seconds));
            record.set("stage2_seconds", Value::from_real(chunk.stage2_seconds));
            if (!chunk.exposure_shift.empty()) {
                Value shifts = Value::make_array({});
                for (const double shift : chunk.exposure_shift) {
                    shifts.items().push_back(Value::from_real(shift));
                }
                record.set("exposure_shift", std::move(shifts));
            }
            list.items().push_back(std::move(record));
        }
        r.set("chunks", std::move(list));
    }
    // A chunked run's stage-2 exposure as it ran or, for a draft or a decode, as the run resolved
    // it, which a restart replays.
    if (!report.stage2_start.empty()) {
        r.set("stage2_start", Value::from_string(report.stage2_start));
    }
    if (!report.chunk_exposure.empty()) {
        r.set("chunk_exposure", Value::from_string(report.chunk_exposure));
    }
    r.set("stage1_seconds", text::Value::from_real(report.stage1_seconds));
    r.set("upscale_seconds", text::Value::from_real(report.upscale_seconds));
    r.set("stage2_seconds", text::Value::from_real(report.stage2_seconds));
    // The run's audio in stage 2 as it ran, for a run with a stage 2.
    if (!report.stage2_audio.empty()) {
        r.set("stage2_audio", Value::from_string(report.stage2_audio));
    }
    r.set("audio_seconds", text::Value::from_real(report.audio_seconds));
    r.set("video_seconds", text::Value::from_real(report.video_seconds));
    r.set("decode_tiles", text::Value::from_integer(report.decode_tiles));
    r.set("audio_samples", text::Value::from_integer(report.audio_samples));
    r.set("onset_zeroed_samples", text::Value::from_integer(report.onset.zeroed));
    // A refiner's stage: what ran it and what it measured; its steps and time are stage 2's.
    if (report.refiner) {
        const kinomtl::ltx2::RefinerReport& f = *report.refiner;
        text::Value refiner;
        refiner.set("transformer", Value::from_string(f.transformer));
        refiner.set("generation", Value::from_string(f.generation));
        refiner.set("text_source", Value::from_string(f.text_source));
        if (f.prompt) {
            refiner.set("prompt", config::ltx2::prompt_report(*f.prompt));
        }
        refiner.set("text_seconds", text::Value::from_real(f.text_seconds));
        refiner.set("context_rows", text::Value::from_integer(f.context_rows));
        refiner.set("audio", Value::from_string(f.audio));
        refiner.set("bind_seconds", text::Value::from_real(f.bind_seconds));
        refiner.set("weight_bytes", text::Value::from_integer(f.weight_bytes));
        r.set("refiner", std::move(refiner));
    }
    // Stage 2's restyle of its upscaled latent, when it ran or read the gauge: its factor, given
    // or picked, its other parts, its statistics, the gauge's readings and the guard's verdict.
    if (report.adain) {
        const kinomtl::ltx2::AdainReport& a = *report.adain;
        const auto optional = [](const std::optional<double>& value) {
            return value ? text::Value::from_real(*value) : text::Value::make_null();
        };
        text::Value adain;
        adain.set("factor", text::Value::from_real(a.factor));
        adain.set("automatic", text::Value::from_bool(a.automatic));
        adain.set("target", optional(a.target));
        adain.set("limit",
                  a.limit.empty() ? text::Value::make_null() : text::Value::from_string(a.limit));
        adain.set("spread",
                  a.spread ? text::Value::from_real(*a.spread) : text::Value::from_string("match"));
        adain.set("region", text::Value::from_real(a.region));
        adain.set("region_window", text::Value::from_integer(a.region_window));
        adain.set("seconds", text::Value::from_real(a.seconds));
        adain.set("largest_mean_shift", text::Value::from_real(a.largest_mean_shift));
        adain.set("largest_mean_shift_channel",
                  text::Value::from_integer(a.largest_mean_shift_channel));
        adain.set("mean_mean_shift", text::Value::from_real(a.mean_mean_shift));
        adain.set("smallest_scale", optional(a.smallest_scale));
        adain.set("largest_scale", optional(a.largest_scale));
        if (a.gauge) {
            text::Value gauge;
            gauge.set("upscaled", text::Value::from_real(a.gauge->upscaled));
            gauge.set("stage1", text::Value::from_real(a.gauge->stage1));
            gauge.set("start", text::Value::from_real(a.gauge->start));
            gauge.set("predicted", text::Value::from_real(a.gauge->predicted));
            gauge.set("final", optional(a.gauge->final));
            adain.set("gauge", std::move(gauge));
        }
        text::Value guard;
        guard.set("outcome", text::Value::from_string(a.guard));
        guard.set("warning_level", optional(a.warning_level));
        if (a.first) {
            text::Value first;
            first.set("factor", text::Value::from_real(a.first->factor));
            first.set("start", text::Value::from_real(a.first->start));
            first.set("final", text::Value::from_real(a.first->final));
            guard.set("first", std::move(first));
        }
        adain.set("guard", std::move(guard));
        // Anchored's options as the run resolved them, its decision and its map's numbers.
        if (a.anchored) {
            const kinomtl::ltx2::AdainReport::Anchored& n = *a.anchored;
            text::Value anchored;
            anchored.set("detail", text::Value::from_real(n.detail));
            anchored.set("background", n.background == "factor"
                                           ? text::Value::from_real(n.background_factor)
                                           : text::Value::from_string(n.background));
            anchored.set("background_factor", text::Value::from_real(n.background_factor));
            anchored.set("fallback", text::Value::from_string(n.fallback));
            anchored.set("decision", text::Value::from_string(n.decision));
            anchored.set("fallback_reason", n.fallback_reason.empty()
                                                ? text::Value::make_null()
                                                : text::Value::from_string(n.fallback_reason));
            anchored.set("auto_factor", text::Value::from_real(n.auto_factor));
            anchored.set("auto_limit", n.auto_limit.empty()
                                           ? text::Value::make_null()
                                           : text::Value::from_string(n.auto_limit));
            anchored.set("texture_factor", optional(n.texture_factor));
            anchored.set("gate_mean", optional(n.gate_mean));
            anchored.set("gate_share", optional(n.gate_share));
            anchored.set("gate_full_share", optional(n.gate_full_share));
            anchored.set("anchored_start", optional(n.anchored_start));
            anchored.set("forecast", optional(n.forecast));
            anchored.set("mean_factor", text::Value::from_real(n.mean_factor));
            anchored.set("map_gpu_seconds", text::Value::from_real(n.map_gpu_seconds));
            adain.set("anchored", std::move(anchored));
        }
        r.set("adain", std::move(adain));
    }
    r.set("total_seconds", text::Value::from_real(report.total_seconds));
    r.set("peak_footprint_bytes", text::Value::from_integer(report.peak_footprint));
    return r;
}

text::Value started_values(std::span<const std::string_view> arguments, text::Value configuration,
                           text::Value effective, const Named& planned,
                           const std::optional<text::Value>& restart) {
    text::Value start;
    start.set("model", Value::from_string("ltx2"));
    text::Value argv = text::Value::make_array({Value::from_string("kinomtl")});
    for (const std::string_view argument : arguments) {
        argv.items().push_back(Value::from_string(argument));
    }
    start.set("argv", std::move(argv));
    start.set("configuration", std::move(configuration));
    start.set("effective_config", std::move(effective));
    start.set("planned_outputs", named_paths(planned));
    if (restart) {
        start.set("restart", *restart);
    }
    return start;
}

RunLog::RunLog(cli::ProgressLog& console, const config::RunTimings& timings,
               const kinomtl::ltx2::GenerateRequest& request, const config::OutputBundle& bundle,
               const Named& planned, std::vector<config::SidecarFailure>& errors)
    : console_(console),
      timings_(timings),
      request_(request),
      bundle_(bundle),
      planned_(planned),
      errors_(errors) {
    for (const auto& [name, path] : planned_) {
        if (frame_directory(name)) {
            for (const std::filesystem::path& partial : partial_directories(path)) {
                earlier_partials_.insert(partial);
            }
        }
    }
}

void RunLog::start(text::Value start, Leftovers* leftovers) {
    try {
        record_.emplace(bundle_.run_log, leftovers, std::move(start), timings_, errors_);
    } catch (const std::exception& error) {
        errors_.push_back({"run_log", bundle_.run_log, config::failure_text(error)});
        console_.warning("Could not initialize run log " + bundle_.run_log.string() + ": " +
                         error.what());
    }
    stage_aborted();
}

void RunLog::fingerprint_stations() {
    for (const auto& [name, path] : stations_of(request_)) {
        if (!file_at(path)) {
            continue;
        }
        if (!fingerprints_.contains(name) && !fingerprint_errors_.contains(name)) {
            try {
                fingerprints_[name] = config::file_sha256(path);
            } catch (const std::exception& error) {
                fingerprint_errors_[name] = config::failure_text(error);
            }
        }
    }
}

bool RunLog::failed_sidecar(std::string_view artifact) const {
    return std::any_of(errors_.begin(), errors_.end(),
                       [&](const config::SidecarFailure& f) { return f.artifact == artifact; });
}

Named RunLog::written_outputs() const {
    Named out;
    for (const auto& [name, path] : planned_) {
        const auto file = frame_directory(name) ? path / "manifest.json" : path;
        std::error_code error;
        const bool present =
            name == "intermediates" ? std::filesystem::is_directory(path, error) : file_at(file);
        if (!failed_sidecar(name) && present) {
            out.emplace_back(name, path);
        }
    }
    return out;
}

Named RunLog::incomplete_outputs() const {
    Named out;
    for (const auto& [name, path] : planned_) {
        if (!frame_directory(name) || file_at(path / "manifest.json")) {
            continue;
        }
        for (const std::filesystem::path& partial : partial_directories(path)) {
            if (!earlier_partials_.contains(partial)) {
                out.emplace_back(name, partial);
            }
        }
    }
    return out;
}

text::Value RunLog::fields(const Named& outputs, const std::string* error) {
    fingerprint_stations();
    text::Value out;
    out.set("outputs", named_paths(outputs));
    if (const Named incomplete = incomplete_outputs(); !incomplete.empty()) {
        out.set("incomplete_outputs", named_paths(incomplete));
    }
    out.set("output_fingerprints", named_texts(fingerprints_));
    out.set("output_fingerprint_errors", named_texts(fingerprint_errors_));
    if (!adapters_.items().empty()) {
        out.set("adapters", adapters_);
    }
    if (error != nullptr) {
        out.set("error", Value::from_string(*error));
    }
    return out;
}

void RunLog::record_adapter(const kinomtl::ltx2::AdapterReceipt& receipt) {
    adapters_.items().push_back(config::ltx2::adapter_report(receipt));
    stage_aborted();
}

void RunLog::stage_aborted() {
    if (!record_) {
        return;
    }
    static const std::string interrupted = "Interrupted: a signal ended the run";
    try {
        record_->stage_aborted(fields(written_outputs(), &interrupted));
    } catch (const std::exception& error) {
        if (!abort_warned_) {
            console_.warning("Could not stage the run log's aborted record: " +
                             std::string(error.what()));
            abort_warned_ = true;
        }
    }
}

void RunLog::finish(std::string_view status, const text::Value& values) {
    try {
        record_->finish(status, values);
    } catch (const std::exception& error) {
        errors_.push_back({"run_log", bundle_.run_log, config::failure_text(error)});
        console_.warning("Could not finalize run log " + bundle_.run_log.string() + ": " +
                         error.what());
    }
}

void RunLog::failed(const std::exception& failure) {
    if (record_) {
        const std::string error = config::failure_text(failure);
        finish("failed", fields(written_outputs(), &error));
    }
}

Named RunLog::completed(const kinomtl::ltx2::GenerateReport& report, const text::Value& effective,
                        kinomtl::ltx2::ModelGeneration generation,
                        const kinomtl::ltx2::HdrConversion* conversion,
                        const config::ltx2::RestartPlan* source) {
    const Named outputs = written_outputs();
    if (record_) {
        text::Value values = fields(outputs);
        values.set("report", report_value(report, request_));
        // The receipt reads the run's sources again to fingerprint them. One it cannot read
        // leaves the receipt out, with a warning and a sidecar error: the run itself finished.
        try {
            values.set("generation", generation_receipt(report, request_, effective, generation,
                                                        conversion, source));
        } catch (const std::exception& error) {
            errors_.push_back({"generation_receipt", bundle_.run_log, config::failure_text(error)});
            console_.warning("Could not record the generation receipt in " +
                             bundle_.run_log.string() + ": " + error.what());
        }
        finish("completed", values);
    }
    return outputs;
}

}  // namespace kinomtl::runner::ltx2
