// A reserved, empty output bundle produces a log of this run alone. Started and failed records
// retain its planned and written outputs without carrying a prior run's sidecar inventory. A
// failed run lists, as an incomplete output, the partial PNG sequence it kept with its frames,
// but not one an earlier run left beside it.
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "cli/progress.hpp"
#include "config/ltx2/options.hpp"
#include "config/ltx2/stage_adapters.hpp"
#include "config/output_paths.hpp"
#include "config/run_record.hpp"
#include "kinomtl/ltx2/generate.hpp"
#include "kinomtl/ltx2/hdr_recipe.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/ltx2/report.hpp"
#include "kinomtl/sampling.hpp"
#include "kinomtl/text/json.hpp"
#include "runner/ltx2/plan.hpp"
#include "runner/ltx2/receipts.hpp"
#include "runner/ltx2/run_log.hpp"
#include "tests/support/files.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

using test::read_json;

std::vector<double> strengths(const text::JsonValue& record, std::string_view key) {
    std::vector<double> out;
    if (const auto* steps = record.find(key); steps && steps->is(text::JsonValue::Kind::array)) {
        for (const auto& step : steps->array()) {
            out.push_back(step.real());
        }
    }
    return out;
}

void check_failed_run(const std::filesystem::path& directory) {
    const config::ReservedOutput output =
        config::reserve_output({.output = directory / "clip.mp4"}, 0, nullptr);
    const config::OutputBundle& bundle = output.bundle;
    ltx2::GenerateRequest request;
    request.video = bundle.video;
    request.text_conditioning_output = bundle.text_conditioning;
    request.wav = bundle.audio_waveform;
    const runner::ltx2::Named planned =
        runner::ltx2::planned_outputs(request, bundle, {.run_log = true});
    cli::ProgressLog console(stderr);
    config::RunTimings timings;
    std::vector<config::SidecarFailure> errors;
    runner::ltx2::RunLog log(console, timings, request, bundle, planned, errors);
    const auto removed = directory / "removed-after-load.safetensors";
    config::ltx2::GenerateOptions options;
    options.stage1_sigmas = {1, 0.975, 0.909375, 0.725, 0};
    options.adapters.push_back({.path = removed,
                                .stage2_strength = 0.0,
                                .stage1_sigma_window = ltx2::parse_sigma_window(
                                    "0.975:0.909375", ltx2::BandValue::strength)});
    options.origins.push_back({.index = 0, .source = "draft_adapter", .keyword = "sol25"});
    const auto explicit_refine = directory / "refiner.safetensors";
    options.adapters.push_back(
        {.path = explicit_refine, .stage1_strength = 0.0, .stage2_steps = {1, 0.5, 0}});
    text::Value start = runner::ltx2::started_values({}, {}, {}, planned, {});
    start.set("adapter_sources", config::ltx2::adapter_sources(options));
    log.start(std::move(start), nullptr);
    const text::JsonValue started = read_json(bundle.run_log);
    KINOMTL_EXPECT(started.find("status")->string() == "started" &&
                       started.find("planned_outputs")->find("text_conditioning")->string() ==
                           bundle.text_conditioning.string() &&
                       started.find("preexisting_sidecars") == nullptr,
                   "a new run records its plan without a prior sidecar inventory");

    // A saved text station survives a later failure; the video was never written.
    std::ofstream(bundle.text_conditioning) << "saved station bytes";
    std::ofstream(bundle.audio_waveform) << "saved waveform bytes";
    ltx2::AdapterReceipt adapter;
    adapter.stage = 1;
    adapter.path = removed;
    adapter.step_strengths = {0, 1, 1, 0};
    adapter.file_size = 124;
    adapter.modified_ns = 123456;
    adapter.selected_targets = 3;
    adapter.effective = true;
    adapter.warnings = {"limited structural coverage"};
    // A downloaded configuration's keys are its own, even one spelled as the log's byte tag.
    adapter.configuration_source = "adapter_config.json";
    adapter.configuration_json = R"({"$bytes":"not hex","peft_type":"LORA"})";
    log.record_adapter(adapter);
    log.failed(std::runtime_error("generation stopped"));
    const text::JsonValue failed = read_json(bundle.run_log);
    const text::JsonValue* outputs = failed.find("outputs");
    const auto* adapters = failed.find("adapters");
    const auto* sources = failed.find("adapter_sources");
    KINOMTL_EXPECT(sources != nullptr && sources->array().size() == 2,
                   "failure keeps the selection record for both stages");
    const auto& draft = sources->array()[0];
    const auto& refine = sources->array()[1];
    KINOMTL_EXPECT(
        draft.find("path")->string() == removed.string() &&
            draft.find("from")->string() == "draft_adapter" &&
            draft.find("stage1_sigma_window")->string() == "0.975:0.909375" &&
            strengths(draft, "stage1_step_strengths") == adapter.step_strengths &&
            strengths(draft, "stage2_step_strengths") == (std::vector<double>{0, 0, 0}) &&
            refine.find("path")->string() == explicit_refine.string() &&
            refine.find("from")->string() == "adapters" &&
            refine.find("keyword")->is(text::JsonValue::Kind::null) &&
            strengths(refine, "stage2_steps") == (std::vector<double>{1, 0.5, 0}) &&
            strengths(refine, "stage2_step_strengths") == (std::vector<double>{1, 0.5, 0}),
        "the run log pairs the authored timing with evaluated vectors and selected files, "
        "including an explicit path and a stage where the draft's adapter is off");
    KINOMTL_EXPECT(
        adapters != nullptr && adapters->array().size() == 1 &&
            adapters->array()[0].find("selected_targets")->integer() == 3 &&
            strengths(adapters->array()[0], "step_strengths") == adapter.step_strengths &&
            adapters->array()[0].find("source_fingerprint")->string().starts_with("source:") &&
            adapters->array()[0].find("source")->find("configuration")->string() ==
                adapter.configuration_json &&
            adapters->array()[0].find("warnings")->array().size() == 1,
        "failure keeps the admitted adapter receipt, its configuration as text, without "
        "reopening its source");
    KINOMTL_EXPECT(
        failed.find("status")->string() == "failed" &&
            outputs->find("text_conditioning")->string() == bundle.text_conditioning.string() &&
            outputs->find("run_log")->string() == bundle.run_log.string() &&
            outputs->find("video") == nullptr && outputs->find("audio_waveform") != nullptr &&
            outputs->find("audio_waveform")->string() == bundle.audio_waveform.string() &&
            failed.find("output_fingerprints")->find("text_conditioning") != nullptr &&
            failed.find("preexisting_sidecars") == nullptr &&
            failed.find("stale_sidecars") == nullptr && errors.empty(),
        "a failed run records only its completed outputs and their fingerprints");
    KINOMTL_EXPECT(started.find("memory") != nullptr && failed.find("memory") != nullptr &&
                       failed.find("diagnostics") == nullptr && failed.find("warnings") == nullptr,
                   "memory is available in every record without empty diagnostic placeholders");
}

void check_incomplete_frames(const std::filesystem::path& directory) {
    const config::ReservedOutput output =
        config::reserve_output({.output = directory / "frames.mp4"}, 0, nullptr);
    const config::OutputBundle& bundle = output.bundle;
    ltx2::GenerateRequest request;
    request.video = bundle.video;
    request.vae_frames = bundle.vae_frames;
    const runner::ltx2::Named planned =
        runner::ltx2::planned_outputs(request, bundle, {.run_log = true});
    // An earlier run's partial, killed with a frame in it, is there before this run starts.
    const std::filesystem::path earlier =
        directory / (bundle.vae_frames.filename().string() + ".partial-00000000000000aa");
    std::filesystem::create_directory(earlier);
    std::ofstream(earlier / "frame_000000.png") << "an earlier frame";
    cli::ProgressLog console(stderr);
    config::RunTimings timings;
    std::vector<config::SidecarFailure> errors;
    runner::ltx2::RunLog log(console, timings, request, bundle, planned, errors);
    log.start(runner::ltx2::started_values({}, {}, {}, planned, {}), nullptr);
    // This run's partial: one empty, and one with a whole frame, as a sequence keeps it.
    const std::filesystem::path empty =
        directory / (bundle.vae_frames.filename().string() + ".partial-00000000000000bb");
    const std::filesystem::path kept =
        directory / (bundle.vae_frames.filename().string() + ".partial-00000000000000cc");
    std::filesystem::create_directory(empty);
    std::filesystem::create_directory(kept);
    std::ofstream(kept / "frame_000000.png") << "a frame";
    log.failed(std::runtime_error("decoding stopped"));
    const text::JsonValue failed = read_json(bundle.run_log);
    const text::JsonValue* incomplete = failed.find("incomplete_outputs");
    KINOMTL_EXPECT(incomplete != nullptr && incomplete->find("vae_frames") != nullptr &&
                       incomplete->find("vae_frames")->string() == kept.string() &&
                       failed.find("outputs")->find("vae_frames") == nullptr,
                   "the failed record lists this run's kept PNG partial as incomplete, and "
                   "neither the empty one nor an earlier run's");
}

void check_completed_run(const std::filesystem::path& directory) {
    const config::ReservedOutput output =
        config::reserve_output({.output = directory / "finished.mp4"}, 0, nullptr);
    const config::OutputBundle& bundle = output.bundle;
    ltx2::GenerateRequest request;
    request.video = bundle.video;
    request.transformer = directory / "checkpoint.bin";
    request.seed = std::numeric_limits<std::uint64_t>::max();
    request.frames = 9;
    request.width = 128;
    request.height = 64;
    std::ofstream(request.transformer) << "checkpoint fixture";
    text::Value effective;
    effective.set("stage1_sampler", text::Value::from_string("ancestral"));
    effective.set("stage2_sampler", text::Value::from_string("deterministic"));
    ltx2::GenerateReport report;
    report.generation = "LTX-2.3";
    report.stage1_sampler = "ancestral";
    report.stage2_sampler = "deterministic";
    report.stage1_steps = {{0.125, 0.0625}};
    report.prompt.emplace();
    report.prompt->tokens = 7;
    report.prompt->tokenize_seconds = 0.125;

    // A prompt's weighted phrases in its record, each with its rows; none without.
    KINOMTL_EXPECT(
        runner::ltx2::report_value(report, request).find("prompt")->find("weights") == nullptr,
        "a prompt without weights records none");
    {
        ltx2::GenerateReport weighted = report;
        weighted.prompt->weights = {
            {"small yellow bird", 3.0, ltx2::WeightedStreams::video, 48, 51}};
        const text::Value value = runner::ltx2::report_value(weighted, request);
        const text::Value& weights = *value.find("prompt")->find("weights");
        KINOMTL_EXPECT(weights.items().size() == 1 &&
                           weights.items()[0].find("phrase")->as_string() == "small yellow bird" &&
                           weights.items()[0].find("streams")->as_string() == "video" &&
                           weights.items()[0].find("weight")->as_real() == 3.0 &&
                           weights.items()[0].find("first_row")->as_integer() == 48 &&
                           weights.items()[0].find("end_row")->as_integer() == 51,
                       "a weighted phrase recorded with its weight, streams and rows");
    }

    // A step's temporal coherence in its record: its tau, its gains' spread and each block's CFI
    // and gain; none for a step without.
    {
        ltx2::GenerateReport coherent = report;
        coherent.stage1_steps.push_back({.wall_seconds = 0.25, .chunk = 1, .attempt = 1});
        coherent.stage1_steps.back().coherence =
            ltx2::CoherenceGains{.tau = 4.0, .cfi = {0.05, 0.125}, .gains = {1.0, 1.625}};
        const text::Value value = runner::ltx2::report_value(coherent, request);
        const auto& steps = value.find("stage1_steps")->items();
        const text::Value* c = steps[1].find("coherence");
        KINOMTL_EXPECT(
            steps[0].find("coherence") == nullptr && c != nullptr &&
                c->find("chunk")->as_integer() == 1 && c->find("attempt")->as_integer() == 1 &&
                steps[1].find("chunk") == nullptr && c->find("tau")->as_real() == 4.0 &&
                c->find("gain_min")->as_real() == 1.0 &&
                c->find("gain_median")->as_real() == 1.3125 &&
                c->find("gain_max")->as_real() == 1.625 && c->find("cfi")->items().size() == 2 &&
                c->find("cfi")->items()[1].as_real() == 0.125 &&
                c->find("gains")->items()[1].as_real() == 1.625,
            "a step's coherence recorded with its chunk and attempt, tau, spread and blocks; "
            "none without");
    }

    // Stage 2's restyle in the report's record when it ran, with its factor and statistics.
    KINOMTL_EXPECT(runner::ltx2::report_value(report, request).find("adain") == nullptr,
                   "no restyle, no adain record");
    {
        ltx2::GenerateReport restyled = report;
        restyled.adain = ltx2::AdainReport{.factor = 0.5,
                                           .seconds = 0.25,
                                           .largest_mean_shift = 0.125,
                                           .largest_mean_shift_channel = 7,
                                           .smallest_scale = 0.75,
                                           .largest_scale = 1.5};
        const text::Value value = runner::ltx2::report_value(restyled, request);
        const text::Value* adain = value.find("adain");
        ltx2::GenerateReport read = report;
        read.adain = ltx2::AdainReport{.largest_mean_shift = 0.125};
        const text::Value read_value = runner::ltx2::report_value(read, request);
        const text::Value* read_adain = read_value.find("adain");
        KINOMTL_EXPECT(read_adain->find("smallest_scale")->is(text::Value::Kind::null) &&
                           read_adain->find("largest_scale")->is(text::Value::Kind::null) &&
                           read_adain->find("largest_mean_shift")->as_real() == 0.125,
                       "a reading that restyles nothing records its mean shifts and no scales");
        KINOMTL_EXPECT(adain != nullptr && adain->find("factor")->as_real() == 0.5 &&
                           adain->find("largest_mean_shift_channel")->as_integer() == 7 &&
                           adain->find("largest_scale")->as_real() == 1.5 &&
                           !adain->find("automatic")->as_bool() &&
                           adain->find("target")->is(text::Value::Kind::null) &&
                           adain->find("spread")->as_string() == "match" &&
                           adain->find("gauge") == nullptr && value.find("refiner") == nullptr,
                       "a restyle recorded with its factor and statistics, with no refiner");
        // Auto's pick, its parts, the gauge's readings and a guard's retry.
        restyled.adain->automatic = true;
        restyled.adain->target = 0.6;
        restyled.adain->limit = "floor";
        restyled.adain->spread = 1.5;
        restyled.adain->region = 2.0;
        restyled.adain->region_window = 5;
        restyled.adain->gauge = ltx2::AdainReport::Gauge{
            .upscaled = -0.61, .stage1 = 0.19, .start = 0.79, .predicted = 0.64, .final = 0.62};
        restyled.adain->warning_level = 1.07;
        restyled.adain->guard = "retried";
        restyled.adain->first =
            ltx2::AdainReport::Attempt{.factor = 3.0, .start = 1.79, .final = 1.2};
        const text::Value picked = runner::ltx2::report_value(restyled, request);
        const text::Value* p = picked.find("adain");
        const text::Value* gauge = p->find("gauge");
        const text::Value* guard = p->find("guard");
        KINOMTL_EXPECT(p->find("automatic")->as_bool() && p->find("target")->as_real() == 0.6 &&
                           p->find("limit")->as_string() == "floor" &&
                           p->find("spread")->as_real() == 1.5 &&
                           p->find("region")->as_real() == 2.0 &&
                           p->find("region_window")->as_integer() == 5 &&
                           gauge->find("upscaled")->as_real() == -0.61 &&
                           gauge->find("stage1")->as_real() == 0.19 &&
                           gauge->find("start")->as_real() == 0.79 &&
                           gauge->find("predicted")->as_real() == 0.64 &&
                           gauge->find("final")->as_real() == 0.62 &&
                           guard->find("outcome")->as_string() == "retried" &&
                           guard->find("warning_level")->as_real() == 1.07 &&
                           guard->find("first")->find("factor")->as_real() == 3.0 &&
                           guard->find("first")->find("final")->as_real() == 1.2,
                       "auto's pick recorded with its target and limit, the parts, the gauge's "
                       "readings and the guard's retry with its first attempt");
        // Anchored's options, decision and map, and a fallback's reason without a map.
        restyled.adain->automatic = false;
        restyled.adain->first.reset();
        restyled.adain->anchored = ltx2::AdainReport::Anchored{.detail = 0.75,
                                                               .background = "factor",
                                                               .background_factor = 1.5,
                                                               .fallback = "auto",
                                                               .decision = "pushed",
                                                               .auto_factor = 1.56,
                                                               .texture_factor = 2.09,
                                                               .gate_mean = 0.58,
                                                               .gate_share = 0.69,
                                                               .gate_full_share = 0.34,
                                                               .anchored_start = 0.79,
                                                               .forecast = 0.64,
                                                               .mean_factor = 1.63,
                                                               .map_gpu_seconds = 0.0005};
        const text::Value mapped = runner::ltx2::report_value(restyled, request);
        const text::Value* m = mapped.find("adain")->find("anchored");
        restyled.adain->anchored = ltx2::AdainReport::Anchored{.background = "draft",
                                                               .background_factor = 1.0,
                                                               .fallback = "auto",
                                                               .decision = "fallback",
                                                               .fallback_reason = "floor",
                                                               .auto_factor = 1.0,
                                                               .auto_limit = "floor",
                                                               .mean_factor = 1.0};
        const text::Value fell = runner::ltx2::report_value(restyled, request);
        const text::Value* f = fell.find("adain")->find("anchored");
        KINOMTL_EXPECT(
            m->find("detail")->as_real() == 0.75 && m->find("background")->as_real() == 1.5 &&
                m->find("background_factor")->as_real() == 1.5 &&
                m->find("fallback")->as_string() == "auto" &&
                m->find("decision")->as_string() == "pushed" &&
                m->find("fallback_reason")->is(text::Value::Kind::null) &&
                m->find("auto_factor")->as_real() == 1.56 &&
                m->find("auto_limit")->is(text::Value::Kind::null) &&
                m->find("texture_factor")->as_real() == 2.09 &&
                m->find("gate_mean")->as_real() == 0.58 &&
                m->find("gate_share")->as_real() == 0.69 &&
                m->find("gate_full_share")->as_real() == 0.34 &&
                m->find("anchored_start")->as_real() == 0.79 &&
                m->find("forecast")->as_real() == 0.64 &&
                m->find("mean_factor")->as_real() == 1.63 &&
                m->find("map_gpu_seconds")->as_real() == 0.0005 &&
                f->find("background")->as_string() == "draft" &&
                f->find("decision")->as_string() == "fallback" &&
                f->find("fallback_reason")->as_string() == "floor" &&
                f->find("auto_limit")->as_string() == "floor" &&
                f->find("texture_factor")->is(text::Value::Kind::null) &&
                f->find("anchored_start")->is(text::Value::Kind::null) &&
                f->find("gate_full_share")->is(text::Value::Kind::null) &&
                f->find("forecast")->is(text::Value::Kind::null) && p->find("anchored") == nullptr,
            "anchored recorded with its options, decision, map and forecast, a "
            "fallback with its reason and no map; none for a run not anchored");
    }
    const text::Value receipt =
        runner::ltx2::generation_receipt(report, request, effective, ltx2::ModelGeneration::ltx23);
    const text::Value* stage1 = receipt.find("samplers")->find("stage_1");
    const text::Value* stage2 = receipt.find("samplers")->find("stage_2");
    KINOMTL_EXPECT(stage1->find("requested")->as_string() == "ancestral" &&
                       stage2->find("requested")->as_string() == "deterministic" &&
                       stage1->find("noise_seed")->as_integer() > request.seed &&
                       stage2->find("noise_seed")->is(text::Value::Kind::null),
                   "a receipt keeps explicit sampler requests and the wide ancestral seed");
    KINOMTL_EXPECT(
        receipt.find("seeds") == nullptr && receipt.find("seed_index") == nullptr &&
            receipt.find("adapter_receipts") == nullptr && receipt.find("warnings") == nullptr &&
            receipt.find("checkpoint_path") == nullptr &&
            receipt.find("checkpoint_fingerprint") == nullptr &&
            receipt.find("components")->find("transformer")->find("source_fingerprint") != nullptr,
        "the receipt keeps component provenance without aliases or future placeholders");
    // Each stage's sigma source, and both stages' when they share one.
    KINOMTL_EXPECT(receipt.find("sigma_source")->as_string() == "distilled-literal" &&
                       receipt.find("stage_1_sigma_source")->as_string() == "distilled-literal" &&
                       receipt.find("stage_2_sigma_source")->as_string() == "distilled-literal",
                   "the distilled schedules' source, per stage and shared");
    {
        text::Value refined = effective;
        refined.set("refiner", text::Value::from_string("sol25"));
        const text::Value sol = runner::ltx2::generation_receipt(report, request, refined,
                                                                 ltx2::ModelGeneration::ltx23);
        KINOMTL_EXPECT(sol.find("stage_1_sigma_source")->as_string() == "distilled-literal" &&
                           sol.find("stage_2_sigma_source")->as_string() == "refiner-noise" &&
                           sol.find("sigma_source")->as_string() == "per-stage" &&
                           sol.find("refiner_noise")->find("preset")->as_string() == "mid" &&
                           sol.find("refiner_noise")->find("level")->as_real() == 0.725,
                       "the refiner's stage 2, a source of its own, and its noise preset");
        KINOMTL_EXPECT(receipt.find("refiner_noise")->is(text::Value::Kind::null),
                       "no noise preset without a refiner");
    }
    // Stage 2's audio as it ran, in the report and the receipt, for any run with a stage 2.
    {
        ltx2::GenerateReport held = report;
        held.stage2_audio = "frozen";
        const text::Value record = runner::ltx2::report_value(held, request);
        const text::Value held_receipt = runner::ltx2::generation_receipt(
            held, request, effective, ltx2::ModelGeneration::ltx23);
        KINOMTL_EXPECT(
            record.find("stage2_audio")->as_string() == "frozen" &&
                held_receipt.find("stage_2_audio")->as_string() == "frozen" &&
                runner::ltx2::report_value(report, request).find("stage2_audio") == nullptr &&
                receipt.find("stage_2_audio")->is(text::Value::Kind::null),
            "stage 2's audio recorded as it ran, none without a stage 2");
    }
    // The video decoder: the conv decoder's kind alone; the diffusion decoder's with its noise,
    // the run's seed on the run's stream, and its sharpening.
    const text::Value* conv = receipt.find("video_decoder");
    KINOMTL_EXPECT(
        conv != nullptr && conv->members().size() == 1 && conv->find("kind")->as_string() == "conv",
        "a conv run's receipt records its decoder's kind alone");
    request.video_decoder = ltx2::VideoDecoderKind::diffusion;
    request.diffusion_decode = {.sharpen = 0.5, .sharpen_radius = 3.0};
    request.noise_backend = NoiseBackend::mlx;
    const text::Value diffusion_receipt =
        runner::ltx2::generation_receipt(report, request, effective, ltx2::ModelGeneration::ltx23);
    const text::Value* diffusion = diffusion_receipt.find("video_decoder");
    KINOMTL_EXPECT(diffusion->find("kind")->as_string() == "diffusion" &&
                       diffusion->find("noise_seed")->as_integer() == request.seed &&
                       diffusion->find("noise_backend")->as_string() == "mlx" &&
                       diffusion->find("noise_compatibility_profile")->as_string() == kMlxProfile &&
                       diffusion->find("sharpen")->as_real() == 0.5 &&
                       diffusion->find("sharpen_radius_pixels")->as_real() == 3.0 &&
                       diffusion->find("tile_plan")->is(text::Value::Kind::null) &&
                       diffusion->find("noise_end_state")->is(text::Value::Kind::null),
                   "a diffusion run's receipt records its decoder's noise and sharpening, and no "
                   "plan or noise end before it decoded");
    // What the decode reported: its plan, three 264-frame tiles, and where its noise ended.
    ltx2::GenerateReport decoded = report;
    decoded.diffusion_decode = ltx2::GenerateReport::DiffusionDecode{
        .tile_frames = 264,
        .overlap_frames = 24,
        .temporal_tiles = 3,
        .row_tiles = 1,
        .column_tiles = 1,
        .noise = {kMlxBackend, kMlxProfile, request.seed, 3, 1200, 300}};
    const text::Value decoded_receipt =
        runner::ltx2::generation_receipt(decoded, request, effective, ltx2::ModelGeneration::ltx23);
    const text::Value* plan = decoded_receipt.find("video_decoder")->find("tile_plan");
    const text::Value* noise_end = decoded_receipt.find("video_decoder")->find("noise_end_state");
    KINOMTL_EXPECT(plan->find("tile_frames")->as_integer() == 264 &&
                       plan->find("overlap_frames")->as_integer() == 24 &&
                       plan->find("tile_pixels")->as_integer() == 0 &&
                       plan->find("overlap_pixels")->as_integer() == 0 &&
                       plan->find("temporal_tiles")->as_integer() == 3 &&
                       plan->find("row_tiles")->as_integer() == 1 &&
                       plan->find("column_tiles")->as_integer() == 1 &&
                       noise_end->find("backend")->as_string() == "mlx" &&
                       noise_end->find("draws")->as_integer() == 3 &&
                       noise_end->find("elements")->as_integer() == 1200 &&
                       noise_end->find("philox_blocks")->as_integer() == 300,
                   "a diffusion run's receipt records its decode's tile plan and noise end");
    request.video_decoder = ltx2::VideoDecoderKind::conv;
    request.diffusion_decode = {};
    request.noise_backend = NoiseBackend::torch_mps;
    const text::Value* sparse = receipt.find("sparse_attention");
    KINOMTL_EXPECT(sparse != nullptr && sparse->find("stage_1")->is(text::Value::Kind::null) &&
                       sparse->find("stage_2")->is(text::Value::Kind::null),
                   "a receipt records each dense stage's sparse attention as null");
    // A sparse stage as the receipt records it: the method, the order, each step's tau
    // or null, the dense layers and the refinement.
    request.stage2_sparse_attention = {.taus = {std::nullopt, 1.25, 1.5},
                                       .dense_layers = {0, 46, 47},
                                       .refinement = {.error_routing = false, .first_order = true}};
    const text::Value sparse_receipt =
        runner::ltx2::generation_receipt(report, request, effective, ltx2::ModelGeneration::ltx23);
    const text::Value* stage2_sparse = sparse_receipt.find("sparse_attention")->find("stage_2");
    KINOMTL_EXPECT(
        stage2_sparse->find("method")->as_string() == "sol-attn" &&
            stage2_sparse->find("token_order")->as_string() == "morton" &&
            stage2_sparse->find("taus")->items().size() == 3 &&
            stage2_sparse->find("taus")->items()[0].is(text::Value::Kind::null) &&
            stage2_sparse->find("taus")->items()[2].as_real() == 1.5 &&
            stage2_sparse->find("dense_layers")->items().size() == 3 &&
            stage2_sparse->find("dense_layers")->items()[1].as_integer() == 46 &&
            stage2_sparse->find("refinement")->as_string() == "first-order" &&
            sparse_receipt.find("sparse_attention")->find("stage_1")->is(text::Value::Kind::null),
        "a receipt records a sparse stage's taus, dense layers and refinement");
    request.stage2_sparse_attention = {};
    // The run's layout: its stages, the stage whose latents its video decodes, and that video's
    // height, stage 1's at half size beside a second stage.
    const auto layout_is = [&](std::int64_t stages, std::string_view decoded, std::int64_t height) {
        const text::Value g = runner::ltx2::generation_receipt(report, request, effective,
                                                               ltx2::ModelGeneration::ltx25);
        return g.find("stages")->as_integer() == stages &&
               g.find("decoded_latent_stage")->as_string() == decoded &&
               g.find("video_shape")->items()[3].as_integer() == height;
    };
    KINOMTL_EXPECT(layout_is(2, "stage-2", 64), "two stages decode stage 2's latents");
    request.stages = 1;
    KINOMTL_EXPECT(layout_is(1, "stage-1", 64),
                   "one stage decodes stage 1's latents at the output size");
    request.stages = 2;
    request.stop_after_stage1 = true;
    KINOMTL_EXPECT(layout_is(2, "stage-1", 32), "a draft decodes stage 1's latents at half size");
    request.stop_after_stage1 = false;
    request.restart = ltx2::GenerateRequest::Restart::decode;
    request.restart_latent_stage = 1;
    KINOMTL_EXPECT(layout_is(2, "stage-1", 32),
                   "a decode restart of stage 1's latents decodes them at half size");
    request.restart_latent_stage = 2;
    KINOMTL_EXPECT(layout_is(2, "stage-2", 64), "a decode restart of stage 2's latents");
    request.restart = ltx2::GenerateRequest::Restart::none;
    // A restart's receipt names the stage that wrote the source latents. A single-stage source's
    // final station is from stage 1, even when the restart takes more stages itself.
    {
        using Restart = ltx2::GenerateRequest::Restart;
        const auto restarted = [&](Restart restart, int latent_stage, std::int64_t source_stages,
                                   std::int64_t target_stages) {
            ltx2::GenerateRequest r = request;
            r.restart = restart;
            r.restart_latent_stage = latent_stage;
            r.stages = target_stages;
            config::ltx2::RestartPlan source;
            source.source_stages = source_stages;
            const text::Value g = runner::ltx2::generation_receipt(
                report, r, effective, ltx2::ModelGeneration::ltx25, nullptr, &source);
            return g.find("execution_mode")->as_string() + " " +
                   g.find("source_latent_stage")->as_string();
        };
        for (const auto& [restart, latent_stage, source_stages, target_stages, expected] :
             {std::tuple{Restart::decode, 1, 2, 2, "restart-decode stage-1"},
              {Restart::decode, 2, 2, 2, "restart-decode stage-2"},
              {Restart::decode, 2, 1, 1, "restart-decode stage-1"},
              {Restart::stage2, 1, 2, 2, "restart-stage-2 stage-1"},
              {Restart::stage2, 1, 1, 2, "restart-stage-2 stage-1"},
              {Restart::audio, 2, 2, 1, "restart-audio stage-2"},
              {Restart::audio, 2, 1, 1, "restart-audio stage-1"},
              {Restart::video, 2, 2, 2, "restart-video stage-2"},
              {Restart::video, 2, 1, 2, "restart-video stage-1"},
              {Restart::video, 1, 2, 2, "restart-video stage-1"}}) {
            const std::string recorded =
                restarted(restart, latent_stage, source_stages, target_stages);
            KINOMTL_EXPECT(recorded == expected, "expected " + std::string(expected) + " using " +
                                                     std::to_string(source_stages) +
                                                     " source stages, got " + recorded);
        }
        KINOMTL_EXPECT(receipt.find("execution_mode") == nullptr &&
                           receipt.find("source_latent_stage") == nullptr,
                       "a first run's receipt names no restart");
    }
    // An HDR run's receipt: what its EXRs hold, its working
    // signal, the dtype it decodes in and its recipe.
    KINOMTL_EXPECT(receipt.find("hdr") == nullptr &&
                       receipt.find("hdr_reference_conditioning") == nullptr &&
                       receipt.find("reference_video_conditioning") == nullptr,
                   "an unguided SDR run's receipt has no hdr block and no reference receipts");
    request.hdr = ltx2::HdrAuthoring::acescg;
    const text::Value hdr_receipt =
        runner::ltx2::generation_receipt(report, request, effective, ltx2::ModelGeneration::ltx25);
    const text::Value* hdr = hdr_receipt.find("hdr");
    const auto text_at = [](const text::Value* block, const char* key) {
        const text::Value* v = block == nullptr ? nullptr : block->find(key);
        return v != nullptr && v->is(text::Value::Kind::string) ? v->as_string() : "(none)";
    };
    const auto null_at = [](const text::Value* block, const char* key) {
        const text::Value* v = block == nullptr ? nullptr : block->find(key);
        return v != nullptr && v->is(text::Value::Kind::null);
    };
    const text::Value* native = hdr == nullptr ? nullptr : hdr->find("recipe");
    KINOMTL_EXPECT(text_at(hdr, "authoring") == "ACESCG" &&
                       text_at(hdr, "working_transfer") == "acescct" &&
                       text_at(hdr, "working_primaries") == "acescg" &&
                       text_at(hdr, "decode_dtype") == "float16" &&
                       text_at(native, "producer") == "ltx25-native" &&
                       text_at(native, "semantic_anchor") == "exr-condition" &&
                       null_at(native, "adapter_path") && null_at(native, "scene_embedding") &&
                       null_at(native, "conditioning_fps_cap") &&
                       native->find("stages")->as_integer() == request.stages,
                   "an HDR run's receipt records the native recipe, its working signal and --hdr");
    // An LTX-2.3 conversion: its recipe's facts and each stage's reference receipt.
    request.hdr_reference = ltx2::GenerateRequest::HdrReference{
        .path = "clip.mp4", .strength = 0.75, .fit = ltx2::ReferenceFit::pad, .adapter = {}};
    ltx2::HdrConversion conversion;
    conversion.producer = ltx2::kLtx23HdrProducer;
    conversion.adapter_path = "adapters/hdr.safetensors";
    conversion.stage1_strength = 1.0;
    conversion.stage2_strength = 0.5;
    conversion.scene_embedding = "adapters/hdr-scene-emb.safetensors";
    report.references = {{.stage = 1,
                          .path = "clip.mp4",
                          .strength = 0.75,
                          .latent_shape = {1, 128, 2, 4, 8},
                          .base_tokens = 64,
                          .reference_tokens = 64,
                          .total_tokens = 128},
                         {.stage = 2,
                          .path = "clip.mp4",
                          .strength = 0.75,
                          .latent_shape = {1, 128, 2, 8, 16},
                          .base_tokens = 256,
                          .reference_tokens = 256,
                          .total_tokens = 512}};
    const text::Value converted = runner::ltx2::generation_receipt(
        report, request, effective, ltx2::ModelGeneration::ltx23, &conversion);
    const text::Value* block = converted.find("hdr");
    const text::Value* recipe = block == nullptr ? nullptr : block->find("recipe");
    KINOMTL_EXPECT(text_at(block, "working_transfer") == "logc3" &&
                       text_at(block, "working_primaries") == "rec709" &&
                       text_at(recipe, "producer") == "ltx23-hdr-ic-lora" &&
                       text_at(recipe, "semantic_anchor") == "hdr-adapter" &&
                       text_at(recipe, "adapter_path") == "adapters/hdr.safetensors" &&
                       recipe->find("reference_downscale_factor")->as_integer() == 1 &&
                       recipe->find("stage_1_strength")->as_real() == 1.0 &&
                       recipe->find("stage_2_strength")->as_real() == 0.5 &&
                       text_at(recipe, "scene_embedding") == "adapters/hdr-scene-emb.safetensors" &&
                       null_at(recipe, "conditioning_fps_cap"),
                   "a conversion's receipt records its recipe's facts");
    const text::Value* references = converted.find("hdr_reference_conditioning");
    KINOMTL_EXPECT(references != nullptr && references->items().size() == 2 &&
                       references->items()[1].find("stage")->as_integer() == 2 &&
                       text_at(&references->items()[1], "path") == "clip.mp4" &&
                       references->items()[1].find("strength")->as_real() == 0.75 &&
                       references->items()[1].find("latent_shape")->items()[4].as_integer() == 16 &&
                       references->items()[1].find("total_tokens")->as_integer() == 512 &&
                       references->items()[1].find("sequence_length_ratio")->as_real() == 2.0 &&
                       references->items()[1].find("self_attention_pair_ratio")->as_real() == 4.0,
                   "each stage's reference receipt: its tokens and what they cost the attention");
    request.hdr_reference.reset();
    report.references.clear();
    request.hdr.reset();

    request.video_vae = directory / "diffusion-vae.safetensors";
    std::ofstream(request.video_vae) << "video VAE fixture";
    const std::filesystem::path guide = directory / "guide clip.mp4";
    std::ofstream(guide) << "reference video fixture";
    request.reference_video = ltx2::GenerateRequest::ReferenceVideo{
        .path = guide, .strength = 0.5, .fit = ltx2::ReferenceFit::crop, .stage = 2};
    report.reference_seconds = 0.25;
    report.reference_videos = {{.stage = 2,
                                .path = guide.string(),
                                .strength = 0.5,
                                .latent_shape = {1, 128, 2, 2, 4},
                                .base_tokens = 16,
                                .reference_tokens = 16,
                                .total_tokens = 32,
                                .chunk = 0,
                                .fit = ltx2::ReferenceFit::crop,
                                .filter = ltx2::ReferenceFilter::lanczos}};
    request.images = {{.path = "before.png", .frame = -1, .attention_bias = {2.0}},
                      {.path = "repeat.png",
                       .stage1_strength = 0.75,
                       .stage2_strength = 0.5,
                       .each_chunk = true,
                       .attention_bias = {-1.0, 3.0},
                       .last = true}};
    text::Value before;
    before.set("frame_index", text::Value::from_string("-1"));
    text::Value last;
    last.set("frame_index", text::Value::from_string("LAST"));
    effective.set("images", text::Value::make_array({std::move(before), std::move(last)}));
    report.chunks = {{.frames = 9}, {.frames = 17, .start = 8}};
    report.images = {{.record = 0, .stage = 2, .chunk = 0, .frame = -1, .attention_bias = 2.0},
                     {.record = 1,
                      .stage = 2,
                      .chunk = 0,
                      .frame = 8,
                      .each_chunk = true,
                      .last = true,
                      .strength = 0.5,
                      .attention_bias = -1.0},
                     {.record = 1,
                      .stage = 2,
                      .chunk = 1,
                      .frame = 16,
                      .each_chunk = true,
                      .last = true,
                      .strength = 0.5,
                      .attention_bias = 3.0}};

    const runner::ltx2::Named planned =
        runner::ltx2::planned_outputs(request, bundle, {.run_log = true});
    cli::ProgressLog console(nullptr);
    config::RunTimings timings;
    std::vector<config::SidecarFailure> errors;
    runner::ltx2::RunLog log(console, timings, request, bundle, planned, errors);
    log.start(runner::ltx2::started_values({}, {}, effective, planned, {}), nullptr);
    std::ofstream(bundle.video) << "completed video bytes";
    log.completed(report, effective, ltx2::ModelGeneration::ltx23);
    const text::JsonValue completed = read_json(bundle.run_log);
    const text::JsonValue* saved_report = completed.find("report");
    KINOMTL_EXPECT(
        completed.find("status")->string() == "completed" &&
            completed.find("outputs")->find("video")->string() == bundle.video.string() &&
            saved_report != nullptr &&
            saved_report->find("stage1_steps")->array()[0].find("gpu_seconds")->real() == 0.0625 &&
            saved_report->find("prompt")->find("tokens")->integer() == 7 &&
            completed.find("memory") != nullptr && completed.find("diagnostics") == nullptr &&
            errors.empty(),
        "a completed record keeps measurements, outputs and memory directly");
    const text::JsonValue* generation = completed.find("generation");
    const text::JsonValue* sdr =
        generation == nullptr ? nullptr : generation->find("reference_video_conditioning");
    const text::JsonValue* components =
        generation == nullptr ? nullptr : generation->find("components");
    const text::JsonValue* reference =
        components == nullptr ? nullptr : components->find("reference_video");
    KINOMTL_EXPECT(sdr && sdr->array().size() == 1 &&
                       sdr->array()[0].find("stage")->integer() == 2 &&
                       sdr->array()[0].find("chunk")->integer() == 0 &&
                       sdr->array()[0].find("path")->string() == guide.string() &&
                       sdr->array()[0].find("strength")->real() == 0.5 &&
                       sdr->array()[0].find("input_signal")->string() == "sdr" &&
                       sdr->array()[0].find("fit")->string() == "crop" &&
                       sdr->array()[0].find("filter")->string() == "lanczos" &&
                       sdr->array()[0].find("reference_tokens")->integer() == 16 &&
                       sdr->array()[0].find("total_tokens")->integer() == 32 &&
                       generation->find("hdr_reference_conditioning") == nullptr &&
                       saved_report->find("reference_seconds")->real() == 0.25 &&
                       generation->find("components")
                               ->find("reference_video_encoder")
                               ->find("source_path")
                               ->string() == request.video_vae.string(),
                   "a completed log records the active stage and chunk's SDR guide tokens, "
                   "fit, encoding time, and source checkpoint");
    KINOMTL_EXPECT(
        reference != nullptr && reference->find("source_path")->string() == guide.string() &&
            reference->find("source_fingerprint")->string() ==
                "sha256:187dd136e81dc82ba84d2cb24ba16086b12eb2db5acc9f6962bcb6ae19f5f84c",
        "a guided run records the identity of the clip for later restarts");
    const text::JsonValue* images =
        generation == nullptr ? nullptr : generation->find("image_conditioning");
    if (KINOMTL_EXPECT(images != nullptr && images->array().size() == 2,
                       "the completed log has one receipt per image record")) {
        const auto& prior = images->array().at(0);
        const auto& repeat = images->array().at(1);
        const auto& placement = prior.find("placements")->array().at(0);
        const auto& repeats = repeat.find("placements")->array();
        KINOMTL_EXPECT(
            prior.find("frame_index")->string() == "-1" && !prior.find("each_chunk")->boolean() &&
                placement.find("local_frame")->integer() == -1 &&
                placement.find("attention_bias")->real() == 2.0 &&
                repeat.find("frame_index")->string() == "LAST" &&
                repeat.find("each_chunk")->boolean() &&
                repeat.find("stage1_strength")->real() == 0.75 &&
                repeat.find("stage2_strength")->real() == 0.5 &&
                repeat.find("attention_bias")->array().at(0).real() == -1.0 &&
                repeats.size() == 2 && repeats.at(0).find("local_frame")->integer() == 8 &&
                repeats.at(1).find("local_frame")->integer() == 16 &&
                !repeats.at(0).find("anchor")->boolean() &&
                repeats.at(1).find("stage")->integer() == 2 &&
                repeats.at(1).find("chunk")->integer() == 1 &&
                repeats.at(1).find("attention_bias")->real() == 3.0,
            "the receipt preserves POS, scope, strengths, and each applied bias");
    }
    const auto& chunks = saved_report->find("chunks")->array();
    KINOMTL_EXPECT(chunks.at(0).find("reference_attention_bias") == nullptr &&
                       chunks.at(1).find("reference_attention_bias")->real() == 3.0,
                   "the old chunk scalar remains where one applied bias gives its value");

    // The decode receipt takes its latent from an earlier run, which may have used a missing clip.
    ltx2::GenerateRequest decode = request;
    decode.restart = ltx2::GenerateRequest::Restart::decode;
    decode.reference_video->path = directory / "gone.mp4";
    const text::Value decode_receipt =
        runner::ltx2::generation_receipt({}, decode, effective, ltx2::ModelGeneration::ltx23);
    KINOMTL_EXPECT(decode_receipt.find("components")->find("reference_video") == nullptr &&
                       decode_receipt.find("image_conditioning") == nullptr,
                   "a decode's receipt completes without rerecording the earlier run's guides");

    // A receipt that cannot read a source, a text encoder folder without config.json: the run
    // finished, so its record completes, the receipt left out and its failure a sidecar error.
    const config::ReservedOutput second =
        config::reserve_output({.output = directory / "unreceipted.mp4"}, 0, nullptr);
    request.video = second.bundle.video;
    request.prompt = "a prompt, whose run reads the text encoder";
    request.text_encoder = directory / "text-encoder-without-config";
    std::filesystem::create_directories(request.text_encoder);
    const runner::ltx2::Named second_planned =
        runner::ltx2::planned_outputs(request, second.bundle, {.run_log = true});
    std::vector<config::SidecarFailure> second_errors;
    runner::ltx2::RunLog second_log(console, timings, request, second.bundle, second_planned,
                                    second_errors);
    second_log.start(runner::ltx2::started_values({}, {}, effective, second_planned, {}), nullptr);
    std::ofstream(second.bundle.video) << "completed video bytes";
    second_log.completed(report, effective, ltx2::ModelGeneration::ltx23);
    const text::JsonValue unreceipted = read_json(second.bundle.run_log);
    KINOMTL_EXPECT(unreceipted.find("status")->string() == "completed" &&
                       unreceipted.find("generation") == nullptr && second_errors.size() == 1 &&
                       second_errors[0].artifact == "generation_receipt",
                   "a receipt that cannot read a source leaves the finished run completed");
}

}  // namespace

int main() {
    return test::run("ltx2_run_log", [] {
        test::TemporaryDirectory directory;
        check_failed_run(directory.path);
        test::TemporaryDirectory frames;
        check_incomplete_frames(frames.path);
        check_completed_run(directory.path);
    });
}
