// `kinomtl config` (runner/config_command.hpp): config init writes LTX-2's starter to
// ./kino-config.toml or --output, its ~ expanded and the rest of its spelling kept,
// with the run line naming kinomtl and the path quoted for a shell; it refuses a
// path that exists, keeping the file; config inspect lists one option or refuses an unknown one;
// and both answer -h or --help anywhere before a --, and refuse a subcommand missing or unknown, an
// unknown model, an option without its value, a value given to the help, an option they do not take
// and a second argument, each the first at fault. An option's value is the next argument, whatever
// it looks like. --model offers only ltx2. LTX-2's --print-config also previews HDR adapter
// selection and saved AdaIN calibration at a stage-2 restart. Automatic duration
// warns once when its saved text was encoded for a different generation and reuses the text.
#include "runner/config_command.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cli/usage.hpp"
#include "config/generate_config.hpp"
#include "config/ltx2/adapter_report.hpp"
#include "config/model.hpp"
#include "engine/models/ltx2/stations.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/text/console.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/toml.hpp"
#include "kinomtl/text/write.hpp"
#include "runner/ltx2/command.hpp"
#include "tests/engine/models/ltx2/diffusion_vae_fixture.hpp"
#include "tests/engine/models/ltx2/duration_head_fixture.hpp"
#include "tests/engine/models/ltx2/ltx_checkpoint.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/files.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;

using test::file_text;

// Points the descriptor `fd` at the file `path` until destroyed.
class Redirect {
   public:
    Redirect(int fd, const fs::path& path) : fd_(fd), saved_(::dup(fd)) {
        std::fflush(nullptr);
        const int target = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        ::dup2(target, fd);
        ::close(target);
    }
    Redirect(const Redirect&) = delete;
    Redirect& operator=(const Redirect&) = delete;
    ~Redirect() {
        std::fflush(nullptr);
        ::dup2(saved_, fd_);
        ::close(saved_);
    }

   private:
    int fd_;
    int saved_;
};

struct Run {
    int status = -1;
    std::string out;
    std::string err;
    std::string usage;  // a usage error's message, which the command line prints
};

// Runs a command from `work`, capturing its output under `logs`.
Run run(const fs::path& work, const fs::path& logs, std::vector<std::string_view> arguments,
        decltype(&runner::config_command) command = runner::config_command) {
    const fs::path previous = fs::current_path();
    fs::current_path(work);
    Run r;
    {
        const Redirect out(STDOUT_FILENO, logs / "stdout.txt");
        const Redirect err(STDERR_FILENO, logs / "stderr.txt");
        try {
            r.status = command(arguments, nullptr);
        } catch (const cli::UsageError& error) {
            r.usage = error.what();
        }
    }
    fs::current_path(previous);
    r.out = file_text(logs / "stdout.txt");
    r.err = file_text(logs / "stderr.txt");
    return r;
}

// The starter `kinomtl config init` writes for `run_path`, the path as its run line names it.
std::string starter_for(std::string_view run_path) {
    return config::starter_configuration(config::model_named("ltx2"),
                                         "kinomtl --config " + std::string(run_path));
}

bool wrote(const Run& r, std::string_view path) {
    return r.status == 0 && r.usage.empty() &&
           r.err.ends_with("] Wrote ltx2 starter configuration to " + std::string(path) + "\n");
}

void check_init(const fs::path& work, const fs::path& logs) {
    Run r = run(work, logs, {"init"});
    const fs::path written = work / "kino-config.toml";
    KINOMTL_EXPECT(
        wrote(r, "kino-config.toml") && file_text(written) == starter_for("kino-config.toml"),
        "config init writes the starter to ./kino-config.toml, naming kinomtl: " + r.err);

    r = run(work, logs, {"init", "--model", "ltx2"});
    KINOMTL_EXPECT(r.status == 2 &&
                       r.err ==
                           "kinomtl: config init refused: output already exists: "
                           "kino-config.toml; choose another path or remove the existing file\n" &&
                       file_text(written) == starter_for("kino-config.toml"),
                   "a path that exists is refused and kept: " + r.err);

    fs::create_directory(work / "sub");
    r = run(work, logs, {"init", "--output", "sub//./it's here.toml"});
    KINOMTL_EXPECT(
        wrote(r, "sub//./it's here.toml") && file_text(work / "sub" / "it's here.toml") ==
                                                 starter_for("'sub//./it'\"'\"'s here.toml'"),
        "the path's spelling kept, quoted for a shell: " + r.err);
    r = run(work, logs, {"init", "--output", "sub/not-a-file.toml/"});
    KINOMTL_EXPECT(r.status == 2 && !fs::exists(work / "sub/not-a-file.toml"),
                   "a trailing slash is not dropped to create a different path");

    const test::TemporaryDirectory home;
    const char* saved_home = std::getenv("HOME");
    const std::optional<std::string> previous_home =
        saved_home ? std::optional<std::string>(saved_home) : std::nullopt;
    setenv("HOME", home.path.c_str(), 1);
    r = run(work, logs, {"init", "--output=~/a.toml"});
    if (previous_home) {
        setenv("HOME", previous_home->c_str(), 1);
    } else {
        unsetenv("HOME");
    }
    const fs::path at_home = home.path / "a.toml";
    KINOMTL_EXPECT(wrote(r, at_home.string()) &&
                       file_text(at_home) == starter_for(text::shell_quote(at_home.string())),
                   "a leading ~ is the home directory: " + r.err);

    r = run(work, logs, {"init", "--output", "missing/x.toml"});
    KINOMTL_EXPECT(r.status == 2 && r.err ==
                                        "kinomtl: config init failed for missing/x.toml: "
                                        "No such file or directory\n",
                   "a missing directory fails with its path and reason: " + r.err);

    // A value that looks like a negative number is a value.
    r = run(work, logs, {"init", "--output", "-5.toml"});
    KINOMTL_EXPECT(wrote(r, "-5.toml"), "a value like a negative number is a value: " + r.err);
}

void check_inspect(const fs::path& work, const fs::path& logs) {
    Run r = run(work, logs, {"inspect", "--option", "seed"});
    KINOMTL_EXPECT(r.status == 0 && r.out.find("{\"name\": \"seed\", ") != std::string::npos,
                   "config inspect lists one option");
    r = run(work, logs, {"inspect", "--model=ltx2", "--option=sed"});
    KINOMTL_EXPECT(r.status == 2 && r.err ==
                                        "kinomtl: config inspect: ltx2 has no option sed; did "
                                        "you mean seed?\n",
                   "an unknown option is refused, the closest suggested: " + r.err);
}

void check_arguments(const fs::path& work, const fs::path& logs) {
    for (const std::vector<std::string_view>& help :
         std::vector<std::vector<std::string_view>>{{"--help"},
                                                    {"-h", "bogus"},
                                                    {"init", "--help", "--model", "bogus"},
                                                    {"init", "--model", "bogus", "--help"},
                                                    {"inspect", "extra", "-h"}}) {
        const Run r = run(work, logs, help);
        KINOMTL_EXPECT(r.status == 0 && r.out.starts_with("usage: kinomtl config init "),
                       "help: " + text::join({help.begin(), help.end()}, " "));
    }
    const std::pair<std::vector<std::string_view>, std::string> refusals[] = {
        {{}, "config takes init or inspect"},
        {{"bogus"}, "config takes init or inspect, not bogus"},
        {{"--"}, "config has no option --"},
        {{"--", "-h"}, "config has no option --"},
        {{"init", "--model", "flux2"}, "--model takes ltx2, not flux2"},
        {{"init", "--output"}, "--output needs a value"},
        {{"init", "--output", "--", "b.toml"}, "--output needs a value, not the flag --"},
        {{"init", "-hx"}, "config init takes options only, not -hx"},
        {{"init", "--help=x"}, "--help takes no value"},
        {{"init", "--out", "x.toml"}, "config has no option --out"},
        {{"--bogus", "init", "extra"}, "config has no option --bogus"},
        {{"init", "--", "--output", "x.toml"}, "config has no option --"},
        {{"inspect", "--output", "x.toml"}, "config inspect has no option --output"},
        {{"inspect", "--option"}, "--option needs a value"},
    };
    for (const auto& [arguments, message] : refusals) {
        const Run r = run(work, logs, arguments);
        KINOMTL_EXPECT(r.usage == message && r.out.empty() && r.err.empty(),
                       text::join({arguments.begin(), arguments.end()}, " ") + ": " + r.usage);
    }
    KINOMTL_EXPECT(
        !fs::exists(work / "x.toml") && !fs::exists(work / "b.toml") && !fs::exists(work / "--"),
        "a refused command writes nothing");
    // An option's value is the next argument, whatever it looks like.
    const Run dashed = run(work, logs, {"init", "--output", "-x.toml"});
    KINOMTL_EXPECT(dashed.status == 0 && fs::exists(work / "-x.toml"),
                   "--output -x.toml writes -x.toml: " + dashed.usage);
    fs::remove(work / "-x.toml");
}

void check_hdr_restart_preview(const fs::path& work, const fs::path& logs) {
    const fs::path adapter = work / "ltx-2.3-22b-ic-lora-hdr-0.9.safetensors";
    const fs::path transformer = work / "transformer.safetensors";
    const std::array<std::byte, 2> data{};
    runtime::write_safetensors(
        transformer, nullptr,
        std::array{runtime::TensorData{
            "model.diffusion_model.patchify_proj.weight", runtime::DType::f16, {1}, data}});
    runtime::write_safetensors(
        adapter, nullptr, std::array{runtime::TensorData{"lora", runtime::DType::f16, {1}, data}},
        {{"hdr_transform", "logc3"}});
    for (const char* name : {"sdr.mp4", "run.mp4", "run_stage1.safetensors", "run.safetensors",
                             "run_text.safetensors"}) {
        test::touch(work / name);
    }
    const auto written = std::chrono::file_clock::to_sys(fs::last_write_time(adapter));
    const auto modified_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(written.time_since_epoch()).count();
    const text::Value receipt = config::ltx2::adapter_report({.stage = 2,
                                                              .path = adapter,
                                                              .file_size = fs::file_size(adapter),
                                                              .modified_ns = modified_ns});
    std::ofstream(work / "hdr-run.json")
        << R"({"format": "kinomtl.run.v4", "model": "ltx2", "status": "completed",
  "configuration": {"frames": 25, "height": 320, "width": 512, "seed": 7,
                    "prompt": "a boat", "generate_audio": false, "model_generation": "2.3",
                    "noise_stream": "mlx", "rank26": "off", "sparse_attention_refinement": "off",
                    "first_frame_marker": "with-slots", "stages": 2, "adain": "auto",
                    "hdr": "ACESCCT", "hdr_reference": "sdr.mp4"},
  "generation": {"model_generation": "2.3", "video_shape": [1, 3, 25, 320, 512]},
  "outputs": {"video": "run.mp4", "stage_1_latents": "run_stage1.safetensors",
              "final_latents": "run.safetensors", "text_conditioning": "run_text.safetensors"},
  "adapters": [)"
        << text::dump_json(receipt, text::JsonLayout::compact) << R"(],
  "adain": {"region": 0.0, "calibration": {"refiner": "distilled", "steps": 3, "strength": 1.0,
    "refine_start": 0.909375, "offset": 0.1, "offset_source": "refine", "generation": "2.3",
    "target": 0.37, "target_source": "refine", "slope": 0.68, "warning_level": 0.77,
    "region_share": 0.11, "floor": 1.0, "cap": 4.0, "levels": "measured",
    "prediction": "measured", "region": "provisional"}},
  "report": {"adain": {"gauge": {"start": 1.2, "final": 0.95}}}})";
    const std::string weights = transformer.string();
    const std::string cache = work.string();
    const auto preview = [&](std::string_view stage) {
        return run(work, logs,
                   {"--restart", "hdr-run.json", "--restart-from", stage, "--weights-path", weights,
                    "--hf-home", cache, "--print-config", "--only-non-defaults"},
                   runner::ltx2::run);
    };
    const Run refine = preview("stage-2");
    KINOMTL_EXPECT(
        refine.status == 0 &&
            refine.out.contains("# adain: auto (target 0.37), to the stage-1 latent's "
                                "statistics; guard warn past 0.77\n") &&
            refine.out.contains("# the HDR IC-LoRA: " + adapter.string() +
                                " (stage 2 at 1, step strengths [1, 1, 1])\n"),
        "an auto-found HDR adapter matches the saved receipt in preview:\n" + refine.out);

    // A decode-only preview can proceed with no usable adapter header.
    std::ofstream(adapter) << "invalid header";
    const Run decode = preview("decode");
    KINOMTL_EXPECT(decode.status == 0 && decode.out.contains("# stage 2: 3 steps") &&
                       !decode.out.contains("# A run of this configuration is refused:"),
                   "decode-only preview skips HDR adapter resolution:\n" + decode.out);
}

void check_reference_video_dry_run(const fs::path& work, const fs::path& logs) {
    const fs::path transformer = work / "transformer.safetensors";
    const fs::path vae = work / "diffusion-vae.safetensors";
    const std::array<std::byte, 2> data{};
    runtime::write_safetensors(
        transformer, nullptr,
        std::array{runtime::TensorData{
            "model.diffusion_model.keyframes_abs_pos_embedding", runtime::DType::f16, {1}, data}});
    runtime::write_safetensors(
        vae, nullptr,
        std::array{
            runtime::TensorData{"decoder.conv_in.weight", runtime::DType::f16, {1}, data},
            runtime::TensorData{"encoder.conv_in.conv.weight", runtime::DType::f16, {1}, data}});
    const Run preview =
        run(work, logs,
            {"--dry-run", "--hf-home", work.native(), "--transformer-path", transformer.native(),
             "--video-vae", "diffusion", "--video-vae-path", vae.native(), "--reference-video",
             "missing guide.mp4", "--reference-video-fit", "pad", "--reference-video-stage", "2"},
            runner::ltx2::run);
    const std::string guide = (fs::canonical(work) / "missing guide.mp4").string();
    KINOMTL_EXPECT(
        preview.status == 0 &&
            preview.err.contains("SDR reference video: " + guide +
                                 " with strength 1, pad fit and bilinear filtering. "
                                 "Appends SDR video tokens in stage 2. (file missing)") &&
            preview.err.contains("reference_video_encoder: conv, " + vae.string()),
        "a resource-only dry run reports the stage, missing guide and conv encoder from the "
        "selected diffusion checkpoint:\n" +
            preview.err);
}

void check_image_restart(const fs::path& work, const fs::path& logs) {
    const fs::path source = work / "old-images.json";
    std::ofstream(source) << R"({"format":"kinomtl.run.v4","model":"ltx2","status":"completed",
  "configuration":{"frames":25,"height":320,"width":512,"seed":7,"prompt":"a boat",
                   "generate_audio":true,"model_generation":"2.5","noise_stream":"mlx",
                   "rank26":"off","sparse_attention_refinement":"off",
                   "first_frame_marker":"with-slots","stages":2,
                   "images":[{"path":"cover.png","frame_index":"first","strength":0.75}],
                   "reference_image":"old-guide.png","reference_image_strength":0.5,
                   "reference_attention_bias":[2,-3]},
  "generation":{"model_generation":"2.5","video_shape":[1,3,25,320,512]},
  "outputs":{"video":"run.mp4","stage_1_latents":"run_stage1.safetensors",
             "final_latents":"run.safetensors","text_conditioning":"run_text.safetensors"}})";
    for (const char* name :
         {"run.mp4", "run_stage1.safetensors", "run.safetensors", "run_text.safetensors"}) {
        test::touch(work / name);
    }
    const Run preview =
        run(work, logs,
            {"--restart", source.native(), "--restart-from", "stage-2", "--hf-home", work.native(),
             "--set", "images[0].stage2_strength=0.25", "--print-config", "--only-non-defaults"},
            runner::ltx2::run);
    if (!KINOMTL_EXPECT(preview.status == 0,
                        "a saved image run previews its refine: " + preview.err)) {
        return;
    }
    const text::Value settings = text::from_toml(text::parse_toml(preview.out));
    const auto* images = settings.find("images");
    KINOMTL_EXPECT(images != nullptr && images->items().size() == 1 &&
                       images->items().at(0).find("stage2_strength")->as_real() == 0.25 &&
                       settings.find("reference_image")->as_string() == "old-guide.png" &&
                       settings.find("reference_image_strength")->as_real() == 0.5 &&
                       settings.find("reference_attention_bias")->items().at(1).as_real() == -3.0,
                   "the restart keeps the legacy shorthand and edits the image's refine strength");

    const fs::path replay = work / "replay.toml";
    std::ofstream(replay) << preview.out;
    const Run again =
        run(work, logs, {"--config", replay.native(), "--print-config", "--only-non-defaults"},
            runner::ltx2::run);
    KINOMTL_EXPECT(
        again.status == 0 && text::from_toml(text::parse_toml(again.out)) == settings,
        "the saved image restart configuration reads back without duplicating the guide");

    for (const auto& [flag, value] : {std::pair{"--set", "images[0].each_chunk=true"},
                                      std::pair{"--reference-image-strength", "0.25"},
                                      std::pair{"--reference-attention-bias", "4,-3"}}) {
        const std::vector<std::string_view> arguments{
            "--restart", source.native(), "--restart-from", "stage-2", "--print-config", flag,
            value};
        KINOMTL_EXPECT(test::thrown([&] {
                           (void)runner::ltx2::run(arguments, nullptr);
                       }).contains("images belongs to an earlier stage"),
                       "a refine locks both image scope and the shorthand the draft already used");
    }
}

void check_auto_duration_text_warning(const test::TemporaryDirectory& work, const fs::path& logs) {
    const fs::path transformer = work.path / "transformer.safetensors";
    const fs::path vae = work.path / "diffusion_vae.safetensors";
    const fs::path station = work.path / "ltx23_text.safetensors";
    const test::LtxSizes sizes{256, 2, 1024, 128, 2, 512, 128, 256, 2};
    test::write_checkpoint(transformer, test::ltx_entries(sizes, false, true), 2026);
    test::diffusion_vae::write_model(vae, 7, {}, sizes.latent);
    const test::DurationHeadFixture head =
        test::make_duration_head({sizes.video, sizes.audio, 32, 4, 24}, 11);
    const fs::path head_file = test::write_duration_head(
        work, "head.safetensors", test::duration_tensors(head, "duration_head."));
    constexpr std::int64_t rows = 9;
    const std::vector<_Float16> video(static_cast<std::size_t>(rows * sizes.video), 0.5f);
    const std::vector<_Float16> audio(static_cast<std::size_t>(rows * sizes.audio), 0.5f);
    const auto encoding = [](std::span<const _Float16> values, std::int64_t width) {
        const std::int64_t shape[] = {rows, width};
        return runtime::TensorView::dense(runtime::DType::f16, shape, 0,
                                          runtime::HostBytes(std::as_bytes(values)));
    };
    ltx2::write_text_station(station, nullptr, encoding(video, sizes.video),
                             encoding(audio, sizes.audio), "a paper boat",
                             ltx2::ModelGeneration::ltx23, {});

    const std::vector<std::string_view> arguments{"--hf-home",
                                                  work.path.native(),
                                                  "--transformer-path",
                                                  transformer.native(),
                                                  "--video-vae",
                                                  "diffusion",
                                                  "--video-vae-path",
                                                  vae.native(),
                                                  "--text-conditioning",
                                                  station.native(),
                                                  "--auto-duration",
                                                  "--duration-head-path",
                                                  head_file.native(),
                                                  "--auto-duration-min",
                                                  "0.375",
                                                  "--auto-duration-max",
                                                  "0.375",
                                                  "--width",
                                                  "64",
                                                  "--height",
                                                  "64",
                                                  "--fps",
                                                  "24",
                                                  "--stages",
                                                  "1",
                                                  "--stage1-sigmas",
                                                  "1,0",
                                                  "--rank26",
                                                  "off",
                                                  "--no-generate-audio",
                                                  "--output",
                                                  "duration.mp4"};
    const Run made = run(work.path, logs, arguments, runner::ltx2::run);
    const std::size_t predicted = made.err.find("LTX-2: predict duration");
    const std::size_t reused = made.err.find("LTX-2: shared text conditioning");
    KINOMTL_EXPECT(made.status == 0 && fs::is_regular_file(work.path / "duration.mp4") &&
                       predicted < reused && reused != std::string::npos,
                   "generation uses the text kept by the duration predictor:\n" + made.err);
    const std::string warning = "Warning: " + station.string() +
                                ": this text station was encoded for LTX-2.3, not "
                                "LTX-2.5; LTX-2.5 follows LTX-2.3's text poorly";
    const std::size_t warned = made.err.find(warning);
    KINOMTL_EXPECT(
        warned < predicted && made.err.find(warning, warned + warning.size()) == std::string::npos,
        "the console warns about the station once, before predicting:\n" + made.err);
}

}  // namespace

int main() {
    return test::run("config_command", [] {
        const test::TemporaryDirectory work;
        const test::TemporaryDirectory logs;
        check_init(work.path, logs.path);
        check_inspect(work.path, logs.path);
        check_arguments(work.path, logs.path);
        check_hdr_restart_preview(work.path, logs.path);
        const test::TemporaryDirectory dry_run;
        check_reference_video_dry_run(dry_run.path, logs.path);
        const test::TemporaryDirectory image_restart;
        check_image_restart(image_restart.path, logs.path);
        const test::TemporaryDirectory duration;
        check_auto_duration_text_warning(duration, logs.path);
    });
}
