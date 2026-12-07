// `kinomtl`'s configuration of an LTX-2 invocation (generate_config.hpp): a TOML file of options
// under the command line, each layer admitted with its options' types, limits, names and messages,
// then prepared by its layer rules (a prompt file read, seed against seeds, frames against
// duration, the output path against its directory, a generation against the model paths, save-all
// in its own layer, the tiling mode), then merged, the command line winning; the options that
// KinoMTL runs at one value accepted at it and refused otherwise; the effective configuration's
// sidecar; the known name suggested for an unknown one, and floats in the shortest spelling that
// reads back to the same double, which its messages and files use; several seeds, each a run of its
// own.
#include "config/generate_config.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "cli/generate_arguments.hpp"
#include "cli/generate_help.hpp"
#include "config/admission.hpp"
#include "config/ltx2/adapter_records.hpp"
#include "config/ltx2/binding.hpp"
#include "config/ltx2/draft.hpp"
#include "config/ltx2/options.hpp"
#include "config/ltx2/refiner.hpp"
#include "config/ltx2/resolved_config.hpp"
#include "config/ltx2/restart.hpp"
#include "config/ltx2/stage_adapters.hpp"
#include "config/model.hpp"
#include "config/prompt_source.hpp"
#include "config/restart.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/onset.hpp"
#include "kinomtl/sampling.hpp"
#include "kinomtl/text/close_match.hpp"
#include "kinomtl/text/json.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/unicode.hpp"
#include "kinomtl/text/write.hpp"
#include "kinomtl/video_file.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;

struct Composed {
    std::string error;  // the message, or empty
    config::GenerateConfiguration configuration;
    config::ltx2::GenerateOptions options;  // the configuration bound, as LTX-2's command binds it
};

// Composes `arguments` under the TOML `document` as --config FILE (none when empty), its
// messages naming the file "c.toml" as given, from the directory that holds it.
Composed compose(const fs::path& dir, const std::string& document,
                 std::vector<std::string> arguments) {
    std::vector<std::string> args;
    if (!document.empty()) {
        std::ofstream(dir / "c.toml", std::ios::binary) << document;
        args = {"--config", "c.toml"};
    }
    args.insert(args.end(), arguments.begin(), arguments.end());
    const std::vector<std::string_view> views(args.begin(), args.end());
    const fs::path previous = fs::current_path();
    fs::current_path(dir);
    Composed out;
    try {
        out.configuration = cli::compose_generate(views);
        out.options = config::ltx2::bind_options(out.configuration);
    } catch (const Error& error) {
        out.error = error.what();
    }
    fs::current_path(previous);
    return out;
}

text::Value saved_configuration(const Composed& composed) {
    return config::ltx2::run_configuration(
        composed.configuration,
        config::ltx2::effective_record(composed.configuration, composed.options, "v.mp4",
                                       ltx2::ModelGeneration::ltx23),
        composed.options);
}

void check_messages(const fs::path& dir) {
    const std::pair<std::string, std::string> cases[] = {
        {"foo = 1", "c.toml: foo names no option"},
        {"widht = 768", "c.toml: widht names no option; did you mean width?"},
        {"vae_tilng = \"auto\"", "c.toml: vae_tilng names no option; did you mean vae_tiling?"},
        {"[generate]\nwidth = 768",
         "c.toml: generate is a table, and every option is a top-level key"},
        {"width = 768.0", "c.toml: width takes an integer of at least 1, not 768.0"},
        {"width = true", "c.toml: width takes an integer of at least 1, not true"},
        {"width = \"768\"", "c.toml: width takes an integer of at least 1, not \"768\""},
        {"width = 1979-05-27", "c.toml: width takes an integer of at least 1, not a date"},
        {"width = 100",
         "c.toml: width takes a multiple of 32 for one stage or 64 for two, not 100"},
        {"stages = 1\nheight = 543",
         "c.toml: height takes a multiple of 32 for one stage or 64 for two, not 543"},
        {"height = 544",
         "a two-stage run needs width and height to be multiples of 64 because "
         "stage 1 runs at half size (got 1024 x 544)"},
        {"stages = 2\nwidth = 1440\nstop_after = \"stage-1\"",
         "a two-stage run needs width and height to be multiples of 64 because "
         "stage 1 runs at half size (got 1440 x 576)"},
        {"frames = 120",
         "c.toml: frames takes one more than a multiple of 8, such as 121, not 120"},
        {"frames = 0", "c.toml: frames takes an integer of at least 1, not 0"},
        {"fps = inf",
         "c.toml: fps takes a finite number greater than 0 or a fraction such as \"24000/1001\", "
         "not inf"},
        {"fps = \"24 fps\"",
         "c.toml: fps takes a finite number greater than 0 or a fraction such as \"24000/1001\", "
         "not \"24 fps\""},
        {"output = 5", "c.toml: output takes a path ending in .m4a or .mp4, not 5"},
        {"duration = 0", "c.toml: duration takes a finite number greater than 0, not 0"},
        {"generate_audio = 1", "c.toml: generate_audio takes true or false, not 1"},
        {"noise_stream = \"MLX\"",
         "c.toml: noise_stream takes \"mlx\" or \"torch-mps\", not \"MLX\""},
        {"model_generation = 2.3", "c.toml: model_generation takes \"2.3\" or \"2.5\", not 2.3"},
        {"model_generation = \"2.4\"",
         "c.toml: model_generation takes \"2.3\" or \"2.5\", not \"2.4\""},
        {"encode_quality = 2", "c.toml: encode_quality takes a number from 0 to 1, not 2"},
        {"output = \"a.mov\"", "c.toml: output takes a path ending in .m4a or .mp4, not \"a.mov\""},
        // The final filename's extension, in any ASCII case; a directory has none.
        {"output = \"a.MP4\"", ""},
        {"output = \"a..mp4\"", ""},
        {"output = \"out/a.mp4/\"",
         "c.toml: output takes a path ending in .m4a or .mp4, not \"out/a.mp4/\""},
        {"output = \".mp4\"", "c.toml: output takes a path ending in .m4a or .mp4, not \".mp4\""},
        {"output = \"out/..mp4\"", ""},
        {"output = \"a.mp4.\"",
         "c.toml: output takes a path ending in .m4a or .mp4, not \"a.mp4.\""},
        {"text_conditioning = \"\"", "c.toml: text_conditioning takes a path, not \"\""},
        // A leading ~ that would stay as given names a folder beginning with ~ here; ./~ does.
        {"output_dir = \"~nosuchuser/x\"",
         "c.toml: output_dir takes a path whose leading ~ expands, ~ or ~/ with HOME set, not "
         "\"~nosuchuser/x\"; ./~nosuchuser/x names a file or folder beginning with ~"},
        {"output_dir = \"./~nosuchuser/x\"", ""},
        {"images = [{ path = \"~nosuchuser/a.png\" }]",
         "c.toml: images[0].path takes a path whose leading ~ expands, ~ or ~/ with HOME set, "
         "not \"~nosuchuser/a.png\"; ./~nosuchuser/a.png names a file or folder beginning with ~"},
        {"adapters = [{ path = \"~nosuchuser/a.safetensors\" }]",
         "c.toml: adapters[0].path takes a path whose leading ~ expands, ~ or ~/ with HOME set, "
         "not \"~nosuchuser/a.safetensors\"; ./~nosuchuser/a.safetensors names a file or folder "
         "beginning with ~"},
        {"seed = -1", "c.toml: seed takes an integer from 0 to 18446744073709551615, not -1"},
        {"seed = 18446744073709551616",
         "c.toml: seed takes an integer from 0 to 18446744073709551615, not "
         "18446744073709551616"},
        {"seed = \"0x10\"",
         "c.toml: seed takes an integer from 0 to 18446744073709551615, not \"0x10\""},
        {"seed = 1.0", "c.toml: seed takes an integer from 0 to 18446744073709551615, not 1.0"},
        {"seeds = []", "c.toml: seeds takes an array of at least one seed, not []"},
        {"seed = 1\nseeds = [2]", "c.toml: seed and seeds are mutually exclusive"},
        {"frames = 49\nduration = 2",
         "c.toml: frames and duration cannot be combined in the same configuration layer"},
        {"vae_tiling = \"auto\"\nvae_temporal_tile_frames = 64",
         "c.toml: a tile size needs vae_tiling = \"custom\""},
        {"vae_temporal_tile_frames = 12",
         "c.toml: vae_temporal_tile_frames takes 0, or a multiple of 8 of at least 16, not 12"},
        {"images = [{ path = \"a.png\", strenght = 1 }]",
         "c.toml: images[0] has no member strenght; did you mean strength?"},
        {"images = [{ frame_index = \"last\" }]", "c.toml: images[0] needs path"},
        {"images = [{ path = \"a.png\", frame_index = -1.5 }]",
         "c.toml: images[0].frame_index takes \"first\", \"last\" or a signed frame number, "
         "not -1.5"},
        {"images = [{ path = \"a.png\", strength = 2 }]",
         "c.toml: images[0].strength takes a number from 0 to 1, not 2"},
        {"stage1_sigmas = [1, \"a\"]", "c.toml: stage1_sigmas[1] takes a finite number, not \"a\""},
        {"audio_onset_trim = \"soon\"",
         "c.toml: audio_onset_trim takes \"auto\", \"off\", \"none\" or milliseconds of at least "
         "0, not \"soon\""},
        {"prompt = \"a\"\nprompt_unconditional = true",
         "prompt_unconditional cannot be combined with prompt or prompt_file"},
        {"stages = 1\nstop_after = \"stage-1\"",
         "stages 1 runs stage 1 alone at the output size, and stop_after stage-1 makes a draft of "
         "it at half size: a run is one or the other"},
        {"model = 5", "c.toml: model takes \"ltx2\", not 5"},
        {"model = \"ltx3\"", "c.toml: model takes \"ltx2\", not \"ltx3\""},
        {"[generate\n",
         "invalid TOML in c.toml: expected ] to close the table header (at line 1, column 10)"},
        {"width = 768\nwidth = 512",
         "invalid TOML in c.toml: width is defined twice (at line 2, column 1)"},
        {"noise_stream = mlx",
         "invalid TOML in c.toml: expected a value; a string takes quotes (at line 1, column 16)"},
    };
    for (const auto& [document, message] : cases) {
        const Composed c = compose(dir, document, {});
        KINOMTL_EXPECT(c.error == message,
                       "the document " + document + " gives " + c.error + ", not " + message);
    }
    // A prompt file and a prompt in one layer; a missing prompt file still fails under a higher
    // layer's prompt, each layer admitted before precedence.
    KINOMTL_EXPECT(compose(dir, "prompt = \"a\"\nprompt_file = \"p.txt\"", {}).error ==
                       "c.toml: prompt and prompt_file cannot both be set in the same layer",
                   "a prompt and a prompt file in one layer");
    KINOMTL_EXPECT(compose(dir, "prompt_file = \"missing.txt\"", {"--prompt", "b"}).error ==
                       "c.toml: no prompt file at missing.txt",
                   "a lower layer's missing prompt file fails under a higher prompt");
    std::ofstream(dir / "empty.txt") << "  \n";
    KINOMTL_EXPECT(compose(dir, "", {"--prompt-file", "empty.txt"}).error ==
                       "command line: prompt file must contain nonempty text without NUL "
                       "characters: empty.txt",
                   "an empty prompt file");
}

// The options KinoMTL runs at one value, the shared json among them.
void check_support(const fs::path& dir) {
    KINOMTL_EXPECT(compose(dir,
                           "json = false\n"
                           "stage1_sparse_attention = \"dense\"\nadapters = []\n"
                           "video_vae = \"conv\"",
                           {})
                       .error.empty(),
                   "the fixed options at KinoMTL's values");
    KINOMTL_EXPECT(compose(dir, "json = true", {}).error ==
                       "c.toml: json = true is not implemented: KinoMTL prints no JSON; it takes "
                       "false",
                   "a fixed option at another value, refused by name with its reason");
    const std::vector<std::uint64_t> one_two = {1, 2};
    KINOMTL_EXPECT(compose(dir, "", {"--seed", "1,2"}).options.seeds == one_two,
                   "two seeds on the command line, between commas, set seeds");
    KINOMTL_EXPECT(compose(dir, "", {"--seeds", "5"}).options.seed == 5,
                   "one seed through --seeds is the seed");
    // A layer tape is one run's: several seeds would share its directory.
    const std::vector<std::string> tape = {"--layer-tap", "t", "--rank26", "projections"};
    const auto taped = [&](std::vector<std::string> seeds) {
        seeds.insert(seeds.begin(), tape.begin(), tape.end());
        return compose(dir, "", seeds).error;
    };
    KINOMTL_EXPECT(taped({"--seeds", "1,2,3"}) ==
                       "layer_tap writes one run's tape into a directory that must hold none, and "
                       "seeds lists 3 seeds, a run each: tape each seed in a run of its own, or "
                       "leave layer_tap out",
                   "a layer tape of several seeds: " + taped({"--seeds", "1,2,3"}));
    KINOMTL_EXPECT(taped({"--seeds", "7"}).empty() && taped({"--seed", "7"}).empty(),
                   "a layer tape of one seed");
    KINOMTL_EXPECT(compose(dir, "seeds = [1, 2]",
                           {"--layer-tap", "t", "--rank26", "projections", "--seed", "7"})
                       .error.empty(),
                   "a layer tape of one seed over a lower layer's seeds");
    const std::string missing = (dir / "missing.json").string();
    KINOMTL_EXPECT(
        compose(dir, "", {"--restart", "missing.json"}).error ==
            "restart: cannot read restart run " + missing + ": No such file or directory",
        "a restart's missing run");
    KINOMTL_EXPECT(compose(dir, "", {"--restart-from", "decode"}).error ==
                       "invocation: restart, the run log a restart reads, is not given; "
                       "restart_from was set by command line",
                   "a restart stage without its run");
    // KinoMTL refuses what the run would use, after the configuration's rules have passed: a lower
    // layer's value that a higher one replaces is not refused.
    KINOMTL_EXPECT(compose(dir, "json = true", {"--no-json"}).error.empty(),
                   "a lower layer's JSON, replaced");
    KINOMTL_EXPECT(compose(dir, "seeds = [1, 2]", {"--seed", "5"}).options.seed == 5,
                   "a lower layer's seeds, cleared by a higher seed");
    const Composed automatic = compose(dir, "auto_duration = true", {});
    KINOMTL_EXPECT(automatic.error.empty() && automatic.options.auto_duration &&
                       automatic.options.frames == 0 &&
                       automatic.options.auto_duration_min == 1.0 &&
                       automatic.options.auto_duration_max == 30.0,
                   "automatic duration, which its layer rule turns into cleared frames, within "
                   "the default bounds: " +
                       automatic.error);
    const Composed lower = compose(dir, "auto_duration = true", {"--frames", "97"});
    KINOMTL_EXPECT(lower.options.frames == 97 && !lower.options.auto_duration,
                   "a lower layer's automatic duration under a higher frame count");
    // A higher explicit false over a lower automatic duration puts the frames back at their
    // default, printed so; beside frames in its own layer those win, and over frames it is no
    // change.
    const Composed off = compose(dir, "auto_duration = true", {"--no-auto-duration"});
    const Composed set_off = compose(dir, "auto_duration = true", {"--set", "auto_duration=false"});
    const auto defaulted = [](const Composed& c) {
        return c.error.empty() && !c.options.auto_duration && c.options.frames == 121;
    };
    KINOMTL_EXPECT(defaulted(off) && defaulted(set_off),
                   "--no-auto-duration and --set auto_duration=false over a lower automatic "
                   "duration: " +
                       off.error + set_off.error);
    const std::string off_printed = config::configuration_text(off.configuration);
    KINOMTL_EXPECT(off_printed.contains("\nframes = 121\n") &&
                       !off_printed.contains("auto_duration = true") &&
                       defaulted(compose(dir, off_printed, {})),
                   "the default frames printed, which read back to the same run:\n" + off_printed);
    KINOMTL_EXPECT(compose(dir, "auto_duration = true", {"--no-auto-duration", "--frames", "97"})
                               .options.frames == 97 &&
                       compose(dir, "frames = 49", {"--no-auto-duration"}).options.frames == 49,
                   "an explicit false beside frames in its layer, and over a lower layer's frames");
    const Composed line =
        compose(dir, "frames = 49",
                {"--auto-duration", "--auto-duration-max", "8", "--auto-duration-min", "2"});
    KINOMTL_EXPECT(line.error.empty() && line.options.auto_duration && line.options.frames == 0 &&
                       line.options.auto_duration_min == 2.0 &&
                       line.options.auto_duration_max == 8.0,
                   "automatic duration on the command line over a file's frames, within its "
                   "bounds: " +
                       line.error);
    KINOMTL_EXPECT(
        compose(dir, "",
                {"--auto-duration", "--auto-duration-min", "5", "--auto-duration-max", "2"})
                .error == "auto_duration_max, 2.0, is shorter than auto_duration_min, 5.0",
        "bounds out of order are refused");
    const Composed inactive = compose(dir, "auto_duration_max = 8.0", {"--frames", "49"});
    KINOMTL_EXPECT(inactive.error.empty() && !inactive.options.auto_duration &&
                       inactive.options.frames == 49 &&
                       inactive.configuration.effective.find("auto_duration_max") == nullptr,
                   "bounds under given frames, which the run ignores, are left out");
    KINOMTL_EXPECT(compose(dir, "", {"--model", "ltx2", "--json"}).error ==
                       "command line: json = true is not implemented: KinoMTL prints no JSON; it "
                       "takes false",
                   "--json, a fixed option on the command line");
}

// The starter that config init writes (starter_configuration), from LTX-2's declarations: its run
// line naming the command given; every option KinoMTL runs and no other, each with its help, what
// it takes, its default and its variable; composed, the model and the prompt the values it sets;
// and each option's line, uncommented alone, composed, or refused for what one line cannot give: a
// prompt beside the starter's, a dry run's lack of one, a restart's run log.
void check_starter(const fs::path& dir) {
    const config::Model& model = config::model_named("ltx2");
    const std::string starter = config::starter_configuration(model, "kinomtl --config c.toml");
    KINOMTL_EXPECT(starter.starts_with("# A KinoMTL configuration for LTX-2. Run it with:\n#\n"
                                       "#   kinomtl --config c.toml\n#\n"),
                   "the run line names kinomtl and the file");
    const Composed composed = compose(dir, starter, {});
    KINOMTL_EXPECT(composed.error.empty() && config::resolve_prompt(composed.options.prompt) ==
                                                 "Describe your video here.",
                   "the starter composes, its prompt set: " + composed.error);
    for (const config::GenerateField& f : model.fields()) {
        const bool listed = starter.find("\n# " + f.path + " = ") != std::string::npos ||
                            starter.find("\n" + f.path + " = ") != std::string::npos;
        KINOMTL_EXPECT(listed == (f.support == config::FieldSupport::runs),
                       f.path + (listed ? " is in the starter" : " is not in the starter"));
    }
    KINOMTL_EXPECT(starter.find("\n# the seed, an unsigned 64-bit integer (default 42).\n#\n"
                                "# Takes: an integer from 0 to 18446744073709551615.\n"
                                "# Default: 42.\n# Variable: KINOMTL_LTX2_SEED.\n# seed = 42\n") !=
                       std::string::npos,
                   "an option's help, what it takes, its default and variable, then its line");
    KINOMTL_EXPECT(starter.find("\n# Default: unset.\n# Variable: KINOMTL_OUTPUT.\n"
                                "# output = \"renders/clip.mp4\"\n") != std::string::npos &&
                       starter.find("\n# Default: false.\n# Variable: "
                                    "KINOMTL_LTX2_PROMPT_UNCONDITIONAL.\n"
                                    "# prompt_unconditional = true\n") != std::string::npos,
                   "an option without a default at its example, a switch at its other value");
    // Each commented line uncommented alone.
    std::map<std::string, std::string> refused = {
        {"prompt_file", "c.toml: prompt and prompt_file cannot both be set in the same layer"},
        {"prompt_unconditional",
         "prompt_unconditional cannot be combined with prompt or prompt_file"},
        {"dry_run", "Resource-only operations cannot be combined with generation or restart"},
        {"restart", "restart: cannot read restart run " + (dir / "renders/clip_run.json").string() +
                        ": No such file or directory"},
        {"restart_from",
         "c.toml: restart, the run log a restart reads, is not given; restart_from "
         "was set by c.toml"},
        {"latent_stage",
         "c.toml: restart, the run log a restart reads, is not given; latent_stage "
         "was set by c.toml"},
        {"stage2_start",
         "c.toml: restart, the run log a restart reads, is not given; stage2_start was set by "
         "c.toml"},
        {"restart_latents",
         "c.toml: restart, the run log a restart reads, is not given; "
         "restart_latents was set by c.toml"},
        {"hdr",
         "LTX-2.5 native HDR is image-to-video from an EXR on frame 0, which sets the ACEScct "
         "working signal; a run from a prompt alone stays SDR"},
        {"save_hdr_heic_frames", "save_hdr_heic_frames writes an HDR run's frames; it needs --hdr"},
        {"hdr_reference", "hdr_reference requires an explicit HDR output mode"},
        {"hdr_reference_strength", "hdr_reference_strength needs hdr_reference"},
        {"hdr_reference_fit", "hdr_reference_fit needs hdr_reference"},
        {"reference_video_strength", "reference_video_strength needs reference_video"},
        {"reference_video_fit", "reference_video_fit needs reference_video"},
        {"reference_video_filter", "reference_video_filter needs reference_video"},
        {"reference_video_stage", "reference_video_stage needs reference_video"},
        {"frozen_video_fit", "frozen_video_fit needs frozen_video"},
    };
    // Adapter-dependent options need a selection when uncommented on the distilled recipes.
    for (const char* stage : {"draft", "refiner"}) {
        const std::string selector = std::string(stage) + "_adapter";
        refused[selector] = selector +
                            " takes a known adapter keyword such as sol25 on a distilled " + stage +
                            ". Select an adapter-backed recipe to choose a file";
        for (const char* suffix :
             {"_strength", "_adapter_step_strengths", "_adapter_sigma_window"}) {
            const std::string option = std::string(stage) + suffix;
            refused[option] = option + " needs a stage adapter. Select one with " + selector +
                              " or an adapter-backed recipe";
        }
    }
    refused["draft_noise"] =
        "draft_noise needs a stage adapter. Select one with draft_adapter or an adapter-backed "
        "recipe";
    // AdaIN's target alone, which only auto reads, and its region window alone, which region levels
    // at 0 leave out.
    refused["adain_target"] =
        "adain_target sets what adain auto lands the final at, and adain is 1 (the default): give "
        "adain = \"auto\" (--adain auto), or leave adain_target out";
    refused["adain_region_window"] =
        "adain_region_window shapes the region levels, and adain_region is 0, which leaves them "
        "out: give adain_region above 0, or leave adain_region_window out";
    // Anchored's options alone, which only adain anchored reads.
    for (const char* option : {"adain_detail", "adain_background", "adain_fallback"}) {
        refused[option] = std::string(option) +
                          " shapes adain anchored's texture push, and adain is 1 (the default): "
                          "give adain = \"anchored\" (--adain anchored), or leave " +
                          option + " out";
    }
    // Temporal coherence's windows alone, which a strength of 0 leaves out, and its frames and
    // conditions alone, which both strengths at 0 do.
    for (const auto& [window, strength, stage] :
         {std::tuple{"draft_coherence_sigma_window", "draft_coherence", "draft"},
          std::tuple{"refiner_coherence_sigma_window", "refiner_coherence", "refine"}}) {
        refused[window] = std::string(window) + " picks the " + stage + " steps " + strength +
                          " applies at, and " + strength +
                          " is 0, which leaves the stage out: " + "give " + strength +
                          " above 0, or leave " + window + " out";
    }
    for (const char* option : {"coherence_frames", "coherence_conditions"}) {
        refused[option] = std::string(option) +
                          " shapes temporal coherence, and draft_coherence and refiner_coherence "
                          "are 0, which leave it out: give either above 0, or leave " +
                          option + " out";
    }
    // The layer tap alone, which the default rank-26 feed-forward cannot feed.
    refused["layer_tap"] =
        "layer_tap copies the video feed-forward's hidden rows, which its rank-26 products never "
        "hold, and rank26 is \"all\": give rank26 = \"projections\" or \"off\" (--rank26 "
        "projections), or leave layer_tap out";
    std::size_t lines = 0;
    for (std::size_t at = starter.find("\n# "); at != std::string::npos;
         at = starter.find("\n# ", at + 1)) {
        const std::size_t end = starter.find('\n', at + 1);
        const std::string line = starter.substr(at + 3, end - at - 3);
        const std::size_t equals = line.find(" = ");
        if (equals == std::string::npos || line.find(' ') != equals) {
            continue;  // a comment, not an option's line
        }
        ++lines;
        const std::string name = line.substr(0, equals);
        const std::string error =
            compose(dir, starter.substr(0, at + 1) + line + starter.substr(end), {}).error;
        const auto expected = refused.find(name);
        KINOMTL_EXPECT(error == (expected == refused.end() ? "" : expected->second),
                       name + " uncommented: " + (error.empty() ? "composed" : error));
    }
    const auto expected_lines = std::ranges::count_if(model.fields(), [](const auto& field) {
        return field.support == config::FieldSupport::runs && field.path != "model" &&
               field.starter.empty();
    });
    KINOMTL_EXPECT(lines == static_cast<std::size_t>(expected_lines),
                   "one commented assignment for each unset option the starter covers. Found " +
                       std::to_string(lines) + ", expected " + std::to_string(expected_lines));
}

void check_layers(const fs::path& dir) {
    const auto options = [&](const std::string& document, std::vector<std::string> args) {
        const Composed c = compose(dir, document, std::move(args));
        if (!c.error.empty()) {
            throw Error("unexpected refusal: " + c.error);
        }
        return c.options;
    };
    const config::ltx2::GenerateOptions file = options(
        "model = \"ltx2\"\nwidth = 768\nheight = 448\nframes = 97\nseed = \"42\"\n"
        "fps = 24\ngenerate_audio = false\nrank26 = \"feed-forward\"",
        {"--height", "576"});
    KINOMTL_EXPECT(file.width == 768 && file.height == 576 && file.frames == 97 &&
                       file.seed == 42 && file.fps.numerator == 24 && file.fps.denominator == 1 &&
                       !file.generate_audio && file.rank26_feed_forward && !file.rank26_projections,
                   "the file's values, a quoted seed, an integer rate, the command line winning");
    KINOMTL_EXPECT(options("seed = \"18446744073709551615\"", {}).seed == 18446744073709551615ULL,
                   "a seed past 63 bits, quoted");
    KINOMTL_EXPECT(options("fps = 23.976", {}).fps.numerator == 2997 &&
                       options("", {"--fps", "24000/1001"}).fps.denominator == 1001,
                   "a decimal rate exactly; a fraction on KinoMTL's command line");
    // frames against duration: a duration wins in the record; a higher frames clears it.
    KINOMTL_EXPECT(options("frames = 49", {"--duration", "5"}).frames == 121 &&
                       options("duration = 5", {"--frames", "97"}).frames == 97 &&
                       options("duration = 0.5\nfps = 24", {}).frames == 17,
                   "a duration's 8k + 1 frames, a higher frames clearing it");
    // The output path against its directory and prefix.
    const config::ltx2::GenerateOptions output =
        options("output = \"a.mp4\"", {"--output-dir", "d"});
    KINOMTL_EXPECT(output.output.empty() && output.output_dir == "d",
                   "a higher directory clears a lower path");
    const config::ltx2::GenerateOptions suffixed =
        options("output = \"renders/scene.mp4\"", {"--output-suffix", "take2"});
    KINOMTL_EXPECT(suffixed.output.empty() && suffixed.output_suffix == "take2" &&
                       options("output = \"a.mp4\"", {"--output-prefix", "p"}).output.empty(),
                   "a higher suffix or prefix clears a lower path, the name generated");
    // A generation clears the model paths its layer does not name.
    const config::ltx2::GenerateOptions model =
        options("weights_path = \"w\"\ntext_encoder_path = \"e\"", {"--model-generation", "2.3"});
    KINOMTL_EXPECT(model.model.weights.empty() && model.model.text_encoder.empty() &&
                       model.model.generation == ltx2::ModelGeneration::ltx23,
                   "a higher generation clears the lower model paths");
    KINOMTL_EXPECT(
        options("weights_path = \"w\"", {"--transformer-path", "t"}).model.weights.empty(),
        "a split transformer clears a monolithic checkpoint");
    // save-all sets its sidecars in its own layer, where a higher clear of save-all does not reach.
    const config::ltx2::GenerateOptions all =
        options("save_all_sidecars = true", {"--no-save-all-sidecars"});
    KINOMTL_EXPECT(!all.save_all_sidecars && all.save_console_log.selected(false) &&
                       all.save_effective_config.selected(false) &&
                       !all.save_latents.selected(false),
                   "save-all's sidecars stay set in its layer");
    using kinomtl::ltx2::IntermediateDecode;
    KINOMTL_EXPECT(
        options("save_all_sidecars = true", {}).decode_intermediates == IntermediateDecode::off &&
            options("", {"--decode-intermediates", "video"}).decode_intermediates ==
                IntermediateDecode::video &&
            options("decode_intermediates = \"frames\"", {}).decode_intermediates ==
                IntermediateDecode::frames &&
            options("decode_intermediates = \"frames\"", {"--decode-intermediates", "both"})
                    .decode_intermediates == IntermediateDecode::both &&
            !compose(dir, "", {"--decode-intermediates", "png"}).error.empty(),
        "intermediate decoding is opt-in and accepts video, frames, or both");
    // A draft saves what a stage-2 restart finishes it from, unless its layer clears one.
    const config::ltx2::GenerateOptions draft = options("", {"--stop-after", "stage-1"});
    const config::ltx2::GenerateOptions cleared =
        options("", {"--stop-after", "stage-1", "--no-save-run-log"});
    KINOMTL_EXPECT(draft.stop_after_stage1 && draft.save_latents.selected(false) &&
                       draft.save_text_conditioning.selected(false) &&
                       draft.save_run_log.selected(false) && !options("", {}).stop_after_stage1 &&
                       cleared.save_latents.selected(false) &&
                       !cleared.save_run_log.selected(false),
                   "a draft turns on the stage-1 latents, the text station and the run log");
    KINOMTL_EXPECT(options("", {"--stages", "1"}).stages == 1 && !options("", {}).stages,
                   "--stages runs one stage or two, unset until the generation resolves it");
    const auto single = options("width = 960\nheight = 544", {"--stages", "1"});
    KINOMTL_EXPECT(single.width == 960 && single.height == 544 && single.stages == 1,
                   "a higher layer selects one full-size stage on the 32-pixel grid");
    KINOMTL_EXPECT(options("width = 1440", {"--frozen-video", "clip.mp4"}).width == 1440,
                   "a frozen video uses the single-stage grid with its stage count left out");
    // The tiling mode: a higher auto drops a lower tile size.
    ltx2::VideoDecodeOptions tiling;
    options("vae_temporal_tile_frames = 64", {"--vae-tiling", "auto"}).vae_tiling.apply(tiling);
    KINOMTL_EXPECT(!tiling.tile_frames, "a higher auto drops a lower tile size");
    // A higher explicit chunked = false turns a lower layer's chunk layout off, printed so; a
    // layout beside chunked = false in one layer, as an effective configuration writes them,
    // still chunks the run; a higher layout chunks over a lower false; --chunked keeps a lower
    // layout. A chunked run records chunked = true, whatever chunked it.
    const std::string layout = "chunk_frames = 113\nchunk_carry_frames = 17\n";
    KINOMTL_EXPECT(!options(layout, {"--frames", "241", "--no-chunked"}).chunks &&
                       !options(layout, {"--frames", "241", "--set", "chunked=false"}).chunks,
                   "--no-chunked and --set chunked=false turn a file's chunk layout off");
    const Composed unchunked = compose(dir, layout, {"--frames", "241", "--no-chunked"});
    const std::string unchunked_printed = config::configuration_text(unchunked.configuration);
    KINOMTL_EXPECT(
        unchunked_printed.contains("\nchunked = false\n") &&
            !unchunked_printed.contains("\nchunk_frames") &&
            !compose(dir, unchunked_printed, {}).options.chunks,
        "the layout turned off printed so, which reads back as one pass:\n" + unchunked_printed);
    const config::ltx2::GenerateOptions written = options("chunked = false\n" + layout, {});
    KINOMTL_EXPECT(written.chunks && written.chunks->frames == 113 &&
                       written.chunks->carry_frames == 17 &&
                       options("chunked = false", {"--chunk-frames", "113"}).chunks &&
                       options(layout, {"--chunked"}).chunks->frames == 113,
                   "a layout beside chunked = false in one layer, a higher layout over a lower "
                   "false, and --chunked over a lower layout chunk the run");
    const Composed laid = compose(dir, layout, {"--frames", "241"});
    const text::Value laid_saved = saved_configuration(laid);
    const text::Value* laid_chunked = laid_saved.find("chunked");
    KINOMTL_EXPECT(config::ltx2::effective_config(laid.configuration, laid.options, "/out/l.mp4",
                                                  ltx2::ModelGeneration::ltx23)
                           .contains("\nchunked = true\n") &&
                       laid_chunked != nullptr && laid_chunked->as_bool(),
                   "a run its layout chunked records chunked = true");
    // Images: the command line's replace the file's; members as given.
    const config::ltx2::GenerateOptions images = options(
        "images = [{ path = \"a.png\", frame_index = 120, strength = 0.5 }, { path = \"b.png\" }]",
        {});
    KINOMTL_EXPECT(images.images.size() == 2 && images.images[0].frame_index == "120" &&
                       images.images[0].strength == 0.5 && images.images[1].frame_index == "first",
                   "the file's image records, an integer frame as its string");
    const config::ltx2::GenerateOptions replaced = options(
        "images = [{ path = \"a.png\" }, { path = \"b.png\" }]", {"--image", "c.png@last:0.5"});
    KINOMTL_EXPECT(replaced.images.size() == 1 && replaced.images[0].path == "c.png" &&
                       replaced.images[0].frame_index == "last",
                   "the command line's images replace the file's");
    // A prompt from a file in a higher layer over a lower prompt.
    std::ofstream(dir / "p.txt") << "from a file\n";
    KINOMTL_EXPECT(
        *options("prompt = \"from toml\"", {"--prompt-file", "p.txt"}).prompt.text == "from a file",
        "a higher prompt file over a lower prompt");
    KINOMTL_EXPECT(options("audio_onset_trim = 120", {}).onset.describe() ==
                       OnsetTrim::parse("120").describe(),
                   "an onset trim as a TOML integer");
    KINOMTL_EXPECT(
        options("first_frame_marker = \"always\"\noutput_suffix = \"take\"", {}).mark_first_frame,
        "options of KinoMTL's own in a file, as any other");
    KINOMTL_EXPECT(options("auto_duration = false", {}).frames == 121,
                   "auto_duration = false, consumed");
    const auto scheduled =
        options("stage1_sigmas = [1, 0.725, 0]", {"--stage2-sigmas", "0.5,0.25,0"});
    const std::vector<double> stage1 = {1.0, 0.725, 0.0};
    const std::vector<double> stage2 = {0.5, 0.25, 0.0};
    KINOMTL_EXPECT(scheduled.stage1_sigmas == stage1 && scheduled.stage2_sigmas == stage2 &&
                       options("", {}).stage1_sigmas.empty(),
                   "each stage's schedule, from a file and the command line; none by default");
    // A two-step draft brings its two-step stage 1, against which stage 1's sparse attention
    // resolves its steps; a given schedule wins, and stage 2 keeps the distilled one.
    const std::vector<double> two_step = {1.0, 0.909375, 0.0};
    const auto stepped =
        options("", {"--draft-steps", "2", "--stage1-sparse-attention", "1,dense"});
    KINOMTL_EXPECT(stepped.stage1_sigmas == two_step && stepped.stage2_sigmas.empty() &&
                       stepped.stage1_sparse_attention.taus ==
                           (std::vector<std::optional<double>>{1.0, std::nullopt}),
                   "the two-step schedule, and stage 1's sparse attention over its two steps");
    KINOMTL_EXPECT(
        options("stage1_sigmas = [1, 0.725, 0]", {"--draft-steps", "2"}).stage1_sigmas == stage1,
        "a given stage-1 schedule wins over the two-step one");
}

void check_reference_video_options(const fs::path& dir) {
    using config::ltx2::uses_reference_video;
    const Composed authored =
        compose(dir,
                "reference_video = \"guide.mov\"\nreference_video_strength = 0.625\n"
                "reference_video_fit = \"pad\"\nreference_video_stage = 1\n",
                {"--reference-video-stage", "2", "--stage2-sampler", "ancestral", "--image",
                 "end.png@last", "--reference-image", "subject.png", "--reference-video-filter",
                 "lanczos", "--print-config", "--only-non-defaults"});
    if (KINOMTL_EXPECT(authored.error.empty(), "the guide composes with image conditioning")) {
        const auto matches = [&](const Composed& run) {
            const auto& o = run.options;
            return run.error.empty() && o.reference_video &&
                   o.reference_video->path == fs::canonical(dir) / "guide.mov" &&
                   o.reference_video->strength == 0.625 &&
                   o.reference_video->fit == ltx2::ReferenceFit::pad &&
                   o.reference_video->filter == ltx2::ReferenceFilter::lanczos &&
                   !uses_reference_video(o, 1) && uses_reference_video(o, 2) && o.generate_audio &&
                   !o.frozen_audio && o.images.size() == 2 && o.images.back().each_chunk &&
                   o.stage2_sampler == config::ltx2::StageSampler::ancestral && !o.hdr &&
                   !o.model.hdr && !o.hdr_reference && !o.model.hdr_reference;
        };
        KINOMTL_EXPECT(
            matches(authored),
            "SDR guidance uses the CLI stage and keeps ordinary audio and sampler settings");
        const auto printed = compose(dir, config::configuration_text(authored.configuration), {});
        KINOMTL_EXPECT(matches(printed), "printed guide settings recompose: " + printed.error);
        const std::string effective = config::ltx2::effective_config(
            authored.configuration, authored.options, "render.mp4", ltx2::ModelGeneration::ltx23);
        const fs::path other = dir / "effective_reference";
        fs::create_directory(other);
        const auto replay = compose(other, effective, {});
        KINOMTL_EXPECT(
            matches(replay),
            "the effective file reopens the same guide from another folder: " + replay.error);
    }
    const Composed one =
        compose(dir, "",
                {"--reference-video", "guide.mov", "--stages", "1", "--frozen-audio", "guide.mov"});
    KINOMTL_EXPECT(one.error.empty() && uses_reference_video(one.options, 1) &&
                       one.options.reference_video->filter == ltx2::ReferenceFilter::bilinear &&
                       !uses_reference_video(one.options, 2) && one.options.frozen_audio &&
                       one.options.frozen_audio->path == "guide.mov",
                   "the default scope uses the one stage and accepts explicitly held audio");

    const std::vector<std::pair<std::vector<std::string>, std::string>> refused = {
        {{"--hdr", "ACESCCT", "--hdr-reference", "hdr.mov"}, "reference_video guides SDR"},
        {{"--no-generate-video"}, "a text-to-audio run"},
        {{"--frozen-video", "held.mov"}, "frozen_video holds the video fixed"},
        {{"--reference-video-strength", "1.1"}, "reference_video_strength"},
        {{"--reference-video-filter", "nearest"},
         "--reference-video-filter takes bilinear or lanczos"},
        {{"--reference-video-stage", "3"}, "reference_video_stage"},
        {{"--stages", "1", "--reference-video-stage", "2"}, "requires a two-stage run"},
    };
    for (const auto& [arguments, message] : refused) {
        const auto error = compose(dir, "reference_video = \"guide.mov\"", arguments).error;
        KINOMTL_EXPECT(error.contains(message),
                       "refusing " + text::join(arguments, " ") + ": " + error);
    }
}

void check_unified_image_config(const fs::path& dir) {
    const auto matches = [](const Composed& run) {
        const auto& images = run.options.images;
        return run.error.empty() && images.size() == 1 && images[0].path == "context.png" &&
               images[0].each_chunk && images[0].frame_index == "-2" &&
               images[0].attention_bias == std::vector<double>({-1.0, 3.5});
    };
    const Composed authored = compose(
        dir,
        "images = [{ path = \"context.png\", frame_index = -2, each_chunk = true, "
        "attention_bias = [0, 2.5] }]\n",
        {"--set", "images[0].attention_bias=[-1,3.5]", "--print-config", "--only-non-defaults"});
    if (KINOMTL_EXPECT(matches(authored),
                       "TOML and an indexed edit bind the image: " + authored.error)) {
        const auto printed = compose(dir, config::configuration_text(authored.configuration), {});
        KINOMTL_EXPECT(matches(printed), "printed image records recompose: " + printed.error);
        const auto effective = config::ltx2::effective_config(
            authored.configuration, authored.options, "render.mp4", ltx2::ModelGeneration::ltx25);
        const auto replay = compose(dir, effective, {});
        KINOMTL_EXPECT(matches(replay), "effective image records recompose: " + replay.error);
    }
    setenv("KINOMTL_LTX2_IMAGES",
           "[{path=\"context.png\",frame_index=\"-2\",each_chunk=true,attention_bias=[-1,3.5]}]",
           1);
    const auto environment = compose(dir, "", {});
    unsetenv("KINOMTL_LTX2_IMAGES");
    KINOMTL_EXPECT(matches(environment),
                   "the environment reads the same image array: " + environment.error);
    KINOMTL_EXPECT(
        compose(dir, "images = [{ path = \"a.png\", each_chunk = 1 }]", {})
                .error.contains("images[0].each_chunk takes true or false") &&
            compose(dir, "images = [{ path = \"a.png\", attention_bias = [0, inf] }]", {})
                .error.contains("images[0].attention_bias[1] takes a number from -128 to 128"),
        "TOML identifies a bad scope or bias item");
}

// The sidecar of an image-to-video run, its first and last frames on one image: its resolved
// configuration as dump_config writes it.
void check_effective(const fs::path& dir) {
    setenv("HF_HOME", "/hf", 1);
    const Composed c = compose(dir,
                               "model = \"ltx2\"\nmodel_generation = \"2.3\"\n"
                               "prompt = '''\nA paper boat drifts.\n'''\nwidth = 768\n"
                               "height = 576\nduration = 5\nseed = 42\ngenerate_audio = true\n"
                               "images = [\n  { path = \"/in/a.jpeg\", frame_index = \"first\" },\n"
                               "  { path = \"/in/a.jpeg\", frame_index = \"last\" },\n]\n"
                               "output_dir = \"/out\"\noutput_prefix = \"x\"\n"
                               "save_all_sidecars = true\n",
                               {"--noise-stream", "torch-mps"});
    KINOMTL_EXPECT(c.error.empty(), "the recipe composes: " + c.error);
    config::ltx2::GenerateOptions resolved = c.options;
    config::ltx2::resolve_stages(resolved, ltx2::ModelGeneration::ltx23);
    const std::string written = config::ltx2::effective_config(
        c.configuration, resolved, "/out/x_20261026_180831.mp4", ltx2::ModelGeneration::ltx23);
    const std::string expected = R"(model = "ltx2"
prompt = '''
A paper boat drifts.
'''
prompt_unconditional = false
prompt_weights = false
images = [{ path = "/in/a.jpeg", frame_index = "first" }, { path = "/in/a.jpeg", frame_index = "last" }]
first_frame_mode = "anchor"
first_frame_marker = "with-slots"
width = 768
height = 576
frames = 121
fps = 24.0
seed = 42
noise_stream = "torch-mps"
stages = 2
draft = "distilled"
draft_steps = 8
refiner = "distilled"
refiner_steps = "auto"
refiner_text = "auto"
refiner_audio = "auto"
stage1_sampler = "auto"
stage2_sampler = "auto"
generate_audio = true
generate_video = true
generated_keyframes = 0
stage1_sigmas = []
stage2_sigmas = []
stage1_sparse_attention = "dense"
stage2_sparse_attention = "dense"
stage1_dense_layers = "0"
stage2_dense_layers = "0"
sparse_attention_refinement = "routing"
vae_sharpen = 0.0
vae_sharpen_radius = 2.0
adapters = []
chunked = false
chunk_decode = "chunks"
chunk_exposure = "auto"
chunk_prompts = []
reference_image_strength = 1.0
reference_attention_bias = []
output_dir = "/out"
output_prefix = "x"
encode_quality = 0.65
audio_onset_trim = "auto"
save_run_log = true
save_console_log = true
save_effective_config = true
save_audio_sidecar = true
decode_intermediates = "off"
save_all_sidecars = true
model_generation = "2.3"
gemma_variant = "qat"
video_vae = "conv"
rank26 = "all"
stream_transformer = false
check_adapter_weights = true
hf_home = "/hf"
verbose = false
quiet = false
unknown_keys = "error"
json = false
profile_signposts = false
layer_tap_rows = 2048
dry_run = false
stop_after = "decode"
)";
    KINOMTL_EXPECT(written == expected, "the effective configuration as written:\n" + written);
    // Read back through --config, it composes the same run and writes itself again.
    const Composed again = compose(dir, written, {});
    KINOMTL_EXPECT(again.error.empty(), "the sidecar reads back: " + again.error);
    KINOMTL_EXPECT(again.options.stages == 2, "the sidecar gives the stages the run resolved");
    KINOMTL_EXPECT(config::ltx2::effective_config(again.configuration, again.options,
                                                  "/out/x_20261026_180831.mp4",
                                                  ltx2::ModelGeneration::ltx23) == expected,
                   "the sidecar, read back, writes itself");
    // A suffix keeps the directory and prefix from the saved generated name.
    const Composed take = compose(dir, written, {"--output-suffix", "take2"});
    KINOMTL_EXPECT(
        take.error.empty() && take.options.output.empty() && take.options.output_dir == "/out" &&
            take.options.output_prefix == "x" && take.options.output_suffix == "take2",
        "the sidecar read back with a suffix keeps its directory and prefix: " + take.error);
    // The refiner's noise preset only as given, so that a refined run's sidecar, read back, takes
    // a schedule of its own.
    const Composed refined = compose(dir, written, {"--refiner", "sol25"});
    const std::string refined_written = config::ltx2::effective_config(
        refined.configuration, refined.options, "/out/x.mp4", ltx2::ModelGeneration::ltx23);
    const Composed noised =
        compose(dir, written, {"--refiner", "sol25", "--refiner-noise", "high"});
    KINOMTL_EXPECT(!refined_written.contains("refiner_noise") &&
                       compose(dir, refined_written, {"--stage2-sigmas", "0.5,0"}).error.empty() &&
                       config::ltx2::effective_config(noised.configuration, noised.options,
                                                      "/out/x.mp4", ltx2::ModelGeneration::ltx23)
                           .contains("refiner_noise = \"high\"\n"),
                   "the noise preset written only as given, the sidecar then read back beside "
                   "another schedule");
    // A rate that is not whole written as its fraction, which reads back as the same rate, where
    // its float's long decimal, 29.97002997002997, would read back as another.
    const Composed ntsc = compose(dir, "", {"--fps", "30000/1001"});
    const std::string ntsc_written = config::ltx2::effective_config(
        ntsc.configuration, ntsc.options, "/out/n.mp4", ltx2::ModelGeneration::ltx23);
    const Composed ntsc_again = compose(dir, ntsc_written, {});
    KINOMTL_EXPECT(ntsc_written.contains("\nfps = \"30000/1001\"\n") && ntsc_again.error.empty() &&
                       ntsc_again.options.fps.numerator == 30000 &&
                       ntsc_again.options.fps.denominator == 1001,
                   "an NTSC rate written as its fraction, read back exactly: " + ntsc_again.error +
                       "\n" + ntsc_written);
}

// The command line's messages for a missing value, a value given to a flag, an unknown choice, with
// a close one suggested, an unknown option and a positional argument, each the first argument at
// fault; the bootstrap, the value grammars and record rules, and the order in which their errors
// arrive: every layer admitted before any layer rule.
void check_parsing_and_rules(const fs::path& dir) {
    const std::pair<std::vector<std::string>, std::string> lines[] = {
        {{"--width"}, "--width needs a value"},
        {{"--verbose=1"}, "--verbose takes no value"},
        {{"--stage1-sampler", "bogus"},
         "--stage1-sampler takes auto, deterministic or ancestral, not bogus"},
        {{"--noise-stream", "mlxx"},
         "--noise-stream takes mlx or torch-mps, not mlxx; did you mean mlx?"},
        {{"--bogus", "640", "--width", "768"}, "ltx2 has no option --bogus"},
        {{"--width", "768", "640", "extra"}, "ltx2 takes options only, not 640"},
        {{"--stage1-sigmas", "a"},
         "--stage1-sigmas: sigmas are numbers separated by commas, such as 1,0.75,0.5,0, not a"},
        {{"--stage1-sigmas", "1,+0.5,0"},
         "--stage1-sigmas: sigmas are numbers separated by commas, such as 1,0.75,0.5,0, not "
         "1,+0.5,0"},
        {{"--stage1-sparse-attention", "bogus"},
         "--stage1-sparse-attention: a step takes a finite tau or dense, not bogus"},
        {{"--config"}, "model selection: --config needs a value"},
    };
    for (const auto& [args, message] : lines) {
        const Composed c = compose(dir, "", args);
        KINOMTL_EXPECT(c.error == message, args.front() + " gives " + c.error);
    }
    const std::pair<std::pair<std::string, std::vector<std::string>>, std::string> documents[] = {
        {{"[generate\n", {"--width", "abc"}},
         "invalid TOML in c.toml: expected ] to close the table header (at line 1, column 10)"},
        {{"prompt_file = \"missing.txt\"", {"--width", "100"}},
         "command line: width takes a multiple of 32 for one stage or 64 for two, not 100"},
        {{"stage1_dense_layers = \"1,1\"", {}},
         "c.toml: stage1_dense_layers: dense layers repeat layer 1"},
        {{"restart_from = \"text\"", {}},
         "c.toml: restart_from takes \"decode\", \"stage-2\", \"audio\" or \"video\", not "
         "\"text\""},
        {{"vae_tiling = \"custom\"\nvae_temporal_tile_frames = 0", {}},
         "custom VAE tiling needs a temporal tile size"},
        {{"images = [{ path = \"a.png\" }, { path = \"b.png\", frame_index = \"0\" }]", {}},
         "image frame_index 0 is conditioned more than once: first and 0 both name frame 0"},
        {{"frames = 9\ngenerated_keyframes = 8", {}},
         "9 frames provide only 7 interior keyframe slots"},
        {{"profile_signpost_log = \"x.log\"", {}},
         "profile_signpost_log requires profile_signposts = true"},
        {{"audio_onset_trim = true", {}},
         "c.toml: audio_onset_trim takes \"auto\", \"off\", \"none\" or milliseconds of at least "
         "0, not true"},
    };
    for (const auto& [input, message] : documents) {
        const Composed c = compose(dir, input.first, input.second);
        KINOMTL_EXPECT(c.error == message, "the document " + input.first + " gives " + c.error);
    }
    KINOMTL_EXPECT(
        compose(dir,
                "stage1_sparse_attention = \"dense,dense,dense,dense,dense,dense,dense,dense\"", {})
            .error.empty(),
        "a schedule dense at every step is KinoMTL's dense");
}

// Variables set for one check and cleared after it.
struct Variables {
    std::vector<std::string> names;
    Variables(std::initializer_list<std::pair<const char*, const char*>> values) {
        for (const auto& [name, value] : values) {
            setenv(name, value, 1);
            names.emplace_back(name);
        }
    }
    Variables(const Variables&) = delete;
    Variables& operator=(const Variables&) = delete;
    ~Variables() {
        for (const std::string& name : names) {
            unsetenv(name.c_str());
        }
    }
};

void check_output_naming(const fs::path& dir) {
    const std::string legacy = R"(output = "renders/first.mp4"
output_dir = "renders"
output_prefix = "scene"
output_suffix = "take1"
)";
    const auto conflict = [](const Composed& c, std::string_view source, std::string_view field) {
        return c.error.starts_with(std::string(source) + ": ") &&
               c.error.contains("output conflicts with " + std::string(field));
    };
    KINOMTL_EXPECT(conflict(compose(dir, legacy, {"--seed", "7"}), "c.toml", "output_dir"),
                   "an unrelated flag leaves the legacy file's naming conflict unresolved");
    KINOMTL_EXPECT(conflict(compose(dir, "", {"--output", "v.mp4", "--output-suffix", "take2"}),
                            "command line", "output_suffix"),
                   "an exact CLI path and suffix conflict in one layer");
    KINOMTL_EXPECT(
        conflict(compose(dir, "", {"--set", "output='v.mp4'", "--set", "output_prefix='scene'"}),
                 "--set", "output_prefix"),
        "an exact path and prefix also conflict in the --set layer");
    {
        const Variables env({{"KINOMTL_OUTPUT", "env.mp4"}, {"KINOMTL_OUTPUT_DIR", "env"}});
        KINOMTL_EXPECT(conflict(compose(dir, "", {}), "environment", "output_dir"),
                       "an unresolved environment naming conflict is refused");
        const Composed exact = compose(dir, "output = \"file.mp4\"", {});
        KINOMTL_EXPECT(exact.error.empty() && exact.options.output == "file.mp4",
                       "a file's exact path resolves the environment conflict: " + exact.error);
    }
    const Composed plain = compose(dir, "", {"--output", "v.mp4"});
    KINOMTL_EXPECT(plain.error.empty() && plain.options.output == "v.mp4",
                   "a default directory does not conflict with an exact path: " + plain.error);
    {
        const Variables env({{"KINOMTL_OUTPUT_PREFIX", "inherited"}});
        const Composed cleared = compose(dir, R"(output = "v.mp4"
output_prefix = { "$clear" = true }
)",
                                         {});
        if (KINOMTL_EXPECT(
                cleared.error.empty() && cleared.options.output == "v.mp4",
                "clearing a prefix is compatible with an exact path: " + cleared.error)) {
            const Composed replay = compose(dir, config::configuration_text(cleared.configuration),
                                            {"--output-suffix", "take2"});
            KINOMTL_EXPECT(
                replay.error.empty() && replay.options.output_prefix.empty() &&
                    replay.options.output_suffix == "take2",
                "saving an exact path preserves an authored prefix clear: " + replay.error);
        }
    }

    const Composed exact =
        compose(dir, legacy, {"--output", "renders/second.mp4", "--save-config", "selected.toml"});
    if (KINOMTL_EXPECT(exact.error.empty() && exact.options.output == "renders/second.mp4",
                       "a new exact output resolves the legacy conflict: " + exact.error)) {
        const std::string printed = config::configuration_text(exact.configuration);
        const Composed replay = compose(dir, printed, {});
        KINOMTL_EXPECT(replay.error.empty() && replay.options.output == "renders/second.mp4" &&
                           replay.options.output_dir.empty() &&
                           replay.options.output_prefix.empty() &&
                           replay.options.output_suffix.empty(),
                       "the composed TOML round-trips the exact path alone: " + replay.error);
        const std::string sidecar = config::ltx2::effective_config(
            exact.configuration, exact.options, "/out/second.mp4", ltx2::ModelGeneration::ltx23);
        const Composed effective = compose(dir, sidecar, {});
        KINOMTL_EXPECT(
            effective.error.empty() && effective.options.output == "/out/second.mp4" &&
                effective.options.output_dir.empty() && effective.options.output_prefix.empty() &&
                effective.options.output_suffix.empty(),
            "the effective TOML round-trips the reserved exact path: " + effective.error);
    }
    const Composed generated = compose(dir, legacy, {"--output-suffix", "take2", "--print-config"});
    if (KINOMTL_EXPECT(generated.error.empty() && generated.options.output.empty() &&
                           generated.options.output_dir == "renders" &&
                           generated.options.output_prefix == "scene" &&
                           generated.options.output_suffix == "take2",
                       "a new suffix reuses the legacy directory and prefix: " + generated.error)) {
        const std::string printed = config::configuration_text(generated.configuration);
        const Composed replay = compose(dir, printed, {});
        KINOMTL_EXPECT(replay.error.empty() && replay.options.output.empty() &&
                           replay.options.output_dir == "renders" &&
                           replay.options.output_prefix == "scene" &&
                           replay.options.output_suffix == "take2",
                       "the composed TOML round-trips generated naming: " + replay.error);
        const Composed next = compose(dir, printed, {"--output-suffix", "take3"});
        KINOMTL_EXPECT(
            next.error.empty() && next.options.output.empty() &&
                next.options.output_dir == "renders" && next.options.output_prefix == "scene" &&
                next.options.output_suffix == "take3",
            "a later suffix keeps the saved generated directory and prefix: " + next.error);
        const std::string actual = "renders/scene_take2_20261026_180831.mp4";
        const std::string sidecar = config::ltx2::effective_config(
            generated.configuration, generated.options, actual, ltx2::ModelGeneration::ltx23);
        const Composed effective = compose(dir, sidecar, {});
        KINOMTL_EXPECT(effective.error.empty() && effective.options.output.empty() &&
                           effective.options.output_dir == "renders" &&
                           effective.options.output_prefix == "scene" &&
                           effective.options.output_suffix == "take2",
                       "the effective TOML round-trips generated naming: " + effective.error);
        const text::Value log = config::ltx2::effective_record(
            generated.configuration, generated.options, actual, ltx2::ModelGeneration::ltx23);
        const auto records = [&](std::string_view field, std::string_view expected) {
            const text::Value* value = log.find(field);
            return value != nullptr && value->is(text::Value::Kind::string) &&
                   value->as_string() == expected;
        };
        KINOMTL_EXPECT(records("output", actual) && records("output_dir", "renders") &&
                           records("output_prefix", "scene") && records("output_suffix", "take2"),
                       "the JSON run record retains the reserved path and generated output fields");
    }
    const Composed unnamed = compose(dir, "", {});
    const std::string default_sidecar = config::ltx2::effective_config(
        unnamed.configuration, unnamed.options,
        "outputs/ltx23_1024x576x121_s42_20261026_180831.mp4", ltx2::ModelGeneration::ltx23);
    const Composed default_replay =
        compose(dir, default_sidecar, {"--seed", "7", "--output-suffix", "take2"});
    KINOMTL_EXPECT(default_replay.error.empty() && default_replay.options.output.empty() &&
                       default_replay.options.output_dir == "outputs" &&
                       default_replay.options.output_prefix.empty() &&
                       default_replay.options.output_suffix == "take2" &&
                       default_replay.options.seed == 7,
                   "a run with no naming options keeps its default naming on replay");
    const Composed overridden = compose(
        dir, "", {"--output", "v.mp4", "--output-suffix", "take2", "--set", "output_dir='takes'"});
    KINOMTL_EXPECT(overridden.error.empty() && overridden.options.output.empty() &&
                       overridden.options.output_dir == "takes" &&
                       overridden.options.output_suffix == "take2",
                   "--set generated naming resolves an earlier CLI conflict: " + overridden.error);
}

// The environment layer, the lowest: each option's variable, KINOMTL_LTX2_NAME for LTX-2's own and
// KINOMTL_NAME for one every model shares, read as the command line reads its option's type, a
// boolean as true, false, 1 or 0, and an empty one as unset; admitted with the variable named;
// prepared by the same rules, under the file and the command line.
void check_environment(const fs::path& dir) {
    const auto refusal = [&](std::initializer_list<std::pair<const char*, const char*>> values,
                             const std::string& document, std::vector<std::string> args) {
        const Variables set(values);
        return compose(dir, document, std::move(args)).error;
    };
    KINOMTL_EXPECT(
        refusal({{"KINOMTL_LTX2_WIDTH", "100"}}, "", {}) ==
            "KINOMTL_LTX2_WIDTH: width takes a multiple of 32 for one stage or 64 for two, not 100",
        "a variable's value admitted, its variable named");
    KINOMTL_EXPECT(refusal({{"KINOMTL_LTX2_WIDTH", "abc"}}, "", {}) ==
                           "KINOMTL_LTX2_WIDTH takes an integer, not abc" &&
                       refusal({{"KINOMTL_LTX2_WIDTH", " 1_024 "}}, "", {}) ==
                           "KINOMTL_LTX2_WIDTH takes an integer, not ' 1_024 '" &&
                       refusal({{"KINOMTL_LTX2_WIDTH", "abc"}}, "", {"--width", "768"}) ==
                           "KINOMTL_LTX2_WIDTH takes an integer, not abc",
                   "a variable that is no integer as std::from_chars reads one, refused, under "
                   "the command line's value too");
    KINOMTL_EXPECT(refusal({{"KINOMTL_LTX2_GENERATE_AUDIO", "yes"}}, "", {}) ==
                           "KINOMTL_LTX2_GENERATE_AUDIO takes true, false, 1 or 0, not yes" &&
                       refusal({{"KINOMTL_LTX2_GENERATE_AUDIO", "True"}}, "", {}) ==
                           "KINOMTL_LTX2_GENERATE_AUDIO takes true, false, 1 or 0, not True",
                   "a boolean's words");
    KINOMTL_EXPECT(refusal({{"KINOMTL_LTX2_SEED", "1,2"}}, "", {}) ==
                       "KINOMTL_LTX2_SEED takes an integer from 0 to 18446744073709551615, not 1,2",
                   "the seed's variable takes one");
    KINOMTL_EXPECT(
        refusal({{"KINOMTL_LTX2_WIDHT", "1"}}, "", {}) ==
                "KINOMTL_LTX2_WIDHT names no option of ltx2; did you mean KINOMTL_LTX2_WIDTH?" &&
            refusal({{"KINOMTL_VERBOS", "1"}}, "", {}) ==
                "KINOMTL_VERBOS names no option of ltx2; did you mean KINOMTL_VERBOSE?" &&
            refusal({{"KINOMTL_LTX2_OUTPUT_DIR", "o"}}, "", {}) ==
                "KINOMTL_LTX2_OUTPUT_DIR names no option of ltx2; did you mean "
                "KINOMTL_OUTPUT_DIR?",
        "an unknown KINOMTL_ variable, with the closest known one suggested, a shared option's "
        "under its own name");
    KINOMTL_EXPECT(refusal({{"KINOMTL_VERBOSE", "x"}}, "", {}) ==
                       "KINOMTL_VERBOSE takes true, false, 1 or 0, not x",
                   "a shared option's variable, read as any other");
    KINOMTL_EXPECT(
        refusal({{"KINOMTL_LTX2_FRAMES", "49"}, {"KINOMTL_LTX2_DURATION", "2"}}, "", {}) ==
            "environment: frames and duration cannot be combined in the same configuration layer",
        "the environment, one layer under the rules");
    KINOMTL_EXPECT(refusal({{"KINOMTL_LTX2_PROMPT_FILE", "missing.txt"}}, "", {"--prompt", "b"}) ==
                       "environment: no prompt file at missing.txt",
                   "the environment's prompt file read before precedence");
    KINOMTL_EXPECT(refusal({{"KINOMTL_JSON", "1"}}, "", {}) ==
                       "KINOMTL_JSON: json = true is not implemented: KinoMTL prints no JSON; it "
                       "takes false",
                   "KinoMTL's own refusal names the variable");
    const auto options = [&](std::initializer_list<std::pair<const char*, const char*>> values,
                             const std::string& document, std::vector<std::string> args) {
        const Variables set(values);
        const Composed c = compose(dir, document, std::move(args));
        if (!c.error.empty()) {
            throw Error("unexpected refusal: " + c.error);
        }
        return c.options;
    };
    KINOMTL_EXPECT(options({{"KINOMTL_LTX2_WIDTH", "512"}}, "width = 768", {}).width == 768 &&
                       options({{"KINOMTL_LTX2_SEED", "7"}}, "", {"--seed", "9"}).seed == 9 &&
                       options({{"KINOMTL_LTX2_SEED", "7"}}, "", {}).seed == 7,
                   "under the file and the command line");
    const auto rate = [&](std::initializer_list<std::pair<const char*, const char*>> values,
                          const std::string& document) {
        const auto fps = options(values, document, {}).fps;
        return fps.numerator == 24000 && fps.denominator == 1001;
    };
    KINOMTL_EXPECT(
        rate({{"KINOMTL_LTX2_FPS", "24000/1001"}}, "") && rate({}, "fps = \"24000/1001\""),
        "a frame rate as a fraction from the environment and a file, as from the "
        "command line");
    KINOMTL_EXPECT(
        options({{"KINOMTL_LTX2_GENERATE_AUDIO", "0"}}, "", {}).generate_audio == false &&
            options({{"KINOMTL_LTX2_GENERATE_AUDIO", "false"}}, "", {}).generate_audio == false &&
            options({{"KINOMTL_LTX2_GENERATE_AUDIO", "1"}}, "", {}).generate_audio &&
            options({{"KINOMTL_LTX2_GENERATE_AUDIO", "true"}}, "", {}).generate_audio,
        "a boolean as 1, 0, true or false");
    const std::vector<config::ltx2::ImageCondition> images =
        options({{"KINOMTL_LTX2_IMAGES", "[{ path = \"a.png\", strength = 0.5 }]"}}, "", {}).images;
    KINOMTL_EXPECT(images.size() == 1 && images[0].path == "a.png" && images[0].strength == 0.5 &&
                       refusal({{"KINOMTL_LTX2_IMAGES", "a.png"}}, "", {}) ==
                           "KINOMTL_LTX2_IMAGES takes a TOML array of tables, such as [{ path = "
                           "\"a.png\" }], not a.png",
                   "image records as a TOML array of tables, as --set gives them");
    const config::ltx2::GenerateOptions variable_off =
        options({{"KINOMTL_LTX2_AUTO_DURATION", "true"}}, "", {"--no-auto-duration"});
    KINOMTL_EXPECT(!variable_off.auto_duration && variable_off.frames == 121,
                   "a variable's automatic duration, which a flag's explicit false turns off");
    KINOMTL_EXPECT(!options({{"KINOMTL_LTX2_CHUNK_FRAMES", "113"}}, "", {"--no-chunked"}).chunks &&
                       options({{"KINOMTL_LTX2_CHUNK_FRAMES", "113"}}, "", {}).chunks,
                   "a variable's chunk layout, which a flag's explicit false turns off");
    KINOMTL_EXPECT(options({{"KINOMTL_OUTPUT_DIR", "o1"}}, "", {}).output_dir == "o1" &&
                       options({{"KINOMTL_OUTPUT_DIR", ""}}, "", {}).output_dir ==
                           options({}, "", {}).output_dir,
                   "a shared option's variable, an empty path unset");
    const config::ltx2::GenerateOptions all =
        options({{"KINOMTL_LTX2_SAVE_ALL_SIDECARS", "1"}}, "", {"--no-save-console-log"});
    KINOMTL_EXPECT(all.save_all_sidecars && !all.save_console_log.selected(true) &&
                       all.save_effective_config.selected(false),
                   "save-all in the environment's layer, a sidecar cleared above it");
    KINOMTL_EXPECT(options({{"KINOMTL_LTX2_RESTART_FROM", "decode"}}, "", {}).width == 1024,
                   "a restart option the environment alone set, without its run, ignored");
    KINOMTL_EXPECT(options({{"HF_HOME", "/hf"}}, "", {}).model.hf_home == "/hf" &&
                       options({{"KINOMTL_LTX2_GENERATE_AUDIO", ""}}, "", {}).generate_audio &&
                       options({{"KINOMTL_LTX2_WIDTH", ""}}, "", {}).width == 1024,
                   "HF_HOME; an empty variable unset, its option at its default");
    // A frozen video's rate given in any layer, a reused configuration's fps among them, refused
    // where it is not the file's, the layer that gave it named.
    const kinomtl::VideoFileInfo thirty{.frames = 100, .rate = {30, 1}, .width = 64, .height = 64};
    const auto frozen = [&](std::initializer_list<std::pair<const char*, const char*>> values,
                            const std::string& document, std::vector<std::string> args) {
        args.insert(args.begin(), {"--frozen-video", "clip.mp4"});
        config::ltx2::GenerateOptions held = options(values, document, std::move(args));
        try {
            config::ltx2::resolve_frozen_video(held, thirty);
        } catch (const Error& error) {
            return std::string(error.what());
        }
        return std::string();
    };
    const auto mistimed = [](const std::string& source) {
        return "fps 24, set by " + source +
               ", is not frozen_video clip.mp4's rate, 30, whose frame times its MP4 keeps: leave "
               "fps out to take the file's";
    };
    KINOMTL_EXPECT(frozen({}, "fps = 24.0", {}) == mistimed("c.toml"),
                   "a file's rate: " + frozen({}, "fps = 24.0", {}));
    KINOMTL_EXPECT(frozen({{"KINOMTL_LTX2_FPS", "24"}}, "", {}) == mistimed("KINOMTL_LTX2_FPS"),
                   "a variable's rate: " + frozen({{"KINOMTL_LTX2_FPS", "24"}}, "", {}));
    KINOMTL_EXPECT(frozen({}, "", {"--set", "fps=24"}) == mistimed("--set"),
                   "--set's rate: " + frozen({}, "", {"--set", "fps=24"}));
    KINOMTL_EXPECT(
        frozen({}, "fps = 30.0", {"--fps", "24"}) == mistimed("command line"),
        "the command line's rate over a file's: " + frozen({}, "fps = 30.0", {"--fps", "24"}));
    KINOMTL_EXPECT(frozen({}, "fps = 30.0", {}).empty(), "a file's rate that is the video's");
    // A saved rate within 0.1% of the file's gives way to the file's exact rate, which counts a
    // duration's frames and is the rate the run records: 0.567 s is 17.01 frames at 30, 25 of
    // 8k + 1, more than a 24-frame clip at 30000/1001 holds, and 16.99 at the clip's, 17.
    const kinomtl::VideoFileInfo ntsc{
        .frames = 24, .rate = {30000, 1001}, .width = 64, .height = 64};
    const Composed saved_rate =
        compose(dir, "fps = 30.0", {"--frozen-video", "clip.mp4", "--duration", "0.567"});
    config::ltx2::GenerateOptions clocked = saved_rate.options;
    std::string clocked_refused;
    try {
        config::ltx2::resolve_frozen_video(clocked, ntsc);
    } catch (const Error& error) {
        clocked_refused = error.what();
    }
    KINOMTL_EXPECT(saved_rate.error.empty() && clocked_refused.empty() && clocked.frames == 17 &&
                       clocked.fps.numerator == 30000 && clocked.fps.denominator == 1001 &&
                       config::ltx2::effective_config(saved_rate.configuration, clocked,
                                                      "/out/c.mp4", ltx2::ModelGeneration::ltx23)
                           .contains("\nfps = \"30000/1001\"\n"),
                   "a saved 30 over a 24-frame 30000/1001 clip runs at the clip's rate: " +
                       saved_rate.error + clocked_refused);
}

void check_cleared_adapter_settings(const fs::path& dir) {
    const Variables set({{"KINOMTL_LTX2_DRAFT_STEPS", "2"},
                         {"KINOMTL_LTX2_DRAFT_ADAPTER", "./draft.safetensors"},
                         {"KINOMTL_LTX2_DRAFT_STRENGTH", "0.5"},
                         {"KINOMTL_LTX2_DRAFT_ADAPTER_STEP_STRENGTHS", "0.25,0.5"},
                         {"KINOMTL_LTX2_REFINER_STEPS", "1"},
                         {"KINOMTL_LTX2_REFINER_ADAPTER", "./refine.safetensors"},
                         {"KINOMTL_LTX2_REFINER_STRENGTH", "0.6"},
                         {"KINOMTL_LTX2_REFINER_ADAPTER_SIGMA_WINDOW", "1:0@0.8"},
                         {"KINOMTL_LTX2_REFINER_NOISE", "low"}});
    const Composed switched = compose(
        dir, "model_generation = \"2.5\"\ndraft = \"sol25-adapter\"\nrefiner = \"sol25-adapter\"\n",
        {"--draft", "distilled", "--refiner", "distilled", "--print-config",
         "--only-non-defaults"});
    constexpr auto generation = ltx2::ModelGeneration::ltx25;
    const auto prepare = [&](const Composed& run) {
        auto options = run.options;
        config::ltx2::resolve_stages(options, generation);
        config::ltx2::add_stage_adapters(options, run.configuration.effective);
        return options;
    };
    const auto expect_default_lv = [&](const Composed& run, const std::string& label) {
        if (!KINOMTL_EXPECT(run.error.empty(), label + " composes: " + run.error)) {
            return;
        }
        const auto o = prepare(run);
        if (!KINOMTL_EXPECT(o.adapters.size() == 2 && o.origins.size() == 2,
                            label + " selects two adapters")) {
            return;
        }
        const std::vector<float> draft(o.stage1_sigmas.begin(), o.stage1_sigmas.end());
        const std::vector<float> refine(o.stage2_sigmas.begin(), o.stage2_sigmas.end());
        KINOMTL_EXPECT(o.origins[0].keyword == "lv-2step" && o.origins[1].keyword == "lv-1step" &&
                           o.stage2_sigmas == (std::vector<double>{0.909375, 0.0}) &&
                           o.adapters[0].step_strengths(1, draft) == (std::vector<double>{1, 1}) &&
                           o.adapters[1].step_strengths(2, refine) == (std::vector<double>{1}),
                       label + " uses LV's default files, strengths, timing, and refine noise");
    };
    expect_default_lv(switched, "LV to SoL to LV across environment, preset, and flags");
    if (!switched.error.empty()) {
        return;
    }
    const std::string printed = config::configuration_text(switched.configuration);
    expect_default_lv(compose(dir, printed, {}), "printed TOML read under the same environment");
    const std::string effective = config::ltx2::effective_config(
        switched.configuration, prepare(switched), "v.mp4", generation);
    expect_default_lv(compose(dir, effective, {}),
                      "effective TOML read under the same environment");

    const Composed longer = compose(
        dir, "",
        {"--draft-steps", "4", "--refiner-steps", "3", "--print-config", "--only-non-defaults"});
    if (KINOMTL_EXPECT(longer.error.empty(), "longer stages compose: " + longer.error)) {
        const std::string normal = config::configuration_text(longer.configuration);
        const Composed reread = compose(dir, normal, {});
        KINOMTL_EXPECT(
            !normal.contains("$clear") && reread.error.empty() && prepare(reread).adapters.empty(),
            "a count change still clears shortcut settings on replay without a marker");
    }
    const Composed malformed =
        compose(dir, R"(draft_adapter_step_strengths = { "$clear" = false })", {});
    const Composed bad_list = compose(dir, R"(draft_adapter_step_strengths = ["bad"])", {});
    KINOMTL_EXPECT(malformed.error.contains("a $clear table must contain only $clear = true"),
                   "a clear marker requires true: " + malformed.error);
    KINOMTL_EXPECT(bad_list.error.contains("draft_adapter_step_strengths[0] takes a finite number"),
                   "an ordinary list still requires numbers: " + bad_list.error);
}

void check_authored_clear(const fs::path& dir) {
    constexpr auto generation = ltx2::ModelGeneration::ltx25;
    const std::string preset =
        "model_generation = \"2.5\"\ndraft = \"distilled\"\ndraft_steps = 2\n"
        "draft_adapter_step_strengths = { \"$clear\" = true }\n";
    const Composed clean = compose(dir, preset, {"--print-config", "--only-non-defaults"});
    if (!KINOMTL_EXPECT(clean.error.empty(), "an authored clear composes: " + clean.error)) {
        return;
    }
    const std::string printed = config::configuration_text(clean.configuration);
    const std::string effective =
        config::ltx2::effective_config(clean.configuration, clean.options, "v.mp4", generation);
    const Variables original({{"KINOMTL_LTX2_DRAFT_ADAPTER_STEP_STRENGTHS", "0.25,0.5"}});
    for (const std::string* saved : {&printed, &effective}) {
        const Composed reread = compose(dir, *saved, {});
        const auto* timing =
            config::value_at(reread.configuration.effective, "draft_adapter_step_strengths");
        KINOMTL_EXPECT(
            reread.error.empty() && timing != nullptr && timing->is(text::Value::Kind::null),
            "saving in a clean shell preserves a clear under the original environment");
    }

    const Composed replaced = compose(dir, preset, {"--draft-adapter-step-strengths", "0,1"});
    if (KINOMTL_EXPECT(replaced.error.empty(),
                       "a higher layer can replace a clear: " + replaced.error)) {
        KINOMTL_EXPECT(!config::configuration_text(replaced.configuration).contains("$clear"),
                       "a higher authored value replaces the saved marker");
    }
}

// Paths keep their spelling in every layer, with ~ expanded where the option takes it.
// The resolved configuration expands ~ and keeps the remaining bytes.
void check_path_spelling(const fs::path& dir) {
    const std::string home = std::getenv("HOME");
    const std::string document =
        "prompt = \"a\"\ntext_conditioning = \"t//./x.safetensors\"\n"
        "images = [{ path = \"i/./a.png\" }]\noutput_dir = \"~/o/./d/\"\n";
    {
        const Variables set({{"KINOMTL_LTX2_WEIGHTS_PATH", "~/w/./x.safetensors"}});
        const Composed c =
            compose(dir, document, {"--output", "out/./a.mp4", "--hf-home", "h//hf/"});
        KINOMTL_EXPECT(c.error.empty(), "the paths compose: " + c.error);
        const std::string printed = config::configuration_text(c.configuration);
        const auto shows = [&](const std::string& text, const std::string& line) {
            return text.find("\n" + line) != std::string::npos;
        };
        KINOMTL_EXPECT(shows(printed, "output = \"out/./a.mp4\"\n") &&
                           shows(printed, "hf_home = \"h//hf/\"\n") &&
                           shows(printed, "weights_path = \"" + home + "/w/./x.safetensors\"\n"),
                       "the command line's and the environment's paths kept:\n" + printed);
        KINOMTL_EXPECT(shows(printed, "text_conditioning = \"t//./x.safetensors\"\n") &&
                           shows(printed, "images = [{ path = \"i/./a.png\" }]\n"),
                       "a file's paths printed as written:\n" + printed);
        const Composed named = compose(dir, document, {});
        KINOMTL_EXPECT(named.error.empty() && named.options.output_dir == home + "/o/./d/" &&
                           shows(config::configuration_text(named.configuration),
                                 "output_dir = \"~/o/./d/\"\n"),
                       "a generated directory printed as written and expanded when used");
        const std::string resolved = config::ltx2::effective_config(
            c.configuration, c.options, "v.mp4", ltx2::ModelGeneration::ltx23);
        KINOMTL_EXPECT(shows(resolved, "text_conditioning = \"t//./x.safetensors\"\n") &&
                           shows(resolved, "images = [{ path = \"i/./a.png\" }]\n"),
                       "resolved paths kept:\n" + resolved);
    }
    // An image record's leading ~/ expands from HOME whichever layer gives it, a file, the
    // environment or --set, as an --image does.
    {
        const fs::path image = home + "/i/a.png";
        const std::string record = "[{ path = \"~/i/a.png\" }]";
        const Composed file = compose(dir, "prompt = \"a\"\nimages = " + record + "\n", {});
        const Composed set = compose(dir, "prompt = \"a\"\n", {"--set", "images=" + record});
        const auto expanded = [&](const Composed& c) {
            return c.error.empty() && c.options.images.size() == 1 &&
                   c.options.images[0].path == image;
        };
        KINOMTL_EXPECT(expanded(file), "a file's image record expands its ~/: " + file.error);
        KINOMTL_EXPECT(expanded(set), "--set's image record expands its ~/: " + set.error);
        const Variables variable({{"KINOMTL_LTX2_IMAGES", record.c_str()}});
        const Composed environment = compose(dir, "prompt = \"a\"\n", {});
        KINOMTL_EXPECT(expanded(environment),
                       "the environment's image record expands its ~/: " + environment.error);
    }
    const std::string raw = "out-\xff";
    const Composed bytes = compose(dir, "",
                                   {"--output-dir", raw, "--print-config", "--only-non-defaults",
                                    "--seed", "18446744073709551615"});
    if (KINOMTL_EXPECT(bytes.error.empty(), "a byte path composes: " + bytes.error)) {
        const std::string printed = config::configuration_text(bytes.configuration);
        const Composed reread = compose(dir, printed, {});
        KINOMTL_EXPECT(text::is_valid_utf8(printed) && reread.error.empty() &&
                           reread.options.output_dir == fs::path(raw) &&
                           reread.options.seed == std::numeric_limits<std::uint64_t>::max(),
                       "saved TOML retains byte paths and the largest seed: " + reread.error);
        const std::string effective =
            config::ltx2::effective_config(bytes.configuration, bytes.options,
                                           fs::path(raw) / "v.mp4", ltx2::ModelGeneration::ltx23);
        const Composed resumed = compose(dir, effective, {});
        KINOMTL_EXPECT(text::is_valid_utf8(effective) && resumed.error.empty() &&
                           resumed.options.output.empty() && resumed.options.output_dir == raw,
                       "effective TOML retains the generated byte directory: " + resumed.error);
    }
    const Composed set = compose(dir, "", {"--set", R"(output_dir={"$bytes"="6f75742dff"})"});
    KINOMTL_EXPECT(set.error.empty() && set.options.output_dir == fs::path(raw),
                   "--set accepts the same stored byte value: " + set.error);
    KINOMTL_EXPECT(!compose(dir, R"(output_dir={"$bytes"="0g"})", {}).error.empty(),
                   "a malformed byte value fails before path admission");
    // Without HOME, a leading ~/ cannot expand, and the path is refused.
    unsetenv("HOME");
    const Composed homeless = compose(dir, "output_dir = \"~/o\"", {});
    setenv("HOME", home.c_str(), 1);
    KINOMTL_EXPECT(homeless.error ==
                       "c.toml: output_dir takes a path whose leading ~ expands, ~ or ~/ with "
                       "HOME set, not \"~/o\"; HOME is not set",
                   "a leading ~/ without HOME refused: " + homeless.error);
}

// unknown_keys: a configuration file's key or a KINOMTL_ variable that names no option refused, the
// default, or with "warn" skipped with a warning and the rest composed, a table as a whole; the
// mode set by --set over the command line over the file over the environment; and a flag, a --set
// name, a record's member and an unknown mode refused either way.
void check_unknown_keys(const fs::path& dir) {
    const auto composed = [&](std::initializer_list<std::pair<const char*, const char*>> variables,
                              const std::string& document, std::vector<std::string> args) {
        const Variables set(variables);
        return compose(dir, document, std::move(args));
    };
    using Warnings = std::vector<std::string>;
    const Composed file = composed(
        {}, "unknown_keys = \"warn\"\nwidht = 512\nwidth = 768\n[generate]\nheight = 448\n", {});
    KINOMTL_EXPECT(
        file.error.empty() && file.options.width == 768 && file.options.height == 576 &&
            file.configuration.warnings ==
                Warnings({"c.toml: skipped widht, which names no option; did you mean width?",
                          "c.toml: skipped generate, a table: every option is a top-level key"}) &&
            config::configuration_text(file.configuration).find("widht") == std::string::npos,
        "the file's own warn: its unknown key and its table skipped, each with a warning, and "
        "left out of the configuration: " +
            file.error);
    KINOMTL_EXPECT(composed({}, "widht = 512", {"--unknown-keys", "warn"}).configuration.warnings ==
                       Warnings({"c.toml: skipped widht, which names no option; did you mean "
                                 "width?"}),
                   "the command line's warn over a file");
    KINOMTL_EXPECT(
        composed({}, "unknown_keys = \"warn\"\nwidht = 512", {"--unknown-keys", "error"}).error ==
                "c.toml: widht names no option; did you mean width?" &&
            composed({{"KINOMTL_UNKNOWN_KEYS", "warn"}}, "widht = 512",
                     {"--set", "unknown_keys=\"error\""})
                    .error == "c.toml: widht names no option; did you mean width?",
        "the command line's error over the file's warn, and --set's over the "
        "environment's");
    const Composed variable =
        composed({{"KINOMTL_UNKNOWN_KEYS", "warn"}, {"KINOMTL_LTX2_WIDHT", "512"}}, "", {});
    KINOMTL_EXPECT(variable.error.empty() &&
                       variable.configuration.warnings ==
                           Warnings({"environment: skipped KINOMTL_LTX2_WIDHT, which names no "
                                     "option of ltx2; did you mean KINOMTL_LTX2_WIDTH?"}),
                   "an unknown variable skipped with a warning: " + variable.error);
    const std::pair<std::pair<std::string, std::vector<std::string>>, std::string> strict[] = {
        {{"", {"--unknown-keys", "warn", "--bogus", "1"}}, "ltx2 has no option --bogus"},
        {{"", {"--unknown-keys", "warn", "--set", "bogus=1"}}, "--set #1: bogus names no option"},
        {{"unknown_keys = \"warn\"\nimages = [{ path = \"a.png\", strenght = 1 }]", {}},
         "c.toml: images[0] has no member strenght; did you mean strength?"},
        {{"", {"--unknown-keys", "maybe"}}, "--unknown-keys takes error or warn, not maybe"},
        {{"unknown_keys = \"maybe\"", {}},
         "c.toml: unknown_keys takes \"error\" or \"warn\", not \"maybe\""},
    };
    for (const auto& [input, message] : strict) {
        const std::string error = composed({}, input.first, input.second).error;
        KINOMTL_EXPECT(error == message, message + "; got: " + error);
    }
}

// --set's ordered assignments, and the configuration --print-config prints: one option to a line,
// in the order the options' groups list them, whichever layer gave each.
void check_set_and_print(const fs::path& dir) {
    test::clear_configuration_environment();
    const std::string file =
        "images = [{ path = \"a.png\" }, { path = \"b.png\", frame_index = \"last\" }]\n"
        "duration = 5\nprompt = \"from file\"\nvae_temporal_tile_frames = 64\n";
    const auto printed = [&](const std::string& document, std::vector<std::string> args) {
        Composed c = compose(dir, document, std::move(args));
        if (!c.error.empty()) {
            return "error: " + c.error;
        }
        c.configuration.only_non_defaults = true;
        return configuration_text(c.configuration);
    };
    KINOMTL_EXPECT(printed(file, {"--set", "images[0].strength=0.5"}) ==
                       "model = \"ltx2\"\nprompt = '''\nfrom file\n'''\nimages = [{ path = "
                       "\"a.png\", strength = 0.5 }, { path = \"b.png\", frame_index = \"last\" "
                       "}]\nduration = 5\nvae_tiling = \"custom\"\nvae_temporal_tile_frames = 64\n",
                   "an indexed assignment: " + printed(file, {"--set", "images[0].strength=0.5"}));
    KINOMTL_EXPECT(printed(file, {"--set", "frames=49"}) ==
                       "model = \"ltx2\"\nprompt = '''\nfrom file\n'''\nimages = [{ path = "
                       "\"a.png\" }, { path = \"b.png\", frame_index = \"last\" }]\nframes = "
                       "49\nvae_tiling = \"custom\"\nvae_temporal_tile_frames = 64\n",
                   "frames over a lower duration, the duration cleared and not printed: " +
                       printed(file, {"--set", "frames=49"}));
    KINOMTL_EXPECT(printed("", {"--height", "448", "--set", "width=512", "--width", "640"}) ==
                       "model = \"ltx2\"\nwidth = 512\nheight = 448\n",
                   "the options in their groups' order, --set over the command line: " +
                       printed("", {"--height", "448", "--set", "width=512", "--width", "640"}));
    const std::pair<std::pair<std::string, std::vector<std::string>>, std::string> refusals[] = {
        {{"", {"--set", "width"}},
         "--set takes NAME=VALUE, NAME[N]=VALUE or NAME[N].MEMBER=VALUE, not width"},
        {{"", {"--set", "generate.width=512"}},
         "--set takes NAME=VALUE, NAME[N]=VALUE or NAME[N].MEMBER=VALUE, not generate.width=512"},
        {{"", {"--set", "images[0].path.x=1"}},
         "--set takes NAME=VALUE, NAME[N]=VALUE or NAME[N].MEMBER=VALUE, not "
         "images[0].path.x=1"},
        {{"", {"--set", "width=abc"}},
         "--set #1: width takes an integer of at least 1, not \"abc\""},
        {{"", {"--set", "widht=512"}}, "--set #1: widht names no option; did you mean width?"},
        {{"", {"--set", "seeds[0]=5"}}, "--set #1: seeds[0] names no option"},
        {{file, {"--set", "images[2].strength=0.5"}}, "--set #1: images has no item 2"},
        {{file, {"--set", "images[0]={frame_index=\"last\"}"}}, "--set #1: images[0] needs path"},
        {{file, {"--set", "images[0].strength=2"}},
         "--set #1: images[0].strength takes a number from 0 to 1, not 2"},
        {{"", {"--set", "images[0].strength=0.5"}}, "--set #1: images has no item 0"},
        {{"", {"--set", "prompt_file=missing.txt"}}, "--set: no prompt file at missing.txt"},
        {{"", {"--set", "restart_from=decode"}},
         "invocation: restart, the run log a restart reads, is not given; restart_from was set "
         "by --set"},
        {{"", {"--only-non-defaults"}},
         "--only-non-defaults requires --print-config or --save-config"},
    };
    for (const auto& [input, message] : refusals) {
        const Composed c = compose(dir, input.first, input.second);
        KINOMTL_EXPECT(c.error == message, input.second.back() + " gives " + c.error);
    }
    // What the run ignores is not printed.
    const std::string tiled = printed(file, {"--vae-tiling", "auto"});
    KINOMTL_EXPECT(
        printed("frames = 49", {"--duration", "2"}) == "model = \"ltx2\"\nduration = 2.0\n" &&
            tiled.find("\nvae_tiling = \"auto\"\n") != std::string::npos &&
            tiled.find("vae_temporal_tile_frames") == std::string::npos,
        "a lower frames under a duration, and a tile size under auto, left out: " + tiled);
    // Without --only-non-defaults, the built-in defaults follow as comments.
    const Composed full = compose(dir, "", {"--seed", "7"});
    const std::string text = configuration_text(full.configuration);
    KINOMTL_EXPECT(text.starts_with("model = \"ltx2\"\nseed = 7\n\n# Built-in defaults for "
                                    "reference only; these comments are not inputs.\n"
                                    "# model = \"ltx2\"\n") &&
                       text.find("\n# seed = 42\n") != std::string::npos &&
                       text.find("\n# check_adapter_weights = true\n") != std::string::npos &&
                       text.find("\n# rank26 = \"all\"\n") != std::string::npos,
                   "the defaults' reference block:\n" + text);
}

// A run log's configuration block: the values every layer gave, the run's seed, and seeds null;
// the addresses a layer gave, a prompt file's prompt given as its file was, never an implication's
// option, a rule's clear or a default; a record collection's items and members; and what --set
// replaced whole, an item and its member included.
void check_saved_configuration(const fs::path& dir) {
    std::ofstream(dir / "p.txt") << "from a file";
    const auto check = [&](std::initializer_list<std::pair<const char*, const char*>> variables,
                           const std::string& document, std::vector<std::string> args,
                           const std::string& expected) {
        const Variables set(variables);
        const Composed composed = compose(dir, document, std::move(args));
        if (!KINOMTL_EXPECT(composed.error.empty(), "saved configuration: " + composed.error)) {
            return;
        }
        const text::Value saved = saved_configuration(composed);
        KINOMTL_EXPECT(saved.find("seed") != nullptr && saved.find("noise_stream") != nullptr &&
                           saved.find("sparse_attention_refinement") != nullptr,
                       "a flat saved configuration includes resolved restart settings");
        const text::Value wanted =
            text::from_json(text::parse_json(std::as_bytes(std::span(expected))));
        for (const auto& [name, value] : wanted.members()) {
            const text::Value* actual = saved.find(name);
            KINOMTL_EXPECT(
                actual != nullptr && text::dump_json(*actual, text::JsonLayout::compact) ==
                                         text::dump_json(value, text::JsonLayout::compact),
                "the saved configuration keeps " + name);
        }
        KINOMTL_EXPECT(saved.find("format") == nullptr && saved.find("explicit") == nullptr &&
                           saved.find("replacements") == nullptr,
                       "the flat configuration needs no format or provenance graph of its own");
    };
    check({}, "", {"--prompt-file", "p.txt"}, R"({"prompt":"from a file","seed":42,"seeds":null})");
    check({}, "", {"--save-all-sidecars", "--no-save-console-log"},
          R"({"save_all_sidecars":true,"save_audio_sidecar":true,"save_console_log":false})");
    check({}, "vae_temporal_tile_frames = 64\n", {},
          R"({"vae_temporal_tile_frames":64,"vae_tiling":"custom"})");
    check({}, "images = [{path=\"a.png\", frame_index=\"last\"}]\n",
          {"--set", "images[0].path=\"b.png\""},
          R"({"images":[{"frame_index":"last","path":"b.png"}]})");
    check(
        {}, "",
        {"--set", "images=[{path=\"a.png\",strength=0.5}]", "--set", "images[0]={path=\"b.png\"}"},
        R"({"images":[{"path":"b.png"}]})");
    check({{"HF_HOME", "/tmp/hf"}}, "", {"--frames", "49"},
          R"({"duration":null,"frames":49,"hf_home":"/tmp/hf"})");
    check({}, "", {"--first-frame-marker", "always", "--output-suffix", "x"},
          R"({"first_frame_marker":"always","output_suffix":"x"})");
    check(
        {}, "", {},
        R"({"model_generation":"2.3","sparse_attention_refinement":"routing","first_frame_marker":"with-slots"})");
    check({}, "frames=121\n", {"--duration", "2"}, R"({"frames":49,"duration":null})");
}

// A text-to-audio run's restarts: its log names its M4A as the output `audio` and its one latent
// file, the audio's. A decode restart of it composes as text to audio, reads that file, names its
// output after the M4A beside it, and cannot change generate_video; a stage-2 restart is refused,
// since it has one stage. A run with video's restart takes --generate-video, its own value, and
// refuses --no-generate-video.
void check_text_to_audio_restart(const fs::path& root, const fs::path& at) {
    std::ofstream(root / "voice.m4a");
    std::ofstream(root / "voice.safetensors");
    std::ofstream(root / "t2a.json")
        << R"({"format": "kinomtl.run.v4", "model": "ltx2", "status": "completed",
  "configuration": {"duration": null, "frames": 121, "generate_video": false,
               "prompt": "a kettle", "seed": 3, "seeds": null, "save_latents": true,
               "generate_audio": true, "model_generation": "2.5", "noise_stream": "torch-mps",
               "rank26": "all", "sparse_attention_refinement": "routing",
               "first_frame_marker": "with-slots"},
  "generation": {"model_generation": "2.5", "video_shape": null},
  "outputs": {"audio": "voice.m4a", "final_latents": "voice.safetensors"}})";
    const Composed decode = compose(root, "", {"--restart", "t2a.json"});
    if (KINOMTL_EXPECT(decode.error.empty() && decode.options.restart,
                       "a text-to-audio run's decode restart composes: " + decode.error)) {
        const config::ltx2::GenerateOptions& o = decode.options;
        const config::ltx2::RestartPlan& plan = *o.restart;
        KINOMTL_EXPECT(!o.generate_video && o.frames == 121 && plan.stage == "decode" &&
                           plan.latents == at / "voice.safetensors" && plan.source_stages == 1 &&
                           plan.source_video == at / "voice.m4a" &&
                           o.output_prefix == "voice_stage1_decode" && o.output_dir == at,
                       "it decodes the audio's latents as text to audio, named after its M4A");
    }
    KINOMTL_EXPECT(compose(root, "", {"--restart", "t2a.json", "--restart-from", "stage-2"})
                       .error.contains("is text to audio (generate_video = false), one audio "
                                       "stage with no stage 2 to restart"),
                   "a text-to-audio run's stage-2 restart is refused");
    KINOMTL_EXPECT(compose(root, "", {"--restart", "t2a.json", "--generate-video"})
                       .error.contains("generate_video belongs to an earlier stage"),
                   "a text-to-audio run's restart cannot generate the video");
    // A run with video and audio, whose audio a restart without the video could still generate.
    std::ofstream(root / "av.mp4");
    std::ofstream(root / "av.safetensors");
    std::ofstream(root / "av.json")
        << R"({"format": "kinomtl.run.v4", "model": "ltx2", "status": "completed",
  "configuration": {"duration": null, "frames": 121, "height": 320, "width": 512,
               "prompt": "a kettle", "seed": 3, "seeds": null, "save_latents": true,
               "generate_audio": true, "model_generation": "2.5", "noise_stream": "torch-mps",
               "rank26": "all", "sparse_attention_refinement": "routing",
               "first_frame_marker": "with-slots"},
  "generation": {"model_generation": "2.5", "video_shape": [1, 3, 121, 320, 512]},
  "outputs": {"video": "av.mp4", "final_latents": "av.safetensors"}})";
    KINOMTL_EXPECT(compose(root, "", {"--restart", "av.json", "--generate-video"}).error.empty(),
                   "a run with video's restart takes --generate-video, its own value");
    KINOMTL_EXPECT(compose(root, "", {"--restart", "av.json", "--no-generate-video"})
                       .error.contains("generate_video belongs to an earlier stage"),
                   "a run with video's restart cannot drop the video");
}

// An audio restart holds a run's final latents' video and generates its audio again: one stage at
// the saved size, frames and rate, with the run's images, marker, chunks, stage 2, refiner and
// AdaIN left out, named STEM_audio; a prompt and a seed of its own, the size locked; refused for
// stage 1's latents, a text-to-audio run, an HDR run and a run of a frozen video file.
void check_audio_restart(const fs::path& root, const fs::path& at) {
    std::ofstream(root / "shot.mp4");
    std::ofstream(root / "shot.safetensors");
    const auto shot = [](const std::string& extra) {
        return R"({"format": "kinomtl.run.v4", "model": "ltx2", "status": "completed",
  "configuration": {"duration": null, "frames": 121, "height": 320, "width": 512,
               "prompt": "a kettle", "seed": 3, "seeds": null, "save_latents": true,
               "generate_audio": true, "model_generation": "2.5", "noise_stream": "torch-mps",
               "rank26": "all", "sparse_attention_refinement": "routing",
               "first_frame_marker": "always", "stages": 2, "chunk_frames": 65,
               "refiner": "sol25", "adain": 0.5, "draft_coherence": 4.0,
               "coherence_frames": 17,
               "images": [{"path": "still.png", "frame_index": "first"}])" +
               extra + R"(},
  "generation": {"model_generation": "2.5", "video_shape": [1, 3, 121, 320, 512]},
  "outputs": {"video": "shot.mp4", "final_latents": "shot.safetensors"}})";
    };
    std::ofstream(root / "shot.json") << shot("");
    std::ofstream(root / "shot_hdr.json") << shot(R"(, "hdr": "SRGB_LINEAR")");
    std::ofstream(root / "shot_frozen.json") << shot(R"(, "frozen_video": "clip.mp4")");
    std::ofstream(root / "shot_frozen_audio.json") << shot(R"(, "frozen_audio": "voice.wav")");
    {
        std::string silent = shot("");
        const std::string audible = R"("generate_audio": true)";
        silent.replace(silent.find(audible), audible.size(), R"("generate_audio": false)");
        std::ofstream(root / "shot_silent.json") << silent;
    }
    const Composed audio = compose(root, "", {"--restart", "shot.json", "--restart-from", "audio"});
    if (KINOMTL_EXPECT(audio.error.empty() && audio.options.restart,
                       "an audio restart composes: " + audio.error)) {
        const config::ltx2::GenerateOptions& o = audio.options;
        const config::ltx2::RestartPlan& plan = *o.restart;
        KINOMTL_EXPECT(plan.stage == "audio" && plan.latent_stage == "stage-2" &&
                           plan.latents == at / "shot.safetensors" && o.stages == 1 &&
                           o.frames == 121 && o.width == 512 && o.height == 320 && !o.chunks &&
                           !o.mark_first_frame && o.images.empty() && o.adain.given.empty() &&
                           o.coherence == kinomtl::ltx2::CoherenceRequest{} &&
                           o.refiner.kind == kinomtl::ltx2::RefinerKind::distilled &&
                           o.generate_audio && o.prompt.text == "a kettle" &&
                           o.output_prefix == "shot_audio" && o.output_dir == at,
                       "one stage at the saved size, nothing of the video run again, its "
                       "temporal coherence left out, named STEM_audio");
    }
    const Composed retold = compose(root, "",
                                    {"--restart", "shot.json", "--restart-from", "audio",
                                     "--prompt", "a kettle whistles", "--seed", "9"});
    KINOMTL_EXPECT(retold.error.empty() && retold.options.prompt.text == "a kettle whistles" &&
                       retold.options.seed == 9,
                   "an audio restart takes a prompt and a seed of its own: " + retold.error);
    const Composed silent =
        compose(root, "", {"--restart", "shot_silent.json", "--restart-from", "audio"});
    KINOMTL_EXPECT(silent.error.empty() && silent.options.generate_audio,
                   "an audio restart of a run without audio generates it: " + silent.error);
    const Composed sidecars = compose(
        root, "", {"--restart", "shot.json", "--restart-from", "audio", "--save-all-sidecars"});
    KINOMTL_EXPECT(
        sidecars.error.empty() &&
            sidecars.options.save_latents.selected(sidecars.options.save_all_sidecars) &&
            !sidecars.options.save_media_conditioning.selected(sidecars.options.save_all_sidecars),
        "an audio restart's sidecars hold no media conditioning, which its one stage "
        "does not encode: " +
            sidecars.error);
    for (const char* option : {"--width", "--height"}) {
        KINOMTL_EXPECT(
            compose(root, "", {"--restart", "shot.json", "--restart-from", "audio", option, "768"})
                .error.contains("belongs to an earlier stage"),
            std::string("an audio restart keeps the saved video's size: ") + option);
    }
    const std::vector<std::pair<std::vector<std::string>, std::string>> refused = {
        {{"--restart", "shot.json", "--restart-from", "audio", "--latent-stage", "stage-1"},
         "an audio restart holds the final latents' video, not stage-1's"},
        {{"--restart", "t2a.json", "--restart-from", "audio"},
         "with no video for an audio restart to hold"},
        {{"--restart", "shot_hdr.json", "--restart-from", "audio"},
         "is an HDR run, which an audio restart does not hold"},
        {{"--restart", "shot_frozen.json", "--restart-from", "audio"},
         "is a run of a frozen video file, which is not restarted"},
        {{"--restart", "shot_frozen.json"},
         "is a run of a frozen video file, which is not restarted"},
        {{"--restart", "shot_frozen_audio.json", "--restart-from", "video"},
         "is a run of a frozen audio file, which is not restarted"},
        {{"--restart", "shot_frozen_audio.json"},
         "is a run of a frozen audio file, which is not restarted"},
        {{"--restart", "shot.json", "--restart-from", "audio", "--draft-coherence", "4"},
         "draft_coherence steadies the video a run generates, and an audio restart holds its "
         "video as it is"},
    };
    for (const auto& [arguments, message] : refused) {
        const std::string error = compose(root, "", arguments).error;
        KINOMTL_EXPECT(error.contains(message), "refused: " + message + "; got: " + error);
    }
}

// A video restart holds a run's final latents' audio and generates a video to it: the saved stages,
// size, images, marker, refiner and AdaIN kept, its chunks left out and stage 2's audio frozen,
// named STEM_video; a size, a prompt and a seed of its own, the frames, rate, generation and audio
// locked; a text-to-audio run's soundtrack taking the stages a video takes; refused for stage 1's
// latents, a run without audio, an HDR run and a run of a frozen video file. Its files are
// check_audio_restart's.
void check_video_restart(const fs::path& root, const fs::path& at) {
    const Composed video = compose(root, "", {"--restart", "shot.json", "--restart-from", "video"});
    if (KINOMTL_EXPECT(video.error.empty() && video.options.restart,
                       "a video restart composes: " + video.error)) {
        const config::ltx2::GenerateOptions& o = video.options;
        const config::ltx2::RestartPlan& plan = *o.restart;
        KINOMTL_EXPECT(plan.stage == "video" && plan.latent_stage == "stage-2" &&
                           plan.latents == at / "shot.safetensors" && o.stages == 2 &&
                           o.frames == 121 && o.width == 512 && o.height == 320 && !o.chunks &&
                           o.mark_first_frame && o.images.size() == 1 && !o.adain.given.empty() &&
                           o.coherence.stage1.strength == 4.0 && o.coherence.frames == 17 &&
                           o.refiner.kind == kinomtl::ltx2::RefinerKind::sol25 &&
                           o.refiner.audio == kinomtl::ltx2::RefinerAudio::frozen &&
                           o.generate_audio && o.generate_video && o.prompt.text == "a kettle" &&
                           o.output_prefix == "shot_video" && o.output_dir == at,
                       "the saved stages and conditioning, the chunks left out and stage 2's audio "
                       "frozen, named STEM_video");
    }
    // A draft's video restart holds its stage-1 audio, the only latents it has.
    std::ofstream(root / "draft.mp4");
    std::ofstream(root / "draft_stage1.safetensors");
    {
        std::ifstream saved(root / "shot.json");
        std::string draft((std::istreambuf_iterator<char>(saved)),
                          std::istreambuf_iterator<char>());
        const std::string outputs =
            R"("outputs": {"video": "shot.mp4", "final_latents": "shot.safetensors"})";
        draft.replace(draft.find(outputs), outputs.size(),
                      R"("outputs": {"video": "draft.mp4", )"
                      R"("stage_1_latents": "draft_stage1.safetensors"})");
        const std::string stages = R"("stages": 2,)";
        draft.replace(draft.find(stages), stages.size(),
                      R"("stages": 2, "stop_after": "stage-1",)");
        std::ofstream(root / "draft.json") << draft;
    }
    const Composed draft =
        compose(root, "", {"--restart", "draft.json", "--restart-from", "video"});
    KINOMTL_EXPECT(
        draft.error.empty() && draft.options.restart &&
            draft.options.restart->latent_stage == "stage-1" &&
            draft.options.restart->latents == at / "draft_stage1.safetensors" &&
            !draft.options.stop_after_stage1 && draft.options.stages == 2 &&
            draft.options.output_prefix == "draft_video",
        "a draft's video restart holds its stage-1 audio and runs both stages: " + draft.error);
    const Composed retold =
        compose(root, "",
                {"--restart", "shot.json", "--restart-from", "video", "--prompt",
                 "a kettle on a stove", "--seed", "9", "--width", "768", "--height", "448"});
    KINOMTL_EXPECT(retold.error.empty() && retold.options.prompt.text == "a kettle on a stove" &&
                       retold.options.seed == 9 && retold.options.width == 768 &&
                       retold.options.height == 448,
                   "a video restart takes a prompt, a seed and a size of its own: " + retold.error);
    // Its stages unset, as a text-to-audio run's are by default or with its one stage written out:
    // the default a video takes, two.
    {
        std::ifstream saved(root / "t2a.json");
        std::string one((std::istreambuf_iterator<char>(saved)), std::istreambuf_iterator<char>());
        const std::string video = R"("generate_video": false,)";
        one.replace(one.find(video), video.size(), R"("generate_video": false, "stages": 1,)");
        std::ofstream(root / "t2a_one.json") << one;
    }
    for (const char* run : {"t2a.json", "t2a_one.json"}) {
        const Composed soundtrack =
            compose(root, "", {"--restart", run, "--restart-from", "video"});
        KINOMTL_EXPECT(soundtrack.error.empty() && soundtrack.options.generate_video &&
                           soundtrack.options.generate_audio && !soundtrack.options.stages &&
                           soundtrack.options.frames == 121 &&
                           soundtrack.options.output_prefix == "voice_video",
                       std::string("a text-to-audio run's video restart takes the stages a video "
                                   "takes: ") +
                           run + ": " + soundtrack.error);
    }
    for (const std::vector<std::string>& changed : {std::vector<std::string>{"--frames", "97"},
                                                    {"--fps", "30"},
                                                    {"--model-generation", "2.3"},
                                                    {"--no-generate-audio"}}) {
        std::vector<std::string> arguments = {"--restart", "shot.json", "--restart-from", "video"};
        arguments.insert(arguments.end(), changed.begin(), changed.end());
        KINOMTL_EXPECT(compose(root, "", arguments)
                           .error.contains("The saved latent holds the audio at this value"),
                       "a video restart keeps the saved audio's length and model: " + changed[0]);
    }
    const std::vector<std::pair<std::vector<std::string>, std::string>> refused = {
        {{"--restart", "shot.json", "--restart-from", "video", "--latent-stage", "stage-1"},
         "has no completed stage_1_latents output"},
        {{"--restart", "draft.json", "--restart-from", "video", "--latent-stage", "stage-2"},
         "it stopped after stage 1: --latent-stage stage-1 holds its stage-1 audio"},
        {{"--restart", "shot_silent.json", "--restart-from", "video"},
         "made no audio (generate_audio = false), so a video restart has none to hold"},
        {{"--restart", "shot_hdr.json", "--restart-from", "video"},
         "is an HDR run, which a video restart does not make again"},
        {{"--restart", "shot_frozen.json", "--restart-from", "video"},
         "is a run of a frozen video file, which is not restarted"},
    };
    for (const auto& [arguments, message] : refused) {
        const std::string error = compose(root, "", arguments).error;
        KINOMTL_EXPECT(error.contains(message), "refused: " + message + "; got: " + error);
    }
}

// An audio or a video restart of a stage-2 restart's run log, whose configuration names the saved
// prompt and, beside it, the text station its stage 2 read, as such logs do: the restart encodes
// the prompt, the saved one or one given with it, and reads the station when the prompt is cleared.
// A stage-2 restart of the same log keeps both. A restart of a run from a station alone reads that
// station again, unless a prompt given with it, by a flag, a prompt file, a file or --set, replaces
// it. A prompt given and then cleared by a higher layer replaces nothing. A station given with
// the restart beside a prompt stays beside it, which the run refuses.
void check_refined_run_restart(const fs::path& root, const fs::path& at) {
    for (const char* name : {"refined.mp4", "refined.safetensors", "refined_stage1.safetensors",
                             "refined_text.safetensors", "draft_text.safetensors"}) {
        std::ofstream(root / name);
    }
    std::ofstream(root / "retold.txt") << "a kettle whistles";
    const std::string station = (at / "draft_text.safetensors").string();
    const auto refined = [&](const std::string& text) {
        return R"({"format": "kinomtl.run.v4", "model": "ltx2", "status": "completed",
  "configuration": {"duration": null, "frames": 121, "height": 320, "width": 512, )" +
               text + R"(, "seed": 3, "seeds": null, "save_all_sidecars": true,
               "save_audio_sidecar": true, "save_console_log": true,
               "save_effective_config": true, "save_run_log": true, "save_latents": true,
               "save_text_conditioning": true, "generate_audio": true, "model_generation": "2.5",
               "noise_stream": "mlx", "rank26": "all", "sparse_attention_refinement": "routing",
               "first_frame_marker": "with-slots", "stages": 2, "refiner_audio": "frozen",
               "stop_after": "decode", "restart": ")" +
               (at / "draft_run.json").string() + R"(", "restart_from": "stage-2",
               "output_dir": ")" +
               at.string() + R"(", "output_prefix": "draft_stage2"},
  "generation": {"model_generation": "2.5", "video_shape": [1, 3, 121, 320, 512]},
  "outputs": {"video": ")" +
               (at / "refined.mp4").string() + R"(", "final_latents": ")" +
               (at / "refined.safetensors").string() + R"(", "stage_1_latents": ")" +
               (at / "refined_stage1.safetensors").string() + R"(", "text_conditioning": ")" +
               (at / "refined_text.safetensors").string() + R"("},
  "restart": {"source_run": ")" +
               (at / "draft_run.json").string() + R"(", "source_status": "completed",
              "stage": "stage-2", "latent_stage": "stage-1"}})";
    };
    std::ofstream(root / "refined_run.json")
        << refined(R"("prompt": "a kettle", "text_conditioning": ")" + station + R"(")");
    std::ofstream(root / "station_run.json")
        << refined(R"("text_conditioning": ")" + station + R"(")");
    struct Text {
        std::string error;
        std::optional<std::string> prompt;
        std::filesystem::path station;
    };
    const auto text_of = [&](const std::string& run, std::vector<std::string> more,
                             const std::string& document = "") {
        std::vector<std::string> args = {"--restart", run};
        args.insert(args.end(), more.begin(), more.end());
        const Composed c = compose(root, document, args);
        return Text{c.error, c.options.prompt.text, c.options.text_conditioning};
    };
    for (const char* stage : {"audio", "video"}) {
        const Text saved = text_of("refined_run.json", {"--restart-from", stage});
        KINOMTL_EXPECT(saved.error.empty() && saved.prompt == "a kettle" && saved.station.empty(),
                       std::string(stage) + " restart of a refined run encodes its prompt: " +
                           saved.error + saved.station.string());
        const Text given =
            text_of("refined_run.json", {"--restart-from", stage, "--prompt", "a kettle whistles"});
        KINOMTL_EXPECT(
            given.error.empty() && given.prompt == "a kettle whistles" && given.station.empty(),
            std::string(stage) + " restart of a refined run with a prompt of its own: " +
                given.error + given.station.string());
        const Text cleared_saved =
            text_of("refined_run.json", {"--restart-from", stage, "--set", "prompt=\"\""});
        KINOMTL_EXPECT(cleared_saved.error.empty() && !cleared_saved.prompt &&
                           cleared_saved.station == station,
                       std::string(stage) +
                           " restart of a refined run keeps the station if its prompt is empty: " +
                           cleared_saved.error + cleared_saved.station.string());
        const Text cleared_file =
            text_of("refined_run.json", {"--restart-from", stage, "--prompt-file", "retold.txt",
                                         "--set", "prompt={\"$clear\"=true}"});
        KINOMTL_EXPECT(
            cleared_file.error.empty() && !cleared_file.prompt && cleared_file.station == station,
            std::string(stage) +
                " restart of a refined run keeps the station after clearing the "
                "replacement prompt file's text: " +
                cleared_file.error + cleared_file.station.string());
        const Text alone = text_of("station_run.json", {"--restart-from", stage});
        KINOMTL_EXPECT(
            alone.error.empty() && !alone.prompt && alone.station == station,
            std::string(stage) + " restart of a run from a station reads it again: " + alone.error);
        for (const auto& [more, document] :
             std::vector<std::pair<std::vector<std::string>, std::string>>{
                 {{"--prompt", "a kettle whistles"}, ""},
                 {{"--prompt-file", "retold.txt"}, ""},
                 {{"--set", "prompt=\"a kettle whistles\""}, ""},
                 {{}, "prompt = \"a kettle whistles\"\n"}}) {
            std::vector<std::string> args = {"--restart-from", stage};
            args.insert(args.end(), more.begin(), more.end());
            const Text replaced = text_of("station_run.json", args, document);
            KINOMTL_EXPECT(replaced.error.empty() && replaced.prompt == "a kettle whistles" &&
                               replaced.station.empty(),
                           std::string(stage) + " restart of a run from a station, " +
                               text::join(more, " ") + document +
                               ": the given prompt replaces the station: " + replaced.error +
                               replaced.station.string());
        }
        // A reusable file's prompt that --set clears, to keep the saved station: the station stays,
        // alone, which the run reads.
        const Text cleared = text_of("station_run.json",
                                     {"--restart-from", stage, "--set", "prompt={\"$clear\"=true}"},
                                     "prompt = \"a kettle whistles\"\n");
        KINOMTL_EXPECT(
            cleared.error.empty() && !cleared.prompt && cleared.station == station,
            std::string(stage) +
                " restart of a run from a station keeps it when the prompt given is cleared: " +
                cleared.error + cleared.station.string());
        for (const char* run : {"refined_run.json", "station_run.json"}) {
            const Text both =
                text_of(run, {"--restart-from", stage, "--prompt", "a kettle whistles",
                              "--text-conditioning", "other_text.safetensors"});
            KINOMTL_EXPECT(both.error.empty() && both.prompt == "a kettle whistles" &&
                               both.station == "other_text.safetensors",
                           std::string(stage) + " restart of " + run +
                               " given a prompt and a station keeps both, which the run "
                               "refuses: " +
                               both.error);
        }
    }
    const Text refine = text_of("refined_run.json", {"--restart-from", "stage-2"});
    KINOMTL_EXPECT(refine.error.empty() && refine.prompt == "a kettle" &&
                       refine.station == at / "refined_text.safetensors",
                   "a stage-2 restart of a refined run keeps its prompt and reads its station: " +
                       refine.error);
}

// A draft's run log from an earlier build, which wrote its adapter's stage-1 window low to high:
// its stage-2 restart composes with the window as the same band, which the restart's configuration
// and its saved run then write high to low, and takes a restatement of it in either order, while
// another window is a change. A draft that gave stage 1 a list of strengths restarts with the list
// locked and stage 2's open, and its saved configuration keeps both lists.
void check_adapter_window_restart(const fs::path& root) {
    std::ofstream(root / "draft_sol.mp4");
    std::ofstream(root / "draft_sol_stage1.safetensors");
    const auto draft = [&](const std::string& adapters) {
        return R"({"format": "kinomtl.run.v4", "model": "ltx2", "status": "completed",
  "configuration": {"duration": null, "frames": 121, "height": 320, "width": 512,
               "prompt": "a kettle", "seed": 3, "seeds": null, "save_latents": true,
               "generate_audio": true, "model_generation": "2.5", "noise_stream": "torch-mps",
               "rank26": "all", "sparse_attention_refinement": "routing",
               "first_frame_marker": "with-slots", "stages": 2, "stop_after": "stage-1",
               "draft_steps": 4, "adapters": )" +
               adapters + R"(},
  "generation": {"model_generation": "2.5", "video_shape": [1, 3, 121, 160, 256]},
  "outputs": {"video": "draft_sol.mp4", "stage_1_latents": "draft_sol_stage1.safetensors"}})";
    };
    std::ofstream(root / "draft_window.json")
        << draft(R"([{"path": "sol.safetensors", "stage1_strength": 1.0, "stage2_strength": 0.0,
                      "stage1_sigma_window": "0:0.909375"}])");
    const auto restart = [&](const char* run, std::vector<std::string> more) {
        std::vector<std::string> arguments = {"--restart", run, "--restart-from", "stage-2"};
        arguments.insert(arguments.end(), more.begin(), more.end());
        return compose(root, "", std::move(arguments));
    };
    const Composed kept = restart("draft_window.json", {});
    if (KINOMTL_EXPECT(kept.error.empty(), "the old run log restarts: " + kept.error)) {
        const ltx2::AdapterSelection& entry = kept.options.adapters.at(0);
        const text::Value saved = saved_configuration(kept);
        KINOMTL_EXPECT(
            ltx2::sigma_window_text(entry.window_for_stage(1)) == "0.909375:0" &&
                kept.configuration.effective.find("adapters")
                        ->items()[0]
                        .find("stage1_sigma_window")
                        ->as_string() == "0.909375:0" &&
                saved.find("adapters")->items()[0].find("stage1_sigma_window")->as_string() ==
                    "0.909375:0" &&
                configuration_text(kept.configuration)
                    .contains("stage1_sigma_window = \"0.909375:0\""),
            "its window, the same band, written high to low");
    }
    for (const char* window : {"0.909375:0", "0:0.909375"}) {
        KINOMTL_EXPECT(restart("draft_window.json", {"--adapter", "sol.safetensors:1:0",
                                                     "--adapter-stage1-sigma-window", window})
                           .error.empty(),
                       std::string("a restatement of the window, ") + window + ", is no change");
    }
    KINOMTL_EXPECT(restart("draft_window.json", {"--adapter", "sol.safetensors:1:0",
                                                 "--adapter-stage1-sigma-window", "0.95:0"})
                       .error.contains("adapters belongs to an earlier stage"),
                   "another window is a change");

    std::ofstream(root / "draft_steps.json")
        << draft(R"([{"path": "sol.safetensors", "stage1_steps": [0.0, 0.0, 1.0, 1.0],
                      "stage2_steps": [1.0, 1.0, 1.0]}])");
    const Composed listed =
        restart("draft_steps.json", {"--adapter", "sol.safetensors", "--adapter-stage1-steps",
                                     "0,0,1,1", "--adapter-stage2-steps", "1,0.5,0"});
    if (KINOMTL_EXPECT(listed.error.empty(), "a list's restart composes: " + listed.error)) {
        const text::Value saved = saved_configuration(listed);
        const text::Value& record = saved.find("adapters")->items()[0];
        KINOMTL_EXPECT(
            listed.options.adapters.at(0).stage2_steps == (std::vector<double>{1, 0.5, 0}) &&
                record.find("stage1_steps")->items().size() == 4 &&
                record.find("stage2_steps")->items()[1].as_real() == 0.5,
            "stage 2's list changes, and the saved configuration keeps both");
    }
    KINOMTL_EXPECT(restart("draft_steps.json",
                           {"--adapter", "sol.safetensors", "--adapter-stage1-steps", "0,0,0,1"})
                       .error.contains("adapters belongs to an earlier stage"),
                   "stage 1's list is locked");
}

void write_saved_run(const fs::path& file, const text::Value& recorded, const Composed& run) {
    auto saved = recorded;
    saved.set("configuration", saved_configuration(run));
    saved.erase("effective_config");
    saved.find("generation")->find("video_shape")->items().at(2) =
        text::Value::from_integer(run.options.frames);
    if (run.options.stop_after_stage1) {
        saved.find("outputs")->erase("final_latents");
    }
    std::ofstream(file) << text::dump_json(saved, text::JsonLayout::compact);
}

void check_unified_image_restarts(const fs::path& root, const text::Value& recorded) {
    const auto restart = [&](std::string log, std::string stage, std::vector<std::string> more) {
        std::vector<std::string> args{"--restart", std::move(log), "--restart-from",
                                      std::move(stage)};
        args.insert(args.end(), more.begin(), more.end());
        return compose(root, "", std::move(args));
    };
    const Composed native = compose(root, "",
                                    {"--frames", "25", "--chunked", "--image", "guide.png@-1",
                                     "--image-each-chunk", "--image-attention-bias", "2,3"});
    if (KINOMTL_EXPECT(native.error.empty(),
                       "the image configuration to save composes: " + native.error)) {
        write_saved_run(root / "native_images.json", recorded, native);
        const Composed refined = restart(
            "native_images.json", "stage-2",
            {"--set", "images[0].stage2_strength=0.5", "--set", "images[0].attention_bias=[2]"});
        KINOMTL_EXPECT(refined.error.empty() && refined.options.images.size() == 1 &&
                           refined.options.images.front().each_chunk &&
                           refined.options.images.front().frame_index == "-1" &&
                           refined.options.images.front().strength_for_stage(2) == 0.5,
                       "stage 2 can change its own strength and ignores unused bias entries in an "
                       "actual one-chunk run: " +
                           refined.error);
        for (const std::string change :
             {"images[0].each_chunk=false", "images[0].attention_bias=[3]"}) {
            const auto changed = restart("native_images.json", "stage-2", {"--set", change});
            KINOMTL_EXPECT(changed.error.contains("images belongs to an earlier stage"),
                           "the earlier stage locks changes to " + change + ": " + changed.error);
        }
    }
    const Composed chunked =
        compose(root, "",
                {"--frames", "41", "--chunk-frames", "33", "--chunk-carry-frames", "17", "--image",
                 "pre.png@-1", "--image-attention-bias", "2,3", "--image", "late.png@33",
                 "--image-attention-bias", "0,3", "--image", "local.png@last", "--image-each-chunk",
                 "--image-attention-bias", "1,4"});
    if (KINOMTL_EXPECT(chunked.error.empty(), "the chunked guides compose: " + chunked.error)) {
        write_saved_run(root / "chunked_images.json", recorded, chunked);
        const auto same = restart(
            "chunked_images.json", "stage-2",
            {"--set", "images[0].attention_bias=[2]", "--set", "images[1].attention_bias=[9,3,7]",
             "--set", "images[2].attention_bias=[1,4,100]"});
        KINOMTL_EXPECT(same.error.empty(),
                       "a restart ignores unused bias values for each image: " + same.error);
        const auto changed = restart("chunked_images.json", "stage-2",
                                     {"--set", "images[1].attention_bias=[9,4,7]"});
        KINOMTL_EXPECT(changed.error.contains("images belongs to an earlier stage"),
                       "the second chunk's active bias is locked: " + changed.error);
    }
    const Composed legacy =
        compose(root, "",
                {"--frames", "25", "--reference-image", "legacy.png", "--reference-image-strength",
                 "0.625", "--reference-attention-bias", "2"});
    if (KINOMTL_EXPECT(legacy.error.empty(),
                       "the shorthand configuration to save composes: " + legacy.error)) {
        write_saved_run(root / "legacy_images.json", recorded, legacy);
        const Composed equivalent =
            restart("legacy_images.json", "stage-2",
                    {"--set", "reference_image={ '$clear' = true }", "--set",
                     "reference_attention_bias=[]", "--image", "legacy.png@first:0.625",
                     "--image-each-chunk", "--image-attention-bias", "2"});
        KINOMTL_EXPECT(
            equivalent.error.empty() && equivalent.options.images.size() == 1,
            "an equivalent explicit record preserves the saved stage's image: " + equivalent.error);
        const auto decode =
            restart("legacy_images.json", "decode", {"--reference-attention-bias", "3"});
        KINOMTL_EXPECT(decode.error.contains("images belongs to an earlier stage"),
                       "decode locks the legacy shorthand's active bias: " + decode.error);
        const auto revised =
            restart("legacy_images.json", "video", {"--reference-image", "other.png"});
        KINOMTL_EXPECT(
            revised.error.empty() && revised.options.images.size() == 1 &&
                revised.options.images.front().path == "other.png" &&
                revised.options.images.front().strength == 0.625 &&
                revised.options.images.front().attention_bias == std::vector<double>{2.0},
            "a video restart replaces the saved shorthand's path and retains its modifiers: " +
                revised.error);
    }
}

void check_reference_video_restarts(const fs::path& root, const text::Value& recorded) {
    using config::ltx2::uses_reference_video;
    const Composed guided = compose(root, "", {"--reference-video", "guide.mov", "--frames", "25"});
    if (!KINOMTL_EXPECT(guided.error.empty(), "the run to save composes: " + guided.error)) {
        return;
    }
    write_saved_run(root / "guided.json", recorded, guided);
    const fs::path other = root / "other";
    fs::create_directory(other);
    const auto restart = [&](std::string_view stage, std::vector<std::string> more = {},
                             std::string_view log = "guided.json", std::string document = "") {
        std::vector<std::string> arguments{"--restart", (root / log).string(), "--restart-from",
                                           std::string(stage)};
        arguments.insert(arguments.end(), more.begin(), more.end());
        return compose(other, document, std::move(arguments));
    };
    const Composed inherited = restart("stage-2", {"--reference-video-stage", "2"});
    KINOMTL_EXPECT(
        inherited.error.empty() && inherited.options.reference_video &&
            inherited.options.reference_video->path == fs::canonical(root) / "guide.mov" &&
            inherited.options.reference_video->fit == ltx2::ReferenceFit::crop &&
            inherited.options.reference_video->strength == 1.0 &&
            !uses_reference_video(inherited.options, 1) &&
            uses_reference_video(inherited.options, 2) &&
            inherited.options.restart->refine_changes.empty(),
        "stage 2 inherits the guide across directories, with both and 2 equivalent: " +
            inherited.error);
    for (const std::string_view log : {"guided.json", "run.json"}) {
        const Composed refined =
            restart("stage-2",
                    {"--reference-video", "new.mov", "--reference-video-strength", "0.25",
                     "--reference-video-stage", "2"},
                    log);
        KINOMTL_EXPECT(
            refined.error.empty() && uses_reference_video(refined.options, 2) &&
                refined.options.reference_video->path == fs::canonical(other) / "new.mov" &&
                refined.options.reference_video->strength == 0.25 &&
                refined.options.restart->refine_changes ==
                    std::vector<std::string>{"reference_video"},
            "stage 2 adds or replaces its own guide: " + refined.error);
    }
    const Composed dropped =
        restart("stage-2", {}, "guided.json", "reference_video = { \"$clear\" = true }");
    KINOMTL_EXPECT(dropped.error.empty() && !dropped.options.reference_video,
                   "clearing the inherited clip clears its saved modifiers: " + dropped.error);
    const Composed filtered = restart("stage-2", {"--reference-video-filter", "lanczos"});
    KINOMTL_EXPECT(filtered.error.empty() && filtered.options.reference_video &&
                       filtered.options.reference_video->filter == ltx2::ReferenceFilter::lanczos &&
                       filtered.options.restart->refine_changes ==
                           std::vector<std::string>{"reference_video"} &&
                       restart("decode", {"--reference-video-filter", "lanczos"})
                           .error.contains("reference_video_filter"),
                   "changing only the resize filter changes a refine and is locked for decode");

    const Composed draft = compose(root, "",
                                   {"--reference-video", "guide.mov", "--frames", "25",
                                    "--reference-video-stage", "2", "--stop-after", "stage-1"});
    if (KINOMTL_EXPECT(draft.error.empty() && !uses_reference_video(draft.options, 1) &&
                           !uses_reference_video(draft.options, 2),
                       "the draft defers a stage-2 guide: " + draft.error)) {
        write_saved_run(root / "guided_draft.json", recorded, draft);
        const Composed refined = restart("stage-2", {}, "guided_draft.json");
        KINOMTL_EXPECT(refined.error.empty() && uses_reference_video(refined.options, 2),
                       "the saved draft supplies its deferred guide to stage 2: " + refined.error);
    }
    const Composed decoded = restart("decode");
    KINOMTL_EXPECT(
        decoded.error.empty() && !uses_reference_video(decoded.options, 1) &&
            !uses_reference_video(decoded.options, 2) &&
            restart("decode", {"--reference-video", "new.mov"})
                .error.contains("reference_video belongs to an earlier stage"),
        "decode can replay the saved latents without opening the clip and locks its path");
    const Composed sound = restart("audio");
    KINOMTL_EXPECT(
        sound.error.empty() && !sound.options.reference_video &&
            restart("audio", {"--reference-video", "new.mov"})
                .error.contains("an audio restart holds the video fixed"),
        "audio restart drops inherited guidance and refuses a new guide: " + sound.error);
    const Composed picture = restart("video", {"--reference-video-stage", "1"});
    KINOMTL_EXPECT(picture.error.empty() && uses_reference_video(picture.options, 1) &&
                       !uses_reference_video(picture.options, 2),
                   "a video restart can guide the stages it regenerates: " + picture.error);
}

// A restart from a saved run: the run read and refused; the saved invocation as the layer under the
// file's, its frames and size those of the saved video, its output named after the saved video and
// beside it; the latents and text station each stage reads; the stage's locks; and the values a
// saved run recorded explicitly, independent of the current defaults. Then the receipts of the
// station a restart reads, whose differences from the saved run are warnings.
void check_restart(const fs::path& dir) {
    const fs::path root = dir / "restart";
    fs::create_directories(root);
    const fs::path at = fs::canonical(root);
    for (const char* name :
         {"parent.mp4", "parent_stage1.safetensors", "parent_text.safetensors"}) {
        std::ofstream(root / name);
    }
    // The final latents, a station whose metadata is stage 1's.
    {
        const std::string header =
            R"({"__metadata__":{"final":"false","pipeline":"distilled_two_stage","stage":"1"},)"
            R"("video_latent":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
        std::ofstream out(root / "parent.safetensors", std::ios::binary);
        const std::uint64_t size = header.size();
        for (int i = 0; i < 8; ++i) {
            out.put(static_cast<char>((size >> (8 * i)) & 0xff));
        }
        out << header << std::string(4, '\0');
    }
    const auto run_log = [](const std::string& model, const std::string& final_latents) {
        return R"({"format": "kinomtl.run.v4", "model": ")" + model + R"(", "status": "completed",
  "configuration": {"duration": null, "frames": 25, "height": 320, "output_prefix": "parent",
               "prompt": "a boat", "save_all_sidecars": true, "seed": 7, "seeds": null,
               "save_audio_sidecar": true, "save_console_log": true, "save_effective_config": true,
               "save_run_log": true,
               "generate_audio": false, "model_generation": "2.3", "noise_stream": "mlx",
               "rank26": "off", "sparse_attention_refinement": "off", "first_frame_marker": "with-slots",
               "width": 512},
  "effective_config": {"generate_audio": false, "model_generation": "2.3", "noise_stream": "mlx",
                       "rank26": "off"},
  "generation": {"model_generation": "2.3", "video_shape": [1, 3, 25, 320, 512]},
  "outputs": {"video": "parent.mp4", "final_latents": ")" +
               final_latents + R"(", "stage_1_latents": "parent_stage1.safetensors",
              "text_conditioning": "parent_text.safetensors"},
  "output_fingerprints": {"final_latents": "sha256:)" +
               std::string(64, '0') + R"("}})";
    };
    std::ofstream(root / "r.json") << "{}";
    std::ofstream(root / "run.json") << run_log("ltx2", "parent.safetensors");
    std::ofstream(root / "flux.json") << run_log("flux2", "parent.safetensors");
    std::ofstream(root / "gone.json") << run_log("ltx2", "gone.safetensors");
    {
        std::string tagged = run_log("ltx2", "parent.safetensors");
        const std::string prefix = R"("output_prefix": "parent")";
        tagged.replace(tagged.find(prefix), prefix.size(),
                       R"("output_prefix": {"$bytes":"706172656e74ff"})");
        std::ofstream(root / "tagged.json") << tagged;
        std::string legacy = run_log("ltx2", "parent.safetensors");
        const std::string format = R"("format": "kinomtl.run.v4")";
        legacy.replace(legacy.find(format), format.size(), R"("schema_version":2)");
        std::ofstream(root / "legacy.json") << legacy;
        legacy.replace(legacy.find(prefix), prefix.size(), R"("output_prefix":"parent\udcff")");
        std::ofstream(root / "legacy-bytes.json") << legacy;
    }
    // A run whose configuration set options KinoMTL does not take.
    {
        std::string old = run_log("ltx2", "parent.safetensors");
        const std::string values = R"("width": 512},)";
        old.replace(old.find(values), values.size(),
                    R"("width": 512, "app_cache_dir": "/old", "fast_mode": true},)");
        std::ofstream(root / "old.json") << old;
    }
    // A run that taped its first video step.
    {
        std::string taped = run_log("ltx2", "parent.safetensors");
        const std::string values = R"("width": 512},)";
        taped.replace(taped.find(values), values.size(),
                      R"("width": 512, "layer_tap": "/tapes/parent", "layer_tap_rows": 64},)");
        std::ofstream(root / "taped.json") << taped;
    }
    // A run its layout alone chunked, as a run log before chunked = true was recorded holds it.
    {
        std::string chunked = run_log("ltx2", "parent.safetensors");
        const std::string values = R"("width": 512},)";
        chunked.replace(chunked.find(values), values.size(),
                        R"("width": 512, "chunk_frames": 33, "chunk_carry_frames": 17},)");
        std::ofstream(root / "chunked.json") << chunked;
    }
    // A run log whose configuration is of another format.
    {
        std::string other = run_log("ltx2", "parent.safetensors");
        const std::string format = "kinomtl.run.v4";
        other.replace(other.find(format), format.size(), "kinomtl.run.v3");
        std::ofstream(root / "other.json") << other;
    }

    KINOMTL_EXPECT(compose(root, "", {"--restart", "r.json"}).error ==
                       "restart: " + (at / "r.json").string() +
                           ": unsupported run format; expected kinomtl.run.v4; restart it with the "
                           "build that wrote it",
                   "a run log without a supported format, refused");
    for (const char* name : {"legacy.json", "legacy-bytes.json"}) {
        const Composed legacy = compose(root, "", {"--restart", name});
        KINOMTL_EXPECT(legacy.error.find("build that wrote it") != std::string::npos ||
                           legacy.error.find("build that wrote them") != std::string::npos,
                       "old logs, including byte escapes, direct the user to their writing build");
    }
    const Composed tagged = compose(root, "", {"--restart", "tagged.json"});
    const auto stored = config::read_restart_run(at / "tagged.json", config::model_named("ltx2"),
                                                 [](const text::Value&) {});
    KINOMTL_EXPECT(tagged.error.empty() && tagged.configuration.restart &&
                       stored.values.find("output_prefix")->as_string() == "parent\xff",
                   "the restart reader restores byte values before admission: " + tagged.error);
    // A restart tapes only when it asks to, into a directory of its own.
    const Composed retaped = compose(root, "", {"--restart", "taped.json"});
    const Composed refined =
        compose(root, "", {"--restart", "taped.json", "--restart-from", "stage-2"});
    const Composed asked = compose(root, "",
                                   {"--restart", "taped.json", "--restart-from", "stage-2",
                                    "--layer-tap", "again", "--layer-tap-rows", "32"});
    KINOMTL_EXPECT(retaped.error.empty() && refined.error.empty() &&
                       retaped.options.layer_tap.empty() && refined.options.layer_tap.empty() &&
                       refined.options.layer_tap_rows == 2048 && asked.error.empty() &&
                       asked.options.layer_tap == "again" && asked.options.layer_tap_rows == 32,
                   "a restart inherits no layer tape, and takes one it asks for: " + retaped.error +
                       refined.error + asked.error);
    // A chunked run's stage-2 and decode restarts keep its chunks, whose layout its latents
    // follow, and refuse --no-chunked, which would turn that layout off.
    for (const std::string stage : {"stage-2", "decode"}) {
        const Composed kept =
            compose(root, "", {"--restart", "chunked.json", "--restart-from", stage});
        const Composed off = compose(
            root, "", {"--restart", "chunked.json", "--restart-from", stage, "--no-chunked"});
        KINOMTL_EXPECT(
            kept.error.empty() && kept.options.chunks && kept.options.chunks->frames == 33 &&
                off.error.starts_with("restart: " + stage + " restart: ") &&
                off.error.contains("chunked belongs to an earlier stage: The saved "
                                   "latents follow the run's chunks."),
            "a " + stage + " restart of a chunked run, --no-chunked refused: " + kept.error +
                " | " + off.error);
    }
    for (const auto& [args, error] : std::vector<std::pair<std::vector<std::string>, std::string>>{
             {{"--restart", "other.json"},
              "restart: " + (at / "other.json").string() +
                  ": unsupported run format; expected kinomtl.run.v4; restart it with the build "
                  "that wrote it"},
             {{"--restart", "run.json", "--frames", "49"},
              "restart: decode restart: frames belongs to an earlier stage: The saved latent "
              "already embodies this generation or conditioning value."},
             {{"--restart", "run.json", "--restart-from", "stage-2", "--latent-stage", "stage-2"},
              "restart: stage-2 restart cannot read latents written at stage-2"},
             {{"--restart", "gone.json"},
              "restart: restart latent artifact does not exist: " +
                  (at / "gone.safetensors").string()},
             {{"--restart", "flux.json"}, "restart: source model 'flux2' cannot restart as 'ltx2'"},
             {{"--restart", "run.json", "--dry-run"},
              "Resource-only operations cannot be combined with generation or restart"}}) {
        KINOMTL_EXPECT(compose(root, "", args).error == error, error);
    }

    {
        std::string source = run_log("ltx2", "parent.safetensors");
        text::Value parent = text::from_json(text::parse_json(std::as_bytes(std::span(source))));
        text::Value receipt;
        receipt.set("path", text::Value::from_string((at / "external.safetensors").string()));
        text::Value inputs, record;
        inputs.set("stage_2_start", receipt);
        record.set("inputs", inputs);
        parent.set("restart", record);
        const auto write_parent = [&] {
            std::ofstream(root / "supplied.json")
                << text::dump_json(parent, text::JsonLayout::compact);
        };
        write_parent();
        const auto replay = [&](std::vector<std::string> extra = {}) {
            std::vector<std::string> args = {"--restart", "supplied.json", "--restart-from",
                                             "stage-2"};
            args.insert(args.end(), extra.begin(), extra.end());
            return compose(root, "", args);
        };
        const auto from_original = replay();
        KINOMTL_EXPECT(
            from_original.options.restart &&
                from_original.options.restart->stage2_start == at / "external.safetensors",
            "a supplied start replays the parent's input when it saved no copy");
        text::Value outputs = *parent.find("outputs");
        outputs.set("stage_2_start", text::Value::from_string((at / "copy.safetensors").string()));
        parent.set("outputs", outputs);
        write_parent();
        const auto copy = replay(), reset = replay({"--stage2-start", "auto"}),
                   edited = replay({"--stage2-start", "edited.safetensors"});
        KINOMTL_EXPECT(
            copy.options.restart && copy.options.restart->stage2_start == at / "copy.safetensors" &&
                reset.options.restart && reset.options.restart->stage2_start.empty() &&
                edited.options.restart &&
                edited.options.restart->stage2_start == at / "edited.safetensors",
            "a restart takes the saved copy, recomputes at auto, or takes an explicit edit");
        const auto decode = compose(root, "", {"--restart", "supplied.json"});
        KINOMTL_EXPECT(
            decode.options.restart && decode.options.restart->stage2_start.empty() &&
                !compose(root, "", {"--restart", "supplied.json", "--stage2-start", "edited"})
                     .error.empty(),
            "decode uses the final latent and refuses a stage-2 start");
    }

    // A decode restart: the saved invocation, the saved video's frames and size, the output
    // beside it, and the values the saved run ran where KinoMTL's defaults differ.
    const Composed decode = compose(root, "", {"--restart", "run.json"});
    if (KINOMTL_EXPECT(decode.error.empty() && decode.options.restart,
                       "a decode restart composes: " + decode.error)) {
        const config::ltx2::GenerateOptions& o = decode.options;
        const config::ltx2::RestartPlan& plan = *o.restart;
        KINOMTL_EXPECT(
            plan.stage == "decode" && plan.latent_stage == "stage-2" &&
                plan.latents == at / "parent.safetensors" && plan.source_run == at / "run.json" &&
                plan.source_video == at / "parent.mp4" && plan.source_model_generation == "2.3" &&
                plan.source_format == "kinomtl.run.v4",
            "a decode restart reads the saved run's final latents");
        KINOMTL_EXPECT(o.width == 512 && o.height == 320 && o.frames == 25 && o.seed == 7 &&
                           o.prompt.text == "a boat" && o.text_conditioning.empty(),
                       "the saved invocation, its frames and size the saved video's");
        KINOMTL_EXPECT(o.output_prefix == "parent_stage2_decode" && o.output_dir == at,
                       "the output named after the saved video, beside it");
        KINOMTL_EXPECT(o.model.generation == ltx2::ModelGeneration::ltx23 && !o.generate_audio &&
                           o.noise_backend == NoiseBackend::mlx && !o.rank26_feed_forward &&
                           !o.rank26_projections,
                       "the saved run's generation, audio, noise and rank-26, which its "
                       "configuration records");
        const text::Value payload = saved_configuration(decode);
        KINOMTL_EXPECT(payload.find("seed")->as_integer() == 7 &&
                           payload.find("noise_stream")->as_string() == "mlx" &&
                           payload.find("save_text_conditioning")->as_bool() == false &&
                           payload.find("save_media_conditioning")->as_bool() == false,
                       "a restarted run saves its inherited choices and stage-specific sidecars");
        const text::Value effective = config::ltx2::effective_record(
            decode.configuration, decode.options, "v.mp4", ltx2::ModelGeneration::ltx23);
        const auto entry = [&](const char* name) {
            const text::Value* value = effective.find(name);
            return value == nullptr ? std::string("absent")
                                    : text::dump_json(*value, text::JsonLayout::compact);
        };
        KINOMTL_EXPECT(
            entry("restart") == "\"" + (at / "run.json").string() + "\"" &&
                entry("restart_from") == "\"decode\"" && entry("latent_stage") == "absent",
            "the effective configuration's restart options, as its manifest holds "
            "them: " +
                entry("restart") + ", " + entry("restart_from") + ", " + entry("latent_stage"));

        // The receipts: the station's identity and metadata against the saved run's, warnings.
        std::vector<std::string> warnings;
        const text::Value record = config::ltx2::restart_record(plan, {}, o.seed, warnings);
        const text::Value& input = *record.find("inputs")->find("final_latents");
        KINOMTL_EXPECT(
            !input.find("matches_parent")->as_bool() &&
                record.find("identity_mismatch")->as_bool() &&
                record.find("metadata_mismatch")->as_bool() &&
                text::dump_json(*input.find("metadata_mismatches"), text::JsonLayout::compact) ==
                    R"({"final":{"declared":"false","expected":"true"},)"
                    R"("stage":{"declared":"1","expected":"2"}})",
            "a station that differs from the saved run's receipt, recorded");
        const std::string station = (at / "parent.safetensors").string();
        KINOMTL_EXPECT(warnings.size() == 2 &&
                           warnings[0].starts_with("Restart input " + station +
                                                   " differs from the parent receipt (expected "
                                                   "sha256:000") &&
                           warnings[1] == "Restart input " + station +
                                              " has advisory metadata differences final, stage; "
                                              "continuing to structural tensor validation",
                       "each difference a warning");
    }

    // A run log written by a decode of stage-1 latents, whose video holds half the run's size: a
    // restart of it takes the run's size from its configuration, not from the video.
    {
        std::string preview = run_log("ltx2", "parent.safetensors");
        const std::string shape = "[1, 3, 25, 320, 512]";
        preview.replace(preview.find(shape), shape.size(), "[1, 3, 25, 160, 256]");
        std::ofstream(root / "preview.json") << preview;
        const Composed again =
            compose(root, "", {"--restart", "preview.json", "--latent-stage", "stage-1"});
        KINOMTL_EXPECT(again.error.empty() && again.options.width == 512 &&
                           again.options.height == 320 && again.options.frames == 25,
                       "a stage-1 preview's run log restarts at the run's size: " + again.error);
    }

    // A run log that records its bundle by relative names, restarted from a folder that holds files
    // of the same names: the restart reads the bundle beside the run log and names its output
    // beside the run log's video. A run log kept apart from its bundle reads the files from the
    // current folder, and one whose video is gone everywhere names its output beside the run log.
    {
        const fs::path project = root / "project";
        fs::create_directories(project);
        for (const char* name : {"parent.mp4", "parent.safetensors", "parent_stage1.safetensors",
                                 "parent_text.safetensors"}) {
            std::ofstream(project / name);
        }
        std::ofstream(project / "run.json") << run_log("ltx2", "parent.safetensors");
        const Composed decoded = compose(root, "", {"--restart", "project/run.json"});
        KINOMTL_EXPECT(decoded.error.empty() && decoded.options.restart &&
                           decoded.options.restart->latents == at / "project/parent.safetensors" &&
                           decoded.options.restart->source_video == at / "project/parent.mp4" &&
                           decoded.options.output_dir == at / "project",
                       "a decode restart reads the bundle beside its run log: " + decoded.error);
        const Composed refined =
            compose(root, "", {"--restart", "project/run.json", "--restart-from", "stage-2"});
        KINOMTL_EXPECT(
            refined.error.empty() && refined.options.restart &&
                refined.options.restart->latents == at / "project/parent_stage1.safetensors" &&
                refined.options.text_conditioning == at / "project/parent_text.safetensors",
            "a stage-2 restart reads the stage-1 latents and the text station beside its run "
            "log: " +
                refined.error);
        fs::create_directories(root / "apart");
        std::ofstream(root / "apart/run.json") << run_log("ltx2", "parent.safetensors");
        const Composed apart = compose(root, "", {"--restart", "apart/run.json"});
        KINOMTL_EXPECT(apart.error.empty() && apart.options.restart &&
                           apart.options.restart->latents == at / "parent.safetensors" &&
                           apart.options.output_dir == at,
                       "a run log kept apart from its bundle reads it from the current folder: " +
                           apart.error);
        std::string vanished = run_log("ltx2", "parent.safetensors");
        const std::string video = R"("video": "parent.mp4")";
        vanished.replace(vanished.find(video), video.size(), R"("video": "vanished.mp4")");
        std::ofstream(project / "vanished.json") << vanished;
        const Composed gone = compose(root, "", {"--restart", "project/vanished.json"});
        KINOMTL_EXPECT(gone.error.empty() && gone.options.output_dir == at / "project" &&
                           gone.options.output_prefix == "vanished_stage2_decode",
                       "a restart whose recorded video is gone names its output beside the run "
                       "log: " +
                           gone.error);
    }

    // The video decoder at a restart: a run that decoded with the diffusion decoder and sharpened
    // restarts with both, which its restarted run records again; both stay open at either stage,
    // so a restart may decode with the other decoder; and a run log that records no decoder, as
    // every one written before the diffusion decoder ran, restarts with the conv decoder.
    {
        std::string diffusion = run_log("ltx2", "parent.safetensors");
        const std::string values = R"("width": 512},)";
        diffusion.replace(diffusion.find(values), values.size(),
                          R"("width": 512, "video_vae": "diffusion", "vae_sharpen": 0.5,)"
                          R"( "vae_sharpen_radius": 3.0},)");
        std::ofstream(root / "diffusion.json") << diffusion;
        const auto decoded = [](const Composed& c) {
            return std::pair(c.options.model.video_decoder, c.options.diffusion_decode.sharpen);
        };
        const Composed again = compose(root, "", {"--restart", "diffusion.json"});
        if (KINOMTL_EXPECT(again.error.empty(), "a diffusion run's restart: " + again.error)) {
            KINOMTL_EXPECT(decoded(again) == std::pair(ltx2::VideoDecoderKind::diffusion, 0.5) &&
                               again.options.diffusion_decode.sharpen_radius == 3.0,
                           "a diffusion run restarts with its decoder and sharpening");
            const text::Value saved = saved_configuration(again);
            KINOMTL_EXPECT(saved.find("video_vae")->as_string() == "diffusion" &&
                               saved.find("vae_sharpen")->as_real() == 0.5 &&
                               saved.find("vae_sharpen_radius")->as_real() == 3.0,
                           "the restarted run records the decoder and sharpening again");
        }
        for (const char* stage : {"decode", "stage-2"}) {
            const Composed conv = compose(root, "",
                                          {"--restart", "diffusion.json", "--restart-from", stage,
                                           "--video-vae", "conv", "--vae-sharpen", "0"});
            KINOMTL_EXPECT(
                conv.error.empty() && decoded(conv) == std::pair(ltx2::VideoDecoderKind::conv, 0.0),
                std::string(stage) +
                    " restart of a diffusion run with the conv "
                    "decoder: " +
                    conv.error);
            const Composed sharper =
                compose(root, "",
                        {"--restart", "run.json", "--restart-from", stage, "--video-vae",
                         "diffusion", "--vae-sharpen", "1", "--vae-sharpen-radius", "4"});
            KINOMTL_EXPECT(
                sharper.error.empty() &&
                    decoded(sharper) == std::pair(ltx2::VideoDecoderKind::diffusion, 1.0) &&
                    sharper.options.diffusion_decode.sharpen_radius == 4.0,
                std::string(stage) +
                    " restart of a conv run with the diffusion "
                    "decoder, sharpened: " +
                    sharper.error);
        }
        KINOMTL_EXPECT(compose(root, "", {"--restart", "diffusion.json", "--video-vae", "conv"})
                           .error.contains("vae_sharpen, 0.5, sharpens the diffusion decoder's"),
                       "the saved sharpening, refused with the conv decoder");
        KINOMTL_EXPECT(decoded(decode) == std::pair(ltx2::VideoDecoderKind::conv, 0.0),
                       "a run log that records no decoder restarts with the conv decoder");
    }

    // The diffusion decoder's tiles at a decode restart: under automatic tiling, one of the latents
    // the saved run decoded with that decoder replays the tiles its decode recorded, whatever its
    // seed, so that each tile draws the noise it drew there; another tiling, the other latents,
    // the conv decoder, a stage-2 restart, or a saved decode chunk by chunk, whose record is its
    // last chunk's, plans its own.
    {
        const auto tiled = [&](const std::string& decoder, const std::string& extra,
                               const std::string& report, int frames = 25) {
            std::string log = run_log("ltx2", "parent.safetensors");
            const std::string frame_count = std::to_string(frames);
            const std::string config_frames = R"("frames": 25)";
            log.replace(log.find(config_frames), config_frames.size(),
                        R"("frames": )" + frame_count);
            const std::string values = R"("width": 512},)";
            log.replace(log.find(values), values.size(),
                        R"("width": 512, "video_vae": "diffusion")" + extra + "},");
            const std::string generation = R"("video_shape": [1, 3, 25, 320, 512]},)";
            log.replace(log.find(generation), generation.size(),
                        R"("video_shape": [1, 3, )" + frame_count +
                            R"(, 320, 512], "decoded_latent_stage": "stage-2",)"
                            R"( "video_decoder": {"kind": ")" +
                            decoder +
                            R"(", "tile_plan": {"tile_frames": 24, "overlap_frames": 8,)"
                            R"( "tile_pixels": 0, "overlap_pixels": 0}}},)" +
                            report);
            return log;
        };
        std::ofstream(root / "tiled.json") << tiled("diffusion", "", "");
        std::ofstream(root / "tiled_conv.json") << tiled("conv", "", "");
        const std::string layout =
            R"(, "chunked": false, "chunk_frames": 65, "chunk_carry_frames": 17)";
        const std::string chunks =
            R"( "report": {"chunks": [{"frames": 65}, {"frames": 65}, {"frames": 33}]},)";
        std::ofstream(root / "tiled_chunks.json") << tiled("diffusion", layout, chunks, 129);
        std::ofstream(root / "tiled_whole.json")
            << tiled("diffusion", layout + R"(, "chunk_decode": "whole")", chunks, 129);
        // A first decode restart does not list the denoising chunks in its report. With 129
        // frames and a 65/17 layout, its recorded tiles belong only to the third window.
        const std::string decode = layout + R"(, "restart_from": "decode")";
        std::ofstream(root / "decode_chunks.json") << tiled(
            "diffusion", decode + R"(, "chunk_decode": "chunks")", R"("report": {},)", 129);
        std::ofstream(root / "decode_default_chunks.json") << tiled(
            "diffusion", R"(, "chunked": true, "restart_from": "decode")", R"("report": {},)", 129);
        std::ofstream(root / "decode_whole.json")
            << tiled("diffusion", decode + R"(, "chunk_decode": "whole")", R"("report": {},)", 129);
        std::ofstream(root / "decode_one_window.json")
            << tiled("diffusion", decode, R"("report": {},)", 65);
        const ltx2::DiffusionTiles recorded_tiles{.tile_frames = 24, .overlap_frames = 8};
        // The tiles a restart of `run` decodes with, as text, or its refusal.
        const auto replay = [&](const std::string& run, std::vector<std::string> more) {
            std::vector<std::string> args = {"--restart", run};
            args.insert(args.end(), more.begin(), more.end());
            const Composed c = compose(root, "", args);
            if (!c.error.empty()) {
                return c.error;
            }
            const std::optional<ltx2::DiffusionTiles>& tiles = c.options.diffusion_decode.replay;
            return !tiles                     ? std::string("its own")
                   : *tiles == recorded_tiles ? std::string("the saved run's")
                                              : std::string("other tiles");
        };
        for (const auto& [run, more, expected] :
             std::vector<std::tuple<std::string, std::vector<std::string>, std::string>>{
                 {"tiled.json", {}, "the saved run's"},
                 {"tiled.json", {"--seed", "9"}, "the saved run's"},
                 {"tiled.json", {"--vae-tiling", "auto"}, "the saved run's"},
                 {"tiled.json", {"--vae-tiling", "single"}, "its own"},
                 {"tiled.json", {"--vae-temporal-tile-frames", "128"}, "its own"},
                 {"tiled.json", {"--latent-stage", "stage-1"}, "its own"},
                 {"tiled.json", {"--video-vae", "conv"}, "its own"},
                 {"tiled.json", {"--restart-from", "stage-2"}, "its own"},
                 {"tiled_conv.json", {}, "its own"},
                 {"tiled_chunks.json", {}, "its own"},
                 {"tiled_whole.json", {}, "the saved run's"},
                 {"decode_chunks.json", {"--chunk-decode", "whole"}, "its own"},
                 {"decode_default_chunks.json", {"--chunk-decode", "whole"}, "its own"},
                 {"decode_whole.json", {"--chunk-decode", "whole"}, "the saved run's"},
                 {"decode_one_window.json", {"--chunk-decode", "whole"}, "the saved run's"}}) {
            const std::string got = replay(run, more);
            KINOMTL_EXPECT(got == expected, "a restart of " + run + " " + text::join(more, " ") +
                                                " decodes with " + got + ", not " + expected);
        }
    }

    // A stage-2 restart of a run whose stage 1 read an adapter: a warning when the file has changed
    // since, by its size or modification time, and none while it is the same.
    {
        const fs::path style = at / "style.safetensors";
        std::ofstream(style) << "abc";
        const auto size = static_cast<std::int64_t>(fs::file_size(style));
        const std::int64_t modified =
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::file_clock::to_sys(fs::last_write_time(style)).time_since_epoch())
                .count();
        const auto adapted = [&](std::int64_t recorded_size) {
            std::string log = run_log("ltx2", "parent.safetensors");
            const std::string key = R"("output_fingerprints")";
            log.replace(log.find(key), key.size(),
                        R"("adapters": [{"stage": 1, "source": {"path": ")" + style.string() +
                            R"(", "size": )" + std::to_string(recorded_size) +
                            R"(, "modified_ns": )" + std::to_string(modified) + "}}], " + key);
            return log;
        };
        std::ofstream(root / "adapted.json") << adapted(size);
        std::ofstream(root / "retrained.json") << adapted(size + 1);
        for (const auto& [name, expected] :
             {std::pair<std::string, std::size_t>{"adapted.json", 0}, {"retrained.json", 1}}) {
            const Composed c = compose(root, "", {"--restart", name, "--restart-from", "stage-2"});
            if (KINOMTL_EXPECT(c.error.empty() && c.options.restart,
                               "a stage-2 restart of " + name + " composes: " + c.error)) {
                std::vector<std::string> warnings;
                config::ltx2::restart_record(*c.options.restart, at / "parent_text.safetensors",
                                             c.options.seed, warnings);
                const auto about_adapter = std::ranges::count_if(
                    warnings, [](const std::string& w) { return w.starts_with("Adapter "); });
                KINOMTL_EXPECT(static_cast<std::size_t>(about_adapter) == expected,
                               name + ": " + std::to_string(about_adapter) +
                                   " adapter warnings, not " + std::to_string(expected));
            }
        }
    }

    // A stage-2 restart of a run that used the distilled adapter, which the restart finds again: a
    // warning when that is now another file than the one the run log records, none for the same
    // file however named, and none at a decode restart, which reads no adapter.
    {
        const fs::path saved = at / "distilled_saved.safetensors";
        const fs::path other = at / "distilled_other.safetensors";
        const fs::path link = at / "distilled_link.safetensors";
        std::ofstream(saved) << "abc";
        std::ofstream(other) << "abd";
        fs::create_symlink(saved, link);
        std::string log = run_log("ltx2", "parent.safetensors");
        const std::string key = R"("output_fingerprints")";
        log.replace(log.find(key), key.size(),
                    R"("distilled_adapter": {"entry": 0, "path": ")" + saved.string() +
                        R"(", "stage1_strength": 1.0, "stage2_strength": 1.0}, )" + key);
        std::ofstream(root / "distilled.json") << log;
        const Composed c =
            compose(root, "", {"--restart", "distilled.json", "--restart-from", "stage-2"});
        if (KINOMTL_EXPECT(c.error.empty() && c.options.restart &&
                               c.options.restart->source_distilled_adapter == saved,
                           "a restart reads the saved run's distilled adapter: " + c.error)) {
            config::ltx2::RestartPlan plan = *c.options.restart;
            const bool warned = config::ltx2::distilled_adapter_change(plan, other)
                                    .value_or("")
                                    .starts_with("The distilled adapter is now");
            const bool quiet = !config::ltx2::distilled_adapter_change(plan, saved) &&
                               !config::ltx2::distilled_adapter_change(plan, link);
            plan.stage = "decode";
            KINOMTL_EXPECT(warned && quiet && !config::ltx2::distilled_adapter_change(plan, other),
                           "another distilled adapter file is a warning at a stage-2 restart only");
        }
    }

    // A stage-2 restart of a two-step draft: its locks pass with no flags, its stage 1 the two-step
    // schedule, and its stage 2 the stock one, without the draft's adapter, which only stage 1
    // takes.
    {
        std::string log = run_log("ltx2", "parent.safetensors");
        const std::string values = R"("width": 512},)";
        log.replace(log.find(values), values.size(),
                    R"("width": 512, "stop_after": "stage-1", "draft_steps": 2},)");
        std::ofstream(root / "two_step.json") << log;
        const Composed c =
            compose(root, "", {"--restart", "two_step.json", "--restart-from", "stage-2"});
        if (KINOMTL_EXPECT(c.error.empty() && c.options.restart,
                           "a two-step draft's stage-2 restart passes its locks: " + c.error)) {
            config::ltx2::GenerateOptions restarted = c.options;
            config::ltx2::resolve_stages(restarted, ltx2::ModelGeneration::ltx23);
            config::ltx2::add_stage_adapters(restarted, c.configuration.effective);
            KINOMTL_EXPECT(restarted.draft.steps == 2 && restarted.stage2_sigmas.empty() &&
                               restarted.stage1_sigmas ==
                                   std::vector<double>(config::ltx2::kTwoStepStage1Sigmas.begin(),
                                                       config::ltx2::kTwoStepStage1Sigmas.end()) &&
                               restarted.adapters.empty(),
                           "stage 2 runs the stock schedule without the two-step adapter");
        }
        KINOMTL_EXPECT(compose(root, "",
                               {"--restart", "two_step.json", "--restart-from", "stage-2",
                                "--draft-steps", "4"})
                           .error.contains("draft_steps belongs to an earlier stage"),
                       "another draft is refused at the restart");
        KINOMTL_EXPECT(compose(root, "",
                               {"--restart", "two_step.json", "--restart-from", "stage-2",
                                "--stage1-sigmas", "1,0.5,0"})
                           .error.contains("stage1_sigmas belongs to an earlier stage"),
                       "another stage-1 schedule is refused at the restart");
        // The same draft refined by SoL: its stage-2 schedule and sampler the refiner's, its
        // refiner run; a decode restart of a refined run runs no refiner's stage.
        const Composed refined = compose(
            root, "",
            {"--restart", "two_step.json", "--restart-from", "stage-2", "--refiner", "sol25"});
        KINOMTL_EXPECT(refined.error.empty() &&
                           refined.options.refiner.kind == ltx2::RefinerKind::sol25 &&
                           refined.options.stage2_sigmas == (std::vector<double>{0.725, 0.0}) &&
                           refined.options.stage2_recipe_sampler == Sampler::euler &&
                           config::ltx2::refiner_runs(refined.options),
                       "a draft's stage-2 restart refined by SoL: " + refined.error);
        std::string sol_log = log;
        const std::string draft = R"("stop_after": "stage-1", )";
        sol_log.replace(sol_log.find(draft), draft.size(), R"("refiner": "sol23", )");
        std::ofstream(root / "refined.json") << sol_log;
        const Composed decoded =
            compose(root, "", {"--restart", "refined.json", "--restart-from", "decode"});
        KINOMTL_EXPECT(
            decoded.error.empty() && decoded.options.refiner.kind == ltx2::RefinerKind::sol23 &&
                !config::ltx2::refiner_runs(decoded.options),
            "a decode restart of a refined run looks nothing of the refiner up: " + decoded.error);
        KINOMTL_EXPECT(compose(root, "",
                               {"--restart", "refined.json", "--restart-from", "decode",
                                "--refiner", "distilled"})
                           .error.contains("refiner belongs to an earlier stage"),
                       "and keeps it");
    }

    // A saved run that saved frames: the restart saves them too, as it keeps every sidecar choice
    // the run made, in its own bundle, and records the choice; its own --no-save-frames wins.
    {
        std::string framed = run_log("ltx2", "parent.safetensors");
        const std::string values = R"("width": 512},)";
        framed.replace(framed.find(values), values.size(),
                       R"("width": 512, "save_frames": true},)");
        std::ofstream(root / "framed.json") << framed;
        const Composed restarted = compose(root, "", {"--restart", "framed.json"});
        if (KINOMTL_EXPECT(restarted.error.empty() && restarted.options.save_frames,
                           "a restart of a run that saved frames saves them: " + restarted.error)) {
            const text::Value effective =
                config::ltx2::effective_record(restarted.configuration, restarted.options,
                                               at / "r.mp4", ltx2::ModelGeneration::ltx23);
            KINOMTL_EXPECT(effective.find("save_frames")->as_bool(), "the restart records it");
        }
        const Composed off = compose(root, "", {"--restart", "framed.json", "--no-save-frames"});
        KINOMTL_EXPECT(off.error.empty() && !off.options.save_frames,
                       "a restart's own --no-save-frames turns them off: " + off.error);
    }

    // A draft, stopped after stage 1 without final latents: a stage-2 restart finishes it and
    // stops nowhere itself, a decode restart of its stage-1 latents decodes it again, and one of
    // the final latents it lacks says how to finish it. No restart stops after stage 1.
    {
        std::string draft = run_log("ltx2", "parent.safetensors");
        const std::string values = R"("width": 512},)";
        draft.replace(draft.find(values), values.size(),
                      R"("width": 512, "stop_after": "stage-1"},)");
        const std::string final_output = R"("final_latents": "parent.safetensors", )";
        draft.replace(draft.find(final_output), final_output.size(), "");
        std::ofstream(root / "draft.json") << draft;
        const Composed finished =
            compose(root, "", {"--restart", "draft.json", "--restart-from", "stage-2"});
        KINOMTL_EXPECT(finished.error.empty() && finished.options.restart &&
                           !finished.options.stop_after_stage1,
                       "a stage-2 restart finishes a draft: " + finished.error);
        KINOMTL_EXPECT(compose(root, "", {"--restart", "draft.json", "--latent-stage", "stage-1"})
                           .error.empty(),
                       "a decode restart of a draft's stage-1 latents composes");
        const std::string decoded = compose(root, "", {"--restart", "draft.json"}).error;
        KINOMTL_EXPECT(
            decoded.contains("has no completed final_latents output; it stopped after "
                             "stage 1: --restart-from stage-2 finishes it, and "
                             "--latent-stage stage-1 decodes its stage 1 again"),
            "a decode restart of a draft's final latents says how to finish it: " + decoded);
        KINOMTL_EXPECT(
            compose(root, "", {"--restart", "run.json", "--seeds", "1,2"}).error ==
                "restart: decode restart: seeds lists several seeds, and a restart runs one",
            "a restart runs one seed");
        KINOMTL_EXPECT(compose(root, "", {"--restart", "run.json", "--auto-duration"}).error ==
                           "restart: decode restart: auto_duration runs the duration head, and a "
                           "restart takes the frames its run recorded; leave it out",
                       "a restart takes its run's frames, not the duration head's");
        for (const std::string stage : {"decode", "stage-2"}) {
            const Composed stopped = compose(
                root, "",
                {"--restart", "run.json", "--restart-from", stage, "--stop-after", "stage-1"});
            KINOMTL_EXPECT(stopped.error == "restart: " + stage +
                                                " restart: stop_after stage-1 ends a run after "
                                                "stage 1, which a restart does not run",
                           "a " + stage + " restart stops nowhere before it: " + stopped.error);
        }
    }

    // A single-stage run, whose one latent file is its final latents: a decode restart decodes it
    // again at its size, named for stage 1, by either latent stage and expecting its label; a
    // stage-2 restart reads that file as stage 1's and refines it at twice the size, in two
    // stages, which no restart can set back to one.
    {
        std::string single = run_log("ltx2", "parent.safetensors");
        const std::string values = R"("width": 512},)";
        single.replace(single.find(values), values.size(), R"("width": 512, "stages": 1},)");
        const std::string stage1_output = R"("stage_1_latents": "parent_stage1.safetensors",)";
        single.replace(single.find(stage1_output), stage1_output.size(), "");
        std::ofstream(root / "single.json") << single;
        const Composed decoded = compose(root, "", {"--restart", "single.json"});
        if (KINOMTL_EXPECT(decoded.error.empty() && decoded.options.restart,
                           "a decode restart of one stage composes: " + decoded.error)) {
            const config::ltx2::GenerateOptions& o = decoded.options;
            KINOMTL_EXPECT(o.stages == 1 && o.width == 512 && o.height == 320 &&
                               o.restart->latents == at / "parent.safetensors" &&
                               o.output_prefix == "parent_stage1_decode",
                           "one stage decodes again at its size, named for stage 1");
            std::vector<std::string> warnings;
            const text::Value record =
                config::ltx2::restart_record(*o.restart, {}, o.seed, warnings);
            KINOMTL_EXPECT(
                text::dump_json(
                    *record.find("inputs")->find("final_latents")->find("metadata_mismatches"),
                    text::JsonLayout::compact) ==
                    R"({"final":{"declared":"false","expected":"true"}})",
                "one stage's latents are expected labeled stage 1 and final");
        }
        const Composed either =
            compose(root, "", {"--restart", "single.json", "--latent-stage", "stage-1"});
        KINOMTL_EXPECT(either.error.empty() && either.options.restart &&
                           either.options.restart->latents == at / "parent.safetensors",
                       "either latent stage reads one stage's one file: " + either.error);
        const Composed doubled =
            compose(root, "", {"--restart", "single.json", "--restart-from", "stage-2"});
        KINOMTL_EXPECT(
            doubled.error.empty() && doubled.options.restart && doubled.options.stages == 2 &&
                doubled.options.width == 1024 && doubled.options.height == 640 &&
                doubled.options.restart->latents == at / "parent.safetensors",
            "a stage-2 restart of one stage runs two at twice its size: " + doubled.error);
        const std::string kept =
            compose(root, "",
                    {"--restart", "single.json", "--restart-from", "stage-2", "--stages", "1"})
                .error;
        KINOMTL_EXPECT(kept.contains("stages belongs to an earlier stage"),
                       "a stage-2 restart keeps its two stages: " + kept);
    }

    // An LTX-2.5 conversion that left its stages unset ran one stage, its one latent file its
    // final latents: a decode restart decodes it again, a --stages 1 beside it changes nothing,
    // and a stage-2 restart refines it at twice the size in two stages.
    {
        std::string converted = run_log("ltx2", "parent.safetensors");
        const std::string values = R"("width": 512},)";
        converted.replace(converted.find(values), values.size(),
                          R"("width": 512, "hdr": "ACESCCT", "hdr_reference": "clip.mp4"},)");
        for (std::size_t at = converted.find(R"("2.3")"); at != std::string::npos;
             at = converted.find(R"("2.3")", at)) {
            converted.replace(at, 5, R"("2.5")");
        }
        const std::string stage1_output = R"("stage_1_latents": "parent_stage1.safetensors",)";
        converted.replace(converted.find(stage1_output), stage1_output.size(), "");
        std::ofstream(root / "converted.json") << converted;
        const Composed decoded = compose(root, "", {"--restart", "converted.json"});
        if (KINOMTL_EXPECT(decoded.error.empty() && decoded.options.restart,
                           "a decode restart of a conversion composes: " + decoded.error)) {
            config::ltx2::GenerateOptions o = decoded.options;
            config::ltx2::resolve_stages(o, ltx2::ModelGeneration::ltx25);
            KINOMTL_EXPECT(o.stages == 1 && o.restart->latents == at / "parent.safetensors" &&
                               o.output_prefix == "parent_stage1_decode",
                           "its unset stages resolve to its one stage, decoded again");
        }
        const std::string same =
            compose(root, "", {"--restart", "converted.json", "--stages", "1"}).error;
        KINOMTL_EXPECT(same.empty(), "--stages 1 is the stage count it ran: " + same);
        const Composed doubled =
            compose(root, "", {"--restart", "converted.json", "--restart-from", "stage-2"});
        KINOMTL_EXPECT(doubled.error.empty() && doubled.options.stages == 2 &&
                           doubled.options.width == 1024 && doubled.options.height == 640,
                       "a stage-2 restart of the conversion runs two stages at twice its size: " +
                           doubled.error);
    }

    // A current-format log must name current options, even under the input warning policy.
    for (const std::vector<std::string>& args : std::vector<std::vector<std::string>>{
             {"--restart", "old.json"}, {"--restart", "old.json", "--unknown-keys", "warn"}}) {
        const Composed unknown = compose(root, "", args);
        KINOMTL_EXPECT(unknown.error.find("app_cache_dir names no option") != std::string::npos,
                       "unknown saved options are refused: " + unknown.error);
    }

    // Every runtime selection is required in the current format; no old-default backfill.
    const std::string fixture = run_log("ltx2", "parent.safetensors");
    const text::Value recorded =
        text::from_json(text::parse_json(std::as_bytes(std::span(fixture))));
    check_unified_image_restarts(root, recorded);
    check_reference_video_restarts(root, recorded);
    {
        text::Value broken = recorded;
        broken.set("status", text::Value::from_integer(1));
        std::ofstream(root / "status.json") << text::dump_json(broken, text::JsonLayout::compact);
        KINOMTL_EXPECT(
            compose(root, "", {"--restart", "status.json"}).error.find("status must be a string") !=
                std::string::npos,
            "a malformed status is still refused");
    }
    for (const std::string_view option : config::ltx2::kResolvedRestartOptions) {
        for (const bool omitted : {true, false}) {
            text::Value broken = recorded;
            text::Value& settings = *broken.find("configuration");
            if (omitted) {
                settings.erase(option);
            } else {
                settings.set(option, text::Value::make_null());
            }
            std::ofstream(root / "missing.json")
                << text::dump_json(broken, text::JsonLayout::compact);
            const Composed missing = compose(root, "", {"--restart", "missing.json"});
            KINOMTL_EXPECT(!missing.error.empty(), "missing resolved " + std::string(option));
        }
    }
    // Write the real producer's settings and read them again without an effective_config block.
    // The report is for inspection; it is no longer a fallback source for restart behavior.
    const Composed parent =
        compose(root, "frames = 121\n",
                {"--duration", "2", "--width", "512", "--height", "320", "--seed",
                 "18446744073709551615", "--first-frame-marker", "always", "--no-generate-audio",
                 "--rank26", "off", "--noise-stream", "mlx", "--set",
                 "images=[{path=\"a.png\",frame_index=\"last\",stage1_strength=0.8}]"});
    if (KINOMTL_EXPECT(parent.error.empty(), "the run to save composes: " + parent.error)) {
        text::Value own = recorded;
        own.set("configuration", saved_configuration(parent));
        own.erase("effective_config");
        own.find("generation")
            ->set("video_shape", text::Value::make_array(
                                     {text::Value::from_integer(1), text::Value::from_integer(3),
                                      text::Value::from_integer(49), text::Value::from_integer(320),
                                      text::Value::from_integer(512)}));
        std::ofstream(root / "own.json") << text::dump_json(own, text::JsonLayout::compact);
        const Composed resumed = compose(root, "",
                                         {"--restart", "own.json", "--restart-from", "stage-2",
                                          "--set", "images[0].stage2_strength=0.25"});
        if (KINOMTL_EXPECT(resumed.error.empty(), "a produced log restarts: " + resumed.error)) {
            KINOMTL_EXPECT(
                resumed.options.frames == 49 && resumed.options.seed == UINT64_MAX &&
                    resumed.options.mark_first_frame && !resumed.options.generate_audio &&
                    resumed.options.noise_backend == NoiseBackend::mlx &&
                    !resumed.options.rank26_feed_forward && !resumed.options.rank26_projections,
                "saved runtime choices survive a stage-2 restart");
            KINOMTL_EXPECT(
                resumed.configuration.saved.find("sparse_attention_refinement")->as_string() ==
                    "routing",
                "a new run's routing default is retained on restart");
        }
        for (const std::vector<std::string>& args : std::vector<std::vector<std::string>>{
                 {"--restart", "own.json", "--restart-from", "stage-2", "--set",
                  "images[0].stage1_strength=0.4"},
                 {"--restart", "own.json", "--set", "images[0].stage2_strength=0.25"}}) {
            KINOMTL_EXPECT(
                compose(root, "", args).error.find("images belongs to an earlier stage") !=
                    std::string::npos,
                "image locks compare the completed stage's profile after indexed edits");
        }
    }

    // A chunked run's log records the exposure it resolved in its configuration, which every record
    // holds: a stage-2 restart of an interrupted run replays it, with --chunk-exposure auto too,
    // and its own --chunk-exposure wins; a decode restart keeps it, taking auto and keep, and an
    // audio restart leaves it out with the chunks. A run log written before that replays what a
    // completed run's report records, and an interrupted run's, which records none, leaves the
    // exposure to the refine.
    {
        using kinomtl::ltx2::ChunkExposure;
        // The exposure a restart of `run` from `stage` runs with, or its refusal.
        const auto exposure = [&](const std::string& run, const std::string& stage,
                                  std::vector<std::string> more) -> std::string {
            std::vector<std::string> args = {"--restart", run, "--restart-from", stage};
            args.insert(args.end(), more.begin(), more.end());
            const Composed c = compose(root, "", args);
            if (!c.error.empty()) {
                return c.error;
            }
            return !c.options.chunks                                   ? "unchunked"
                   : c.options.chunks->exposure == ChunkExposure::keep ? "keep"
                                                                       : "off";
        };
        const Composed chunked =
            compose(root,
                    "chunk_frames = 25\nchunk_carry_frames = 17\n"
                    "chunk_blend_frames = 9\nchunk_decode = \"whole\"\n",
                    {"--prompt", "a boat", "--frames", "33", "--width", "512", "--height", "320"});
        if (KINOMTL_EXPECT(chunked.error.empty() && chunked.options.chunks &&
                               chunked.options.chunks->exposure == ChunkExposure::keep,
                           "the chunked run composes: " + chunked.error)) {
            const text::Value saved = saved_configuration(chunked);
            const text::Value* recorded_chunked = saved.find("chunked");
            KINOMTL_EXPECT(recorded_chunked != nullptr &&
                               recorded_chunked->is(text::Value::Kind::boolean) &&
                               recorded_chunked->as_bool(),
                           "a layout alone records the run as chunked");
            const text::Value* recorded_exposure = saved.find("chunk_exposure");
            KINOMTL_EXPECT(recorded_exposure != nullptr &&
                               recorded_exposure->is(text::Value::Kind::string) &&
                               recorded_exposure->as_string() == "keep",
                           "the run log's configuration records the exposure the run resolved");
            // An interrupted record: the configuration and the stations finished, no report.
            text::Value aborted = recorded;
            aborted.set("status", text::Value::from_string("aborted"));
            aborted.set("configuration", saved);
            aborted.erase("effective_config");
            aborted.erase("generation");
            aborted.erase("output_fingerprints");
            text::Value finished;
            finished.set("stage_1_latents", text::Value::from_string("parent_stage1.safetensors"));
            finished.set("text_conditioning", text::Value::from_string("parent_text.safetensors"));
            aborted.set("outputs", finished);
            std::ofstream(root / "aborted_chunked.json")
                << text::dump_json(aborted, text::JsonLayout::compact);
            for (const auto& [more, expected] :
                 std::vector<std::pair<std::vector<std::string>, std::string>>{
                     {{}, "keep"},
                     {{"--chunk-exposure", "auto"}, "keep"},
                     {{"--chunk-exposure", "off"}, "off"}}) {
                const std::string got = exposure("aborted_chunked.json", "stage-2", more);
                KINOMTL_EXPECT(got == expected, "a stage-2 restart of an interrupted chunked run " +
                                                    text::join(more, " ") + ": " + got);
            }
            // A completed record of the same run, its exposure in its configuration.
            text::Value completed = recorded;
            completed.set("configuration", saved);
            completed.find("generation")->find("video_shape")->items().at(2) =
                text::Value::from_integer(chunked.options.frames);
            std::ofstream(root / "completed_chunked.json")
                << text::dump_json(completed, text::JsonLayout::compact);
            const Composed replay = compose(
                root, "", {"--restart", "completed_chunked.json", "--restart-from", "decode"});
            KINOMTL_EXPECT(
                replay.error.empty() && replay.options.frames == 33 && replay.options.chunks &&
                    replay.options.chunks->frames == 25 &&
                    replay.options.chunks->carry_frames == 17 &&
                    replay.options.chunks->blend_frames == 9 &&
                    replay.options.chunks->decode == kinomtl::ltx2::ChunkDecode::whole,
                "a 33-frame decode restart keeps the saved chunk layout: " + replay.error);
            for (const auto& [more, expected] :
                 std::vector<std::pair<std::vector<std::string>, std::string>>{
                     {{}, "keep"},
                     {{"--chunk-exposure", "auto"}, "keep"},
                     {{"--chunk-exposure", "keep"}, "keep"}}) {
                const std::string got = exposure("completed_chunked.json", "decode", more);
                KINOMTL_EXPECT(got == expected, "a decode restart of a chunked run " +
                                                    text::join(more, " ") + ": " + got);
            }
            KINOMTL_EXPECT(exposure("completed_chunked.json", "decode", {"--chunk-exposure", "off"})
                               .contains("chunk_exposure belongs to an earlier stage"),
                           "a decode restart refuses another exposure than the saved run's");
            const Composed audio = compose(
                root, "", {"--restart", "completed_chunked.json", "--restart-from", "audio"});
            KINOMTL_EXPECT(
                audio.error.empty() && !audio.options.chunks &&
                    audio.configuration.intent.find("chunk_exposure") == nullptr,
                "an audio restart leaves the exposure out with the chunks: " + audio.error);
        }
        // Run logs written before the configuration recorded the exposure.
        text::Value older = recorded;
        older.find("configuration")->set("chunked", text::Value::from_bool(true));
        text::Value report;
        report.set("chunk_exposure", text::Value::from_string("keep"));
        older.set("report", report);
        std::ofstream(root / "older_completed.json")
            << text::dump_json(older, text::JsonLayout::compact);
        older.erase("report");
        older.set("status", text::Value::from_string("aborted"));
        std::ofstream(root / "older_aborted.json")
            << text::dump_json(older, text::JsonLayout::compact);
        const std::string older_completed = exposure("older_completed.json", "stage-2", {});
        const std::string older_aborted = exposure("older_aborted.json", "stage-2", {});
        KINOMTL_EXPECT(older_completed == "keep" && older_aborted == "off",
                       "an older run log replays its completed report's exposure, " +
                           older_completed + ", and an interrupted one's, which records none, " +
                           "is off: " + older_aborted);
    }

    // A stage-2 restart reads stage 1's latents and the saved text station.
    const Composed stage2 =
        compose(root, "", {"--restart", "run.json", "--restart-from", "stage-2"});
    if (KINOMTL_EXPECT(stage2.error.empty() && stage2.options.restart,
                       "a stage-2 restart composes: " + stage2.error)) {
        const config::ltx2::GenerateOptions& o = stage2.options;
        KINOMTL_EXPECT(o.restart->latent_stage == "stage-1" &&
                           o.restart->latents == at / "parent_stage1.safetensors" &&
                           o.text_conditioning == at / "parent_text.safetensors" &&
                           o.output_prefix == "parent_stage2",
                       "stage 1's latents and the saved text station");
    }
    // A decode of stage 1's latents, with a seed of its own, which the stage leaves open.
    const Composed early =
        compose(root, "", {"--restart", "run.json", "--latent-stage", "stage-1", "--seed", "9"});
    if (KINOMTL_EXPECT(early.error.empty() && early.options.restart,
                       "a decode of stage 1's latents composes: " + early.error)) {
        const config::ltx2::GenerateOptions& o = early.options;
        KINOMTL_EXPECT(o.restart->latents == at / "parent_stage1.safetensors" && o.seed == 9 &&
                           o.output_prefix == "parent_stage1_decode",
                       "stage 1's latents, a seed of its own");
        const text::Value effective = config::ltx2::effective_record(
            early.configuration, early.options, "v.mp4", ltx2::ModelGeneration::ltx23);
        const text::Value* latent_stage = effective.find("latent_stage");
        KINOMTL_EXPECT(latent_stage != nullptr && latent_stage->is(text::Value::Kind::string) &&
                           latent_stage->as_string() == "stage-1",
                       "the latent stage named, in the effective configuration");
    }

    // Sparse attention locks by its effect on the stages a restart keeps: a stage-2 restart stage
    // 1's taus, and its dense layers and the refinement only when stage 1 ran sparse; a decode both
    // stages'. run.json ran dense with refinement off; sparse.json ran stage 1 at tau 1 and
    // sparse2.json stage 2 on auto, both with routing.
    for (const auto& [name, schedule] : std::vector<std::pair<std::string, std::string>>{
             {"sparse.json", R"("stage1_sparse_attention": "1")"},
             {"sparse2.json", R"("stage2_sparse_attention": "auto")"}}) {
        std::string sparse = run_log("ltx2", "parent.safetensors");
        const std::string refinement = R"("sparse_attention_refinement": "off")";
        sparse.replace(sparse.find(refinement), refinement.size(),
                       R"("sparse_attention_refinement": "routing", )" + schedule);
        std::ofstream(root / name) << sparse;
    }
    const auto restart_error = [&](const std::string& run, const std::string& stage,
                                   const std::vector<std::string>& extra) {
        std::vector<std::string> args{"--restart", run, "--restart-from", stage};
        args.insert(args.end(), extra.begin(), extra.end());
        return compose(root, "", args).error;
    };
    struct SparseRestart {
        std::string run, stage;
        std::vector<std::string> args;
        std::string refused;  // the field refused, or empty where the restart composes
    };
    const std::string dense8 = "dense,dense,dense,dense,dense,dense,dense,dense";
    for (const SparseRestart& c : std::vector<SparseRestart>{
             {"run.json", "stage-2", {"--sparse-attention-refinement", "all"}, ""},
             {"run.json", "stage-2", {"--stage1-dense-layers", "none"}, ""},
             {"run.json", "stage-2", {"--stage1-sparse-attention", dense8}, ""},
             {"run.json", "stage-2", {"--stage1-sparse-attention", "1-8=dense"}, ""},
             {"run.json", "stage-2", {"--stage2-sparse-attention", "auto"}, ""},
             {"run.json", "stage-2", {"--stage1-sparse-attention", "1"}, "stage1_sparse_attention"},
             {"run.json",
              "stage-2",
              {"--stage1-sparse-attention", "8=1"},
              "stage1_sparse_attention"},
             {"sparse.json", "stage-2", {"--stage1-sparse-attention", "1,1,1,1,1,1,1,1"}, ""},
             {"sparse.json", "stage-2", {"--stage1-sparse-attention", "1-8=1.0"}, ""},
             {"sparse.json", "stage-2", {"--stage1-dense-layers", "0-0"}, ""},
             {"sparse.json",
              "stage-2",
              {"--stage2-sparse-attention", "auto", "--stage2-dense-layers", "none"},
              ""},
             {"sparse.json",
              "stage-2",
              {"--stage1-sparse-attention", "1.5"},
              "stage1_sparse_attention"},
             {"sparse.json",
              "stage-2",
              {"--stage1-sparse-attention", "1-7=1"},
              "stage1_sparse_attention"},
             {"sparse.json", "stage-2", {"--stage1-dense-layers", "none"}, "stage1_dense_layers"},
             {"sparse.json",
              "stage-2",
              {"--sparse-attention-refinement", "all"},
              "sparse_attention_refinement"},
             {"run.json", "decode", {"--sparse-attention-refinement", "first-order"}, ""},
             {"run.json", "decode", {"--stage2-sparse-attention", "1-3=dense"}, ""},
             {"run.json", "decode", {"--stage2-dense-layers", "none"}, ""},
             {"run.json",
              "decode",
              {"--stage2-sparse-attention", "auto"},
              "stage2_sparse_attention"},
             {"sparse.json",
              "decode",
              {"--sparse-attention-refinement", "off"},
              "sparse_attention_refinement"},
             {"sparse2.json", "stage-2", {"--sparse-attention-refinement", "all"}, ""},
             {"sparse2.json", "decode", {"--stage2-sparse-attention", "1,1.25,1.5"}, ""},
             {"sparse2.json", "decode", {"--stage2-dense-layers", "none"}, "stage2_dense_layers"},
             {"sparse2.json",
              "decode",
              {"--sparse-attention-refinement", "all"},
              "sparse_attention_refinement"}}) {
        const std::string error = restart_error(c.run, c.stage, c.args);
        const std::string label =
            c.run + " " + c.stage + " " + text::join(c.args, " ") + ": " + error;
        if (c.refused.empty()) {
            KINOMTL_EXPECT(error.empty(), "the same effect restarts: " + label);
        } else {
            KINOMTL_EXPECT(
                error.find(c.refused + " belongs to an earlier stage") != std::string::npos,
                "another effect is refused: " + label);
        }
    }
    const Composed kept = compose(root, "",
                                  {"--restart", "sparse.json", "--restart-from", "stage-2",
                                   "--stage2-sparse-attention", "auto"});
    if (KINOMTL_EXPECT(kept.error.empty(), "a sparse stage 1's restart composes: " + kept.error)) {
        const ltx2::StageSparseAttention& first = kept.options.stage1_sparse_attention;
        const ltx2::StageSparseAttention& second = kept.options.stage2_sparse_attention;
        KINOMTL_EXPECT(first.taus == std::vector<std::optional<double>>(8, 1.0) &&
                           first.dense_layers == std::vector<std::int64_t>{0} &&
                           first.refinement.error_routing && !first.refinement.first_order,
                       "the saved stage 1's sparse attention, as it ran");
        const std::vector<std::optional<double>> automatic{1.0, 1.25, 1.5};
        KINOMTL_EXPECT(second.taus == automatic && second.refinement == first.refinement,
                       "stage 2's schedule from auto, the saved refinement");
    }
    check_text_to_audio_restart(root, at);
    check_audio_restart(root, at);
    check_video_restart(root, at);
    check_refined_run_restart(root, at);
    check_adapter_window_restart(root);
}

// Several seeds: in order, a seed listed twice kept, from the command line or a file; a run for
// each, with its seed and no list, the seed joined to a given prefix or output as _sSEED and the
// default prefix naming it already; one seed's run the options as given; and an output with a seed
// listed twice refused, since it would name one file twice.
void check_seeds(const fs::path& dir) {
    const Composed listed = compose(dir, "", {"--seeds", "5,6,5"});
    const std::vector<std::uint64_t> five_six_five = {5, 6, 5};
    const std::vector<std::uint64_t> seven_eight = {7, 8};
    KINOMTL_EXPECT(listed.error.empty() && listed.options.seeds == five_six_five &&
                       compose(dir, "seeds = [7, 8]", {}).options.seeds == seven_eight,
                   "seeds in order, a seed listed twice kept, from the command line or a file: " +
                       listed.error);
    const std::vector<config::ltx2::GenerateOptions> runs = config::ltx2::seed_runs(listed.options);
    KINOMTL_EXPECT(runs.size() == 3 && runs[0].seed == 5 && runs[1].seed == 6 &&
                       runs[2].seed == 5 && runs[1].seeds.empty() && runs[1].output.empty() &&
                       runs[1].output_prefix.empty(),
                   "a run for each seed, with its seed and no list, the default prefix naming it");
    const auto named = [&](std::vector<std::string> args) {
        args.insert(args.end(), {"--seeds", "5,6"});
        return config::ltx2::seed_runs(compose(dir, "", std::move(args)).options);
    };
    const Composed generated =
        compose(dir, "", {"--output-dir", "out", "--output-prefix", "scene", "--seeds", "5,6"});
    const auto prefixed = config::ltx2::seed_runs(generated.options);
    const std::vector<config::ltx2::GenerateOptions> exact = named({"--output", "out/scene.mp4"});
    KINOMTL_EXPECT(prefixed.size() == 2 && prefixed[0].output_prefix == "scene_s5" &&
                       prefixed[1].output_prefix == "scene_s6" && exact.size() == 2 &&
                       exact[0].output == "out/scene_s5.mp4" &&
                       exact[1].output == "out/scene_s6.mp4",
                   "the seed joined to a given prefix or output as _sSEED");
    if (prefixed.size() == 2) {
        const std::string sidecar = config::ltx2::effective_config(
            generated.configuration, prefixed[1], "out/scene_s6_20261026_180831.mp4",
            ltx2::ModelGeneration::ltx23);
        const Composed replay = compose(dir, sidecar, {"--output-suffix", "take2"});
        KINOMTL_EXPECT(replay.error.empty() && replay.options.output.empty() &&
                           replay.options.output_dir == "out" &&
                           replay.options.output_prefix == "scene_s6" &&
                           replay.options.output_suffix == "take2" && replay.options.seed == 6 &&
                           replay.options.seeds.empty(),
                       "a suffix on a seed's sidecar keeps its per-run prefix: " + replay.error);
    }
    const std::vector<config::ltx2::GenerateOptions> single =
        config::ltx2::seed_runs(compose(dir, "", {"--output", "out/scene.mp4"}).options);
    KINOMTL_EXPECT(
        single.size() == 1 && single[0].seed == 42 && single[0].output == "out/scene.mp4",
        "one seed's run is the options as given");
    std::string twice;
    try {
        config::ltx2::seed_runs(
            compose(dir, "", {"--output", "scene.mp4", "--seeds", "5,6,5"}).options);
    } catch (const config::ConfigError& error) {
        twice = error.what();
    }
    KINOMTL_EXPECT(twice == "output names one video for each seed, and seed 5 is listed twice",
                   "an output with a seed listed twice is refused: " + twice);
}

// The help shows each option KinoMTL runs, and `config inspect` lists every option. A record's
// member flags follow its item flag, each its own entry with its value's name, in the members'
// order, a member's --no- spelling right after its flag: every flag the record takes.
void check_listings() {
    const config::Model& model = config::model_named("ltx2");
    const std::string help = cli::generate_options_help(model);
    const std::string inspect = config::inspect_options_json(model);
    for (const config::GenerateField& field : model.fields()) {
        KINOMTL_EXPECT(
            inspect.find("{\"name\": \"" + std::string(field.path) + "\"") != std::string::npos,
            "config inspect lists " + std::string(field.path));
        if (field.support != config::FieldSupport::runs) {
            continue;
        }
        const std::string_view flag = field.flags.front();
        const std::string shown = field.action == config::FieldAction::boolean
                                      ? "--[no-]" + std::string(flag.substr(2))
                                      : std::string(flag);
        KINOMTL_EXPECT(help.find("\n  " + shown + " ") != std::string::npos ||
                           help.find("\n  " + shown + "\n") != std::string::npos,
                       "the help shows " + shown);
        if (field.action != config::FieldAction::record) {
            continue;
        }
        // The entries' first lines, in order: the item's, then each member flag's.
        const auto with_value = [](const std::string& spelled, const std::string& metavar) {
            return metavar.empty() ? spelled : spelled + " " + metavar;
        };
        std::vector<std::string> entries = {with_value(field.flags.front(), field.metavar) + "\n"};
        for (const config::MemberFlag& member : field.member_flags) {
            KINOMTL_EXPECT(!member.help.empty(), member.flag + " has help");
            entries.push_back(with_value(member.flag, member.metavar) + "\n");
            const std::string negated = "--no-" + member.flag.substr(2);
            if (std::ranges::contains(field.false_flags, negated)) {
                entries.push_back(member.metavar.empty()
                                      ? negated + "\n"
                                      : negated + "\n      as " + member.flag + " false\n");
            }
        }
        std::size_t at = help.find("\n  " + entries.front());
        bool consecutive = at != std::string::npos && entries.size() == field.flags.size();
        for (std::size_t i = 1; consecutive && i < entries.size(); ++i) {
            const std::size_t next = help.find("\n  " + entries[i], at + 1);
            consecutive = next != std::string::npos && help.find("\n  --", at + 1) == next;
            at = next;
        }
        KINOMTL_EXPECT(consecutive, "the help lists every flag of " + field.path +
                                        ", its member flags right after " + field.flags.front());
    }
}

// Similarity ratios, close-match suggestions and standard-library float spellings.
void check_text() {
    KINOMTL_EXPECT(text::sequence_ratio("widht", "width") == 0.8 &&
                       text::sequence_ratio("strenght", "strength") == 0.875 &&
                       text::sequence_ratio("ab", "ba") == 0.5 &&
                       text::sequence_ratio("abc", "xyz") == 0.0 &&
                       text::sequence_ratio("", "") == 1.0,
                   "the similarity ratio, 2 M / T");
    const std::vector<std::string> known = {"fps",    "frames", "height",     "images",
                                            "prompt", "seed",   "vae_tiling", "width"};
    KINOMTL_EXPECT(text::close_match("frame", known) == "frames" &&
                       text::close_match("seeed", known) == "seed" &&
                       text::close_match("vae_tile", known) == "vae_tiling" &&
                       !text::close_match("xyzzy", known),
                   "the closest name at a ratio of 0.6 or more, none below");
    const std::pair<double, std::string> floats[] = {
        {24.0, "24.0"},
        {0.65, "0.65"},
        {1e-05, "1e-05"},
        {1e16, "1e+16"},
        {1e15, "1e+15"},
        {-0.0, "-0.0"},
        {123456789.123456789, "123456789.12345679"},
        {5e-324, "5e-324"},
        {0.0001, "1e-04"},
        {2.5e-7, "2.5e-07"},
        {1234567890123456789.0, "1234567890123456768.0"}};
    for (const auto& [value, text] : floats) {
        KINOMTL_EXPECT(text::toml_float(value) == text,
                       "the float " + text + " spelled " + text::toml_float(value));
    }
}

// A path's suffix compared in ASCII lowercase, for any option's suffixes: capitals take it, and the
// Kelvin sign, which Unicode lowers to k, does not.
void check_suffix_case() {
    config::GenerateField field;
    field.path = "output";
    field.type = config::FieldType::path;
    field.suffixes = {".mkv"};
    const auto refusal = [&](const std::string& path) -> std::string {
        try {
            config::admit_value(config::model_named("ltx2"), config::Admission{"test"}, field,
                                text::Value::from_string(path), "output");
        } catch (const Error& error) {
            return error.what();
        }
        return "";
    };
    KINOMTL_EXPECT(refusal("a.MKV").empty() && !refusal("a.M\xe2\x84\xaaV").empty(),
                   "a suffix in capitals, and not with the Kelvin sign for k");
    KINOMTL_EXPECT(refusal("a.mov") == "test: output takes a path ending in .mkv, not \"a.mov\"",
                   "another suffix: " + refusal("a.mov"));
}

}  // namespace

int main() {
    return test::run("generate_config", [] {
        test::clear_configuration_environment();
        test::TemporaryDirectory dir;
        check_messages(dir.path);
        check_support(dir.path);
        check_starter(dir.path);
        check_layers(dir.path);
        check_reference_video_options(dir.path);
        check_unified_image_config(dir.path);
        check_effective(dir.path);
        check_parsing_and_rules(dir.path);
        check_environment(dir.path);
        check_output_naming(dir.path);
        check_cleared_adapter_settings(dir.path);
        check_authored_clear(dir.path);
        check_unknown_keys(dir.path);
        check_set_and_print(dir.path);
        check_path_spelling(dir.path);
        check_saved_configuration(dir.path);
        check_restart(dir.path);
        check_seeds(dir.path);
        check_listings();
        check_text();
        check_suffix_case();
    });
}
