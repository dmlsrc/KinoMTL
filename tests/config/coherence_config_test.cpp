// Temporal coherence as a configuration asks for it (config/ltx2/coherence.hpp).
//
// The options bind: each stage's strength, 0 unless given, and its sigma window in the adapters'
// band grammar with a tau after @; the window of latent frames, 9 unless given, or all; the
// conditions, scale or keep. Each step's tau over the schedule its stage runs: the draft's 8, 4 and
// 2 steps, the distilled three-step refine and the one-step refines, a step taking the first band
// that holds the level it starts from. The refusals: a window beside its stage's strength 0, a
// window that holds no step of its stage, the frames or the conditions beside both strengths 0, an
// even window, a negative strength or tau, the refine's beside one stage but a strength of 0 (and
// once an LTX-2.5 conversion's one stage resolves), any of them in text to audio but a strength of
// 0, beside a frozen video and at an audio restart, a strength on one latent frame, a step's tau
// past FP32's range, a strength's or a band's. A layer that
// turns a stage off clears its window below, and with both off the frames and the conditions; one
// that restates a strength keeps them. A stage-2 restart locks the draft's options, and the frames
// and conditions while the draft ran coherence, and leaves the refine's open; a decode restart
// locks them all; a window in another spelling is no change. The locks compare the taus each step
// takes: a draft whose window gives every step 0 took no gain, and a strength or window that gives
// each step the same tau is no change, at either restart. The request, the plan's text and the run
// log's record, and the effective configuration, which writes the options given and reads back.
// AdaIN auto and anchored beside a refine step that takes the gain warn that the gauge was
// calibrated without it.
#include <format>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "cli/generate_arguments.hpp"
#include "config/generate_config.hpp"
#include "config/ltx2/adain.hpp"
#include "config/ltx2/binding.hpp"
#include "config/ltx2/coherence.hpp"
#include "config/ltx2/resolved_config.hpp"
#include "config/ltx2/stage_adapters.hpp"
#include "config/ltx2/stage_locks.hpp"
#include "config/model.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/coherence.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/text/toml.hpp"
#include "kinomtl/text/value.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using ltx2::CoherenceConditions;
namespace fs = std::filesystem;

config::ltx2::GenerateOptions bound(std::vector<std::string_view> arguments) {
    return config::ltx2::bind_options(cli::compose_generate(arguments));
}

std::string refusal(std::vector<std::string_view> arguments) {
    return test::thrown([&] { bound(std::move(arguments)); });
}

// Options for a run of `arguments` with its stages resolved and stage adapters bound on LTX-2.5.
config::ltx2::GenerateOptions resolved(std::vector<std::string_view> arguments) {
    const config::GenerateConfiguration configuration = cli::compose_generate(arguments);
    config::ltx2::GenerateOptions options = config::ltx2::bind_options(configuration);
    config::ltx2::resolve_stages(options, ltx2::ModelGeneration::ltx25);
    config::ltx2::add_stage_adapters(options, configuration.effective);
    return options;
}

// Each step's tau in stage `stage` of a run of `arguments`.
std::vector<double> taus(std::vector<std::string_view> arguments, int stage) {
    const config::ltx2::GenerateOptions options = resolved(std::move(arguments));
    return options.coherence.stage(stage).step_taus(config::ltx2::stage_schedule(options, stage));
}

text::Value values(const std::string& toml) {
    return text::from_toml(text::parse_toml("model_generation = \"2.5\"\n" + toml));
}

void check_binding() {
    const auto plain = bound({});
    KINOMTL_EXPECT(
        plain.coherence == ltx2::CoherenceRequest{} && plain.coherence.stage1.strength == 0.0 &&
            plain.coherence.stage2.strength == 0.0 && plain.coherence.stage1.sigma_window.empty() &&
            plain.coherence.frames == 9 && plain.coherence.conditions == CoherenceConditions::scale,
        "unset: both stages off, every step, 9-frame windows, conditions scaled");
    const auto given =
        bound({"--draft-coherence", "4", "--draft-coherence-sigma-window", "0.95@2, 0.95:0",
               "--refiner-coherence", "2.5", "--refiner-coherence-sigma-window", "0.9",
               "--coherence-frames", "17", "--coherence-conditions", "keep"});
    KINOMTL_EXPECT(
        given.coherence.stage1.strength == 4.0 && given.coherence.stage2.strength == 2.5 &&
            given.coherence.stage1.sigma_window ==
                (std::vector<ltx2::SigmaBand>{{0.95, 1.0, 2.0}, {0.0, 0.95, std::nullopt}}) &&
            ltx2::sigma_window_text(given.coherence.stage2.sigma_window) == "1:0.9" &&
            given.coherence.frames == 17 && given.coherence.conditions == CoherenceConditions::keep,
        "both stages' strengths and windows, the frames and keep");
    KINOMTL_EXPECT(
        bound({"--draft-coherence", "4", "--coherence-frames", "all"}).coherence.frames == 0,
        "all is the whole clip, frames 0");
}

void check_schedules() {
    using Taus = std::vector<double>;
    // The draft's three schedules, every step but those the band leaves out.
    KINOMTL_EXPECT(taus({"--draft-coherence", "4"}, 1) == Taus(8, 4.0) &&
                       taus({"--draft-coherence", "4", "--draft-steps", "4"}, 1) == Taus(4, 4.0),
                   "without a window, every draft step");
    const std::vector<std::string_view> skip_first = {"--draft-coherence", "4",
                                                      "--draft-coherence-sigma-window", "0.99:0"};
    const auto with = [](std::vector<std::string_view> arguments,
                         std::vector<std::string_view> more) {
        arguments.insert(arguments.end(), more.begin(), more.end());
        return arguments;
    };
    KINOMTL_EXPECT(taus(with(skip_first, {"--draft-steps", "4"}), 1) == (Taus{0, 4, 4, 4}) &&
                       taus(with(skip_first, {"--draft-steps", "2"}), 1) == (Taus{0, 4}) &&
                       taus(skip_first, 1) == (Taus{0, 0, 4, 4, 4, 4, 4, 4}),
                   "0.99:0 skips the four- and two-step drafts' first step, and the eight-step "
                   "draft's first two, the second starting at 0.99375");
    KINOMTL_EXPECT(taus({"--draft-coherence", "4", "--draft-steps", "4",
                         "--draft-coherence-sigma-window", "0:0.99"},
                        1) == taus(with(skip_first, {"--draft-steps", "4"}), 1),
                   "a band's ends in either order are one band");
    KINOMTL_EXPECT(taus({"--draft-coherence", "4", "--draft-coherence-sigma-window",
                         "0.95@2,0.95:0", "--draft-steps", "4"},
                        1) == (Taus{2, 2, 4, 4}),
                   "gentle early, full later: the first band holding a level gives its tau");
    // The refine: the distilled three steps and the one-step refines.
    KINOMTL_EXPECT(taus({"--refiner-coherence", "4", "--refiner-coherence-sigma-window", "1:0.9"},
                        2) == (Taus{4, 0, 0}) &&
                       taus({"--refiner-coherence", "4"}, 2) == Taus(3, 4.0),
                   "the three-step refine, its first step alone or every one");
    KINOMTL_EXPECT(taus({"--refiner", "sol25-adapter", "--refiner-coherence", "3",
                         "--refiner-coherence-sigma-window", "1:0.9"},
                        2) == (Taus{3}) &&
                       taus({"--refiner-steps", "1", "--refiner-coherence", "3"}, 2) == (Taus{3}) &&
                       taus({"--refiner", "sol25", "--refiner-coherence", "3"}, 2) == (Taus{3}),
                   "a one-step refine, from high or mid, takes its one step");
    KINOMTL_EXPECT(
        refusal({"--refiner", "sol25-adapter", "--refiner-noise", "mid", "--refiner-coherence", "3",
                 "--refiner-coherence-sigma-window", "1:0.9"})
            .contains("refiner_coherence_sigma_window 1:0.9 holds no level a refine "
                      "step starts from (0.725)"),
        "a band no step of the refine's schedule starts in is refused");
    KINOMTL_EXPECT(refusal({"--draft-coherence", "4", "--draft-steps", "4",
                            "--draft-coherence-sigma-window", "0.2:0.1"})
                       .contains("holds no level a draft step starts from (1, 0.975, 0.909375, "
                                 "0.725)"),
                   "a band no draft step starts in is refused, naming the levels");
}

// The draft window's help and its example: the example, which the help names, leaves out the
// default eight-step draft's first step alone, as the help says.
void check_window_help() {
    const config::GenerateField& field =
        *config::model_named("ltx2").find_field("draft_coherence_sigma_window");
    const std::string example = field.example.substr(1, field.example.size() - 2);  // TOML text
    KINOMTL_EXPECT(field.help.contains("such as " + example +
                                       " for every step of the default eight-step draft but the "
                                       "first") &&
                       taus({"--draft-coherence", "4", "--draft-coherence-sigma-window", example},
                            1) == (std::vector<double>{0, 4, 4, 4, 4, 4, 4, 4}),
                   "the help's example window, " + example +
                       ", leaves out the default draft's first step alone");
}

void check_refusals() {
    KINOMTL_EXPECT(
        refusal({"--draft-coherence-sigma-window", "0.99:0"}) ==
                "draft_coherence_sigma_window picks the draft steps draft_coherence applies at, "
                "and draft_coherence is 0, which leaves the stage out: give draft_coherence above "
                "0, or leave draft_coherence_sigma_window out" &&
            refusal({"--draft-coherence", "4", "--refiner-coherence-sigma-window", "0.9"})
                .starts_with("refiner_coherence_sigma_window picks the refine steps "
                             "refiner_coherence applies at, and refiner_coherence is 0"),
        "a window beside its stage's strength 0");
    for (const std::string_view option : {"--coherence-frames", "--coherence-conditions"}) {
        const std::string_view value = option == "--coherence-frames" ? "17" : "keep";
        const std::string name =
            option == "--coherence-frames" ? "coherence_frames" : "coherence_conditions";
        KINOMTL_EXPECT(
            refusal({option, value}) ==
                    name +
                        " shapes temporal coherence, and draft_coherence and "
                        "refiner_coherence are 0, which leave it out: give either "
                        "above 0, or leave " +
                        name + " out" &&
                refusal({"--draft-coherence", "0", option, value}).contains(name) &&
                bound({"--refiner-coherence", "1", option, value}).coherence.stage2.strength == 1.0,
            name + " beside both strengths 0, and with either above 0");
    }
    KINOMTL_EXPECT(
        refusal({"--draft-coherence", "4", "--coherence-frames", "8"})
                .contains("\"all\", or an odd number of latent frames from 3") &&
            refusal({"--draft-coherence", "4", "--coherence-frames", "1"}).contains("coherence") &&
            refusal({"--draft-coherence", "4", "--coherence-frames", "some"})
                .contains("coherence") &&
            refusal({"--draft-coherence", "-1"}).contains("coherence") &&
            refusal({"--draft-coherence", "4", "--draft-coherence-sigma-window", "0.9@-1"})
                .contains("takes a finite tau from 0 after @, not -1") &&
            refusal({"--draft-coherence", "4", "--draft-coherence-sigma-window", "1.5:0.95"})
                .contains("takes levels from 0 to 1, not 1.5") &&
            refusal({"--draft-coherence", "4", "--draft-coherence-sigma-window", "0.9,,0.5"})
                .contains("empty band") &&
            refusal({"--coherence-conditions", "drop"}).contains("coherence"),
        "an even or too small window, a negative strength or tau, a band past 1 or empty, and an "
        "unknown treatment");
    // One stage: the draft's options take its one stage, and it has no refine.
    KINOMTL_EXPECT(
        bound({"--stages", "1", "--draft-coherence", "4"}).coherence.stage1.strength == 4.0 &&
            refusal({"--stages", "1", "--refiner-coherence", "4"}) ==
                "refiner_coherence takes the refine's steps, and stages 1 runs no refine: leave "
                "refiner_coherence out, or give draft_coherence for the one stage" &&
            refusal({"--stages", "1", "--draft-coherence", "4", "--refiner-coherence-sigma-window",
                     "0.9"})
                .contains("refiner_coherence_sigma_window"),
        "one stage takes the draft's options and refuses the refine's");
    // A tau the GPU's FP32 cannot hold, from a strength or a band's tau, on the default draft; the
    // largest FP32 holds is taken.
    KINOMTL_EXPECT(
        refusal({"--draft-coherence", "1e39"})
                .contains("draft_coherence gives draft step 1 a tau of 1e+39, past the range of "
                          "FP32") &&
            refusal({"--draft-coherence", "4", "--draft-coherence-sigma-window", "0:1@1e39"})
                .contains("draft_coherence_sigma_window gives draft step 1 a tau of 1e+39") &&
            refusal({"--refiner-coherence", "1e39"})
                .contains("refiner_coherence gives refine step 1 a tau of") &&
            bound({"--draft-coherence", "3e38"}).coherence.stage1.strength == 3e38,
        "a tau past FP32's range is refused, a strength's or a band's");
    KINOMTL_EXPECT(refusal({"--stages", "1", "--refiner-coherence", "0"}) == "none" &&
                       refusal({"--no-generate-video", "--refiner-coherence", "0"}) == "none",
                   "a refine strength of 0 asks for nothing, so one stage and text to audio take "
                   "it");
    auto conversion =
        bound({"--hdr", "ACESCCT", "--hdr-reference", "reference.mov", "--refiner-coherence", "4"});
    KINOMTL_EXPECT(test::thrown([&] {
                       config::ltx2::resolve_stages(conversion, ltx2::ModelGeneration::ltx25);
                   })
                       .contains("refiner_coherence takes the refine's steps, and this run's one "
                                 "stage has no refine"),
                   "and once an LTX-2.5 conversion's one stage resolves");
    // Text to audio, which has no video; a strength of 0 asks for nothing.
    for (const std::vector<std::string_view>& given :
         {std::vector<std::string_view>{"--draft-coherence", "4"},
          std::vector<std::string_view>{"--refiner-coherence", "2"},
          std::vector<std::string_view>{"--coherence-frames", "9"},
          std::vector<std::string_view>{"--draft-coherence-sigma-window", "0.9"}}) {
        std::vector<std::string_view> arguments = {"--no-generate-video"};
        arguments.insert(arguments.end(), given.begin(), given.end());
        KINOMTL_EXPECT(
            refusal(arguments).contains(
                "steadies the video's frames over time, and a text-to-audio run "
                "(generate_video = false) has no video"),
            std::string(given[0]) + " is refused in text to audio: " + refusal(arguments));
    }
    KINOMTL_EXPECT(refusal({"--no-generate-video", "--draft-coherence", "0"}) == "none",
                   "text to audio takes a strength of 0, which asks for nothing");
    // A frozen video and an audio restart hold their video as it is.
    KINOMTL_EXPECT(
        test::thrown([] {
            config::ltx2::check_coherence(
                values("frozen_video = \"clip.mp4\"\ndraft_coherence "
                       "= 4.0\n"));
        })
                .contains("draft_coherence steadies the video a run generates, and a run of "
                          "frozen_video holds its video as it is") &&
            test::thrown([] {
                config::ltx2::check_coherence(
                    values("restart_from = \"audio\"\ncoherence_conditions = \"keep\"\n"));
            }).contains("an audio restart holds its video as it is") &&
            test::thrown([] {
                config::ltx2::check_coherence(
                    values("frozen_video = \"clip.mp4\"\ndraft_coherence = 0.0\n"));
            }) == "none",
        "a frozen video and an audio restart refuse what asks for coherence, and take a strength "
        "of 0");
    KINOMTL_EXPECT(
        refusal({"--frames", "1", "--draft-coherence", "4"})
                .contains("measures attention between latent frames, and frames 1 is one") &&
            bound({"--frames", "9", "--draft-coherence", "4"}).coherence.stage1.strength == 4.0,
        "one latent frame has no other frame to attend to; two do");
}

void check_layers() {
    const test::TemporaryDirectory directory;
    const fs::path file = directory.path / "coherence.toml";
    std::ofstream(file) << "draft_coherence = 4.0\ndraft_coherence_sigma_window = \"0.99:0\"\n"
                           "refiner_coherence_sigma_window = \"0.9\"\nrefiner_coherence = 2.0\n"
                           "coherence_frames = 17\ncoherence_conditions = \"keep\"\n";
    const std::string path = file.string();
    const auto draft_off = bound({"--config", path, "--draft-coherence", "0"});
    KINOMTL_EXPECT(draft_off.coherence.stage1.strength == 0.0 &&
                       draft_off.coherence.stage1.sigma_window.empty() &&
                       draft_off.coherence.stage2.strength == 2.0 &&
                       !draft_off.coherence.stage2.sigma_window.empty() &&
                       draft_off.coherence.frames == 17 &&
                       draft_off.coherence.conditions == CoherenceConditions::keep,
                   "a draft at 0 clears the lower layer's draft window, and keeps the rest while "
                   "the refine runs");
    const auto both_off =
        bound({"--config", path, "--draft-coherence", "0", "--refiner-coherence", "0"});
    KINOMTL_EXPECT(both_off.coherence == ltx2::CoherenceRequest{},
                   "both at 0 clear both windows, the frames and the conditions");
    const auto again = bound({"--config", path, "--draft-coherence", "3"});
    KINOMTL_EXPECT(again.coherence.stage1.strength == 3.0 &&
                       ltx2::sigma_window_text(again.coherence.stage1.sigma_window) == "0.99:0" &&
                       again.coherence.frames == 17,
                   "a strength above 0 keeps the lower layer's window and frames");
}

void check_restart_locks() {
    const config::Model& model = config::model_named("ltx2");
    const auto refused = [&](const std::string& current, const std::string& parent,
                             const std::string& stage) {
        try {
            config::ltx2::refuse_restart_changes(model, values(current), values(parent), stage);
        } catch (const Error& error) {
            return std::string(error.what());
        }
        return std::string();
    };
    const std::string draft = "draft_coherence = 4.0\ndraft_coherence_sigma_window = \"0:0.99\"\n";
    const std::string refine = "refiner_coherence = 4.0\n";
    KINOMTL_EXPECT(
        refused("draft_coherence = 2.0\n", "", "stage-2")
                .contains("draft_coherence belongs to an earlier stage: The saved stage-1 "
                          "latents already embody the draft.") &&
            refused("draft_coherence = 4.0\ndraft_coherence_sigma_window = \"0:0.5\"\n", draft,
                    "stage-2")
                .contains("draft_coherence_sigma_window belongs to an earlier stage") &&
            refused(draft + "coherence_frames = 17\n", draft, "stage-2")
                .contains("coherence_frames belongs to an earlier stage: The saved stage-1 "
                          "latents already embody the draft's temporal coherence.") &&
            refused(draft + "coherence_conditions = \"keep\"\n", draft, "stage-2")
                .contains("coherence_conditions belongs to an earlier stage"),
        "a stage-2 restart locks the draft's options, and the frames and conditions it ran with");
    KINOMTL_EXPECT(
        refused(refine + "refiner_coherence_sigma_window = \"0.9\"\n", "", "stage-2").empty() &&
            refused(refine + "coherence_frames = 17\ncoherence_conditions = \"keep\"\n", "",
                    "stage-2")
                .empty() &&
            refused(draft + refine, draft, "stage-2").empty() &&
            refused("draft_coherence = 4.0\ndraft_coherence_sigma_window = \"0:0.990\"\n", draft,
                    "stage-2")
                .empty() &&
            refused("draft_coherence = 4.0\ndraft_coherence_sigma_window = \"0.99:0\"\n", draft,
                    "stage-2")
                .empty(),
        "and leaves the refine's open, the frames and conditions too when the draft ran none; a "
        "window in another spelling, high to low against a run log's low to high among them, is "
        "no change");
    KINOMTL_EXPECT(
        refused(refine, "", "decode").contains("refiner_coherence belongs to an earlier stage") &&
            refused(refine + "refiner_coherence_sigma_window = \"0.9\"\n", refine, "decode")
                .contains("refiner_coherence_sigma_window belongs to an earlier stage") &&
            refused(refine + "coherence_frames = \"all\"\n", refine, "decode")
                .contains("coherence_frames") &&
            refused(draft + refine, draft + refine, "decode").empty() &&
            refused("coherence_frames = 9\n", "", "decode").empty(),
        "a decode restart locks them all; the default written out is no change");
    // By the tau each step of the saved four-step draft took: a window that gives every step 0 is
    // a draft without the gain, whose frames and conditions are free and which turning off does
    // not change; another window that gives each step the same tau is no change; other taus are.
    const std::string four = "draft_steps = 4\ndraft_coherence = 4.0\n";
    const std::string zero = four + "draft_coherence_sigma_window = \"0:1@0\"\n";
    const std::string skip_first = four + "draft_coherence_sigma_window = \"0:0.99\"\n";
    KINOMTL_EXPECT(
        refused(zero + "coherence_frames = 17\n", zero, "stage-2").empty() &&
            refused(zero + "coherence_conditions = \"keep\"\n", zero, "stage-2").empty() &&
            refused("draft_steps = 4\n", zero, "stage-2").empty(),
        "a draft whose window gives every step 0 took no gain: its frames and "
        "conditions are free, and its strength may be 0");
    KINOMTL_EXPECT(
        refused(four + "draft_coherence_sigma_window = \"0:0.98\"\n", skip_first, "stage-2")
                .empty() &&
            refused(four + "draft_coherence_sigma_window = \"0:0.95\"\n", skip_first, "stage-2")
                .contains("draft_coherence_sigma_window belongs to an earlier stage") &&
            refused("draft_steps = 4\ndraft_coherence = 2.0\ndraft_coherence_sigma_window = "
                    "\"0:0.99\"\n",
                    skip_first, "stage-2")
                .contains("draft_coherence belongs to an earlier stage"),
        "0:0.98 for 0:0.99 gives the four-step draft the same taus, no change; other steps or "
        "another tau are refused");
    const std::string first_refine = "refiner_coherence = 4.0\nrefiner_coherence_sigma_window = ";
    KINOMTL_EXPECT(
        refused(first_refine + "\"0.8:1\"\n", first_refine + "\"0.9:1\"\n", "decode").empty() &&
            refused(first_refine + "\"0.7:1\"\n", first_refine + "\"0.9:1\"\n", "decode")
                .contains("refiner_coherence_sigma_window belongs to an earlier stage"),
        "a decode restart compares the refine's by its taus too");
}

void check_text() {
    const auto text = [](std::vector<std::string_view> arguments, int stage) {
        const config::ltx2::GenerateOptions options = resolved(std::move(arguments));
        return config::ltx2::coherence_stage_text(options.coherence, stage,
                                                  config::ltx2::stage_schedule(options, stage));
    };
    KINOMTL_EXPECT(text({}, 1) == "off" && text({"--draft-coherence", "4"}, 2) == "off",
                   "a stage without coherence is off");
    KINOMTL_EXPECT(
        text({"--draft-coherence", "4"}, 1) ==
                "tau 4 on every step of 8, 9-frame windows, conditions scaled" &&
            text({"--draft-coherence", "4", "--draft-steps", "4", "--draft-coherence-sigma-window",
                  "0.99:0", "--coherence-frames", "all", "--coherence-conditions", "keep"},
                 1) ==
                "tau 4 on steps 2 to 4 of 4 (sigma window 0.99:0), the whole clip, conditions "
                "kept" &&
            text({"--refiner-coherence", "2", "--refiner-coherence-sigma-window", "0.9:1"}, 2) ==
                "tau 2 on step 1 of 3 (sigma window 1:0.9), 9-frame windows, conditions scaled" &&
            text({"--draft-coherence", "4", "--draft-steps", "4", "--draft-coherence-sigma-window",
                  "0.95@2,0:0.95"},
                 1) ==
                "tau by step 2, 2, 4, 4 (sigma window 1:0.95@2,0.95:0), 9-frame windows, "
                "conditions scaled",
        "every step, a run of steps, one step, and a tau by step");
}

void check_records() {
    const config::ltx2::GenerateOptions options = resolved(
        {"--draft-coherence", "4", "--draft-steps", "4", "--draft-coherence-sigma-window", "0.99:0",
         "--refiner", "sol25-adapter", "--refiner-coherence", "2", "--coherence-frames", "all"});
    const text::Value record = config::ltx2::coherence_record(options);
    const text::Value* draft = record.find("draft");
    const text::Value* refine = record.find("refine");
    const auto reals = [](const text::Value* list) {
        std::vector<double> out;
        for (const text::Value& item : list->items()) {
            out.push_back(item.as_real());
        }
        return out;
    };
    KINOMTL_EXPECT(draft->find("strength")->as_real() == 4.0 &&
                       draft->find("sigma_window")->as_string() == "0.99:0" &&
                       reals(draft->find("taus")) == (std::vector<double>{0, 4, 4, 4}) &&
                       refine->find("strength")->as_real() == 2.0 &&
                       refine->find("sigma_window")->is(text::Value::Kind::null) &&
                       reals(refine->find("taus")) == (std::vector<double>{2}) &&
                       record.find("frames")->as_string() == "all" &&
                       record.find("conditions")->as_string() == "scale",
                   "the run log's record: each stage's strength, window and taus by step");
    const config::ltx2::GenerateOptions draft_only =
        resolved({"--draft-coherence", "4", "--refiner-coherence", "2", "--stop-after", "stage-1"});
    const text::Value draft_record = config::ltx2::coherence_record(draft_only);
    KINOMTL_EXPECT(draft_record.find("draft")->find("taus") != nullptr &&
                       draft_record.find("refine")->find("taus") == nullptr &&
                       draft_record.find("refine")->find("strength")->as_real() == 2.0 &&
                       draft_record.find("frames")->as_integer() == 9,
                   "a draft records the refine's options for a restart, and its taus none");
}

void check_effective() {
    const test::TemporaryDirectory directory;
    const config::GenerateConfiguration configuration = cli::compose_generate(
        {"--prompt", "a cat", "--draft-coherence", "4", "--draft-coherence-sigma-window",
         "0.95@2,0:0.95", "--refiner-coherence", "2", "--coherence-conditions", "keep",
         "--stop-after", "stage-1"});
    config::ltx2::GenerateOptions options = config::ltx2::bind_options(configuration);
    config::ltx2::resolve_stages(options, ltx2::ModelGeneration::ltx25);
    const text::Value record = config::ltx2::effective_record(
        configuration, options, directory.path / "clip.mp4", ltx2::ModelGeneration::ltx25);
    KINOMTL_EXPECT(
        record.find("draft_coherence")->as_real() == 4.0 &&
            record.find("draft_coherence_sigma_window")->as_string() == "1:0.95@2,0.95:0" &&
            record.find("refiner_coherence")->as_real() == 2.0 &&
            record.find("coherence_conditions")->as_string() == "keep" &&
            record.find("coherence_frames") == nullptr &&
            record.find("refiner_coherence_sigma_window") == nullptr,
        "the effective configuration writes the options given, and only them, its window high to "
        "low");
    const std::string toml = config::ltx2::effective_config(
        configuration, options, directory.path / "clip.mp4", ltx2::ModelGeneration::ltx25);
    const fs::path file = directory.path / "effective.toml";
    std::ofstream(file) << toml;
    KINOMTL_EXPECT(bound({"--config", file.string()}).coherence == options.coherence,
                   "a draft's effective configuration reads back with its coherence");
    const config::GenerateConfiguration plain = cli::compose_generate({"--prompt", "a cat"});
    config::ltx2::GenerateOptions plain_options = config::ltx2::bind_options(plain);
    config::ltx2::resolve_stages(plain_options, ltx2::ModelGeneration::ltx25);
    const text::Value plain_record = config::ltx2::effective_record(
        plain, plain_options, directory.path / "clip.mp4", ltx2::ModelGeneration::ltx25);
    KINOMTL_EXPECT(plain_record.find("draft_coherence") == nullptr &&
                       plain_record.find("coherence_frames") == nullptr,
                   "a run without coherence writes none of its options");
}

void check_adain_warning() {
    const auto calibrated = resolved({"--refiner", "sol25-adapter"});
    KINOMTL_EXPECT(calibrated.adapters.size() == 1 && calibrated.origins.size() == 1 &&
                       calibrated.origins.front().keyword == "sol25" &&
                       calibrated.adapters.front().step_strengths(
                           2, config::ltx2::stage_schedule(calibrated, 2)) == std::vector{1.0},
                   "the coherence warning fixtures refine with SoL at strength 1");
    const auto warnings = [](std::vector<std::string_view> arguments) {
        const config::ltx2::GenerateOptions options = resolved(std::move(arguments));
        return config::ltx2::adain_warnings(options, ltx2::ModelGeneration::ltx25);
    };
    for (const std::string_view mode : {"auto", "anchored"}) {
        const std::string lead = std::format("AdaIN {} runs out of its calibration", mode);
        const auto refine =
            warnings({"--refiner", "sol25-adapter", "--adain", mode, "--refiner-coherence", "4"});
        KINOMTL_EXPECT(refine.size() == 1 && refine[0].starts_with(lead) &&
                           refine[0].contains("temporal coherence runs, and the gauge was "
                                              "calibrated without its gain"),
                       std::format("{} beside a refine step that takes the gain warns that its "
                                   "calibration is provisional",
                                   mode));
        // A strength whose window gives the refine's one step tau 0 runs no gain there; the
        // draft's gain is in the stage-1 latent, which the gauge reads as it is.
        KINOMTL_EXPECT(
            warnings({"--refiner", "sol25-adapter", "--adain", mode, "--refiner-coherence", "4",
                      "--refiner-coherence-sigma-window", "0:1@0"})
                    .empty() &&
                warnings({"--refiner", "sol25-adapter", "--adain", mode, "--draft-coherence", "4"})
                    .empty(),
            std::format("{} warns nothing for a gain no refine step takes", mode));
        // The distilled three steps, out of the calibration anyway: the gain named by its steps'
        // taus, the window giving the last two tau 4 or every step tau 0.
        const auto later = warnings({"--adain", mode, "--refiner-coherence", "4",
                                     "--refiner-coherence-sigma-window", "1:0.8@0,0.8:0"});
        const auto none = warnings({"--adain", mode, "--refiner-coherence", "4",
                                    "--refiner-coherence-sigma-window", "1:0.8@0,0.8:0@0"});
        KINOMTL_EXPECT(
            !later.empty() && later[0].starts_with(lead) &&
                later[0].contains("temporal coherence runs") && !none.empty() &&
                none[0].starts_with(lead) && !none[0].contains("temporal coherence"),
            std::format("{} on three refine steps names the gain where a step takes it", mode));
    }
    KINOMTL_EXPECT(
        warnings({"--refiner", "sol25-adapter", "--adain", "2", "--refiner-coherence", "4"})
            .empty(),
        "a factor beside the gain warns nothing");
}

}  // namespace

int main() {
    return test::run("coherence_config", [] {
        test::clear_configuration_environment();
        check_binding();
        check_schedules();
        check_window_help();
        check_refusals();
        check_layers();
        check_restart_locks();
        check_text();
        check_records();
        check_effective();
        check_adain_warning();
    });
}
