// Stage 2's AdaIN as a configuration asks for it (config/ltx2/adain.hpp) and its calibration
// (config/ltx2/adain_calibration.hpp).
//
// The options bind: adain a factor, past 1 too, or auto; the target given or the refine's; the
// spread at match or a factor; the guard; the region levels and their window. The refusals: a
// target beside a factor, a window or a saturation restore without region levels, an even window, a
// saturation restore other than off, any of them given to a run of one stage or text to audio, a
// factor past 4. A layer that gives adain a factor clears a lower layer's target, and one that
// gives region 0 its window; a layer that restates auto keeps them. A decode restart locks the
// options as they resolve, auto among them, and a stage-2 restart leaves them open. The request
// takes the refine's calibration: each refiner's target and warning level, a target given, the
// gauge; at a stage-2 restart that changes none of the options its refine is made of, the saved
// run's calibration whole from its run log, a target the restart gives aside and a given one it
// sets back to auto taking the replayed refine's calibrated target, whatever this build's rules
// would take; at one of the same refiner and steps, the offset its saved run used; with
// adain_offset measured, which only the restart's own layers give, the one its saved run's final
// measured, its region levels' share left out; else the refine's. The calibration follows the
// refine the run runs, the steps of its schedule and the strength each adapter runs at on each
// stage-2 step, the SoL refiner adapter alone at strength 1 on every step on its own targets taking
// sol25-adapter's whether named or given, at one strength between 0 and 1 the nearer measured
// end's, provisional, and borrowing the refiner's own numbers for any other adapters and its lowest
// target for steps it lists none for; lvladikov's one-step adapter, by refiner_steps 1 or
// --refiner lv-1step, a draft's among them, takes the distilled one step's, and a stage-2 restart
// that restates it in its other spelling replays the saved calibration. A measured restart
// composed from a run log that changes stage 2 but for AdaIN's own options, its refine coherence
// or its audio alone, its seed or noise stream, whose adapter keyword finds another file, that
// reads saved inputs other than the saved run wrote, or whose stage 2 runs on files other than the
// saved run recorded, another snapshot of a repository and another video VAE among them, or that
// it recorded no identity for, measures no offset and replays the saved one, and auto's warning
// says why; a restart warns of each snapshot moved. The warnings of auto and of a retrying guard
// out of calibration, and none on it. The plan's text. The run log's record, read back as a saved
// run's AdaIN, and a record without its readings read as one without them. The calibration file:
// the built-in one reads, holds a refine for every refiner and its steps, every refiner choice's
// one step by the refine it runs, and a file with a key, a count, a mark or a number out of place
// is refused, naming it, and its anchored section, the frozen texture estimate copied from its
// probe file, reads, a malformed one refused. The effective configuration writes the sub-options
// only when given, and a draft's reads back. Anchored (--adain anchored) and its detail,
// background and fallback: defaults, values and ranges, refusals beside a factor, auto, a spread
// factor, a retrying guard, one stage and text to audio, the target and the measured offset beside
// it, the layers, the request's estimate, the plan's text, its warnings off what was tested, the
// run log's record, restart locks, the effective configuration, and a stage-2 restart that keeps
// its options and replays the saved calibration.
#include "config/ltx2/adain.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "cli/generate_arguments.hpp"
#include "config/fingerprints.hpp"
#include "config/generate_config.hpp"
#include "config/ltx2/adain_calibration.hpp"
#include "config/ltx2/adapter_report.hpp"
#include "config/ltx2/binding.hpp"
#include "config/ltx2/coherence.hpp"
#include "config/ltx2/refiner.hpp"
#include "config/ltx2/resolved_config.hpp"
#include "config/ltx2/restart.hpp"
#include "config/ltx2/stage_adapters.hpp"
#include "config/ltx2/stage_locks.hpp"
#include "config/model.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/adain.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/text/toml.hpp"
#include "kinomtl/text/value.hpp"
#include "kinomtl/text/write.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using ltx2::AdainGuard;
namespace fs = std::filesystem;

config::ltx2::GenerateOptions bound(std::vector<std::string_view> arguments) {
    return config::ltx2::bind_options(cli::compose_generate(arguments));
}

std::string refusal(std::vector<std::string_view> arguments) {
    return test::thrown([&] { bound(std::move(arguments)); });
}

text::Value values(const std::string& toml) {
    return text::from_toml(text::parse_toml("model_generation = \"2.5\"\n" + toml));
}

void check_binding() {
    const auto plain = bound({});
    const auto parts = bound({"--adain", "2.5", "--adain-spread", "1", "--adain-guard", "retry",
                              "--adain-region", "2", "--adain-region-window", "9"});
    const auto automatic = bound({"--adain", "auto", "--adain-target", "0.7"});
    KINOMTL_EXPECT(!plain.adain.automatic && plain.adain.factor == 1.0 && !plain.adain.target &&
                       !plain.adain.spread && plain.adain.guard == AdainGuard::warn &&
                       plain.adain.region == 0.0 && plain.adain.region_window == 5 &&
                       plain.adain.given.empty(),
                   "unset: a factor of 1, match, the guard warning, no region levels");
    KINOMTL_EXPECT(parts.adain.factor == 2.5 && parts.adain.spread == 1.0 &&
                       parts.adain.guard == AdainGuard::retry && parts.adain.region == 2.0 &&
                       parts.adain.region_window == 9 && parts.adain.given == "adain",
                   "a factor past 1, the spread, the guard, the region levels and their window");
    KINOMTL_EXPECT(automatic.adain.automatic && automatic.adain.target == 0.7 &&
                       bound({"--adain-guard", "off"}).adain.guard == AdainGuard::off &&
                       bound({"--adain-spread", "match"}).adain.given == "adain_spread",
                   "auto and its target; the guard off; match given");
}

void check_refusals() {
    KINOMTL_EXPECT(refusal({"--adain-target", "0.7"})
                           .contains("adain_target sets what adain auto lands the final at, and "
                                     "adain is 1 (the default)") &&
                       refusal({"--adain", "2", "--adain-target", "auto"})
                           .contains("and adain is 2: give adain = \"auto\""),
                   "a target beside a factor, the default's or a given one, auto among targets");
    for (const std::string_view option : {"--adain-region-window", "--adain-region-saturation"}) {
        const std::string value = option == "--adain-region-window" ? "7" : "off";
        KINOMTL_EXPECT(
            refusal({option, value}).contains("shapes the region levels, and adain_region is 0") &&
                refusal({"--adain-region", "0", option, value}).contains("adain_region is 0"),
            std::string(option) + " without region levels is refused");
    }
    KINOMTL_EXPECT(
        refusal({"--adain-region", "1", "--adain-region-window", "4"})
                .contains("adain_region_window takes an odd number of tokens from 3 to 15") &&
            refusal({"--adain-region", "1", "--adain-region-window", "17"})
                .contains("adain_region_window") &&
            refusal({"--adain-region", "1", "--adain-region-saturation", "auto"})
                .contains("is not implemented: the saturation restore") &&
            refusal({"--adain-region", "1", "--adain-region-saturation", "1.2"})
                .contains("is not implemented") &&
            bound({"--adain-region", "1", "--adain-region-saturation", "off"}).adain.region == 1.0,
        "an even or too wide window, and a saturation restore other than off");
    KINOMTL_EXPECT(
        refusal({"--adain", "4.5"}).contains("adain") &&
            refusal({"--adain-spread", "5"}).contains("adain_spread") &&
            refusal({"--adain-region", "4.5"}).contains("adain_region") &&
            refusal({"--adain", "auto", "--adain-target", "1.6"}).contains("adain_target"),
        "values past their limits");
    for (const std::string_view option :
         {"--adain-target", "--adain-spread", "--adain-guard", "--adain-region"}) {
        const std::string value = option == "--adain-guard"    ? "off"
                                  : option == "--adain-target" ? "auto"
                                                               : "1";
        const std::string one = refusal({"--stages", "1", option, value});
        const std::string audio = refusal({"--no-generate-video", option, value});
        KINOMTL_EXPECT(one.contains("shapes stage 2's AdaIN, which restyles the upscaled latent, "
                                    "and stages 1 runs no upscale") &&
                           audio.contains("a text-to-audio run (generate_video = false) has no "
                                          "stage 2"),
                       std::string(option) + " is refused for one stage and text to audio: " + one +
                           " / " + audio);
    }
    // Once an LTX-2.5 conversion's one stage resolves.
    auto conversion =
        bound({"--hdr", "ACESCCT", "--hdr-reference", "reference.mov", "--adain-guard", "retry"});
    KINOMTL_EXPECT(test::thrown([&] {
                       config::ltx2::resolve_stages(conversion, ltx2::ModelGeneration::ltx25);
                   }).contains("adain_guard shapes stage 2's AdaIN"),
                   "and once an LTX-2.5 conversion's one stage resolves");
    KINOMTL_EXPECT(bound({"--adain", "auto", "--stop-after", "stage-1"}).adain.automatic,
                   "a draft keeps auto for the restart that finishes it");
}

void check_layers() {
    const test::TemporaryDirectory directory;
    const fs::path file = directory.path / "adain.toml";
    std::ofstream(file) << "adain = \"auto\"\nadain_target = 0.7\nadain_region = 2.0\n"
                           "adain_region_window = 9\n";
    const std::string path = file.string();
    const auto factor = bound({"--config", path, "--adain", "2"});
    const auto off = bound({"--config", path, "--adain-region", "0"});
    const auto again = bound({"--config", path, "--adain", "auto", "--adain-region", "3"});
    KINOMTL_EXPECT(
        factor.adain.factor == 2.0 && !factor.adain.target && factor.adain.region_window == 9,
        "a factor in a higher layer clears a lower layer's target");
    KINOMTL_EXPECT(off.adain.automatic && off.adain.target == 0.7 && off.adain.region == 0.0 &&
                       off.adain.region_window == 5,
                   "region 0 in a higher layer clears a lower layer's window");
    KINOMTL_EXPECT(again.adain.automatic && again.adain.target == 0.7 &&
                       again.adain.region == 3.0 && again.adain.region_window == 9,
                   "restating auto, or region levels, keeps the target and the window");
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
    for (const std::string option :
         {"adain_target = 0.7", "adain_spread = 1.0", "adain_guard = \"retry\"",
          "adain_region = 2.0", "adain_region_window = 7"}) {
        const std::string name = option.substr(0, option.find(' '));
        KINOMTL_EXPECT(
            refused(option, "", "decode").contains(name + " belongs to an earlier stage") &&
                refused(option, option, "decode").empty() && refused(option, "", "stage-2").empty(),
            name + ": locked at a decode restart, open at stage 2");
    }
    KINOMTL_EXPECT(refused("adain_guard = \"warn\"", "", "decode").empty() &&
                       refused("adain_spread = \"match\"", "", "decode").empty(),
                   "a default written out is no change");
}

// Options for a run of `arguments` with its stages resolved and the draft's and the refiner's
// adapters added, as the runner holds them when it asks for AdaIN.
config::ltx2::GenerateOptions resolved(
    std::vector<std::string_view> arguments,
    ltx2::ModelGeneration generation = ltx2::ModelGeneration::ltx25) {
    const config::GenerateConfiguration configuration = cli::compose_generate(arguments);
    config::ltx2::GenerateOptions options = config::ltx2::bind_options(configuration);
    config::ltx2::resolve_stages(options, generation);
    config::ltx2::add_stage_adapters(options, configuration.effective);
    return options;
}

// The request of a run of `options` on LTX-2.5.
ltx2::AdainRequest resolved_request(const config::ltx2::GenerateOptions& options) {
    return config::ltx2::adain_request(options, ltx2::ModelGeneration::ltx25);
}

// The output_fingerprints a run log in `at` records for the saved inputs a stage-2 restart reads,
// run_stage1.safetensors and run_text.safetensors, as they are now.
std::string recorded_stations(const fs::path& at) {
    return R"({"stage_1_latents": ")" + config::file_sha256(at / "run_stage1.safetensors") +
           R"(", "text_conditioning": ")" + config::file_sha256(at / "run_text.safetensors") +
           R"("})";
}

std::string recorded_adapters(const config::ltx2::GenerateOptions& options) {
    const auto profile = ltx2::adapter_profile_for_stage(options.adapters, 2,
                                                         config::ltx2::stage_schedule(options, 2));
    text::Value receipts = text::Value::make_array();
    for (const auto& adapter : profile) {
        const auto modified = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::file_clock::to_sys(fs::last_write_time(adapter.path))
                                      .time_since_epoch())
                                  .count();
        receipts.items().push_back(config::ltx2::adapter_report({
            .stage = 2,
            .path = adapter.path,
            .strength = adapter.strength,
            .exclude = adapter.exclude,
            .include = adapter.include,
            .file_size = fs::file_size(adapter.path),
            .modified_ns = modified,
            .step_strengths = adapter.step_strengths,
        }));
    }
    return text::dump_json(receipts, text::JsonLayout::compact);
}

// A stage-2 restart as the runner admits it before its AdaIN: the files its stage 2 found,
// `found`, compared with the saved run's record, and the saved inputs it reads with the identities
// the saved run's log records for them, as its restart block finds them.
void admit_restart(config::ltx2::GenerateOptions& options,
                   std::span<const std::pair<std::string, fs::path>> found) {
    config::ltx2::compare_restart_adapters(options);
    options.restart->stage2_file_changes =
        config::ltx2::stage2_file_changes(*options.restart, found);
    std::vector<std::string> warned;
    options.restart->station_changes = config::ltx2::station_changes(
        *options.restart, config::ltx2::restart_record(*options.restart, options.text_conditioning,
                                                       options.seed, warned));
}

void check_request() {
    const config::ltx2::AdainCalibrationData& data = config::ltx2::adain_calibration();
    const ltx2::AdainRequest distilled = resolved_request(resolved({}));
    const ltx2::AdainRequest sol = resolved_request(
        resolved({"--refiner", "sol25-adapter", "--adain", "auto", "--adain-spread", "1.5",
                  "--adain-region", "2", "--adain-region-window", "3", "--adain-guard", "retry"}));
    const ltx2::AdainRequest given = resolved_request(
        resolved({"--refiner", "sol25-adapter", "--adain", "auto", "--adain-target", "0.45"}));
    const ltx2::AdainRequest one_step = resolved_request(resolved({"--refiner-steps", "1"}));
    KINOMTL_EXPECT(
        !distilled.automatic && distilled.factor == 1.0 && distilled.guard == AdainGuard::warn &&
            distilled.gauge && distilled.gauge->full == data.gauge.full &&
            distilled.calibration.target == 0.8 && !distilled.calibration.warning_level &&
            distilled.calibration.floor == 1.0 && distilled.calibration.cap == 4.0,
        "the distilled three steps: AdaIN 1, the gauge, target 0.8 and no warning "
        "level");
    KINOMTL_EXPECT(sol.automatic && sol.factor == 0.0 && sol.spread == 1.5 && sol.region == 2.0 &&
                       sol.region_window == 3 && sol.guard == AdainGuard::retry &&
                       sol.calibration.target == 0.6 && sol.calibration.warning_level == 0.85 &&
                       sol.calibration.slope == 0.68 && sol.calibration.offset == 0.10 &&
                       sol.calibration.region_share == 0.11 && given.calibration.target == 0.45 &&
                       one_step.calibration.target == 0.25 &&
                       one_step.calibration.warning_level == 0.35,
                   "sol25-adapter's calibration with its parts, a target given, and the distilled "
                   "one step's levels");
    const ltx2::AdainRequest sol25 = resolved_request(resolved({"--refiner", "sol25"}));
    KINOMTL_EXPECT(
        sol.calibration.provisional == "the region levels raise it by 0.11 per unit of strength" &&
            sol25.calibration.provisional == "its level for sol25, 0.85, is untested" &&
            given.calibration.provisional.empty() && distilled.calibration.provisional.empty(),
        "the guard level's provisional reasons, for the guard's own warnings");
    KINOMTL_EXPECT(
        config::ltx2::adain_text(distilled) == "1, to the stage-1 latent's statistics" &&
            config::ltx2::adain_text(sol) ==
                "auto (target 0.6), to the stage-1 latent's statistics, spread 1.5; "
                "region levels 2 in 3-token windows; guard retry past 1.07" &&
            config::ltx2::adain_text(resolved_request(resolved({"--adain", "0"}))) == "off",
        "the plan's text: the push, its parts and the guard's level with the region "
        "levels' share, or off");

    // A stage-2 restart of the same draft and refine replays the saved run's offset, and with
    // adain_offset measured takes the saved final's.
    config::ltx2::GenerateOptions restart =
        resolved({"--refiner", "sol25-adapter", "--adain", "auto"});
    config::ltx2::RestartPlan plan;
    plan.stage = "stage-2";
    plan.stage2_adapter_changes.emplace();
    plan.stage2_file_changes.emplace();  // stage 2's files found to be the saved run's
    plan.station_changes.emplace();      // and the saved inputs it reads
    plan.source_adain = config::ltx2::SavedAdain{.refiner = "sol25-adapter",
                                                 .steps = 1,
                                                 .strength = 1.0,
                                                 .refine_start = 0.909375,
                                                 .region = 2.0,
                                                 .offset = 0.25,
                                                 .start = 1.2,
                                                 .final = 0.95};
    restart.restart = plan;
    const ltx2::AdainRequest replayed = resolved_request(restart);
    restart.adain.offset_measured = true;
    const config::ltx2::AdainRefineCalibration& refine = config::ltx2::refine_calibration(restart);
    const std::optional<double> offset = config::ltx2::measured_offset(restart, refine);
    KINOMTL_EXPECT(replayed.calibration.offset == 0.25 && offset &&
                       std::fabs(*offset - (0.95 - 0.11 * 2.0 - 0.68 * 1.2)) < 1e-12 &&
                       resolved_request(restart).calibration.offset == *offset,
                   "the saved run's offset replayed, and the saved final's measured, its region "
                   "levels' share left out");
    config::ltx2::GenerateOptions other = restart;
    other.restart->source_adain->refiner = "sol25";
    config::ltx2::GenerateOptions start = restart;
    start.restart->source_adain->refine_start = 0.725;
    config::ltx2::GenerateOptions latents = restart;
    latents.restart->latents_given = true;
    config::ltx2::GenerateOptions decode = restart;
    decode.restart->stage = "decode";
    config::ltx2::GenerateOptions strength = restart;
    strength.restart->source_adain->strength = 0.5;
    KINOMTL_EXPECT(!config::ltx2::measured_offset(other, refine) &&
                       !config::ltx2::measured_offset(start, refine) &&
                       !config::ltx2::measured_offset(latents, refine) &&
                       !config::ltx2::measured_offset(decode, refine) &&
                       !config::ltx2::measured_offset(strength, refine) &&
                       resolved_request(other).calibration.offset == 0.10 &&
                       resolved_request(start).calibration.offset == 0.25,
                   "another refiner, first level, strength, latents or stage measures none; "
                   "another refiner takes the refine's offset, another first level the saved "
                   "run's");
}

// The calibration of the refine the run runs: by the steps its stage-2 schedule runs, and by the
// refiner stage 2 runs, a refiner adapter at strength 0 dropped for the distilled stage 2 it runs
// on. Steps the calibration lists none for borrow the refiner's lowest target, provisional in
// auto's warning and the guard's, and resolve at the default factor too. The record names the
// steps run, and a saved run that recorded the recipe's nominal steps measures no offset for
// another schedule.
void check_effective_refine() {
    const auto request = [](std::vector<std::string_view> arguments) {
        return resolved_request(resolved(std::move(arguments)));
    };
    const ltx2::AdainRequest one =
        request({"--stage2-sigmas", "0.909375,0", "--adain", "auto", "--adain-guard", "retry"});
    const ltx2::AdainRequest dropped = request({"--refiner", "sol25-adapter", "--refiner-strength",
                                                "0", "--adain", "auto", "--adain-guard", "retry"});
    KINOMTL_EXPECT(one.calibration.target == 0.25 && one.calibration.warning_level == 0.35 &&
                       dropped.calibration.target == 0.25 &&
                       dropped.calibration.warning_level == 0.35,
                   "a given one-step schedule, and a refiner adapter at strength 0, take the "
                   "distilled one step's target and warning level");
    const config::ltx2::GenerateOptions two = resolved(
        {"--stage2-sigmas", "0.909375,0.725,0", "--adain", "auto", "--adain-guard", "retry"});
    const ltx2::AdainRequest borrowed = resolved_request(two);
    const std::vector<std::string> warned =
        config::ltx2::adain_warnings(two, ltx2::ModelGeneration::ltx25);
    const std::string reason =
        "the calibration lists no refine of distilled in two steps, so it borrows distilled in "
        "one step's numbers, its lowest target for distilled";
    KINOMTL_EXPECT(borrowed.calibration.target == 0.25 &&
                       borrowed.calibration.warning_level == 0.35 &&
                       borrowed.calibration.provisional == reason && warned.size() == 2 &&
                       warned[0].contains(reason) && warned[1].contains(reason),
                   "two steps, which the calibration lists none for, borrow the distilled one "
                   "step's, its lowest target, provisional for auto and the guard");
    const ltx2::AdainRequest sol_two =
        request({"--refiner", "sol25", "--stage2-sigmas", "0.725,0.4,0"});
    KINOMTL_EXPECT(request({"--stage2-sigmas", "0.909375,0.725,0"}).factor == 1.0 &&
                       sol_two.calibration.target == 0.6 &&
                       sol_two.calibration.provisional.contains("no refine of sol25 in two steps"),
                   "a two-step schedule at the default factor resolves, a SoL refiner's too");
    const auto calibration = [](const config::ltx2::GenerateOptions& options) {
        return *config::ltx2::adain_record(options, resolved_request(options)).find("calibration");
    };
    const text::Value one_record = calibration(resolved({"--stage2-sigmas", "0.909375,0"}));
    const text::Value two_record = calibration(two);
    KINOMTL_EXPECT(one_record.find("steps")->as_integer() == 1 &&
                       two_record.find("steps")->as_integer() == 2 &&
                       two_record.find("levels")->as_string() == "provisional",
                   "the record names the steps the schedule runs, a borrowed refine's levels "
                   "provisional");
    config::ltx2::GenerateOptions nominal =
        resolved({"--stage2-sigmas", "0.909375,0", "--adain", "auto"});
    nominal.restart = config::ltx2::RestartPlan{.stage = "stage-2"};
    config::ltx2::compare_restart_adapters(nominal);
    nominal.restart->stage2_file_changes.emplace();  // stage 2's files found to be the saved run's
    nominal.restart->station_changes.emplace();      // and the saved inputs it reads
    nominal.restart->source_adain = config::ltx2::SavedAdain{.refiner = "distilled",
                                                             .steps = 3,
                                                             .strength = 1.0,
                                                             .refine_start = 0.909375,
                                                             .region = 0.0,
                                                             .start = 1.2,
                                                             .final = 0.4};
    config::ltx2::GenerateOptions same = nominal;
    same.restart->source_adain->steps = 1;
    KINOMTL_EXPECT(
        !config::ltx2::measured_offset(nominal, config::ltx2::refine_calibration(nominal)) &&
            config::ltx2::measured_offset(same, config::ltx2::refine_calibration(same)),
        "a saved run that recorded the nominal three steps measures no offset for a one-step "
        "schedule, and one that recorded its one step does");
}

// The refine whose calibration a one-step stage 2 takes, by the strength each adapter runs at on
// each of stage 2's steps as the engine resolves it. The SoL refiner adapter alone at strength 1
// on every step on its own targets, named by --refiner or given as an adapter, with a window that
// holds every step, beside an adapter its window turns off, or beside one of stage 1 alone, takes
// sol25-adapter's numbers as measured. Alone at one strength between 0 and 1 on every step, it
// takes the nearer measured end's, sol25-adapter's above 0.5 and the distilled one step's below,
// the lower target's at 0.5, provisional, naming the strength. On other targets, at strengths
// that vary over the steps, beside another stage-2 adapter or on a SoL refiner, it borrows the
// refiner's own, provisional, naming the entries; lvladikov's one-step adapter of --refiner-steps
// 1 is the distilled one step's own.
void check_stage2_profile() {
    const auto run = [](std::vector<std::string_view> more, bool schedule = true) {
        std::vector<std::string_view> arguments = {"--adain", "auto", "--adain-guard", "retry"};
        if (schedule) {
            arguments.insert(arguments.end(), {"--stage2-sigmas", "0.909375,0"});
        }
        arguments.insert(arguments.end(), more.begin(), more.end());
        return resolved(std::move(arguments));
    };
    const auto words = [](const std::vector<std::string_view>& more) {
        std::string out;
        for (const std::string_view word : more) {
            out += (out.empty() ? "" : " ") + std::string(word);
        }
        return out;
    };
    const auto record = [](const config::ltx2::GenerateOptions& options) {
        return *config::ltx2::adain_record(options, resolved_request(options)).find("calibration");
    };
    using Arguments = std::vector<std::string_view>;
    for (const Arguments& more :
         {Arguments{"--refiner", "sol25-adapter"}, Arguments{"--adapter", "sol25:0:1"},
          Arguments{"--adapter", "sol25:0:1", "--adapter", "lv-2step:1:0"},
          Arguments{"--adapter", "sol25:0:1", "--adapter-stage2-sigma-window", "0:1"},
          Arguments{"--adapter", "sol25:0:1", "--adapter", "lv-2step:0:1",
                    "--adapter-stage2-sigma-window", "0:1@0"}}) {
        const config::ltx2::GenerateOptions options = run(more);
        const ltx2::AdainRequest request = resolved_request(options);
        KINOMTL_EXPECT(request.calibration.target == 0.6 &&
                           request.calibration.warning_level == 0.85 &&
                           request.calibration.provisional.empty() &&
                           record(options).find("refiner")->as_string() == "sol25-adapter" &&
                           record(options).find("strength")->as_real() == 1.0 &&
                           record(options).find("levels")->as_string() == "measured",
                       "sol25-adapter's own numbers, measured, for " + words(more) +
                           "; provisional: " + request.calibration.provisional);
    }
    // One strength between 0 and 1 on every step: the nearer end's numbers.
    struct Partial {
        Arguments more;
        std::string entry;
        std::string strength;
        std::string refiner;
        double target = 0.0;
        double level = 0.0;
        std::string name;
    };
    for (const Partial& partial :
         {Partial{{"--adapter", "sol25:0:0.8"},
                  "adapters[0] (sol25)",
                  "0.8",
                  "sol25-adapter",
                  0.6,
                  0.85,
                  "sol25-adapter"},
          Partial{{"--refiner", "sol25-adapter", "--refiner-strength", "0.8"},
                  "refiner sol25-adapter (sol25)",
                  "0.8",
                  "sol25-adapter",
                  0.6,
                  0.85,
                  "sol25-adapter"},
          Partial{{"--adapter", "sol25:0:0.3"},
                  "adapters[0] (sol25)",
                  "0.3",
                  "distilled",
                  0.25,
                  0.35,
                  "distilled in one step"},
          Partial{{"--adapter", "sol25:0:0.5"},
                  "adapters[0] (sol25)",
                  "0.5",
                  "distilled",
                  0.25,
                  0.35,
                  "distilled in one step"}}) {
        const config::ltx2::GenerateOptions options = run(partial.more);
        const ltx2::AdainRequest request = resolved_request(options);
        const std::vector<std::string> warned =
            config::ltx2::adain_warnings(options, ltx2::ModelGeneration::ltx25);
        const std::string reason = "stage 2 runs " + partial.entry + " at strength " +
                                   partial.strength +
                                   ", between the refines the calibration "
                                   "measured";
        const std::string borrows = "so it borrows the numbers of " + partial.name + ", the ";
        KINOMTL_EXPECT(
            request.calibration.target == partial.target &&
                request.calibration.warning_level == partial.level &&
                request.calibration.provisional.starts_with(reason) &&
                request.calibration.provisional.contains(borrows) && warned.size() == 2 &&
                warned[0].contains(reason) && warned[1].contains(reason) &&
                record(options).find("refiner")->as_string() == partial.refiner &&
                record(options).find("strength")->as_real() == std::stod(partial.strength) &&
                record(options).find("levels")->as_string() == "provisional",
            "the nearer end's numbers, provisional, for " + words(partial.more) +
                "; provisional: " + request.calibration.provisional);
    }
    // The refiner's own numbers, provisional, naming the entries.
    const std::string uncovered = "stage 2 runs adapters the calibration does not cover (";
    const std::string borrows = "), so it borrows the numbers of distilled in one step";
    const std::vector<std::tuple<Arguments, std::string, bool>> borrowed = {
        {{"--adapter", "sol25:0:1", "--adapter-exclude", "ff"}, "adapters[0] (sol25)", true},
        {{"--adapter", "sol25:0:1", "--adapter", "lv-2step:0:1"},
         "adapters[0] (sol25), adapters[1] (lv-2step)",
         true},
        {{"--stage2-sigmas", "0.909375,0.725,0", "--adapter", "sol25:0:1",
          "--adapter-stage2-sigma-window", "0.8:1,0:0.8@0.5"},
         "adapters[0] (sol25)",
         false}};
    for (const auto& [more, entries, schedule] : borrowed) {
        const config::ltx2::GenerateOptions options = run(more, schedule);
        const ltx2::AdainRequest request = resolved_request(options);
        const std::vector<std::string> warned =
            config::ltx2::adain_warnings(options, ltx2::ModelGeneration::ltx25);
        const std::string reason = uncovered + entries + borrows;
        KINOMTL_EXPECT(
            request.calibration.target == 0.25 && request.calibration.warning_level == 0.35 &&
                request.calibration.provisional.starts_with(reason) && warned.size() == 2 &&
                warned[0].contains(reason) && warned[1].contains(reason) &&
                record(options).find("refiner")->as_string() == "distilled" &&
                record(options).find("strength")->as_real() == 1.0 &&
                record(options).find("levels")->as_string() == "provisional",
            "the distilled one step's numbers, borrowed, for " + words(more) +
                "; provisional: " + request.calibration.provisional);
    }
    const ltx2::AdainRequest sol =
        resolved_request(run({"--refiner", "sol25", "--adapter", "sol25:0:1"}));
    KINOMTL_EXPECT(sol.calibration.target == 0.6 &&
                       sol.calibration.provisional.starts_with(
                           uncovered + "adapters[0] (sol25)), so it borrows the numbers of sol25"),
                   "the adapter on a SoL refiner borrows the refiner's own numbers: " +
                       sol.calibration.provisional);
    const config::ltx2::GenerateOptions lv_three = run({"--adapter", "lv-1step:0:1"}, false);
    KINOMTL_EXPECT(
        resolved_request(lv_three).calibration.target == 0.8 &&
            config::ltx2::adain_warnings(lv_three, ltx2::ModelGeneration::ltx25)
                .front()
                .contains(uncovered + "adapters[0] (lv-1step)), so it borrows the "
                                      "numbers of distilled in three steps"),
        "lvladikov's one-step adapter on the three distilled steps borrows their numbers");
    const config::ltx2::GenerateOptions one_step = run({"--refiner-steps", "1"}, false);
    KINOMTL_EXPECT(resolved_request(one_step).calibration.target == 0.25 &&
                       resolved_request(one_step).calibration.provisional.empty() &&
                       record(one_step).find("refiner")->as_string() == "distilled",
                   "lvladikov's one-step adapter is the distilled one step's own");
    // --refiner lv-1step is the same refine: the distilled one step's numbers, measured, at
    // strength 1, and at 0.8 those its written-out entry takes, provisional, naming the strength.
    const config::ltx2::GenerateOptions named = run({"--refiner", "lv-1step"}, false);
    const auto same_numbers = [](const ltx2::AdainRequest& a, const ltx2::AdainRequest& b) {
        return a.calibration.target == b.calibration.target &&
               a.calibration.warning_level == b.calibration.warning_level &&
               a.calibration.slope == b.calibration.slope &&
               a.calibration.offset == b.calibration.offset &&
               a.calibration.provisional == b.calibration.provisional;
    };
    KINOMTL_EXPECT(same_numbers(resolved_request(named), resolved_request(one_step)) &&
                       resolved_request(named).calibration.target == 0.25 &&
                       resolved_request(named).calibration.warning_level == 0.35 &&
                       record(named) == record(one_step),
                   "--refiner lv-1step takes refiner_steps 1's calibration and record");
    const config::ltx2::GenerateOptions stronger =
        run({"--refiner", "lv-1step", "--refiner-strength", "0.8"}, false);
    const config::ltx2::GenerateOptions written =
        run({"--adapter", "lv-1step:0:0.8", "--stage2-sampler", "deterministic"});
    KINOMTL_EXPECT(
        resolved_request(stronger).calibration.target == 0.25 &&
            resolved_request(stronger).calibration.warning_level == 0.35 &&
            resolved_request(written).calibration.warning_level == 0.35 &&
            record(stronger) == record(written) &&
            record(stronger).find("strength")->as_real() == 0.8 &&
            record(stronger).find("refiner")->as_string() == "distilled" &&
            resolved_request(stronger).calibration.provisional.starts_with(
                "stage 2 runs refiner lv-1step (lv-1step) at strength 0.8, between the refines") &&
            resolved_request(written).calibration.provisional.starts_with(
                "stage 2 runs adapters[0] (lv-1step) at strength 0.8, between the refines"),
        "lv-1step at 0.8 as its written-out entry, the distilled one step's numbers: " +
            resolved_request(stronger).calibration.provisional);
    // Where the run adds no entry for it, a draft, its refine is still the distilled one step.
    for (const std::vector<std::string_view>& refine :
         {std::vector<std::string_view>{"--refiner", "lv-1step"},
          std::vector<std::string_view>{"--refiner-steps", "1"}}) {
        std::vector<std::string_view> arguments = {"--stop-after", "stage-1"};
        arguments.insert(arguments.end(), refine.begin(), refine.end());
        const config::ltx2::GenerateOptions draft = resolved(std::move(arguments));
        KINOMTL_EXPECT(config::ltx2::adain_refiner(draft) == "distilled" &&
                           config::ltx2::refine_calibration(draft).steps == 1 &&
                           config::ltx2::refine_calibration(draft).target == 0.25,
                       std::string(refine.front()) + " in a draft: the distilled one step");
    }
}

// A draft previews the same calibration its planned refine uses when restarted. It can do so
// without finding the weights for any adapter that starts in stage 2.
void check_planned_refine() {
    const test::TemporaryDirectory directory;
    const fs::path& at = directory.path;
    for (const char* name : {"draft.mp4", "run_stage1.safetensors", "run_text.safetensors"}) {
        std::ofstream(at / name) << name;
    }
    const std::string log = (at / "draft_run.json").string();
    const std::string cache = (at / "missing-cache").string();
    using Arguments = std::vector<std::string_view>;
    const auto check = [&](const Arguments& refine, double target, bool stage_owned,
                           std::size_t refine_entries, std::string_view provisional) {
        Arguments arguments{
            "--prompt", "a boat", "--model-generation", "2.5", "--stop-after", "stage-1",
            "--adain",  "auto",   "--refiner-steps",    "1",   "--hf-home",    cache};
        arguments.insert(arguments.end(), refine.begin(), refine.end());
        const config::GenerateConfiguration configuration = cli::compose_generate(arguments);
        config::ltx2::GenerateOptions draft = config::ltx2::bind_options(configuration);
        config::ltx2::resolve_stages(draft, ltx2::ModelGeneration::ltx25);
        config::ltx2::add_stage_adapters(draft, configuration.effective);
        std::vector<std::string> warnings;
        config::ltx2::check_adapter_steps(draft, warnings);
        config::ltx2::resolve_adapter_files(draft, nullptr, warnings);
        KINOMTL_EXPECT(!config::ltx2::stage2_runs(draft) && warnings.empty() &&
                           draft.refiner.planned_adapter.has_value() == stage_owned &&
                           draft.adapters.size() == refine_entries - (stage_owned ? 1 : 0) &&
                           std::ranges::all_of(draft.origins,
                                               [](const auto& origin) { return origin.unused; }),
                       "a draft keeps the planned adapter outside its file resolution");

        text::Value outputs;
        outputs.set("video", text::Value::from_string("draft.mp4"));
        outputs.set("stage_1_latents", text::Value::from_string("run_stage1.safetensors"));
        outputs.set("text_conditioning", text::Value::from_string("run_text.safetensors"));
        text::Value payload;
        payload.set("format", text::Value::from_string("kinomtl.run.v4"));
        payload.set("model", text::Value::from_string("ltx2"));
        payload.set("status", text::Value::from_string("completed"));
        payload.set("outputs", std::move(outputs));
        payload.set("configuration",
                    config::ltx2::effective_record(configuration, draft, at / "draft.mp4",
                                                   ltx2::ModelGeneration::ltx25));
        std::ofstream(log) << text::dump_json(payload, text::JsonLayout::compact);

        const auto restarted = resolved({"--restart", log, "--restart-from", "stage-2"});
        const auto preview = resolved_request(draft).calibration;
        const auto actual = resolved_request(restarted).calibration;
        KINOMTL_EXPECT(
            config::ltx2::stage2_runs(restarted) && restarted.adapters.size() == refine_entries &&
                preview.target == target && actual.target == target &&
                preview.warning_level == actual.warning_level && preview.offset == actual.offset &&
                (provisional.empty() ? preview.provisional.empty()
                                     : preview.provisional.contains(provisional)),
            "the draft and its stage-2 restart select the same calibration for " +
                std::string(refine.front()) + " " + std::string(refine[1]));
    };

    for (const auto& [strength, target] : {std::pair{"0", 0.25}, std::pair{"1", 0.6}}) {
        check({"--refiner-adapter", "sol25", "--refiner-adapter-step-strengths", strength}, target,
              true, 1, "");
        check({"--refiner", "sol25-adapter", "--refiner-adapter-step-strengths", strength}, target,
              true, 1, "");
        check({"--adapter", "sol25:0:1", "--adapter-stage2-steps", strength}, target, false, 1, "");
    }
    check({"--refiner-adapter", "sol25", "--refiner-adapter-step-strengths", "1", "--adapter",
           "evoworld:0:1"},
          0.25, true, 2, "adapters[0] (evoworld)");
}

// Stage-2 restarts of a saved run, composed from its run log, the files found for their stage 2
// compared with what it recorded as the runner compares them: the transformer and the upscaler by
// their fingerprints, a stage-2 adapter given by its path by its receipt.
//
// By default a restart replays the offset the saved run used: an unchanged restart of a first run
// takes that run's offset, so auto picks its factor, and a restart of a run made with
// adain_offset measured, which it does not inherit, replays that run's offset without measuring
// again. A restart that changes other stage-2 options still replays it; one of other steps takes
// the refine's calibrated offset, with a warning. adain_offset measured, given by the restart
// itself, re-aims from the saved final on the same refine and files. A different adapter file
// or adapter replaced in place takes the refine's calibrated offset. Other changes that prevent
// measuring include an unverified model component and a changed seed. Each case names the reason.
// Measured is refused at a first run, at a decode
// restart and beside a factor, counts from the restart's own configuration file, and a layer that
// gives a factor clears a lower layer's.
void check_restart_offset() {
    const test::TemporaryDirectory directory;
    const fs::path& at = directory.path;
    for (const char* name :
         {"run.mp4", "run_stage1.safetensors", "run.safetensors", "run_text.safetensors"}) {
        std::ofstream(at / name);
    }
    const std::string stations = recorded_stations(at);
    const fs::path transformer = at / "transformer.safetensors";
    const fs::path upscaler = at / "upscaler.safetensors";
    const fs::path style = at / "style.safetensors";
    std::ofstream(transformer) << "transformer";
    std::ofstream(upscaler) << "upscaler";
    std::ofstream(style) << "abc";
    const auto written = fs::last_write_time(style);
    const std::string style_receipt =
        recorded_adapters(resolved({"--adapter", style.string(), "--adapter-stage1-strength", "0",
                                    "--adapter-stage2-strength", "0.5"}));
    // The run log `name`: a first run's, which took the refine's offset, 0.1; or, `measured`, a
    // restart's made with adain_offset measured, which took 0.0625 from its parent's final; with
    // the components' fingerprints or none.
    const auto write_log = [&](const std::string& name, bool measured, bool fingerprints) {
        const auto component = [](const fs::path& path) {
            return R"({"source_path": ")" + path.string() + R"(", "source_fingerprint": ")" +
                   config::component_fingerprint(path) + R"("})";
        };
        const std::string components =
            fingerprints ? R"(, "components": {"transformer": )" + component(transformer) +
                               R"(, "spatial_upscaler": )" + component(upscaler) + "}"
                         : "";
        const std::string log = (at / name).string();
        std::ofstream(log)
            << R"({"format": "kinomtl.run.v4", "model": "ltx2", "status": "completed",
  "configuration": {"duration": null, "frames": 25, "height": 320, "width": 512, "seed": 7,
               "seeds": null, "prompt": "a boat", "generate_audio": false,
               "model_generation": "2.5", "noise_stream": "mlx", "rank26": "off",
               "sparse_attention_refinement": "off", "first_frame_marker": "with-slots",
               "adain": "auto")" +
                   std::string(measured ? R"(, "adain_offset": "measured")" : "") + R"(,
               "adapters": [{"path": ")" +
                   style.string() +
                   R"(", "stage1_strength": 0.0, "stage2_strength": 0.5}]},
  "generation": {"model_generation": "2.5", "video_shape": [1, 3, 25, 320, 512])" +
                   components + R"(},
  "outputs": {"video": "run.mp4", "stage_1_latents": "run_stage1.safetensors",
              "final_latents": "run.safetensors", "text_conditioning": "run_text.safetensors"},
  "output_fingerprints": )" +
                   stations + R"(,
  "adapters": )" + style_receipt +
                   R"(,
  "adain": {"region": 0.0, "calibration": {"refiner": "distilled", "steps": 3, "strength": 1.0,
                                           "refine_start": 0.909375, "offset": )" +
                   std::string(measured ? "0.0625" : "0.1") + R"(, "offset_source": ")" +
                   std::string(measured ? "measured" : "refine") + R"("}},
  "report": {"adain": {"gauge": {"start": 1.2, "final": 0.95}}}})";
        return log;
    };
    const std::string first = write_log("first.json", false, true);
    const std::string remeasured = write_log("remeasured.json", true, true);
    const std::string bare = write_log("bare.json", false, false);
    const std::vector<std::pair<std::string, fs::path>> found = {{"spatial_upscaler", upscaler},
                                                                 {"transformer", transformer}};
    // A stage-2 restart of `run` with `more`, its stage 2's files compared unless `compare` is
    // false.
    const auto restart = [&](const std::string& run, std::vector<std::string_view> more,
                             bool compare = true) {
        std::vector<std::string_view> arguments = {"--restart", run, "--restart-from", "stage-2"};
        arguments.insert(arguments.end(), more.begin(), more.end());
        config::ltx2::GenerateOptions options = resolved(std::move(arguments));
        if (compare) {
            admit_restart(options, found);
        } else {
            config::ltx2::compare_restart_adapters(options);
        }
        return options;
    };
    const auto source = [](const config::ltx2::GenerateOptions& options) {
        return config::ltx2::adain_record(options, resolved_request(options))
            .find("calibration")
            ->find("offset_source")
            ->as_string();
    };
    const auto offset = [](const config::ltx2::GenerateOptions& options) {
        return resolved_request(options).calibration.offset;
    };
    const auto warning = [](const config::ltx2::GenerateOptions& options) {
        const std::vector<std::string> warned =
            config::ltx2::adain_warnings(options, ltx2::ModelGeneration::ltx25);
        return warned.empty() ? std::string() : warned.front();
    };
    // The replayed offset, the default.
    const config::ltx2::GenerateOptions same = restart(first, {});
    const config::ltx2::GenerateOptions child = restart(remeasured, {});
    KINOMTL_EXPECT(source(same) == "saved" && offset(same) == 0.1 && source(child) == "saved" &&
                       offset(child) == 0.0625 && !child.adain.offset_measured,
                   "an unchanged restart replays the offset the saved run used, a measured one "
                   "too, whose adain_offset measured it does not inherit");
    KINOMTL_EXPECT(source(restart(first, {"--refiner-coherence", "4"})) == "saved" &&
                       source(restart(first, {"--adain-target", "0.5"})) == "saved" &&
                       source(restart(first, {}, false)) == "saved",
                   "a restart that changes other options of stage 2 still replays it");
    const config::ltx2::GenerateOptions one_step =
        restart(first, {"--stage2-sigmas", "0.909375,0"});
    KINOMTL_EXPECT(source(one_step) == "refine" && offset(one_step) == 0.1 &&
                       warning(one_step).contains(
                           "the saved run refined with distilled in three steps, and this restart "
                           "with distilled in one step, so auto takes this refine's calibrated "
                           "offset, not the saved run's"),
                   "a restart of other steps takes the refine's calibrated offset, and says so");
    // The measured offset, given by the restart.
    const auto measure = [](std::vector<std::string_view> more) {
        std::vector<std::string_view> arguments = {"--adain-offset", "measured"};
        arguments.insert(arguments.end(), more.begin(), more.end());
        return arguments;
    };
    const config::ltx2::GenerateOptions remeasure = restart(first, measure({}));
    KINOMTL_EXPECT(source(remeasure) == "measured" &&
                       std::fabs(offset(remeasure) - (0.95 - 0.68 * 1.2)) < 1e-12 &&
                       source(restart(remeasured, measure({}))) == "measured",
                   "a restart that gives adain_offset measured re-aims from the saved final");
    const std::string fallback =
        "AdaIN measures no offset from the saved run's final (--adain-offset measured): ";
    const std::string replays = ", so auto replays the saved run's offset";
    const config::ltx2::GenerateOptions coherent =
        restart(first, measure({"--refiner-coherence", "4"}));
    const config::ltx2::GenerateOptions resteps =
        restart(first, measure({"--stage2-sigmas", "0.909375,0"}));
    KINOMTL_EXPECT(source(coherent) == "saved" && offset(coherent) == 0.1 &&
                       warning(coherent) == fallback +
                                                "this restart changes the saved run's stage 2 "
                                                "(refiner_coherence, coherence_frames, "
                                                "coherence_conditions)" +
                                                replays &&
                       source(resteps) == "refine" && warning(resteps).starts_with(fallback) &&
                       warning(resteps).ends_with("so auto takes this refine's calibrated offset"),
                   "measured falls back on a change of stage 2 to the replayed offset, and on "
                   "other steps to the refine's, naming why");
    // The noise stage 2 draws, which the seed and the noise stream set, and no restart locks.
    const std::string noise = "this restart draws stage 2's noise otherwise than the saved run (";
    KINOMTL_EXPECT(
        source(restart(first, measure({"--seed", "7", "--noise-stream", "mlx"}))) == "measured" &&
            warning(restart(first, measure({"--seed", "8"}))) ==
                fallback + noise + "seed)" + replays &&
            warning(restart(first, measure({"--noise-stream", "torch-mps"}))) ==
                fallback + noise + "noise_stream)" + replays &&
            warning(restart(first, measure({"--seed", "8", "--noise-stream", "torch-mps"}))) ==
                fallback + noise + "seed, noise_stream)" + replays &&
            source(restart(first, {"--seed", "8"})) == "saved",
        "measured falls back on another seed or noise stream, naming it, and not on "
        "the saved run's given again; a replay takes another seed too");
    config::ltx2::GenerateOptions moved = remeasure;
    const fs::path moved_file = at / "now.safetensors";
    std::ofstream(moved_file) << "another adapter";
    moved.adapters.at(0).path = moved_file;
    config::ltx2::compare_restart_adapters(moved);
    KINOMTL_EXPECT(source(moved) == "refine" && moved.restart->refine_changes.empty() &&
                       warning(moved).contains("changed from " + style.string() + " to " +
                                               moved_file.string()),
                   "a resolved file change selects a fresh offset with the same authored settings");
    KINOMTL_EXPECT(source(restart(first, measure({}), false)) == "saved" &&
                       source(restart(bare, measure({}))) == "saved" &&
                       warning(restart(bare, measure({})))
                           .contains(transformer.string() + " (no identity recorded)"),
                   "measured falls back on files not compared, or with no identity recorded");
    std::ofstream(style) << "abcd";
    KINOMTL_EXPECT(source(restart(remeasured, {})) == "refine" &&
                       source(restart(remeasured, measure({}))) == "refine" &&
                       offset(restart(remeasured, measure({}))) == 0.1 &&
                       warning(restart(remeasured, measure({})))
                           .contains(style.string() + " (file size or modification time differs)"),
                   "an adapter replaced in place invalidates both saved and measured offsets");
    std::ofstream(style) << "abc";
    fs::last_write_time(style, written);
    std::ofstream(transformer) << "retrained";
    KINOMTL_EXPECT(
        source(restart(first, measure({}))) == "saved" &&
            warning(restart(first, measure({}))).contains("(" + transformer.string() + ")"),
        "a transformer replaced in place prevents measuring and names the transformer");
    // Where measured is refused, and its layers.
    const auto refused = [](std::vector<std::string_view> arguments) {
        return test::thrown([&] { resolved(std::move(arguments)); });
    };
    KINOMTL_EXPECT(refused({"--adain", "auto", "--adain-offset", "measured"})
                           .contains("adain_offset measured re-aims auto from a saved run's "
                                     "measured final, which only a stage-2 restart reads") &&
                       refused({"--restart", first, "--adain-offset", "measured"})
                           .contains("which only a stage-2 restart reads") &&
                       refused({"--restart", first, "--restart-from", "stage-2", "--adain", "2",
                                "--adain-offset", "measured"})
                           .contains("adain_offset measured re-aims what adain auto lands the "
                                     "final at, and adain is 2"),
                   "measured is refused at a first run, at a decode restart and beside a factor");
    const std::string file = (at / "measured.toml").string();
    std::ofstream(file) << "adain_offset = \"measured\"\n";
    KINOMTL_EXPECT(
        resolved({"--restart", first, "--restart-from", "stage-2", "--config", file})
                .adain.offset_measured &&
            !resolved({"--restart", first, "--restart-from", "stage-2", "--config", file, "--adain",
                       "2"})
                 .adain.offset_measured,
        "the restart's own configuration file gives measured, and a factor above it clears it");
}

// A stage-2 restart whose refiner a cache refresh moved to another snapshot of its repository,
// whose new weights share the earlier config.json's blob, as a refresh that changed only the
// weights leaves them, so that the folder's fingerprint is the same.
void check_restart_snapshot() {
    const test::TemporaryDirectory directory;
    const fs::path& at = directory.path;
    for (const char* name :
         {"run.mp4", "run_stage1.safetensors", "run.safetensors", "run_text.safetensors"}) {
        std::ofstream(at / name);
    }
    const std::string stations = recorded_stations(at);
    const fs::path repository = at / "hub" / "models--org--refiner";
    const std::string then(40, 'a');
    const std::string now(40, 'b');
    fs::create_directories(repository / "blobs");
    std::ofstream(repository / "blobs" / "config") << "{}";
    for (const std::string& revision : {then, now}) {
        const fs::path folder = repository / "snapshots" / revision / "transformer";
        fs::create_directories(folder);
        fs::create_symlink("../../../blobs/config", folder / "config.json");
    }
    const fs::path saved = repository / "snapshots" / then / "transformer";
    const fs::path moved = repository / "snapshots" / now / "transformer";
    const fs::path upscaler = at / "upscaler.safetensors";
    std::ofstream(upscaler) << "upscaler";
    KINOMTL_EXPECT(config::component_fingerprint(saved) == config::component_fingerprint(moved),
                   "the two snapshots' folders have one fingerprint");
    const auto component = [](const fs::path& path) {
        return R"({"source_path": ")" + path.string() + R"(", "source_fingerprint": ")" +
               config::component_fingerprint(path) + R"("})";
    };
    const std::string log = (at / "run.json").string();
    std::ofstream(log) << R"({"format": "kinomtl.run.v4", "model": "ltx2", "status": "completed",
  "configuration": {"duration": null, "frames": 25, "height": 320, "width": 512, "seed": 7,
               "seeds": null, "prompt": "a boat", "generate_audio": false,
               "model_generation": "2.5", "noise_stream": "mlx", "rank26": "off",
               "sparse_attention_refinement": "off", "first_frame_marker": "with-slots",
               "refiner": "sol25", "adain": "auto"},
  "generation": {"model_generation": "2.5", "video_shape": [1, 3, 25, 320, 512],
                 "components": {"refiner_transformer": )" +
                              component(saved) + R"(, "spatial_upscaler": )" + component(upscaler) +
                              R"(}},
  "outputs": {"video": "run.mp4", "stage_1_latents": "run_stage1.safetensors",
              "final_latents": "run.safetensors", "text_conditioning": "run_text.safetensors"},
  "output_fingerprints": )" + stations +
                              R"(,
  "adain": {"region": 0.0, "calibration": {"refiner": "sol25", "steps": 1, "strength": 1.0,
                                           "refine_start": 0.725, "offset": 0.1,
                                           "offset_source": "refine"}},
  "report": {"adain": {"gauge": {"start": 1.2, "final": 0.95}}}})";
    // A measured restart of the run whose stage 2 found its refiner at `refiner`.
    const auto restart = [&](const fs::path& refiner) {
        config::ltx2::GenerateOptions options =
            resolved({"--restart", log, "--restart-from", "stage-2", "--adain-offset", "measured"});
        const std::vector<std::pair<std::string, fs::path>> found = {
            {"refiner_transformer", refiner}, {"spatial_upscaler", upscaler}};
        admit_restart(options, found);
        return std::pair(options, config::ltx2::snapshot_changes(*options.restart, found));
    };
    const auto offset_source = [](const config::ltx2::GenerateOptions& options) {
        return config::ltx2::adain_record(options, resolved_request(options))
            .find("calibration")
            ->find("offset_source")
            ->as_string();
    };
    const auto [same, unmoved] = restart(saved);
    const auto [refreshed, warned] = restart(moved);
    KINOMTL_EXPECT(offset_source(same) == "measured" && unmoved.empty(),
                   "the saved snapshot measures, and warns of nothing");
    KINOMTL_EXPECT(warned == std::vector<std::string>{"This restart reads refiner_transformer from "
                                                      "snapshot " +
                                                      now +
                                                      " of org/refiner, and the saved run "
                                                      "read it from snapshot " +
                                                      then +
                                                      ": another revision, whose files may "
                                                      "differ from the saved run's"},
                   "another snapshot of the refiner's repository warns, naming both revisions");
    KINOMTL_EXPECT(offset_source(refreshed) == "saved" &&
                       config::ltx2::adain_warnings(refreshed, ltx2::ModelGeneration::ltx25)
                           .front()
                           .contains("this restart's stage 2 runs on files other than the saved "
                                     "run's (" +
                                     moved.string() + ")"),
                   "and counts as another file, so measured replays the saved offset");
}

// What a measured restart's stage 2 reads besides its options and its model files, each found as
// the runner finds it: the audio it runs beside the video, the saved stage-1 latents and text
// station, checked against the identities the saved run's log records for them, and the video
// VAE, whose latent statistics the upscaler normalizes by. Rewriting the stage's guide clip at
// the same path also falls back to the replayed offset, with a warning naming the clip.
void check_restart_inputs() {
    const test::TemporaryDirectory directory;
    const fs::path& at = directory.path;
    const fs::path stage1 = at / "run_stage1.safetensors";
    const fs::path text = at / "run_text.safetensors";
    const fs::path guide = at / "guide.mov";
    for (const fs::path& path : {at / "run.mp4", stage1, at / "run.safetensors", text, guide}) {
        std::ofstream(path) << path.filename().string();
    }
    const std::string stations = recorded_stations(at);
    ltx2::ModelFiles files;
    files.transformer = at / "transformer.safetensors";
    files.spatial_upscaler = at / "upscaler.safetensors";
    files.video_vae = at / "vae.safetensors";
    for (const fs::path& path : {files.transformer, files.spatial_upscaler, files.video_vae}) {
        std::ofstream(path) << path.filename().string();
    }
    const auto component = [](const fs::path& path) {
        return R"({"source_path": ")" + path.string() + R"(", "source_fingerprint": ")" +
               config::component_fingerprint(path) + R"("})";
    };
    const std::string log = (at / "run.json").string();
    std::ofstream(log) << R"({"format": "kinomtl.run.v4", "model": "ltx2", "status": "completed",
  "configuration": {"duration": null, "frames": 25, "height": 320, "width": 512, "seed": 7,
               "seeds": null, "prompt": "a boat", "generate_audio": true,
               "model_generation": "2.5", "noise_stream": "mlx", "rank26": "off",
               "sparse_attention_refinement": "off", "first_frame_marker": "with-slots",
               "adain": "auto", "reference_video": ")" +
                              guide.string() + R"(", "reference_video_stage": 2},
  "generation": {"model_generation": "2.5", "video_shape": [1, 3, 25, 320, 512],
                 "components": {"transformer": )" +
                              component(files.transformer) + R"(, "spatial_upscaler": )" +
                              component(files.spatial_upscaler) + R"(, "video_vae": )" +
                              component(files.video_vae) + R"(, "reference_video": )" +
                              component(guide) + R"(}},
  "outputs": {"video": "run.mp4", "stage_1_latents": "run_stage1.safetensors",
              "final_latents": "run.safetensors", "text_conditioning": "run_text.safetensors"},
  "output_fingerprints": )" + stations +
                              R"(,
  "adain": {"region": 0.0, "calibration": {"refiner": "distilled", "steps": 3, "strength": 1.0,
                                           "refine_start": 0.909375, "offset": 0.1,
                                           "offset_source": "refine"}},
  "report": {"adain": {"gauge": {"start": 1.2, "final": 0.95}}}})";
    // A measured restart of the run with `more` whose stage 2 found `found`, as the runner lists
    // the files stage 2 runs on.
    const auto restart = [&](std::vector<std::string_view> more, const ltx2::ModelFiles& found) {
        std::vector<std::string_view> arguments = {
            "--restart", log, "--restart-from", "stage-2", "--adain-offset", "measured"};
        arguments.insert(arguments.end(), more.begin(), more.end());
        config::ltx2::GenerateOptions options = resolved(std::move(arguments));
        admit_restart(options, config::ltx2::stage2_components(options, found, nullptr, nullptr));
        return options;
    };
    const auto source = [](const config::ltx2::GenerateOptions& options) {
        return config::ltx2::adain_record(options, resolved_request(options))
            .find("calibration")
            ->find("offset_source")
            ->as_string();
    };
    const auto warning = [](const config::ltx2::GenerateOptions& options) {
        const std::vector<std::string> warned =
            config::ltx2::adain_warnings(options, ltx2::ModelGeneration::ltx25);
        return warned.empty() ? std::string() : warned.front();
    };
    const std::string fallback =
        "AdaIN measures no offset from the saved run's final (--adain-offset measured): ";
    const std::string replays = ", so auto replays the saved run's offset";
    KINOMTL_EXPECT(
        source(restart({}, files)) == "measured",
        "the saved run's audio, inputs and guide measure: " + warning(restart({}, files)));
    const config::ltx2::GenerateOptions silent = restart({"--no-generate-audio"}, files);
    KINOMTL_EXPECT(
        source(silent) == "saved" &&
            warning(silent) == fallback +
                                   "this restart changes the saved run's stage 2 "
                                   "(generate_audio)" +
                                   replays,
        "a restart without the audio stage 2 ran beside the video falls back: " + warning(silent));
    ltx2::ModelFiles other = files;
    other.video_vae = at / "other_vae.safetensors";
    std::ofstream(other.video_vae) << "other vae";
    const config::ltx2::GenerateOptions vae = restart({}, other);
    KINOMTL_EXPECT(source(vae) == "saved" &&
                       warning(vae) == fallback +
                                           "this restart's stage 2 runs on files other than the "
                                           "saved run's (" +
                                           other.video_vae.string() + ")" + replays,
                   "another video VAE falls back, naming it: " + warning(vae));
    std::ofstream(guide) << "rewritten";
    const config::ltx2::GenerateOptions changed_guide = restart({}, files);
    KINOMTL_EXPECT(
        source(changed_guide) == "saved" &&
            warning(changed_guide) ==
                fallback + "this restart's stage 2 runs on files other than the saved run's (" +
                    guide.string() + ")" + replays,
        "changing the guide at the same path falls back, naming it: " + warning(changed_guide));
    std::ofstream(guide) << guide.filename().string();
    for (const fs::path& station : {stage1, text}) {
        std::ofstream(station) << "rewritten";
        const config::ltx2::GenerateOptions rewritten = restart({}, files);
        KINOMTL_EXPECT(source(rewritten) == "saved" &&
                           warning(rewritten) ==
                               fallback +
                                   "this restart reads saved inputs other than the saved run "
                                   "wrote (" +
                                   station.string() + ")" + replays,
                       "a saved input rewritten falls back, naming it: " + warning(rewritten));
        std::ofstream(station) << station.filename().string();
    }
    KINOMTL_EXPECT(source(restart({}, files)) == "measured",
                   "the saved inputs restored measure again");
}

// A stage-2 restart that refines as its saved run did replays the saved run's calibration whole,
// from its run log's record, whatever this build's rules would take for the refine. The record
// here is the refiner adapter's, beside another adapter in stage 2, which this build's rules call a
// mixture and calibrate as the distilled one step, and its slope, offset, region share and cap are
// none the calibration file lists. An unchanged restart takes every number of the record, and its
// own record marks them saved, so that a restart of it replays them again; a restart that changes
// the refiner calibrates the new refine; --adain-target on the restart takes its target beside the
// saved offset and slope; a change of refine coherence still replays; adain_offset measured
// replaces the offset alone, from the saved final, by the saved slope; and a run log whose record
// lacks the numbers is calibrated as before.
void check_restart_replay() {
    const test::TemporaryDirectory directory;
    const fs::path& at = directory.path;
    for (const char* name :
         {"run.mp4", "run_stage1.safetensors", "run.safetensors", "run_text.safetensors"}) {
        std::ofstream(at / name) << name;
    }
    const std::string stations = recorded_stations(at);
    ltx2::ModelFiles files;
    files.transformer = at / "transformer.safetensors";
    files.spatial_upscaler = at / "upscaler.safetensors";
    files.video_vae = at / "vae.safetensors";
    const fs::path sol = at / "sol.safetensors";
    const fs::path extra = at / "extra.safetensors";
    for (const fs::path& path :
         {files.transformer, files.spatial_upscaler, files.video_vae, sol, extra}) {
        std::ofstream(path) << path.filename().string();
    }
    const auto component = [](const fs::path& path) {
        return R"({"source_path": ")" + path.string() + R"(", "source_fingerprint": ")" +
               config::component_fingerprint(path) + R"("})";
    };
    const auto saved_options =
        resolved({"--refiner", "sol25-adapter", "--refiner-adapter", sol.string(), "--adapter",
                  extra.string(), "--adain", "auto"});
    // The run log `name`, its calibration record whole, or without the numbers past the offset.
    const auto write_log = [&](const std::string& name, bool whole, const std::string& receipts) {
        const std::string log = (at / name).string();
        std::ofstream(log)
            << R"({"format": "kinomtl.run.v4", "model": "ltx2", "status": "completed",
  "configuration": {"duration": null, "frames": 25, "height": 320, "width": 512, "seed": 7,
               "seeds": null, "prompt": "a boat", "generate_audio": false,
               "model_generation": "2.5", "noise_stream": "mlx", "rank26": "off",
               "sparse_attention_refinement": "off", "first_frame_marker": "with-slots",
               "refiner": "sol25-adapter", "refiner_adapter": ")" +
                   sol.string() + R"(", "adain": "auto",
               "adapters": [{"path": ")" +
                   extra.string() +
                   R"("}]},
  "generation": {"model_generation": "2.5", "video_shape": [1, 3, 25, 320, 512],
                 "components": {"transformer": )" +
                   component(files.transformer) + R"(, "spatial_upscaler": )" +
                   component(files.spatial_upscaler) + R"(, "video_vae": )" +
                   component(files.video_vae) + R"(}},
  "outputs": {"video": "run.mp4", "stage_1_latents": "run_stage1.safetensors",
              "final_latents": "run.safetensors", "text_conditioning": "run_text.safetensors"},
  "output_fingerprints": )" +
                   stations +
                   R"(,
  "adapters": )" + receipts +
                   R"(,
  "adain": {"region": 0.0, "calibration": {"refiner": "sol25-adapter", "steps": 1,
                                           "strength": 1.0, "refine_start": 0.909375,
                                           "offset": 0.12, "offset_source": "refine")" +
                   (whole ? R"(, "generation": "2.5", "target": 0.6,
                                           "target_source": "refine", "slope": 0.7,
                                           "warning_level": 0.85, "region_share": 0.1,
                                           "floor": 1.0, "cap": 3.5, "levels": "measured",
                                           "prediction": "measured", "region": "provisional")"
                          : "") +
                   R"(}},
  "report": {"adain": {"gauge": {"start": 1.2, "final": 0.95}}}})";
        return log;
    };
    const std::string receipts = recorded_adapters(saved_options);
    const std::string whole = write_log("whole.json", true, receipts);
    const std::string older = write_log("older.json", false, receipts);
    const auto restart = [&](const std::string& run, std::vector<std::string_view> more) {
        std::vector<std::string_view> arguments = {"--restart", run, "--restart-from", "stage-2"};
        arguments.insert(arguments.end(), more.begin(), more.end());
        config::ltx2::GenerateOptions options = resolved(std::move(arguments));
        admit_restart(options, config::ltx2::stage2_components(options, files, nullptr, nullptr));
        return options;
    };
    const auto calibration = [](const config::ltx2::GenerateOptions& options) {
        return *config::ltx2::adain_record(options, resolved_request(options)).find("calibration");
    };
    const auto text_of = [](const text::Value& record, std::string_view key) {
        return record.find(key)->as_string();
    };
    const auto number = [](const text::Value& record, std::string_view key) {
        return record.find(key)->as_real();
    };
    // This build's rules for the refine: a mixture, the distilled one step's numbers.
    const ltx2::AdainRequest first = resolved_request(saved_options);
    KINOMTL_EXPECT(first.calibration.target == 0.25 && first.calibration.warning_level == 0.35,
                   "a first run of the saved run's options takes this build's numbers");
    const config::ltx2::GenerateOptions same = restart(whole, {});
    const ltx2::AdainRequest replayed = resolved_request(same);
    const text::Value record = calibration(same);
    KINOMTL_EXPECT(
        replayed.calibration.target == 0.6 && replayed.calibration.warning_level == 0.85 &&
            replayed.calibration.slope == 0.7 && replayed.calibration.offset == 0.12 &&
            replayed.calibration.region_share == 0.1 && replayed.calibration.floor == 1.0 &&
            replayed.calibration.cap == 3.5 && replayed.calibration.provisional.empty() &&
            text_of(record, "refiner") == "sol25-adapter" && number(record, "steps") == 1.0 &&
            text_of(record, "target_source") == "saved" &&
            text_of(record, "offset_source") == "saved" && number(record, "slope") == 0.7 &&
            number(record, "cap") == 3.5 && text_of(record, "levels") == "measured" &&
            text_of(record, "region") == "provisional",
        "an unchanged restart replays the saved run's calibration whole: target " +
            std::to_string(replayed.calibration.target) +
            ", provisional: " + replayed.calibration.provisional);
    const std::vector<std::string> noted =
        config::ltx2::adain_warnings(same, ltx2::ModelGeneration::ltx25);
    KINOMTL_EXPECT(
        noted == std::vector<std::string>{"AdaIN replays the saved run's calibration for "
                                          "sol25-adapter (target 0.6, warning level "
                                          "0.85, final = 0.12 + 0.7 x start), as this "
                                          "restart refines as the saved run did; this "
                                          "build's rules would take distilled in one "
                                          "step's (target 0.25, warning level 0.35, "
                                          "final = 0.1 + 0.68 x start), borrowed"},
        "the replay says what this build's rules would take instead: " +
            (noted.empty() ? std::string() : noted.front()));
    const config::ltx2::GenerateOptions other = restart(whole, {"--refiner", "distilled"});
    KINOMTL_EXPECT(resolved_request(other).calibration.target == 0.8 &&
                       text_of(calibration(other), "refiner") == "distilled" &&
                       text_of(calibration(other), "target_source") == "refine" &&
                       text_of(calibration(other), "offset_source") == "refine",
                   "a restart that changes the refiner calibrates the new refine");
    const config::ltx2::GenerateOptions aimed = restart(whole, {"--adain-target", "0.5"});
    KINOMTL_EXPECT(resolved_request(aimed).calibration.target == 0.5 &&
                       resolved_request(aimed).calibration.offset == 0.12 &&
                       resolved_request(aimed).calibration.slope == 0.7 &&
                       resolved_request(aimed).calibration.warning_level == 0.85 &&
                       text_of(calibration(aimed), "target_source") == "given",
                   "a target given on the restart beside the saved offset and slope");
    const config::ltx2::GenerateOptions coherent = restart(whole, {"--refiner-coherence", "4"});
    KINOMTL_EXPECT(resolved_request(coherent).calibration.target == 0.6 &&
                       resolved_request(coherent).calibration.offset == 0.12 &&
                       resolved_request(coherent).calibration.cap == 3.5,
                   "a restart that changes refine coherence alone still replays");
    const config::ltx2::GenerateOptions measured = restart(whole, {"--adain-offset", "measured"});
    KINOMTL_EXPECT(
        text_of(calibration(measured), "offset_source") == "measured" &&
            std::fabs(resolved_request(measured).calibration.offset - (0.95 - 0.7 * 1.2)) < 1e-12 &&
            resolved_request(measured).calibration.target == 0.6 &&
            resolved_request(measured).calibration.cap == 3.5,
        "adain_offset measured replaces the offset alone, by the saved slope: " +
            std::to_string(resolved_request(measured).calibration.offset));
    const ltx2::AdainRequest before = resolved_request(restart(older, {}));
    KINOMTL_EXPECT(before.calibration.target == 0.25 && before.calibration.offset == 0.1,
                   "a run log whose record lacks the numbers is calibrated as before");

    const fs::path lv = at / "lv-1step.safetensors";
    std::ofstream(lv) << "LV adapter";
    auto stack = saved_options;
    stack.adapters.push_back({.path = lv});
    const std::string stacked = write_log("stacked.json", true, recorded_adapters(stack));
    auto retimed = saved_options;
    retimed.adapters.at(0).stage2_steps = {0.8};
    const std::string timed = write_log("timed.json", true, recorded_adapters(retimed));
    const auto rejects_calibration = [&](const std::string& log, std::string_view changed) {
        const auto automatic = restart(log, {"--stage2-start", "auto"});
        const auto remeasure =
            restart(log, {"--stage2-start", "auto", "--adain-offset", "measured"});
        const auto actual = calibration(automatic);
        const auto measured = calibration(remeasure);
        const auto why = config::ltx2::why_unmeasured(remeasure);
        return automatic.restart->refine_changes.empty() &&
               text_of(actual, "target_source") == "refine" &&
               text_of(actual, "offset_source") == "refine" &&
               number(actual, "target") == first.calibration.target &&
               number(actual, "cap") == first.calibration.cap &&
               text_of(measured, "offset_source") == "refine" && why && why->contains(changed);
    };
    KINOMTL_EXPECT(rejects_calibration(stacked, "3 recorded, 2 in this refine"),
                   "an adapter that only the saved run applied prevents replay and remeasuring");
    KINOMTL_EXPECT(rejects_calibration(timed, "strengths or target filters differ"),
                   "the recorded strengths must match even when the authored options do");
    std::ofstream(extra) << "replacement bytes";
    KINOMTL_EXPECT(rejects_calibration(whole, "file size or modification time differs"),
                   "an adapter replaced in place invalidates the saved calibration and offset");
}

// The target at a stage-2 restart that replays its saved run's calibration: a number the
// effective configuration gives, inherited from the saved run or given by the restart, as it is; a
// saved run's given target that the restart sets back to auto, the calibrated target of the
// replayed refine, from this build's calibration; and a saved run's auto target, replayed.
void check_restart_target() {
    const test::TemporaryDirectory directory;
    const fs::path& at = directory.path;
    for (const char* name :
         {"run.mp4", "run_stage1.safetensors", "run.safetensors", "run_text.safetensors"}) {
        std::ofstream(at / name) << name;
    }
    const std::string sol = (at / "sol.safetensors").string();
    std::ofstream(sol) << "SoL adapter";
    const std::string receipts =
        recorded_adapters(resolved({"--refiner", "sol25-adapter", "--refiner-adapter", sol}));
    // The run log `name` of a run of the SoL refiner adapter in one step whose target was `given`,
    // or auto's own.
    const auto write_log = [&](const std::string& name, const std::string& target, bool given) {
        const std::string log = (at / name).string();
        std::ofstream(log)
            << R"({"format": "kinomtl.run.v4", "model": "ltx2", "status": "completed",
  "configuration": {"duration": null, "frames": 25, "height": 320, "width": 512, "seed": 7,
               "seeds": null, "prompt": "a boat", "generate_audio": false,
               "model_generation": "2.5", "noise_stream": "mlx", "rank26": "off",
               "sparse_attention_refinement": "off", "first_frame_marker": "with-slots",
               "refiner": "sol25-adapter", "refiner_adapter": )" +
                   text::dump_json(text::Value::from_string(sol), text::JsonLayout::compact) +
                   R"(, "adain": "auto")" +
                   (given ? R"(, "adain_target": )" + target : std::string()) + R"(},
  "generation": {"model_generation": "2.5", "video_shape": [1, 3, 25, 320, 512]},
  "outputs": {"video": "run.mp4", "stage_1_latents": "run_stage1.safetensors",
              "final_latents": "run.safetensors", "text_conditioning": "run_text.safetensors"},
  "adapters": )" + receipts +
                   R"(,
  "adain": {"region": 0.0, "calibration": {"refiner": "sol25-adapter", "steps": 1,
                                           "strength": 1.0, "refine_start": 0.909375,
                                           "offset": 0.1, "offset_source": "refine",
                                           "generation": "2.5", "target": )" +
                   target + R"(, "target_source": ")" + (given ? "given" : "refine") +
                   R"(", "slope": 0.68, "warning_level": 0.85, "region_share": 0.11,
                                           "floor": 1.0, "cap": 4.0, "levels": "measured",
                                           "prediction": "measured", "region": "provisional"}},
  "report": {"adain": {"gauge": {"start": 1.2, "final": 0.95}}}})";
        return log;
    };
    const std::string given = write_log("given.json", "0.9", true);
    const std::string automatic = write_log("auto.json", "0.55", false);
    const auto target = [](const std::string& run, std::vector<std::string_view> more) {
        std::vector<std::string_view> arguments = {"--restart", run, "--restart-from", "stage-2"};
        arguments.insert(arguments.end(), more.begin(), more.end());
        auto options = resolved(std::move(arguments));
        config::ltx2::compare_restart_adapters(options);
        const ltx2::AdainRequest request = resolved_request(options);
        return std::pair(request.calibration.target, config::ltx2::adain_record(options, request)
                                                         .find("calibration")
                                                         ->find("target_source")
                                                         ->as_string());
    };
    KINOMTL_EXPECT(
        target(given, {"--adain-target", "auto"}) == std::pair(0.6, std::string("refine")),
        "a given target the restart sets back to auto takes the replayed refine's "
        "calibrated one: " +
            std::to_string(target(given, {"--adain-target", "auto"}).first));
    KINOMTL_EXPECT(target(given, {}) == std::pair(0.9, std::string("given")),
                   "an inherited target replays");
    KINOMTL_EXPECT(
        target(given, {"--adain-target", "0.74"}) == std::pair(0.74, std::string("given")),
        "a target the restart gives is taken");
    KINOMTL_EXPECT(target(automatic, {}) == std::pair(0.55, std::string("saved")),
                   "a saved run's auto target replays");
}

// A stage-2 restart that restates the one-step refine in its other spelling refines as the saved
// run did: --refiner lv-1step over a run of refiner_steps 1, and refiner_steps 1, alone or with
// refiner distilled, over a run of refiner lv-1step, change nothing in stage 2 and replay the
// saved calibration whole; lv-1step at another strength changes stage 2 and calibrates its refine.
void check_restart_spellings() {
    const test::TemporaryDirectory directory;
    const fs::path& at = directory.path;
    for (const char* name :
         {"run.mp4", "run_stage1.safetensors", "run.safetensors", "run_text.safetensors"}) {
        std::ofstream(at / name) << name;
    }
    const fs::path lv = at / "lv-1step.safetensors";
    std::ofstream(lv) << "LV adapter";
    auto one_step = resolved({"--refiner-steps", "1"});
    one_step.adapters.at(0).path = lv;
    const std::string receipts = recorded_adapters(one_step);
    // The run log `name` of a run of the one-step refine spelled `refine`, its calibration
    // record whole, with numbers other than this build's for the refine.
    const auto write_log = [&](const std::string& name, const std::string& refine) {
        const std::string log = (at / name).string();
        std::ofstream(log)
            << R"({"format": "kinomtl.run.v4", "model": "ltx2", "status": "completed",
  "configuration": {"duration": null, "frames": 25, "height": 320, "width": 512, "seed": 7,
               "seeds": null, "prompt": "a boat", "generate_audio": false,
               "model_generation": "2.5", "noise_stream": "mlx", "rank26": "off",
               "sparse_attention_refinement": "off", "first_frame_marker": "with-slots",
               "adain": "auto", )" +
                   refine + R"(},
  "generation": {"model_generation": "2.5", "video_shape": [1, 3, 25, 320, 512]},
  "outputs": {"video": "run.mp4", "stage_1_latents": "run_stage1.safetensors",
              "final_latents": "run.safetensors", "text_conditioning": "run_text.safetensors"},
  "adapters": )" + receipts +
                   R"(,
  "adain": {"region": 0.0, "calibration": {"refiner": "distilled", "steps": 1,
                                           "strength": 1.0, "refine_start": 0.909375,
                                           "offset": 0.12, "offset_source": "refine",
                                           "generation": "2.5", "target": 0.3,
                                           "target_source": "refine", "slope": 0.7,
                                           "warning_level": 0.4, "region_share": 0.1,
                                           "floor": 1.0, "cap": 3.5, "levels": "measured",
                                           "prediction": "measured", "region": "provisional"}},
  "report": {"adain": {"gauge": {"start": 1.2, "final": 0.95}}}})";
        return log;
    };
    const std::string steps = write_log("steps.json", R"("refiner_steps": 1)");
    const std::string named = write_log("named.json", R"("refiner": "lv-1step")");
    const auto restart = [&](const std::string& run, std::vector<std::string_view> more) {
        std::vector<std::string_view> arguments = {"--restart", run, "--restart-from", "stage-2"};
        arguments.insert(arguments.end(), more.begin(), more.end());
        auto options = resolved(std::move(arguments));
        options.adapters.at(0).path = lv;
        config::ltx2::compare_restart_adapters(options);
        return options;
    };
    // Whether the restart changes nothing of stage 2 and replays the saved calibration whole.
    const auto replays = [](const config::ltx2::GenerateOptions& options) {
        const ltx2::AdainRequest request = resolved_request(options);
        return options.restart->refine_changes.empty() && request.calibration.target == 0.3 &&
               request.calibration.warning_level == 0.4 && request.calibration.cap == 3.5 &&
               request.calibration.offset == 0.12 && options.adapters.size() == 1;
    };
    KINOMTL_EXPECT(
        replays(restart(steps, {})) && replays(restart(steps, {"--refiner", "lv-1step"})),
        "--refiner lv-1step over a run of refiner_steps 1 replays its calibration");
    KINOMTL_EXPECT(replays(restart(named, {})) &&
                       replays(restart(named, {"--refiner-steps", "1"})) &&
                       replays(restart(named, {"--refiner", "distilled", "--refiner-steps", "1"})),
                   "refiner_steps 1 over a run of refiner lv-1step replays its calibration");
    const config::ltx2::GenerateOptions stronger =
        restart(steps, {"--refiner", "lv-1step", "--refiner-strength", "0.8"});
    KINOMTL_EXPECT(
        stronger.restart->refine_changes == std::vector<std::string>{"refiner_strength"} &&
            resolved_request(stronger).calibration.target == 0.25 &&
            resolved_request(stronger).calibration.warning_level == 0.35,
        "lv-1step at 0.8 changes stage 2 and calibrates its own refine");
}

void check_restart_adapter_schedules() {
    const test::TemporaryDirectory directory;
    const fs::path& at = directory.path;
    for (const char* name : {"run.mp4", "run_stage1.safetensors", "run.safetensors",
                             "run_text.safetensors", "edited.safetensors"}) {
        std::ofstream(at / name) << name;
    }
    const fs::path sol = at / "sol.safetensors";
    const fs::path alternate = at / "sol-2gb.safetensors";
    std::ofstream(sol) << "SoL adapter";
    std::ofstream(alternate) << "alternate SoL adapter";
    auto one_step = resolved({"--refiner-steps", "1", "--refiner-adapter", "sol25",
                              "--refiner-adapter-step-strengths", "1"});
    one_step.adapters.at(0).path = sol;
    const std::string receipts = recorded_adapters(one_step);
    const auto write_log = [&](const char* name, std::string_view adapter) {
        const std::string log = (at / name).string();
        std::ofstream(log)
            << R"({"format": "kinomtl.run.v4", "model": "ltx2", "status": "completed",
  "configuration": {"duration": null, "frames": 25, "height": 320, "width": 512, "seed": 7,
               "seeds": null, "prompt": "a boat", "generate_audio": false,
               "model_generation": "2.5", "noise_stream": "mlx", "rank26": "off",
               "sparse_attention_refinement": "off", "first_frame_marker": "with-slots",
               "adain": "auto", "refiner_steps": 1, )"
            << adapter << R"(},
  "generation": {"model_generation": "2.5", "video_shape": [1, 3, 25, 320, 512]},
  "outputs": {"video": "run.mp4", "stage_1_latents": "run_stage1.safetensors",
              "final_latents": "run.safetensors", "text_conditioning": "run_text.safetensors"},
  "adapters": )"
            << receipts << R"(,
  "adain": {"region": 0.0, "calibration": {"refiner": "sol25-adapter", "steps": 1,
                                           "strength": 1.0, "refine_start": 0.909375,
                                           "offset": 0.12, "offset_source": "refine",
                                           "generation": "2.5", "target": 0.31,
                                           "target_source": "refine", "slope": 0.7,
                                           "warning_level": 0.4, "region_share": 0.1,
                                           "floor": 1.0, "cap": 3.5, "levels": "measured",
                                           "prediction": "measured", "region": "provisional"}},
  "report": {"adain": {"gauge": {"start": 1.2, "final": 0.95}}}})";
        return log;
    };
    const std::string list = write_log(
        "list.json", R"("refiner_adapter": "sol25", "refiner_adapter_step_strengths": [1])");
    const std::string window =
        write_log("window.json",
                  R"("refiner": "sol25-adapter", "refiner_adapter_sigma_window": "0.909375:0")");
    const std::string record =
        write_log("record.json",
                  R"("adapters": [{"name": "sol25", "stage1_strength": 0, "stage2_steps": [1]}])");
    const auto restart = [&](const std::string& log, std::vector<std::string_view> more) {
        std::vector<std::string_view> args = {"--restart", log, "--restart-from", "stage-2"};
        args.insert(args.end(), more.begin(), more.end());
        auto options = resolved(std::move(args));
        for (const auto& origin : options.origins) {
            options.adapters.at(origin.index).path =
                origin.keyword == "sol25-2gb" ? alternate : sol;
        }
        config::ltx2::compare_restart_adapters(options);
        return options;
    };
    const auto applied = [](const config::ltx2::GenerateOptions& options, double strength) {
        const std::vector<float> sigmas(options.stage2_sigmas.begin(), options.stage2_sigmas.end());
        return options.adapters.size() == 1 && options.origins.size() == 1 &&
               options.origins.front().keyword == "sol25" &&
               options.adapters.front().step_strengths(2, sigmas) == std::vector{strength};
    };
    for (const std::string* log : {&list, &window}) {
        const auto unchanged = restart(*log, {"--stage2-start", "auto", "--adain", "auto"});
        const auto calibration = resolved_request(unchanged).calibration;
        KINOMTL_EXPECT(unchanged.restart->refine_changes.empty() && applied(unchanged, 1.0) &&
                           calibration.target == 0.31 && calibration.offset == 0.12 &&
                           calibration.cap == 3.5,
                       "computed stage-2 start replays the unchanged adapter's saved calibration");
    }
    const auto scoped = restart(record, {"--set", "adapters=[]", "--refiner-adapter", "sol25",
                                         "--refiner-adapter-step-strengths", "1"});
    KINOMTL_EXPECT(
        scoped.restart->refine_changes.empty() && applied(scoped, 1.0) &&
            resolved_request(scoped).calibration.target == 0.31,
        "the same adapter and authored list replay across equivalent configuration scopes");

    const auto zero_list = restart(list, {"--set", "refiner_adapter_step_strengths=[0]"});
    const auto zero_window = restart(window, {"--refiner-adapter-sigma-window", "0.909375:0@0"});
    const auto check_zero = [&](config::ltx2::GenerateOptions options, const std::string& key,
                                std::vector<std::string_view> explicit_timing) {
        std::vector<std::string_view> args = {"--adain", "auto",      "--refiner-steps",
                                              "1",       "--adapter", "sol25:0:1"};
        args.insert(args.end(), explicit_timing.begin(), explicit_timing.end());
        const auto explicit_record = resolved(std::move(args));
        const auto expected = resolved_request(explicit_record).calibration;
        const auto actual = resolved_request(options).calibration;
        KINOMTL_EXPECT(options.restart->refine_changes == std::vector{key} &&
                           applied(options, 0.0) && applied(explicit_record, 0.0) &&
                           actual.target == 0.25 && actual.target == expected.target &&
                           actual.slope == expected.slope && actual.offset == expected.offset &&
                           actual.cap == expected.cap,
                       key + " disables SoL and selects the explicit record's calibration");
        options.restart->source_stage2_adapters.clear();
        config::ltx2::compare_restart_adapters(options);
        KINOMTL_EXPECT(options.restart->stage2_adapter_changes &&
                           options.restart->stage2_adapter_changes->empty(),
                       "a disabled adapter has no applied stage-2 entry to compare");
    };
    check_zero(zero_list, "refiner_adapter_step_strengths", {"--adapter-stage2-steps", "0"});
    check_zero(zero_window, "refiner_adapter_sigma_window",
               {"--adapter-stage2-sigma-window", "0.909375:0@0"});

    const auto variant =
        restart(list, {"--refiner-adapter", "sol25-2gb", "--refiner-adapter-step-strengths", "1"});
    const auto changed_calibration = resolved_request(variant).calibration;
    const auto explicit_variant = resolved({"--adain", "auto", "--refiner-steps", "1", "--adapter",
                                            "sol25-2gb:0:1", "--adapter-stage2-steps", "1"});
    const auto matching_variant = resolved_request(explicit_variant).calibration;
    KINOMTL_EXPECT(variant.restart->refine_changes == std::vector<std::string>{"refiner_adapter"} &&
                       changed_calibration.target == matching_variant.target &&
                       changed_calibration.offset == matching_variant.offset &&
                       changed_calibration.cap == matching_variant.cap,
                   "a different file choice selects a fresh calibration in the same refine class");

    const std::string start = (at / "edited.safetensors").string();
    const auto supplied =
        restart(list, {"--stage2-start", start, "--refiner-adapter-step-strengths", "0.8"});
    std::vector<std::string> warnings;
    const auto receipt = config::ltx2::restart_record(*supplied.restart, supplied.text_conditioning,
                                                      supplied.seed, warnings);
    const auto* input = receipt.find("inputs")->find("stage_2_start");
    KINOMTL_EXPECT(
        input != nullptr && input->find("sha256")->as_string() == config::file_sha256(start) &&
            supplied.restart->stage2_start == start && config::ltx2::stage2_runs(supplied) &&
            !config::ltx2::upscales_stage2(supplied) && applied(supplied, 0.8) &&
            !supplied.restart->stage2_adapter_changes &&
            config::ltx2::adain_warnings(supplied, ltx2::ModelGeneration::ltx25).empty(),
        "the receipt identifies the supplied start and the edited strength reaches stage 2");
}

void check_warnings() {
    const auto warnings = [](std::vector<std::string_view> arguments,
                             ltx2::ModelGeneration generation = ltx2::ModelGeneration::ltx25) {
        const auto options = resolved(std::move(arguments), generation);
        return config::ltx2::adain_warnings(options, generation);
    };
    const auto calibrated = resolved({"--refiner", "sol25-adapter", "--adain", "auto"});
    KINOMTL_EXPECT(calibrated.adapters.size() == 1 && calibrated.origins.size() == 1 &&
                       calibrated.origins.front().keyword == "sol25" &&
                       calibrated.adapters.front().step_strengths(
                           2, config::ltx2::stage_schedule(calibrated, 2)) == std::vector{1.0},
                   "the calibrated refine binds SoL at strength 1 for its one step");
    const auto sol25 = warnings({"--refiner", "sol25", "--adain", "auto"});
    const auto mid =
        warnings({"--refiner", "sol25-adapter", "--refiner-noise", "mid", "--adain", "auto"});
    const auto diffusion =
        warnings({"--refiner", "sol25-adapter", "--adain", "auto", "--video-vae", "diffusion"});
    const auto ltx23 =
        warnings({"--refiner", "sol25-adapter", "--adain", "auto"}, ltx2::ModelGeneration::ltx23);
    const auto no_level = warnings({"--adain-guard", "retry"});
    const auto retry = warnings({"--refiner", "sol25", "--adain-guard", "retry"});
    const auto plain = warnings({"--refiner", "sol25"});
    const auto draft =
        warnings({"--adain", "auto", "--stop-after", "stage-1", "--refiner", "sol25"});
    KINOMTL_EXPECT(config::ltx2::adain_warnings(calibrated, ltx2::ModelGeneration::ltx25).empty() &&
                       plain.empty() && draft.empty(),
                   "auto on its calibration, a factor given and a draft warn nothing");
    KINOMTL_EXPECT(sol25.size() == 1 &&
                       sol25[0].starts_with("AdaIN auto runs out of its calibration") &&
                       sol25[0].contains("unmeasured") && sol25[0].contains("untested"),
                   "auto on sol25: its prediction and target are borrowed");
    KINOMTL_EXPECT(mid.size() == 1 && mid[0].contains("the refine starts at 0.725") &&
                       diffusion.size() == 1 && diffusion[0].contains("diffusion decoder") &&
                       ltx23.size() == 1 && ltx23[0].contains("this run is LTX-2.3"),
                   "auto from another level, with the diffusion decoder, on another generation");
    KINOMTL_EXPECT(no_level.size() == 1 && no_level[0].contains("knows no warning level") &&
                       retry.size() == 1 &&
                       retry[0].starts_with("The AdaIN guard retries at a provisional"),
                   "a retrying guard without a level, or on a provisional one");
}

void check_records() {
    config::ltx2::GenerateOptions options =
        resolved({"--refiner", "sol25-adapter", "--adain", "auto", "--adain-region", "1.5"});
    const ltx2::AdainRequest request =
        config::ltx2::adain_request(options, ltx2::ModelGeneration::ltx25);
    text::Value payload;
    payload.set("adain", config::ltx2::adain_record(options, request));
    const text::Value* record = payload.find("adain");
    const text::Value* calibration = record->find("calibration");
    KINOMTL_EXPECT(record->find("adain")->as_string() == "auto" &&
                       record->find("spread")->as_string() == "match" &&
                       record->find("guard")->as_string() == "warn" &&
                       record->find("region")->as_real() == 1.5 &&
                       record->find("region_saturation")->as_string() == "off" &&
                       calibration->find("refiner")->as_string() == "sol25-adapter" &&
                       calibration->find("target")->as_real() == 0.6 &&
                       calibration->find("target_source")->as_string() == "refine" &&
                       calibration->find("offset_source")->as_string() == "refine" &&
                       calibration->find("warning_level")->as_real() == 0.85 &&
                       calibration->find("levels")->as_string() == "measured" &&
                       calibration->find("region")->as_string() == "provisional",
                   "the run log's record: the options, auto's target and the calibration");
    const std::optional<config::ltx2::SavedAdain> unread = config::ltx2::saved_adain(payload);
    KINOMTL_EXPECT(unread && unread->offset == 0.10 && !unread->start && !unread->final,
                   "a record without the report's readings is a saved AdaIN without them");
    text::Value gauge;
    gauge.set("start", text::Value::from_real(1.1));
    gauge.set("final", text::Value::from_real(0.7));
    text::Value adain;
    adain.set("gauge", std::move(gauge));
    text::Value report;
    report.set("adain", std::move(adain));
    payload.set("report", std::move(report));
    const std::optional<config::ltx2::SavedAdain> saved = config::ltx2::saved_adain(payload);
    KINOMTL_EXPECT(saved && saved->refiner == "sol25-adapter" && saved->steps == 1 &&
                       saved->strength == 1.0 && saved->refine_start == 0.909375 &&
                       saved->region == 1.5 && saved->start == 1.1 && saved->final == 0.7,
                   "a run log's record and readings read back as its AdaIN");
}

void check_calibration_file() {
    const config::ltx2::AdainCalibrationData& data = config::ltx2::adain_calibration();
    bool covered = true;
    for (const auto& [refiner, steps] :
         {std::pair{"distilled", 3}, std::pair{"distilled", 1}, std::pair{"sol23", 1},
          std::pair{"sol25", 1}, std::pair{"sol25-adapter", 1}}) {
        covered = covered && config::ltx2::adain_refine_calibration(refiner, steps) != nullptr;
    }
    // Each refiner choice's one-step refine, by the refine it runs: lv-1step's the distilled one.
    const config::GenerateField& refiner = *config::model_named("ltx2").find_field("refiner");
    for (const std::string& choice : refiner.choices) {
        const config::ltx2::GenerateOptions one_step =
            resolved({"--refiner", choice, "--refiner-steps", "1"});
        covered = covered && config::ltx2::adain_refine_calibration(
                                 config::ltx2::adain_refiner(one_step), 1) != nullptr;
    }
    KINOMTL_EXPECT(data.gauge.full.size() == 128 && data.gauge.half.size() == 128 &&
                       !data.provenance.empty() && data.floor == 1.0 && data.cap == 4.0 && covered,
                   "the built-in calibration: a gauge of 128 means each side, the floor and the "
                   "cap, and a refine for every refiner choice and its steps");
    const std::string means = [] {
        std::string out = "[";
        for (int c = 0; c < 128; ++c) {
            out += (c == 0 ? "" : ", ") + std::to_string(0.001 * c);
        }
        return out + "]";
    }();
    const std::string refine =
        R"({"refiner": "sol25", "steps": 1, "generation": "2.5", "target": 0.6,
            "warning_level": null, "levels": "measured", "slope": 0.68, "offset": 0.1,
            "prediction": "provisional", "region_share": 0.11, "region": "provisional",
            "basis": "a test"})";
    const auto read = [](const std::string& json) {
        return test::thrown([&] { config::ltx2::read_adain_calibration(json, "test.json"); });
    };
    const std::string good_half = [] {
        std::string out = "[";
        for (int c = 0; c < 128; ++c) {
            out += (c == 0 ? "" : ", ") + std::to_string(0.001 * c + 0.01);
        }
        return out + "]";
    }();
    // Anchored's section: `count` coefficients, the support window `window`, the source `source`.
    const auto anchored = [](int count, int window, const std::string& source) {
        std::string coefficients = "[";
        for (int i = 0; i < count; ++i) {
            coefficients += (i == 0 ? "" : ", ") + std::to_string(0.0001 * (i % 17));
        }
        return R"({"provenance": "a test", "source_sha256": ")" + source +
               R"(", "texture": {"coefficients": )" + coefficients +
               R"(], "bias": -4.5, "square_scale": 0.5, "square_cap": 16.0, "box_window": 3,
                   "logit_low": -9.0, "logit_high": 0.0, "floor": 0.003},
               "gate": {"luma_scale": 255.0, "ramp_low": 4.0, "ramp_high": 8.0,
                        "support_window": )" +
               std::to_string(window) + R"(, "support_low": 0.25, "support_high": 0.7,
                        "persistence_window": 3},
               "texture_cap": 4.0, "background_auto_cap": 2.0})";
    };
    const std::string sha(64, 'a');
    std::string section = anchored(384, 3, sha);
    const auto document = [&](const std::string& half, const std::string& automatic,
                              const std::string& refines) {
        return R"({"gauge": {"provenance": "a test", "full": )" + means + R"(, "half": )" + half +
               R"(}, "auto": )" + automatic + R"(, "anchored": )" + section + R"(, "refiners": [)" +
               refines + "]}";
    };
    const std::string floor_cap = R"({"floor": 1.0, "cap": 4.0})";
    const config::ltx2::AdainCalibrationData read_back =
        config::ltx2::read_adain_calibration(document(good_half, floor_cap, refine), "test.json");
    KINOMTL_EXPECT(read_back.refines.size() == 1 && !read_back.refines[0].warning_level &&
                       read_back.refines[0].levels_measured &&
                       !read_back.refines[0].prediction_measured,
                   "a file of one refine reads, its level null");
    std::string twice = refine;
    KINOMTL_EXPECT(
        read(document(means, floor_cap, refine)).contains("the same means") &&
            read(document("[1.0]", floor_cap, refine))
                .contains("not an array of 128 channel means") &&
            read(document(good_half, R"({"floor": 2.0, "cap": 1.0})", refine))
                .contains("the floor at most the cap") &&
            read(document(good_half, floor_cap, refine + ", " + twice)).contains("given twice") &&
            read(document(
                     good_half, floor_cap,
                     std::string(refine).replace(refine.find("\"steps\": 1"), 10, "\"steps\": 2")))
                .contains("not 1 or 3") &&
            read(document(
                     good_half, floor_cap,
                     std::string(refine).replace(refine.find("\"measured\""), 10, "\"guessed\"")))
                .contains("not \"measured\" or \"provisional\"") &&
            read(document(good_half, floor_cap,
                          std::string(refine).replace(refine.find("\"slope\": 0.68"), 13,
                                                      "\"slope\": 0.0")))
                .contains("not above 0") &&
            read(document(good_half, floor_cap,
                          std::string(refine).replace(refine.find("\"basis\""), 7, "\"basic\"")))
                .contains("unknown key \"basic\""),
        "a file with the same means, too few, a floor above the cap, a refine twice, steps 2, an "
        "unknown mark, a slope of 0 or an unknown key is refused");
    // Anchored's section: the built-in one reads, as copied from its probe file; one of 383
    // coefficients, an even window or a source that is not a SHA-256 is refused.
    KINOMTL_EXPECT(data.texture.coefficients.size() == 384 && data.texture.bias == -4.44429f &&
                       data.texture.coefficients.front() == -0.0257885233f &&
                       data.texture.coefficients.back() == 0.0329599753f &&
                       data.texture.box_window == 3 && data.texture.support_window == 3 &&
                       data.texture.persistence_window == 3 && data.texture.floor == 0.003f &&
                       data.texture.ramp_low == 4.0f && data.texture.ramp_high == 8.0f &&
                       data.texture.support_low == 0.25f && data.texture.support_high == 0.70f &&
                       data.texture.texture_cap == 4.0 && data.texture.background_auto_cap == 2.0 &&
                       data.anchored_source ==
                           "e211ad2f84e0270a2bf2757b07086097dd460d64ef973b307f20444e7b358840" &&
                       !data.anchored_provenance.empty(),
                   "the built-in anchored estimate: 384 coefficients and the frozen constants, "
                   "with their source");
    section = anchored(383, 3, sha);
    const std::string few = read(document(good_half, floor_cap, refine));
    section = anchored(384, 4, sha);
    const std::string even = read(document(good_half, floor_cap, refine));
    section = anchored(384, 3, "not a hash");
    const std::string unhashed = read(document(good_half, floor_cap, refine));
    KINOMTL_EXPECT(few.contains("383 coefficients, not 384") &&
                       even.contains("a window is not an odd number of tokens") &&
                       unhashed.contains("not 64 lowercase hexadecimal digits"),
                   "an anchored section of 383 coefficients, an even window or no SHA-256 is "
                   "refused: " +
                       few + " / " + even + " / " + unhashed);
}

// --adain anchored and its options: their defaults, values and ranges; their refusals beside a
// factor or auto, a run of one stage and text to audio, and anchored's beside a spread factor and
// a retrying guard; the target and the measured offset beside anchored, which auto's factor reads;
// a layer that gives a factor or auto clears a lower layer's anchored options; the request carries
// the calibration file's estimate; the plan's text; the warnings off what was tested; the run log's
// record; a decode restart locks the options, a stage-2 restart leaves them open; and the effective
// configuration writes them when given and reads back.
void check_anchored() {
    const auto plain = bound({"--adain", "anchored"});
    const auto given = bound({"--adain", "anchored", "--adain-detail", "1.25", "--adain-background",
                              "auto", "--adain-fallback", "off"});
    const auto factor = bound({"--adain", "anchored", "--adain-background", "1.5"});
    KINOMTL_EXPECT(plain.adain.anchored && !plain.adain.automatic && plain.adain.detail == 0.75 &&
                       plain.adain.background == ltx2::AdainBackground::draft &&
                       plain.adain.fallback == ltx2::AdainFallback::automatic &&
                       plain.adain.given == "adain",
                   "anchored: detail 0.75, the draft's background, the fallback to auto");
    KINOMTL_EXPECT(given.adain.detail == 1.25 &&
                       given.adain.background == ltx2::AdainBackground::automatic &&
                       given.adain.fallback == ltx2::AdainFallback::off &&
                       factor.adain.background == ltx2::AdainBackground::factor &&
                       factor.adain.background_factor == 1.5,
                   "a detail, an auto or a factor background and the fallback off");
    const std::string ranges[] = {refusal({"--adain", "anchored", "--adain-detail", "2.5"}),
                                  refusal({"--adain", "anchored", "--adain-background", "4.5"}),
                                  refusal({"--adain", "anchored", "--adain-background", "dark"}),
                                  refusal({"--adain", "anchored", "--adain-fallback", "push"})};
    KINOMTL_EXPECT(ranges[0].contains("adain_detail takes a number from 0 to 2") &&
                       ranges[1].contains("adain_background takes \"draft\" or \"auto\", or a "
                                          "number from 0 to 4") &&
                       ranges[2].contains("--adain-background takes draft or auto") &&
                       ranges[3].contains("--adain-fallback takes auto or off"),
                   "a detail past 2, a background past 4 or unknown, and an unknown fallback: " +
                       ranges[0] + " / " + ranges[1] + " / " + ranges[2] + " / " + ranges[3]);
    KINOMTL_EXPECT(
        refusal({"--adain-detail", "1"})
                .contains("adain_detail shapes adain anchored's texture push, and adain is 1 (the "
                          "default): give adain = \"anchored\"") &&
            refusal({"--adain", "auto", "--adain-background", "auto"})
                .contains("adain_background shapes adain anchored's texture push, and adain is "
                          "auto") &&
            refusal({"--adain", "2", "--adain-fallback", "off"}).contains("and adain is 2:"),
        "anchored's options beside the default factor, auto or a factor");
    KINOMTL_EXPECT(
        refusal({"--adain", "anchored", "--adain-spread", "1.5"})
                .contains("adain_spread 1.5 gives the spread a factor of its own") &&
            bound({"--adain", "anchored", "--adain-spread", "match"}).adain.anchored &&
            refusal({"--adain", "anchored", "--adain-guard", "retry"})
                .contains("adain_guard retry runs stage 2 again at one lower shared push") &&
            bound({"--adain", "anchored", "--adain-guard", "off"}).adain.guard == AdainGuard::off &&
            refusal({"--stages", "1", "--adain", "anchored"})
                .contains("adain restyles the upscaled latent, and stages 1 runs no upscale") &&
            refusal({"--no-generate-video", "--adain-detail", "1"}).contains("has no stage 2"),
        "anchored beside a spread factor, a retrying guard or one stage, and its options in text "
        "to audio");
    KINOMTL_EXPECT(bound({"--adain", "anchored", "--adain-target", "0.7"}).adain.target == 0.7 &&
                       refusal({"--adain", "anchored", "--adain-offset", "measured"})
                           .contains("which only a stage-2 restart reads"),
                   "a target beside anchored, and the measured offset only at a stage-2 restart");

    const test::TemporaryDirectory directory;
    const fs::path file = directory.path / "anchored.toml";
    std::ofstream(file) << "adain = \"anchored\"\nadain_detail = 1.25\nadain_background = "
                           "\"auto\"\nadain_fallback = \"off\"\n";
    const auto to_factor = bound({"--config", file.string(), "--adain", "2"});
    const auto to_auto = bound({"--config", file.string(), "--adain", "auto"});
    const auto restated = bound({"--config", file.string(), "--adain", "anchored"});
    KINOMTL_EXPECT(
        to_factor.adain.factor == 2.0 && to_factor.adain.detail == 0.75 &&
            to_factor.adain.background == ltx2::AdainBackground::draft && to_auto.adain.automatic &&
            to_auto.adain.fallback == ltx2::AdainFallback::automatic &&
            restated.adain.detail == 1.25 && restated.adain.fallback == ltx2::AdainFallback::off,
        "a factor or auto in a higher layer clears anchored's options; restating "
        "anchored keeps them");

    const config::ltx2::AdainCalibrationData& data = config::ltx2::adain_calibration();
    const ltx2::AdainRequest sol =
        resolved_request(resolved({"--refiner", "sol25-adapter", "--adain", "anchored"}));
    const ltx2::AdainRequest parts = resolved_request(
        resolved({"--refiner", "sol25-adapter", "--adain", "anchored", "--adain-background", "1.5",
                  "--adain-fallback", "off", "--adain-detail", "1", "--adain-region", "2"}));
    KINOMTL_EXPECT(sol.anchored && !sol.automatic && sol.factor == 0.0 && sol.restyles() &&
                       sol.anchored->texture.coefficients == data.texture.coefficients &&
                       sol.anchored->texture.bias == data.texture.bias &&
                       sol.calibration.target == 0.6 && sol.calibration.warning_level == 0.85 &&
                       parts.anchored->detail == 1.0 &&
                       parts.anchored->background == ltx2::AdainBackground::factor &&
                       parts.anchored->background_factor == 1.5 &&
                       parts.anchored->fallback == ltx2::AdainFallback::off,
                   "the request carries anchored's options and the calibration file's estimate");
    KINOMTL_EXPECT(config::ltx2::adain_text(sol) ==
                           "anchored (detail 0.75, background draft, fallback auto, target 0.6), "
                           "to the stage-1 latent's statistics; guard warn past 0.85" &&
                       config::ltx2::adain_text(parts).starts_with(
                           "anchored (detail 1, background 1.5, fallback off, target 0.6)"),
                   "the plan's text names anchored's options and auto's target");

    const auto warnings = [](std::vector<std::string_view> arguments) {
        config::ltx2::GenerateOptions options = resolved(std::move(arguments));
        return config::ltx2::adain_warnings(options, ltx2::ModelGeneration::ltx25);
    };
    const auto tested = warnings({"--refiner", "sol25-adapter", "--adain", "anchored"});
    const auto tested_auto = warnings({"--refiner", "sol25-adapter", "--adain", "auto"});
    const auto sol23 =
        warnings({"--refiner", "sol23", "--refiner-noise", "high", "--adain", "anchored"});
    const auto distilled = warnings({"--adain", "anchored"});
    const auto region =
        warnings({"--refiner", "sol25-adapter", "--adain", "anchored", "--adain-region", "2"});
    const auto coherent =
        warnings({"--refiner", "sol25-adapter", "--refiner-coherence", "4", "--adain", "anchored"});
    const auto low =
        warnings({"--refiner", "sol25-adapter", "--refiner-noise", "low", "--adain", "anchored"});
    const std::string_view calibration_out =
        "AdaIN anchored runs out of its calibration, so auto's factor, which its fallback and an "
        "auto background take, and the forecast it falls back on are provisional: ";
    KINOMTL_EXPECT(tested.empty() && tested_auto.empty(),
                   "the clean SoL 2.5 high control warns nothing, anchored or auto");
    KINOMTL_EXPECT(
        coherent.size() == 1 && coherent[0].starts_with(calibration_out) &&
            coherent[0].contains("temporal coherence runs") && low.size() == 1 &&
            low[0].contains("the refine starts at 0.5") && sol23.size() == 1 &&
            sol23[0].starts_with(calibration_out) &&
            sol23[0].contains("its prediction for sol23, final = 0.1 + 0.68 x start, is "
                              "unmeasured") &&
            sol23[0].contains("its level for sol23, 0.85, is untested"),
        "anchored names the calibration's qualifications auto names, and its warning level's: " +
            (sol23.empty() ? std::string() : sol23[0]));
    // With the fallback off, the forecast decides nothing, and auto's factor and target count only
    // for an auto background.
    const auto off = warnings({"--refiner", "sol25-adapter", "--refiner-noise", "mid", "--adain",
                               "anchored", "--adain-background", "3", "--adain-fallback", "off"});
    const auto off_auto =
        warnings({"--refiner", "sol25-adapter", "--refiner-noise", "mid", "--adain", "anchored",
                  "--adain-background", "auto", "--adain-fallback", "off"});
    const auto borrowed = warnings({"--refiner", "sol25", "--adain", "anchored"});
    const auto borrowed_off =
        warnings({"--refiner", "sol25", "--adain", "anchored", "--adain-fallback", "off"});
    KINOMTL_EXPECT(
        off.size() == 1 &&
            off[0] ==
                "AdaIN anchored runs out of its calibration, so the forecast it reports, "
                "which decides nothing with --adain-fallback off, is provisional: the "
                "refine starts at 0.725, and the calibration is from high, 0.909375: a "
                "lower start passes more of the start latent into the final, so auto may "
                "overshoot" &&
            off_auto.size() == 1 &&
            off_auto[0].starts_with(
                "AdaIN anchored runs out of its calibration, so auto's factor, which its auto "
                "background takes, and the forecast it reports, which decides nothing with "
                "--adain-fallback off, are provisional: the refine starts at 0.725"),
        "with the fallback off, the forecast anchored reports is named as deciding nothing: " +
            (off.empty() ? std::string() : off[0]));
    KINOMTL_EXPECT(borrowed.size() == 2 && borrowed[0].starts_with(calibration_out) &&
                       borrowed[0].contains("its target for sol25, 0.6, is untested") &&
                       borrowed_off.size() == 2 && !borrowed_off[0].contains("its target for") &&
                       borrowed_off[0].contains("its level for sol25, 0.85, is untested"),
                   "auto's target is named only where auto's factor restyles: " +
                       (borrowed_off.empty() ? std::string() : borrowed_off[0]));
    KINOMTL_EXPECT(distilled.size() == 2 && distilled[0].starts_with(calibration_out) &&
                       distilled[1].starts_with("AdaIN anchored runs untested: a refine with "
                                                "distilled in three steps") &&
                       region.size() == 2 &&
                       region[0].contains("the region levels raise it by 0.11 per unit") &&
                       region[1].contains("region levels at 2"),
                   "anchored warns off sol25-adapter and sol23 in one step, and with region "
                   "levels");

    config::ltx2::GenerateOptions recorded = resolved(
        {"--refiner", "sol25-adapter", "--adain", "anchored", "--adain-background", "1.5"});
    text::Value payload;
    payload.set("adain", config::ltx2::adain_record(recorded, resolved_request(recorded)));
    const text::Value* record = payload.find("adain");
    const text::Value* anchored = record->find("anchored");
    const std::optional<config::ltx2::SavedAdain> saved = config::ltx2::saved_adain(payload);
    KINOMTL_EXPECT(record->find("adain")->as_string() == "anchored" && anchored != nullptr &&
                       anchored->find("detail")->as_real() == 0.75 &&
                       anchored->find("background")->as_real() == 1.5 &&
                       anchored->find("fallback")->as_string() == "auto" &&
                       anchored->find("texture_source")->as_string() == data.anchored_source &&
                       saved && saved->refiner == "sol25-adapter" && saved->calibration,
                   "the run log's record names anchored and its options, and reads back as a "
                   "saved AdaIN");
    const config::ltx2::GenerateOptions plain_record = resolved({"--adain", "auto"});
    KINOMTL_EXPECT(
        config::ltx2::adain_record(plain_record, resolved_request(plain_record)).find("anchored") ==
            nullptr,
        "a run that is not anchored records no anchored options");

    const config::Model& model = config::model_named("ltx2");
    const auto locked = [&](const std::string& current, const std::string& parent,
                            const std::string& stage) {
        return test::thrown([&] {
            config::ltx2::refuse_restart_changes(model, values(current), values(parent), stage);
        });
    };
    for (const std::string option :
         {"adain_detail = 1.25", "adain_background = \"auto\"", "adain_fallback = \"off\""}) {
        const std::string name = option.substr(0, option.find(' '));
        const std::string with = "adain = \"anchored\"\n" + option;
        KINOMTL_EXPECT(locked(with, "adain = \"anchored\"", "decode")
                               .contains(name + " belongs to an earlier stage") &&
                           locked(with, with, "decode") == "none" &&
                           locked(with, "adain = \"anchored\"", "stage-2") == "none",
                       name + ": locked at a decode restart, open at stage 2");
    }
    KINOMTL_EXPECT(
        locked("adain = \"anchored\"\nadain_background = 1", "adain = \"anchored\"", "decode") ==
                "none" &&
            locked("adain = \"anchored\"\nadain_background = 1.0",
                   "adain = \"anchored\"\nadain_background = \"draft\"", "decode") == "none" &&
            locked("adain = \"anchored\"\nadain_background = 1.1", "adain = \"anchored\"", "decode")
                .contains("adain_background belongs to an earlier stage") &&
            locked("adain = \"anchored\"\nadain_background = \"auto\"",
                   "adain = \"anchored\"\nadain_background = 2", "decode")
                .contains("adain_background belongs to an earlier stage"),
        "a decode restart takes background 1 for the draft's, and refuses 1.1 and auto");
    KINOMTL_EXPECT(locked("adain = \"anchored\"", "adain = \"auto\"", "decode")
                           .contains("adain belongs to an earlier stage") &&
                       locked("adain = \"anchored\"\nadain_fallback = \"auto\"\nadain_detail = "
                              "0.75\nadain_background = \"draft\"",
                              "adain = \"anchored\"", "decode") == "none",
                   "anchored against auto is a change at a decode restart; its defaults written "
                   "out are none");

    const config::GenerateConfiguration configuration =
        cli::compose_generate({"--prompt", "a cat", "--refiner", "sol25-adapter", "--adain",
                               "anchored", "--adain-detail", "1.25", "--stop-after", "stage-1"});
    config::ltx2::GenerateOptions options = config::ltx2::bind_options(configuration);
    config::ltx2::resolve_stages(options, ltx2::ModelGeneration::ltx25);
    const text::Value effective = config::ltx2::effective_record(
        configuration, options, directory.path / "clip.mp4", ltx2::ModelGeneration::ltx25);
    const fs::path saved_file = directory.path / "effective.toml";
    std::ofstream(saved_file) << config::ltx2::effective_config(
        configuration, options, directory.path / "clip.mp4", ltx2::ModelGeneration::ltx25);
    const auto read_back = bound({"--config", saved_file.string()});
    KINOMTL_EXPECT(effective.find("adain")->as_string() == "anchored" &&
                       effective.find("adain_detail")->as_real() == 1.25 &&
                       effective.find("adain_background") == nullptr &&
                       effective.find("adain_fallback") == nullptr && read_back.adain.anchored &&
                       read_back.adain.detail == 1.25,
                   "the effective configuration writes anchored's options given, and a draft's "
                   "reads back");
}

// A stage-2 restart of an anchored run: its options carry over from the saved run's
// configuration, the saved calibration replays whole as the restart refines as the saved run did,
// and a restart that changes an anchored option alone changes only that, the calibration still
// replayed.
void check_anchored_restart() {
    const test::TemporaryDirectory directory;
    const fs::path& at = directory.path;
    for (const char* name :
         {"run.mp4", "run_stage1.safetensors", "run.safetensors", "run_text.safetensors"}) {
        std::ofstream(at / name) << name;
    }
    const std::string sol = (at / "sol.safetensors").string();
    std::ofstream(sol) << "SoL adapter";
    const std::string receipts =
        recorded_adapters(resolved({"--refiner", "sol25-adapter", "--refiner-adapter", sol}));
    const std::string stations = recorded_stations(at);
    const std::string log = (at / "anchored.json").string();
    std::ofstream(log) << R"({"format": "kinomtl.run.v4", "model": "ltx2", "status": "completed",
  "configuration": {"duration": null, "frames": 25, "height": 320, "width": 512, "seed": 7,
               "seeds": null, "prompt": "a boat", "generate_audio": false,
               "model_generation": "2.5", "noise_stream": "mlx", "rank26": "off",
               "sparse_attention_refinement": "off", "first_frame_marker": "with-slots",
               "refiner": "sol25-adapter", "refiner_adapter": )" +
                              text::dump_json(text::Value::from_string(sol),
                                              text::JsonLayout::compact) +
                              R"(, "adain": "anchored", "adain_detail": 1.25,
               "adain_fallback": "off"},
  "generation": {"model_generation": "2.5", "video_shape": [1, 3, 25, 320, 512]},
  "outputs": {"video": "run.mp4", "stage_1_latents": "run_stage1.safetensors",
              "final_latents": "run.safetensors", "text_conditioning": "run_text.safetensors"},
  "output_fingerprints": )" + stations +
                              R"(,
  "adapters": )" + receipts + R"(,
  "adain": {"adain": "anchored", "region": 0.0,
            "anchored": {"detail": 1.25, "background": "draft", "fallback": "off"},
            "calibration": {"refiner": "sol25-adapter", "steps": 1, "strength": 1.0,
                            "refine_start": 0.909375, "offset": 0.12, "offset_source": "refine",
                            "generation": "2.5", "target": 0.55, "target_source": "refine",
                            "slope": 0.7, "warning_level": 0.9, "region_share": 0.1,
                            "floor": 1.0, "cap": 3.5, "levels": "measured",
                            "prediction": "measured", "region": "provisional"}},
  "report": {"adain": {"gauge": {"start": 0.9, "final": 0.7}}}})";
    const auto restart = [&](std::vector<std::string_view> more) {
        std::vector<std::string_view> arguments = {"--restart", log, "--restart-from", "stage-2"};
        arguments.insert(arguments.end(), more.begin(), more.end());
        auto options = resolved(std::move(arguments));
        config::ltx2::compare_restart_adapters(options);
        return options;
    };
    const config::ltx2::GenerateOptions same = restart({});
    const config::ltx2::GenerateOptions detail = restart({"--adain-detail", "1"});
    const config::ltx2::GenerateOptions to_auto = restart({"--adain", "auto"});
    const ltx2::AdainRequest replayed = resolved_request(same);
    KINOMTL_EXPECT(same.adain.anchored && same.adain.detail == 1.25 &&
                       same.adain.fallback == ltx2::AdainFallback::off && replayed.anchored &&
                       replayed.anchored->detail == 1.25 && replayed.calibration.target == 0.55 &&
                       replayed.calibration.warning_level == 0.9 &&
                       replayed.calibration.offset == 0.12 && replayed.calibration.slope == 0.7 &&
                       replayed.calibration.cap == 3.5,
                   "an unchanged restart keeps anchored's options and replays the saved "
                   "calibration whole");
    KINOMTL_EXPECT(detail.adain.detail == 1.0 &&
                       detail.adain.fallback == ltx2::AdainFallback::off &&
                       resolved_request(detail).calibration.target == 0.55 &&
                       resolved_request(detail).calibration.offset == 0.12 &&
                       to_auto.adain.automatic && to_auto.adain.detail == 0.75 &&
                       to_auto.adain.fallback == ltx2::AdainFallback::automatic,
                   "a restart that changes the detail changes it alone, still replaying; one "
                   "that gives auto drops anchored's options");
    // The measured offset, which auto's factor takes for anchored too, says why it has none,
    // beside the replay's own warning that this build would calibrate the refine otherwise.
    const std::vector<std::string> unmeasured = config::ltx2::adain_warnings(
        restart({"--adain-offset", "measured"}), ltx2::ModelGeneration::ltx25);
    const auto says = [&](std::string_view start) {
        return std::ranges::any_of(
            unmeasured, [&](const std::string& warning) { return warning.starts_with(start); });
    };
    KINOMTL_EXPECT(unmeasured.size() == 2 &&
                       says("AdaIN replays the saved run's calibration for sol25-adapter") &&
                       says("AdaIN measures no offset from the saved run's final (--adain-offset "
                            "measured)"),
                   "an anchored restart that asks for the measured offset and cannot have it says "
                   "why");
}

void check_effective() {
    const test::TemporaryDirectory directory;
    const config::GenerateConfiguration configuration = cli::compose_generate(
        {"--prompt", "a cat", "--refiner", "sol25-adapter", "--adain", "auto", "--adain-target",
         "0.5", "--adain-region", "2", "--stop-after", "stage-1"});
    config::ltx2::GenerateOptions options = config::ltx2::bind_options(configuration);
    config::ltx2::resolve_stages(options, ltx2::ModelGeneration::ltx25);
    const text::Value record = config::ltx2::effective_record(
        configuration, options, directory.path / "clip.mp4", ltx2::ModelGeneration::ltx25);
    KINOMTL_EXPECT(record.find("adain")->as_string() == "auto" &&
                       record.find("adain_target")->as_real() == 0.5 &&
                       record.find("adain_region")->as_real() == 2.0 &&
                       record.find("adain_guard") == nullptr &&
                       record.find("adain_region_window") == nullptr &&
                       record.find("adain_spread") == nullptr,
                   "the effective configuration writes the sub-options given, and only them");
    const std::string toml = config::ltx2::effective_config(
        configuration, options, directory.path / "clip.mp4", ltx2::ModelGeneration::ltx25);
    const fs::path file = directory.path / "effective.toml";
    std::ofstream(file) << toml;
    const auto read = bound({"--config", file.string()});
    KINOMTL_EXPECT(read.adain.automatic && read.adain.target == 0.5 && read.adain.region == 2.0,
                   "a draft's effective configuration reads back with its AdaIN");
}

}  // namespace

int main() {
    return test::run("adain", [] {
        test::clear_configuration_environment();
        check_binding();
        check_refusals();
        check_layers();
        check_restart_locks();
        check_request();
        check_effective_refine();
        check_stage2_profile();
        check_planned_refine();
        check_restart_offset();
        check_restart_snapshot();
        check_restart_inputs();
        check_restart_replay();
        check_restart_target();
        check_restart_spellings();
        check_restart_adapter_schedules();
        check_warnings();
        check_records();
        check_calibration_file();
        check_effective();
        check_anchored();
        check_anchored_restart();
    });
}
