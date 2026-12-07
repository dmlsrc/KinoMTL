// Ordered adapter CLI records resolve to independent stage profiles. Shorthand and local
// modifiers preserve omission, repeated paths and literal filenames through a TOML roundtrip.
// Include and exclude terms are checked where they are given and locked in one spelling each.
// A sigma window's bands take their two ends in either order and print high to low; a list of
// strengths gives a stage one strength a step, as the window that yields the same strengths does.
// The distilled entry: --adapter-distilled true alone starts one without a path, and the found
// file and the generation's strengths complete it. With no --adapter, the distilled flags edit a
// configuration file's adapters and keep its others. A known adapter's keyword starts a record that
// names it, with strengths as a path takes them; a token with a / or a . is a path, ./NAME a file
// named like a keyword; the record takes the adapter's terms and stage strengths for the members
// it does not give, refuses a path or the distilled marker beside its name, and locks by its name.
#include "config/ltx2/adapter_records.hpp"

#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "cli/generate_arguments.hpp"
#include "config/generate_config.hpp"
#include "config/ltx2/binding.hpp"
#include "config/ltx2/known_adapters.hpp"
#include "config/ltx2/stage_locks.hpp"
#include "config/model.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/sampling.hpp"
#include "kinomtl/text/toml.hpp"
#include "kinomtl/text/value.hpp"
#include "kinomtl/text/write.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

text::Value records(std::span<const std::string_view> arguments) {
    const auto line = cli::read_command_line(config::model_named("ltx2"), arguments);
    const text::Value* value = line.layer.find("adapters");
    if (value == nullptr) {
        throw Error("expected adapter records");
    }
    return *value;
}

std::vector<ltx2::AdapterSelection> selections(const text::Value& records) {
    std::vector<ltx2::AdapterSelection> result;
    for (const auto& record : records.items()) {
        result.push_back(config::ltx2::adapter_selection(record));
    }
    return result;
}

// The message `arguments` are refused with, or "none".
std::string refusal(const std::vector<std::string_view>& arguments) {
    return test::thrown([&] { records(arguments); });
}

void ordered_profiles() {
    const std::string_view arguments[] = {
        "--adapter", "same.safetensors:0:0.5",    "--width",
        "512",       "--adapter-exclude",         "audio",
        "--adapter", "same.safetensors:-0.25",    "--image",
        "frame.png", "--adapter-stage2-strength", "0",
        "--adapter", "detail.safetensors",        "--adapter-strength=1024",
    };
    const text::Value parsed = records(arguments);
    const auto selected = selections(parsed);
    const auto first = ltx2::adapter_profile_for_stage(selected, 1);
    const auto second = ltx2::adapter_profile_for_stage(selected, 2);
    KINOMTL_EXPECT(first.size() == 2 && first[0].path == "same.safetensors" &&
                       first[0].strength == -0.25 && first[0].exclude.empty() &&
                       first[1].path == "detail.safetensors" && first[1].strength == 1024,
                   "stage 1 drops only its zero entry, retaining negative and large strengths");
    KINOMTL_EXPECT(
        second.size() == 2 && second[0].path == "same.safetensors" && second[0].strength == 0.5 &&
            second[0].exclude == std::vector<std::string>{"audio"} && second[1].strength == 1024,
        "stage 2 uses its own absolute strengths and the latest entry's exclusions");
    KINOMTL_EXPECT(parsed.items()[0].find("strength") == nullptr &&
                       parsed.items()[1].find("stage1_strength") == nullptr &&
                       parsed.items()[2].find("exclude") == nullptr,
                   "shorthand and modifiers leave unspecified members absent");
    text::Value root;
    root.set("adapters", parsed);
    const text::Value restored = text::from_toml(text::parse_toml(text::dump_config(root)));
    KINOMTL_EXPECT(restored == root, "TOML preserves separate records and member presence");
    const auto restored_profile =
        ltx2::adapter_profile_for_stage(selections(*restored.find("adapters")), 2);
    KINOMTL_EXPECT(restored_profile[0].strength == 0.5 && restored_profile[1].strength == 1024,
                   "the restored records resolve the same stage strengths");
    const std::string_view same_stage[] = {"--adapter", "same.safetensors:0.25", "--adapter",
                                           "same.safetensors:0.5"};
    KINOMTL_EXPECT(ltx2::adapter_profile_for_stage(selections(records(same_stage)), 1).size() == 2,
                   "the same path twice in one stage remains two additive entries");
}

void shorthand_and_overrides() {
    const std::string_view arguments[] = {
        "--adapter", "a.safetensors:0.25:0.75", "--adapter-strength",        "9",
        "--adapter", "b.safetensors:0.5",       "--adapter-stage2-strength", "-2"};
    const auto selected = selections(records(arguments));
    KINOMTL_EXPECT(
        selected[0].strength_for_stage(1) == 0.25 && selected[0].strength_for_stage(2) == 0.75 &&
            selected[1].strength_for_stage(1) == 0.5 && selected[1].strength_for_stage(2) == -2,
        "stage values replace the common strength without multiplication");
    for (const std::string_view path :
         {"a.safetensors:latest", "folder:0.5/a.safetensors", "a.safetensors:0.5:latest",
          "adapter:0.5", "a.safetensors:+0.5", "a.safetensors:1_0"}) {
        const std::string_view literal[] = {"--adapter", path};
        const auto read = selections(records(literal));
        KINOMTL_EXPECT(read[0].path == path && read[0].strength_for_stage(1) == 1,
                       "a suffix outside the native number grammar stays a literal filename");
    }
    const std::string_view exponent[] = {"--adapter", "a.safetensors:-2e1: .5 "};
    const auto read = selections(records(exponent));
    KINOMTL_EXPECT(read[0].strength_for_stage(1) == -20 && read[0].strength_for_stage(2) == 0.5,
                   "signed exponent and trimmed decimal suffixes select each stage");
}

void invalid_records() {
    for (const std::string_view value : {"a.safetensors:nan", "a.safetensors:inf",
                                         "a.safetensors:1e999", "a.safetensors:0:1e999"}) {
        KINOMTL_EXPECT(refusal({"--adapter", value}).contains("finite representable number"),
                       "invalid numeric strength fails before any file is opened");
    }
    KINOMTL_EXPECT(refusal({"--adapter", "a.safetensors:1:2:3"}).contains("two stage strengths"),
                   "a third numeric suffix is not a path or an ignored stage");
    for (const std::string_view flag :
         {"--adapter-strength", "--adapter-stage1-strength", "--adapter-stage2-strength"}) {
        KINOMTL_EXPECT(refusal({flag, "0.5"}).contains("none is given"),
                       "a member requires a preceding adapter entry");
    }
    KINOMTL_EXPECT(refusal({"--adapter-exclude", "audio"}).contains("none is given"),
                   "an orphan exclusion cannot become a global filter");
    for (const auto& args : std::vector<std::vector<std::string_view>>{
             {"--adapter", "a.safetensors:0.5", "--adapter-strength", "1"},
             {"--adapter", "a.safetensors:0:1", "--adapter-stage2-strength", "0.5"},
             {"--adapter", "a", "--adapter-exclude", "audio", "--adapter-exclude", "video"}}) {
        KINOMTL_EXPECT(refusal(args).contains("twice for the latest --adapter"),
                       "a member cannot silently override an earlier spelling on the same entry");
    }
    KINOMTL_EXPECT(
        refusal({"--adapter", "a", "--adapter-exclude", "audio,,ff"}).contains("empty items") &&
            refusal({"--adapter", "a", "--adapter-exclude", "unknown"})
                .contains("unknown target category"),
        "malformed or misspelled exclusions fail instead of changing their meaning");
    bool refused = false;
    try {
        ltx2::adapter_profile_for_stage({}, 3);
    } catch (const Error&) {
        refused = true;
    }
    KINOMTL_EXPECT(refused, "an invalid stage fails even for an empty profile");
    const std::string_view active[] = {"--adapter", "a.safetensors:0.25:0.5", "--adapter",
                                       "a.safetensors:-1:0", "--no-check-adapter-weights"};
    const auto options = config::ltx2::bind_options(cli::compose_generate(active));
    KINOMTL_EXPECT(options.adapters.size() == 2 && !options.check_adapter_weights &&
                       options.adapters[0].strength_for_stage(2) == 0.5 &&
                       options.adapters[1].strength_for_stage(1) == -1,
                   "composed CLI options pass independent selections and checking to the runtime");
}

void restart_profiles() {
    const auto value = [](const std::string& suffix) {
        return text::from_toml(text::parse_toml("adapters = " + suffix));
    };
    const auto parent = value(R"([{path="a", strength=0.5}, {path="a", stage1_strength=0,
        stage2_strength=1}])");
    const auto current = value(R"([{path="a", stage1_strength=0.5, stage2_strength=2},
        {path="b", stage1_strength=0, stage2_strength=-1}])");
    const auto& model = config::model_named("ltx2");
    config::ltx2::refuse_restart_changes(model, current, parent, "stage-2");
    const auto locked = [&](const text::Value& changed, const std::string& stage) {
        try {
            config::ltx2::refuse_restart_changes(model, changed, parent, stage);
        } catch (const Error& error) {
            return std::string(error.what()).contains("adapters belongs to an earlier stage");
        }
        return false;
    };
    KINOMTL_EXPECT(locked(current, "decode"), "decode retains both completed adapter profiles");
    KINOMTL_EXPECT(locked(value(R"([{path="a", strength=0.25}])"), "stage-2"),
                   "stage 2 cannot change stage 1's effective strength");
    KINOMTL_EXPECT(
        locked(value(R"([{path="a", strength=0.25}, {path="a", strength=0.25}])"), "stage-2"),
        "a repeated path remains two entries even when its strengths add to the same sum");
}

// --adapter-include sets an entry's include terms as --adapter-exclude sets its exclude terms: once
// per entry, through TOML unchanged, refused when a term is; a restart locks stage 1's terms in one
// spelling each, so another spelling of the same term is no change.
void target_term_records() {
    const std::string_view arguments[] = {"--adapter",         "a.safetensors",
                                          "--adapter-include", "attn1.gate@0-7, ff",
                                          "--adapter-exclude", "to_v@40-47"};
    const text::Value parsed = records(arguments);
    const auto selected = selections(parsed);
    KINOMTL_EXPECT(selected.size() == 1 &&
                       selected[0].include == (std::vector<std::string>{"attn1.gate@0-7", "ff"}) &&
                       selected[0].exclude == std::vector<std::string>{"to_v@40-47"},
                   "the include and exclude terms reach the entry as given");
    KINOMTL_EXPECT(ltx2::adapter_profile_for_stage(selected, 1)[0].include == selected[0].include,
                   "the stage profile carries the include terms");
    text::Value root;
    root.set("adapters", parsed);
    KINOMTL_EXPECT(text::from_toml(text::parse_toml(text::dump_config(root))) == root,
                   "TOML preserves the include terms");
    KINOMTL_EXPECT(
        refusal({"--adapter", "a", "--adapter-include", "attn1@48"}).contains("outside 0 to 47") &&
            refusal({"--adapter", "a", "--adapter-include", "attn1,,ff"}).contains("empty items") &&
            refusal({"--adapter", "a", "--adapter-include", "attn1", "--adapter-include", "ff"})
                .contains("twice for the latest --adapter") &&
            refusal({"--adapter-include", "attn1"}).contains("none is given"),
        "include terms are refused as exclude terms are");
    const std::string thrown = test::thrown([] {
        config::ltx2::adapter_selection(
            text::from_toml(text::parse_toml("path = \"a\"\ninclude = [\"attn1..gate\"]")));
    });
    KINOMTL_EXPECT(thrown.contains("empty category name"),
                   "a configuration file's term is checked");

    const auto value = [](const std::string& suffix) {
        return text::from_toml(text::parse_toml("adapters = " + suffix));
    };
    const auto parent = value(R"([{path="a", exclude=["gate.attn1@4-7+0-3"], include=["@0-23"]}])");
    const auto& model = config::model_named("ltx2");
    config::ltx2::refuse_restart_changes(
        model, value(R"([{path="a", exclude=["attn1.gate@0-7"], include=["@0-23"]}])"), parent,
        "stage-2");
    const auto locked = [&](const std::string& adapters) {
        try {
            config::ltx2::refuse_restart_changes(model, value(adapters), parent, "stage-2");
        } catch (const Error& error) {
            return std::string(error.what()).contains("adapters belongs to an earlier stage");
        }
        return false;
    };
    KINOMTL_EXPECT(locked(R"([{path="a", exclude=["attn1.gate@0-7"], include=["@0-22"]}])") &&
                       locked(R"([{path="a", exclude=["attn1.gate@0-7"]}])"),
                   "stage 2 cannot change or drop stage 1's include terms");
}

// --adapter-sigma-window sets the latest entry's window and --adapter-stage1-sigma-window and
// --adapter-stage2-sigma-window a stage's own, which replaces it there: once per entry, through
// TOML unchanged, refused when a band is. A restart locks the window stage 1 uses by its bands'
// values, whichever member gives it and whichever order a band's ends come in, a run log's low to
// high among them, and an entry off in stage 1 not at all.
void sigma_window_records() {
    const std::string_view arguments[] = {"--adapter", "sol.safetensors:1:1",
                                          "--adapter-sigma-window", " 0.909375:0 "};
    const text::Value parsed = records(arguments);
    const auto selected = selections(parsed);
    KINOMTL_EXPECT(
        selected.size() == 1 && selected[0].sigma_window.size() == 1 &&
            selected[0].sigma_window[0] == (ltx2::SigmaBand{0.0, 0.909375, std::nullopt}),
        "the window reaches the entry as its bands");
    text::Value root;
    root.set("adapters", parsed);
    KINOMTL_EXPECT(text::from_toml(text::parse_toml(text::dump_config(root))) == root,
                   "TOML preserves the window");
    const auto refused = [](std::string_view window, std::string_view saying) {
        return refusal({"--adapter", "a", "--adapter-sigma-window", window}).contains(saying);
    };
    KINOMTL_EXPECT(refused("1.5:0", "levels from 0 to 1") && refused("-0.1", "from 0 to 1") &&
                       refused("0:0.5:0.7", "levels from 0 to 1") &&
                       refused("0.9@x", "finite strength") && refused("0.9@", "finite strength") &&
                       refused("0.9,,0.5", "empty band") && refused(" ", "needs a band") &&
                       refusal({"--adapter", "a", "--adapter-sigma-window", "0.9",
                                "--adapter-sigma-window", "0.5"})
                           .contains("twice for the latest --adapter") &&
                       refusal({"--adapter-sigma-window", "0.9"}).contains("none is given"),
                   "a window is refused where a band is, and is given once per entry");
    KINOMTL_EXPECT(test::thrown([] {
                       config::ltx2::adapter_selection(
                           text::from_toml(text::parse_toml("path = \"a\"\nsigma_window = 0.5")));
                   }).contains("bands of noise levels"),
                   "a configuration file's window is a string of bands");

    const std::string_view staged_arguments[] = {"--adapter",
                                                 "sol.safetensors",
                                                 "--adapter-sigma-window",
                                                 "0.95",
                                                 "--adapter-stage1-sigma-window",
                                                 "0.909375:0",
                                                 "--adapter-stage2-sigma-window",
                                                 "0.5"};
    const text::Value staged = records(staged_arguments);
    const auto chosen = selections(staged);
    KINOMTL_EXPECT(chosen.size() == 1 &&
                       ltx2::sigma_window_text(chosen[0].window_for_stage(1)) == "0.909375:0" &&
                       ltx2::sigma_window_text(chosen[0].window_for_stage(2)) == "1:0.5" &&
                       ltx2::sigma_window_text(chosen[0].sigma_window) == "1:0.95",
                   "each stage's own window replaces the common one there");
    const auto own_only = selections(records(std::vector<std::string_view>{
        "--adapter", "sol.safetensors", "--adapter-stage2-sigma-window", "0.5"}));
    KINOMTL_EXPECT(own_only[0].window_for_stage(1).empty() &&
                       ltx2::sigma_window_text(own_only[0].window_for_stage(2)) == "1:0.5",
                   "a stage without a window of its own or a common one runs at every level");
    root.set("adapters", staged);
    KINOMTL_EXPECT(text::from_toml(text::parse_toml(text::dump_config(root))) == root,
                   "TOML preserves the stage windows");
    KINOMTL_EXPECT(refusal({"--adapter", "a", "--adapter-stage2-sigma-window", "0.9:1.5"})
                           .contains("levels from 0 to 1") &&
                       refusal({"--adapter", "a", "--adapter-stage1-sigma-window", "0.9",
                                "--adapter-stage1-sigma-window", "0.5"})
                           .contains("twice for the latest --adapter"),
                   "a stage's window is refused as the common one is");

    const auto value = [](const std::string& suffix) {
        return text::from_toml(text::parse_toml("adapters = " + suffix));
    };
    const auto& model = config::model_named("ltx2");
    const auto locked = [&](const std::string& adapters, const std::string& parent) {
        try {
            config::ltx2::refuse_restart_changes(model, value(adapters), value(parent), "stage-2");
        } catch (const Error& error) {
            return std::string(error.what()).contains("adapters belongs to an earlier stage");
        }
        return false;
    };
    const std::string parent = R"([{path="a", sigma_window="0.93"}])";
    KINOMTL_EXPECT(!locked(R"([{path="a", sigma_window=" 0.93:1 "}])", parent) &&
                       !locked(R"([{path="a", sigma_window="1:0.93"}])", parent),
                   "another spelling of stage 1's window is no change");
    // A run log of an earlier build, which wrote its windows low to high.
    const std::string old = R"([{path="a", stage1_strength=1, stage2_strength=0,
        stage1_sigma_window="0:0.909375"}])";
    KINOMTL_EXPECT(
        !locked(R"([{path="a", stage1_strength=1, stage2_strength=0,
            stage1_sigma_window="0.909375:0"}])",
                old) &&
            locked(R"([{path="a", stage1_strength=1, stage2_strength=0,
                stage1_sigma_window="0.95:0"}])",
                   old),
        "a window written low to high locks as the same window high to low, another as a "
        "change");
    KINOMTL_EXPECT(
        locked(R"([{path="a", sigma_window="0.9"}])", parent) && locked(R"([{path="a"}])", parent),
        "stage 2 cannot change or drop stage 1's window");
    KINOMTL_EXPECT(!locked("[]", R"([{path="a", stage1_strength=0, sigma_window="0.93@0.5"}])"),
                   "an entry at stage-1 strength 0 is not in stage 1's lock, whatever its bands");
    const std::string common = R"([{path="a", sigma_window="0.909375:0"}])";
    KINOMTL_EXPECT(
        !locked(R"([{path="a", sigma_window="0.909375:0", stage2_sigma_window="0.5"}])", common) &&
            !locked(R"([{path="a", stage1_sigma_window="0.909375:0"}])", common),
        "stage 2 may change its own window, and stage 1's may move to its own member");
    KINOMTL_EXPECT(
        locked(R"([{path="a", sigma_window="0.909375:0", stage1_sigma_window="0.5"}])", common),
        "stage 2 cannot change the window stage 1 used");
}

// A window resolves against the schedule a stage runs: each step takes the first band holding the
// level it starts from, compared at FP32, at the band's strength or else the stage's, and runs
// without the entry where no band holds it. A stage runs its steps in segments of one profile, and
// its own profile carries a windowed entry's strength at each step. A run refuses a window that
// holds no level its steps start from.
void sigma_window_steps() {
    constexpr float kStage1[] = {1.0f, 0.975f, 0.909375f, 0.725f, 0.0f};
    constexpr float kStage2[] = {0.825f, 0.0f};
    const auto entry = [](std::string_view path, std::string_view window, double strength) {
        ltx2::AdapterSelection selection;
        selection.path = path;
        selection.strength = strength;
        if (!window.empty()) {
            selection.sigma_window = ltx2::parse_sigma_window(window, ltx2::BandValue::strength);
        }
        return selection;
    };
    const ltx2::AdapterSelection sol = entry("sol", "0.909375:0", 1.0);
    KINOMTL_EXPECT(sol.step_strengths(1, kStage1) == (std::vector<double>{0, 0, 1, 1}) &&
                       sol.step_strengths(2, kStage2) == (std::vector<double>{1}),
                   "a band edge written as a schedule's level holds that level");
    KINOMTL_EXPECT(entry("t", "0.95@1, 0.95:0.7, 1:0.8@2", 0.5).step_strengths(1, kStage1) ==
                       (std::vector<double>{1, 1, 0.5, 0.5}),
                   "the first band holding a level gives its strength, or the stage's");
    ltx2::AdapterSelection off = entry("o", "0.95@0.7, 0.95:0@0.3", 1.0);
    off.stage2_strength = 0.0;
    KINOMTL_EXPECT(off.step_strengths(1, kStage1) == (std::vector<double>{0.7, 0.7, 0.3, 0.3}) &&
                       off.step_strengths(2, kStage2) == (std::vector<double>{0}) &&
                       ltx2::adapter_profile_for_stage(std::vector{off}, 2, kStage2).empty(),
                   "a stage strength of 0 turns the entry off in that stage, whatever its bands");
    ltx2::AdapterSelection staged = entry("s", "0.95", 1.0);
    staged.stage1_sigma_window = ltx2::parse_sigma_window("0.909375:0", ltx2::BandValue::strength);
    KINOMTL_EXPECT(staged.step_strengths(1, kStage1) == (std::vector<double>{0, 0, 1, 1}) &&
                       staged.step_strengths(2, kStage2) == (std::vector<double>{0}),
                   "stage 1 takes its own window, stage 2 the common one");
    KINOMTL_EXPECT(
        entry("p", "", 0.3).step_strengths(1, kStage1) == (std::vector<double>{0.3, 0.3, 0.3, 0.3}),
        "an entry without a window runs at its stage strength at every step");
    KINOMTL_EXPECT(ltx2::sigma_window_text(ltx2::parse_sigma_window(
                       "0.93, 0.6:0.930@0.40", ltx2::BandValue::strength)) == "1:0.93,0.93:0.6@0.4",
                   "a window has one spelling");

    const std::vector<ltx2::AdapterSelection> both = {entry("p", "", 0.3), sol};
    const auto segments = ltx2::adapter_segments(both, 1, kStage1);
    KINOMTL_EXPECT(segments.size() == 2 && segments[0].first == 0 && segments[0].end == 2 &&
                       segments[0].profile.size() == 1 && segments[1].first == 2 &&
                       segments[1].end == 4 && segments[1].profile.size() == 2 &&
                       segments[1].profile[1].path == "sol" &&
                       segments[1].profile[1].strength == 1.0,
                   "stage 1 runs the plain entry alone, then with SoL from the step at 0.909375");
    const auto profile = ltx2::adapter_profile_for_stage(both, 1, kStage1);
    KINOMTL_EXPECT(profile.size() == 2 && profile[0].step_strengths.empty() &&
                       profile[1].step_strengths == (std::vector<double>{0, 0, 1, 1}),
                   "the stage's profile carries the windowed entry's step strengths");
    const std::vector<ltx2::AdapterSelection> plain = {entry("p", "", 0.3)};
    const auto unwindowed = ltx2::adapter_segments(plain, 1, kStage1);
    KINOMTL_EXPECT(unwindowed.size() == 1 && unwindowed[0].first == 0 && unwindowed[0].end == 4 &&
                       unwindowed[0].profile == ltx2::adapter_profile_for_stage(plain, 1, kStage1),
                   "without windows a stage is one segment with the stage's profile");

    const std::vector<ltx2::AdapterSelection> run = {sol, entry("n", "0.5:0.3", 1.0)};
    KINOMTL_EXPECT(test::thrown([&] {
                       ltx2::check_adapter_sigma_windows(run, kStage1, kStage2);
                   }).contains("adapters[1]'s sigma window 0.5:0.3 holds no level"),
                   "a window holding no level a step of the run starts from is refused");
    KINOMTL_EXPECT(test::thrown([&] {
                       ltx2::check_adapter_sigma_windows(std::vector{entry("h", "0.95", 1.0)}, {},
                                                         kStage2);
                   }).contains("holds no level") &&
                       test::thrown([&] {
                           ltx2::check_adapter_sigma_windows(std::vector{sol}, {}, kStage2);
                       }) == "none",
                   "a stage-2 restart checks stage 2's levels alone");
    ltx2::AdapterSelection stage2_own = entry("w", "", 1.0);
    stage2_own.stage2_sigma_window = ltx2::parse_sigma_window("0.95", ltx2::BandValue::strength);
    ltx2::AdapterSelection first_only = entry("f", "0.5:0.3", 1.0);
    first_only.stage2_strength = 0.0;
    ltx2::AdapterSelection second_only = entry("g", "0.5:0.3", 1.0);
    second_only.stage1_strength = 0.0;
    second_only.stage2_sigma_window =
        ltx2::parse_sigma_window("0.9:0.8", ltx2::BandValue::strength);
    KINOMTL_EXPECT(
        test::thrown([&] {
            ltx2::check_adapter_sigma_windows(std::vector{stage2_own}, kStage1, kStage2);
        }).contains("adapters[0]'s stage-2 sigma window 1:0.95 holds no level") &&
            test::thrown([&] {
                ltx2::check_adapter_sigma_windows(std::vector{first_only}, kStage1, kStage2);
            }).contains("adapters[0]'s sigma window 0.5:0.3 holds no level") &&
            test::thrown([&] {
                ltx2::check_adapter_sigma_windows(std::vector{second_only}, kStage1, kStage2);
            }) == "none",
        "each window is checked in the stages that use it with the entry on");
}

// A band's two ends come in either order, the larger its top, since a schedule's levels only fall:
// 0.725:0 and 0:0.725 are one band, and equal ends hold their one level. Every window prints high
// to low, a band of one level LOW as 1:LOW, each band's @S on it and the bands in the order given,
// whose first that holds a level takes it.
void band_order() {
    const auto bands = [](std::string_view window) {
        return ltx2::parse_sigma_window(window, ltx2::BandValue::strength);
    };
    KINOMTL_EXPECT(bands("0.725:0") == bands("0:0.725") &&
                       bands("0.725:0") == (std::vector<ltx2::SigmaBand>{{0.0, 0.725, {}}}) &&
                       ltx2::sigma_window_text(bands("0:0.725")) == "0.725:0" &&
                       ltx2::sigma_window_text(bands("0.725:0")) == "0.725:0",
                   "a band's ends in either order are one band, printed high to low");
    KINOMTL_EXPECT(
        bands("0.93") == bands("1:0.93") && ltx2::sigma_window_text(bands("0.93")) == "1:0.93",
        "a band of one level runs from it up to 1, printed with both ends");
    KINOMTL_EXPECT(bands("0.5:0.5") == (std::vector<ltx2::SigmaBand>{{0.5, 0.5, {}}}),
                   "equal ends hold their one level");
    const auto taper = bands("0.93@1,0.6:0.93@0.4,0:0.6@0.1");
    KINOMTL_EXPECT(taper == bands("1:0.93@1,0.93:0.6@0.4,0.6:0@0.1") &&
                       ltx2::sigma_window_text(taper) == "1:0.93@1,0.93:0.6@0.4,0.6:0@0.1",
                   "each band keeps its @S and its place, its ends alone in another order");
    constexpr float kStage1[] = {1.0f, 0.975f, 0.909375f, 0.725f, 0.0f};
    KINOMTL_EXPECT(ltx2::step_values(bands("0.95:0.7@2,1:0@1"), 0.5, kStage1) ==
                           (std::vector<double>{1, 1, 2, 2}) &&
                       ltx2::step_values(bands("1:0@1,0.95:0.7@2"), 0.5, kStage1) ==
                           (std::vector<double>{1, 1, 1, 1}) &&
                       ltx2::sigma_window_text(bands("0.7:0.95@2,0:1@1")) == "0.95:0.7@2,1:0@1",
                   "the bands keep their order, the first that holds a level taking it");
}

// --adapter-stage1-steps and --adapter-stage2-steps give the latest entry a strength for each of a
// stage's steps: numbers separated by commas, the console's spelling among them, once per entry,
// through TOML unchanged as stage1_steps and stage2_steps, in a file integers or floats. A stage
// takes a list or a window of its own, not both, while a list replaces the common window there.
void step_list_records() {
    const text::Value parsed = records(
        std::vector<std::string_view>{"--adapter", "a.safetensors:1:1", "--adapter-stage1-steps",
                                      "0.0, 0.0, 1.0, 1.0", "--adapter-stage2-steps", "0.5"});
    const auto chosen = selections(parsed);
    KINOMTL_EXPECT(chosen[0].stage1_steps == (std::vector<double>{0, 0, 1, 1}) &&
                       chosen[0].stage2_steps == (std::vector<double>{0.5}) &&
                       chosen[0].steps_for_stage(1) == chosen[0].stage1_steps &&
                       chosen[0].window_for_stage(1).empty() && chosen[0].by_step(1),
                   "the lists reach the entry, the console's spelling of a list among them");
    text::Value root;
    root.set("adapters", parsed);
    const text::Value restored = text::from_toml(text::parse_toml(text::dump_config(root)));
    KINOMTL_EXPECT(restored == root && selections(*restored.find("adapters"))[0].stage1_steps ==
                                           chosen[0].stage1_steps,
                   "TOML preserves the lists");
    const auto from_file = selections(*text::from_toml(text::parse_toml(R"(adapters = [
        { path = "a.safetensors", stage1_steps = [0, 0, 1, 0.5] }])"))
                                           .find("adapters"));
    KINOMTL_EXPECT(from_file[0].stage1_steps == (std::vector<double>{0, 0, 1, 0.5}),
                   "a configuration file's list takes integers and floats");
    const auto common = selections(records(
        std::vector<std::string_view>{"--adapter", "a.safetensors", "--adapter-sigma-window",
                                      "0.95:0", "--adapter-stage1-steps", "1,0,0,1"}));
    KINOMTL_EXPECT(common[0].window_for_stage(1).empty() &&
                       common[0].steps_for_stage(1) == (std::vector<double>{1, 0, 0, 1}) &&
                       ltx2::sigma_window_text(common[0].window_for_stage(2)) == "0.95:0",
                   "stage 1's list replaces the common window there, which stage 2 keeps");

    KINOMTL_EXPECT(
        refusal({"--adapter", "a", "--adapter-stage1-steps", "0,,1"}).contains("empty items") &&
            refusal({"--adapter", "a", "--adapter-stage1-steps", " "}).contains("empty items") &&
            refusal({"--adapter", "a", "--adapter-stage2-steps", "1,x"})
                .contains("finite representable number, not x") &&
            refusal({"--adapter", "a", "--adapter-stage2-steps", "1,inf"})
                .contains("finite representable number") &&
            refusal(
                {"--adapter", "a", "--adapter-stage1-steps", "1", "--adapter-stage1-steps", "0"})
                .contains("twice for the latest --adapter") &&
            refusal({"--adapter-stage1-steps", "1"}).contains("none is given"),
        "a list is numbers without empty items, given once per entry");
    KINOMTL_EXPECT(
        refusal({"--adapter", "a", "--adapter-stage1-sigma-window", "0.9:0",
                 "--adapter-stage1-steps", "0,0,1,1"}) ==
                "--adapter-stage1-steps and --adapter-stage1-sigma-window both set stage 1's "
                "strength by step for the latest --adapter; a stage takes a list of strengths or "
                "a window of its own, not both" &&
            refusal({"--adapter", "a", "--adapter-stage2-steps", "1",
                     "--adapter-stage2-sigma-window", "0.9:0"})
                .contains("--adapter-stage2-sigma-window and --adapter-stage2-steps both set stage "
                          "2's") &&
            refusal({"--adapter", "a", "--adapter-stage1-sigma-window", "0.9:0",
                     "--adapter-stage2-steps", "1"}) == "none",
        "a list and a window of the stage's own are refused together, in either order");
    const auto file_refusal = [](const char* toml) {
        return test::thrown(
            [&] { selections(*text::from_toml(text::parse_toml(toml)).find("adapters")); });
    };
    KINOMTL_EXPECT(
        file_refusal(
            R"(adapters = [{ path = "a", stage1_steps = [1, 0], stage1_sigma_window = "0.9:0" }])")
                .contains("stage1_steps and stage1_sigma_window both set stage 1's strength by "
                          "step") &&
            file_refusal(R"(adapters = [{ path = "a", stage2_steps = [] }])")
                .contains("a strength for each of the stage's steps") &&
            file_refusal(R"(adapters = [{ path = "a", stage2_steps = ["1"] }])")
                .contains("a strength for each of the stage's steps") &&
            file_refusal(R"(adapters = [{ path = "a", stage2_steps = 1 }])")
                .contains("a strength for each of the stage's steps"),
        "a configuration file's list is refused as the command line's is");
}

// A list gives each step of its stage its own strength, the first the step from the highest level,
// as the console prints them: the strengths themselves, as a band's @S, so a list and the window
// that gives each step the same strength resolve alike, in the stage's profile, its segments and
// each segment's profile. A stage strength of 0 turns the entry off whatever the list says. A run
// refuses a list whose count is not its stage's steps, in a stage it denoises with the entry on.
void step_list_strengths() {
    constexpr float kFour[] = {1.0f, 0.975f, 0.909375f, 0.725f, 0.0f};
    constexpr float kStage2[] = {0.909375f, 0.725f, 0.421875f, 0.0f};
    const auto entry = [](double strength, std::vector<double> listed) {
        ltx2::AdapterSelection selection;
        selection.path = "sol";
        selection.strength = strength;
        selection.stage1_steps = std::move(listed);
        return selection;
    };
    ltx2::AdapterSelection windowed;
    windowed.path = "sol";
    windowed.stage1_sigma_window =
        ltx2::parse_sigma_window("0.909375:0", ltx2::BandValue::strength);
    const ltx2::AdapterSelection listed = entry(1.0, {0, 0, 1, 1});
    KINOMTL_EXPECT(listed.step_strengths(1, kFour) == windowed.step_strengths(1, kFour) &&
                       listed.step_strengths(1, kFour) == (std::vector<double>{0, 0, 1, 1}),
                   "a list and the window that gives each step the same strength resolve alike");
    ltx2::AdapterSelection plain;
    plain.path = "plain";
    plain.strength = 0.3;
    const std::vector<ltx2::AdapterSelection> by_list = {plain, listed};
    const std::vector<ltx2::AdapterSelection> by_window = {plain, windowed};
    KINOMTL_EXPECT(ltx2::adapter_profile_for_stage(by_list, 1, kFour) ==
                           ltx2::adapter_profile_for_stage(by_window, 1, kFour) &&
                       ltx2::adapter_profile_for_stage(by_list, 1, kFour)[1].step_strengths ==
                           (std::vector<double>{0, 0, 1, 1}),
                   "the stage's profile carries the list's strengths as it carries the window's");
    const auto segments = ltx2::adapter_segments(by_list, 1, kFour);
    const auto window_segments = ltx2::adapter_segments(by_window, 1, kFour);
    KINOMTL_EXPECT(segments.size() == 2 && segments.size() == window_segments.size() &&
                       segments[0].first == window_segments[0].first &&
                       segments[0].end == window_segments[0].end &&
                       segments[0].profile == window_segments[0].profile &&
                       segments[1].first == window_segments[1].first &&
                       segments[1].end == window_segments[1].end &&
                       segments[1].profile == window_segments[1].profile,
                   "and binds again on the same steps, with the same entries and strengths");
    KINOMTL_EXPECT(entry(0.5, {0, 0.25, 1, 2}).step_strengths(1, kFour) ==
                       (std::vector<double>{0, 0.25, 1, 2}),
                   "the list's values are the strengths, whatever the stage's strength");
    ltx2::AdapterSelection off = entry(1.0, {1, 1, 1, 1});
    off.stage1_strength = 0.0;
    KINOMTL_EXPECT(off.step_strengths(1, kFour) == std::vector<double>(4, 0.0) &&
                       ltx2::adapter_profile_for_stage(std::vector{off}, 1, kFour).empty(),
                   "a stage strength of 0 turns the entry off, whatever its list says");

    const std::vector<ltx2::AdapterSelection> short_list = {entry(1.0, {0, 1, 1})};
    KINOMTL_EXPECT(
        test::thrown([&] { ltx2::check_adapter_step_lists(short_list, kFour, kStage2); }) ==
                "LTX-2 adapters: adapters[0]'s stage-1 list gives 3 strengths, and "
                "stage 1 runs 4 steps (sigmas 1, 0.975, 0.909375, 0.725, 0): give one "
                "strength a step" &&
            test::thrown([&] {
                short_list[0].step_strengths(1, kFour);
            }).contains("the entry's stage-1 list gives 3 strengths") &&
            test::thrown([&] { ltx2::check_adapter_step_lists(short_list, {}, kStage2); }) ==
                "none",
        "a list of another count is refused in a stage the run denoises");
    ltx2::AdapterSelection both = entry(1.0, {0, 0, 1, 1});
    both.stage1_sigma_window = windowed.stage1_sigma_window;
    KINOMTL_EXPECT(test::thrown([&] {
                       ltx2::check_adapter_step_lists(std::vector{both}, kFour, {});
                   }).contains("gives stage 1 a list of strengths and a sigma window of its own"),
                   "a list beside a window of the stage's own is refused");
}

// A restart locks stage 1's list as it locks its window, and a stage-2 restart may change stage
// 2's; an entry off in stage 1 has none to lock there.
void step_list_restarts() {
    const auto value = [](const std::string& adapters) {
        return text::from_toml(text::parse_toml("adapters = " + adapters));
    };
    const auto& model = config::model_named("ltx2");
    const std::string parent = R"([{path="a", stage1_steps=[0, 0, 1, 1], stage2_steps=[1, 1, 1]}])";
    const auto locked = [&](const std::string& adapters, const std::string& stage) {
        try {
            config::ltx2::refuse_restart_changes(model, value(adapters), value(parent), stage);
        } catch (const Error& error) {
            return std::string(error.what()).contains("adapters belongs to an earlier stage");
        }
        return false;
    };
    KINOMTL_EXPECT(
        !locked(R"([{path="a", stage1_steps=[0.0, 0.0, 1.0, 1.0], stage2_steps=[0.5, 1, 1]}])",
                "stage-2") &&
            !locked(R"([{path="a", stage1_steps=[0, 0, 1, 1]}])", "stage-2"),
        "a stage-2 restart keeps stage 1's list, its numbers alike as integers or floats, and "
        "may change or drop stage 2's");
    KINOMTL_EXPECT(
        locked(R"([{path="a", stage1_steps=[0, 1, 1, 1], stage2_steps=[1, 1, 1]}])", "stage-2") &&
            locked(R"([{path="a", stage2_steps=[1, 1, 1]}])", "stage-2") &&
            locked(R"([{path="a", stage1_steps=[0, 0, 1, 1], stage2_steps=[0.5, 1, 1]}])",
                   "decode"),
        "stage 2 cannot change or drop stage 1's list, and a decode restart keeps both");
}

// --adapter-distilled true with no --adapter before it starts an entry of its own, without a path,
// which the following modifiers set; after an --adapter it marks that entry. Only a distilled entry
// may lack a path, and only one entry may be distilled.
void distilled_records() {
    const text::Value alone = records(
        std::vector<std::string_view>{"--adapter-distilled", "true", "--adapter-stage2-strength",
                                      "0.8", "--adapter", "style.safetensors:0.5"});
    const auto chosen = selections(alone);
    KINOMTL_EXPECT(alone.items().size() == 2 && config::ltx2::is_distilled(alone.items()[0]) &&
                       alone.items()[0].find("path") == nullptr && chosen[0].path.empty() &&
                       chosen[0].stage2_strength == 0.8 &&
                       !config::ltx2::is_distilled(alone.items()[1]) &&
                       chosen[1].path == "style.safetensors" && chosen[1].strength == 0.5,
                   "--adapter-distilled true alone starts a path-less entry that modifiers set");
    const text::Value marked = records(std::vector<std::string_view>{
        "--adapter", "lora.safetensors", "--adapter-distilled", "true"});
    KINOMTL_EXPECT(marked.items().size() == 1 && config::ltx2::is_distilled(marked.items()[0]) &&
                       selections(marked)[0].path == "lora.safetensors",
                   "after --adapter, --adapter-distilled marks that entry");
    for (const char* toml : {"adapters = [{strength = 0.5}]", "adapters = [{distilled = false}]"}) {
        bool refused = false;
        try {
            selections(*text::from_toml(text::parse_toml(toml)).find("adapters"));
        } catch (const Error& error) {
            refused = std::string(error.what()).contains("needs a path");
        }
        KINOMTL_EXPECT(refused,
                       std::string(toml) + ": an entry that is not distilled needs a path");
    }
    bool twice = false;
    try {
        config::ltx2::bind_options(cli::compose_generate(
            std::vector<std::string_view>{"--adapter-distilled", "true", "--adapter",
                                          "a.safetensors", "--adapter-distilled", "true"}));
    } catch (const Error& error) {
        twice = std::string(error.what()).contains("only one entry can be");
    }
    KINOMTL_EXPECT(twice, "two distilled entries are refused");
    const auto options = config::ltx2::bind_options(cli::compose_generate(
        std::vector<std::string_view>{"--adapter", "a.safetensors", "--adapter-distilled", "true",
                                      "--adapter-strength", "0.7"}));
    KINOMTL_EXPECT(options.distilled && options.distilled->index == 0 &&
                       options.distilled->strength_given && options.model.distilled &&
                       options.model.distilled_adapter == "a.safetensors",
                   "the bound options name the distilled entry and ask the model files for it");
}

// The distilled entry takes the found file, and the generation's strength in each stage it set no
// strength for, unless it set a common one; another entry with the same file is refused.
void applied_distilled() {
    const test::TemporaryDirectory directory;
    const std::filesystem::path file = directory.path / "lora.safetensors";
    std::ofstream(file).put('x');
    const auto apply = [&](const char* toml, ltx2::ModelGeneration generation) {
        const text::Value adapters = *text::from_toml(text::parse_toml(toml)).find("adapters");
        std::vector<ltx2::AdapterSelection> chosen = selections(adapters);
        config::ltx2::apply_distilled(
            chosen, {0, adapters.items()[0].find("strength") != nullptr},
            ltx2::ModelFiles{.generation = generation, .distilled_adapter = file});
        return chosen;
    };
    auto chosen = apply("adapters = [{distilled = true}]", ltx2::ModelGeneration::ltx23);
    KINOMTL_EXPECT(chosen[0].path == file && chosen[0].strength_for_stage(1) == 0.5 &&
                       chosen[0].strength_for_stage(2) == 0.5,
                   "LTX-2.3's distilled adapter at 0.5 in both stages");
    chosen = apply("adapters = [{distilled = true, stage2_strength = 0.8}]",
                   ltx2::ModelGeneration::ltx25);
    KINOMTL_EXPECT(chosen[0].strength_for_stage(1) == 1.0 && chosen[0].strength_for_stage(2) == 0.8,
                   "LTX-2.5's at 1 in the stage the entry set no strength for");
    chosen = apply("adapters = [{distilled = true, strength = 0.7}]", ltx2::ModelGeneration::ltx23);
    KINOMTL_EXPECT(chosen[0].strength_for_stage(1) == 0.7 && chosen[0].strength_for_stage(2) == 0.7,
                   "a common strength holds in both stages");
    bool refused = false;
    try {
        apply(("adapters = [{distilled = true}, {path = \"" + file.string() + "\"}]").c_str(),
              ltx2::ModelGeneration::ltx25);
    } catch (const Error& error) {
        refused = std::string(error.what()).contains("adapters[1] is the distilled adapter's file");
    }
    KINOMTL_EXPECT(refused, "another entry with the distilled adapter's file is refused");
}

// With no --adapter, the distilled flags edit a configuration file's adapters and keep its others:
// --adapter-distilled false, or --no-adapter-distilled, drops its distilled entry, so the model
// files take the distilled transformer; true sets what it and the modifiers after it give over that
// entry's members, in its place, or adds the entry first. The command line's layer holds the
// result, which the printed configuration gives. An --adapter replaces the file's adapters, as any
// list does. Keeping and dropping the distilled adapter in one command line is refused.
void distilled_edits() {
    const test::TemporaryDirectory directory;
    const std::string file = (directory.path / "c.toml").string();
    // The configuration of `arguments` under a file whose adapters are `adapters`.
    const auto compose = [&](std::string_view adapters, std::vector<std::string_view> arguments) {
        std::ofstream(file, std::ios::binary)
            << "model = \"ltx2\"\nadapters = " << adapters << '\n';
        arguments.insert(arguments.begin(), {"--config", file});
        return cli::compose_generate(arguments);
    };
    const auto composed = [&](std::string_view adapters, std::vector<std::string_view> arguments) {
        return *compose(adapters, std::move(arguments)).effective.find("adapters");
    };
    const auto value = [](std::string_view adapters) {
        return *text::from_toml(text::parse_toml("adapters = " + std::string(adapters)))
                    .find("adapters");
    };
    constexpr std::string_view kBoth =
        R"([{distilled = true, strength = 0.7, exclude = ["audio"]},
            {path = "style.safetensors", strength = 0.5}])";
    constexpr std::string_view kStyle = R"([{path = "style.safetensors", strength = 0.5}])";

    for (const std::vector<std::string_view>& drop :
         {std::vector<std::string_view>{"--no-adapter-distilled"},
          std::vector<std::string_view>{"--adapter-distilled", "false"}}) {
        const config::GenerateConfiguration c = compose(kBoth, drop);
        KINOMTL_EXPECT(*c.effective.find("adapters") == value(kStyle) &&
                           *c.command_line.find("adapters") == value(kStyle) &&
                           config::configuration_text(c).contains(
                               "adapters = [{ path = \"style.safetensors\", strength = 0.5 }]"),
                       std::string(drop.front()) +
                           " drops the file's distilled entry and keeps its other, which the "
                           "command line's layer holds and the printed configuration gives");
    }
    const config::ltx2::GenerateOptions dropped =
        config::ltx2::bind_options(compose(kBoth, {"--no-adapter-distilled"}));
    const config::ltx2::GenerateOptions kept = config::ltx2::bind_options(compose(kBoth, {}));
    KINOMTL_EXPECT(!dropped.distilled && !dropped.model.distilled && dropped.adapters.size() == 1 &&
                       kept.distilled && kept.model.distilled,
                   "with the distilled entry dropped, the model files take no distilled adapter");
    KINOMTL_EXPECT(composed(kStyle, {"--no-adapter-distilled"}) == value(kStyle),
                   "a file without a distilled entry keeps its adapters");
    KINOMTL_EXPECT(
        composed(kBoth, {"--adapter-distilled", "true", "--adapter-stage2-strength", "0.8"}) ==
            value(
                R"([{distilled = true, strength = 0.7, exclude = ["audio"], stage2_strength = 0.8},
                      {path = "style.safetensors", strength = 0.5}])"),
        "--adapter-distilled true sets its modifiers over the file's distilled entry, in its "
        "place");
    KINOMTL_EXPECT(
        composed(kStyle, {"--adapter-distilled", "true"}) ==
            value(R"([{distilled = true}, {path = "style.safetensors", strength = 0.5}])"),
        "--adapter-distilled true adds the distilled entry first and keeps the file's");
    KINOMTL_EXPECT(
        composed(kBoth, {"--no-adapter-distilled", "--adapter", "other.safetensors:0.3"}) ==
            value(R"([{path = "other.safetensors", strength = 0.3}])"),
        "an --adapter replaces the file's adapters");

    const auto refused = [&](std::vector<std::string_view> arguments) {
        return test::thrown([&] { compose(kBoth, std::move(arguments)); });
    };
    KINOMTL_EXPECT(refused({"--no-adapter-distilled", "--adapter-distilled", "true"})
                       .contains("--adapter-distilled true keeps the distilled adapter that "
                                 "--no-adapter-distilled drops"),
                   "dropping, then keeping the distilled adapter is refused");
    KINOMTL_EXPECT(
        refused({"--adapter-distilled", "false", "--adapter", "a.safetensors",
                 "--adapter-distilled", "true"})
            .contains("keeps the distilled adapter that --adapter-distilled false drops"),
        "dropping it, then marking an --adapter distilled is refused");
    KINOMTL_EXPECT(refused({"--adapter-distilled", "true", "--no-adapter-distilled"})
                       .contains("--no-adapter-distilled sets distilled twice"),
                   "keeping, then dropping it is refused");
}

// A restart compares a distilled entry by the strength each stage takes, the generation's where
// the entry set none, so writing that strength out changes nothing; any other change is locked.
void distilled_restart_profiles() {
    const auto value = [](const std::string& adapters) {
        return text::from_toml(
            text::parse_toml("model_generation = \"2.3\"\nadapters = " + adapters));
    };
    const auto& model = config::model_named("ltx2");
    const text::Value parent = value("[{distilled = true}]");
    config::ltx2::refuse_restart_changes(model, value("[{distilled = true, strength = 0.5}]"),
                                         parent, "decode");
    const auto locked = [&](const std::string& adapters) {
        try {
            config::ltx2::refuse_restart_changes(model, value(adapters), parent, "stage-2");
        } catch (const Error& error) {
            return std::string(error.what()).contains("adapters belongs to an earlier stage");
        }
        return false;
    };
    KINOMTL_EXPECT(locked("[{distilled = true, stage1_strength = 1}]"),
                   "a stage-1 strength other than the generation's is a change");
    KINOMTL_EXPECT(locked("[{path = \"lora.safetensors\", strength = 0.5}]"),
                   "an ordinary entry in place of the distilled one is a change");
    KINOMTL_EXPECT(!locked("[{distilled = true, stage2_strength = 0.9}]"),
                   "stage 2's own strength stays open at a stage-2 restart");
}

// --adapter KEYWORD names a known adapter, with strengths as a path takes them; a token with a /
// or a ., or one that is no keyword, is a path, so ./NAME loads a file named like a keyword, and
// a nonnumeric suffix leaves the whole token a literal path. The record takes the adapter's own
// terms and stage strengths for the members it does not give; a stage strength or terms it gives
// replace them. A name beside a path, or marked distilled, is refused, and an unknown name.
void keyword_records() {
    const text::Value read = records(std::vector<std::string_view>{
        "--adapter", "evoworld", "--adapter", "sol25-2gb:0.5", "--adapter", "lv-2step:0.25:0.75",
        "--adapter", "./evoworld", "--adapter", "omninft.safetensors", "--adapter", "sol25:latest",
        "--adapter", "sol25-8gb"});
    const auto& items = read.items();
    KINOMTL_EXPECT(items.size() == 7 && config::ltx2::keyword_of(items[0]) == "evoworld" &&
                       items[0].find("path") == nullptr && items[0].find("strength") == nullptr,
                   "a keyword alone names its adapter, with no path");
    KINOMTL_EXPECT(config::ltx2::keyword_of(items[1]) == "sol25-2gb" &&
                       items[1].find("strength")->as_real() == 0.5 &&
                       config::ltx2::keyword_of(items[2]) == "lv-2step" &&
                       items[2].find("stage1_strength")->as_real() == 0.25 &&
                       items[2].find("stage2_strength")->as_real() == 0.75,
                   "a keyword takes a common strength or two stage strengths as a path does");
    for (std::size_t i : {3, 4, 5, 6}) {
        KINOMTL_EXPECT(config::ltx2::keyword_of(items[i]).empty() && items[i].find("path"),
                       "a path, not a keyword: " + text::shown_value(items[i]));
    }
    KINOMTL_EXPECT(items[3].find("path")->as_string() == "./evoworld" &&
                       items[5].find("path")->as_string() == "sol25:latest" &&
                       items[6].find("path")->as_string() == "sol25-8gb",
                   "./NAME, a nonnumeric suffix and an unknown size stay literal paths");
    KINOMTL_EXPECT(config::ltx2::is_known_keyword("sol25-4gb") &&
                       !config::ltx2::is_known_keyword("lv-2step.safetensors") &&
                       !config::ltx2::is_known_keyword("loras/omninft"),
                   "a keyword has no / and no .");

    const auto chosen = selections(read);
    KINOMTL_EXPECT(
        chosen[2].path.empty() &&
            chosen[2].exclude == (std::vector<std::string>{"audio", "video_to_audio_attn"}) &&
            chosen[2].strength_for_stage(1) == 0.25 && chosen[2].strength_for_stage(2) == 0.75,
        "lv-2step's terms, its given stage strengths replacing its own");
    const auto plain = selections(records(
        std::vector<std::string_view>{"--adapter", "lv-2step:0.5", "--adapter", "lv-1step",
                                      "--adapter", "lv-2step", "--adapter-exclude", "audio_ff"}));
    KINOMTL_EXPECT(plain[0].strength_for_stage(1) == 0.5 && plain[0].strength_for_stage(2) == 0.0 &&
                       plain[1].strength_for_stage(1) == 0.0 &&
                       plain[1].strength_for_stage(2) == 1.0 &&
                       plain[2].exclude == std::vector<std::string>{"audio_ff"},
                   "a common strength reaches the stages its adapter sets none for; given terms "
                   "replace its own");

    text::Value root;
    root.set("adapters", read);
    KINOMTL_EXPECT(text::from_toml(text::parse_toml(text::dump_config(root))) == root,
                   "TOML preserves the names");
    const auto refused = [](const char* toml) {
        return test::thrown(
            [&] { selections(*text::from_toml(text::parse_toml(toml)).find("adapters")); });
    };
    KINOMTL_EXPECT(refused(R"(adapters = [{name = "evoworld", path = "a.safetensors"}])")
                       .contains("a path or a known adapter's name, not both"),
                   "a name beside a path is refused");
    KINOMTL_EXPECT(refused(R"(adapters = [{name = "evoworld", distilled = true}])")
                       .contains("is not the distilled adapter"),
                   "a name marked distilled is refused");
    KINOMTL_EXPECT(refused(R"(adapters = [{name = "evoworl"}])").contains("did you mean evoworld"),
                   "an unknown name is refused, the nearest suggested");
    KINOMTL_EXPECT(refusal({"--adapter", "evoworld", "--adapter-distilled", "true"})
                       .contains("cannot make evoworld, a known adapter, the distilled"),
                   "--adapter-distilled true cannot mark a keyword's entry");
    KINOMTL_EXPECT(refusal({"--adapter", "evoworld", "--adapter-distilled", "false"}) == "none" &&
                       refused(R"(adapters = [{name = "evoworld", distilled = false}])") == "none",
                   "false says it is not the distilled adapter, on the command line as in a file");

    // A restart locks a keyword's entry by its name, its own strengths among its profile.
    const auto value = [](const std::string& adapters) {
        return text::from_toml(text::parse_toml("adapters = " + adapters));
    };
    const auto& model = config::model_named("ltx2");
    const auto locked = [&](const std::string& current, const std::string& parent) {
        try {
            config::ltx2::refuse_restart_changes(model, value(current), value(parent), "stage-2");
        } catch (const Error& error) {
            return std::string(error.what()).contains("adapters belongs to an earlier stage");
        }
        return false;
    };
    KINOMTL_EXPECT(
        !locked(R"([{name = "lv-2step", stage1_strength = 1.0}])", R"([{name = "lv-2step"}])") &&
            locked(R"([{name = "evoworld"}])", R"([{name = "lv-2step"}])") &&
            locked(R"([{name = "sol25-2gb"}])", R"([{name = "sol25"}])"),
        "a keyword's own strength written out is no change; another keyword is");
}

}  // namespace

int main() {
    return test::run("adapter_records", [] {
        ordered_profiles();
        shorthand_and_overrides();
        invalid_records();
        restart_profiles();
        target_term_records();
        sigma_window_records();
        sigma_window_steps();
        band_order();
        step_list_records();
        step_list_strengths();
        step_list_restarts();
        distilled_records();
        applied_distilled();
        distilled_edits();
        distilled_restart_profiles();
        keyword_records();
    });
}
