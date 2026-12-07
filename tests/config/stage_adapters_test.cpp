// Draft and refine recipes, exact adapter selection at the shortcut counts, and adapter timing
// from stage controls and explicit records. Exercise known-file lookup, conflicts, layer
// ownership, effective configuration round-trips, and stage locks on restart.
#include "config/ltx2/stage_adapters.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "cli/generate_arguments.hpp"
#include "config/generate_config.hpp"
#include "config/ltx2/binding.hpp"
#include "config/ltx2/draft.hpp"
#include "config/ltx2/refiner.hpp"
#include "config/ltx2/resolved_config.hpp"
#include "config/ltx2/restart.hpp"
#include "config/ltx2/stage_locks.hpp"
#include "config/model.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/sampling.hpp"
#include "kinomtl/text/toml.hpp"
#include "kinomtl/text/value.hpp"
#include "tests/support/files.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using config::ltx2::GenerateOptions;
using Arguments = std::vector<std::string_view>;
const auto kLtx25 = ltx2::ModelGeneration::ltx25;

// The options a command line gives, its stages resolved for `generation` and the stage adapters
// added, as a run takes them before it finds the files.
GenerateOptions resolve(const config::GenerateConfiguration& configuration,
                        ltx2::ModelGeneration generation) {
    GenerateOptions options = config::ltx2::bind_options(configuration);
    config::ltx2::resolve_stages(options, generation);
    config::ltx2::add_stage_adapters(options, configuration.effective);
    return options;
}

GenerateOptions run_of(Arguments arguments, ltx2::ModelGeneration generation = kLtx25) {
    return resolve(cli::compose_generate(arguments), generation);
}

std::string refusal(std::vector<std::string_view> arguments) {
    return test::thrown([&] { run_of(std::move(arguments)); });
}

text::Value values(const std::string& toml) {
    return text::from_toml(text::parse_toml("model_generation = \"2.5\"\n" + toml));
}

// The origin of `options`' adapter at `index`, or none.
const config::ltx2::AdapterOrigin* origin_at(const GenerateOptions& options, std::size_t index) {
    for (const config::ltx2::AdapterOrigin& origin : options.origins) {
        if (origin.index == index) {
            return &origin;
        }
    }
    return nullptr;
}

// The steps of `stage`'s schedule `sigmas` (the distilled one when empty) an entry runs on.
std::vector<double> step_strengths(const ltx2::AdapterSelection& entry, int stage,
                                   const std::vector<double>& sigmas) {
    std::vector<float> levels(sigmas.begin(), sigmas.end());
    if (levels.empty()) {
        const std::span<const float> distilled = stage == 1
                                                     ? std::span<const float>(ltx2::kStage1Sigmas)
                                                     : std::span<const float>(ltx2::kStage2Sigmas);
        levels.assign(distilled.begin(), distilled.end());
    }
    return entry.step_strengths(stage, levels);
}

const std::vector<std::string> kPicture = {"audio", "video_to_audio_attn"};
constexpr std::string_view kSolFile = "sol-h3-ltx25-distilled-4gb-video-only-fp16.safetensors";
constexpr std::string_view kSol2GbFile = "sol-h3-ltx25-distilled-2gb-video-only-fp16.safetensors";
constexpr std::string_view kLvDraftFile = "ltx25_stage1_distill_2step_rank_64_lora.safetensors";
constexpr std::string_view kLvRefineFile = "ltx25_stage2_distill_1step_rank_128_lora.safetensors";

// These tests use dry fixtures beside the weights path and follow the runner's preparation
// through file lookup and overlap validation. No checkpoint tensors are loaded.
config::GenerateConfiguration with_weights(const std::filesystem::path& at, Arguments arguments) {
    const std::string weights = at.string();
    arguments.insert(arguments.begin(), {"--weights-path", weights, "--model-generation", "2.5"});
    return cli::compose_generate(arguments);
}

GenerateOptions prepared(const config::GenerateConfiguration& configuration) {
    GenerateOptions options = resolve(configuration, kLtx25);
    std::vector<std::string> warnings;
    config::ltx2::check_adapter_steps(options, warnings);
    config::ltx2::resolve_adapter_files(options, nullptr, warnings);
    config::ltx2::refuse_stacked_files(options);
    return options;
}

struct StageEntry {
    std::string name;
    std::filesystem::path file;
    std::vector<double> strengths;
    std::vector<std::string> exclude = {};
    std::vector<std::string> include = {};

    bool operator==(const StageEntry&) const = default;
};

std::vector<StageEntry> selected(const GenerateOptions& options, int stage) {
    std::vector<StageEntry> entries;
    const auto& sigmas = stage == 1 ? options.stage1_sigmas : options.stage2_sigmas;
    for (std::size_t i = 0; i < options.adapters.size(); ++i) {
        const ltx2::AdapterSelection& entry = options.adapters[i];
        if (entry.strength_for_stage(stage) == 0.0) {
            continue;
        }
        const auto* origin = origin_at(options, i);
        entries.push_back({origin ? origin->keyword : "", entry.path,
                           step_strengths(entry, stage, sigmas), entry.exclude, entry.include});
    }
    return entries;
}

void selection_matrix(const std::filesystem::path& at) {
    const StageEntry lv_draft{"lv-2step", at / kLvDraftFile, {1, 1}, kPicture};
    const StageEntry lv_refine{"lv-1step", at / kLvRefineFile, {1}, kPicture};
    const StageEntry named_draft{"sol25", at / kSolFile, {0, 1}};
    const StageEntry direct_draft{"sol25", at / kSolFile, {1, 1}};
    const StageEntry sol_refine{"sol25", at / kSolFile, {1}};
    struct Case {
        std::string_view name;
        Arguments arguments;
        const StageEntry& draft;
        const StageEntry& refine;
        bool draft_record = false;
        bool refine_record = false;
    };
    const Case cases[] = {
        {"bare counts", {}, lv_draft, lv_refine},
        {"named SoL draft", {"--draft", "sol25-adapter"}, named_draft, lv_refine},
        {"named SoL refine", {"--refiner", "sol25-adapter"}, lv_draft, sol_refine},
        {"named SoL in both stages",
         {"--draft", "sol25-adapter", "--refiner", "sol25-adapter"},
         named_draft,
         sol_refine},
        {"direct SoL in both stages",
         {"--draft-adapter", "sol25", "--refiner-adapter", "sol25"},
         direct_draft,
         sol_refine},
        {"draft-only record", {"--adapter", "sol25:1:0"}, direct_draft, lv_refine, true, false},
        {"refine-only record", {"--adapter", "sol25:0:1"}, lv_draft, sol_refine, false, true},
        {"record for both stages",
         {"--adapter", "sol25:1:1"},
         direct_draft,
         sol_refine,
         true,
         true},
    };
    const Arguments counts = {"--draft-steps", "2", "--refiner-steps", "1"};
    const auto run = [&](Arguments extra) {
        extra.insert(extra.begin(), counts.begin(), counts.end());
        return prepared(with_weights(at, extra));
    };
    for (const Case& row : cases) {
        for (const bool timed : {false, true}) {
            Arguments arguments = row.arguments;
            StageEntry draft = row.draft;
            StageEntry refine = row.refine;
            if (timed) {
                arguments.insert(
                    arguments.end(),
                    {row.draft_record ? "--adapter-stage1-steps" : "--draft-adapter-step-strengths",
                     "0,1",
                     row.refine_record ? "--adapter-stage2-steps"
                                       : "--refiner-adapter-step-strengths",
                     "0.8"});
                draft.strengths = {0, 1};
                refine.strengths = {0.8};
            }
            const GenerateOptions options = run(arguments);
            const std::string name =
                std::string(row.name) + (timed ? " with timing" : " at default timing");
            KINOMTL_EXPECT(
                options.adapters.size() == (row.draft_record && row.refine_record ? 1 : 2) &&
                    selected(options, 1) == std::vector{draft} &&
                    selected(options, 2) == std::vector{refine},
                name + ": both stages have exactly the expected adapters, files, and strengths");
            KINOMTL_EXPECT(
                options.stage1_sigmas == (std::vector<double>{1, 0.909375, 0}) &&
                    options.stage2_sigmas == (std::vector<double>{0.909375, 0}) &&
                    (draft.name == "lv-2step" ? options.stage1_recipe_sampler == Sampler::ancestral
                                              : !options.stage1_recipe_sampler) &&
                    options.stage2_recipe_sampler == Sampler::euler &&
                    config::ltx2::refiner_audio(options) == ltx2::RefinerAudio::frozen,
                name + ": the samplers and audio follow the selected stages");
        }
    }

    const GenerateOptions stack = run({"--draft", "sol25-adapter", "--refiner", "sol25-adapter",
                                       "--adapter", "lv-2step:1:0", "--adapter", "lv-1step:0:1"});
    KINOMTL_EXPECT(stack.adapters.size() == 4 &&
                       selected(stack, 1) == (std::vector{named_draft, lv_draft}) &&
                       selected(stack, 2) == (std::vector{sol_refine, lv_refine}) &&
                       stack.stage1_recipe_sampler == Sampler::ancestral,
                   "the explicitly requested SoL and LV stacks have one of each file in order");
    const GenerateOptions explicit_lv =
        run({"--adapter", "lv-2step:1:0", "--adapter", "lv-1step:0:1"});
    KINOMTL_EXPECT(explicit_lv.adapters.size() == 2 &&
                       selected(explicit_lv, 1) == std::vector{lv_draft} &&
                       selected(explicit_lv, 2) == std::vector{lv_refine},
                   "an LV record selects its file once at its shortcut count");

    const GenerateOptions disabled =
        run({"--draft", "sol25-adapter", "--draft-strength", "0", "--draft-adapter-step-strengths",
             "1,1", "--refiner", "sol25-adapter", "--refiner-strength", "0",
             "--refiner-adapter-sigma-window", "1:0@1"});
    KINOMTL_EXPECT(disabled.adapters.size() == 2 && selected(disabled, 1).empty() &&
                       selected(disabled, 2).empty() && !disabled.stage1_recipe_sampler,
                   "zero scalars disable both SoL entries and leave the LV shortcuts suppressed");
    const GenerateOptions zero_steps = run(
        {"--adapter", "sol25:1:1", "--adapter-stage1-steps", "0,0", "--adapter-stage2-steps", "0"});
    KINOMTL_EXPECT(zero_steps.adapters.size() == 1 &&
                       origin_at(zero_steps, 0)->keyword == "sol25" &&
                       step_strengths(zero_steps.adapters[0], 1, zero_steps.stage1_sigmas) ==
                           (std::vector<double>{0, 0}) &&
                       step_strengths(zero_steps.adapters[0], 2, zero_steps.stage2_sigmas) ==
                           std::vector<double>{0} &&
                       !zero_steps.stage1_recipe_sampler,
                   "a nonzero record with all-zero lists suppresses both shortcuts");
    KINOMTL_EXPECT(run_of({"--stage1-sigmas", "1,0.909375,0", "--stage2-sigmas", "0.909375,0"})
                       .adapters.empty(),
                   "custom schedules alone select no LV adapter by length");
}

void equivalent_forms(const std::filesystem::path& at) {
    constexpr std::string_view kDraftWindow = "0.975:0.909375";
    constexpr std::string_view kRefineWindow = "0.909375:0.825,0.725:0.5@0.5";
    const StageEntry draft{"sol25", at / kSolFile, {0, 1, 1, 0}};
    const StageEntry refine{"sol25", at / kSolFile, {1, 0.5, 0}};
    struct Case {
        std::string_view name;
        Arguments arguments;
        std::string_view toml;
    };
    const Case cases[] = {
        {"explicit lists",
         {"--adapter", "sol25:1:1", "--adapter-stage1-steps", "0,1,1,0", "--adapter-stage2-steps",
          "1,0.5,0"},
         "adapters = [{ name = \"sol25\", stage1_strength = 1, stage2_strength = 1, "
         "stage1_steps = [0, 1, 1, 0], stage2_steps = [1, 0.5, 0] }]\n"},
        {"explicit windows",
         {"--adapter", "sol25:1:1", "--adapter-stage1-sigma-window", kDraftWindow,
          "--adapter-stage2-sigma-window", kRefineWindow},
         "adapters = [{ name = \"sol25\", stage1_strength = 1, stage2_strength = 1, "
         "stage1_sigma_window = \"0.975:0.909375\", "
         "stage2_sigma_window = \"0.909375:0.825,0.725:0.5@0.5\" }]\n"},
        {"stage lists",
         {"--draft-adapter", "sol25", "--refiner-adapter", "sol25",
          "--draft-adapter-step-strengths", "0,1,1,0", "--refiner-adapter-step-strengths",
          "1,0.5,0"},
         "draft_adapter = \"sol25\"\nrefiner_adapter = \"sol25\"\n"
         "draft_adapter_step_strengths = [0, 1, 1, 0]\n"
         "refiner_adapter_step_strengths = [1, 0.5, 0]\n"},
        {"stage windows",
         {"--draft-adapter", "sol25", "--refiner-adapter", "sol25", "--draft-adapter-sigma-window",
          kDraftWindow, "--refiner-adapter-sigma-window", kRefineWindow},
         "draft_adapter = \"sol25\"\nrefiner_adapter = \"sol25\"\n"
         "draft_adapter_sigma_window = \"0.975:0.909375\"\n"
         "refiner_adapter_sigma_window = \"0.909375:0.825,0.725:0.5@0.5\"\n"},
    };
    const std::string file = (at / "schedule.toml").string();
    const auto check = [&](const Arguments& arguments, const std::string& name) {
        const GenerateOptions options = prepared(with_weights(at, arguments));
        KINOMTL_EXPECT(
            selected(options, 1) == std::vector{draft} &&
                selected(options, 2) == std::vector{refine},
            name + ": both stages select the 4 GB SoL file with matching terms and strengths");
        KINOMTL_EXPECT(
            options.draft.steps == 4 && options.refiner.steps == 3 &&
                options.refiner.kind == ltx2::RefinerKind::distilled &&
                options.stage1_sigmas == (std::vector<double>{1, 0.975, 0.909375, 0.725, 0}) &&
                options.stage2_sigmas.empty() && !options.stage1_recipe_sampler &&
                !options.stage2_recipe_sampler &&
                config::ltx2::refiner_audio(options) == ltx2::RefinerAudio::refined,
            name + ": the distilled four-step draft and three-step refine settings");
    };
    for (const Case& row : cases) {
        Arguments arguments = row.arguments;
        arguments.insert(arguments.begin(), {"--draft-steps", "4", "--refiner-steps", "3"});
        check(arguments, std::string("CLI ") + std::string(row.name));
        std::ofstream(file) << "model = \"ltx2\"\ndraft_steps = 4\nrefiner_steps = 3\n" << row.toml;
        check({"--config", file}, std::string("TOML ") + std::string(row.name));
    }
    check({"--draft", "sol25-adapter", "--draft-steps", "4", "--draft-adapter-step-strengths",
           "0,1,1,0", "--refiner", "sol25-adapter", "--refiner-steps", "3",
           "--refiner-adapter-step-strengths", "1,0.5,0"},
          "named SoL recipes at four and three steps");
}

void draft_steps() {
    const GenerateOptions plain = run_of({});
    KINOMTL_EXPECT(plain.draft.steps == 8 && !plain.draft.adapter && plain.stage1_sigmas.empty() &&
                       plain.stage2_sigmas.empty() && plain.adapters.empty() &&
                       plain.origins.empty() && plain.refiner.steps == 3 &&
                       !plain.stage1_recipe_sampler && !plain.stage2_recipe_sampler &&
                       plain.stage1_sigma_source == "distilled-literal" &&
                       config::ltx2::refiner_audio(plain) == ltx2::RefinerAudio::refined,
                   "by default the distilled eight steps and three, no adapters, audio refined");
    const GenerateOptions four = run_of({"--draft-steps", "4"});
    KINOMTL_EXPECT(four.stage1_sigmas == (std::vector<double>{1.0, 0.975, 0.909375, 0.725, 0.0}) &&
                       four.adapters.empty() && !four.stage1_recipe_sampler &&
                       four.stage1_sigma_source == "draft-steps",
                   "four steps: their schedule, the generation's sampler, no adapter");
    const GenerateOptions two = run_of({"--draft-steps", "2"});
    KINOMTL_EXPECT(
        two.stage1_sigmas == (std::vector<double>{1.0, 0.909375, 0.0}) &&
            two.adapters.size() == 1 && two.adapters[0].path.empty() &&
            two.adapters[0].exclude == kPicture && two.adapters[0].strength_for_stage(1) == 1.0 &&
            two.adapters[0].strength_for_stage(2) == 0.0 &&
            two.stage1_recipe_sampler == Sampler::ancestral &&
            config::ltx2::stage_sampler(two, 1, ltx2::ModelGeneration::ltx23) == Sampler::ancestral,
        "two steps: lv-2step's schedule, its picture side in stage 1 alone, ancestral "
        "at auto on either generation");
    const config::ltx2::AdapterOrigin* origin = origin_at(two, 0);
    KINOMTL_EXPECT(
        origin != nullptr && origin->keyword == "lv-2step" && origin->source == "draft_steps",
        "its origin: lv-2step from draft_steps");
    const GenerateOptions given =
        run_of({"--draft-steps", "2", "--stage1-sigmas", "1,0.909375,0.725,0", "--stage1-sampler",
                "deterministic"});
    KINOMTL_EXPECT(given.stage1_sigmas == (std::vector<double>{1.0, 0.909375, 0.725, 0.0}) &&
                       given.adapters.size() == 1 &&
                       config::ltx2::stage_sampler(given, 1, kLtx25) == Sampler::euler &&
                       given.stage1_sigma_source == "explicit",
                   "a given schedule and sampler win; the adapter stays");
    KINOMTL_EXPECT(refusal({"--draft-steps", "3"}).contains("takes 8, 4 or 2") &&
                       refusal({"--draft-steps", "auto"}).contains("draft-steps"),
                   "another step count is refused");
}

// The draft's adapter joins the steps from its level down; a level that holds none is refused.
void draft_adapter() {
    const GenerateOptions draft = run_of({"--draft", "sol25-adapter", "--draft-steps", "4"});
    KINOMTL_EXPECT(
        draft.adapters.size() == 1 && draft.adapters[0].path.empty() &&
            draft.adapters[0].strength_for_stage(1) == 1.0 &&
            draft.adapters[0].strength_for_stage(2) == 0.0 &&
            ltx2::sigma_window_text(draft.adapters[0].window_for_stage(1)) == "0.909375:0" &&
            draft.adapters[0].exclude.empty(),
        "sol25 in stage 1 alone, from high's 0.909375 down");
    const config::ltx2::AdapterOrigin* origin = origin_at(draft, 0);
    KINOMTL_EXPECT(origin != nullptr && origin->keyword == "sol25" && origin->source == "draft" &&
                       draft.draft.adapter != nullptr && draft.draft.noise.name == "high",
                   "its origin: sol25 from draft, at auto its largest size");
    // Which steps each level covers, at 8 and 4 steps: high the last 3 and 2, upper and mid the
    // last 2 and 1, low the last 1 and none, 1 every step.
    const auto covered = [](std::string_view steps, std::string_view noise) {
        const GenerateOptions o =
            run_of({"--draft", "sol25-adapter", "--draft-steps", steps, "--draft-noise", noise});
        const std::vector<double> strengths = step_strengths(o.adapters[0], 1, o.stage1_sigmas);
        return std::vector<bool>(strengths.begin(), strengths.end());
    };
    using Steps = std::vector<bool>;
    KINOMTL_EXPECT(covered("8", "high") == (Steps{0, 0, 0, 0, 0, 1, 1, 1}) &&
                       covered("8", "upper") == (Steps{0, 0, 0, 0, 0, 0, 1, 1}) &&
                       covered("8", "mid") == (Steps{0, 0, 0, 0, 0, 0, 1, 1}) &&
                       covered("8", "low") == (Steps{0, 0, 0, 0, 0, 0, 0, 1}) &&
                       covered("8", "1") == (Steps(8, true)),
                   "eight steps: high the last 3, upper and mid the last 2, low the last 1, 1 all");
    KINOMTL_EXPECT(covered("4", "high") == (Steps{0, 0, 1, 1}) &&
                       covered("4", "upper") == (Steps{0, 0, 0, 1}) &&
                       covered("4", "mid") == (Steps{0, 0, 0, 1}) &&
                       covered("4", "1") == (Steps(4, true)) &&
                       covered("4", "0.95") == (Steps{0, 0, 1, 1}),
                   "four steps: high the last 2, upper and mid the last 1, 1 all, a number too");
    KINOMTL_EXPECT(run_of({"--draft", "sol25-adapter", "--draft-noise", "1"})
                       .adapters[0]
                       .window_for_stage(1)
                       .empty(),
                   "at 1 the adapter takes every step, without a window");
    const std::string low =
        refusal({"--draft", "sol25-adapter", "--draft-steps", "4", "--draft-noise", "low"});
    KINOMTL_EXPECT(low.contains("draft_noise 0.5 (low) brings sol25-adapter into no draft step: "
                                "the 4 steps start at 1, 0.975, 0.909375, 0.725; give a level of "
                                "at least 0.725, or 1 for every step"),
                   "low with four steps is refused: " + low);
    KINOMTL_EXPECT(
        refusal({"--draft", "sol25-adapter", "--draft-steps", "2", "--draft-noise", "mid"})
                .contains("into no draft step") &&
            refusal({"--draft", "sol25-adapter", "--stage1-sigmas", "1,0.95,0", "--draft-noise",
                     "high"})
                .contains("the 2 steps start at 1, 0.95"),
        "and mid with two, and high against a given schedule that has no such step");
    const GenerateOptions set =
        run_of({"--draft", "sol25-adapter", "--draft-strength", "0.25", "--draft-adapter", "2gb"});
    KINOMTL_EXPECT(
        set.adapters[0].strength_for_stage(1) == 0.25 && origin_at(set, 0)->keyword == "sol25-2gb",
        "its strength, and a size by its keyword");
    const GenerateOptions path =
        run_of({"--draft", "sol25-adapter", "--draft-adapter", "~/loras/mine.safetensors"});
    KINOMTL_EXPECT(path.adapters[0].path.filename() == "mine.safetensors" &&
                       !path.adapters[0].path.string().starts_with("~") &&
                       origin_at(path, 0)->keyword.empty() && origin_at(path, 0)->source == "draft",
                   "a path as given, ~ expanded");
    KINOMTL_EXPECT(
        refusal({"--draft-strength", "0.5"}).contains("draft_strength needs a stage adapter") &&
            refusal({"--draft-noise", "high"}).contains("draft_noise needs a stage adapter") &&
            refusal({"--draft", "distilled", "--draft-adapter", "4gb"})
                .contains("draft_adapter takes a known adapter keyword such as sol25 on a "
                          "distilled draft"),
        "draft strength and cutoff need a selected adapter, and a size alone names no adapter");
    KINOMTL_EXPECT(
        refusal({"--draft", "sol25"})
                .contains("--draft takes distilled, sol25-adapter or lv-2step, not sol25") &&
            refusal({"--draft", "sol25-adapter", "--draft-noise", "1.5"})
                .contains("draft_noise takes \"high\", \"upper\", \"mid\" or "
                          "\"low\", or a number greater than 0 and at most 1") &&
            refusal({"--draft", "sol25-adapter", "--draft-noise", "0"})
                .contains("draft_noise takes") &&
            refusal({"--draft", "sol25-adapter", "--draft-noise", "loud"})
                .contains("--draft-noise takes high, upper, mid or low, or a number, not loud"),
        "an unknown draft, and a level outside (0, 1], are refused");
}

// --draft lv-2step selects the picture side, from draft_noise's level down, with ancestral
// sampling at auto. It can use the shortcut schedule or a longer draft and accepts a path.
void draft_two_step() {
    const GenerateOptions lv = run_of({"--draft-steps", "4", "--draft", "lv-2step"});
    KINOMTL_EXPECT(
        lv.adapters.size() == 1 && lv.adapters[0].path.empty() &&
            lv.adapters[0].exclude == kPicture && lv.adapters[0].strength_for_stage(1) == 1.0 &&
            lv.adapters[0].strength_for_stage(2) == 0.0 &&
            ltx2::sigma_window_text(lv.adapters[0].window_for_stage(1)) == "0.909375:0" &&
            origin_at(lv, 0)->keyword == "lv-2step" && origin_at(lv, 0)->source == "draft" &&
            lv.draft.adapter != nullptr && lv.stage1_recipe_sampler == Sampler::ancestral &&
            config::ltx2::stage_sampler(lv, 1, ltx2::ModelGeneration::ltx23) == Sampler::ancestral,
        "lv-2step's picture side in stage 1 alone, from high, ancestral at auto");
    KINOMTL_EXPECT(
        step_strengths(lv.adapters[0], 1, lv.stage1_sigmas) == (std::vector<double>{0, 0, 1, 1}) &&
            step_strengths(run_of({"--draft", "lv-2step"}).adapters[0], 1, {}) ==
                (std::vector<double>{0, 0, 0, 0, 0, 1, 1, 1}) &&
            run_of({"--draft", "lv-2step", "--draft-strength", "0.5"})
                    .adapters[0]
                    .strength_for_stage(1) == 0.5,
        "the four-step draft's steps from 0.909375 and 0.725, eight's last three, its strength");
    const GenerateOptions short_draft = run_of({"--draft-steps", "2", "--draft", "lv-2step"});
    KINOMTL_EXPECT(short_draft.adapters.size() == 1 &&
                       origin_at(short_draft, 0)->keyword == "lv-2step" &&
                       origin_at(short_draft, 0)->source == "draft" &&
                       short_draft.stage1_sigmas == (std::vector<double>{1, 0.909375, 0}) &&
                       step_strengths(short_draft.adapters[0], 1, short_draft.stage1_sigmas) ==
                           (std::vector<double>{0, 1}),
                   "naming LV at two steps selects it once with the recipe's cutoff");
    KINOMTL_EXPECT(refusal({"--draft", "lv-2step", "--draft-adapter", "4gb"})
                           .contains("draft_adapter 4gb is not a file of draft lv-2step, which "
                                     "comes in one size: give auto or a file's path") &&
                       refusal({"--draft", "sol25-adapter", "--draft-adapter", "3gb"})
                           .contains("whose sizes are 4gb, 2gb or 1gb"),
                   "a size it does not come in is refused");
    const GenerateOptions path =
        run_of({"--draft", "lv-2step", "--draft-adapter", "/x/archived.safetensors"});
    KINOMTL_EXPECT(path.adapters[0].path == "/x/archived.safetensors" &&
                       path.adapters[0].exclude == kPicture && origin_at(path, 0)->keyword.empty(),
                   "a path, its picture side alone as the keyword's");
    const GenerateOptions audio = run_of({"--no-generate-video", "--draft-steps", "2"});
    KINOMTL_EXPECT(!audio.stage1_recipe_sampler &&
                       !config::ltx2::stage_sampler(audio, 1, ltx2::ModelGeneration::ltx23),
                   "text to audio, which loads no lv-2step, keeps the generation's sampler");
}

// The refine: lv-1step for the distilled stage 2 in one step; the SoL adapter for sol25-adapter;
// each one deterministic step from its noise level, the audio frozen at auto.
void refine() {
    const GenerateOptions one = run_of({"--refiner-steps", "1"});
    KINOMTL_EXPECT(one.adapters.size() == 1 && one.adapters[0].exclude == kPicture &&
                       one.adapters[0].strength_for_stage(1) == 0.0 &&
                       one.adapters[0].strength_for_stage(2) == 1.0 &&
                       origin_at(one, 0)->keyword == "lv-1step" &&
                       origin_at(one, 0)->source == "refiner_steps" &&
                       one.stage2_sigmas == (std::vector<double>{0.909375, 0.0}) &&
                       one.stage2_recipe_sampler == Sampler::euler &&
                       config::ltx2::refiner_audio(one) == ltx2::RefinerAudio::frozen &&
                       one.stage2_sigma_source == "refiner-noise",
                   "one distilled step: lv-1step's picture side in stage 2 alone, from high, "
                   "deterministic, the audio frozen");
    KINOMTL_EXPECT(run_of({"--refiner-steps", "1", "--refiner-noise", "mid"}).stage2_sigmas ==
                       (std::vector<double>{0.725, 0.0}),
                   "from another level");
    const GenerateOptions sol = run_of({"--refiner", "sol25-adapter"});
    KINOMTL_EXPECT(
        sol.adapters.size() == 1 && sol.adapters[0].strength_for_stage(1) == 0.0 &&
            sol.adapters[0].strength_for_stage(2) == 1.0 && sol.adapters[0].exclude.empty() &&
            origin_at(sol, 0)->keyword == "sol25" && origin_at(sol, 0)->source == "refiner" &&
            sol.refiner.kind == ltx2::RefinerKind::distilled && sol.refiner.adapter != nullptr &&
            sol.refiner.steps == 1 && sol.stage2_sigmas == (std::vector<double>{0.909375, 0.0}) &&
            sol.refiner.noise->name == "high" && sol.stage2_recipe_sampler == Sampler::euler &&
            config::ltx2::refiner_audio(sol) == ltx2::RefinerAudio::frozen &&
            !config::ltx2::refiner_runs(sol),
        "sol25-adapter: the SoL adapter in stage 2 alone on the run's own transformer, "
        "one deterministic step from high, its card's Recipe 1, the audio frozen, no refiner "
        "looked up");
    const GenerateOptions set = run_of({"--refiner", "sol25-adapter", "--refiner-noise", "upper",
                                        "--refiner-strength", "0.5", "--refiner-adapter", "1gb"});
    KINOMTL_EXPECT(set.stage2_sigmas == (std::vector<double>{0.825, 0.0}) &&
                       set.adapters[0].strength_for_stage(2) == 0.5 &&
                       origin_at(set, 0)->keyword == "sol25-1gb",
                   "its level, strength and size");
    KINOMTL_EXPECT(
        run_of({"--refiner", "sol23"}).adapters.empty() &&
            run_of({"--refiner", "sol23"}).stage2_sigmas == (std::vector<double>{0.725, 0.0}) &&
            run_of({"--refiner", "sol25", "--refiner-steps", "1"}).stage2_sigmas ==
                (std::vector<double>{0.725, 0.0}),
        "the SoL refiners: mid at auto, refiner_steps 1 their own");
    for (const char* refiner : {"sol23", "sol25"}) {
        KINOMTL_EXPECT(
            refusal({"--refiner", refiner, "--refiner-steps", "3"}).contains("refines in one step"),
            std::string(refiner) + " refuses three steps");
    }
    KINOMTL_EXPECT(
        refusal({"--refiner-strength", "0.5"}).contains("refiner_strength needs a stage adapter") &&
            refusal({"--refiner", "sol23", "--refiner-adapter", "4gb"})
                .contains("refiner_adapter cannot be used with the full refiner sol23"),
        "refiner strength needs a stage adapter and a full refiner refuses a file selector");
    const GenerateOptions lv_half = run_of({"--refiner-steps", "1", "--refiner-strength", "0.5"});
    KINOMTL_EXPECT(lv_half.adapters.size() == 1 && origin_at(lv_half, 0)->keyword == "lv-1step" &&
                       lv_half.adapters[0].strength_for_stage(2) == 0.5,
                   "a scalar strength applies to the bare one-step shortcut");
    KINOMTL_EXPECT(
        refusal({"--refiner-steps", "2"}).contains("takes \"auto\", 3 or 1") &&
            refusal({"--refiner-steps", "1", "--refiner-noise", "high", "--stage2-sigmas", "0.5,0"})
                .contains("refiner_noise and stage2_sigmas both set") &&
            refusal({"--refiner", "sol25-adapter", "--stages", "1"}).contains("runs no stage 2"),
        "two steps, a level beside a given schedule, and one stage are refused");
    const GenerateOptions three = run_of({"--refiner-noise", "high"});
    KINOMTL_EXPECT(three.stage2_sigmas.empty() && !three.refiner.noise && three.refiner.steps == 3,
                   "the distilled three steps keep a level without effect");
    const GenerateOptions given = run_of({"--refiner-steps", "1", "--stage2-sigmas", "0.5,0"});
    KINOMTL_EXPECT(given.stage2_sigmas == (std::vector<double>{0.5, 0.0}) &&
                       given.adapters.size() == 1 && given.stage2_sigma_source == "explicit",
                   "a given schedule wins; lv-1step stays");
}

// Whether two entries are one: file, terms, strengths and windows.
bool same_entry(const ltx2::AdapterSelection& a, const ltx2::AdapterSelection& b) {
    return a.path == b.path && a.strength == b.strength && a.exclude == b.exclude &&
           a.include == b.include && a.stage1_strength == b.stage1_strength &&
           a.stage2_strength == b.stage2_strength &&
           a.window_for_stage(1) == b.window_for_stage(1) &&
           a.window_for_stage(2) == b.window_for_stage(2);
}

// --refiner lv-1step: the distilled stage 2 in one step that refiner_steps 1 runs, with lv-1step's
// own file and strength. At strength 1 on its auto file it resolves as refiner_steps 1 does, its
// one entry, schedule, sampler, audio and sigma source alike, beside refiner_steps 1 too; another
// strength, or a path with lv-1step's picture-only terms, change its entry alone, and a size,
// which it does not come in, is refused. Where refiner_steps 1 is taken, refused or warned of, so
// is lv-1step: one stage and LTX-2.5's one-stage HDR conversion leave it unused, LTX-2.3's
// conversion warns, text to audio refuses it, and the audio refined warns as for one distilled
// step.
void refiner_one_step() {
    const GenerateOptions steps = run_of({"--refiner-steps", "1"});
    const auto same_refine = [&](const GenerateOptions& o) {
        return o.adapters.size() == 1 && same_entry(o.adapters[0], steps.adapters[0]) &&
               origin_at(o, 0)->keyword == "lv-1step" && o.stage2_sigmas == steps.stage2_sigmas &&
               o.stage2_recipe_sampler == steps.stage2_recipe_sampler &&
               config::ltx2::refiner_audio(o) == config::ltx2::refiner_audio(steps) &&
               o.stage2_sigma_source == steps.stage2_sigma_source &&
               o.refiner.kind == steps.refiner.kind && o.refiner.steps == 1 &&
               o.refiner.noise->level == steps.refiner.noise->level &&
               o.refiner.noise->name == steps.refiner.noise->name;
    };
    const GenerateOptions named = run_of({"--refiner", "lv-1step"});
    const GenerateOptions both = run_of({"--refiner", "lv-1step", "--refiner-steps", "1"});
    KINOMTL_EXPECT(same_refine(named) && same_refine(both) && named.refiner.adapter != nullptr &&
                       origin_at(named, 0)->source == "refiner" &&
                       origin_at(steps, 0)->source == "refiner_steps" &&
                       named.stage2_sigmas == (std::vector<double>{0.909375, 0.0}) &&
                       named.stage2_recipe_sampler == Sampler::euler &&
                       config::ltx2::refiner_audio(named) == ltx2::RefinerAudio::frozen,
                   "refiner lv-1step, alone or beside refiner_steps 1, is refiner_steps 1's one "
                   "entry, one deterministic step from high, the audio frozen");
    const GenerateOptions stronger = run_of({"--refiner", "lv-1step", "--refiner-strength", "0.8"});
    const GenerateOptions written =
        run_of({"--adapter", "lv-1step:0:0.8", "--stage2-sigmas", "0.909375,0", "--stage2-sampler",
                "deterministic", "--refiner-audio", "frozen"});
    KINOMTL_EXPECT(
        stronger.adapters.size() == 1 && stronger.adapters[0].strength_for_stage(1) == 0.0 &&
            stronger.adapters[0].strength_for_stage(2) == 0.8 &&
            stronger.adapters[0].exclude == kPicture &&
            stronger.adapters[0].exclude == written.adapters[0].exclude &&
            stronger.adapters[0].strength_for_stage(2) ==
                written.adapters[0].strength_for_stage(2) &&
            stronger.stage2_sigmas == written.stage2_sigmas &&
            config::ltx2::stage_sampler(stronger, 2, kLtx25) ==
                config::ltx2::stage_sampler(written, 2, kLtx25) &&
            config::ltx2::refiner_audio(stronger) == config::ltx2::refiner_audio(written),
        "at 0.8, the entry and schedule its written-out form gives");
    const GenerateOptions path =
        run_of({"--refiner", "lv-1step", "--refiner-adapter", "/x/archived.safetensors"});
    KINOMTL_EXPECT(
        path.adapters.size() == 1 && path.adapters[0].path == "/x/archived.safetensors" &&
            path.adapters[0].exclude == kPicture && path.adapters[0].strength_for_stage(1) == 0.0 &&
            origin_at(path, 0)->keyword.empty() && origin_at(path, 0)->source == "refiner",
        "a path, its picture side alone as lv-1step's");
    KINOMTL_EXPECT(refusal({"--refiner", "lv-1step", "--refiner-adapter", "4gb"})
                       .contains("refiner_adapter 4gb is not a file of refiner lv-1step, which "
                                 "comes in one size: give auto or a file's path"),
                   "a size it does not come in is refused");
    const std::string three_steps = refusal({"--refiner", "lv-1step", "--refiner-steps", "3"});
    KINOMTL_EXPECT(three_steps.contains("refiner_steps 3") &&
                       three_steps.contains("refiner lv-1step refines in one step"),
                   "the named LV refiner requires one step");
    // Where refiner_steps 1 is taken, refused or warned of.
    const std::vector<std::string_view> conversion = {"--hdr", "ACESCCT", "--hdr-reference",
                                                      "sdr.mp4"};
    const auto with = [](std::vector<std::string_view> arguments,
                         std::vector<std::string_view> refine) {
        arguments.insert(arguments.end(), refine.begin(), refine.end());
        return arguments;
    };
    for (const auto& [refine, audio_refusal] :
         {std::pair{std::vector<std::string_view>{"--refiner-steps", "1"},
                    "refiner_steps 1 refines stage 2 in one step, and a text-to-audio run"},
          std::pair{std::vector<std::string_view>{"--refiner", "lv-1step"},
                    "refiner lv-1step adds its adapter to stage 2, and a text-to-audio run"}}) {
        const std::string spelled(refine.front());
        KINOMTL_EXPECT(run_of(with({"--stages", "1"}, refine)).adapters.empty() &&
                           run_of(with(conversion, refine)).adapters.empty(),
                       spelled + ": one stage and LTX-2.5's one-stage conversion leave it unused");
        const GenerateOptions ltx23 =
            run_of(with(conversion, refine), ltx2::ModelGeneration::ltx23);
        KINOMTL_EXPECT(ltx23.adapters.size() == 1 &&
                           config::ltx2::hdr_stage_adapters_warning(ltx23).value_or("").contains(
                               "(lv-1step), which no HDR conversion has been tested with"),
                       spelled + ": LTX-2.3's two-stage conversion takes it, with a warning");
        KINOMTL_EXPECT(refusal(with({"--no-generate-video"}, refine)).contains(audio_refusal),
                       spelled + ": text to audio refuses it");
        KINOMTL_EXPECT(config::ltx2::refiner_audio_warning(
                           run_of(with({"--refiner-audio", "refined"}, refine)))
                               .value_or("") ==
                           "Stage 2 refines the audio with the video in its one step "
                           "(--refiner-audio refined), where lv-1step, which leaves the audio "
                           "alone, keeps stage 1's",
                       spelled + ": the audio refined warns as for one distilled step");
    }
}

// The adapters join right after the distilled entry, else first, in their order, the entries named
// by keyword keeping theirs; only in the stages the run denoises, and none without video.
void places_and_stages() {
    const GenerateOptions all =
        run_of({"--adapter-distilled", "true", "--adapter", "evoworld:0.5", "--draft-steps", "2",
                "--draft", "sol25-adapter", "--draft-noise", "high", "--refiner", "sol25-adapter"});
    std::vector<std::string> placed;
    for (std::size_t i = 0; i < all.adapters.size(); ++i) {
        const config::ltx2::AdapterOrigin* origin = origin_at(all, i);
        placed.push_back(origin == nullptr ? "distilled" : origin->keyword + "/" + origin->source);
    }
    KINOMTL_EXPECT(placed == (std::vector<std::string>{"distilled", "sol25/draft", "sol25/refiner",
                                                       "evoworld/adapters"}) &&
                       all.distilled->index == 0 && all.adapters[3].strength == 0.5,
                   "the named entries follow the distilled entry and precede the explicit record");
    const GenerateOptions draft =
        run_of({"--draft-steps", "2", "--refiner", "sol25-adapter", "--stop-after", "stage-1"});
    KINOMTL_EXPECT(draft.adapters.size() == 1 && origin_at(draft, 0)->source == "draft_steps",
                   "a draft adds no refiner adapter");
    const GenerateOptions single =
        run_of({"--draft-steps", "2", "--refiner-steps", "1", "--stages", "1"});
    KINOMTL_EXPECT(single.adapters.size() == 1 && origin_at(single, 0)->keyword == "lv-2step",
                   "one stage adds no refiner adapter");
    const config::GenerateConfiguration configuration = cli::compose_generate(
        std::vector<std::string_view>{"--draft-steps", "2", "--refiner", "sol25-adapter"});
    GenerateOptions restart = config::ltx2::bind_options(configuration);
    restart.restart = config::ltx2::RestartPlan{.stage = "stage-2"};
    config::ltx2::resolve_stages(restart, kLtx25);
    config::ltx2::add_stage_adapters(restart, configuration.effective);
    KINOMTL_EXPECT(restart.adapters.size() == 1 && origin_at(restart, 0)->source == "refiner",
                   "a stage-2 restart adds no draft adapter");
    restart = config::ltx2::bind_options(configuration);
    restart.restart = config::ltx2::RestartPlan{.stage = "decode"};
    config::ltx2::resolve_stages(restart, kLtx25);
    config::ltx2::add_stage_adapters(restart, configuration.effective);
    KINOMTL_EXPECT(restart.adapters.empty(), "a decode restart adds none");
    const GenerateOptions audio = run_of({"--no-generate-video", "--draft-steps", "2"});
    KINOMTL_EXPECT(
        audio.adapters.empty() && audio.stage1_sigmas == (std::vector<double>{1.0, 0.909375, 0.0}),
        "text to audio takes the schedule, not the video adapter");
    KINOMTL_EXPECT(
        refusal({"--no-generate-video", "--draft", "sol25-adapter"})
                .contains("draft sol25-adapter adds a video adapter") &&
            refusal({"--no-generate-video", "--refiner-steps", "1"}).contains("refiner_steps 1") &&
            refusal({"--no-generate-video", "--refiner", "sol25-adapter"})
                .contains("refiner sol25-adapter adds its adapter to stage 2"),
        "text to audio refuses the draft's adapter and a refine");
}

// Each entry by its place in the configuration's adapters, as --set names it, or by the option
// that added it; the HDR conversion's IC-LoRA after them all.
void labels() {
    const GenerateOptions plain = run_of(
        {"--adapter", "a.safetensors:0:1", "--adapter", "b.safetensors:0:1", "--draft-steps", "2"});
    KINOMTL_EXPECT(config::ltx2::entry_label(plain, 0) == "draft_steps 2" &&
                       config::ltx2::entry_label(plain, 1) == "adapters[0]" &&
                       config::ltx2::entry_label(plain, 2) == "adapters[1]" &&
                       config::ltx2::entry_text(plain, 0) == "draft_steps 2 (lv-2step)",
                   "refine-only paths keep the draft shortcut and retain their record labels");
    GenerateOptions marked = run_of(
        {"--adapter-distilled", "true", "--adapter", "evoworld", "--refiner", "sol25-adapter"});
    KINOMTL_EXPECT(config::ltx2::entry_text(marked, 0) == "adapters[0] (the distilled adapter)" &&
                       config::ltx2::entry_text(marked, 1) == "refiner sol25-adapter (sol25)" &&
                       config::ltx2::entry_text(marked, 2) == "adapters[1] (evoworld)",
                   "after the distilled entry, the keyword's entry still adapters[1]");
    const text::Value sources = config::ltx2::adapter_sources(marked);
    KINOMTL_EXPECT(sources.items().size() == 3 &&
                       sources.items()[0].find("entry")->as_string() == "adapters[0]" &&
                       sources.items()[1].find("entry")->as_string() == "refiner sol25-adapter" &&
                       sources.items()[1].find("order")->as_integer() == 1 &&
                       sources.items()[2].find("entry")->as_string() == "adapters[1]" &&
                       sources.items()[2].find("path")->is(text::Value::Kind::null),
                   "the run log names them so, a file not yet found null");
    marked.adapters.emplace_back();
    marked.found_hdr_adapter = 3;
    KINOMTL_EXPECT(config::ltx2::entry_label(marked, 3) == "the HDR IC-LoRA",
                   "the entry an HDR conversion adds after them all is its IC-LoRA");
}

// A list of strengths has one a step of its stage's schedule as the run takes it, after
// --draft-steps, --refiner-steps and a given schedule: another count is refused before anything
// loads, naming the entry, the stage, its steps and its schedule, in stage 1 and, for a run of two
// stages, a draft's among them, in stage 2; a run of one stage leaves a stage-2 list unused. A
// list where the entry's stage strength is 0 is a warning. The run log's adapter_sources records
// each stage's list.
void step_lists() {
    const auto checked = [](std::vector<std::string_view> arguments) {
        const GenerateOptions options = run_of(std::move(arguments));
        std::vector<std::string> warnings;
        const std::string refused =
            test::thrown([&] { config::ltx2::check_adapter_steps(options, warnings); });
        return std::pair{refused, warnings};
    };
    const auto fits =
        checked({"--draft-steps", "4", "--adapter", "a.safetensors:1:1", "--adapter-stage1-steps",
                 "0,0,1,1", "--adapter-stage2-steps", "1,1,0"});
    KINOMTL_EXPECT(fits.first == "none" && fits.second.empty(),
                   "a list of one strength a step of its stage");
    KINOMTL_EXPECT(
        checked({"--adapter", "a.safetensors", "--adapter-stage1-steps", "0,0,1,1"}).first ==
                "adapters[0]'s stage1_steps gives 4 strengths, and stage 1 runs 8 steps (sigmas 1, "
                "0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0): give one strength "
                "a step" &&
            checked({"--draft-steps", "2", "--adapter", "a.safetensors", "--adapter-stage1-steps",
                     "0,0,1,1"})
                .first.contains("stage1_steps gives 4 strengths, and stage 1 runs 2 steps (sigmas "
                                "1, 0.909375, 0)") &&
            checked({"--stage1-sigmas", "1,0.5,0", "--adapter", "a.safetensors",
                     "--adapter-stage1-steps", "1"})
                .first.contains("and stage 1 runs 2 steps (sigmas 1, 0.5, 0)"),
        "another count is refused with the stage's steps and schedule");
    KINOMTL_EXPECT(
        checked({"--refiner", "sol25-adapter", "--adapter", "a.safetensors",
                 "--adapter-stage2-steps", "1,1,0"})
                .first.contains("stage2_steps gives 3 strengths, and stage 2 runs 1 step "
                                "(sigmas 0.909375, 0)") &&
            checked({"--refiner-steps", "1", "--adapter", "a.safetensors", "--adapter-stage2-steps",
                     "1,1,0", "--stop-after", "stage-1"})
                .first.contains("and stage 2 runs 1 step") &&
            checked({"--stages", "1", "--adapter", "a.safetensors", "--adapter-stage2-steps", "1"})
                    .first == "none",
        "stage 2's list against the refine's steps, a draft's too; one stage leaves it unused");
    const auto off =
        checked({"--draft-steps", "4", "--adapter", "a.safetensors:1:0", "--adapter-stage1-steps",
                 "0,0,1,1", "--adapter-stage2-steps", "1,1"});
    KINOMTL_EXPECT(
        off.first == "none" &&
            off.second ==
                std::vector<std::string>{"adapters[0]'s stage2_steps has no effect: its stage-2 "
                                         "strength is 0, which turns it off in stage 2 whatever "
                                         "the list says"},
        "a list where the entry is off is a warning, whatever its count");
    const text::Value sources =
        config::ltx2::adapter_sources(run_of({"--draft-steps", "4", "--adapter", "evoworld:1:1",
                                              "--adapter-stage1-steps", "0,0,1,0.5"}));
    const auto reals = [](const text::Value& list) {
        std::vector<double> out;
        for (const text::Value& item : list.items()) {
            out.push_back(item.as_real());
        }
        return out;
    };
    KINOMTL_EXPECT(sources.items().size() == 1 &&
                       reals(*sources.items()[0].find("stage1_steps")) ==
                           (std::vector<double>{0, 0, 1, 0.5}) &&
                       sources.items()[0].find("stage2_steps")->is(text::Value::Kind::null) &&
                       sources.items()[0].find("stage1_sigma_window")->is(text::Value::Kind::null),
                   "the run log records the list in place of a window");
}

// Same-file overlap with a stage-owned entry is refused after file lookup. Cross-stage use,
// disjoint windows, and two explicit records with separate target terms remain supported.
void stacked(const std::filesystem::path& at) {
    const auto stacked = [&](Arguments arguments) {
        return test::thrown([&] { prepared(with_weights(at, arguments)); });
    };
    const std::string sol = (at / kSolFile).string();
    const std::string draft = stacked({"--draft", "sol25-adapter", "--adapter", sol + ":1:0"});
    KINOMTL_EXPECT(
        draft.contains("draft sol25-adapter") && draft.contains(sol) &&
            draft.contains("both run on stage 1's step from 0.909375") &&
            stacked({"--draft-adapter", "lv-2step", "--adapter", "lv-2step:1:0"})
                .contains("are one file"),
        "a named draft and its explicit path overlap, as do two names for the LV draft file");
    KINOMTL_EXPECT(stacked({"--refiner", "lv-1step", "--adapter", "lv-1step"})
                       .contains("both run on stage 2's step from 0.909375"),
                   "an explicitly named LV recipe and record overlap in the refine");
    KINOMTL_EXPECT(stacked({"--draft", "sol25-adapter", "--draft-steps", "2", "--adapter",
                            "sol25:1:0", "--adapter-stage1-sigma-window", "1:0.95"}) == "none" &&
                       stacked({"--adapter", "sol25", "--adapter-include", "attn1", "--adapter",
                                "sol25", "--adapter-include", "ff"}) == "none",
                   "disjoint steps and an intentional split by record target terms are accepted");
    const GenerateOptions stages =
        prepared(with_weights(at, {"--draft-adapter", "sol25", "--draft-steps", "2",
                                   "--refiner-steps", "1", "--adapter", sol + ":0:1"}));
    KINOMTL_EXPECT(stages.adapters.size() == 2 &&
                       selected(stages, 1) == (std::vector<StageEntry>{{"sol25", sol, {1, 1}}}) &&
                       selected(stages, 2) == (std::vector<StageEntry>{{"", sol, {1}}}),
                   "a refine-only path suppresses its shortcut and may share the draft's file");
}

void overlapping_explicit_records(const std::filesystem::path& at) {
    const auto refused = [&](Arguments arguments) {
        return test::thrown([&] { prepared(with_weights(at, arguments)); });
    };
    const std::string named =
        refused({"--refiner-steps", "1", "--adapter", "sol25:0:1", "--adapter", "sol25-4gb:0:1"});
    KINOMTL_EXPECT(named.contains("adapters[0] (sol25 4gb) and adapters[1] (sol25-4gb)") &&
                       named.contains("stage 2's step from 0.909375 with the same target filters"),
                   "auto and the explicit size resolve to a duplicate refine entry: " + named);

    const std::filesystem::path alias = at / "sol-alias.safetensors";
    std::filesystem::create_symlink(at / kSolFile, alias);
    const std::string path = (at / kSolFile).string();
    const std::string draft = path + ":1:0";
    const std::string draft_alias = alias.string() + ":1:0";
    const std::string literal = refused(
        {"--adapter", draft, "--adapter-include", "ff,gate.attn1@4-7+0-3", "--adapter-exclude",
         "audio,video_to_audio_attn,audio", "--adapter", draft_alias, "--adapter-include",
         "attn1.gate@0-7,ff,ff", "--adapter-exclude", "video_to_audio_attn,audio"});
    KINOMTL_EXPECT(literal.contains("adapters[0] and adapters[1] are one file, " + path) &&
                       literal.contains("stage 1's step from 1 with the same target filters"),
                   "a symbolic link and equivalent target terms still duplicate: " + literal);

    const std::string refine = path + ":0:1";
    const std::string refine_alias = alias.string() + ":0:1";
    struct Allowed {
        Arguments arguments;
        std::string_view reason;
    };
    const Allowed allowed[] = {
        {{"--adapter", draft, "--adapter-include", "attn1", "--adapter", draft_alias,
          "--adapter-include", "ff"},
         "different include filters"},
        {{"--adapter", draft, "--adapter-exclude", "attn1", "--adapter", draft_alias,
          "--adapter-exclude", "ff"},
         "different exclude filters"},
        {{"--adapter", draft, "--adapter", refine_alias}, "different stages"},
        {{"--draft-steps", "2", "--adapter", draft, "--adapter-stage1-steps", "1,0", "--adapter",
          draft_alias, "--adapter-stage1-sigma-window", "0.909375:0"},
         "different steps in one stage"},
        {{"--refiner-steps", "1", "--adapter", refine, "--adapter-stage2-steps", "0", "--adapter",
          refine_alias},
         "the first entry is off on every refine step"},
        {{"--stages", "1", "--adapter", refine, "--adapter", refine_alias},
         "a stage the run skips"},
        {{"--adapter", "sol25:0:1", "--adapter", "sol25-2gb:0:1"}, "different files"},
    };
    for (const Allowed& example : allowed) {
        const std::string result = refused(example.arguments);
        KINOMTL_EXPECT(result == "none", std::string(example.reason) + " are allowed: " + result);
    }
    KINOMTL_EXPECT(
        refused({"--draft-adapter", "sol25", "--adapter", draft_alias, "--adapter-include", "ff"})
            .contains("both run on stage 1's step"),
        "an explicit record and a stage-selected entry still overlap with different "
        "target filters");
}

void timing_refusals(const std::filesystem::path& at) {
    const auto refused = [&](Arguments arguments) {
        return test::thrown([&] { prepared(with_weights(at, arguments)); });
    };
    const std::string draft_count =
        refused({"--draft-steps", "2", "--draft-adapter-step-strengths", "1"});
    const std::string refine_count =
        refused({"--refiner-adapter", "sol25", "--stage2-sigmas", "0.909375,0.725,0",
                 "--refiner-adapter-step-strengths", "1,1,1"});
    KINOMTL_EXPECT(draft_count.contains("draft_adapter_step_strengths") &&
                       draft_count.contains("runs 2 steps") &&
                       refine_count.contains("refiner_adapter_step_strengths") &&
                       refine_count.contains("runs 2 steps"),
                   "stage lists require one strength per executed step: " + draft_count + " / " +
                       refine_count);

    struct Conflict {
        Arguments arguments;
        std::string_view first;
        std::string_view second;
    };
    const std::string file = (at / "timing-conflict.toml").string();
    std::ofstream(file) << "model = \"ltx2\"\ndraft_steps = 2\ndraft_noise = \"high\"\n"
                           "draft_adapter_sigma_window = \"0.909375:0\"\n";
    const Conflict conflicts[] = {
        {{"--draft-steps", "2", "--draft-noise", "high", "--draft-adapter-step-strengths", "0,1"},
         "draft_noise",
         "draft_adapter_step_strengths"},
        {{"--config", file}, "draft_noise", "draft_adapter_sigma_window"},
        {{"--draft-steps", "2", "--set", "draft_adapter_step_strengths=[0,1]", "--set",
          "draft_adapter_sigma_window=\"0.909375:0\""},
         "draft_adapter_step_strengths",
         "draft_adapter_sigma_window"},
        {{"--refiner-steps", "1", "--refiner-adapter-step-strengths", "0.8",
          "--refiner-adapter-sigma-window", "0.909375:0@0.8"},
         "refiner_adapter_step_strengths",
         "refiner_adapter_sigma_window"},
    };
    for (const Conflict& conflict : conflicts) {
        const std::string error = refused(conflict.arguments);
        KINOMTL_EXPECT(error.contains(conflict.first) && error.contains(conflict.second),
                       "competing timing forms name both options: " + error);
    }
    KINOMTL_EXPECT(refused({"--draft-steps", "4", "--draft-adapter-step-strengths", "0,1,1,0"})
                           .contains("draft_adapter_step_strengths needs a stage adapter") &&
                       refused({"--refiner-steps", "1", "--adapter", "sol25:0:1",
                                "--refiner-adapter-sigma-window", "1:0"})
                           .contains("Set stage2_sigma_window on the explicit adapters record"),
                   "timing needs an owner and points to the record's own field when appropriate");

    for (const auto& [flag, value, key] :
         {std::tuple{"--refiner-adapter", "sol25", "refiner_adapter"},
          std::tuple{"--refiner-strength", "0.8", "refiner_strength"},
          std::tuple{"--refiner-adapter-step-strengths", "0.8", "refiner_adapter_step_strengths"},
          std::tuple{"--refiner-adapter-sigma-window", "0.909375:0@0.8",
                     "refiner_adapter_sigma_window"}}) {
        const std::string error = refused({"--refiner", "sol25", flag, value});
        KINOMTL_EXPECT(error.contains(key) && error.contains("full refiner sol25"),
                       std::string(flag) + " conflicts with the full refiner: " + error);
    }
    const std::string path = (at / "refiner-style.safetensors").string();
    test::touch(path);
    const GenerateOptions full =
        prepared(with_weights(at, {"--draft-steps", "2", "--draft-adapter-step-strengths", "0,1",
                                   "--refiner", "sol25", "--refiner-noise", "high", "--adapter",
                                   path + ":0:1", "--adapter-stage2-steps", "0.8"}));
    KINOMTL_EXPECT(
        full.refiner.kind == ltx2::RefinerKind::sol25 && config::ltx2::refiner_runs(full) &&
            full.stage2_sigmas == (std::vector<double>{0.909375, 0}) &&
            selected(full, 1) ==
                (std::vector<StageEntry>{{"lv-2step", at / kLvDraftFile, {0, 1}, kPicture}}) &&
            selected(full, 2) == (std::vector<StageEntry>{{"", path, {0.8}}}),
        "the full SoL checkpoint admits deliberate refine records and draft timing");
    const GenerateOptions low =
        prepared(with_weights(at, {"--refiner", "sol25-adapter", "--refiner-noise", "low",
                                   "--refiner-adapter-sigma-window", "0.5:0@0.8"}));
    const GenerateOptions three =
        prepared(with_weights(at, {"--refiner-adapter", "sol25", "--refiner-noise", "low"}));
    KINOMTL_EXPECT(
        low.stage2_sigmas == (std::vector<double>{0.5, 0}) &&
            selected(low, 2) == (std::vector<StageEntry>{{"sol25", at / kSolFile, {0.8}}}) &&
            three.stage2_sigmas.empty(),
        "refiner noise independently sets the one-step start and leaves the three-step schedule in "
        "effect");
}

// The files of the entries no stage of the run takes are not looked for, so a restart needs none
// of them; an adapter off its recipe warns once, whatever its entries.
void unused_and_warnings(const std::filesystem::path& base) {
    const std::filesystem::path home = base / "hf";
    std::filesystem::create_directories(home);
    const auto restarted = [&](std::vector<std::string_view> arguments, std::string stage) {
        const config::GenerateConfiguration configuration = cli::compose_generate(arguments);
        GenerateOptions options = config::ltx2::bind_options(configuration);
        options.restart = config::ltx2::RestartPlan{.stage = std::move(stage)};
        options.model.hf_home = home;
        config::ltx2::resolve_stages(options, kLtx25);
        config::ltx2::add_stage_adapters(options, configuration.effective);
        return options;
    };
    std::vector<std::string> warnings;
    GenerateOptions decode = restarted({"--adapter", "evoworld"}, "decode");
    KINOMTL_EXPECT(test::thrown([&] {
                       config::ltx2::resolve_adapter_files(decode, nullptr, warnings);
                   }) == "none" &&
                       decode.origins[0].unused && decode.adapters[0].path.empty(),
                   "a decode restart looks for no keyword's file");
    GenerateOptions first = restarted({"--adapter", "evoworld:1:0"}, "stage-2");
    GenerateOptions both = restarted({"--adapter", "evoworld"}, "stage-2");
    KINOMTL_EXPECT(test::thrown([&] {
                       config::ltx2::resolve_adapter_files(first, nullptr, warnings);
                   }) == "none" &&
                       first.origins[0].unused &&
                       test::thrown([&] {
                           config::ltx2::resolve_adapter_files(both, nullptr, warnings);
                       }).contains("adapters[0] (evoworld): EvoWorld's adapter was not found"),
                   "a stage-2 restart looks for its stage-2 entries alone");
    // Off its recipe on an LTX-2.3 run, sol25 in both stages warns once.
    const std::filesystem::path sol =
        home / "hub" / "models--dmlsrc--LTX-2.5-Distilled-SoL-Refiner-LoRA";
    constexpr std::string_view kRevision = "6918de6478ca60ef1077935d3fba0f95ec0443a5";
    std::filesystem::create_directories(sol / "snapshots" / kRevision);
    std::filesystem::create_directories(sol / "refs");
    std::ofstream(sol / "refs" / "main") << kRevision;
    test::touch(sol / "snapshots" / kRevision /
                "sol-h3-ltx25-distilled-4gb-video-only-fp16.safetensors");
    GenerateOptions twice = run_of({"--draft", "sol25-adapter", "--refiner", "sol25-adapter"},
                                   ltx2::ModelGeneration::ltx23);
    twice.model.hf_home = home;
    warnings.clear();
    const ltx2::ModelFiles files{.generation = ltx2::ModelGeneration::ltx23,
                                 .transformer_kind = ltx2::TransformerKind::distilled};
    config::ltx2::resolve_adapter_files(twice, &files, warnings);
    KINOMTL_EXPECT(warnings.size() == 1 && warnings[0].contains("this is an LTX-2.3 run") &&
                       !twice.adapters[0].path.empty() && !twice.adapters[1].path.empty(),
                   "one warning for the one adapter of two entries");
    // lv-1step on an LTX-2.3 run warns alike in either spelling.
    const std::filesystem::path lv =
        home / "hub" / "models--lvladikov--LTX-2.5-Stage1-Distill-2step-LoRA";
    std::filesystem::create_directories(lv / "snapshots" / kRevision);
    std::filesystem::create_directories(lv / "refs");
    std::ofstream(lv / "refs" / "main") << kRevision;
    test::touch(lv / "snapshots" / kRevision /
                "ltx25_stage2_distill_1step_rank_128_lora.safetensors");
    std::vector<std::vector<std::string>> warned;
    for (const std::vector<std::string_view>& refine :
         {std::vector<std::string_view>{"--refiner-steps", "1"},
          std::vector<std::string_view>{"--refiner", "lv-1step"}}) {
        GenerateOptions one = run_of(refine, ltx2::ModelGeneration::ltx23);
        one.model.hf_home = home;
        warned.emplace_back();
        config::ltx2::resolve_adapter_files(one, &files, warned.back());
    }
    KINOMTL_EXPECT(warned[0].size() == 1 && warned[0] == warned[1] &&
                       warned[0][0].starts_with("Adapter lv-1step, lvladikov's one-step stage-2 "
                                                "adapter, is off its recipe: this is an LTX-2.3 "
                                                "run"),
                   "lv-1step off its recipe on LTX-2.3, one warning in either spelling");
}

// The draft's or the refiner's adapter given as a path to another known adapter's file runs with
// the option's own adapter's terms and recipe, and warns so, naming the option that runs it as
// itself; its own adapter's file, or another file, says nothing.
void other_adapter_files(const std::filesystem::path& base) {
    const std::filesystem::path one = base / "ltx25_stage2_distill_1step_rank_128_lora.safetensors";
    const std::filesystem::path two =
        base / "ltx25_stage1_distill_2step_rank_64_lora_comfyui.safetensors";
    const std::filesystem::path sol =
        base / "sol-h3-ltx25-distilled-2gb-video-only-fp16.safetensors";
    const std::filesystem::path mine = base / "mine.safetensors";
    for (const std::filesystem::path& file : {one, two, sol, mine}) {
        test::touch(file);
    }
    const auto warned = [](std::vector<std::string_view> arguments) {
        GenerateOptions options = run_of(std::move(arguments));
        std::vector<std::string> warnings;
        config::ltx2::resolve_adapter_files(options, nullptr, warnings);
        return warnings;
    };
    const std::vector<std::string> refiner =
        warned({"--refiner", "sol25-adapter", "--refiner-adapter", one.string()});
    KINOMTL_EXPECT(refiner == std::vector<std::string>{"refiner_adapter " + one.string() +
                                                       " is a file of lv-1step, lvladikov's "
                                                       "one-step stage-2 adapter, and refiner "
                                                       "sol25-adapter runs it with sol25-adapter's "
                                                       "target terms and AdaIN calibration, not "
                                                       "lv-1step's; --refiner lv-1step runs it as "
                                                       "itself"},
                   "lv-1step's file as the SoL adapter's: " +
                       (refiner.empty() ? std::string("none") : refiner.front()));
    const std::vector<std::string> draft =
        warned({"--draft", "sol25-adapter", "--draft-adapter", two.string()});
    KINOMTL_EXPECT(draft == std::vector<std::string>{"draft_adapter " + two.string() +
                                                     " is a file of lv-2step, lvladikov's "
                                                     "two-step stage-1 adapter, and draft "
                                                     "sol25-adapter runs it with sol25-adapter's "
                                                     "target terms and sampler, not lv-2step's; "
                                                     "--draft lv-2step runs it as itself"},
                   "lv-2step's ComfyUI copy as the SoL adapter's draft: " +
                       (draft.empty() ? std::string("none") : draft.front()));
    const std::vector<std::string> sol_as_one =
        warned({"--refiner", "lv-1step", "--refiner-adapter", sol.string()});
    const std::vector<std::string> one_as_draft =
        warned({"--draft", "lv-2step", "--draft-adapter", one.string()});
    KINOMTL_EXPECT(sol_as_one.size() == 1 &&
                       sol_as_one[0].ends_with("--refiner sol25-adapter runs it as itself") &&
                       one_as_draft.size() == 1 &&
                       one_as_draft[0].ends_with("--refiner lv-1step runs it as itself"),
                   "the SoL adapter's file as lv-1step's, and lv-1step's in a draft, run as "
                   "themselves by their own options");
    KINOMTL_EXPECT(
        warned({"--refiner", "sol25-adapter", "--refiner-adapter", sol.string()}).empty() &&
            warned({"--refiner", "lv-1step", "--refiner-adapter", one.string()}).empty() &&
            warned({"--refiner", "lv-1step", "--refiner-adapter", mine.string()}).empty(),
        "its own adapter's file, and a file of no known adapter, say nothing");
}

// An HDR run takes the adapters of the draft's and the refiner's options with a warning; a refiner
// adapter needs the stage 2 an LTX-2.5 conversion's one stage lacks; the whole SoL refiners stay
// refused.
void hdr() {
    const std::vector<std::string_view> conversion = {"--hdr",   "ACESCCT",   "--hdr-reference",
                                                      "sdr.mp4", "--refiner", "sol25-adapter"};
    const GenerateOptions ltx23 = run_of(conversion, ltx2::ModelGeneration::ltx23);
    KINOMTL_EXPECT(ltx23.adapters.size() == 1 &&
                       config::ltx2::hdr_stage_adapters_warning(ltx23).value_or("").contains(
                           "runs with refiner sol25-adapter (sol25), which no HDR "
                           "conversion has been tested with"),
                   "LTX-2.3's two-stage conversion takes it, with a warning");
    KINOMTL_EXPECT(refusal(conversion)
                       .contains("refiner sol25-adapter refines stage 1's draft in "
                                 "stage 2, and this run resolves to one stage"),
                   "LTX-2.5's one-stage conversion has no stage 2 for it");
    KINOMTL_EXPECT(
        !config::ltx2::hdr_stage_adapters_warning(run_of({"--refiner", "sol25-adapter"})) &&
            refusal({"--hdr", "ACESCCT", "--hdr-reference", "sdr.mp4", "--refiner", "sol23"})
                .contains("not built for an HDR run"),
        "no warning without HDR, and sol23 still refused with it");
    const GenerateOptions direct_draft =
        run_of({"--hdr", "ACESCCT", "--hdr-reference", "sdr.mp4", "--draft-adapter", "sol25"});
    KINOMTL_EXPECT(
        config::ltx2::hdr_stage_adapters_warning(direct_draft)
            .value_or("")
            .contains("runs with draft_adapter sol25 (sol25), which no HDR conversion has been "
                      "tested with"),
        "a directly selected draft adapter gives the HDR warning");
    const Arguments direct = {"--hdr",   "ACESCCT",           "--hdr-reference",
                              "sdr.mp4", "--refiner-adapter", "sol25"};
    KINOMTL_EXPECT(
        config::ltx2::hdr_stage_adapters_warning(run_of(direct, ltx2::ModelGeneration::ltx23))
                .value_or("")
                .contains("runs with refiner_adapter sol25 (sol25)") &&
            !config::ltx2::hdr_stage_adapters_warning(run_of(direct)),
        "a directly selected refine adapter gives the HDR warning when the refine runs");
}

// A layer that picks another draft or refiner clears what that one would refuse from the layers
// below, and the file and strength chosen for the old one, and keeps what its own layer gives.
void layers() {
    const test::TemporaryDirectory directory;
    const std::string file = (directory.path / "c.toml").string();
    const auto compose = [&](std::string_view toml, std::vector<std::string_view> arguments) {
        std::ofstream(file, std::ios::binary) << "model = \"ltx2\"\n" << toml << '\n';
        arguments.insert(arguments.begin(), {"--config", file});
        const config::GenerateConfiguration configuration = cli::compose_generate(arguments);
        return config::ltx2::bind_options(configuration);
    };
    const auto thrown = [&](std::string_view toml, std::vector<std::string_view> arguments) {
        return test::thrown([&] { compose(toml, std::move(arguments)); });
    };
    constexpr std::string_view kDraft =
        "draft = \"sol25-adapter\"\ndraft_strength = 0.5\ndraft_noise = \"mid\"";
    KINOMTL_EXPECT(thrown(kDraft, {"--draft", "distilled"}) == "none" &&
                       !compose(kDraft, {"--draft", "distilled"}).draft.adapter &&
                       compose(kDraft, {}).draft.strength == 0.5 &&
                       compose(kDraft, {"--draft", "sol25-adapter"}).draft.noise.name == "mid",
                   "--draft distilled clears the file's draft adapter options");
    KINOMTL_EXPECT(
        thrown("draft = \"sol25-adapter\"", {"--draft", "distilled", "--draft-strength", "0.5"})
            .contains("draft_strength needs a stage adapter"),
        "an adapter option in the same layer as distilled is still refused");
    constexpr std::string_view kRefiner =
        "refiner = \"sol25-adapter\"\nrefiner_strength = 0.5\nrefiner_adapter = \"2gb\"";
    KINOMTL_EXPECT(thrown(kRefiner, {"--refiner", "sol23"}) == "none" &&
                       thrown("refiner_steps = 3", {"--refiner", "sol25"}) == "none" &&
                       compose("refiner_steps = 1", {"--refiner", "distilled"}).refiner.steps == 1,
                   "another refiner clears the options it would refuse, and keeps one step for "
                   "distilled");
    // A level suits one refiner, and a file one adapter: another refiner or draft clears them,
    // the same one named again keeps them.
    constexpr std::string_view kLow = "refiner = \"sol25\"\nrefiner_noise = \"low\"";
    constexpr std::string_view kUpper = "refiner = \"sol25-adapter\"\nrefiner_noise = \"upper\"";
    KINOMTL_EXPECT(
        compose(kLow, {"--refiner", "distilled", "--refiner-steps", "1"}).stage2_sigmas ==
                (std::vector<double>{0.909375, 0.0}) &&
            compose(kUpper, {"--refiner", "sol23"}).refiner.noise->name == "mid" &&
            compose(kUpper, {"--refiner", "sol25-adapter"}).refiner.noise->name == "upper" &&
            compose(kUpper, {"--refiner-strength", "0.5"}).refiner.noise->name == "upper",
        "another refiner refines from its own level at auto, the same one from the file's");
    // Either spelling of the one-step LV refine keeps the inherited noise level and strength.
    constexpr std::string_view kNamed =
        "refiner = \"lv-1step\"\nrefiner_noise = \"mid\"\nrefiner_strength = 0.8";
    const std::vector<std::string_view> spelled = {"--refiner", "distilled", "--refiner-steps",
                                                   "1"};
    KINOMTL_EXPECT(
        compose("refiner_steps = 1\nrefiner_noise = \"mid\"", {"--refiner", "lv-1step"})
                    .stage2_sigmas == (std::vector<double>{0.725, 0.0}) &&
            thrown(kNamed, spelled) == "none" &&
            compose(kNamed, spelled).stage2_sigmas == (std::vector<double>{0.725, 0.0}) &&
            compose(kNamed, spelled).refiner.strength == 0.8 &&
            compose(kNamed, {"--refiner", "lv-1step"}).refiner.strength == 0.8 &&
            compose(kUpper, {"--refiner", "lv-1step"}).refiner.noise->name == "high",
        "either spelling of the one-step LV refine keeps the inherited level and strength");
    const auto effective = [&](std::string_view toml, std::vector<std::string_view> arguments) {
        std::ofstream(file, std::ios::binary) << "model = \"ltx2\"\n" << toml << '\n';
        arguments.insert(arguments.begin(), {"--config", file});
        return cli::compose_generate(arguments);
    };
    constexpr std::string_view kSized = "draft = \"sol25-adapter\"\ndraft_adapter = \"2gb\"";
    KINOMTL_EXPECT(
        thrown(kSized, {"--draft", "lv-2step"}) == "none" &&
            !config::given(effective(kSized, {"--draft", "lv-2step"}).effective, "draft_adapter") &&
            effective(kSized, {"--draft", "sol25-adapter"})
                    .effective.find("draft_adapter")
                    ->as_string() == "2gb" &&
            compose("draft = \"sol25-adapter\"\ndraft_strength = 0.5", {"--draft", "lv-2step"})
                    .draft.strength == 1.0,
        "and another draft its file and strength");
    // A strength and draft cutoff belong to their adapter. Repeating the adapter keeps them.
    constexpr std::string_view kRefinerAt = "refiner = \"sol25-adapter\"\nrefiner_strength = 0.6";
    constexpr std::string_view kDraftAt =
        "draft = \"sol25-adapter\"\ndraft_strength = 0.7\ndraft_noise = \"mid\"";
    KINOMTL_EXPECT(
        compose(kRefinerAt, {"--refiner", "lv-1step"}).refiner.strength == 1.0 &&
            compose(kRefinerAt, {"--refiner", "lv-1step", "--refiner-strength", "0.8"})
                    .refiner.strength == 0.8 &&
            compose(kRefinerAt, {"--refiner", "sol25-adapter"}).refiner.strength == 0.6 &&
            compose(kRefinerAt, {}).refiner.strength == 0.6,
        "another refiner adapter refines at 1 or at its own layer's strength, the same at the "
        "file's");
    KINOMTL_EXPECT(
        compose(kDraftAt, {"--draft", "lv-2step"}).draft.strength == 1.0 &&
            compose(kDraftAt, {"--draft", "lv-2step"}).draft.noise.name == "high" &&
            compose(kDraftAt, {"--draft", "lv-2step", "--draft-strength", "0.9"}).draft.strength ==
                0.9 &&
            compose(kDraftAt, {"--draft", "sol25-adapter"}).draft.strength == 0.7,
        "another draft adapter takes its own strength and cutoff, and SoL keeps its strength");
    // So does a restart, whose saved run is the layer below its own.
    for (const char* name :
         {"run.mp4", "run_stage1.safetensors", "run.safetensors", "run_text.safetensors"}) {
        std::ofstream(directory.path / name) << name;
    }
    const std::string log = (directory.path / "run.json").string();
    std::ofstream(log, std::ios::binary)
        << R"({"format": "kinomtl.run.v4", "model": "ltx2", "status": "completed",
  "configuration": {"duration": null, "frames": 25, "height": 320, "width": 512, "seed": 7,
               "seeds": null, "prompt": "a boat", "generate_audio": false,
               "model_generation": "2.5", "noise_stream": "mlx", "rank26": "off",
               "sparse_attention_refinement": "off", "first_frame_marker": "with-slots",
               "refiner": "sol25-adapter", "refiner_strength": 0.6},
  "generation": {"model_generation": "2.5", "video_shape": [1, 3, 25, 320, 512]},
  "outputs": {"video": "run.mp4", "stage_1_latents": "run_stage1.safetensors",
              "final_latents": "run.safetensors", "text_conditioning": "run_text.safetensors"}})";
    const auto restarted = [&](std::vector<std::string_view> more) {
        std::vector<std::string_view> arguments = {"--restart", log, "--restart-from", "stage-2"};
        arguments.insert(arguments.end(), more.begin(), more.end());
        return config::ltx2::bind_options(cli::compose_generate(arguments)).refiner.strength;
    };
    KINOMTL_EXPECT(restarted({}) == 0.6 && restarted({"--refiner", "sol25-adapter"}) == 0.6 &&
                       restarted({"--refiner", "lv-1step"}) == 1.0 &&
                       restarted({"--refiner", "lv-1step", "--refiner-strength", "0.8"}) == 0.8,
                   "a stage-2 restart that names another refiner adapter refines at 1 or at its "
                   "own strength, and one that names the saved one again at the saved strength");
    KINOMTL_EXPECT(!config::configuration_text(effective(kLow, {"--refiner", "distilled"}))
                           .contains("\nrefiner_noise = ") &&
                       test::thrown([&] {
                           config::configuration_text(
                               effective("draft = \"distilled\"", {"--draft", "sol25-adapter"}));
                       }) == "none",
                   "a printed configuration leaves the cleared options out");
}

void timing_layers(const std::filesystem::path& at) {
    constexpr std::string_view kShort = "draft_steps = 2\nrefiner_steps = 1\n";
    const std::string timed = std::string(kShort) +
                              "draft_adapter_step_strengths = [0.25, 0.5]\n"
                              "refiner_adapter_step_strengths = [0.25]\n";
    const std::string preset_file = (at / "preset.toml").string();
    const std::string effective_file = (at / "effective-schedules.toml").string();
    const auto compose = [&](std::string_view preset, Arguments arguments) {
        std::ofstream(preset_file) << "model = \"ltx2\"\n" << preset;
        arguments.insert(arguments.begin(), {"--config", preset_file});
        return with_weights(at, arguments);
    };
    for (const bool set : {false, true}) {
        const std::string source = set ? "--set " : "CLI ";
        const auto readback = [&](std::string_view preset, const Arguments& flags,
                                  const Arguments& assignments) {
            const auto configuration = compose(preset, set ? assignments : flags);
            const GenerateOptions options = prepared(configuration);
            std::ofstream(effective_file)
                << config::ltx2::effective_config(configuration, options, "v.mp4", kLtx25);
            const auto reloaded = cli::compose_generate(Arguments{"--config", effective_file});
            const GenerateOptions back = prepared(reloaded);
            KINOMTL_EXPECT(selected(back, 1) == selected(options, 1) &&
                               selected(back, 2) == selected(options, 2) &&
                               back.stage1_sigmas == options.stage1_sigmas &&
                               back.stage2_sigmas == options.stage2_sigmas,
                           source + "override's effective TOML preserves its stages and adapters");
            for (const char* key :
                 {"draft_noise", "draft_adapter_step_strengths", "draft_adapter_sigma_window",
                  "refiner_adapter_step_strengths", "refiner_adapter_sigma_window"}) {
                const auto* before = config::given(configuration.effective, key);
                const auto* after = config::given(reloaded.effective, key);
                // Effective TOML can write integer strength literals as floats.
                const bool same_list = before && after && before->is(text::Value::Kind::array) &&
                                       after->is(text::Value::Kind::array) &&
                                       std::ranges::equal(before->items(), after->items(),
                                                          [](const auto& a, const auto& b) {
                                                              return a.as_real() == b.as_real();
                                                          });
                KINOMTL_EXPECT(
                    same_list || (!before && !after) || (before && after && *before == *after),
                    source + "override's effective TOML preserves " + key);
            }
            return std::pair{options, configuration.effective};
        };
        const auto [long_stages, long_values] =
            readback(timed, {"--draft-steps", "4", "--refiner-steps", "3"},
                     {"--set", "draft_steps=4", "--set", "refiner_steps=3"});
        KINOMTL_EXPECT(long_stages.adapters.empty() &&
                           !config::given(long_values, "draft_adapter_step_strengths") &&
                           !config::given(long_values, "refiner_adapter_step_strengths"),
                       source + "longer counts remove both LV adapters and their inherited lists");

        for (const auto& [flags, assignments, key] :
             {std::tuple{
                  Arguments{"--draft-steps", "4", "--draft-adapter-step-strengths", "0,1,1,0"},
                  Arguments{"--set", "draft_steps=4", "--set",
                            "draft_adapter_step_strengths=[0,1,1,0]"},
                  "draft_adapter_step_strengths"},
              std::tuple{
                  Arguments{"--refiner-steps", "3", "--refiner-adapter-step-strengths", "1,0.5,0"},
                  Arguments{"--set", "refiner_steps=3", "--set",
                            "refiner_adapter_step_strengths=[1,0.5,0]"},
                  "refiner_adapter_step_strengths"}}) {
            const std::string error =
                test::thrown([&] { prepared(compose(timed, set ? assignments : flags)); });
            KINOMTL_EXPECT(error.contains(std::string(key) + " needs a stage adapter"),
                           source + "fresh list at the longer count is refused: " + error);
        }

        const auto [named, named_values] =
            readback(timed, {"--draft", "sol25-adapter", "--refiner", "sol25-adapter"},
                     {"--set", "draft=\"sol25-adapter\"", "--set", "refiner=\"sol25-adapter\""});
        KINOMTL_EXPECT(
            named.draft.steps == 2 && named.refiner.steps == 1 &&
                selected(named, 1) == (std::vector<StageEntry>{{"sol25", at / kSolFile, {0, 1}}}) &&
                selected(named, 2) == (std::vector<StageEntry>{{"sol25", at / kSolFile, {1}}}) &&
                !config::given(named_values, "draft_adapter_step_strengths") &&
                !config::given(named_values, "refiner_adapter_step_strengths"),
            source + "named SoL recipes keep the counts and use their own timing defaults");
        const auto [direct, direct_values] =
            readback(timed, {"--draft-adapter", "sol25", "--refiner-adapter", "sol25"},
                     {"--set", "draft_adapter=\"sol25\"", "--set", "refiner_adapter=\"sol25\""});
        KINOMTL_EXPECT(
            direct.draft.steps == 2 && direct.refiner.steps == 1 &&
                selected(direct, 1) ==
                    (std::vector<StageEntry>{{"sol25", at / kSolFile, {1, 1}}}) &&
                selected(direct, 2) == (std::vector<StageEntry>{{"sol25", at / kSolFile, {1}}}) &&
                !config::given(direct_values, "draft_adapter_step_strengths") &&
                !config::given(direct_values, "refiner_adapter_step_strengths"),
            source + "direct SoL selections keep the counts and use full default strengths");
        const auto fresh =
            readback(timed,
                     {"--draft", "sol25-adapter", "--draft-adapter-step-strengths", "0.75,0",
                      "--refiner-adapter", "sol25", "--refiner-adapter-step-strengths", "0.8"},
                     {"--set", "draft=\"sol25-adapter\"", "--set",
                      "draft_adapter_step_strengths=[0.75,0]", "--set", "refiner_adapter=\"sol25\"",
                      "--set", "refiner_adapter_step_strengths=[0.8]"})
                .first;
        KINOMTL_EXPECT(
            selected(fresh, 1) == (std::vector<StageEntry>{{"sol25", at / kSolFile, {0.75, 0}}}) &&
                selected(fresh, 2) == (std::vector<StageEntry>{{"sol25", at / kSolFile, {0.8}}}),
            source + "fresh lists apply to the adapters selected alongside them");

        const auto [record, record_values] =
            readback(timed, {"--adapter", "sol25:0:1", "--adapter-stage2-steps", "0.8"},
                     {"--set",
                      "adapters=[{name=\"sol25\", stage1_strength=0, stage2_strength=1, "
                      "stage2_steps=[0.8]}]"});
        KINOMTL_EXPECT(
            selected(record, 1) == (std::vector<StageEntry>{
                                       {"lv-2step", at / kLvDraftFile, {0.25, 0.5}, kPicture}}) &&
                selected(record, 2) == (std::vector<StageEntry>{{"sol25", at / kSolFile, {0.8}}}) &&
                !config::given(record_values, "refiner_adapter_step_strengths"),
            source + "refine-only record keeps the draft LV timing and owns the refine timing");

        constexpr std::string_view kDirectRefine =
            "refiner_adapter = \"sol25-2gb\"\nrefiner_steps = 3\nrefiner_adapter_step_strengths = "
            "[1, 0.5, 0]\n";
        for (const auto recipe : {"distilled", "sol25-adapter"}) {
            const std::string assignment = "refiner=\"" + std::string(recipe) + "\"";
            const auto same =
                readback(kDirectRefine, {"--refiner", recipe}, {"--set", assignment}).first;
            KINOMTL_EXPECT(
                same.refiner.steps == 3 &&
                    selected(same, 2) ==
                        (std::vector<StageEntry>{{"sol25-2gb", at / kSol2GbFile, {1, 0.5, 0}}}),
                source + recipe + " keeps the same SoL file and three-step list");
        }
        const auto [window, window_values] =
            readback(timed,
                     {"--draft-adapter-sigma-window", "1:0.95@0.75",
                      "--refiner-adapter-sigma-window", "1:0@0.8"},
                     {"--set", "draft_adapter_sigma_window=\"1:0.95@0.75\"", "--set",
                      "refiner_adapter_sigma_window=\"1:0@0.8\""});
        KINOMTL_EXPECT(
            selected(window, 1) == (std::vector<StageEntry>{
                                       {"lv-2step", at / kLvDraftFile, {0.75, 0}, kPicture}}) &&
                selected(window, 2) ==
                    (std::vector<StageEntry>{{"lv-1step", at / kLvRefineFile, {0.8}, kPicture}}) &&
                !config::given(window_values, "draft_adapter_step_strengths") &&
                !config::given(window_values, "refiner_adapter_step_strengths"),
            source + "windows replace lower-layer lists for the same LV adapters");
    }
}

// A restart locks the draft by its effect at a stage-2 and a decode restart, and the refine at a
// decode restart; a ladder name and its level are one.
void restarts() {
    const auto& model = config::model_named("ltx2");
    const auto refused = [&](const std::string& current, const std::string& parent,
                             const std::string& stage) {
        try {
            config::ltx2::refuse_restart_changes(model, values(current), values(parent), stage);
        } catch (const Error& error) {
            return std::string(error.what());
        }
        return std::string();
    };
    const std::string draft = "draft = \"sol25-adapter\"\ndraft_steps = 4\n";
    KINOMTL_EXPECT(refused(draft + "draft_noise = 0.909375", draft, "stage-2").empty() &&
                       refused(draft + "draft_noise = \"upper\"", draft, "stage-2")
                           .contains("draft_noise belongs to an earlier stage") &&
                       refused("draft_steps = 4", "draft_steps = 2", "stage-2")
                           .contains("draft_steps belongs to an earlier stage") &&
                       refused(draft + "draft_strength = 0.5", draft, "stage-2")
                           .contains("draft_strength belongs to an earlier stage") &&
                       refused("", draft, "stage-2").contains("draft belongs to an earlier stage"),
                   "a stage-2 restart keeps the draft, high and 0.909375 one level");
    const std::string sol = "refiner = \"sol25-adapter\"\n";
    KINOMTL_EXPECT(
        refused(sol + "refiner_strength = 0.5", sol, "stage-2").empty() &&
            refused("refiner = \"sol23\"", sol, "stage-2").empty() &&
            refused(sol + "refiner_noise = \"high\"", sol, "decode").empty() &&
            refused(sol + "refiner_noise = \"mid\"", sol, "decode")
                .contains("refiner_noise belongs to an earlier stage") &&
            refused("refiner = \"sol23\"\nrefiner_steps = 1", "refiner = \"sol23\"", "decode")
                .empty() &&
            refused(sol + "refiner_strength = 0.5", sol, "decode")
                .contains("refiner_strength belongs to an earlier stage") &&
            refused("refiner_steps = 1", "", "decode")
                .contains("refiner_steps belongs to an earlier stage"),
        "a stage-2 restart may change the refine, a decode restart keeps it, auto and "
        "its level one");
    // The two spellings of the one-step refine are one refine, either way round, at the locks and
    // in a stage-2 restart's changes; lv-1step at another strength or on a file of its own is
    // another.
    const std::string named = "refiner = \"lv-1step\"\n";
    KINOMTL_EXPECT(
        refused(named, "refiner_steps = 1", "decode").empty() &&
            refused("refiner_steps = 1", named, "decode").empty() &&
            refused("refiner = \"distilled\"\nrefiner_steps = 1", named + "refiner_strength = 1.0",
                    "decode")
                .empty() &&
            refused(named + "refiner_strength = 0.8", "refiner_steps = 1", "decode")
                .contains("refiner_strength belongs to an earlier stage") &&
            refused(named + "refiner_adapter = \"/x/a.safetensors\"", "refiner_steps = 1", "decode")
                .contains("refiner_adapter belongs to an earlier stage") &&
            refused(named, "", "decode").contains("refiner_steps belongs to an earlier stage"),
        "a decode restart takes either spelling for the other, and no other strength or file");
    const auto changes = [&](const std::string& current, const std::string& parent) {
        return config::ltx2::stage2_changes(model, values(current), values(parent), {});
    };
    KINOMTL_EXPECT(changes(named, "refiner_steps = 1").empty() &&
                       changes("refiner_steps = 1", named).empty() &&
                       changes(named + "refiner_strength = 0.8", "refiner_steps = 1") ==
                           std::vector<std::string>{"refiner_strength"},
                   "a stage-2 restart's changes: none for the other spelling, the strength for "
                   "another");
}

void stage_timing_restarts(const std::filesystem::path& at) {
    for (const char* name :
         {"shot.mp4", "shot_stage1.safetensors", "shot.safetensors", "shot_text.safetensors"}) {
        test::touch(at / name);
    }
    const auto saved = [&](std::string_view name, std::string_view stage_options) {
        const std::string file = (at / name).string();
        std::ofstream(file)
            << R"({"format": "kinomtl.run.v4", "model": "ltx2", "status": "completed",
  "configuration": {"duration": null, "frames": 25, "height": 320, "width": 512, "seed": 7,
               "seeds": null, "prompt": "a boat", "generate_audio": false, "stages": 2,
               "model_generation": "2.5", "noise_stream": "mlx", "rank26": "off",
               "sparse_attention_refinement": "off", "first_frame_marker": "with-slots", )"
            << stage_options << R"(},
  "generation": {"model_generation": "2.5", "video_shape": [1, 3, 25, 320, 512]},
  "outputs": {"video": "shot.mp4", "stage_1_latents": "shot_stage1.safetensors",
              "final_latents": "shot.safetensors", "text_conditioning": "shot_text.safetensors"}})";
        return file;
    };
    const auto restarted = [&](const std::string& file, std::string_view stage,
                               Arguments arguments) {
        arguments.insert(arguments.begin(), {"--restart", file, "--restart-from", stage});
        return prepared(with_weights(at, arguments));
    };
    const std::string shortcuts =
        saved("shortcuts.json", R"("draft_steps": 2, "refiner_steps": 1)");
    const GenerateOptions baseline = restarted(shortcuts, "stage-2", {});
    const GenerateOptions sol = restarted(shortcuts, "stage-2", {"--refiner-adapter", "sol25"});
    KINOMTL_EXPECT(
        sol.restart && sol.restart->latents == at / "shot_stage1.safetensors" &&
            sol.adapters.size() == 1 && selected(sol, 1).empty() &&
            selected(baseline, 2) ==
                (std::vector<StageEntry>{{"lv-1step", at / kLvRefineFile, {1}, kPicture}}) &&
            selected(sol, 2) == (std::vector<StageEntry>{{"sol25", at / kSolFile, {1}}}),
        "the saved draft reaches the refine with only the requested SoL adapter");
    const std::string draft =
        test::thrown([&] { restarted(shortcuts, "stage-2", {"--draft-adapter", "sol25"}); });
    const std::string refine =
        test::thrown([&] { restarted(shortcuts, "decode", {"--refiner-adapter", "sol25"}); });
    KINOMTL_EXPECT(
        draft.contains("draft_adapter belongs to an earlier stage") &&
            refine.contains("refiner_adapter belongs to an earlier stage"),
        "a completed stage refuses replacement of its LV adapter: " + draft + " / " + refine);

    const std::string cutoff =
        saved("draft-cutoff.json",
              R"("draft_steps": 8, "draft_adapter": "sol25", "draft_noise": "high")");
    KINOMTL_EXPECT(
        restarted(cutoff, "stage-2", {"--draft-noise", "0.909375"}).adapters.empty() &&
            test::thrown([&] {
                restarted(cutoff, "stage-2", {"--draft-noise", "mid"});
            }).contains("draft_noise belongs to an earlier stage"),
        "the direct draft cutoff lock accepts the same numeric level and refuses a change");

    const std::string authored =
        saved("timing-authored.json", R"("draft_steps": 2, "draft_adapter": "sol25",
               "draft_adapter_step_strengths": [0, 1], "refiner_steps": 1, "refiner_adapter": "sol25",
               "refiner_adapter_step_strengths": [0.8])");
    KINOMTL_EXPECT(restarted(authored, "decode", {}).adapters.empty(),
                   "decode accepts the saved timing without loading adapters");
    const std::string draft_form = test::thrown(
        [&] { restarted(authored, "stage-2", {"--draft-adapter-sigma-window", "0.909375:0"}); });
    const std::string refine_form = test::thrown([&] {
        restarted(authored, "decode", {"--refiner-adapter-sigma-window", "0.909375:0@0.8"});
    });
    KINOMTL_EXPECT(
        draft_form.contains("draft_adapter_sigma_window belongs to an earlier stage") &&
            refine_form.contains("refiner_adapter_sigma_window belongs to an earlier stage"),
        "completed stages lock list versus window even at the same applied strengths: " +
            draft_form + " / " + refine_form);
}

// At a stage-2 restart, a keyword that finds another file than the saved run took warns, once.
void changed_files(const std::filesystem::path& base) {
    const std::filesystem::path saved = base / "sol-2gb.safetensors";
    const std::filesystem::path now = base / "sol-4gb.safetensors";
    test::touch(saved);
    test::touch(now);
    GenerateOptions options = run_of({"--refiner", "sol25-adapter"});
    options.adapters[0].path = now;
    config::ltx2::RestartPlan plan{.stage = "stage-2"};
    plan.source_known_adapters = {{.keyword = "sol25", .path = saved, .stage1 = true},
                                  {.keyword = "sol25", .path = saved, .stage1 = false}};
    const std::vector<std::string> changed = config::ltx2::known_adapter_changes(plan, options);
    KINOMTL_EXPECT(changed.size() == 1 &&
                       changed[0].contains("Adapter sol25 finds " + now.string() +
                                           " at this restart, not " + saved.string() +
                                           ", which the saved run took for it; the stage-1 latents "
                                           "this restart reads hold that file's effect"),
                   "another file, once");
    options.adapters[0].path = saved;
    plan.stage = "stage-2";
    KINOMTL_EXPECT(config::ltx2::known_adapter_changes(plan, options).empty(),
                   "the same file says nothing");
    options.adapters[0].path = now;
    plan.stage = "decode";
    KINOMTL_EXPECT(config::ltx2::known_adapter_changes(plan, options).empty(),
                   "a decode restart, which runs no adapter, says nothing");
}

// The effective configuration writes the adapters' options as given, and reads back as the run.
void effective() {
    const config::GenerateConfiguration plain = cli::compose_generate({});
    const text::Value written =
        config::ltx2::effective_record(plain, config::ltx2::bind_options(plain), "v.mp4", kLtx25);
    KINOMTL_EXPECT(written.find("draft")->as_string() == "distilled" &&
                       written.find("draft_steps")->as_integer() == 8 &&
                       written.find("refiner_steps")->as_string() == "auto" &&
                       !written.find("draft_noise") && !written.find("draft_strength") &&
                       !written.find("draft_adapter") && !written.find("refiner_strength") &&
                       !written.find("refiner_adapter") && !written.find("refiner_noise"),
                   "the adapters' options only as given");
    const config::GenerateConfiguration given = cli::compose_generate(
        std::vector<std::string_view>{"--draft", "sol25-adapter", "--draft-strength", "0.5",
                                      "--refiner", "sol25-adapter", "--refiner-noise", "upper"});
    const text::Value record =
        config::ltx2::effective_record(given, config::ltx2::bind_options(given), "v.mp4", kLtx25);
    KINOMTL_EXPECT(record.find("draft_strength")->as_real() == 0.5 &&
                       record.find("refiner_noise")->as_string() == "upper" &&
                       !record.find("draft_noise"),
                   "and given, written");
    // Written and read back through --config, the run's schedules and entries again.
    const std::vector<std::string_view> arguments = {
        "--draft-steps", "4",         "--draft",       "lv-2step",        "--draft-strength",
        "0.5",           "--refiner", "sol25-adapter", "--refiner-noise", "upper"};
    const config::GenerateConfiguration first = cli::compose_generate(arguments);
    const GenerateOptions run = run_of(arguments);
    const test::TemporaryDirectory directory;
    const std::string file = (directory.path / "effective.toml").string();
    std::ofstream(file, std::ios::binary) << config::ltx2::effective_config(
        first, config::ltx2::bind_options(first), "v.mp4", kLtx25);
    const GenerateOptions again = run_of({"--config", file});
    const auto same_entries = [](const ltx2::AdapterSelection& a, const ltx2::AdapterSelection& b) {
        return a.path == b.path && a.exclude == b.exclude &&
               a.strength_for_stage(1) == b.strength_for_stage(1) &&
               a.strength_for_stage(2) == b.strength_for_stage(2) &&
               a.window_for_stage(1) == b.window_for_stage(1);
    };
    KINOMTL_EXPECT(again.stage1_sigmas == run.stage1_sigmas &&
                       again.stage2_sigmas == run.stage2_sigmas &&
                       again.stage1_recipe_sampler == run.stage1_recipe_sampler &&
                       again.adapters.size() == 2 && run.adapters.size() == 2 &&
                       same_entries(again.adapters[0], run.adapters[0]) &&
                       same_entries(again.adapters[1], run.adapters[1]) &&
                       again.draft.adapter == run.draft.adapter &&
                       again.refiner.adapter == run.refiner.adapter,
                   "the effective configuration reads back as the run");
    // refiner lv-1step with its strength, level and file, printed or saved (--print-config,
    // --save-config) and in the run's effective configuration, reads back as the run.
    const std::vector<std::string_view> lv = {
        "--refiner",       "lv-1step", "--refiner-strength", "0.8",
        "--refiner-noise", "mid",      "--refiner-adapter",  "/x/archived.safetensors"};
    const config::GenerateConfiguration composed = cli::compose_generate(lv);
    const GenerateOptions direct = run_of(lv);
    const std::string printed = (directory.path / "printed.toml").string();
    std::ofstream(printed, std::ios::binary) << config::configuration_text(composed);
    const std::string recorded = (directory.path / "recorded.toml").string();
    std::ofstream(recorded, std::ios::binary) << config::ltx2::effective_config(
        composed, config::ltx2::bind_options(composed), "v.mp4", kLtx25);
    for (const std::string& written : {printed, recorded}) {
        const GenerateOptions back = run_of({"--config", written});
        KINOMTL_EXPECT(back.refiner.adapter == direct.refiner.adapter &&
                           back.refiner.adapter != nullptr && back.refiner.strength == 0.8 &&
                           back.stage2_sigmas == (std::vector<double>{0.725, 0.0}) &&
                           back.adapters.size() == 1 &&
                           same_entry(back.adapters[0], direct.adapters[0]),
                       "refiner lv-1step reads back as the run from " + written);
    }
}

// The forms a saved record of the removed two-step entry is rewritten into load and resolve as it
// ran: its sound side kept by an empty exclusion, with the schedule and sampler it implied; its
// window kept; a path at stage 2 strength 0; and a window LEVEL:0 as --draft lv-2step, its entry
// where the old one was.
void migrated_forms(const std::filesystem::path& base) {
    const auto loaded = [&](std::string_view name, std::string_view toml) {
        const std::filesystem::path file = base / name;
        std::ofstream(file, std::ios::binary) << "model = \"ltx2\"\n" << toml << '\n';
        return run_of({"--config", file.string()});
    };
    const GenerateOptions sound =
        loaded("sound.toml",
               "stage1_sigmas = [1.0, 0.909375, 0.0]\nstage1_sampler = \"ancestral\"\n"
               "adapters = [{ distilled = true }, { name = \"lv-2step\", exclude = [] }]");
    KINOMTL_EXPECT(sound.adapters.size() == 2 && sound.adapters[1].exclude.empty() &&
                       sound.adapters[1].strength_for_stage(1) == 1.0 &&
                       sound.adapters[1].strength_for_stage(2) == 0.0 &&
                       origin_at(sound, 1)->keyword == "lv-2step" &&
                       sound.stage1_sigmas == (std::vector<double>{1.0, 0.909375, 0.0}) &&
                       config::ltx2::stage_sampler(sound, 1, kLtx25) == Sampler::ancestral,
                   "lv-2step whole, at 1 and 0, on its schedule, ancestral, after the distilled "
                   "entry");
    const GenerateOptions windowed = loaded(
        "windowed.toml",
        "stage1_sigmas = [1.0, 0.975, 0.909375, 0.725, 0.0]\nstage1_sampler = \"ancestral\"\n"
        "adapters = [{ name = \"lv-2step\", exclude = [\"audio\", \"video_to_audio_attn\"], "
        "stage1_sigma_window = \"0.8:0.98\" }]");
    KINOMTL_EXPECT(step_strengths(windowed.adapters[0], 1, windowed.stage1_sigmas) ==
                           (std::vector<double>{0, 1, 1, 0}) &&
                       windowed.adapters[0].exclude == kPicture,
                   "its window kept: the steps from 0.975 and 0.909375");
    const GenerateOptions path = loaded("path.toml",
                                        "adapters = [{ path = \"/x/chk012000.safetensors\", "
                                        "stage2_strength = 0.0 }]");
    KINOMTL_EXPECT(path.adapters[0].strength_for_stage(1) == 1.0 &&
                       path.adapters[0].strength_for_stage(2) == 0.0 && path.origins.empty(),
                   "a path at 1 and 0");
    const GenerateOptions draft =
        loaded("draft.toml",
               "stage1_sigmas = [1.0, 0.975, 0.909375, 0.725, 0.0]\ndraft = \"lv-2step\"\n"
               "draft_noise = \"high\"\nadapters = [{ path = \"/x/sol.safetensors\", "
               "stage1_strength = 0.0, stage2_strength = 1.0 }]");
    KINOMTL_EXPECT(draft.adapters.size() == 2 && origin_at(draft, 0)->keyword == "lv-2step" &&
                       step_strengths(draft.adapters[0], 1, draft.stage1_sigmas) ==
                           (std::vector<double>{0, 0, 1, 1}) &&
                       draft.adapters[1].path == "/x/sol.safetensors" &&
                       config::ltx2::stage_sampler(draft, 1, ltx2::ModelGeneration::ltx23) ==
                           Sampler::ancestral,
                   "a window 0.909375:0 as --draft lv-2step, first as the old entry was");
}

// Every combination the documentation names composes, with its schedules and adapters.
void documented() {
    struct Case {
        std::string_view name;
        std::vector<std::string_view> arguments;
        std::vector<double> stage1, stage2;
        std::size_t adapters;
    };
    const std::vector<double> four = {1.0, 0.975, 0.909375, 0.725, 0.0};
    const std::vector<double> two = {1.0, 0.909375, 0.0};
    const std::vector<Case> cases = {
        {"stock", {}, {}, {}, 0},
        {"four-step draft, SoL adapter refine from high, its default",
         {"--draft-steps", "4", "--refiner", "sol25-adapter"},
         four,
         {0.909375, 0.0},
         1},
        {"lv-2step on the four-step draft's last two steps, SoL adapter refine",
         {"--draft-steps", "4", "--draft", "lv-2step", "--refiner", "sol25-adapter"},
         four,
         {0.909375, 0.0},
         2},
        {"the SoL adapter in both stages",
         {"--draft-steps", "4", "--draft", "sol25-adapter", "--refiner", "sol25-adapter",
          "--refiner-noise", "upper"},
         four,
         {0.825, 0.0},
         2},
        {"stock draft, SoL adapter refine", {"--refiner", "sol25-adapter"}, {}, {0.909375, 0.0}, 1},
        {"half the draft",
         {"--draft-steps", "4", "--draft", "sol25-adapter", "--refiner", "sol25-adapter",
          "--refiner-noise", "upper", "--draft-strength", "0.5", "--refiner-strength", "0.5"},
         four,
         {0.825, 0.0},
         2},
        {"a quarter on every draft step",
         {"--draft-steps", "4", "--draft", "sol25-adapter", "--refiner", "sol25-adapter",
          "--refiner-noise", "upper", "--draft-strength", "0.25", "--draft-noise", "1"},
         four,
         {0.825, 0.0},
         2},
        {"lvladikov's main recipe",
         {"--draft-steps", "2", "--refiner", "sol23"},
         two,
         {0.725, 0.0},
         1},
        {"lvladikov's adapters alone",
         {"--draft-steps", "2", "--refiner-steps", "1"},
         two,
         {0.909375, 0.0},
         2},
        {"lvladikov's adapters alone, the refine named",
         {"--draft-steps", "2", "--refiner", "lv-1step"},
         two,
         {0.909375, 0.0},
         2},
        {"lvladikov's adapters alone, the one-step adapter at 0.8",
         {"--draft-steps", "2", "--refiner", "lv-1step", "--refiner-strength", "0.8"},
         two,
         {0.909375, 0.0},
         2},
        {"the full sol25 refine",
         {"--refiner", "sol25", "--refiner-noise", "high"},
         {},
         {0.909375, 0.0},
         0},
    };
    for (const Case& c : cases) {
        const std::string thrown = test::thrown([&] {
            const GenerateOptions o = run_of(c.arguments);
            KINOMTL_EXPECT(o.stage1_sigmas == c.stage1 && o.stage2_sigmas == c.stage2 &&
                               o.adapters.size() == c.adapters,
                           std::string(c.name) + ": its schedules and adapters");
        });
        KINOMTL_EXPECT(thrown == "none", std::string(c.name) + " composes: " + thrown);
    }
}

}  // namespace

int main() {
    return test::run("stage_adapters", [] {
        test::clear_configuration_environment();
        const test::TemporaryDirectory directory;
        for (const auto file : {kSolFile, kSol2GbFile, kLvDraftFile, kLvRefineFile}) {
            test::touch(directory.path / file);
        }
        selection_matrix(directory.path);
        equivalent_forms(directory.path);
        draft_steps();
        draft_adapter();
        draft_two_step();
        refine();
        refiner_one_step();
        places_and_stages();
        labels();
        step_lists();
        stacked(directory.path);
        overlapping_explicit_records(directory.path);
        timing_refusals(directory.path);
        unused_and_warnings(directory.path);
        other_adapter_files(directory.path);
        hdr();
        layers();
        timing_layers(directory.path);
        restarts();
        stage_timing_restarts(directory.path);
        changed_files(directory.path);
        effective();
        migrated_forms(directory.path);
        documented();
    });
}
