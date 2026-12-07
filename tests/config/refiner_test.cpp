// The refiner as a configuration asks for it (config/ltx2/refiner.hpp). refiner sol23 and sol25
// give stage 2 SoL's one step from refiner_noise's level, mid's 0.725 by default, high's 0.909375
// or low's 0.5, to 0, and deterministic sampling at auto, a given schedule or sampler winning, a
// schedule given beside refiner_noise refused, and stage 2's sparse attention resolves over that
// step; the receipts' sources name each stage's, and the preset and its level are recorded. Its
// options layer as any other's and keep their values while the refiner is distilled. The distilled
// entry takes no strength in the refiner's stage, and one set to more is refused; one stage,
// generated keyframes and an HDR run are refused with either. Its text is a named station, the
// prompt encoded again at auto on a run of the other generation than the refiner's, else the run's
// own. Adapters in its stage, and the run's own text for a refiner of the other generation, each
// warn. A draft and a decode restart run no refiner's stage; a restart's locks free the refiner at
// stage 2 and lock it at decode, comparing schedules and samplers as they resolve. Stage 2's AdaIN
// factor is 1 unless given, whatever runs the stage, refused outside 0 to 1 and for one
// stage, and locked at a decode restart as it resolves. Stage 2's audio is frozen with a refiner
// and refined without one at auto, any mode for either when given, off its recipe with a warning
// as refined with a refiner and isolated without, refused by text to audio but at auto, kept by
// one stage, and locked at a decode restart as it resolves.
#include "config/ltx2/refiner.hpp"

#include <string>
#include <string_view>
#include <vector>

#include "cli/generate_arguments.hpp"
#include "config/generate_config.hpp"
#include "config/ltx2/binding.hpp"
#include "config/ltx2/stage_locks.hpp"
#include "config/model.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/ltx2/refiner.hpp"
#include "kinomtl/sampling.hpp"
#include "kinomtl/text/toml.hpp"
#include "kinomtl/text/value.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using RefinerKind = ltx2::RefinerKind;

config::ltx2::GenerateOptions bound(std::vector<std::string_view> arguments) {
    return config::ltx2::bind_options(cli::compose_generate(arguments));
}

std::string refusal(std::vector<std::string_view> arguments) {
    return test::thrown([&] { bound(std::move(arguments)); });
}

text::Value values(const std::string& toml) {
    return text::from_toml(text::parse_toml("model_generation = \"2.5\"\n" + toml));
}

void recipe() {
    const std::vector<double> sol = {0.725, 0.0};
    for (const auto& [name, kind] :
         {std::pair{"sol23", RefinerKind::sol23}, std::pair{"sol25", RefinerKind::sol25}}) {
        const auto refined = bound({"--refiner", name, "--stage2-sparse-attention", "1"});
        KINOMTL_EXPECT(refined.refiner.kind == kind && refined.stage2_sigmas == sol &&
                           refined.stage2_recipe_sampler == Sampler::euler &&
                           !refined.stage1_recipe_sampler && refined.stage1_sigmas.empty() &&
                           refined.stage2_sparse_attention.taus.size() == 1,
                       std::string("refiner ") + name +
                           ": stage 2's one step, deterministic at auto, sparse attention over "
                           "the one step; stage 1 untouched");
        KINOMTL_EXPECT(config::ltx2::stage_sampler(refined, 2, ltx2::ModelGeneration::ltx25) ==
                               Sampler::euler &&
                           config::ltx2::stage_sampler(refined, 2, ltx2::ModelGeneration::ltx23) ==
                               Sampler::euler,
                       std::string(name) + ": deterministic on either generation");
    }
    // The noise ladder, each level one step to 0, for either refiner, and a number; a schedule
    // given beside one is refused, as both name stage 2's schedule; and it is recorded with its
    // level.
    for (const auto& [name, level] :
         {std::pair{"high", 0.909375}, std::pair{"upper", 0.825}, std::pair{"mid", 0.725},
          std::pair{"low", 0.5}, std::pair{"0.8", 0.8}, std::pair{"1", 1.0}}) {
        for (const char* refiner : {"sol23", "sol25"}) {
            const auto noised = bound({"--refiner", refiner, "--refiner-noise", name});
            KINOMTL_EXPECT(
                noised.stage2_sigmas == (std::vector<double>{level, 0.0}) && noised.refiner.noise &&
                    noised.refiner.noise->level == level &&
                    (noised.refiner.noise->name == name || noised.refiner.noise->name.empty()),
                std::string(refiner) + " at refiner noise " + name);
        }
    }
    for (const char* refused : {"0", "1.5", "-0.5", "loud", "auto5"}) {
        KINOMTL_EXPECT(
            refusal({"--refiner", "sol23", "--refiner-noise", refused}).contains("noise takes"),
            std::string("refiner noise ") + refused + " is refused");
    }
    KINOMTL_EXPECT(
        refusal({"--refiner", "sol25", "--refiner-noise", "high", "--stage2-sigmas", "0.5,0"})
            .contains("refiner_noise and stage2_sigmas both set refiner sol25's schedule"),
        "refiner_noise beside stage2_sigmas is refused");
    const text::Value high =
        config::ltx2::refiner_noise_record(values("refiner = \"sol25\"\nrefiner_noise = \"high\""));
    const text::Value number =
        config::ltx2::refiner_noise_record(values("refiner = \"sol25\"\nrefiner_noise = 0.8"));
    KINOMTL_EXPECT(high.find("preset")->as_string() == "high" &&
                       high.find("given")->as_string() == "high" &&
                       high.find("level")->as_real() == 0.909375 &&
                       number.find("preset")->is(text::Value::Kind::null) &&
                       number.find("level")->as_real() == 0.8 &&
                       config::ltx2::refiner_noise_record(values("refiner = \"sol23\""))
                               .find("preset")
                               ->as_string() == "mid" &&
                       config::ltx2::refiner_noise_record(values("refiner = \"sol23\""))
                               .find("given")
                               ->as_string() == "auto" &&
                       config::ltx2::refiner_noise_record(values("refiner = \"sol25-adapter\""))
                               .find("preset")
                               ->as_string() == "high" &&
                       config::ltx2::refiner_noise_record(
                           values("refiner = \"sol23\"\nstage2_sigmas = [0.5, 0]"))
                           .is(text::Value::Kind::null) &&
                       config::ltx2::refiner_noise_record(values("")).is(text::Value::Kind::null),
                   "the preset and its level recorded, none for a given schedule or distilled");
    const auto given = bound({"--refiner", "sol25", "--stage2-sigmas", "0.909375,0.725,0",
                              "--stage2-sampler", "ancestral"});
    KINOMTL_EXPECT(given.stage2_sigmas == (std::vector<double>{0.909375, 0.725, 0.0}) &&
                       !given.refiner.noise &&
                       config::ltx2::stage_sampler(given, 2, ltx2::ModelGeneration::ltx25) ==
                           Sampler::ancestral,
                   "a given schedule and sampler win");
    const auto plain = bound({});
    KINOMTL_EXPECT(plain.refiner.kind == RefinerKind::distilled && plain.stage2_sigmas.empty() &&
                       !plain.stage2_recipe_sampler,
                   "distilled by default: the distilled schedule, the generation's sampler");
    KINOMTL_EXPECT(refusal({"--refiner", "best"}).contains("refiner") &&
                       refusal({"--refiner", "sol"}).contains("refiner"),
                   "an unknown refiner is refused, the former sol among them");

    KINOMTL_EXPECT(
        config::ltx2::sigma_source(values("refiner = \"sol23\""), 2) == "refiner-noise" &&
            config::ltx2::sigma_source(values("refiner = \"sol25\"\nrefiner_noise = \"low\""), 2) ==
                "refiner-noise" &&
            config::ltx2::sigma_source(values("refiner = \"sol23\""), 1) == "distilled-literal" &&
            config::ltx2::sigma_source(values("refiner = \"sol25\"\nstage2_sigmas = [0.5, 0]"),
                                       2) == "explicit" &&
            config::ltx2::sigma_source(values("draft_steps = 2"), 1) == "draft-steps" &&
            config::ltx2::sigma_source(values("draft_steps = 4"), 1) == "draft-steps" &&
            config::ltx2::sigma_source(values("draft_steps = 8"), 1) == "distilled-literal" &&
            config::ltx2::sigma_source(values("refiner_steps = 1"), 2) == "refiner-noise" &&
            config::ltx2::sigma_source(values("refiner = \"sol25-adapter\""), 2) == "refiner-noise",
        "each stage's sigma source");
}

void options_and_text() {
    const auto kept = bound({"--refiner-path", "~/sol/transformer", "--refiner-text", "run",
                             "--refiner-text-conditioning", "t.safetensors", "--refiner-noise",
                             "high", "--stage2-sigmas", "0.5,0"});
    KINOMTL_EXPECT(kept.refiner.kind == RefinerKind::distilled && !kept.refiner.recipe_text &&
                       kept.refiner.path.filename() == "transformer" &&
                       !kept.refiner.path.string().starts_with("~") &&
                       kept.refiner.text_conditioning == "t.safetensors" && !kept.refiner.noise &&
                       kept.stage2_sigmas == (std::vector<double>{0.5, 0.0}),
                   "the refiner's options kept, ~ expanded, without effect while distilled, the "
                   "noise preset beside a schedule among them");
    using Source = config::ltx2::RefinerTextSource;
    const auto source = [](std::string_view refiner, std::vector<std::string_view> arguments,
                           ltx2::ModelGeneration generation) {
        arguments.insert(arguments.begin(), {"--refiner", refiner});
        return config::ltx2::refiner_text_source(bound(arguments), generation);
    };
    const auto ltx25 = ltx2::ModelGeneration::ltx25;
    const auto ltx23 = ltx2::ModelGeneration::ltx23;
    KINOMTL_EXPECT(
        source("sol23", {}, ltx25) == Source::encoded &&
            source("sol23", {}, ltx23) == Source::run &&
            source("sol23", {"--refiner-text", "run"}, ltx25) == Source::run &&
            source("sol23", {"--refiner-text-conditioning", "t.safetensors"}, ltx25) ==
                Source::station &&
            source("sol23",
                   {"--refiner-text", "run", "--refiner-text-conditioning", "t.safetensors"},
                   ltx23) == Source::station,
        "sol23: auto encodes again on LTX-2.5 and takes the run's own on LTX-2.3; run takes "
        "the run's own; a station wins over both");
    KINOMTL_EXPECT(source("sol25", {}, ltx23) == Source::encoded &&
                       source("sol25", {}, ltx25) == Source::run &&
                       source("sol25", {"--refiner-text", "run"}, ltx23) == Source::run &&
                       source("sol25", {"--refiner-text-conditioning", "t.safetensors"}, ltx23) ==
                           Source::station,
                   "sol25: auto encodes again on LTX-2.3 and takes the run's own on LTX-2.5");
    KINOMTL_EXPECT(config::ltx2::refiner_text_source_name(Source::encoded) == "encoded",
                   "the text sources named as the run log records them");
    // The run log's refiner records its audio as its stage runs it, isolated without audio.
    const ltx2::RefinerFiles files25{.generation = ltx2::ModelGeneration::ltx25};
    const auto audio_of = [&](std::vector<std::string_view> arguments) {
        return config::ltx2::refiner_report(bound(std::move(arguments)), files25,
                                            ltx2::ModelGeneration::ltx25, nullptr)
            .find("audio")
            ->as_string();
    };
    KINOMTL_EXPECT(
        audio_of({"--refiner", "sol25"}) == "frozen" &&
            audio_of({"--refiner", "sol25", "--refiner-audio", "isolated"}) == "isolated" &&
            audio_of({"--refiner", "sol25", "--refiner-audio", "refined"}) == "refined" &&
            audio_of({"--refiner", "sol25", "--no-generate-audio"}) == "isolated",
        "the run log's refiner records its audio as its stage runs it");
}

// --refiner-audio, the run's audio in stage 2 whatever runs it: auto resolves to frozen with a
// refiner and refined for the distilled stage 2; a given mode is kept for either; another value is
// refused. Refined with a refiner and isolated without one warn, once a stage 2 with audio runs;
// a draft, one stage, a decode restart and a run without audio warn nothing. Text to audio refuses
// a mode other than auto. A decode restart compares the mode as it resolves; a stage-2 restart may
// change it.
void stage2_audio() {
    using ltx2::RefinerAudio;
    const auto mode = [](std::vector<std::string_view> arguments) {
        return config::ltx2::refiner_audio(bound(std::move(arguments)));
    };
    KINOMTL_EXPECT(
        mode({}) == RefinerAudio::refined && mode({"--refiner", "sol23"}) == RefinerAudio::frozen &&
            mode({"--refiner", "sol25", "--refiner-audio", "auto"}) == RefinerAudio::frozen &&
            !bound({"--refiner", "sol25"}).refiner.audio,
        "auto: refined for the distilled stage 2, frozen with a refiner");
    for (const auto& [name, given] :
         {std::pair{"frozen", RefinerAudio::frozen}, std::pair{"refined", RefinerAudio::refined},
          std::pair{"isolated", RefinerAudio::isolated}}) {
        KINOMTL_EXPECT(mode({"--refiner-audio", name}) == given &&
                           mode({"--refiner", "sol25", "--refiner-audio", name}) == given,
                       std::string(name) + " for either stage 2");
    }
    KINOMTL_EXPECT(
        refusal({"--refiner-audio", "both"}).contains("takes auto, frozen, refined or isolated"),
        "another value is refused");
    // The warnings, once a stage 2 with audio runs.
    const auto warning = [](std::vector<std::string_view> arguments) {
        auto options = bound(std::move(arguments));
        config::ltx2::resolve_stages(options, ltx2::ModelGeneration::ltx25);
        return config::ltx2::refiner_audio_warning(options).value_or("");
    };
    KINOMTL_EXPECT(
        warning({"--refiner", "sol25", "--refiner-audio", "refined"})
                .contains("NVIDIA's recipe refines the video alone") &&
            warning({"--refiner-audio", "isolated"}).contains("without the audio it plays with"),
        "refined with a refiner and isolated without one are off their recipes");
    KINOMTL_EXPECT(warning({}).empty() && warning({"--refiner-audio", "frozen"}).empty() &&
                       warning({"--refiner-audio", "refined"}).empty() &&
                       warning({"--refiner", "sol23"}).empty() &&
                       warning({"--refiner", "sol23", "--refiner-audio", "isolated"}).empty(),
                   "the rest warn nothing: the distilled stage 2 frozen or refined, a refiner "
                   "frozen or isolated");
    KINOMTL_EXPECT(warning({"--refiner-audio", "isolated", "--stop-after", "stage-1"}).empty() &&
                       warning({"--refiner-audio", "isolated", "--stages", "1"}).empty() &&
                       warning({"--refiner-audio", "isolated", "--no-generate-audio"}).empty(),
                   "a draft, one stage and a run without audio warn nothing");
    // One stage keeps it, as it keeps stage 2's sampler and schedule, for a stage-2 restart.
    KINOMTL_EXPECT(bound({"--stages", "1", "--refiner-audio", "frozen"}).refiner.audio ==
                           RefinerAudio::frozen &&
                       bound({"--stages", "1", "--stage2-sampler", "ancestral"}).stage2_sampler ==
                           config::ltx2::StageSampler::ancestral,
                   "one stage keeps stage 2's audio, as it keeps its sampler");
    const std::string frozen_t2a = refusal({"--no-generate-video", "--refiner-audio", "frozen"});
    const std::string auto_t2a = refusal({"--no-generate-video", "--refiner-audio", "auto"});
    KINOMTL_EXPECT(frozen_t2a.contains("refiner_audio sets stage 2's audio") && auto_t2a == "none",
                   "text to audio refuses a stage-2 audio other than auto: [" + frozen_t2a + "] [" +
                       auto_t2a + "]");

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
    KINOMTL_EXPECT(
        refused("refiner_audio = \"frozen\"", "", "decode")
                .contains("refiner_audio belongs to an earlier stage") &&
            refused("refiner_audio = \"refined\"", "", "decode").empty() &&
            refused("refiner = \"sol25\"\nrefiner_audio = \"frozen\"", "refiner = \"sol25\"",
                    "decode")
                .empty() &&
            refused("refiner_audio = \"frozen\"", "", "stage-2").empty(),
        "a decode restart keeps stage 2's audio as it resolves, which a stage-2 restart may "
        "change");
}

void runs_and_warnings() {
    KINOMTL_EXPECT(
        config::ltx2::refiner_runs(bound({"--refiner", "sol23"})) &&
            config::ltx2::refiner_runs(bound({"--refiner", "sol25"})) &&
            !config::ltx2::refiner_runs(bound({"--refiner", "sol25", "--stop-after", "stage-1"})) &&
            !config::ltx2::refiner_runs(bound({})),
        "a whole run runs the refiner's stage; a draft and a distilled run do not");
    const ltx2::RefinerFiles sol{.generation = ltx2::ModelGeneration::ltx23};
    const ltx2::RefinerFiles sol25{.generation = ltx2::ModelGeneration::ltx25};
    const ltx2::ModelFiles run25{.generation = ltx2::ModelGeneration::ltx25};
    const ltx2::ModelFiles run23{.generation = ltx2::ModelGeneration::ltx23};
    KINOMTL_EXPECT(
        config::ltx2::refiner_warnings(bound({"--refiner", "sol23"}), run25, sol).empty() &&
            config::ltx2::refiner_warnings(bound({"--refiner", "sol23"}), run23, sol).empty() &&
            config::ltx2::refiner_warnings(bound({"--refiner", "sol25"}), run25, sol25).empty() &&
            config::ltx2::refiner_warnings(bound({"--refiner", "sol25"}), run23, sol25).empty(),
        "the recipe warns nothing");
    const auto adapted = config::ltx2::refiner_warnings(
        bound({"--refiner", "sol23", "--adapter", "a.safetensors:0.5", "--adapter",
               "b.safetensors:1:0", "--adapter", "c.safetensors"}),
        run25, sol);
    KINOMTL_EXPECT(adapted.size() == 1 && adapted[0].contains("applies 2 adapters") &&
                       adapted[0].contains("without adapters") &&
                       adapted[0].contains("made for LTX-2.5, the run's generation"),
                   "adapters in the refiner's stage warn once, counting those that apply there: " +
                       (adapted.empty() ? std::string() : adapted[0]));
    const auto same = config::ltx2::refiner_warnings(
        bound({"--refiner", "sol25", "--adapter", "a.safetensors"}), run25, sol25);
    KINOMTL_EXPECT(same.size() == 1 && !same[0].contains("made for"),
                   "an adapter of the refiner's generation warns without the generation clause");
    const auto run_text = config::ltx2::refiner_warnings(
        bound({"--refiner", "sol23", "--refiner-text", "run"}), run25, sol);
    KINOMTL_EXPECT(run_text.size() == 1 && run_text[0].contains("run's own LTX-2.5 text") &&
                       run_text[0].contains("Gemma 3 and LTX-2.3's connectors"),
                   "the run's own LTX-2.5 text for sol23 warns");
    const auto run_text23 = config::ltx2::refiner_warnings(
        bound({"--refiner", "sol25", "--refiner-text", "run"}), run23, sol25);
    KINOMTL_EXPECT(run_text23.size() == 1 && run_text23[0].contains("run's own LTX-2.3 text") &&
                       run_text23[0].contains("Gemma 4 and LTX-2.5's connectors") &&
                       run_text23[0].contains("follows LTX-2.3's text poorly"),
                   "the run's own LTX-2.3 text for sol25 warns");
    KINOMTL_EXPECT(
        config::ltx2::refiner_warnings(bound({"--refiner", "sol23", "--refiner-text", "run"}),
                                       run23, sol)
                .empty() &&
            config::ltx2::refiner_warnings(bound({"--refiner", "sol25", "--refiner-text", "run"}),
                                           run25, sol25)
                .empty() &&
            config::ltx2::refiner_warnings(
                bound({"--refiner", "sol25", "--refiner-text-conditioning", "t"}), run23, sol25)
                .empty(),
        "the run's own text of the refiner's generation is the recipe's, and a "
        "station warns nothing");
}

void distilled_and_refusals() {
    const auto distilled = bound({"--refiner", "sol25", "--adapter-distilled", "true"});
    KINOMTL_EXPECT(
        distilled.distilled &&
            distilled.adapters[distilled.distilled->index].strength_for_stage(2) == 0.0 &&
            !distilled.adapters[distilled.distilled->index].stage1_strength,
        "the distilled entry is out of the refiner's stage, its stage 1 its own");
    const auto common =
        bound({"--refiner", "sol23", "--adapter-distilled", "true", "--adapter-strength", "0.7"});
    KINOMTL_EXPECT(common.adapters[0].strength_for_stage(1) == 0.7 &&
                       common.adapters[0].strength_for_stage(2) == 0.0,
                   "a common strength does not reach the refiner's stage");
    KINOMTL_EXPECT(bound({"--refiner", "sol23", "--adapter-distilled", "true",
                          "--adapter-stage2-strength", "0"})
                           .adapters[0]
                           .strength_for_stage(2) == 0.0,
                   "a stage-2 strength of 0 is allowed");
    KINOMTL_EXPECT(refusal({"--refiner", "sol25", "--adapter-distilled", "true",
                            "--adapter-stage2-strength", "0.5"})
                       .contains("refiner sol25 replaces in stage 2"),
                   "a distilled stage-2 strength is refused with the refiner");
    KINOMTL_EXPECT(bound({"--adapter-distilled", "true", "--adapter-stage2-strength", "0.5"})
                           .adapters[0]
                           .strength_for_stage(2) == 0.5,
                   "and kept without it");
    for (const char* name : {"sol23", "sol25"}) {
        KINOMTL_EXPECT(refusal({"--refiner", name, "--stages", "1"}).contains("runs no stage 2"),
                       std::string(name) + ": one stage is refused");
        KINOMTL_EXPECT(refusal({"--refiner", name, "--generated-keyframes", "1"})
                           .contains("refiner " + std::string(name) + " has no keyframe embedding"),
                       std::string(name) + ": generated keyframes are refused");
        KINOMTL_EXPECT(refusal({"--refiner", name, "--hdr", "ACESCCT", "--image", "a.exr"})
                           .contains("not built for an HDR run"),
                       std::string(name) + ": an HDR run is refused");
    }
}

void restart_locks() {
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
    KINOMTL_EXPECT(refused("refiner = \"sol23\"\nrefiner_text = \"run\"", "", "stage-2").empty(),
                   "a stage-2 restart may refine with the refiner");
    KINOMTL_EXPECT(refused("refiner = \"sol25\"", "refiner = \"sol23\"", "stage-2").empty(),
                   "or with the other refiner");
    KINOMTL_EXPECT(refused("", "refiner = \"sol25\"", "stage-2").empty(),
                   "or refine a refined run again the distilled way");
    KINOMTL_EXPECT(refused("", "refiner = \"sol23\"", "decode")
                           .contains("refiner belongs to an earlier stage") &&
                       refused("refiner = \"sol25\"", "refiner = \"sol23\"", "decode")
                           .contains("refiner belongs to an earlier stage"),
                   "a decode restart keeps the refiner");
    KINOMTL_EXPECT(refused("refiner = \"sol23\"\nstage2_sigmas = [0.725, 0]\n"
                           "stage2_sampler = \"deterministic\"",
                           "refiner = \"sol23\"", "decode")
                       .empty(),
                   "the refiner's schedule and sampler written out are no change");
    KINOMTL_EXPECT(
        refused("refiner = \"sol25\"\nrefiner_noise = \"high\"", "refiner = \"sol25\"", "decode")
                .contains("refiner_noise belongs to an earlier stage") &&
            refused("refiner = \"sol25\"\nrefiner_noise = \"high\"", "refiner = \"sol25\"",
                    "stage-2")
                .empty() &&
            refused("refiner = \"sol25\"\nrefiner_noise = \"mid\"", "refiner = \"sol25\"", "decode")
                .empty(),
        "a decode restart keeps the noise preset, which a stage-2 restart may change");
    KINOMTL_EXPECT(
        refused("refiner = \"sol25\"\nrefiner_audio = \"isolated\"", "refiner = \"sol25\"",
                "decode")
                .contains("refiner_audio belongs to an earlier stage") &&
            refused("refiner = \"sol25\"\nrefiner_audio = \"isolated\"", "refiner = \"sol25\"",
                    "stage-2")
                .empty(),
        "a decode restart keeps the refiner's audio, which a stage-2 restart may change");
    KINOMTL_EXPECT(
        refused("refiner = \"sol25\"\nadapters = [{distilled = true}]",
                "refiner = \"sol25\"\nadapters = [{distilled = true, stage2_strength = 0}]",
                "decode")
            .empty(),
        "the distilled entry is out of the refiner's stage either way");
}

// --adain, stage 2's restyle of its upscaled latent: 1 when unset, whatever runs stage 2, the
// given factor otherwise, past 1 too, or auto; outside 0 to 4, or given to a run of one stage, it
// is refused, at the configuration or once an LTX-2.5 conversion's one stage resolves; a draft
// keeps it. A decode restart locks it as it resolves; a stage-2 restart may change it.
void adain() {
    const auto factor = [](std::vector<std::string_view> arguments, double expected, bool given) {
        const auto options = bound(std::move(arguments));
        return options.adain.factor == expected && !options.adain.automatic &&
               options.adain.given.empty() != given;
    };
    KINOMTL_EXPECT(factor({}, 1.0, false) && factor({"--refiner", "sol23"}, 1.0, false) &&
                       factor({"--refiner", "sol25"}, 1.0, false) &&
                       factor({"--adain", "0.5"}, 0.5, true) &&
                       factor({"--adain", "3"}, 3.0, true) &&
                       factor({"--refiner", "sol25", "--adain", "0"}, 0.0, true) &&
                       factor({"--adain", "1", "--stop-after", "stage-1"}, 1.0, true) &&
                       bound({"--adain", "auto"}).adain.automatic,
                   "unset, 1 whatever runs stage 2; given, the factor or auto, a draft's kept");
    KINOMTL_EXPECT(refusal({"--adain", "4.5"}).contains("adain") &&
                       refusal({"--adain", "-0.25"}).contains("adain"),
                   "a factor outside 0 to 4 is refused");
    KINOMTL_EXPECT(refusal({"--stages", "1", "--adain", "0"}).contains("stages 1 runs no upscale"),
                   "a factor given to one stage is refused");
    auto conversion =
        bound({"--hdr", "ACESCCT", "--hdr-reference", "reference.mov", "--adain", "0.5"});
    KINOMTL_EXPECT(test::thrown([&] {
                       config::ltx2::resolve_stages(conversion, ltx2::ModelGeneration::ltx25);
                   }).contains("one stage has no upscale"),
                   "and once an LTX-2.5 conversion's one stage resolves");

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
    KINOMTL_EXPECT(
        refused("adain = 0.5", "", "decode").contains("adain belongs to an earlier stage") &&
            refused("refiner = \"sol25\"\nadain = 1.0", "refiner = \"sol25\"", "decode").empty() &&
            refused("adain = 1.0", "", "decode").empty() &&
            refused("adain = 0.5", "", "stage-2").empty() &&
            refused("adain = \"auto\"", "adain = 1.0", "decode")
                .contains("adain belongs to an earlier stage") &&
            refused("adain = \"auto\"", "adain = \"auto\"", "decode").empty(),
        "a decode restart keeps the factor, or auto, as it resolves; a stage-2 restart may "
        "change it");
}

}  // namespace

int main() {
    return test::run("refiner", [] {
        recipe();
        adain();
        options_and_text();
        stage2_audio();
        runs_and_warnings();
        distilled_and_refusals();
        restart_locks();
    });
}
