// The adapters KinoMTL knows by keyword (config/ltx2/known_adapters.hpp), from the data file
// built in: each one's repository, files and sizes, generation and base, own terms and stage
// strengths, and the values --draft and --refiner name it by, a refiner's with its auto level;
// the values those options take beside their built-in ones are exactly the data file's. A data
// file is refused for an unknown key, a level off the ladder, a draft or refiner value that is a
// built-in one or another adapter's, and a refiner without its level. A file is a known adapter's
// by its file name, a PEFT export's generic one only at its repository path. A keyword names an
// adapter, its largest size found or KEYWORD-SIZE one size. Its file is found beside the named
// model files before the repository's cached main snapshot, the largest size first for a keyword
// without one, the first file before its copy; a named size must be found; one not found is
// refused with the exact download command, a PEFT export's with its adapter_config.json. A PEFT
// export found through the snapshot reads the configuration beside it, so OmniNFT's runs at scale
// 2 at strength 1, which its blob alone would not. An adapter off its generation or its base
// model warns.
#include "config/ltx2/known_adapters.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

#include "config/model.hpp"
#include "engine/adapters/configuration.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/files.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;
using config::ltx2::KnownChoice;

constexpr const char* kRevision = "6918de6478ca60ef1077935d3fba0f95ec0443a5";

// A repository's main snapshot under `home`, its refs/main naming it.
fs::path snapshot(const fs::path& home, const std::string& repo) {
    std::string folder = "models--" + repo;
    folder.replace(folder.find('/'), 1, "--");
    const fs::path cache = home / "hub" / folder;
    fs::create_directories(cache / "snapshots" / kRevision);
    fs::create_directories(cache / "refs");
    std::ofstream(cache / "refs" / "main") << kRevision;
    return cache / "snapshots" / kRevision;
}

// A file of one byte, its folders made first.
void touch(const fs::path& path) {
    fs::create_directories(path.parent_path());
    test::touch(path);
}

// Whether two paths name one file, and by the same file name, a link not taken for its target.
bool same(const fs::path& a, const fs::path& b) {
    std::error_code error;
    return a.filename() == b.filename() && fs::equivalent(a, b, error);
}

KnownChoice choice(std::string_view keyword) {
    const auto found = config::ltx2::known_choice(keyword);
    KINOMTL_EXPECT(found.has_value(), std::string(keyword) + " is a known keyword");
    return *found;
}

void catalog() {
    const auto adapters = config::ltx2::known_adapters();
    std::vector<std::string> keywords;
    for (const config::ltx2::KnownAdapter& adapter : adapters) {
        keywords.push_back(adapter.keyword);
    }
    KINOMTL_EXPECT(keywords == (std::vector<std::string>{"sol25", "lv-2step", "lv-1step",
                                                         "evoworld", "omninft"}),
                   "the known adapters, in the file's order");
    const config::ltx2::KnownAdapter& sol = *choice("sol25").adapter;
    KINOMTL_EXPECT(sol.repo == "dmlsrc/LTX-2.5-Distilled-SoL-Refiner-LoRA" &&
                       sol.sizes.size() == 3 && sol.sizes[0].label == "4gb" &&
                       sol.sizes[2].files ==
                           std::vector<std::string>{
                               "sol-h3-ltx25-distilled-1gb-video-only-fp16.safetensors"} &&
                       sol.generation == ltx2::ModelGeneration::ltx25 &&
                       sol.base == config::ltx2::AdapterBase::distilled && sol.exclude.empty() &&
                       sol.draft == "sol25-adapter" && sol.refiner == "sol25-adapter" &&
                       sol.refiner_noise == "high",
                   "sol25: three sizes, largest first, video only already, drafting and "
                   "refining as sol25-adapter, from high");
    const config::ltx2::KnownAdapter& two = *choice("lv-2step").adapter;
    const config::ltx2::KnownAdapter& one = *choice("lv-1step").adapter;
    const std::vector<std::string> picture = {"audio", "video_to_audio_attn"};
    KINOMTL_EXPECT(
        two.repo == one.repo && two.sizes.size() == 1 && two.sizes[0].files.size() == 2 &&
            two.sizes[0].files[1].ends_with("_comfyui.safetensors") && two.exclude == picture &&
            one.exclude == picture && two.stage2_strength == 0.0 && !two.stage1_strength &&
            one.stage1_strength == 0.0 && !one.stage2_strength && two.draft == "lv-2step" &&
            two.refiner.empty() && one.draft.empty() && one.refiner == "lv-1step" &&
            one.refiner_noise == "high",
        "lvladikov's two: their picture side alone, each in its own stage, the two-step one "
        "drafting as lv-2step, the one-step one refining as lv-1step from high");
    KINOMTL_EXPECT(
        choice("evoworld").adapter->base == config::ltx2::AdapterBase::dev_distilled &&
            choice("evoworld").adapter->sizes[0].files ==
                std::vector<std::string>{"weights/evoworld_lora.safetensors"} &&
            choice("omninft").adapter->base == config::ltx2::AdapterBase::dev &&
            choice("omninft").adapter->generation == ltx2::ModelGeneration::ltx23,
        "EvoWorld's on LTX-2.5 dev with the distilled adapter, OmniNFT's on LTX-2.3 dev");
    KINOMTL_EXPECT(choice("sol25").size.empty() && choice("sol25-2gb").size == "2gb" &&
                       !config::ltx2::known_choice("sol25-8gb") &&
                       !config::ltx2::known_choice("LV-2STEP") &&
                       config::ltx2::known_keywords().size() == 8,
                   "a keyword alone, or with one of its sizes");
    KINOMTL_EXPECT(config::ltx2::known_draft_adapter("sol25-adapter") == &sol &&
                       config::ltx2::known_refiner_adapter("sol25-adapter") == &sol &&
                       config::ltx2::known_draft_adapter("lv-2step") == &two &&
                       config::ltx2::known_refiner_adapter("lv-2step") == nullptr &&
                       config::ltx2::known_draft_adapter("sol25") == nullptr &&
                       config::ltx2::known_draft_adapter("distilled") == nullptr,
                   "the values --draft and --refiner name adapters by");
    KINOMTL_EXPECT(config::ltx2::known_refiner_adapter("lv-1step") == &one &&
                       config::ltx2::known_draft_adapter("lv-1step") == nullptr,
                   "--refiner names lvladikov's one-step adapter lv-1step, and --draft does not");
    // The values --draft and --refiner take beside the built-in ones are the data file's.
    const config::Model& model = config::model_named("ltx2");
    for (const auto& [option, built_in] :
         {std::pair{"draft", std::vector<std::string>{"distilled"}},
          std::pair{"refiner", std::vector<std::string>{"distilled", "sol23", "sol25"}}}) {
        std::vector<std::string> named;
        for (const std::string& value : model.find_field(option)->choices) {
            if (!std::ranges::contains(built_in, value)) {
                named.push_back(value);
            }
        }
        std::vector<std::string> expected;
        for (const config::ltx2::KnownAdapter& adapter : adapters) {
            const std::string& value =
                std::string_view(option) == "draft" ? adapter.draft : adapter.refiner;
            if (!value.empty()) {
                expected.push_back(value);
            }
        }
        std::ranges::sort(named);
        std::ranges::sort(expected);
        KINOMTL_EXPECT(named == expected, std::string(option) +
                                              " names every adapter the data file gives it and "
                                              "nothing else");
    }
}

// A file is a known adapter's by its file name, wherever it sits, a copy or a size of it too; a
// PEFT export's adapter_model.safetensors, which names every export, only at its repository path.
void files_of() {
    const auto of = [](const char* path) { return config::ltx2::known_adapter_of_file(path); };
    KINOMTL_EXPECT(of("/x/ltx25_stage2_distill_1step_rank_128_lora.safetensors") ==
                           choice("lv-1step").adapter &&
                       of("loras/ltx25_stage2_distill_1step_rank_128_lora_comfyui.safetensors") ==
                           choice("lv-1step").adapter &&
                       of("/y/sol-h3-ltx25-distilled-1gb-video-only-fp16.safetensors") ==
                           choice("sol25").adapter &&
                       of("/z/evoworld_lora.safetensors") == choice("evoworld").adapter,
                   "a known adapter's file by its name, its copy and each size among them");
    KINOMTL_EXPECT(
        of("/hf/LTX-2.3-RL-Lora/adapter_model.safetensors") == choice("omninft").adapter &&
            of("/other/adapter_model.safetensors") == nullptr &&
            of("/x/mine.safetensors") == nullptr,
        "a PEFT export's generic name only at its repository path; any other file none");
}

// A data file read as the built-in one is: each refusal names the entry and the key.
void data_file() {
    const auto read = [](std::string_view entry) {
        return test::thrown([&] {
            config::ltx2::read_known_adapters(
                R"({"adapters": [{"keyword": "x", "title": "X", "repo": "o/x", "generation": "2.5",
                   "files": ["x.safetensors"])" +
                    std::string(entry) + "}]}",
                "adapters.json");
        });
    };
    KINOMTL_EXPECT(
        read("") == "none" &&
            read(R"(, "draft": "x-draft", "refiner": "x-refine", "refiner_noise": "upper")") ==
                "none",
        "an adapter, and one that drafts and refines from a ladder level");
    const std::string level = read(R"(, "refiner": "x-refine", "refiner_noise": "loud")");
    KINOMTL_EXPECT(level.contains("adapters.json, adapters[0], x, refiner_noise: not a level: "
                                  "high, upper, mid or low"),
                   "a level off the ladder: " + level);
    KINOMTL_EXPECT(
        read(R"(, "refiner": "x-refine")").contains("needs refiner_noise") &&
            read(R"(, "refiner_noise": "high")").contains("takes no refiner_noise") &&
            read(R"(, "draft": "distilled")").contains("draft: not a value of its own") &&
            read(R"(, "refiner": "sol23", "refiner_noise": "mid")")
                .contains("refiner: not a value of its own") &&
            read(R"(, "refines": "x")").contains("unknown key \"refines\""),
        "a refiner without its level, a level without a refiner, a built-in value, "
        "and an unknown key");
    const std::string twice = test::thrown([] {
        config::ltx2::read_known_adapters(
            R"({"adapters": [
                {"keyword": "a", "title": "A", "repo": "o/a", "generation": "2.5",
                 "files": ["a.safetensors"], "draft": "same"},
                {"keyword": "b", "title": "B", "repo": "o/b", "generation": "2.5",
                 "files": ["b.safetensors"], "draft": "same"}]})",
            "adapters.json");
    });
    KINOMTL_EXPECT(twice.contains("the draft same names two adapters"),
                   "one draft value, two adapters: " + twice);
}

// The largest size found for a keyword without one; a named size must be found; beside the named
// model files before the cache; the first file before its copy; not found, the download command.
void lookup(const fs::path& base) {
    const fs::path home = base / "hf";
    const ltx2::ModelFileRequest request{.hf_home = home};
    const auto found = [&](std::string_view keyword, const ltx2::ModelFileRequest& r) {
        return config::ltx2::find_known_adapter(choice(keyword), r,
                                                "--adapter " + std::string(keyword));
    };
    const auto refusal = [&](std::string_view keyword) {
        return test::thrown([&] { found(keyword, request); });
    };
    const std::string none = refusal("sol25");
    KINOMTL_EXPECT(none.contains("--adapter sol25: the SoL refiner adapter for LTX-2.5, in none "
                                 "of its sizes (4gb, 2gb, 1gb), was not found") &&
                       none.contains("`hf download dmlsrc/LTX-2.5-Distilled-SoL-Refiner-LoRA "
                                     "sol-h3-ltx25-distilled-4gb-video-only-fp16.safetensors`"),
                   "none found: where it looked, and the largest size's download command: " + none);
    const fs::path sol = snapshot(home, "dmlsrc/LTX-2.5-Distilled-SoL-Refiner-LoRA");
    touch(sol / "sol-h3-ltx25-distilled-1gb-video-only-fp16.safetensors");
    touch(sol / "sol-h3-ltx25-distilled-2gb-video-only-fp16.safetensors");
    config::ltx2::FoundAdapter got = found("sol25", request);
    KINOMTL_EXPECT(same(got.path, sol / "sol-h3-ltx25-distilled-2gb-video-only-fp16.safetensors") &&
                       got.size == "2gb" && got.revision == kRevision,
                   "sol25 alone takes the largest size cached, with the snapshot's revision");
    touch(sol / "sol-h3-ltx25-distilled-4gb-video-only-fp16.safetensors");
    KINOMTL_EXPECT(found("sol25", request).size == "4gb" &&
                       same(found("sol25-1gb", request).path,
                            sol / "sol-h3-ltx25-distilled-1gb-video-only-fp16.safetensors"),
                   "the 4gb file once it is there, and a named size its own");
    fs::remove(sol / "sol-h3-ltx25-distilled-1gb-video-only-fp16.safetensors");
    const std::string missing = refusal("sol25-1gb");
    KINOMTL_EXPECT(missing.contains("its 1gb file, was not found") &&
                       missing.contains("sol-h3-ltx25-distilled-1gb-video-only-fp16.safetensors`"),
                   "a named size must be found, whatever else is: " + missing);
    // Beside --weights-path, in a loras folder, before the cache.
    const fs::path pack = base / "pack";
    touch(pack / "loras" / "sol-h3-ltx25-distilled-2gb-video-only-fp16.safetensors");
    const ltx2::ModelFileRequest beside{.weights = pack, .hf_home = home};
    KINOMTL_EXPECT(
        same(found("sol25-2gb", beside).path,
             pack / "loras" / "sol-h3-ltx25-distilled-2gb-video-only-fp16.safetensors") &&
            found("sol25-2gb", beside).revision.empty() && found("sol25", beside).size == "4gb",
        "a size beside the named files before the cache's; the largest still first");
    // lvladikov's two-step adapter: its ComfyUI copy when the first file is missing.
    const fs::path lv = snapshot(home, "lvladikov/LTX-2.5-Stage1-Distill-2step-LoRA");
    touch(lv / "ltx25_stage1_distill_2step_rank_64_lora_comfyui.safetensors");
    KINOMTL_EXPECT(same(found("lv-2step", request).path,
                        lv / "ltx25_stage1_distill_2step_rank_64_lora_comfyui.safetensors"),
                   "lv-2step's ComfyUI copy");
    touch(lv / "ltx25_stage1_distill_2step_rank_64_lora.safetensors");
    KINOMTL_EXPECT(same(found("lv-2step", request).path,
                        lv / "ltx25_stage1_distill_2step_rank_64_lora.safetensors"),
                   "the first file before its copy");
    const std::string one = refusal("lv-1step");
    KINOMTL_EXPECT(one.contains("`hf download lvladikov/LTX-2.5-Stage1-Distill-2step-LoRA "
                                "ltx25_stage2_distill_1step_rank_128_lora.safetensors`") &&
                       one.contains("or give its file's path instead"),
                   "lv-1step not found: its download command: " + one);
    KINOMTL_EXPECT(config::ltx2::known_download_hint(choice("evoworld")) ==
                       "download it: `hf download Tommy-Bie/EvoWorld "
                       "weights/evoworld_lora.safetensors` (or by hand from "
                       "https://huggingface.co/Tommy-Bie/EvoWorld)",
                   "EvoWorld's download command");
    const std::string omninft = refusal("omninft");
    KINOMTL_EXPECT(omninft.contains("`hf download zghhui/OmniNFT "
                                    "LTX-2.3-RL-Lora/adapter_model.safetensors "
                                    "LTX-2.3-RL-Lora/adapter_config.json`"),
                   "OmniNFT's command fetches the configuration that gives its scale: " + omninft);
}

// OmniNFT is a PEFT export, its adapter_config.json beside it: found through the cache's snapshot,
// whose files link to blobs, its configuration gives scale 2 at strength 1 (alpha 64 over r 32);
// its blob alone has none beside it, and would run at direct strength, half that.
void omninft_scale(const fs::path& base) {
    const fs::path home = base / "hf_omninft";
    const fs::path main = snapshot(home, "zghhui/OmniNFT");
    const fs::path blobs = main.parent_path().parent_path() / "blobs";
    fs::create_directories(blobs);
    const std::string target = "diffusion_model.transformer_blocks.0.attn1.to_q";
    test::write_checkpoint(blobs / "weights",
                           {{target + ".lora_A.weight", runtime::DType::f32, {32, 8}},
                            {target + ".lora_B.weight", runtime::DType::f32, {8, 32}}},
                           7);
    std::ofstream(blobs / "config") << R"({"peft_type": "LORA", "r": 32, "lora_alpha": 64})";
    fs::create_directories(main / "LTX-2.3-RL-Lora");
    fs::create_symlink("../../../blobs/weights",
                       main / "LTX-2.3-RL-Lora" / "adapter_model.safetensors");
    fs::create_symlink("../../../blobs/config", main / "LTX-2.3-RL-Lora" / "adapter_config.json");
    const config::ltx2::FoundAdapter found =
        config::ltx2::find_known_adapter(choice("omninft"), {.hf_home = home}, "--adapter omninft");
    KINOMTL_EXPECT(
        found.path.filename() == "adapter_model.safetensors" && fs::is_symlink(found.path),
        "the snapshot's link, not its blob: " + found.path.string());
    const adapters::LoraSource source = adapters::load_lora_source(found.path);
    KINOMTL_EXPECT(!source.configuration.scale_unknown &&
                       source.configuration.source.ends_with("adapter_config.json") &&
                       source.configuration.intrinsic_scales == std::vector<double>{2.0},
                   "its configuration beside it: scale 2 at strength 1");
    const adapters::LoraSource blob = adapters::load_lora_source(fs::canonical(found.path));
    KINOMTL_EXPECT(blob.configuration.source.empty() &&
                       blob.configuration.intrinsic_scales == std::vector<double>{1.0},
                   "its blob alone: no configuration, direct strength");
}

// Off its generation, or its base model as far as the transformer's file says, an adapter warns.
void warnings() {
    using ltx2::ModelGeneration;
    using ltx2::TransformerKind;
    const auto warned = [](std::string_view keyword, ModelGeneration generation,
                           TransformerKind kind, bool distilled) {
        return config::ltx2::known_adapter_warning(
                   *choice(keyword).adapter, distilled,
                   ltx2::ModelFiles{.generation = generation, .transformer_kind = kind})
            .value_or("");
    };
    const auto ltx25 = ModelGeneration::ltx25;
    const auto ltx23 = ModelGeneration::ltx23;
    KINOMTL_EXPECT(warned("lv-2step", ltx25, TransformerKind::distilled, false).empty() &&
                       warned("lv-2step", ltx25, TransformerKind::dev, true).empty() &&
                       warned("sol25", ltx25, TransformerKind::other, false).empty(),
                   "the distilled model's adapters on it, or on dev with the distilled adapter, "
                   "or on a transformer whose file does not say");
    const std::string ltx23_run = warned("lv-2step", ltx23, TransformerKind::distilled, false);
    KINOMTL_EXPECT(ltx23_run.contains("lv-2step, lvladikov's two-step stage-1 adapter, is off its "
                                      "recipe: this is an LTX-2.3 run;") &&
                       ltx23_run.contains("made for LTX-2.5's distilled transformer, or the dev "
                                          "one with Lightricks' distilled adapter"),
                   "an LTX-2.3 run is off the recipe: " + ltx23_run);
    KINOMTL_EXPECT(warned("sol25", ltx25, TransformerKind::dev, false)
                       .contains("its transformer is the dev one without the distilled adapter"),
                   "and the dev transformer without the distilled adapter");
    KINOMTL_EXPECT(warned("evoworld", ltx25, TransformerKind::dev, true).empty() &&
                       warned("evoworld", ltx25, TransformerKind::distilled, false)
                           .contains("its transformer is the distilled one") &&
                       warned("evoworld", ltx25, TransformerKind::dev, false)
                           .contains("the dev one without the distilled adapter"),
                   "EvoWorld's on dev with the distilled adapter alone");
    KINOMTL_EXPECT(
        warned("omninft", ltx23, TransformerKind::dev, false).empty() &&
            warned("omninft", ltx23, TransformerKind::dev, true).empty() &&
            warned("omninft", ltx23, TransformerKind::distilled, false)
                .contains("made for LTX-2.3's dev transformer") &&
            warned("omninft", ltx25, TransformerKind::dev, true).contains("this is an LTX-2.5 run"),
        "OmniNFT's on LTX-2.3's dev transformer, with or without the distilled adapter");
}

}  // namespace

int main() {
    return test::run("known_adapters", [] {
        const test::TemporaryDirectory directory;
        catalog();
        files_of();
        data_file();
        lookup(directory.path);
        omninft_scale(directory.path);
        warnings();
    });
}
