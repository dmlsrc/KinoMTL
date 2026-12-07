// An HDR conversion's recipe (hdr_recipe.hpp), from the adapters' own headers, each refusal in its
// own words. LTX-2.3's IC-LoRA is the one adapter declaring a nonempty
// hdr_transform, stripped and in any case, which must be logc3, its reference_downscale_factor 1
// when it declares none; LTX-2.5's is the one declaring a reference_downscale_factor, beside which
// any declared hdr_transform must be acescct. A factor reads as Python's int() reads it: stripped,
// a sign, digits with single underscores between them. Then, in this order: the factor 1, no
// exclude or include terms on the IC-LoRA, a reference, the IC-LoRA's strength above 0 in every
// stage the run
// takes, no audio, no generated keyframes and no images. A run that names no text takes the one
// *scene-emb.safetensors beside the IC-LoRA, and is refused when there is none or several; one that
// names text looks for none. Without an adapter that declares it, the IC-LoRA the model files
// found serves at strength 1, an adapter that declares one winning over it, and a missing one is
// refused with where it was looked for and its download. The recipe records its producer, the
// IC-LoRA's place and path, its stage strengths, the stages and LTX-2.5's 30 fps cap on
// its positions' time. A run's stages default to 1 for an LTX-2.5 conversion and 2 otherwise. A
// stage's placements hold the IC-LoRA once, complete: every target placed, and at least one.
#include "kinomtl/ltx2/hdr_recipe.hpp"

#include <cstddef>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "engine/runtime/safetensors.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "tests/support/files.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using ltx2::ModelGeneration;

// An adapter of one small tensor whose header carries `metadata`, at `path`.
std::filesystem::path write_adapter(
    const std::filesystem::path& path,
    const std::map<std::string, std::string, std::less<>>& metadata) {
    const std::vector<float> values = {0.0f, 0.0f};
    runtime::write_safetensors(path, nullptr,
                               std::vector<runtime::TensorData>{
                                   {"diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight",
                                    runtime::DType::f32,
                                    {1, 2},
                                    std::as_bytes(std::span(values))}},
                               metadata);
    return path;
}

ltx2::AdapterSelection selection(const std::filesystem::path& path, double strength = 1.0) {
    ltx2::AdapterSelection out;
    out.path = path;
    out.strength = strength;
    return out;
}

// The run the recipe looks at, a conversion every check admits unless a case changes it.
ltx2::HdrConversionRun conversion_run(ModelGeneration generation,
                                      const std::vector<ltx2::AdapterSelection>& adapters) {
    return {.generation = generation,
            .adapters = adapters,
            .reference = true,
            .stages = ltx2::default_stages(generation, true),
            .audio = false,
            .generated_keyframes = 0,
            .images = false,
            .text_given = false};
}

std::string refusal(const ltx2::HdrConversionRun& run) {
    return test::thrown([&] { (void)ltx2::resolve_hdr_conversion(run); });
}

// LTX-2.3's IC-LoRA among other adapters, its declaration, and the facts
// the recipe records; then each way the selection is refused.
void check_ltx23(const std::filesystem::path& directory) {
    const std::filesystem::path folder = directory / "ltx23";
    std::filesystem::create_directory(folder);
    const auto plain = write_adapter(folder / "style.safetensors", {});
    const auto hdr = write_adapter(folder / "ltx-2.3-22b-ic-lora-hdr-0.9.safetensors",
                                   {{"hdr_transform", " LogC3\n"}});
    test::touch(folder / "ltx-2.3-22b-ic-lora-hdr-scene-emb.safetensors");
    std::vector<ltx2::AdapterSelection> adapters = {selection(plain, 0.5), selection(hdr)};
    adapters.back().stage2_strength = 0.75;
    const ltx2::HdrConversion conversion =
        ltx2::resolve_hdr_conversion(conversion_run(ModelGeneration::ltx23, adapters));
    KINOMTL_EXPECT(
        conversion.producer == "ltx23-hdr-ic-lora" && conversion.adapter == 1 &&
            conversion.adapter_path == hdr && conversion.reference_downscale_factor == 1 &&
            conversion.stage1_strength == 1.0 && conversion.stage2_strength == 0.75 &&
            conversion.stages == 2 && !conversion.conditioning_fps_cap &&
            conversion.scene_embedding == folder / "ltx-2.3-22b-ic-lora-hdr-scene-emb.safetensors",
        "LTX-2.3's IC-LoRA by its hdr_transform, its factor 1 by default, two stages, "
        "the scene embedding beside it");
    // An entry without a file, a known adapter a dry run did not find, is passed over unopened.
    const std::vector<ltx2::AdapterSelection> unfound = {ltx2::AdapterSelection{}, selection(hdr)};
    KINOMTL_EXPECT(
        ltx2::resolve_hdr_conversion(conversion_run(ModelGeneration::ltx23, unfound)).adapter == 1,
        "an entry without a path is not the IC-LoRA, and not opened");

    const std::vector<ltx2::AdapterSelection> none = {selection(plain)};
    KINOMTL_EXPECT(
        refusal(conversion_run(ModelGeneration::ltx23, none)) ==
            "LTX-2.3 HDR requires a LoRA that explicitly declares hdr_transform=logc3; " +
                ltx2::hdr_adapter_hint(ModelGeneration::ltx23),
        "no adapter declaring an hdr_transform, and none found");
    const auto second = write_adapter(folder / "second.safetensors", {{"hdr_transform", "logc3"}});
    const std::vector<ltx2::AdapterSelection> two = {selection(hdr), selection(second)};
    KINOMTL_EXPECT(refusal(conversion_run(ModelGeneration::ltx23, two)) ==
                       "LTX-2.3 HDR requires exactly one explicitly declared HDR adapter",
                   "two adapters declaring one");
    const auto acescct =
        write_adapter(folder / "acescct.safetensors", {{"hdr_transform", "ACEScct"}});
    const std::vector<ltx2::AdapterSelection> other = {selection(acescct)};
    KINOMTL_EXPECT(
        refusal(conversion_run(ModelGeneration::ltx23, other)) ==
            "HDR adapter " + acescct.string() + " declares unsupported hdr_transform='acescct'",
        "an hdr_transform other than logc3, named lowercase");
}

// LTX-2.5's IC-LoRA by its factor, any hdr_transform beside it acescct, and its recipe: one stage
// and the 30 fps cap; then the factor read as Python's int() reads it, a blank one declaring
// none.
void check_ltx25(const std::filesystem::path& directory) {
    const std::filesystem::path folder = directory / "ltx25";
    std::filesystem::create_directory(folder);
    const auto plain = write_adapter(folder / "style.safetensors", {{"model_version", "2.5"}});
    const auto ic =
        write_adapter(folder / "ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors",
                      {{"reference_downscale_factor", " +1 "}, {"hdr_transform", "acescct"}});
    test::touch(folder / "ltx-2.5-22b-ic-lora-sdr-to-hdr-scene-emb.safetensors");
    const std::vector<ltx2::AdapterSelection> adapters = {selection(plain), selection(ic)};
    const ltx2::HdrConversion conversion =
        ltx2::resolve_hdr_conversion(conversion_run(ModelGeneration::ltx25, adapters));
    KINOMTL_EXPECT(conversion.producer == "ltx25-sdr-to-hdr-ic-lora" && conversion.adapter == 1 &&
                       conversion.reference_downscale_factor == 1 && conversion.stages == 1 &&
                       !conversion.stage2_strength &&
                       conversion.conditioning_fps_cap == ltx2::kHdrConversionPositionFps,
                   "LTX-2.5's IC-LoRA by its factor, one stage, its positions capped at 30 fps");

    const auto logc3 = write_adapter(folder / "logc3.safetensors", {{"hdr_transform", "logc3"}});
    const std::vector<ltx2::AdapterSelection> wrong = {selection(logc3), selection(ic)};
    KINOMTL_EXPECT(refusal(conversion_run(ModelGeneration::ltx25, wrong)) ==
                       "HDR adapter " + logc3.string() +
                           " declares hdr_transform='logc3'; LTX-2.5 converts in ACEScct",
                   "an LTX-2.5 run beside LTX-2.3's IC-LoRA");
    const std::vector<ltx2::AdapterSelection> none = {selection(plain)};
    KINOMTL_EXPECT(refusal(conversion_run(ModelGeneration::ltx25, none)) ==
                       "LTX-2.5 SDR-to-HDR conversion requires its IC-LoRA, an adapter that "
                       "declares reference_downscale_factor; " +
                           ltx2::hdr_adapter_hint(ModelGeneration::ltx25),
                   "no adapter declaring a factor, and none found");

    // The found IC-LoRA serves when no adapter declares one, after the run's adapters, at
    // strength 1; one that declares it wins.
    ltx2::HdrConversionRun with_found = conversion_run(ModelGeneration::ltx25, none);
    with_found.found = ic;
    const ltx2::HdrConversion found = ltx2::resolve_hdr_conversion(with_found);
    KINOMTL_EXPECT(found.found && found.adapter == 1 && found.adapter_path == ic &&
                       found.stage1_strength == 1.0,
                   "the found IC-LoRA after the run's adapters, at strength 1");
    with_found.adapters = adapters;
    with_found.found = folder / "elsewhere.safetensors";
    const ltx2::HdrConversion named = ltx2::resolve_hdr_conversion(with_found);
    KINOMTL_EXPECT(!named.found && named.adapter == 1 && named.adapter_path == ic,
                   "an adapter that declares the IC-LoRA wins over the found one");
    const std::vector<ltx2::AdapterSelection> two = {selection(ic), selection(ic)};
    KINOMTL_EXPECT(refusal(conversion_run(ModelGeneration::ltx25, two)) ==
                       "LTX-2.5 SDR-to-HDR conversion requires exactly one IC-LoRA adapter",
                   "the IC-LoRA twice");
    // Each factor's refusal: another than 1 by the profile, one int() cannot read by the adapter.
    const std::string profile =
        "the supported LTX-2.5 HDR profile requires reference_downscale_factor=1";
    const std::pair<std::string, std::string> factors[] = {
        {"2", profile},      {"-1", profile},
        {"1_0", profile},    {"99999999999999999999", profile},
        {"1.0", "invalid"},  {"one", "invalid"},
        {"1__0", "invalid"}, {"_1", "invalid"},
        {"+", "invalid"},    {" ", "none"}};
    for (std::size_t i = 0; i < std::size(factors); ++i) {
        const auto& [factor, says] = std::span(factors)[i];
        const auto file = write_adapter(folder / ("factor" + std::to_string(i) + ".safetensors"),
                                        {{"reference_downscale_factor", factor}});
        const std::vector<ltx2::AdapterSelection> one = {selection(file)};
        const std::string message = refusal(conversion_run(ModelGeneration::ltx25, one));
        const std::string expected =
            says == "invalid" ? "HDR adapter " + file.string() +
                                    " has invalid reference_downscale_factor='" + factor + "'"
            : says == "none" ? "LTX-2.5 SDR-to-HDR conversion requires its IC-LoRA, an adapter "
                               "that declares reference_downscale_factor; " +
                                   ltx2::hdr_adapter_hint(ModelGeneration::ltx25)
                             : says;
        KINOMTL_EXPECT(message == expected, "the factor '" + factor + "': " + message);
    }
}

// SDR reference video uses the full guide grid. It accepts ordinary adapters and factors of 1
// in the same integer spellings as HDR, and diagnoses the stage and file for a declared bad value.
void check_reference_video_adapters(const std::filesystem::path& directory) {
    const auto plain =
        write_adapter(directory / "ordinary.safetensors", {{"model_version", "2.5"}});
    const auto full = write_adapter(directory / "full-reference.safetensors",
                                    {{"reference_downscale_factor", " +0_1 "}});
    ltx2::check_reference_video_adapter(plain, 1);
    ltx2::check_reference_video_adapter(full, 2);

    const std::pair<std::string, std::string> factors[] = {
        {"2",
         " declares reference_downscale_factor=2. SDR reference video requires "
         "reference_downscale_factor=1"},
        {"1.0", " has invalid reference_downscale_factor='1.0'. Expected an integer"},
        {" ", " has invalid reference_downscale_factor=''. Expected an integer"}};
    for (std::size_t i = 0; i < std::size(factors); ++i) {
        const auto& [factor, diagnosis] = std::span(factors)[i];
        const auto file =
            write_adapter(directory / ("sdr-factor" + std::to_string(i) + ".safetensors"),
                          {{"reference_downscale_factor", factor}});
        const std::string message =
            test::thrown([&] { ltx2::check_reference_video_adapter(file, 2); });
        KINOMTL_EXPECT(
            message == "SDR reference video stage 2 adapter " + file.string() + diagnosis,
            "SDR adapter factor '" + factor + "': " + message);
    }
}

// The recipe's facts, each refused in its own words and in order; the strengths of the
// stages the run takes alone; the scene embedding looked for only without text, and refused when
// there is none or several.
void check_recipe(const std::filesystem::path& directory) {
    const std::filesystem::path folder = directory / "recipe";
    std::filesystem::create_directory(folder);
    const auto ic = write_adapter(folder / "ic.safetensors", {{"reference_downscale_factor", "1"}});
    test::touch(folder / "ic-scene-emb.safetensors");
    const std::vector<ltx2::AdapterSelection> adapters = {selection(ic)};
    const ltx2::HdrConversionRun base = conversion_run(ModelGeneration::ltx25, adapters);

    std::vector<ltx2::AdapterSelection> excluded = adapters;
    excluded.front().exclude = {"audio"};
    ltx2::HdrConversionRun run = base;
    run.adapters = excluded;
    KINOMTL_EXPECT(refusal(run) == "the HDR adapter cannot use adapter target exclusions",
                   "exclusions on the IC-LoRA");
    std::vector<ltx2::AdapterSelection> included = adapters;
    included.front().include = {"attn1"};
    run.adapters = included;
    KINOMTL_EXPECT(refusal(run) == "the HDR adapter cannot use adapter target inclusions",
                   "include terms on the IC-LoRA");
    run = base;
    run.reference = false;
    KINOMTL_EXPECT(refusal(run) ==
                       "the LTX-2.5 HDR IC-LoRA is a video-to-video SDR-to-HDR converter and "
                       "requires an SDR hdr_reference video; without a reference track it runs "
                       "off-distribution, so text-only HDR is not supported",
                   "no reference");
    std::vector<ltx2::AdapterSelection> off_in_two = adapters;
    off_in_two.front().stage2_strength = 0.0;
    run = base;
    run.adapters = off_in_two;
    KINOMTL_EXPECT(refusal(run) == "none", "strength 0 in a stage the run does not take");
    run.stages = 2;
    KINOMTL_EXPECT(
        refusal(run) == "the HDR adapter must have positive strength in every stage it runs",
        "strength 0 in a stage it runs");
    run = base;
    run.audio = true;
    run.images = true;
    KINOMTL_EXPECT(refusal(run) == "the supported LTX-2.5 HDR IC-LoRA recipe is video-only",
                   "audio, refused before the images");
    run = base;
    run.generated_keyframes = 2;
    KINOMTL_EXPECT(
        refusal(run) == "the LTX-2.5 HDR IC-LoRA recipe does not support generated keyframes",
        "generated keyframes");
    run = base;
    run.images = true;
    KINOMTL_EXPECT(refusal(run) ==
                       "LTX-2.5 HDR reference conditioning uses hdr_reference, not image/keyframe "
                       "conditioning",
                   "images");

    const std::filesystem::path lone = directory / "lone";
    std::filesystem::create_directory(lone);
    const auto alone =
        write_adapter(lone / "ic.safetensors", {{"reference_downscale_factor", "1"}});
    const std::vector<ltx2::AdapterSelection> without = {selection(alone)};
    run = conversion_run(ModelGeneration::ltx25, without);
    KINOMTL_EXPECT(refusal(run) ==
                       "the HDR IC-LoRA was trained with one fixed caption, which Lightricks ships "
                       "as a scene-emb file beside the adapter, and " +
                           lone.string() +
                           " holds none; download it there or pass it with --text-conditioning (a "
                           "--prompt replaces it)",
                   "no scene embedding beside the IC-LoRA");
    run.text_given = true;
    KINOMTL_EXPECT(ltx2::resolve_hdr_conversion(run).scene_embedding.empty(),
                   "a run that names text looks for no scene embedding");
    test::touch(lone / "b-scene-emb.safetensors");
    test::touch(lone / "a-scene-emb.safetensors");
    run.text_given = false;
    KINOMTL_EXPECT(refusal(run) == lone.string() +
                                       " holds several scene embeddings (a-scene-emb.safetensors, "
                                       "b-scene-emb.safetensors); pass the HDR adapter's own with "
                                       "--text-conditioning",
                   "several scene embeddings, named in order");

    KINOMTL_EXPECT(ltx2::default_stages(ModelGeneration::ltx25, true) == 1 &&
                       ltx2::default_stages(ModelGeneration::ltx23, true) == 2 &&
                       ltx2::default_stages(ModelGeneration::ltx25, false) == 2,
                   "one stage for an LTX-2.5 conversion, two otherwise");
}

// The IC-LoRA's placement at a stage: once among that stage's receipts, whatever spelling of its
// path, every target it has placed.
void check_placement() {
    const std::filesystem::path adapter = "adapters/ic.safetensors";
    ltx2::AdapterReceipt one;
    one.stage = 1;
    one.path = "adapters/./ic.safetensors";
    one.complete_targets = 4;
    one.placed_targets = 4;
    ltx2::AdapterReceipt other = one;
    other.path = "adapters/style.safetensors";
    other.placed_targets = 0;
    const std::vector<ltx2::AdapterReceipt> placed = {one, other};
    KINOMTL_EXPECT(
        test::thrown([&] { ltx2::check_hdr_adapter_placement(placed, adapter, 1); }) == "none",
        "the IC-LoRA placed whole at stage 1, another adapter beside it");
    KINOMTL_EXPECT(test::thrown([&] { ltx2::check_hdr_adapter_placement(placed, adapter, 2); }) ==
                       "HDR stage 2 expected one placement receipt for adapters/ic.safetensors, "
                       "got 0",
                   "no receipt at the stage");
    std::vector<ltx2::AdapterReceipt> partial = placed;
    partial.front().placed_targets = 3;
    KINOMTL_EXPECT(test::thrown([&] { ltx2::check_hdr_adapter_placement(partial, adapter, 1); }) ==
                       "HDR stage 1 adapter is not structurally complete: placed 3/4 targets",
                   "a target left out");
    std::vector<ltx2::AdapterReceipt> empty = placed;
    empty.front().complete_targets = 0;
    empty.front().placed_targets = 0;
    KINOMTL_EXPECT(test::thrown([&] { ltx2::check_hdr_adapter_placement(empty, adapter, 1); }) ==
                       "HDR stage 1 adapter is not structurally complete: placed 0/0 targets",
                   "no target at all");
}

}  // namespace

int main() {
    return test::run("hdr_recipe", [] {
        const test::TemporaryDirectory directory;
        check_ltx23(directory.path);
        check_ltx25(directory.path);
        check_reference_video_adapters(directory.path);
        check_recipe(directory.path);
        check_placement();
    });
}
