// The refiners' files (kinomtl/ltx2/refiner.hpp), found in a Hugging Face cache made for the test.
// sol23's and sol25's transformers are transformer/ of their own repositories' main snapshots,
// with that snapshot's revision, or the named file or Diffusers folder; either opens as a
// transformer, and its generation is the one its tensors give, which must be the refiner's: a
// transformer of the other generation is refused, naming the other refiner. Not found, the refusal
// says where it looked and gives the download command of the refiner's transformer folder alone; a
// named path that is not there, or not a transformer, is refused. The recipe's text files are the
// refiner's generation's stock text: for LTX-2.3, Gemma 3, the Gemma variant's snapshot that holds
// config.json, and a stock LTX-2.3 checkpoint, distilled 1.1, then 1.0, then dev; for LTX-2.5, its
// Gemma 4 file and its distilled transformer file, then its dev one, in LTX-2.5's snapshot. A
// missing one is refused with its download command and the two ways around it.
#include <filesystem>
#include <fstream>
#include <string>

#include "kinomtl/ltx2/refiner.hpp"
#include "tests/engine/models/ltx2/ltx_checkpoint.hpp"
#include "tests/support/files.hpp"
#include "tests/support/harness.hpp"

namespace {

namespace fs = std::filesystem;
using namespace kinomtl;
using test::expect_refused;

constexpr const char* kSol23Repo = "models--Efficient-Large-Model--SoL-Refiner-LTX-2.3-One-Step";
constexpr const char* kSol25Repo =
    "models--Efficient-Large-Model--SoL-Refiner-LTX-2.5-for-MiniMax-H3";
constexpr const char* kRevision25 = "4655337474c1c77fb52e9ac55111552e625e779c";
constexpr const char* kRevision = "c69c2a543997fe12c1ae24c776df6188e5d2248a";
constexpr const char* kOther = "76730e634e70a28f4e8d51f5e29c08e40e2d8e74";
constexpr test::LtxSizes kSizes{256, 2, 1024, 128, 2, 512, 32, 256, 3};

// A snapshot directory of `folder` that refs/main names.
fs::path snapshot(const fs::path& home, const char* folder, const char* revision) {
    const fs::path repo = home / "hub" / folder;
    fs::create_directories(repo / "snapshots" / revision);
    fs::create_directories(repo / "refs");
    std::ofstream(repo / "refs" / "main") << revision;
    return repo / "snapshots" / revision;
}

void touch(const fs::path& path) {
    fs::create_directories(path.parent_path());
    test::touch(path);
}

void check_transformer(const fs::path& base) {
    using ltx2::RefinerKind;
    KINOMTL_EXPECT(
        ltx2::refiner_name(RefinerKind::sol23) == "sol23" &&
            ltx2::refiner_name(RefinerKind::sol25) == "sol25" &&
            ltx2::refiner_name(RefinerKind::distilled) == "distilled" &&
            ltx2::refiner_generation(RefinerKind::sol23) == ltx2::ModelGeneration::ltx23 &&
            ltx2::refiner_generation(RefinerKind::sol25) == ltx2::ModelGeneration::ltx25,
        "the refiners named as --refiner spells them, each with its generation");
    expect_refused([&] { ltx2::find_refiner(RefinerKind::distilled, {}, base / "hf"); },
                   "the distilled stage 2", "not a refiner");

    // Not cached: where it looked, and the refiner's transformer folder's download command alone.
    const fs::path home = base / "hf";
    expect_refused([&] { ltx2::find_refiner(RefinerKind::sol23, {}, home); }, "no cached sol23",
                   "hf download Efficient-Large-Model/SoL-Refiner-LTX-2.3-One-Step --include "
                   "\"transformer/*\"");
    expect_refused([&] { ltx2::find_refiner(RefinerKind::sol25, {}, home); }, "no cached sol25",
                   "hf download Efficient-Large-Model/SoL-Refiner-LTX-2.5-for-MiniMax-H3 --include "
                   "\"transformer/*\"");
    const fs::path main = snapshot(home, kSol23Repo, kRevision);
    expect_refused([&] { ltx2::find_refiner(RefinerKind::sol23, {}, home); },
                   "a snapshot without transformer/", "has no transformer/ folder");

    // In each main snapshot: the Diffusers folder, its revision, its generation; sol25's an
    // LTX-2.5 transformer without the keyframe embedding, as NVIDIA's is.
    test::write_native_and_diffusers(base / "native23.safetensors", main / "transformer", kSizes,
                                     true, false, 7, 2);
    ltx2::RefinerFiles found = ltx2::find_refiner(RefinerKind::sol23, {}, home);
    KINOMTL_EXPECT(found.transformer == main / "transformer" && found.revision == kRevision &&
                       found.snapshot == main && found.generation == ltx2::ModelGeneration::ltx23,
                   "sol23's transformer folder from its main snapshot, with its revision");
    const fs::path main25 = snapshot(home, kSol25Repo, kRevision25);
    test::write_native_and_diffusers(base / "sol25.safetensors", main25 / "transformer", kSizes,
                                     false, false, 8, 2);
    found = ltx2::find_refiner(RefinerKind::sol25, {}, home);
    KINOMTL_EXPECT(found.transformer == main25 / "transformer" && found.revision == kRevision25 &&
                       found.snapshot == main25 && found.generation == ltx2::ModelGeneration::ltx25,
                   "sol25's transformer folder from its own main snapshot, LTX-2.5's");

    // Named: a native file or a folder, each its own generation, no revision.
    found = ltx2::find_refiner(RefinerKind::sol23, base / "native23.safetensors", home);
    KINOMTL_EXPECT(found.transformer == fs::absolute(base / "native23.safetensors") &&
                       found.revision.empty() && found.generation == ltx2::ModelGeneration::ltx23,
                   "a named native file");
    test::write_native_and_diffusers(base / "native25.safetensors", base / "folder25", kSizes,
                                     false, true, 7, 0);
    found = ltx2::find_refiner(RefinerKind::sol25, base / "folder25", home);
    KINOMTL_EXPECT(found.transformer == fs::absolute(base / "folder25") &&
                       found.generation == ltx2::ModelGeneration::ltx25,
                   "a named folder of LTX-2.5's transformer reads as LTX-2.5");

    // Named and wrong: stops before the run starts; a transformer of the other generation names
    // the refiner made for it.
    expect_refused([&] { ltx2::find_refiner(RefinerKind::sol23, base / "folder25", home); },
                   "an LTX-2.5 transformer for sol23",
                   "holds LTX-2.5's transformer: refine with it as --refiner sol25");
    expect_refused(
        [&] { ltx2::find_refiner(RefinerKind::sol25, base / "native23.safetensors", home); },
        "an LTX-2.3 transformer for sol25", "refine with it as --refiner sol23");
    expect_refused([&] { ltx2::find_refiner(RefinerKind::sol23, base / "missing", home); },
                   "a named path not there", "neither a file nor a folder");
    fs::create_directories(base / "empty");
    expect_refused([&] { ltx2::find_refiner(RefinerKind::sol23, base / "empty", home); },
                   "a folder of no transformer", "the refiner's transformer");
}

void check_text(const fs::path& base) {
    const fs::path home = base / "hf_text";
    constexpr const char* kWays =
        "--refiner-text run, or a text station with "
        "--refiner-text-conditioning";
    expect_refused(
        [&] {
            ltx2::find_refiner_text(ltx2::ModelGeneration::ltx23, ltx2::GemmaVariant::qat, home);
        },
        "no Gemma 3", "hf download Lightricks/gemma-3-12b-it-qat-q4_0-unquantized");
    expect_refused(
        [&] {
            ltx2::find_refiner_text(ltx2::ModelGeneration::ltx23, ltx2::GemmaVariant::qat, home);
        },
        "the ways around a missing Gemma 3", kWays);
    const fs::path gemma =
        snapshot(home, "models--Lightricks--gemma-3-12b-it-qat-q4_0-unquantized", kRevision);
    expect_refused(
        [&] {
            ltx2::find_refiner_text(ltx2::ModelGeneration::ltx23, ltx2::GemmaVariant::qat, home);
        },
        "a Gemma 3 snapshot without config.json", "holds no config.json");
    touch(gemma / "config.json");
    expect_refused(
        [&] {
            ltx2::find_refiner_text(ltx2::ModelGeneration::ltx23, ltx2::GemmaVariant::qat, home);
        },
        "no LTX-2.3 checkpoint",
        "hf download Lightricks/LTX-2.3 ltx-2.3-22b-distilled-1.1.safetensors");
    const fs::path ltx23 = snapshot(home, "models--Lightricks--LTX-2.3", kOther);
    expect_refused(
        [&] {
            ltx2::find_refiner_text(ltx2::ModelGeneration::ltx23, ltx2::GemmaVariant::qat, home);
        },
        "an LTX-2.3 snapshot without a checkpoint",
        "holds none of ltx-2.3-22b-distilled-1.1.safetensors");
    touch(ltx23 / "ltx-2.3-22b-dev.safetensors");
    ltx2::RefinerTextFiles text =
        ltx2::find_refiner_text(ltx2::ModelGeneration::ltx23, ltx2::GemmaVariant::qat, home);
    KINOMTL_EXPECT(text.text_encoder == gemma && text.text_encoder_revision == kRevision &&
                       text.text_connectors == ltx23 / "ltx-2.3-22b-dev.safetensors" &&
                       text.text_connectors_revision == kOther,
                   "Gemma 3's folder and the dev checkpoint, with their revisions");
    touch(ltx23 / "ltx-2.3-22b-distilled-1.0.safetensors");
    text = ltx2::find_refiner_text(ltx2::ModelGeneration::ltx23, ltx2::GemmaVariant::qat, home);
    KINOMTL_EXPECT(text.text_connectors == ltx23 / "ltx-2.3-22b-distilled-1.0.safetensors",
                   "the distilled 1.0 checkpoint before the dev one");
    touch(ltx23 / "ltx-2.3-22b-distilled-1.1.safetensors");
    text = ltx2::find_refiner_text(ltx2::ModelGeneration::ltx23, ltx2::GemmaVariant::qat, home);
    KINOMTL_EXPECT(text.text_connectors == ltx23 / "ltx-2.3-22b-distilled-1.1.safetensors",
                   "the distilled 1.1 checkpoint first");
    expect_refused(
        [&] {
            ltx2::find_refiner_text(ltx2::ModelGeneration::ltx23, ltx2::GemmaVariant::plain, home);
        },
        "the plain variant's own repository", "hf download google/gemma-3-12b-it");

    // LTX-2.5's: its Gemma 4 file and a stock transformer file, both in its main snapshot.
    const auto find25 = [&] {
        return ltx2::find_refiner_text(ltx2::ModelGeneration::ltx25, ltx2::GemmaVariant::qat, home);
    };
    expect_refused(find25, "no LTX-2.5 snapshot",
                   "hf download Lightricks/LTX-2.5 "
                   "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors");
    expect_refused(find25, "the ways around a missing Gemma 4", kWays);
    const fs::path ltx25 = snapshot(home, "models--Lightricks--LTX-2.5", kRevision25);
    expect_refused(find25, "an LTX-2.5 snapshot without Gemma 4",
                   "holds no text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors");
    touch(ltx25 / "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors");
    expect_refused(find25, "no LTX-2.5 transformer file",
                   "hf download Lightricks/LTX-2.5 "
                   "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors");
    touch(ltx25 / "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors");
    text = find25();
    KINOMTL_EXPECT(
        text.text_encoder ==
                ltx25 / "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors" &&
            text.text_encoder_revision == kRevision25 &&
            text.text_connectors ==
                ltx25 / "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors" &&
            text.text_connectors_revision == kRevision25,
        "LTX-2.5's Gemma 4 file and its dev transformer file, with their revision");
    touch(ltx25 / "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors");
    KINOMTL_EXPECT(
        find25().text_connectors ==
            ltx25 / "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
        "the distilled transformer file first");
}

}  // namespace

int main() {
    return test::run("refiner_files", [] {
        const test::TemporaryDirectory directory;
        check_transformer(directory.path);
        check_text(directory.path);
    });
}
