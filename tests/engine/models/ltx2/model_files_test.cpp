// A run's model files (model_files.hpp), found in a Hugging Face cache made for the test. A
// repository's snapshot is the one its refs/main names, its whitespace stripped, however recently
// another was modified; a missing ref, a revision that is not 40 to 64 lowercase hex digits, and a
// ref whose snapshot is missing are refused. LTX-2.5's files come from its main snapshot, at their
// places in the repository or by their own names in its root; a named file is the one used; a named
// transformer's pack (the directory above diffusion_models) comes first and gives only what it
// holds; without a usable snapshot a named transformer stands alone, and nothing named is refused,
// with the download command. A pack directory gives its files and is refused when it lacks a
// required one or with LTX-2.3. An LTX-2.3 checkpoint gives the transformer and both VAEs, and the
// upscaler beside it, 1.1 before 1.0, or from LTX-2.3's main snapshot; without one, LTX-2.3's files
// come from the main snapshot's checkpoint, 1.1 before 1.0. The generation is the named one,
// otherwise the named transformer's (LTX-2.5's has the keyframe embedding), otherwise 2.5; a named
// generation that is not the transformer's is refused, as is a named file that does not exist.
// LTX-2.3's text encoder is the main snapshot of the Gemma variant's repository, QAT by default,
// when it holds config.json, or a named folder; a named file for LTX-2.3's and a named folder for
// LTX-2.5's are refused. The snapshot a file came from is recorded with its revision, and the Gemma
// snapshot's apart. The Hugging Face home is HF_HOME, else ~/.cache/huggingface. The model catalog
// lists LTX-2's generations by the names its model files take. A distilled request takes the
// generation's dev transformer in place of its distilled one, and Lightricks' distilled adapter,
// beside --weights-path first, the adapter then beside a named transformer, then from the main
// snapshot; a named adapter or dev transformer is the one used, a named distilled transformer is
// refused, and a missing file is refused with its download command. The adapter's strength is 0.5
// on LTX-2.3 and 1 on LTX-2.5. The diffusion decoder's VAE is LTX-2.5's file for either
// generation: LTX-2.5 finds it as it finds the conv VAE, which stays the default; LTX-2.3's
// checkpoint then gives no video VAE, and the file is found beside --weights-path or a named
// transformer, at its place or by its own name, then in LTX-2.5's main snapshot, whose revision is
// recorded apart; not finding it is no error, and with the transformer and the audio VAE named no
// LTX-2.3 checkpoint is needed. A named video VAE is read for the decoder --video-vae selects
// before the run, for the conv decoder as for the diffusion one: a conv VAE or an LTX-2.3
// checkpoint is the conv decoder's and LTX-2.5's diffusion VAE the diffusion decoder's; one that
// holds the other decoder, or none, is refused, saying which --video-vae decodes with it and how
// to get the selected decoder's VAE, the diffusion one's download LTX-2.5's for both generations;
// and a file that is no safetensors file is refused by what is wrong with it. A named adapter's
// file of a repository is found beside the named files, at its path in the repository or by its
// own name, directly or in a loras folder there, the first file before its copy, else from the
// repository's main snapshot as its link there; a PEFT export's weights only at their path. Every
// run records what its transformer is, the generation's dev or distilled file, by its name or at
// its place, or other. A Diffusers transformer
// folder is a transformer of either generation, its text connectors the generation's stock file's
// (check_diffusers_transformer). LTX-2.5's transformer file as --weights-path, which takes an
// LTX-2.3 checkpoint's VAEs from the file, is refused, with or without the generation named,
// naming --transformer-path.

#include "kinomtl/ltx2/model_files.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <optional>
#include <string>
#include <vector>

#include "engine/runtime/safetensors.hpp"
#include "kinomtl/catalog.hpp"
#include "tests/support/files.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;

constexpr const char* kMain = "6c7e5e573ac1667efc83407806fe9b0b93730e60";
constexpr const char* kOther = "76730e634e70a28f4e8d51f5e29c08e40e2d8e74";

constexpr const char* kTransformer =
    "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors";
constexpr const char* kTextEncoder = "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors";
constexpr const char* kConvVideoVae = "vae/ltx-2.5-video-vae-conv-bf16.safetensors";
constexpr const char* kDiffusionVideoVae = "vae/ltx-2.5-video-vae-bf16.safetensors";
constexpr const char* kAudioVae = "vae/ltx-2.5-audio-vae-bf16.safetensors";
constexpr const char* kUpscaler =
    "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors";
constexpr const char* kDurationHead = "model_patches/ltx-2.5-duration-head-bf16.safetensors";

using test::expect_refused;

// A file of one byte at `path`, its folders made first.
void touch(const fs::path& path) {
    fs::create_directories(path.parent_path());
    test::touch(path);
}

// A safetensors file holding a small tensor of each name, its folders made first.
void write_tensors(const fs::path& path, std::initializer_list<std::string> names) {
    fs::create_directories(path.parent_path());
    const std::vector<std::uint16_t> values(4, 0);
    std::vector<runtime::TensorData> tensors;
    for (const std::string& name : names) {
        tensors.push_back({name, runtime::DType::f16, {1, 4}, test::as_bytes(values)});
    }
    runtime::write_safetensors(path, nullptr, tensors);
}

constexpr const char* kLtx23TransformerKey = "model.diffusion_model.patchify_proj.weight";

// A transformer file: LTX-2.5's holds the keyframe embedding, LTX-2.3's does not.
void write_transformer(const fs::path& path, bool ltx25) {
    write_tensors(
        path, {ltx25 ? "model.diffusion_model.keyframes_abs_pos_embedding" : kLtx23TransformerKey});
}

// An LTX-2.3 checkpoint as --video-vae-path may name it: its transformer and its conv video
// decoder, under "vae.".
void write_ltx23_checkpoint(const fs::path& path) {
    write_tensors(path, {kLtx23TransformerKey, "vae.decoder.conv_in.conv.weight"});
}

fs::path repo(const fs::path& home, const char* folder) { return home / "hub" / folder; }

// A snapshot directory of `folder`; with `main`, refs/main names it, with `ref_text` as written.
fs::path snapshot(const fs::path& home, const char* folder, const char* revision, bool main,
                  const std::string& ref_text = "") {
    const fs::path path = repo(home, folder) / "snapshots" / revision;
    fs::create_directories(path);
    if (main) {
        fs::create_directories(repo(home, folder) / "refs");
        std::ofstream(repo(home, folder) / "refs" / "main")
            << (ref_text.empty() ? std::string(revision) : ref_text);
    }
    return path;
}

// LTX-2.5's files in `root`, at their places or, `flat`, by their names in the root.
void write_ltx25(const fs::path& root, bool flat = false, bool audio = true, bool head = true) {
    const auto place = [&](const char* relative) {
        return flat ? root / fs::path(relative).filename() : root / relative;
    };
    write_transformer(place(kTransformer), true);
    touch(place(kTextEncoder));
    touch(place(kConvVideoVae));
    if (audio) {
        touch(place(kAudioVae));
    }
    touch(place(kUpscaler));
    if (head) {
        touch(place(kDurationHead));
    }
}

bool same(const fs::path& a, const fs::path& b) {
    std::error_code error;
    return fs::equivalent(a, b, error);
}

void check_snapshots(const fs::path& home) {
    const char* folder = "models--Owner--Repo";
    const fs::path main = snapshot(home, folder, kMain, true, std::string(kMain) + "\n");
    const fs::path newer = snapshot(home, folder, kOther, false);
    fs::last_write_time(newer, fs::last_write_time(main) + std::chrono::hours(1));
    const ltx2::CachedSnapshot found = ltx2::resolve_cached_snapshot(home, "Owner/Repo");
    KINOMTL_EXPECT(
        found.repo_id == "Owner/Repo" && found.revision == kMain && same(found.path, main),
        "the snapshot refs/main names, not the more recent one");
    expect_refused([&] { ltx2::resolve_cached_snapshot(home, "Owner/Missing"); }, "a missing ref",
                   "no cached main ref");
    snapshot(home, "models--Owner--Upper", kMain, true, "6C7E5E573AC1667EFC83407806FE9B0B93730E60");
    expect_refused([&] { ltx2::resolve_cached_snapshot(home, "Owner/Upper"); },
                   "an uppercase revision", "invalid cached revision");
    snapshot(home, "models--Owner--Short", kMain, true, std::string(kMain).substr(0, 39));
    expect_refused([&] { ltx2::resolve_cached_snapshot(home, "Owner/Short"); },
                   "a revision of 39 digits", "invalid cached revision");
    const fs::path stale = snapshot(home, "models--Owner--Stale", kMain, true);
    fs::remove(stale);
    expect_refused([&] { ltx2::resolve_cached_snapshot(home, "Owner/Stale"); }, "a stale ref",
                   "missing snapshot");
    expect_refused([&] { ltx2::resolve_cached_snapshot(home, "Repo"); },
                   "a repository id without /");
}

void check_ltx25(const fs::path& base) {
    const fs::path home = base / "hf25";
    const fs::path main = snapshot(home, "models--Lightricks--LTX-2.5", kMain, true);
    write_ltx25(main);
    write_ltx25(snapshot(home, "models--Lightricks--LTX-2.5", kOther, false));
    ltx2::ModelFileRequest request{.hf_home = home};
    ltx2::ModelFiles files = find_model_files(request);
    KINOMTL_EXPECT(files.generation == ltx2::ModelGeneration::ltx25 &&
                       same(files.transformer, main / kTransformer) &&
                       same(files.text_encoder, main / kTextEncoder) &&
                       same(files.video_vae, main / kConvVideoVae) &&
                       same(files.audio_vae, main / kAudioVae) &&
                       same(files.spatial_upscaler, main / kUpscaler) &&
                       same(files.duration_head, main / kDurationHead) && files.revision == kMain &&
                       same(files.snapshot, main),
                   "LTX-2.5 by default, every file from its main snapshot, the duration head "
                   "among them, its revision recorded");

    const fs::path vae = base / "mine" / "vae.safetensors";
    write_tensors(vae, {"decoder.conv_in.conv.weight"});
    request.video_vae = vae;
    files = find_model_files(request);
    KINOMTL_EXPECT(files.video_vae == vae && same(files.text_encoder, main / kTextEncoder),
                   "a named file is the one used, the rest from the snapshot");
    const fs::path head = base / "mine" / "head.safetensors";
    touch(head);
    files = ltx2::find_model_files({.duration_head = head, .hf_home = home});
    KINOMTL_EXPECT(files.duration_head == head && same(files.audio_vae, main / kAudioVae),
                   "a named duration head is the one used");

    const fs::path flat_home = base / "hf25flat";
    const fs::path flat = snapshot(flat_home, "models--Lightricks--LTX-2.5", kMain, true);
    write_ltx25(flat, true);
    files = ltx2::find_model_files({.hf_home = flat_home});
    KINOMTL_EXPECT(same(files.text_encoder, flat / fs::path(kTextEncoder).filename()) &&
                       same(files.spatial_upscaler, flat / fs::path(kUpscaler).filename()) &&
                       same(files.duration_head, flat / fs::path(kDurationHead).filename()),
                   "files by their own names in the snapshot's root");

    // A named transformer's pack comes first and gives only what it holds.
    const fs::path pack = base / "pack";
    write_ltx25(pack, false, false, false);
    files = ltx2::find_model_files({.transformer = pack / kTransformer, .hf_home = home});
    KINOMTL_EXPECT(same(files.text_encoder, pack / kTextEncoder) &&
                       same(files.video_vae, pack / kConvVideoVae) && files.audio_vae.empty() &&
                       files.duration_head.empty() && files.revision.empty(),
                   "the transformer's pack first: its files, not the snapshot's audio VAE or "
                   "duration head");

    // A transformer outside any pack takes the rest from the snapshot.
    const fs::path loose = base / "loose" / "transformer.safetensors";
    write_transformer(loose, true);
    files = ltx2::find_model_files({.transformer = loose, .hf_home = home});
    KINOMTL_EXPECT(files.transformer == loose && same(files.audio_vae, main / kAudioVae) &&
                       files.revision == kMain,
                   "a loose transformer, the rest from the snapshot");
    files = ltx2::find_model_files({.transformer = loose, .hf_home = base / "empty"});
    KINOMTL_EXPECT(
        files.transformer == loose && files.text_encoder.empty() && files.video_vae.empty(),
        "a named transformer stands alone without a snapshot");
    expect_refused([&] { ltx2::find_model_files({.hf_home = base / "empty"}); },
                   "LTX-2.5 with nothing named and no snapshot", "hf download Lightricks/LTX-2.5");

    const fs::path partial_home = base / "hf25partial";
    const fs::path partial = snapshot(partial_home, "models--Lightricks--LTX-2.5", kMain, true);
    write_ltx25(partial);
    fs::remove(partial / kTextEncoder);
    expect_refused([&] { ltx2::find_model_files({.hf_home = partial_home}); },
                   "a main snapshot without the text encoder", "lacks");

    files = ltx2::find_model_files({.weights = pack, .hf_home = base / "empty"});
    KINOMTL_EXPECT(same(files.transformer, pack / kTransformer) &&
                       same(files.spatial_upscaler, pack / kUpscaler) && files.audio_vae.empty(),
                   "a pack directory's files");
    const fs::path broken = base / "broken_pack";
    write_ltx25(broken);
    fs::remove(broken / kConvVideoVae);
    expect_refused([&] { ltx2::find_model_files({.weights = broken}); },
                   "a pack directory without the conv VAE", kConvVideoVae);
    expect_refused(
        [&] {
            ltx2::find_model_files({.generation = ltx2::ModelGeneration::ltx23, .weights = pack});
        },
        "a pack directory for LTX-2.3", "cannot be used with --model-generation 2.3");
    // LTX-2.5's transformer file is no checkpoint, whose VAEs a run would take from it.
    for (const std::optional<ltx2::ModelGeneration> generation :
         {std::optional<ltx2::ModelGeneration>(), std::optional(ltx2::ModelGeneration::ltx25)}) {
        expect_refused(
            [&] {
                ltx2::find_model_files(
                    {.generation = generation, .weights = loose, .hf_home = home});
            },
            "LTX-2.5's transformer file as --weights-path",
            "--weights-path " + loose.string() +
                " holds LTX-2.5's transformer, not an LTX-2.3 checkpoint with its VAEs; name it "
                "with --transformer-path");
    }
    expect_refused([&] { ltx2::find_model_files({.transformer = base / "nothing.safetensors"}); },
                   "a named file that does not exist", "--transformer-path");
    expect_refused(
        [&] {
            ltx2::find_model_files(
                {.transformer = loose, .text_encoder = pack, .hf_home = base / "empty"});
        },
        "a folder named as LTX-2.5's text encoder", "Gemma 4 file");
    expect_refused(
        [&] {
            ltx2::find_model_files({.generation = ltx2::ModelGeneration::ltx23,
                                    .transformer = loose,
                                    .video_vae = vae,
                                    .audio_vae = vae,
                                    .spatial_upscaler = vae});
        },
        "LTX-2.3 named for LTX-2.5's transformer", "holds LTX-2.5's transformer");
}

void check_ltx23(const fs::path& base) {
    const fs::path home = base / "hf23";
    const fs::path main = snapshot(home, "models--Lightricks--LTX-2.3", kMain, true);
    write_transformer(main / "ltx-2.3-22b-distilled-1.0.safetensors", false);
    touch(main / "ltx-2.3-spatial-upscaler-x2-1.0.safetensors");
    ltx2::ModelFiles files =
        ltx2::find_model_files({.generation = ltx2::ModelGeneration::ltx23, .hf_home = home});
    const fs::path v10 = main / "ltx-2.3-22b-distilled-1.0.safetensors";
    KINOMTL_EXPECT(
        files.generation == ltx2::ModelGeneration::ltx23 && same(files.transformer, v10) &&
            same(files.video_vae, v10) && same(files.audio_vae, v10) &&
            same(files.spatial_upscaler, main / "ltx-2.3-spatial-upscaler-x2-1.0.safetensors") &&
            files.text_encoder.empty() && files.revision == kMain,
        "LTX-2.3 from its main snapshot's checkpoint, the upscaler beside it");
    write_transformer(main / "ltx-2.3-22b-distilled-1.1.safetensors", false);
    files = ltx2::find_model_files({.generation = ltx2::ModelGeneration::ltx23, .hf_home = home});
    KINOMTL_EXPECT(same(files.transformer, main / "ltx-2.3-22b-distilled-1.1.safetensors"),
                   "checkpoint 1.1 before 1.0");
    expect_refused(
        [&] {
            ltx2::find_model_files(
                {.generation = ltx2::ModelGeneration::ltx23, .hf_home = base / "none"});
        },
        "LTX-2.3 without a main snapshot", "hf download Lightricks/LTX-2.3");

    // LTX-2.3's Gemma 3: the variant's main snapshot when it holds config.json, or a named folder.
    const fs::path qat =
        snapshot(home, "models--Lightricks--gemma-3-12b-it-qat-q4_0-unquantized", kOther, true);
    files = ltx2::find_model_files({.generation = ltx2::ModelGeneration::ltx23, .hf_home = home});
    KINOMTL_EXPECT(files.text_encoder.empty() && files.text_encoder_revision.empty(),
                   "a Gemma 3 snapshot without config.json is no text encoder");
    touch(qat / "config.json");
    files = ltx2::find_model_files({.generation = ltx2::ModelGeneration::ltx23, .hf_home = home});
    KINOMTL_EXPECT(same(files.text_encoder, qat) && files.text_encoder_revision == kOther &&
                       files.revision == kMain,
                   "LTX-2.3's Gemma 3 from the QAT repository's main snapshot, its revision apart");
    files = ltx2::find_model_files({.generation = ltx2::ModelGeneration::ltx23,
                                    .gemma_variant = ltx2::GemmaVariant::plain,
                                    .hf_home = home});
    KINOMTL_EXPECT(files.text_encoder.empty(), "the plain variant without its snapshot has none");
    const fs::path plain = snapshot(home, "models--google--gemma-3-12b-it", kMain, true);
    touch(plain / "config.json");
    files = ltx2::find_model_files({.generation = ltx2::ModelGeneration::ltx23,
                                    .gemma_variant = ltx2::GemmaVariant::plain,
                                    .hf_home = home});
    KINOMTL_EXPECT(same(files.text_encoder, plain) && files.text_encoder_revision == kMain,
                   "the plain variant from google/gemma-3-12b-it's main snapshot");
    const fs::path named = base / "named_gemma3";
    fs::create_directories(named);
    files = ltx2::find_model_files(
        {.generation = ltx2::ModelGeneration::ltx23, .text_encoder = named, .hf_home = home});
    KINOMTL_EXPECT(files.text_encoder == named && files.text_encoder_revision.empty(),
                   "a named Gemma 3 folder");
    expect_refused(
        [&] {
            ltx2::find_model_files(
                {.generation = ltx2::ModelGeneration::ltx23, .text_encoder = v10, .hf_home = home});
        },
        "a file named as LTX-2.3's text encoder", "Gemma 3 folder");

    // A checkpoint: its own files, the upscaler beside it, 1.1 before 1.0, else the snapshot's.
    const fs::path mine = base / "ltx23" / "checkpoint.safetensors";
    write_ltx23_checkpoint(mine);
    files = ltx2::find_model_files({.weights = mine, .hf_home = home});
    KINOMTL_EXPECT(
        files.generation == ltx2::ModelGeneration::ltx23 && files.transformer == mine &&
            files.video_vae == mine && files.audio_vae == mine &&
            same(files.spatial_upscaler, main / "ltx-2.3-spatial-upscaler-x2-1.0.safetensors"),
        "a checkpoint's files, the upscaler from the main snapshot");
    touch(base / "ltx23" / "ltx-2.3-spatial-upscaler-x2-1.0.safetensors");
    touch(base / "ltx23" / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors");
    files = ltx2::find_model_files({.weights = mine, .hf_home = home});
    KINOMTL_EXPECT(
        files.spatial_upscaler == base / "ltx23" / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors" &&
            files.revision.empty(),
        "the upscaler beside the checkpoint, 1.1 before 1.0");

    // A named LTX-2.3 transformer: its generation; the VAEs from the snapshot's checkpoint
    // unless both are named, and then the upscaler beside it.
    files = ltx2::find_model_files({.transformer = mine, .hf_home = home});
    KINOMTL_EXPECT(files.generation == ltx2::ModelGeneration::ltx23 && files.transformer == mine &&
                       same(files.video_vae, main / "ltx-2.3-22b-distilled-1.1.safetensors"),
                   "a named LTX-2.3 transformer, its VAEs from the main snapshot");
    files = ltx2::find_model_files({.transformer = mine, .video_vae = mine, .hf_home = home});
    KINOMTL_EXPECT(files.video_vae == mine &&
                       same(files.audio_vae, main / "ltx-2.3-22b-distilled-1.1.safetensors"),
                   "the audio VAE not named, from the main snapshot's checkpoint");
    files = ltx2::find_model_files(
        {.transformer = mine, .video_vae = mine, .audio_vae = mine, .hf_home = base / "none"});
    KINOMTL_EXPECT(
        files.spatial_upscaler == base / "ltx23" / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
        "the transformer and both VAEs named, the upscaler beside the transformer");
}

void check_home_and_hints() {
    const std::string audio = missing_file_hint(ltx2::ModelGeneration::ltx25, "--audio-vae-path");
    KINOMTL_EXPECT(audio.find("--audio-vae-path") != std::string::npos &&
                       audio.find(std::string("hf download Lightricks/LTX-2.5 ") + kAudioVae) !=
                           std::string::npos,
                   "the hint for LTX-2.5's audio VAE: " + audio);
    const std::string upscaler =
        missing_file_hint(ltx2::ModelGeneration::ltx23, "--spatial-upscaler-path");
    KINOMTL_EXPECT(
        upscaler.find("hf download Lightricks/LTX-2.3 "
                      "ltx-2.3-spatial-upscaler-x2-1.1.safetensors") != std::string::npos,
        "the hint for LTX-2.3's upscaler: " + upscaler);
    KINOMTL_EXPECT(generation_name(ltx2::ModelGeneration::ltx23) == "2.3" &&
                       generation_name(ltx2::ModelGeneration::ltx25) == "2.5",
                   "the generations named 2.3 and 2.5");
    const ModelEntry* entry = find_model("ltx2");
    KINOMTL_EXPECT(entry != nullptr && entry->generations.size() == 2 &&
                       entry->generations[0] == generation_name(ltx2::ModelGeneration::ltx23) &&
                       entry->generations[1] == generation_name(ltx2::ModelGeneration::ltx25),
                   "the catalog lists LTX-2's generations by the model files' names");
    const std::string gemma =
        missing_file_hint(ltx2::ModelGeneration::ltx23, "--text-encoder-path");
    const std::string plain = missing_file_hint(ltx2::ModelGeneration::ltx23, "--text-encoder-path",
                                                ltx2::GemmaVariant::plain);
    KINOMTL_EXPECT(gemma.find("hf download Lightricks/gemma-3-12b-it-qat-q4_0-unquantized`") !=
                           std::string::npos &&
                       plain.find("hf download google/gemma-3-12b-it`") != std::string::npos,
                   "the hints for LTX-2.3's Gemma 3, the variant's whole repository: " + gemma);
    KINOMTL_EXPECT(gemma_variant_name(ltx2::GemmaVariant::qat) == "qat" &&
                       gemma_variant_name(ltx2::GemmaVariant::plain) == "plain",
                   "the Gemma variants named qat and plain");

    // The video VAE's: the conv decoder's is each generation's own, the diffusion decoder's
    // LTX-2.5's file for both; no other file's hint changes with the decoder.
    const std::string conv25 = missing_file_hint(ltx2::ModelGeneration::ltx25, "--video-vae-path");
    const std::string conv23 = missing_file_hint(ltx2::ModelGeneration::ltx23, "--video-vae-path");
    KINOMTL_EXPECT(
        conv25.contains(std::string("hf download Lightricks/LTX-2.5 ") + kConvVideoVae + "`") &&
            conv23.contains(
                "hf download Lightricks/LTX-2.3 ltx-2.3-22b-distilled-1.1.safetensors`"),
        "the conv decoder's VAE hints, LTX-2.5's conv file and LTX-2.3's checkpoint: " + conv25 +
            "; " + conv23);
    for (const ltx2::ModelGeneration generation :
         {ltx2::ModelGeneration::ltx23, ltx2::ModelGeneration::ltx25}) {
        const std::string hint =
            missing_file_hint(generation, "--video-vae-path", ltx2::GemmaVariant::qat,
                              ltx2::VideoDecoderKind::diffusion);
        KINOMTL_EXPECT(hint.contains("name it with --video-vae-path, or download it: `hf download "
                                     "Lightricks/LTX-2.5 vae/ltx-2.5-video-vae-bf16.safetensors` "
                                     "(or by hand from https://huggingface.co/Lightricks/LTX-2.5)"),
                       "the diffusion decoder's VAE hint for LTX-" +
                           std::string(generation_name(generation)) + ": " + hint);
    }
    KINOMTL_EXPECT(missing_file_hint(ltx2::ModelGeneration::ltx23, "--audio-vae-path",
                                     ltx2::GemmaVariant::qat, ltx2::VideoDecoderKind::diffusion) ==
                       missing_file_hint(ltx2::ModelGeneration::ltx23, "--audio-vae-path"),
                   "LTX-2.3's audio VAE hint the same with either decoder");
    KINOMTL_EXPECT(video_decoder_name(ltx2::VideoDecoderKind::conv) == "conv" &&
                       video_decoder_name(ltx2::VideoDecoderKind::diffusion) == "diffusion",
                   "the video decoders named conv and diffusion, as --video-vae spells them");
}

// A named adapter's file (find_repository_file): beside --weights-path first, then beside a named
// transformer, each file at its path in the repository, then by its file name, directly or in a
// loras folder there, the first file before its copy in each folder; then at its path in the
// repository's cached main snapshot, kept as found rather than as its blob. A PEFT export's
// adapter_model.safetensors is looked for at its path in the repository alone. Not found, the path
// is empty, with why the snapshot could not be read.
void check_repository_files(const fs::path& base) {
    constexpr const char* kRepo = "owner/Adapters";
    constexpr const char* kFolder = "models--owner--Adapters";
    const std::vector<std::string> files = {"weights/first.safetensors",
                                            "weights/first_comfyui.safetensors"};
    const fs::path home = base / "hf_repository_files";
    const fs::path main = snapshot(home, kFolder, kOther, true);
    // A blob behind the snapshot's link, as the Hub's cache keeps a file.
    const fs::path blob = repo(home, kFolder) / "blobs" / "abc123";
    touch(blob);
    fs::create_directories(main / "weights");
    fs::create_symlink(fs::path("../../../blobs/abc123"), main / files[1]);
    ltx2::RepositoryFile found = ltx2::find_repository_file({.hf_home = home}, kRepo, files);
    KINOMTL_EXPECT(
        same(found.path, main / files[1]) && found.path.filename() == "first_comfyui.safetensors" &&
            fs::is_symlink(found.path) && found.revision == kOther,
        "the copy from the cached main snapshot, at its place there, the snapshot's link "
        "and not its blob, with the snapshot's revision");
    touch(main / files[0]);
    KINOMTL_EXPECT(
        same(ltx2::find_repository_file({.hf_home = home}, kRepo, files).path, main / files[0]),
        "the first file before its copy");

    // Beside --weights-path, before the snapshot: by its own name in a loras folder, then at its
    // place, which comes first.
    const fs::path pack = base / "pack_repository_files";
    write_ltx25(pack, true);
    touch(pack / "loras" / "first_comfyui.safetensors");
    found = ltx2::find_repository_file({.weights = pack, .hf_home = home}, kRepo, files);
    KINOMTL_EXPECT(
        found.path == pack / "loras" / "first_comfyui.safetensors" && found.revision.empty(),
        "the copy by its own name in --weights-path's loras folder, no revision");
    touch(pack / "first.safetensors");
    KINOMTL_EXPECT(
        ltx2::find_repository_file({.weights = pack, .hf_home = home}, kRepo, files).path ==
            pack / "first.safetensors",
        "the first file by its own name before the copy");
    touch(pack / "weights" / "first.safetensors");
    KINOMTL_EXPECT(
        ltx2::find_repository_file({.weights = pack, .hf_home = home}, kRepo, files).path ==
            pack / "weights" / "first.safetensors",
        "the file at its place in the repository before its own name");
    // Beside a named transformer, the pack above its diffusion_models folder.
    const fs::path other = base / "other_repository_files";
    write_ltx25(other);
    touch(other / "loras" / "first.safetensors");
    KINOMTL_EXPECT(ltx2::find_repository_file(
                       {.transformer = other / kTransformer, .hf_home = home}, kRepo, files)
                           .path == other / "loras" / "first.safetensors",
                   "beside a named transformer's pack");
    KINOMTL_EXPECT(
        ltx2::find_repository_file(
            {.weights = pack, .transformer = other / kTransformer, .hf_home = home}, kRepo, files)
                .path == pack / "weights" / "first.safetensors",
        "--weights-path's folder before the named transformer's");

    // A PEFT export's weights only at their path in the repository, which names any export.
    const std::vector<std::string> peft = {"Export/adapter_model.safetensors"};
    touch(pack / "adapter_model.safetensors");
    touch(pack / "loras" / "adapter_model.safetensors");
    KINOMTL_EXPECT(
        ltx2::find_repository_file({.weights = pack, .hf_home = home}, kRepo, peft).path.empty(),
        "an adapter_model.safetensors by its file name alone is not the export");
    touch(pack / "loras" / "Export" / "adapter_model.safetensors");
    KINOMTL_EXPECT(
        ltx2::find_repository_file({.weights = pack, .hf_home = home}, kRepo, peft).path ==
            pack / "loras" / "Export" / "adapter_model.safetensors",
        "the export at its path in the repository, in a loras folder");

    // Not found, and why the snapshot could not be read.
    const fs::path bare = base / "hf_repository_files_bare";
    found = ltx2::find_repository_file({.hf_home = bare}, kRepo, files);
    KINOMTL_EXPECT(found.path.empty() && found.why_not_cached.contains("no cached main ref"),
                   "nothing found, the missing ref said: " + found.why_not_cached);
    KINOMTL_EXPECT(ltx2::download_hint(kRepo, files[0]) ==
                       "download it: `hf download owner/Adapters weights/first.safetensors` (or by "
                       "hand from https://huggingface.co/owner/Adapters)",
                   "the download command of one file");
}

// What a run's transformer is: the generation's dev or distilled file, by its name or at its place
// in the generation's main snapshot under another name; other for any other file.
void check_transformer_kind(const fs::path& base) {
    const fs::path home = base / "hf_transformer_kind";
    const fs::path main = snapshot(home, "models--Lightricks--LTX-2.5", kMain, true);
    write_ltx25(main);
    constexpr const char* kDev25 = "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors";
    write_transformer(main / kDev25, true);
    KINOMTL_EXPECT(ltx2::find_model_files({.hf_home = home}).transformer_kind ==
                       ltx2::TransformerKind::distilled,
                   "the cached distilled transformer");
    const fs::path link = base / "renamed_kind" / "renamed.safetensors";
    fs::create_directories(link.parent_path());
    fs::create_symlink(main / kDev25, link);
    const fs::path named_dev = base / "dev_kind" / fs::path(kDev25).filename();
    write_transformer(named_dev, true);
    for (const fs::path& dev : {main / kDev25, link, named_dev}) {
        KINOMTL_EXPECT(
            ltx2::find_model_files({.transformer = dev, .hf_home = home}).transformer_kind ==
                ltx2::TransformerKind::dev,
            "the dev transformer known: " + dev.string());
    }
    const fs::path mine = base / "mine_kind" / "tuned.safetensors";
    write_transformer(mine, true);
    KINOMTL_EXPECT(
        ltx2::find_model_files({.transformer = mine, .hf_home = home}).transformer_kind ==
            ltx2::TransformerKind::other,
        "a transformer under another name, at no place, is neither");
    // LTX-2.3's distilled checkpoint.
    const fs::path main23 = snapshot(home, "models--Lightricks--LTX-2.3", kOther, true);
    write_transformer(main23 / "ltx-2.3-22b-distilled-1.1.safetensors", false);
    KINOMTL_EXPECT(
        ltx2::find_model_files({.generation = ltx2::ModelGeneration::ltx23, .hf_home = home})
                .transformer_kind == ltx2::TransformerKind::distilled,
        "LTX-2.3's distilled checkpoint");
}

void check_distilled(const fs::path& base) {
    constexpr const char* kDev25 = "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors";
    constexpr const char* kAdapter25 = "loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors";
    constexpr const char* kDev23 = "ltx-2.3-22b-dev.safetensors";
    constexpr const char* kAdapter23 = "ltx-2.3-22b-distilled-lora-384-1.1.safetensors";
    constexpr const char* kDistilled23 = "ltx-2.3-22b-distilled-1.1.safetensors";

    // LTX-2.5's from its main snapshot.
    const fs::path home = base / "hf_distilled";
    const fs::path main = snapshot(home, "models--Lightricks--LTX-2.5", kMain, true);
    write_ltx25(main);
    write_transformer(main / kDev25, true);
    touch(main / kAdapter25);
    ltx2::ModelFiles files = ltx2::find_model_files({.hf_home = home, .distilled = true});
    KINOMTL_EXPECT(files.generation == ltx2::ModelGeneration::ltx25 &&
                       same(files.transformer, main / kDev25) &&
                       same(files.distilled_adapter, main / kAdapter25) &&
                       same(files.video_vae, main / kConvVideoVae) && files.revision == kMain,
                   "LTX-2.5's dev transformer and distilled adapter from its main snapshot");
    files = ltx2::find_model_files({.hf_home = home});
    KINOMTL_EXPECT(same(files.transformer, main / kTransformer) && files.distilled_adapter.empty(),
                   "without the distilled entry, the distilled transformer and no adapter");

    // Beside --weights-path first, by their own names in a pack's root.
    const fs::path pack = base / "pack_distilled";
    write_ltx25(pack, true);
    write_transformer(pack / fs::path(kDev25).filename(), true);
    touch(pack / fs::path(kAdapter25).filename());
    files = ltx2::find_model_files({.weights = pack, .hf_home = home, .distilled = true});
    KINOMTL_EXPECT(same(files.transformer, pack / fs::path(kDev25).filename()) &&
                       same(files.distilled_adapter, pack / fs::path(kAdapter25).filename()),
                   "the dev transformer and the adapter beside --weights-path before the snapshot");

    // A named adapter and a named dev transformer are the ones used; the adapter is then found
    // beside the transformer, in the pack above its diffusion_models folder.
    const fs::path mine = base / "mine" / "adapter.safetensors";
    touch(mine);
    files = ltx2::find_model_files({.hf_home = home, .distilled = true, .distilled_adapter = mine});
    KINOMTL_EXPECT(same(files.distilled_adapter, mine) && same(files.transformer, main / kDev25),
                   "a named adapter");
    files = ltx2::find_model_files(
        {.transformer = pack / fs::path(kDev25).filename(), .hf_home = home, .distilled = true});
    KINOMTL_EXPECT(same(files.transformer, pack / fs::path(kDev25).filename()) &&
                       same(files.distilled_adapter, pack / fs::path(kAdapter25).filename()),
                   "a named dev transformer, the adapter beside it");
    for (const fs::path& distilled :
         {main / kTransformer, pack / fs::path(kTransformer).filename()}) {
        expect_refused(
            [&] {
                ltx2::find_model_files(
                    {.transformer = distilled, .hf_home = home, .distilled = true});
            },
            "a named distilled transformer " + distilled.string(), "would distill again");
    }

    // A missing adapter or dev transformer, with its download command.
    const fs::path bare = base / "hf_distilled_bare";
    write_ltx25(snapshot(bare, "models--Lightricks--LTX-2.5", kMain, true));
    expect_refused([&] { ltx2::find_model_files({.hf_home = bare, .distilled = true}); },
                   "LTX-2.5 without its distilled adapter",
                   "hf download Lightricks/LTX-2.5 " + std::string(kAdapter25));
    touch(repo(bare, "models--Lightricks--LTX-2.5") / "snapshots" / kMain / kAdapter25);
    expect_refused([&] { ltx2::find_model_files({.hf_home = bare, .distilled = true}); },
                   "LTX-2.5 without its dev transformer",
                   "hf download Lightricks/LTX-2.5 " + std::string(kDev25));

    // LTX-2.3's dev checkpoint gives the transformer, its distilled checkpoint the VAEs.
    const fs::path main23 = snapshot(home, "models--Lightricks--LTX-2.3", kOther, true);
    write_transformer(main23 / kDistilled23, false);
    write_transformer(main23 / kDev23, false);
    touch(main23 / kAdapter23);
    touch(main23 / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors");
    files = ltx2::find_model_files(
        {.generation = ltx2::ModelGeneration::ltx23, .hf_home = home, .distilled = true});
    KINOMTL_EXPECT(files.generation == ltx2::ModelGeneration::ltx23 &&
                       same(files.transformer, main23 / kDev23) &&
                       same(files.video_vae, main23 / kDistilled23) &&
                       same(files.audio_vae, main23 / kDistilled23) &&
                       same(files.distilled_adapter, main23 / kAdapter23) &&
                       files.revision == kOther,
                   "LTX-2.3's dev checkpoint and adapter from its main snapshot");
    // Beside an LTX-2.3 checkpoint, which then gives the VAEs.
    const fs::path checkpoint = base / "ltx23_distilled" / "checkpoint.safetensors";
    write_transformer(checkpoint, false);
    write_transformer(checkpoint.parent_path() / kDev23, false);
    touch(checkpoint.parent_path() / kAdapter23);
    files = ltx2::find_model_files({.weights = checkpoint, .hf_home = home, .distilled = true});
    KINOMTL_EXPECT(same(files.transformer, checkpoint.parent_path() / kDev23) &&
                       same(files.video_vae, checkpoint) &&
                       same(files.distilled_adapter, checkpoint.parent_path() / kAdapter23),
                   "LTX-2.3's dev checkpoint and adapter beside --weights-path");
    expect_refused(
        [&] {
            ltx2::find_model_files({.generation = ltx2::ModelGeneration::ltx23,
                                    .transformer = main23 / kDistilled23,
                                    .hf_home = home,
                                    .distilled = true});
        },
        "LTX-2.3's distilled checkpoint as the transformer", "would distill again");
    // The FP8 release's distilled transformer, named beside its dev one, is distilled too.
    const fs::path fp8 = base / "ltx23_fp8";
    write_transformer(fp8 / "ltx-2.3-22b-distilled-fp8.safetensors", false);
    write_transformer(fp8 / "ltx-2.3-22b-dev-fp8.safetensors", false);
    files = ltx2::find_model_files({.generation = ltx2::ModelGeneration::ltx23,
                                    .transformer = fp8 / "ltx-2.3-22b-dev-fp8.safetensors",
                                    .hf_home = home,
                                    .distilled = true});
    KINOMTL_EXPECT(same(files.transformer, fp8 / "ltx-2.3-22b-dev-fp8.safetensors") &&
                       same(files.distilled_adapter, main23 / kAdapter23),
                   "the FP8 dev transformer named, the adapter from LTX-2.3's snapshot");
    expect_refused(
        [&] {
            ltx2::find_model_files({.generation = ltx2::ModelGeneration::ltx23,
                                    .transformer = fp8 / "ltx-2.3-22b-distilled-fp8.safetensors",
                                    .hf_home = home,
                                    .distilled = true});
        },
        "LTX-2.3's FP8 distilled transformer", "would distill again");

    KINOMTL_EXPECT(ltx2::distilled_adapter_strength(ltx2::ModelGeneration::ltx23) == 0.5 &&
                       ltx2::distilled_adapter_strength(ltx2::ModelGeneration::ltx25) == 1.0,
                   "the distilled adapter at 0.5 on LTX-2.3 and 1 on LTX-2.5");
}

// The diffusion decoder's VAE, LTX-2.5's file for either generation.
void check_diffusion_vae(const fs::path& base) {
    constexpr ltx2::VideoDecoderKind kDiffusion = ltx2::VideoDecoderKind::diffusion;
    constexpr ltx2::ModelGeneration kLtx23 = ltx2::ModelGeneration::ltx23;
    const fs::path flat_name = fs::path(kDiffusionVideoVae).filename();
    const fs::path empty = base / "empty";

    // LTX-2.5's main snapshot holds both video VAEs; LTX-2.3's its checkpoint and upscaler.
    const fs::path home = base / "hf_diffusion";
    const fs::path main25 = snapshot(home, "models--Lightricks--LTX-2.5", kMain, true);
    write_ltx25(main25);
    touch(main25 / kDiffusionVideoVae);
    const fs::path main23 = snapshot(home, "models--Lightricks--LTX-2.3", kOther, true);
    const fs::path checkpoint = main23 / "ltx-2.3-22b-distilled-1.1.safetensors";
    write_transformer(checkpoint, false);
    touch(main23 / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors");

    ltx2::ModelFiles files = ltx2::find_model_files({.video_decoder = kDiffusion, .hf_home = home});
    KINOMTL_EXPECT(same(files.video_vae, main25 / kDiffusionVideoVae) &&
                       same(files.transformer, main25 / kTransformer) && files.revision == kMain &&
                       files.video_vae_revision.empty(),
                   "LTX-2.5's diffusion VAE from its main snapshot, its revision the run's");
    files = ltx2::find_model_files({.hf_home = home});
    KINOMTL_EXPECT(same(files.video_vae, main25 / kConvVideoVae),
                   "the conv decoder's VAE by default, beside the diffusion one");

    // LTX-2.3: the checkpoint gives the transformer and the audio VAE, LTX-2.5's main snapshot the
    // video VAE.
    files = ltx2::find_model_files(
        {.generation = kLtx23, .video_decoder = kDiffusion, .hf_home = home});
    KINOMTL_EXPECT(files.generation == kLtx23 && same(files.transformer, checkpoint) &&
                       same(files.audio_vae, checkpoint) &&
                       same(files.video_vae, main25 / kDiffusionVideoVae) &&
                       files.revision == kOther && files.video_vae_revision == kMain,
                   "LTX-2.3's diffusion VAE from LTX-2.5's main snapshot, its revision apart");
    files = ltx2::find_model_files({.generation = kLtx23, .hf_home = home});
    KINOMTL_EXPECT(same(files.video_vae, checkpoint) && files.video_vae_revision.empty(),
                   "LTX-2.3's conv decoder reads its checkpoint's VAE");

    // Beside --weights-path by its own name; beside a named transformer, in the pack above its
    // diffusion_models folder, at its place in LTX-2.5's repository.
    const fs::path weights = base / "ltx23_beside" / "checkpoint.safetensors";
    write_transformer(weights, false);
    touch(weights.parent_path() / flat_name);
    files =
        ltx2::find_model_files({.weights = weights, .video_decoder = kDiffusion, .hf_home = home});
    KINOMTL_EXPECT(files.transformer == weights && files.audio_vae == weights &&
                       same(files.video_vae, weights.parent_path() / flat_name) &&
                       files.video_vae_revision.empty(),
                   "beside --weights-path by its own name, before LTX-2.5's main snapshot");
    const fs::path named = base / "ltx23_pack" / "diffusion_models" / "transformer.safetensors";
    write_transformer(named, false);
    touch(base / "ltx23_pack" / kDiffusionVideoVae);
    files = ltx2::find_model_files(
        {.transformer = named, .video_decoder = kDiffusion, .hf_home = home});
    KINOMTL_EXPECT(files.transformer == named && same(files.audio_vae, checkpoint) &&
                       same(files.video_vae, base / "ltx23_pack" / kDiffusionVideoVae) &&
                       files.video_vae_revision.empty(),
                   "beside a named LTX-2.3 transformer, at its place");

    // With the transformer and the audio VAE named, LTX-2.3 needs no checkpoint; not finding the
    // VAE is no error here.
    const fs::path home25 = base / "hf_diffusion25";
    const fs::path only25 = snapshot(home25, "models--Lightricks--LTX-2.5", kOther, true);
    touch(only25 / flat_name);
    const fs::path loose = base / "ltx23_loose" / "transformer.safetensors";
    write_transformer(loose, false);
    files = ltx2::find_model_files({.transformer = loose,
                                    .video_decoder = kDiffusion,
                                    .audio_vae = loose,
                                    .spatial_upscaler = loose,
                                    .hf_home = home25});
    KINOMTL_EXPECT(same(files.video_vae, only25 / flat_name) &&
                       files.video_vae_revision == kOther && files.revision.empty(),
                   "the transformer and the audio VAE named, no LTX-2.3 snapshot needed, the VAE "
                   "by its own name in LTX-2.5's");
    expect_refused(
        [&] {
            ltx2::find_model_files({.transformer = loose,
                                    .audio_vae = loose,
                                    .spatial_upscaler = loose,
                                    .hf_home = home25});
        },
        "the conv decoder's LTX-2.3 VAE, unnamed, without LTX-2.3's snapshot",
        "hf download Lightricks/LTX-2.3");
    files = ltx2::find_model_files({.transformer = loose,
                                    .video_decoder = kDiffusion,
                                    .audio_vae = loose,
                                    .spatial_upscaler = loose,
                                    .hf_home = empty});
    KINOMTL_EXPECT(files.video_vae.empty() && files.video_vae_revision.empty(),
                   "LTX-2.3's diffusion VAE, nowhere, is no error here");

    // An LTX-2.5 pack: at its place or by its own name, and refused, naming it, without it.
    const fs::path pack = base / "pack_diffusion";
    write_ltx25(pack);
    touch(pack / kDiffusionVideoVae);
    files =
        ltx2::find_model_files({.weights = pack, .video_decoder = kDiffusion, .hf_home = empty});
    KINOMTL_EXPECT(same(files.video_vae, pack / kDiffusionVideoVae),
                   "a pack directory's diffusion VAE at its place");
    const fs::path flat = base / "pack_diffusion_flat";
    write_ltx25(flat, true);
    touch(flat / flat_name);
    files =
        ltx2::find_model_files({.weights = flat, .video_decoder = kDiffusion, .hf_home = empty});
    KINOMTL_EXPECT(same(files.video_vae, flat / flat_name),
                   "a pack directory's diffusion VAE by its own name");
    const fs::path conv_pack = base / "pack_conv";
    write_ltx25(conv_pack);
    expect_refused(
        [&] { ltx2::find_model_files({.weights = conv_pack, .video_decoder = kDiffusion}); },
        "a pack directory without the diffusion VAE", kDiffusionVideoVae);

    // A named transformer's pack without it gives way to the main snapshot, which must hold it; a
    // folder holding no other pack file is a pack.
    files = ltx2::find_model_files(
        {.transformer = conv_pack / kTransformer, .video_decoder = kDiffusion, .hf_home = home});
    KINOMTL_EXPECT(same(files.video_vae, main25 / kDiffusionVideoVae) &&
                       same(files.text_encoder, main25 / kTextEncoder) && files.revision == kMain,
                   "a named transformer's pack without the diffusion VAE, the main snapshot's");
    const fs::path conv_home = base / "hf_conv";
    write_ltx25(snapshot(conv_home, "models--Lightricks--LTX-2.5", kMain, true));
    expect_refused(
        [&] { ltx2::find_model_files({.video_decoder = kDiffusion, .hf_home = conv_home}); },
        "LTX-2.5's main snapshot without the diffusion VAE",
        std::string("lacks ") + kDiffusionVideoVae);
    const fs::path lone = base / "lone" / "transformer.safetensors";
    write_transformer(lone, true);
    touch(lone.parent_path() / flat_name);
    const fs::path encoder = base / "lone_encoder.safetensors";
    touch(encoder);
    files = ltx2::find_model_files({.transformer = lone,
                                    .text_encoder = encoder,
                                    .video_decoder = kDiffusion,
                                    .hf_home = empty});
    KINOMTL_EXPECT(same(files.video_vae, lone.parent_path() / flat_name),
                   "a named transformer's folder whose only pack file is the diffusion VAE");

    // A named one is the one used when it holds the diffusion decoder. A conv VAE, an LTX-2.3
    // checkpoint and a file with both decoders are the conv decoder's, and a file with neither
    // nobody's: each is refused with where to get the diffusion VAE.
    const fs::path vae = base / "named" / "diffusion.safetensors";
    write_tensors(vae, {"decoder.conv_in.weight"});
    for (const ltx2::ModelGeneration generation : {kLtx23, ltx2::ModelGeneration::ltx25}) {
        files = ltx2::find_model_files({.generation = generation,
                                        .video_vae = vae,
                                        .video_decoder = kDiffusion,
                                        .hf_home = home});
        KINOMTL_EXPECT(files.video_vae == vae && files.video_vae_revision.empty(),
                       "a named diffusion VAE for LTX-" + std::string(generation_name(generation)));
    }
    const fs::path conv_vae = base / "named" / "conv.safetensors";
    write_tensors(conv_vae, {"decoder.conv_in.conv.weight"});
    const fs::path ltx23_vae = base / "named" / "ltx23.safetensors";
    write_ltx23_checkpoint(ltx23_vae);
    const fs::path both = base / "named" / "both.safetensors";
    write_tensors(both, {"decoder.conv_in.weight", "decoder.conv_in.conv.weight"});
    for (const fs::path& named_vae : {conv_vae, ltx23_vae, both}) {
        expect_refused(
            [&] {
                ltx2::find_model_files(
                    {.video_vae = named_vae, .video_decoder = kDiffusion, .hf_home = home});
            },
            named_vae.filename().string() + " named for the diffusion decoder",
            "has no diffusion video decoder; it holds the conv video decoder, which --video-vae "
            "conv decodes with; the diffusion decoder's VAE is LTX-2.5's: name it with "
            "--video-vae-path, or download it: `hf download Lightricks/LTX-2.5 " +
                std::string(kDiffusionVideoVae) + "`");
    }
    const fs::path neither = base / "named" / "neither.safetensors";
    write_tensors(neither, {"decoder.conv_out.weight"});
    expect_refused(
        [&] {
            ltx2::find_model_files({.generation = kLtx23,
                                    .video_vae = neither,
                                    .video_decoder = kDiffusion,
                                    .hf_home = home});
        },
        "a file without a video decoder named for the diffusion decoder",
        "has no diffusion video decoder; the diffusion decoder's VAE is LTX-2.5's");
}

// A video VAE named for the conv decoder, read for it before the run as one named for the
// diffusion decoder is.
void check_named_conv_vae(const fs::path& base) {
    constexpr ltx2::ModelGeneration kLtx23 = ltx2::ModelGeneration::ltx23;
    constexpr ltx2::ModelGeneration kLtx25 = ltx2::ModelGeneration::ltx25;
    const fs::path home = base / "hf_conv_named";
    write_ltx25(snapshot(home, "models--Lightricks--LTX-2.5", kMain, true));
    const fs::path main23 = snapshot(home, "models--Lightricks--LTX-2.3", kOther, true);
    write_transformer(main23 / "ltx-2.3-22b-distilled-1.1.safetensors", false);
    touch(main23 / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors");

    // A conv VAE file and an LTX-2.3 checkpoint hold the conv decoder, and serve either
    // generation.
    const fs::path conv_vae = base / "named_conv" / "conv.safetensors";
    write_tensors(conv_vae, {"decoder.conv_in.conv.weight"});
    const fs::path checkpoint = base / "named_conv" / "ltx23.safetensors";
    write_ltx23_checkpoint(checkpoint);
    for (const ltx2::ModelGeneration generation : {kLtx23, kLtx25}) {
        for (const fs::path& named : {conv_vae, checkpoint}) {
            const ltx2::ModelFiles files = ltx2::find_model_files(
                {.generation = generation, .video_vae = named, .hf_home = home});
            KINOMTL_EXPECT(files.video_vae == named && files.generation == generation,
                           named.filename().string() + " named for LTX-" +
                               std::string(generation_name(generation)) + "'s conv decoder");
        }
    }

    // A diffusion VAE is the diffusion decoder's, and a file with neither decoder nobody's: each
    // is refused with where the generation's conv VAE is.
    const fs::path diffusion_vae = base / "named_conv" / "diffusion.safetensors";
    write_tensors(diffusion_vae, {"decoder.conv_in.weight"});
    const fs::path neither = base / "named_conv" / "neither.safetensors";
    write_tensors(neither, {"decoder.conv_out.weight"});
    const std::string holds_other =
        "has no conv video decoder; it holds the diffusion video decoder, which --video-vae "
        "diffusion decodes with; ";
    const std::string ltx25_conv =
        std::string(
            "the conv decoder's VAE is LTX-2.5's: name it with --video-vae-path, or "
            "download it: `hf download Lightricks/LTX-2.5 ") +
        kConvVideoVae + "`";
    const std::string ltx23_conv =
        "the conv decoder's VAE is LTX-2.3's: name it with --video-vae-path, or download it: `hf "
        "download Lightricks/LTX-2.3 ltx-2.3-22b-distilled-1.1.safetensors`";
    expect_refused([&] { ltx2::find_model_files({.video_vae = diffusion_vae, .hf_home = home}); },
                   "a diffusion VAE named for LTX-2.5's conv decoder", holds_other + ltx25_conv);
    expect_refused(
        [&] {
            ltx2::find_model_files(
                {.generation = kLtx23, .video_vae = diffusion_vae, .hf_home = home});
        },
        "a diffusion VAE named for LTX-2.3's conv decoder", holds_other + ltx23_conv);
    expect_refused([&] { ltx2::find_model_files({.video_vae = neither, .hf_home = home}); },
                   "a file without a video decoder named for the conv decoder",
                   "has no conv video decoder; " + ltx25_conv);

    // A file that is no safetensors file stops here too, by what is wrong with it.
    const fs::path placeholder = base / "named_conv" / "placeholder.safetensors";
    touch(placeholder);
    for (const ltx2::VideoDecoderKind decoder :
         {ltx2::VideoDecoderKind::conv, ltx2::VideoDecoderKind::diffusion}) {
        expect_refused(
            [&] {
                ltx2::find_model_files(
                    {.video_vae = placeholder, .video_decoder = decoder, .hf_home = home});
            },
            "a one-byte file named for the " + std::string(video_decoder_name(decoder)) +
                " decoder",
            placeholder.string() + ": at 1 bytes it is too short for a safetensors file");
    }
}

}  // namespace

// An HDR conversion's IC-LoRA: from its repository's main snapshot, beside --weights-path first, in
// a loras folder there too; looked for by any LTX-2.3 HDR run, by an LTX-2.5 one only with a
// reference, and never without --hdr; and none found is no error.
void check_hdr_adapter(const fs::path& base) {
    constexpr const char* kIc25 = "ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors";
    constexpr const char* kIc23 = "ltx-2.3-22b-ic-lora-hdr-0.9.safetensors";
    const fs::path home = base / "hf_hdr";
    write_ltx25(snapshot(home, "models--Lightricks--LTX-2.5", kMain, true));
    const fs::path ic =
        snapshot(home, "models--Lightricks--LTX-2.5-22b-IC-LoRA-SDR-To-HDR", kOther, true) / kIc25;
    touch(ic);
    ltx2::ModelFiles files =
        ltx2::find_model_files({.hf_home = home, .hdr = true, .hdr_reference = true});
    KINOMTL_EXPECT(same(files.hdr_adapter, ic) && files.revision == kMain,
                   "LTX-2.5's IC-LoRA from its own repository's main snapshot");
    KINOMTL_EXPECT(ltx2::find_model_files({.hf_home = home, .hdr = true}).hdr_adapter.empty() &&
                       ltx2::find_model_files({.hf_home = home}).hdr_adapter.empty(),
                   "native LTX-2.5 HDR and an SDR run look for none");
    const fs::path pack = base / "pack_hdr";
    write_ltx25(pack, true);
    touch(pack / "loras" / kIc25);
    files = ltx2::find_model_files(
        {.weights = pack, .hf_home = home, .hdr = true, .hdr_reference = true});
    KINOMTL_EXPECT(same(files.hdr_adapter, pack / "loras" / kIc25),
                   "beside --weights-path, in its loras folder, before the snapshot");

    // LTX-2.3: any HDR run looks, beside a named checkpoint first; none found is no error.
    const fs::path checkpoint = base / "ltx23_hdr" / "ltx-2.3-22b-distilled-1.1.safetensors";
    write_transformer(checkpoint, false);
    files = ltx2::find_model_files(
        {.weights = checkpoint, .spatial_upscaler = checkpoint, .hf_home = home, .hdr = true});
    KINOMTL_EXPECT(files.generation == ltx2::ModelGeneration::ltx23 && files.hdr_adapter.empty(),
                   "LTX-2.3's IC-LoRA, nowhere, is no error here");
    touch(checkpoint.parent_path() / kIc23);
    files = ltx2::find_model_files(
        {.weights = checkpoint, .spatial_upscaler = checkpoint, .hf_home = home, .hdr = true});
    KINOMTL_EXPECT(same(files.hdr_adapter, checkpoint.parent_path() / kIc23),
                   "LTX-2.3's IC-LoRA beside its checkpoint, for any HDR run");
}

constexpr const char* kConnectorKey =
    "model.diffusion_model.video_embeddings_connector.learnable_registers";

// A Diffusers transformer folder of one file: LTX-2.5's holds the keyframe embedding, LTX-2.3's
// does not.
void write_diffusers_folder(const fs::path& folder, bool ltx25) {
    write_tensors(folder / "diffusion_pytorch_model.safetensors",
                  {ltx25 ? "keyframes_abs_pos_embedding" : "proj_in.weight"});
}

// A Diffusers transformer folder as --transformer-path, of either generation: its generation is
// found from its tensors and its text connectors are the generation's stock file's, LTX-2.3's
// --weights-path checkpoint or the main snapshot's distilled checkpoint, then dev, LTX-2.5's
// distilled transformer file beside the named files (a pack above the folder) or in the main
// snapshot, then dev; none found is no error here. A named native transformer file that holds
// the connectors is its own source, one without them takes the stock file's. A pipeline's
// connectors folder beside the named folder is recorded as unread. A directory that is not a
// transformer folder, and a folder of the other generation than --model-generation, are refused.
// cached_connectors and cached_gemma3 find the cache's files with their revisions, and say why not.
void check_diffusers_transformer(const fs::path& base) {
    const fs::path home = base / "hf_diffusers";
    const fs::path ltx25_main = snapshot(home, "models--Lightricks--LTX-2.5", kMain, true);
    write_ltx25(ltx25_main);
    const fs::path ltx23_main = snapshot(home, "models--Lightricks--LTX-2.3", kOther, true);
    write_ltx23_checkpoint(ltx23_main / "ltx-2.3-22b-distilled-1.1.safetensors");
    touch(ltx23_main / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors");

    // LTX-2.5's folder: its generation from its tensors, the connectors from the snapshot.
    const fs::path pipeline = base / "pipeline25";
    write_diffusers_folder(pipeline / "transformer", true);
    ltx2::ModelFiles files =
        ltx2::find_model_files({.transformer = pipeline / "transformer/", .hf_home = home});
    KINOMTL_EXPECT(files.generation == ltx2::ModelGeneration::ltx25 &&
                       files.transformer == fs::absolute(pipeline / "transformer") &&
                       same(files.connectors, ltx25_main / kTransformer) &&
                       same(files.video_vae, ltx25_main / kConvVideoVae) &&
                       files.unread_connectors.empty() && files.revision == kMain,
                   "an LTX-2.5 Diffusers folder takes its connectors from LTX-2.5's snapshot");
    // A pipeline's own connectors folder beside it is not read.
    fs::create_directories(pipeline / "connectors");
    files = ltx2::find_model_files({.transformer = pipeline / "transformer", .hf_home = home});
    KINOMTL_EXPECT(files.unread_connectors == fs::absolute(pipeline / "connectors") &&
                       same(files.connectors, ltx25_main / kTransformer),
                   "a pipeline's connectors folder beside the transformer folder is recorded as "
                   "unread");
    // An LTX-2.5 pack above the folder gives its own transformer file's connectors.
    const fs::path pack = base / "pack25";
    write_transformer(pack / kTransformer, true);
    write_diffusers_folder(pack / "fine_tune", true);
    files = ltx2::find_model_files({.transformer = pack / "fine_tune", .hf_home = home});
    KINOMTL_EXPECT(same(files.connectors, pack / kTransformer),
                   "the connectors of the pack beside the folder come first");
    // Without a snapshot or a pack: none, which a run that encodes a prompt refuses.
    files = ltx2::find_model_files(
        {.transformer = pipeline / "transformer", .hf_home = base / "no_home"});
    KINOMTL_EXPECT(files.connectors.empty() &&
                       ltx2::connectors_hint(ltx2::ModelGeneration::ltx25)
                           .contains("hf download Lightricks/LTX-2.5 " + std::string(kTransformer)),
                   "no connectors without a stock file, and the hint names the download");

    // LTX-2.3's folder: the connectors from the main snapshot's checkpoint, or --weights-path.
    write_diffusers_folder(base / "pipeline23" / "transformer", false);
    files = ltx2::find_model_files(
        {.transformer = base / "pipeline23" / "transformer", .hf_home = home});
    KINOMTL_EXPECT(
        files.generation == ltx2::ModelGeneration::ltx23 &&
            same(files.connectors, ltx23_main / "ltx-2.3-22b-distilled-1.1.safetensors") &&
            same(files.video_vae, files.connectors),
        "an LTX-2.3 Diffusers folder takes its connectors from the snapshot's checkpoint");
    const fs::path checkpoint = base / "own23" / "ltx-2.3-22b-distilled-1.1.safetensors";
    write_ltx23_checkpoint(checkpoint);
    files = ltx2::find_model_files({.weights = checkpoint,
                                    .transformer = base / "pipeline23" / "transformer",
                                    .hf_home = home});
    KINOMTL_EXPECT(same(files.connectors, checkpoint),
                   "an LTX-2.3 folder takes its connectors from --weights-path's checkpoint");

    // Named native files: their own connectors when they hold them, the stock file's otherwise.
    const fs::path with = base / "native" / "with.safetensors";
    write_tensors(with, {"model.diffusion_model.keyframes_abs_pos_embedding", kConnectorKey});
    files = ltx2::find_model_files({.transformer = with, .hf_home = home});
    KINOMTL_EXPECT(files.connectors == files.transformer,
                   "a transformer file with connectors is their source");
    const fs::path without = base / "native" / "without.safetensors";
    write_transformer(without, true);
    files = ltx2::find_model_files({.transformer = without, .hf_home = home});
    KINOMTL_EXPECT(same(files.connectors, ltx25_main / kTransformer),
                   "a transformer file without connectors takes the stock file's");

    // Refusals.
    fs::create_directories(base / "not_a_folder");
    expect_refused(
        [&] { ltx2::find_model_files({.transformer = base / "not_a_folder", .hf_home = home}); },
        "a directory that is not a transformer folder",
        "is a folder that is not a Diffusers transformer folder, which holds "
        "diffusion_pytorch_model.safetensors.index.json");
    expect_refused(
        [&] {
            ltx2::find_model_files({.generation = ltx2::ModelGeneration::ltx23,
                                    .transformer = pipeline / "transformer",
                                    .hf_home = home});
        },
        "an LTX-2.5 folder for --model-generation 2.3", "holds LTX-2.5's transformer");

    // The cache lookups, for a generation other than the run's.
    const ltx2::CachedFile ltx23 = ltx2::cached_connectors(home, ltx2::ModelGeneration::ltx23);
    KINOMTL_EXPECT(
        same(ltx23.path, ltx23_main / "ltx-2.3-22b-distilled-1.1.safetensors") &&
            ltx23.revision == kOther,
        "LTX-2.3's stock connectors are the snapshot's distilled checkpoint, with its revision");
    const fs::path dev_only = snapshot(base / "hf_dev", "models--Lightricks--LTX-2.3", kMain, true);
    write_ltx23_checkpoint(dev_only / "ltx-2.3-22b-dev.safetensors");
    KINOMTL_EXPECT(same(ltx2::cached_connectors(base / "hf_dev", ltx2::ModelGeneration::ltx23).path,
                        dev_only / "ltx-2.3-22b-dev.safetensors"),
                   "without a distilled checkpoint, LTX-2.3's dev one");
    const ltx2::CachedFile none =
        ltx2::cached_connectors(base / "no_home", ltx2::ModelGeneration::ltx25);
    KINOMTL_EXPECT(none.path.empty() && none.why_not.contains("no cached main ref"),
                   "no stock connectors without a snapshot, saying why: " + none.why_not);
    const ltx2::CachedFile gemma = ltx2::cached_gemma3(home, ltx2::GemmaVariant::qat);
    KINOMTL_EXPECT(gemma.path.empty() && !gemma.why_not.empty(),
                   "no Gemma 3 folder without its snapshot, saying why");
    const fs::path qat =
        snapshot(home, "models--Lightricks--gemma-3-12b-it-qat-q4_0-unquantized", kMain, true);
    touch(qat / "config.json");
    const ltx2::CachedFile found = ltx2::cached_gemma3(home, ltx2::GemmaVariant::qat);
    KINOMTL_EXPECT(same(found.path, qat) && found.revision == kMain,
                   "the QAT Gemma 3 folder from its snapshot, with its revision");
}

int main() {
    return test::run("model_files", [] {
        test::TemporaryDirectory directory;
        check_snapshots(directory.path / "snapshots");
        check_ltx25(directory.path);
        check_ltx23(directory.path);
        check_home_and_hints();
        check_distilled(directory.path);
        check_repository_files(directory.path);
        check_transformer_kind(directory.path);
        check_hdr_adapter(directory.path);
        check_diffusion_vae(directory.path);
        check_named_conv_vae(directory.path);
        check_diffusers_transformer(directory.path);
    });
}
