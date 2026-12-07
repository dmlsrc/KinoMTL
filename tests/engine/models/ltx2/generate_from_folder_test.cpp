// A run whose transformer is a Diffusers transformer folder (generate.hpp), against the same small
// transformer written as a native file, for an LTX-2.5-shaped transformer (the keyframe embedding,
// a video feed-forward without biases) and an LTX-2.3-shaped one (biases, no keyframes), each in
// three shards: from a text station, its stage-1 and final latents are the native file's, bit for
// bit; a stage-2 restart of the native run's stage-1 latents from the folder gives its final
// latents, and a decode restart from the folder its frames. From a prompt, encoded with the
// connectors of a native file of the generation that the request names, a draft's latents are
// those of the native transformer's draft with the same connectors; its text station records that
// generation and the text encoder named, and conditions a run of it without a warning, while a
// station of the other generation conditions it with one. A run from a folder that encodes a
// prompt without a connectors file, or that names no video VAE, is refused before it starts.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "engine/models/ltx2/stations.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/generate.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "tests/engine/models/ltx2/diffusion_vae_fixture.hpp"
#include "tests/engine/models/ltx2/ltx_checkpoint.hpp"
#include "tests/engine/models/ltx2/prompt_fixture.hpp"
#include "tests/engine/models/ltx2/upscaler_checkpoint.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;

// The connectors' widths (text_encoder_fixture.hpp), so that a prompt's context fits.
constexpr test::LtxSizes kSizes{256, 2, 1024, 128, 2, 512, 128, 256, 2};
constexpr std::int64_t kContext = 9;

// Whether two stations hold the same tensors under the same names, bit for bit.
bool same_tensors(const fs::path& a_path, const fs::path& b_path) {
    const runtime::SafetensorsFile a(a_path), b(b_path);
    if (a.tensors().size() != b.tensors().size()) {
        return false;
    }
    for (const runtime::TensorInfo& x : a.tensors()) {
        const runtime::TensorInfo* y = b.find(x.name);
        if (y == nullptr || x.shape != y->shape || x.dtype != y->dtype ||
            !std::ranges::equal(a.bytes(x), b.bytes(*y))) {
            return false;
        }
    }
    return true;
}

runtime::TensorView rows(std::vector<_Float16>& values, std::int64_t width) {
    const std::int64_t shape[] = {kContext, width};
    return runtime::TensorView::dense(runtime::DType::f16, shape, 0,
                                      runtime::HostBytes(std::as_bytes(std::span(values))));
}

void check_generation(const fs::path& base, ltx2::ModelGeneration generation) {
    const bool ltx25 = generation == ltx2::ModelGeneration::ltx25;
    const std::string label = ltx25 ? "LTX-2.5" : "LTX-2.3";
    const fs::path directory = base / label;
    fs::create_directories(directory);
    const fs::path native = directory / "native.safetensors";
    const fs::path folder = directory / "transformer";
    test::write_native_and_diffusers(native, folder, kSizes, !ltx25, ltx25, ltx25 ? 2031 : 2032, 3);
    const fs::path upscaler = directory / "upscaler.safetensors";
    const fs::path vae = directory / "vae.safetensors";
    test::upscaler::write_files(upscaler, vae, test::upscaler::make_model(2027, kSizes.latent));
    const fs::path station = directory / "text.safetensors";
    std::vector<_Float16> video =
        test::normal_f16(static_cast<std::size_t>(kContext * kSizes.video), 0.0f, 1.0f, 3);
    std::vector<_Float16> audio =
        test::normal_f16(static_cast<std::size_t>(kContext * kSizes.audio), 0.0f, 1.0f, 4);
    ltx2::write_text_station(station, nullptr, rows(video, kSizes.video), rows(audio, kSizes.audio),
                             "a paper boat", generation, {});

    // The whole run from a station, from the native file and from the folder.
    ltx2::GenerateRequest request;
    request.text_conditioning = station;
    request.spatial_upscaler = upscaler;
    request.video_vae = vae;
    request.audio_vae = vae;  // named, as a folder's run must; nothing decodes audio
    request.width = 128;
    request.height = 128;
    request.frames = 9;
    const auto run = [&](const fs::path& transformer, const std::string& name) {
        ltx2::GenerateRequest whole = request;
        whole.transformer = transformer;
        whole.stage1_latents = directory / (name + "_stage1.safetensors");
        whole.final_latents = directory / (name + "_final.safetensors");
        ltx2::run_generate(whole);
        return whole;
    };
    const ltx2::GenerateRequest from_native = run(native, "native");
    const ltx2::GenerateRequest from_folder = run(folder, "folder");
    KINOMTL_EXPECT(same_tensors(from_native.stage1_latents, from_folder.stage1_latents) &&
                       same_tensors(from_native.final_latents, from_folder.final_latents),
                   label + ": the run from the folder gives the native file's latents");

    // A stage-2 restart of the native run's stage-1 latents, from the folder.
    ltx2::GenerateRequest finish = request;
    finish.transformer = folder;
    finish.restart = ltx2::GenerateRequest::Restart::stage2;
    finish.restart_latents = from_native.stage1_latents;
    finish.final_latents = directory / "restart_final.safetensors";
    ltx2::run_generate(finish);
    KINOMTL_EXPECT(same_tensors(finish.final_latents, from_native.final_latents),
                   label +
                       ": a stage-2 restart from the folder gives the native run's final "
                       "latents");

    // A decode restart of the final latents, from each, through the small diffusion decoder.
    const fs::path decoder = directory / "diffusion_vae.safetensors";
    test::diffusion_vae::write_model(decoder, 7, {}, kSizes.latent);
    const auto decode = [&](const fs::path& transformer, const std::string& name) {
        ltx2::GenerateRequest decoding;
        decoding.transformer = transformer;
        decoding.video_vae = decoder;
        decoding.video_decoder = ltx2::VideoDecoderKind::diffusion;
        decoding.restart = ltx2::GenerateRequest::Restart::decode;
        decoding.restart_latents = from_native.final_latents;
        decoding.width = request.width;
        decoding.height = request.height;
        decoding.frames = request.frames;
        decoding.generate_audio = false;
        decoding.frames_out = directory / (name + "_frames.safetensors");
        ltx2::run_generate(decoding);
        return decoding.frames_out;
    };
    KINOMTL_EXPECT(same_tensors(decode(native, "native"), decode(folder, "folder")),
                   label + ": a decode restart from the folder gives the native run's frames");

    // A prompt, encoded with the connectors of a native file of the generation: drafts from the
    // native transformer, which holds none, and from the folder.
    fs::create_directories(directory / "text_model");
    const test::TextModel text = test::write_text_model(directory / "text_model", generation);
    ltx2::GenerateRequest prompted = request;
    prompted.text_conditioning.clear();
    prompted.prompt = "a paper boat";
    prompted.text_encoder = text.gemma;
    prompted.connectors = text.transformer;
    prompted.stop_after_stage1 = true;
    const auto draft = [&](const fs::path& transformer, const std::string& name) {
        ltx2::GenerateRequest one = prompted;
        one.transformer = transformer;
        one.stage1_latents = directory / (name + "_prompt_stage1.safetensors");
        ltx2::run_generate(one);
        return one.stage1_latents;
    };
    const fs::path native_draft = draft(native, "native");
    KINOMTL_EXPECT(same_tensors(native_draft, draft(folder, "folder")) &&
                       !same_tensors(native_draft, from_native.stage1_latents),
                   label +
                       ": a prompt's draft from the folder gives the native transformer's "
                       "with the same connectors, which differs from the station's");

    // The prompt's text station records the generation of the connectors that encoded it and the
    // text encoder named. A draft from it runs without a warning; one from a station of the other
    // generation warns, naming it, and runs.
    ltx2::GenerateRequest saving = prompted;
    saving.transformer = native;
    saving.stage1_latents = directory / "saving_stage1.safetensors";
    saving.text_conditioning_output = directory / "saved_text.safetensors";
    ltx2::run_generate(saving);
    const auto metadata = ltx2::station_metadata(saving.text_conditioning_output);
    const auto value = [&](const std::string& key) {
        const auto found = metadata.find(key);
        return found == metadata.end() ? std::string("(none)") : found->second;
    };
    KINOMTL_EXPECT(value("generation") == label && value("text_encoder") == text.gemma.string(),
                   label + ": the prompt's station records its generation and text encoder, not " +
                       value("generation") + " and " + value("text_encoder"));
    const auto warnings_of = [&](const fs::path& text_station, const std::string& name) {
        ltx2::GenerateRequest drafted = request;
        drafted.transformer = native;
        drafted.text_conditioning = text_station;
        drafted.stop_after_stage1 = true;
        drafted.stage1_latents = directory / (name + "_stage1.safetensors");
        std::vector<std::string> warnings;
        drafted.events = [&warnings](const ltx2::GenerateEvent& event) {
            if (event.kind == ltx2::GenerateEvent::Kind::warning) {
                warnings.emplace_back(event.message);
            }
        };
        ltx2::run_generate(drafted);
        return warnings;
    };
    const fs::path other = directory / "other_generation_text.safetensors";
    ltx2::write_text_station(
        other, nullptr, rows(video, kSizes.video), rows(audio, kSizes.audio), "a paper boat",
        ltx25 ? ltx2::ModelGeneration::ltx23 : ltx2::ModelGeneration::ltx25, {});
    const std::vector<std::string> warned = {
        other.string() + ": this text station was encoded for " +
        (ltx25 ? "LTX-2.3, not LTX-2.5; LTX-2.5 follows LTX-2.3's text poorly"
               : "LTX-2.5, not LTX-2.3")};
    const std::vector<std::string> own = warnings_of(saving.text_conditioning_output, "own_text");
    const std::vector<std::string> crossed = warnings_of(other, "other_text");
    KINOMTL_EXPECT(own.empty() && crossed == warned,
                   label +
                       ": a station of the run's generation conditions it without a warning, "
                       "and one of the other generation with one: " +
                       (crossed.empty() ? std::string("none") : crossed.front()));

    // Refused before it starts: a folder run that encodes a prompt without connectors, or that
    // names no video VAE.
    ltx2::GenerateRequest no_connectors = prompted;
    no_connectors.transformer = folder;
    no_connectors.connectors.clear();
    no_connectors.stage1_latents = directory / "refused_stage1.safetensors";
    test::expect_refused([&] { ltx2::run_generate(no_connectors); },
                         label + ": a folder run that encodes a prompt without connectors",
                         "is a Diffusers transformer folder, which holds no text connectors");
    ltx2::GenerateRequest no_vae = request;
    no_vae.transformer = folder;
    no_vae.video_vae.clear();
    no_vae.stage1_latents = directory / "refused_stage1.safetensors";
    test::expect_refused([&] { ltx2::run_generate(no_vae); },
                         label + ": a folder run without a video VAE", "holds no VAE");
    KINOMTL_EXPECT(!fs::exists(no_connectors.stage1_latents),
                   label + ": the refused runs wrote nothing");
}

}  // namespace

int main() {
    return test::run("generate_from_folder", [] {
        const test::TemporaryDirectory directory;
        check_generation(directory.path, ltx2::ModelGeneration::ltx25);
        check_generation(directory.path, ltx2::ModelGeneration::ltx23);
    });
}
