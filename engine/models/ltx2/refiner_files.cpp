#include <system_error>

#include "engine/models/ltx2/model_files.hpp"
#include "engine/models/ltx2/transformer_files.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/refiner.hpp"

namespace kinomtl::ltx2 {

namespace {

// "LTX-2.3" or "LTX-2.5".
std::string ltx(ModelGeneration generation) {
    return "LTX-" + std::string(generation_name(generation));
}

}  // namespace

std::string_view refiner_name(RefinerKind kind) noexcept {
    switch (kind) {
        case RefinerKind::sol23:
            return "sol23";
        case RefinerKind::sol25:
            return "sol25";
        case RefinerKind::distilled:
            break;
    }
    return "distilled";
}

ModelGeneration refiner_generation(RefinerKind kind) {
    if (kind == RefinerKind::distilled) {
        throw Error("the distilled stage 2 is the run's own transformer, not a refiner");
    }
    return kind == RefinerKind::sol23 ? ModelGeneration::ltx23 : ModelGeneration::ltx25;
}

std::string_view refiner_audio_name(RefinerAudio audio) noexcept {
    switch (audio) {
        case RefinerAudio::refined:
            return "refined";
        case RefinerAudio::isolated:
            return "isolated";
        case RefinerAudio::frozen:
            break;
    }
    return "frozen";
}

std::string_view refiner_repo(RefinerKind kind) {
    return refiner_generation(kind) == ModelGeneration::ltx23 ? kSol23RefinerRepo
                                                              : kSol25RefinerRepo;
}

std::string refiner_download_command(RefinerKind kind) {
    const std::string repo(refiner_repo(kind));
    return "`hf download " + repo + " --include \"" + std::string(kSolRefinerFolder) +
           "/*\"` (or by hand from https://huggingface.co/" + repo + ")";
}

RefinerFiles find_refiner(RefinerKind kind, const std::filesystem::path& named,
                          const std::filesystem::path& hf_home) {
    const ModelGeneration generation = refiner_generation(kind);
    const std::string_view repo = refiner_repo(kind);
    RefinerFiles out;
    std::error_code error;
    if (!named.empty()) {
        out.transformer = std::filesystem::absolute(named);
        if (!std::filesystem::exists(out.transformer, error)) {
            throw Error("refiner_path " + out.transformer.string() +
                        " is neither a file nor a folder");
        }
    } else {
        std::string why;
        try {
            const CachedSnapshot snapshot = resolve_cached_snapshot(hf_home, repo);
            const std::filesystem::path folder = snapshot.path / kSolRefinerFolder;
            if (std::filesystem::is_directory(folder, error)) {
                out.transformer = folder;
                out.snapshot = snapshot.path;
                out.revision = snapshot.revision;
            } else {
                why = "its main snapshot " + snapshot.path.string() + " has no " +
                      std::string(kSolRefinerFolder) + "/ folder";
            }
        } catch (const Error& e) {
            why = e.what();
        }
        if (out.transformer.empty()) {
            throw Error("refiner " + std::string(refiner_name(kind)) +
                        "'s transformer was not found in the cached main snapshot of " +
                        std::string(repo) + " (" + why +
                        "); name it with --refiner-path, or download its transformer folder "
                        "alone, about 38 GB: " +
                        refiner_download_command(kind));
        }
    }
    try {
        const TransformerFiles files(out.transformer);
        out.generation = transformer_generation(files);
    } catch (const Error& e) {
        throw Error("the refiner's transformer " + out.transformer.string() + ": " + e.what());
    }
    // The refiner's name says which generation's recipe it runs, its stock text among it.
    if (out.generation != generation) {
        throw Error(
            "refiner " + std::string(refiner_name(kind)) + " is the refiner for " +
            ltx(generation) + ", and " + out.transformer.string() + " holds " +
            ltx(out.generation) + "'s transformer: refine with it as --refiner " +
            std::string(refiner_name(generation == ModelGeneration::ltx23 ? RefinerKind::sol25
                                                                          : RefinerKind::sol23)));
    }
    return out;
}

namespace {

constexpr std::string_view kWaysAround =
    "; or take the run's own text with --refiner-text run, or a text station with "
    "--refiner-text-conditioning";

}  // namespace

RefinerTextFiles find_refiner_text(ModelGeneration generation, GemmaVariant variant,
                                   const std::filesystem::path& hf_home) {
    const bool ltx23 = generation == ModelGeneration::ltx23;
    RefinerTextFiles out;
    const CachedFile encoder = cached_text_encoder(hf_home, generation, variant);
    if (encoder.path.empty()) {
        throw Error("the refiner's recipe encodes the prompt with " +
                    std::string(ltx23 ? "Gemma 3" : "LTX-2.5's Gemma 4") +
                    ", which was not found (" + encoder.why_not + "); " +
                    text_encoder_download_hint(generation, variant) + std::string(kWaysAround));
    }
    out.text_encoder = encoder.path;
    out.text_encoder_revision = encoder.revision;
    const CachedFile connectors = cached_connectors(hf_home, generation);
    if (connectors.path.empty()) {
        throw Error("the refiner's recipe takes " + ltx(generation) + "'s " +
                    (ltx23 ? "feature projection and connectors from a stock LTX-2.3 checkpoint"
                           : "connectors from a stock LTX-2.5 transformer file") +
                    ", which was not found (" + connectors.why_not + "); " +
                    connectors_download_hint(generation) + std::string(kWaysAround));
    }
    out.text_connectors = connectors.path;
    out.text_connectors_revision = connectors.revision;
    return out;
}

}  // namespace kinomtl::ltx2
