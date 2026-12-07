#include "engine/models/ltx2/model_files.hpp"

#include <algorithm>
#include <cstdlib>
#include <deque>
#include <initializer_list>
#include <system_error>
#include <utility>

#include "engine/models/ltx2/transformer_files.hpp"
#include "engine/runtime/safetensors.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/unicode.hpp"
#include "kinomtl/whole_file.hpp"

namespace kinomtl::ltx2 {

namespace {

constexpr std::string_view kLtx23Repo = "Lightricks/LTX-2.3";
constexpr std::string_view kLtx25Repo = "Lightricks/LTX-2.5";
// LTX-2.3's Gemma 3 by variant.
constexpr std::string_view kGemmaQatRepo = "Lightricks/gemma-3-12b-it-qat-q4_0-unquantized";
constexpr std::string_view kGemmaPlainRepo = "google/gemma-3-12b-it";
constexpr const char* kLtx23Checkpoints[] = {"ltx-2.3-22b-distilled-1.1.safetensors",
                                             "ltx-2.3-22b-distilled-1.0.safetensors"};
constexpr const char* kLtx23Upscalers[] = {"ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
                                           "ltx-2.3-spatial-upscaler-x2-1.0.safetensors"};

// LTX-2.5's files where its repository puts them.
constexpr const char* kTransformer =
    "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors";
constexpr const char* kTextEncoder = "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors";
constexpr const char* kConvVideoVae = "vae/ltx-2.5-video-vae-conv-bf16.safetensors";
// The diffusion decoder's VAE, which decodes either generation's latents.
constexpr const char* kDiffusionVideoVae = "vae/ltx-2.5-video-vae-bf16.safetensors";
constexpr const char* kAudioVae = "vae/ltx-2.5-audio-vae-bf16.safetensors";
constexpr const char* kSpatialUpscaler =
    "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors";
constexpr const char* kDurationHead = "model_patches/ltx-2.5-duration-head-bf16.safetensors";
// A file KinoMTL does not read, which still makes a directory a pack.
constexpr const char* kOtherPackFile =
    "latent_upscale_models/ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors";

// The dev transformers Lightricks pairs with its distilled adapters, and the adapters.
constexpr const char* kLtx23Dev = "ltx-2.3-22b-dev.safetensors";
constexpr const char* kLtx23DistilledAdapter = "ltx-2.3-22b-distilled-lora-384-1.1.safetensors";
// LTX-2.3's FP8 release (Lightricks/LTX-2.3-fp8) is read only when named; its distilled
// transformer is distilled as the BF16 one is.
constexpr const char* kLtx23DistilledFp8 = "ltx-2.3-22b-distilled-fp8.safetensors";
constexpr const char* kLtx23DevFp8 = "ltx-2.3-22b-dev-fp8.safetensors";
constexpr const char* kLtx25Dev = "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors";
constexpr const char* kLtx25DistilledAdapter =
    "loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors";

// Lightricks' SDR-to-HDR IC-LoRAs, each in its own repository's root beside its scene embedding.
constexpr std::string_view kLtx23HdrRepo = "Lightricks/LTX-2.3-22b-IC-LoRA-HDR";
constexpr const char* kLtx23HdrAdapter = "ltx-2.3-22b-ic-lora-hdr-0.9.safetensors";
constexpr const char* kLtx23HdrSceneEmbedding = "ltx-2.3-22b-ic-lora-hdr-scene-emb.safetensors";
constexpr std::string_view kLtx25HdrRepo = "Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR";
constexpr const char* kLtx25HdrAdapter = "ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors";
constexpr const char* kLtx25HdrSceneEmbedding =
    "ltx-2.5-22b-ic-lora-sdr-to-hdr-scene-emb.safetensors";

// The name every PEFT export gives its weights, its adapter_config.json beside them.
constexpr std::string_view kPeftWeights = "adapter_model.safetensors";
constexpr std::string_view kPeftConfiguration = "adapter_config.json";

constexpr Require require("model files: ");

bool is_file(const std::filesystem::path& path) {
    std::error_code error;
    return std::filesystem::is_regular_file(path, error);
}

bool is_folder(const std::filesystem::path& path) {
    std::error_code error;
    return std::filesystem::is_directory(path, error);
}

// An LTX-2.5 file in `root`, at its place in the repository or by its own name in the root;
// empty when it is in neither.
std::filesystem::path pack_file(const std::filesystem::path& root, const char* relative) {
    const std::filesystem::path official = root / relative;
    if (is_file(official)) {
        return official;
    }
    const std::filesystem::path flat = root / std::filesystem::path(relative).filename();
    return is_file(flat) ? flat : std::filesystem::path();
}

// LTX-2.5's video VAE file for `decoder`.
const char* video_vae_file(VideoDecoderKind decoder) {
    return decoder == VideoDecoderKind::diffusion ? kDiffusionVideoVae : kConvVideoVae;
}

bool holds_pack_file(const std::filesystem::path& root) {
    for (const char* relative : {kTransformer, kTextEncoder, kConvVideoVae, kDiffusionVideoVae,
                                 kAudioVae, kSpatialUpscaler, kDurationHead, kOtherPackFile}) {
        if (!pack_file(root, relative).empty()) {
            return true;
        }
    }
    return false;
}

// A named file, absolute, which must exist; empty when it is not named. `folders` admits a folder
// too.
std::filesystem::path named_file(const std::filesystem::path& path, const char* flag,
                                 bool folders = false) {
    if (path.empty()) {
        return {};
    }
    const std::filesystem::path file = std::filesystem::absolute(path);
    require(is_file(file) || (folders && is_folder(file)),
            std::string(flag) +
                (folders ? " is neither a file nor a folder: " : " is not a file: ") +
                file.string());
    return file;
}

// A named transformer, absolute, which must be a file or a Diffusers transformer folder; empty when
// it is not named.
std::filesystem::path named_transformer_path(const std::filesystem::path& path) {
    if (path.empty()) {
        return {};
    }
    std::filesystem::path file = std::filesystem::absolute(path);
    if (is_folder(file)) {
        // A folder named with a trailing separator is the folder.
        file = file.lexically_normal();
        if (file.filename().empty()) {
            file = file.parent_path();
        }
        require(is_diffusers_transformer_folder(file),
                "--transformer-path " + file.string() +
                    " is a folder that is not a Diffusers transformer folder, which holds " +
                    std::string(kDiffusersIndex) + " and the shards it names, or " +
                    std::string(kDiffusersSingle));
        return file;
    }
    require(is_file(file), "--transformer-path is neither a file nor a folder: " + file.string());
    return file;
}

// The transformers a lookup opens, each once: a named one is read for its generation and its text
// connectors by the same open.
class OpenedTransformers {
   public:
    const TransformerFiles& open(const std::filesystem::path& path) {
        for (const TransformerFiles& files : opened_) {
            if (files.location() == path) {
                return files;
            }
        }
        return opened_.emplace_back(path);
    }
    ModelGeneration generation_of(const std::filesystem::path& path) {
        return transformer_generation(open(path));
    }

   private:
    std::deque<TransformerFiles> opened_;  // a deque keeps what open() returned in place
};

// Whether a transformer's files hold the text connectors their prompts are encoded with.
bool holds_text_connectors(const TransformerFiles& transformer) {
    return transformer.find(std::string(kTransformerPrefix) +
                            "video_embeddings_connector.learnable_registers") != nullptr;
}

std::string_view gemma_repo(GemmaVariant variant) {
    return variant == GemmaVariant::qat ? kGemmaQatRepo : kGemmaPlainRepo;
}

void fill(std::filesystem::path& file, const std::filesystem::path& found) {
    if (file.empty()) {
        file = found;
    }
}

void from_pack(ModelFiles& files, const std::filesystem::path& pack, VideoDecoderKind decoder) {
    fill(files.transformer, pack_file(pack, kTransformer));
    fill(files.text_encoder, pack_file(pack, kTextEncoder));
    fill(files.video_vae, pack_file(pack, video_vae_file(decoder)));
    fill(files.audio_vae, pack_file(pack, kAudioVae));
    fill(files.spatial_upscaler, pack_file(pack, kSpatialUpscaler));
    fill(files.duration_head, pack_file(pack, kDurationHead));
}

// The files an LTX-2.5 run needs from a pack unless they are named, the transformer, the text
// encoder and the video decoder's VAE, that `files` lacks and `root` does not hold: their places in
// the repository, joined by ", "; "" when there are none.
std::string lacking(const ModelFiles& files, const std::filesystem::path& root,
                    VideoDecoderKind decoder) {
    std::string missing;
    for (const auto& [file, relative] : {std::pair{&files.transformer, kTransformer},
                                         {&files.text_encoder, kTextEncoder},
                                         {&files.video_vae, video_vae_file(decoder)}}) {
        if (file->empty() && pack_file(root, relative).empty()) {
            missing += (missing.empty() ? "" : ", ") + std::string(relative);
        }
    }
    return missing;
}

// A repository's cache directory: HF_HOME/hub/models--OWNER--NAME.
std::filesystem::path repo_cache(const std::filesystem::path& hf_home, std::string_view repo_id) {
    require(repo_id.find('/') != std::string_view::npos,
            "invalid Hugging Face repository id: " + std::string(repo_id));
    std::string folder = "models--" + std::string(repo_id);
    for (std::size_t slash = folder.find('/'); slash != std::string::npos;
         slash = folder.find('/', slash)) {
        folder.replace(slash, 1, "--");
    }
    return hf_home / "hub" / folder;
}

// The repository's main snapshot, or none, with why in `why`.
std::optional<CachedSnapshot> main_snapshot(const std::filesystem::path& hf_home,
                                            std::string_view repo_id, std::string& why) {
    try {
        return resolve_cached_snapshot(hf_home, repo_id);
    } catch (const Error& error) {
        why = error.what();
        return std::nullopt;
    }
}

// LTX-2.3's upscaler beside `file`, or in its main snapshot; empty when there is none.
std::filesystem::path ltx23_upscaler(const std::filesystem::path& file,
                                     const std::optional<CachedSnapshot>& snapshot) {
    for (const char* name : kLtx23Upscalers) {
        if (is_file(file.parent_path() / name)) {
            return file.parent_path() / name;
        }
    }
    for (const char* name : kLtx23Upscalers) {
        if (snapshot && is_file(snapshot->path / name)) {
            return snapshot->path / name;
        }
    }
    return {};
}

// The files an LTX-2.3 checkpoint gives a run: the transformer, the audio VAE and the conv
// decoder's video VAE. The diffusion decoder's is LTX-2.5's file.
std::vector<std::filesystem::path*> checkpoint_files(ModelFiles& files, VideoDecoderKind decoder) {
    if (decoder == VideoDecoderKind::diffusion) {
        return {&files.transformer, &files.audio_vae};
    }
    return {&files.transformer, &files.video_vae, &files.audio_vae};
}

void from_checkpoint(ModelFiles& files, const std::filesystem::path& checkpoint,
                     const std::optional<CachedSnapshot>& snapshot, VideoDecoderKind decoder) {
    for (std::filesystem::path* file : checkpoint_files(files, decoder)) {
        fill(*file, checkpoint);
    }
    if (files.spatial_upscaler.empty()) {
        files.spatial_upscaler = ltx23_upscaler(checkpoint, snapshot);
    }
}

// Whether `file` is in `root` or below it, symbolic links in their directories resolved.
bool under(const std::filesystem::path& file, const std::filesystem::path& root) {
    std::error_code error;
    const std::filesystem::path directory = std::filesystem::canonical(file.parent_path(), error);
    if (error || file.empty()) {
        return false;
    }
    const std::filesystem::path base = std::filesystem::canonical(root, error);
    return !error &&
           std::mismatch(base.begin(), base.end(), directory.begin(), directory.end()).first ==
               base.end();
}

// Records `snapshot` when a file came from it.
void record(ModelFiles& files, const std::optional<CachedSnapshot>& snapshot) {
    if (!snapshot) {
        return;
    }
    for (const std::filesystem::path* file :
         {&files.transformer, &files.connectors, &files.text_encoder, &files.video_vae,
          &files.audio_vae, &files.spatial_upscaler, &files.duration_head,
          &files.distilled_adapter}) {
        if (under(*file, snapshot->path)) {
            files.snapshot = snapshot->path;
            files.revision = snapshot->revision;
            return;
        }
    }
}

std::string no_snapshot(std::string_view repo_id, const std::string& why) {
    return "no usable cached main snapshot of " + std::string(repo_id) + " (" + why +
           "); download it with `hf download " + std::string(repo_id) +
           "` (or by hand from https://huggingface.co/" + std::string(repo_id) +
           "), or name the files";
}

// "`hf download REPO FILE...` (or by hand from https://huggingface.co/REPO)".
std::string download_command(std::string_view repo, std::initializer_list<std::string_view> files) {
    std::string command = "`hf download " + std::string(repo);
    for (const std::string_view file : files) {
        command += " " + std::string(file);
    }
    return command + "` (or by hand from https://huggingface.co/" + std::string(repo) + ")";
}

// The generation a request selects, which decides where its files come from: a pack directory's
// LTX-2.5; else the named one; else the named transformer's, else the checkpoint's; else LTX-2.5.
ModelGeneration requested_generation(const ModelFileRequest& request,
                                     const std::filesystem::path& weights,
                                     const std::filesystem::path& transformer,
                                     OpenedTransformers& opened) {
    if (!weights.empty() && is_folder(weights)) {
        return ModelGeneration::ltx25;
    }
    if (request.generation) {
        return *request.generation;
    }
    if (!transformer.empty()) {
        return opened.generation_of(transformer);
    }
    return weights.empty() ? ModelGeneration::ltx25 : opened.generation_of(weights);
}

// Lightricks' files for running a generation's dev transformer on the distilled recipe.
struct DistilledRelease {
    std::string_view repo;
    const char* dev_transformer;
    std::vector<const char*> distilled_transformers;
    const char* adapter;
};

DistilledRelease distilled_release(ModelGeneration generation) {
    if (generation == ModelGeneration::ltx23) {
        return {kLtx23Repo,
                kLtx23Dev,
                {kLtx23Checkpoints[0], kLtx23Checkpoints[1], kLtx23DistilledFp8},
                kLtx23DistilledAdapter};
    }
    return {kLtx25Repo, kLtx25Dev, {kTransformer}, kLtx25DistilledAdapter};
}

// The folders beside the named files, nearest first: --weights-path's (the pack directory, or the
// checkpoint's folder), then the named transformer's (its folder, or the pack above a
// diffusion_models folder).
std::vector<std::filesystem::path> beside(const std::filesystem::path& weights,
                                          const std::filesystem::path& transformer) {
    std::vector<std::filesystem::path> folders;
    if (!weights.empty()) {
        folders.push_back(is_folder(weights) ? weights : weights.parent_path());
    }
    if (!transformer.empty()) {
        const std::filesystem::path parent = transformer.parent_path();
        folders.push_back(parent.filename() == "diffusion_models" ? parent.parent_path() : parent);
    }
    return folders;
}

// `relative` in the first of `folders` that holds it, at its place in its repository or by its own
// name, then in `snapshot`; empty when it is in none.
std::filesystem::path find_beside(const char* relative,
                                  const std::vector<std::filesystem::path>& folders,
                                  const std::optional<CachedSnapshot>& snapshot) {
    for (const std::filesystem::path& folder : folders) {
        if (std::filesystem::path found = pack_file(folder, relative); !found.empty()) {
            return found;
        }
    }
    return snapshot ? pack_file(snapshot->path, relative) : std::filesystem::path();
}

// A distilled request's adapter, and its dev transformer unless one is named.
void find_distilled(ModelFiles& files, const ModelFileRequest& request,
                    const std::filesystem::path& weights) {
    const DistilledRelease release = distilled_release(files.generation);
    std::string why;
    const std::optional<CachedSnapshot> snapshot =
        main_snapshot(request.hf_home, release.repo, why);
    const std::string where = "beside the named model files or in the cached main snapshot of " +
                              std::string(release.repo) + (snapshot ? "" : " (" + why + ")");
    const std::string generation = "LTX-" + std::string(generation_name(files.generation)) + "'s ";
    if (request.distilled_adapter.empty()) {
        files.distilled_adapter =
            find_beside(release.adapter, beside(weights, files.transformer), snapshot);
        require(!files.distilled_adapter.empty(),
                generation + "distilled adapter was not found " + where +
                    "; name its file with --adapter PATH --adapter-distilled true, or " +
                    download_hint(release.repo, release.adapter));
    } else {
        files.distilled_adapter = named_file(request.distilled_adapter, "the distilled adapter");
    }
    if (files.transformer.empty()) {
        files.transformer = find_beside(release.dev_transformer, beside(weights, {}), snapshot);
        require(!files.transformer.empty(),
                generation +
                    "dev transformer, which the distilled adapter pairs with, was not "
                    "found " +
                    where + "; name it with --transformer-path, or " +
                    download_hint(release.repo, release.dev_transformer));
    } else {
        std::vector<std::filesystem::path> folders = beside(weights, files.transformer);
        if (snapshot) {
            folders.push_back(snapshot->path);
        }
        for (const std::filesystem::path& folder : folders) {
            for (const char* relative : release.distilled_transformers) {
                const std::filesystem::path distilled = pack_file(folder, relative);
                std::error_code error;
                require(distilled.empty() ||
                            !std::filesystem::equivalent(distilled, files.transformer, error),
                        "--transformer-path " + files.transformer.string() + " is " + generation +
                            "distilled transformer, which the distilled adapter would distill "
                            "again; name the dev transformer, or leave --adapter-distilled out");
            }
        }
    }
    record(files, snapshot);
}

// Whether `files.transformer` is one of `relatives`, files of the generation's repository: by its
// file name, or the file itself at its place beside the named model files or in the generation's
// main snapshot, where a distilled request finds the dev transformer.
bool transformer_is(const ModelFiles& files, const ModelFileRequest& request,
                    const std::filesystem::path& weights,
                    const std::filesystem::path& named_transformer,
                    std::initializer_list<const char*> relatives) {
    if (files.transformer.empty()) {
        return false;
    }
    const std::filesystem::path name = files.transformer.filename();
    for (const char* relative : relatives) {
        if (name == std::filesystem::path(relative).filename()) {
            return true;
        }
    }
    std::string why;
    const std::optional<CachedSnapshot> snapshot =
        main_snapshot(request.hf_home, distilled_release(files.generation).repo, why);
    for (const char* relative : relatives) {
        const std::filesystem::path found =
            find_beside(relative, beside(weights, named_transformer), snapshot);
        std::error_code error;
        if (!found.empty() && std::filesystem::equivalent(found, files.transformer, error)) {
            return true;
        }
    }
    return false;
}

// What `files.transformer` is: the generation's dev transformer or its distilled one, LTX-2.3's
// FP8 files by their names; other for any other, a Diffusers transformer folder among them.
TransformerKind transformer_kind(const ModelFiles& files, const ModelFileRequest& request,
                                 const std::filesystem::path& weights,
                                 const std::filesystem::path& named_transformer) {
    const bool ltx23 = files.generation == ModelGeneration::ltx23;
    if (ltx23
            ? transformer_is(files, request, weights, named_transformer, {kLtx23Dev, kLtx23DevFp8})
            : transformer_is(files, request, weights, named_transformer, {kLtx25Dev})) {
        return TransformerKind::dev;
    }
    const bool distilled =
        ltx23 ? transformer_is(files, request, weights, named_transformer,
                               {kLtx23Checkpoints[0], kLtx23Checkpoints[1], kLtx23DistilledFp8})
              : transformer_is(files, request, weights, named_transformer, {kTransformer});
    return distilled ? TransformerKind::distilled : TransformerKind::other;
}

// A generation's SDR-to-HDR IC-LoRA: its repository, its file there and the scene embedding beside
// it.
struct HdrAdapterRelease {
    std::string_view repo;
    const char* adapter;
    const char* scene_embedding;
};

HdrAdapterRelease hdr_adapter_release(ModelGeneration generation) {
    if (generation == ModelGeneration::ltx23) {
        return {kLtx23HdrRepo, kLtx23HdrAdapter, kLtx23HdrSceneEmbedding};
    }
    return {kLtx25HdrRepo, kLtx25HdrAdapter, kLtx25HdrSceneEmbedding};
}

// An HDR conversion's IC-LoRA beside the named model files, by its own name or in a loras folder,
// then in its repository's main snapshot; none when it is in neither.
void find_hdr_adapter(ModelFiles& files, const ModelFileRequest& request,
                      const std::filesystem::path& weights) {
    const HdrAdapterRelease release = hdr_adapter_release(files.generation);
    std::vector<std::filesystem::path> folders = beside(weights, files.transformer);
    std::string why;
    if (const std::optional<CachedSnapshot> snapshot =
            main_snapshot(request.hf_home, release.repo, why)) {
        folders.push_back(snapshot->path);
    }
    for (const std::filesystem::path& folder : folders) {
        for (const std::filesystem::path& found :
             {folder / release.adapter, folder / "loras" / release.adapter}) {
            if (is_file(found)) {
                files.hdr_adapter = found;
                return;
            }
        }
    }
}

// A named video VAE, which must hold `decoder`: one that does not stops the run before it starts
// rather than at its decode. The refusal says where that decoder's VAE is, `generation`'s for the
// conv decoder and LTX-2.5's for the diffusion one.
void require_video_decoder(const std::filesystem::path& vae, VideoDecoderKind decoder,
                           ModelGeneration generation) {
    const runtime::SafetensorsFile file(vae);
    const std::string name(video_decoder_name(decoder));
    const ModelGeneration owner =
        decoder == VideoDecoderKind::diffusion ? ModelGeneration::ltx25 : generation;
    require(!video_decoder_prefix(file, decoder).empty(),
            "--video-vae-path " + vae.string() + " has no " + name + " video decoder" +
                other_video_decoder_note(file, decoder) + "; the " + name +
                " decoder's VAE is LTX-" + std::string(generation_name(owner)) + "'s: " +
                missing_file_hint(generation, "--video-vae-path", GemmaVariant::qat, decoder));
}

// The generation's stock file whose text connectors encode a Diffusers transformer folder's
// prompts, or those of a named transformer file without them; empty when none is found.
std::filesystem::path stock_connectors(ModelFiles& files, const ModelFileRequest& request,
                                       const std::filesystem::path& weights,
                                       const std::filesystem::path& named_transformer) {
    if (files.generation == ModelGeneration::ltx23) {
        if (is_file(weights)) {
            return weights;
        }
    } else {
        for (const char* relative : {kTransformer, kLtx25Dev}) {
            if (std::filesystem::path found =
                    find_beside(relative, beside(weights, named_transformer), std::nullopt);
                !found.empty()) {
                return found;
            }
        }
    }
    return cached_connectors(request.hf_home, files.generation).path;
}

// The text connectors of the run's transformer: its own, or for a Diffusers transformer folder and
// a named transformer file without them, the generation's stock file's; and a Diffusers pipeline's
// connectors folder beside a named transformer folder, which is not read.
void find_connectors(ModelFiles& files, const ModelFileRequest& request,
                     const std::filesystem::path& weights,
                     const std::filesystem::path& named_transformer, OpenedTransformers& opened) {
    files.connectors = files.transformer;
    if (named_transformer.empty()) {
        return;
    }
    const TransformerFiles& transformer = opened.open(named_transformer);
    if (!transformer.diffusers() && holds_text_connectors(transformer)) {
        return;
    }
    files.connectors = stock_connectors(files, request, weights, named_transformer);
    if (transformer.diffusers() && is_folder(named_transformer.parent_path() / "connectors")) {
        files.unread_connectors = named_transformer.parent_path() / "connectors";
    }
    if (files.snapshot.empty()) {
        std::string why;
        record(files,
               main_snapshot(request.hf_home,
                             files.generation == ModelGeneration::ltx23 ? kLtx23Repo : kLtx25Repo,
                             why));
    }
}

}  // namespace

std::string_view generation_name(ModelGeneration generation) noexcept {
    return generation == ModelGeneration::ltx23 ? "2.3" : "2.5";
}

ModelGeneration transformer_generation(const TransformerFiles& transformer) {
    const std::string prefix(kTransformerPrefix);
    if (transformer.find(prefix + "keyframes_abs_pos_embedding") != nullptr) {
        return ModelGeneration::ltx25;
    }
    // A fine-tune of LTX-2.5 may leave the keyframe embedding out, as NVIDIA's SoL refiner for
    // it does; its video feed-forward still has no biases, where LTX-2.3's has them.
    const std::string feed_forward = prefix + "transformer_blocks.0.ff.net.0.proj.";
    return transformer.find(feed_forward + "weight") != nullptr &&
                   transformer.find(feed_forward + "bias") == nullptr
               ? ModelGeneration::ltx25
               : ModelGeneration::ltx23;
}

std::string_view video_decoder_name(VideoDecoderKind decoder) noexcept {
    return decoder == VideoDecoderKind::diffusion ? "diffusion" : "conv";
}

std::string video_decoder_prefix(const runtime::SafetensorsFile& file, VideoDecoderKind decoder) {
    const auto prefix = [&](std::string_view key) {
        return runtime::first_prefix(file, {"vae.decoder.", "vae_decoder.", "decoder."}, key);
    };
    std::string conv = prefix("conv_in.conv.weight");
    if (decoder == VideoDecoderKind::conv) {
        return conv;
    }
    return conv.empty() ? prefix("conv_in.weight") : std::string();
}

std::string other_video_decoder_note(const runtime::SafetensorsFile& file,
                                     VideoDecoderKind decoder) {
    const VideoDecoderKind other =
        decoder == VideoDecoderKind::conv ? VideoDecoderKind::diffusion : VideoDecoderKind::conv;
    if (video_decoder_prefix(file, other).empty()) {
        return {};
    }
    const std::string name(video_decoder_name(other));
    return "; it holds the " + name + " video decoder, which --video-vae " + name + " decodes with";
}

std::string_view gemma_variant_name(GemmaVariant variant) noexcept {
    return variant == GemmaVariant::qat ? "qat" : "plain";
}

CachedSnapshot resolve_cached_snapshot(const std::filesystem::path& hf_home,
                                       std::string_view repo_id) {
    const std::filesystem::path cache = repo_cache(hf_home, repo_id);
    const std::filesystem::path ref = cache / "refs" / "main";
    require(is_file(ref), "no cached main ref for " + std::string(repo_id) + " at " + ref.string());
    const std::expected<std::string, std::error_code> content = read_whole_file(ref);
    if (!content) {
        require(false, "cannot read " + ref.string() + ": " + content.error().message());
    }
    const std::string_view revision = text::ascii_trim(*content);
    require(revision.size() >= 40 && revision.size() <= 64 &&
                revision.find_first_not_of("0123456789abcdef") == std::string_view::npos,
            "invalid cached revision in " + ref.string());
    const std::filesystem::path snapshot = cache / "snapshots" / std::string(revision);
    require(is_folder(snapshot),
            "cached ref " + ref.string() + " points at missing snapshot " + snapshot.string());
    std::error_code error;
    const std::filesystem::path resolved = std::filesystem::canonical(snapshot, error);
    return {std::string(repo_id), std::string(revision), error ? snapshot : resolved};
}

ModelFiles find_model_files(const ModelFileRequest& request) {
    ModelFiles files;
    files.transformer = named_transformer_path(request.transformer);
    const std::filesystem::path named_transformer = files.transformer;
    OpenedTransformers opened;
    files.text_encoder = named_file(request.text_encoder, "--text-encoder-path", true);
    files.video_vae = named_file(request.video_vae, "--video-vae-path");
    files.audio_vae = named_file(request.audio_vae, "--audio-vae-path");
    files.spatial_upscaler = named_file(request.spatial_upscaler, "--spatial-upscaler-path");
    files.duration_head = named_file(request.duration_head, "--duration-head-path");
    const std::filesystem::path hf_home = request.hf_home;
    const std::filesystem::path weights = request.weights.empty()
                                              ? std::filesystem::path()
                                              : std::filesystem::absolute(request.weights);
    if (is_folder(weights)) {
        require(request.generation != ModelGeneration::ltx23,
                "an LTX-2.5 pack directory cannot be used with --model-generation 2.3");
    } else {
        require(weights.empty() || is_file(weights),
                "--weights-path is neither a file nor a directory: " + weights.string());
    }
    files.generation = requested_generation(request, weights, files.transformer, opened);
    if (!files.video_vae.empty()) {
        require_video_decoder(files.video_vae, request.video_decoder, files.generation);
    }
    if (request.distilled) {
        find_distilled(files, request, weights);
    }

    if (!weights.empty()) {
        if (is_folder(weights)) {
            const std::string missing = lacking(files, weights, request.video_decoder);
            require(missing.empty(), "the LTX-2.5 pack directory " + weights.string() +
                                         " is missing required components: " + missing +
                                         "; keep the official subdirectories or put the files' "
                                         "own names in the pack's root");
            from_pack(files, weights, request.video_decoder);
        } else {
            // The file serves as the transformer and the VAEs, as an LTX-2.3 checkpoint does.
            // LTX-2.5's transformer file holds no VAE, and a run on it would fail only at its
            // upscale, after stage 1.
            require(opened.generation_of(weights) == ModelGeneration::ltx23,
                    "--weights-path " + weights.string() +
                        " holds LTX-2.5's transformer, not an LTX-2.3 checkpoint with its VAEs; "
                        "name it with --transformer-path, and give --weights-path LTX-2.5's pack "
                        "directory or leave it unset");
            std::string why;
            const std::optional<CachedSnapshot> snapshot =
                files.spatial_upscaler.empty() ? main_snapshot(hf_home, kLtx23Repo, why)
                                               : std::nullopt;
            from_checkpoint(files, weights, snapshot, request.video_decoder);
            record(files, snapshot);
        }
    } else {
        std::string why;
        if (files.generation == ModelGeneration::ltx23) {
            const bool complete = std::ranges::none_of(
                checkpoint_files(files, request.video_decoder),
                [](const std::filesystem::path* file) { return file->empty(); });
            const std::optional<CachedSnapshot> snapshot =
                complete && !files.spatial_upscaler.empty()
                    ? std::nullopt
                    : main_snapshot(hf_home, kLtx23Repo, why);
            if (complete) {
                if (files.spatial_upscaler.empty()) {
                    files.spatial_upscaler = ltx23_upscaler(files.transformer, snapshot);
                }
                record(files, snapshot);
            } else {
                require(snapshot.has_value(), no_snapshot(kLtx23Repo, why));
                std::filesystem::path checkpoint;
                for (const char* name : kLtx23Checkpoints) {
                    if (checkpoint.empty() && is_file(snapshot->path / name)) {
                        checkpoint = snapshot->path / name;
                    }
                }
                require(!checkpoint.empty(), "LTX-2.3's main snapshot " + snapshot->path.string() +
                                                 " holds no distilled checkpoint, " +
                                                 kLtx23Checkpoints[0] + " or " +
                                                 kLtx23Checkpoints[1] + "; set --weights-path");
                from_checkpoint(files, checkpoint, snapshot, request.video_decoder);
                record(files, snapshot);
            }
        } else {
            std::vector<std::filesystem::path> candidates;
            if (!files.transformer.empty()) {
                const std::filesystem::path parent = files.transformer.parent_path();
                const std::filesystem::path pack =
                    parent.filename() == "diffusion_models" ? parent.parent_path() : parent;
                if (holds_pack_file(pack)) {
                    candidates.push_back(pack);
                }
            }
            const std::optional<CachedSnapshot> snapshot = main_snapshot(hf_home, kLtx25Repo, why);
            if (snapshot) {
                candidates.push_back(snapshot->path);
            }
            bool found = false;
            for (const std::filesystem::path& candidate : candidates) {
                if (lacking(files, candidate, request.video_decoder).empty()) {
                    from_pack(files, candidate, request.video_decoder);
                    found = true;
                    break;
                }
            }
            record(files, snapshot);
            require(found || !files.transformer.empty(),
                    snapshot ? "LTX-2.5's main snapshot " + snapshot->path.string() + " lacks " +
                                   lacking(files, snapshot->path, request.video_decoder) +
                                   "; set --weights-path to a pack directory or name the missing "
                                   "files"
                             : no_snapshot(kLtx25Repo, why));
        }
    }
    if (request.generation && !files.transformer.empty()) {
        const ModelGeneration actual = opened.generation_of(files.transformer);
        require(actual == *request.generation,
                "--model-generation " + std::string(generation_name(*request.generation)) +
                    ", but " + files.transformer.string() + " holds LTX-" +
                    std::string(generation_name(actual)) + "'s transformer");
    }
    if (files.generation == ModelGeneration::ltx23) {
        require(files.text_encoder.empty() || is_folder(files.text_encoder),
                "--text-encoder-path must be LTX-2.3's Gemma 3 folder, which holds tokenizer.json "
                "and the model's safetensors, not the file " +
                    files.text_encoder.string());
        if (files.text_encoder.empty()) {
            const CachedFile gemma = cached_gemma3(hf_home, request.gemma_variant);
            files.text_encoder = gemma.path;
            files.text_encoder_revision = gemma.path.empty() ? std::string() : gemma.revision;
        }
        if (files.video_vae.empty() && request.video_decoder == VideoDecoderKind::diffusion) {
            // LTX-2.5's file, which LTX-2.3's repository lacks: beside the named files, then in
            // LTX-2.5's main snapshot, whose revision is kept apart as Gemma 3's is.
            std::string why;
            const std::optional<CachedSnapshot> ltx25 = main_snapshot(hf_home, kLtx25Repo, why);
            files.video_vae =
                find_beside(kDiffusionVideoVae, beside(weights, named_transformer), ltx25);
            if (ltx25 && under(files.video_vae, ltx25->path)) {
                files.video_vae_revision = ltx25->revision;
            }
        }
    } else {
        require(files.text_encoder.empty() || is_file(files.text_encoder),
                "--text-encoder-path must be LTX-2.5's Gemma 4 file, not the folder " +
                    files.text_encoder.string());
    }
    find_connectors(files, request, weights, named_transformer, opened);
    if (request.hdr && (request.hdr_reference || files.generation == ModelGeneration::ltx23)) {
        find_hdr_adapter(files, request, weights);
    }
    // What the transformer is, which an adapter made for one of them is checked against.
    files.transformer_kind = transformer_kind(files, request, weights, named_transformer);
    return files;
}

RepositoryFile find_repository_file(const ModelFileRequest& request, std::string_view repo,
                                    std::span<const std::string> files) {
    RepositoryFile found;
    // The named files' folders, as find_model_files takes them; the paths are not checked here.
    const std::filesystem::path weights = request.weights.empty()
                                              ? std::filesystem::path()
                                              : std::filesystem::absolute(request.weights);
    std::filesystem::path transformer;
    if (!request.transformer.empty()) {
        transformer = std::filesystem::absolute(request.transformer).lexically_normal();
        if (transformer.filename().empty()) {
            transformer = transformer.parent_path();  // a folder named with a trailing separator
        }
    }
    for (const std::filesystem::path& folder : beside(weights, transformer)) {
        for (const std::string& file : files) {
            const std::filesystem::path relative(file);
            std::vector<std::filesystem::path> candidates = {folder / relative,
                                                             folder / "loras" / relative};
            // By its file name alone too, but for a PEFT export's, which names any export.
            if (relative.filename() != relative && relative.filename() != kPeftWeights) {
                candidates.push_back(folder / relative.filename());
                candidates.push_back(folder / "loras" / relative.filename());
            }
            for (const std::filesystem::path& candidate : candidates) {
                if (is_file(candidate)) {
                    found.path = candidate;
                    return found;
                }
            }
        }
    }
    if (const std::optional<CachedSnapshot> snapshot =
            main_snapshot(request.hf_home, repo, found.why_not_cached)) {
        for (const std::string& file : files) {
            if (is_file(snapshot->path / file)) {
                found.path = snapshot->path / file;
                found.revision = snapshot->revision;
                return found;
            }
        }
    }
    return found;
}

std::string download_hint(std::string_view repo, std::string_view file) {
    // A PEFT export's configuration beside it, which gives its scale.
    const std::filesystem::path relative(file);
    if (relative.filename() == kPeftWeights) {
        const std::string configuration =
            (relative.parent_path() / kPeftConfiguration).generic_string();
        return "download it: " + download_command(repo, {file, configuration});
    }
    return "download it: " + download_command(repo, {file});
}

std::string hdr_adapter_hint(ModelGeneration generation) {
    const HdrAdapterRelease release = hdr_adapter_release(generation);
    // The scene embedding too: a conversion that names no text takes it as its text.
    return "it was not found beside the named model files or in the cached main snapshot of " +
           std::string(release.repo) +
           "; name its file with --adapter PATH, or download it with its scene embedding: " +
           download_command(release.repo, {release.adapter, release.scene_embedding});
}

CachedFile cached_connectors(const std::filesystem::path& hf_home, ModelGeneration generation) {
    const bool ltx23 = generation == ModelGeneration::ltx23;
    const std::string_view repo = ltx23 ? kLtx23Repo : kLtx25Repo;
    CachedFile found;
    const std::optional<CachedSnapshot> snapshot = main_snapshot(hf_home, repo, found.why_not);
    if (!snapshot) {
        return found;
    }
    found.revision = snapshot->revision;
    const std::vector<const char*> names =
        ltx23 ? std::vector<const char*>{kLtx23Checkpoints[0], kLtx23Checkpoints[1], kLtx23Dev}
              : std::vector<const char*>{kTransformer, kLtx25Dev};
    for (const char* name : names) {
        if (is_file(snapshot->path / name)) {
            found.path = snapshot->path / name;
            return found;
        }
    }
    found.why_not = "the cached main snapshot of " + std::string(repo) + ", " +
                    snapshot->path.string() + ", holds none of " +
                    (ltx23 ? std::string(kLtx23Checkpoints[0]) + ", " + kLtx23Checkpoints[1] +
                                 " or " + kLtx23Dev
                           : std::string(kTransformer) + " or " + kLtx25Dev);
    return found;
}

CachedFile cached_gemma3(const std::filesystem::path& hf_home, GemmaVariant variant) {
    // Only the selected variant's main snapshot counts, and only with its config.json.
    CachedFile found;
    const std::optional<CachedSnapshot> gemma =
        main_snapshot(hf_home, gemma_repo(variant), found.why_not);
    if (!gemma) {
        return found;
    }
    found.revision = gemma->revision;
    if (is_file(gemma->path / "config.json")) {
        found.path = gemma->path;
    } else {
        found.why_not = "the cached main snapshot of " + std::string(gemma_repo(variant)) + ", " +
                        gemma->path.string() + ", holds no config.json";
    }
    return found;
}

CachedFile cached_text_encoder(const std::filesystem::path& hf_home, ModelGeneration generation,
                               GemmaVariant variant) {
    if (generation == ModelGeneration::ltx23) {
        return cached_gemma3(hf_home, variant);
    }
    CachedFile found;
    const std::optional<CachedSnapshot> snapshot =
        main_snapshot(hf_home, kLtx25Repo, found.why_not);
    if (!snapshot) {
        return found;
    }
    found.revision = snapshot->revision;
    if (is_file(snapshot->path / kTextEncoder)) {
        found.path = snapshot->path / kTextEncoder;
    } else {
        found.why_not = "the cached main snapshot of " + std::string(kLtx25Repo) + ", " +
                        snapshot->path.string() + ", holds no " + kTextEncoder;
    }
    return found;
}

std::string text_encoder_download_hint(ModelGeneration generation, GemmaVariant variant) {
    return generation == ModelGeneration::ltx23 ? gemma3_download_hint(variant)
                                                : download_hint(kLtx25Repo, kTextEncoder);
}

std::string connectors_download_hint(ModelGeneration generation) {
    const bool ltx23 = generation == ModelGeneration::ltx23;
    return download_hint(ltx23 ? kLtx23Repo : kLtx25Repo,
                         ltx23 ? kLtx23Checkpoints[0] : kTransformer);
}

std::string gemma3_download_hint(GemmaVariant variant) {
    const std::string repo(gemma_repo(variant));
    return "download it: `hf download " + repo + "` (or by hand from https://huggingface.co/" +
           repo + ")";
}

std::string connectors_hint(ModelGeneration generation) {
    const bool ltx23 = generation == ModelGeneration::ltx23;
    const std::string_view repo = ltx23 ? kLtx23Repo : kLtx25Repo;
    return std::string(
               "a Diffusers transformer folder, or a transformer file without them, takes "
               "its text connectors from LTX-") +
           std::string(generation_name(generation)) + "'s stock " +
           (ltx23 ? "checkpoint" : "transformer file") +
           ", which was not found beside --weights-path or the named transformer or in the "
           "cached main snapshot of " +
           std::string(repo) + "; set --weights-path to " +
           (ltx23 ? "an LTX-2.3 checkpoint" : "an LTX-2.5 pack directory") + ", or " +
           connectors_download_hint(generation);
}

std::string missing_file_hint(ModelGeneration generation, std::string_view flag,
                              GemmaVariant variant, VideoDecoderKind decoder) {
    if (generation == ModelGeneration::ltx23 && flag == "--text-encoder-path") {
        return "name its folder with --text-encoder-path, or " + gemma3_download_hint(variant);
    }
    // The diffusion decoder's VAE is LTX-2.5's file for either generation.
    const bool ltx23 = generation == ModelGeneration::ltx23 &&
                       (flag != "--video-vae-path" || decoder == VideoDecoderKind::conv);
    const std::string_view repo = ltx23 ? kLtx23Repo : kLtx25Repo;
    const char* file = nullptr;
    if (ltx23) {
        file = flag == "--spatial-upscaler-path" ? kLtx23Upscalers[0] : kLtx23Checkpoints[0];
    } else {
        file = flag == "--transformer-path"     ? kTransformer
               : flag == "--text-encoder-path"  ? kTextEncoder
               : flag == "--video-vae-path"     ? video_vae_file(decoder)
               : flag == "--audio-vae-path"     ? kAudioVae
               : flag == "--duration-head-path" ? kDurationHead
                                                : kSpatialUpscaler;
    }
    return "name it with " + std::string(flag) + ", or " + download_hint(repo, file);
}

double distilled_adapter_strength(ModelGeneration generation) noexcept {
    return generation == ModelGeneration::ltx23 ? 0.5 : 1.0;
}

}  // namespace kinomtl::ltx2
