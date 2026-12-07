#include "engine/models/ltx2/stations.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/prompt_weights.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/ltx2/stations.hpp"
#include "kinomtl/sampling.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/version.hpp"

namespace kinomtl::ltx2 {

std::map<std::string, std::string, std::less<>> station_metadata(
    const std::filesystem::path& path) {
    return runtime::SafetensorsFile(path).metadata();
}

namespace {

using runtime::Buffer;
using runtime::DType;
using runtime::TensorInfo;
using runtime::TensorView;

constexpr Require require("station: ");

// A text station's metadata keys of where its text came from (write_text_station).
constexpr std::string_view kGenerationMetadata = "generation";
constexpr std::string_view kTextEncoderMetadata = "text_encoder";

// A generation as a file names it, lowercase without an "ltx-" prefix: "2.5" for "LTX-2.5".
std::string plain_generation(std::string named) {
    std::ranges::transform(named, named.begin(), [](unsigned char c) {
        return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    });
    if (named.starts_with("ltx-")) {
        named.erase(0, 4);
    }
    return named;
}

// A token-major latent [tokens, C] in a station's layout, channels first [C, tokens]: a transposed
// copy, as a saved file's layout is.
std::vector<_Float16> channels_first(const TensorView& latent) {
    const std::int64_t tokens = latent.dim(0);
    const std::int64_t channels = latent.dim(1);
    std::vector<_Float16> out(static_cast<std::size_t>(channels * tokens));
    const auto in = latent.host.values<_Float16>();
    for (std::int64_t t = 0; t < tokens; ++t) {
        for (std::int64_t c = 0; c < channels; ++c) {
            out[static_cast<std::size_t>(c * tokens + t)] =
                in[static_cast<std::size_t>(t * channels + c)];
        }
    }
    return out;
}

// Where element i of a channels-first [C, tokens] tensor goes in token-major [tokens, C].
auto token_major(std::int64_t tokens, std::int64_t channels) {
    return [tokens, channels](std::size_t i) {
        const auto c = static_cast<std::int64_t>(i) / tokens;
        const auto t = static_cast<std::int64_t>(i) % tokens;
        return static_cast<std::size_t>(t * channels + c);
    };
}

// The values of `station`'s tensor `info`, named `name` after `where` in messages, as F16 into
// `out`, element i where `place` puts it: the dtype and each value checked, BF16, F16 or F32, every
// value finite and within F16's range.
template <typename Place>
void load_latent(const runtime::SafetensorsFile& station, const std::string& where,
                 const TensorInfo& info, const std::string& name, const TensorView& out,
                 const Place& place) {
    require(out.dtype == DType::f16 && out.is_dense() && out.host,
            "a latent read back needs dense F16 in shared memory, not " + out.describe());
    require(info.dtype == DType::bf16 || info.dtype == DType::f16 || info.dtype == DType::f32,
            where + "' " + name + " must be BF16, F16 or F32, not " +
                std::string(runtime::dtype_name(info.dtype)));
    const std::span<const std::byte> bytes = station.bytes(info);
    const auto count = static_cast<std::size_t>(out.numel());
    for (std::size_t i = 0; i < count; ++i) {
        const double value = runtime::read_element(bytes, info.dtype, i);
        // The messages are built only for a value refused.
        if (!std::isfinite(value)) {
            require(false, where + "' " + name + " holds " + text::shortest(value) +
                               " at element " + std::to_string(i) + "; every value must be finite");
        }
        const auto half = static_cast<_Float16>(value);
        if (!std::isfinite(static_cast<double>(half))) {
            require(false, where + "' " + name + " holds " + text::shortest(value) +
                               " at element " + std::to_string(i) +
                               ", beyond F16, the latents' type");
        }
        out.host.store<_Float16>(place(i), half);
    }
}

// A tensor of the shape the run expects, named after `where` in messages.
const TensorInfo& shaped_tensor(const std::string& where, const TensorInfo* info,
                                std::string_view name, const std::vector<std::int64_t>& expected) {
    require(info != nullptr, where + " have no " + std::string(name) + " tensor");
    require(info->shape == expected, where + "' " + std::string(name) + " is " +
                                         runtime::shape_text(info->shape) + ", not the run's " +
                                         runtime::shape_text(expected));
    return *info;
}

}  // namespace

bool is_scene_embedding(const runtime::SafetensorsFile& file) {
    return file.find("video_context") != nullptr;
}

std::optional<std::string> check_text_conditioning(const runtime::SafetensorsFile& station,
                                                   ModelGeneration generation, bool unconditional) {
    const std::string source = station.path().string();
    const std::string expected(generation_name(generation));
    if (!is_scene_embedding(station)) {
        const auto prompt = station.metadata().find("prompt");
        require(!unconditional || (prompt != station.metadata().end() && prompt->second.empty()),
                "--prompt-unconditional needs the empty prompt's station, and " + source +
                    " is not one");
        // The generation whose connectors encoded the text, which a station written before it
        // was recorded, or by another tool, does not name.
        const auto recorded = station.metadata().find(kGenerationMetadata);
        if (recorded == station.metadata().end() || recorded->second.empty()) {
            return std::nullopt;
        }
        const std::string plain = plain_generation(recorded->second);
        if (plain == expected) {
            return std::nullopt;
        }
        // LTX-2.5 follows LTX-2.3's text poorly; LTX-2.3 follows LTX-2.5's.
        return source + ": this text station was encoded for " + recorded->second + ", not LTX-" +
               expected +
               (generation == ModelGeneration::ltx25 && plain == "2.3"
                    ? "; LTX-2.5 follows LTX-2.3's text poorly"
                    : "");
    }
    require(!unconditional, source +
                                ": a scene embedding is a fixed caption, not the empty prompt "
                                "that --prompt-unconditional asks for");
    const auto declared = station.metadata().find("model_version");
    if (declared == station.metadata().end() || declared->second.empty()) {
        return std::nullopt;
    }
    require(plain_generation(declared->second) == expected,
            source + ": this scene embedding was made for LTX-" + declared->second + ", not LTX-" +
                expected);
    return std::nullopt;
}

std::string chunk_prompt_prefix(std::size_t k) { return "chunk_prompt_" + std::to_string(k) + "."; }

TextConditioning read_text_conditioning(runtime::Gpu& gpu, const runtime::SafetensorsFile& station,
                                        std::int64_t video_width, std::int64_t audio_width,
                                        std::string_view prefix) {
    // A scene embedding holds its two contexts and nothing else.
    const bool scene = prefix.empty() && is_scene_embedding(station);
    if (scene) {
        std::vector<std::string> names;
        for (const TensorInfo& info : station.tensors()) {
            names.push_back(info.name);
        }
        std::ranges::sort(names);
        std::string listed;
        for (const std::string& name : names) {
            listed += (listed.empty() ? "" : ", ") + name;
        }
        require(listed == "audio_context, video_context",
                station.path().string() +
                    ": a scene embedding holds only video_context and audio_context, got " +
                    listed);
    }
    const auto encoding = [&](const std::string& name, std::int64_t width) -> const TensorInfo& {
        const TensorInfo& info = station.tensor(name);
        std::vector<std::int64_t> shape = info.shape;
        if (shape.size() == 3 && shape[0] == 1) {
            shape.erase(shape.begin());
        }
        require(
            shape.size() == 2 && shape[1] == width &&
                (info.dtype == DType::bf16 || info.dtype == DType::f16 || info.dtype == DType::f32),
            name + " must be BF16, F16 or F32 [1, T, " + std::to_string(width) + "]");
        return info;
    };
    const std::string named(prefix);
    const TensorInfo& video =
        encoding(scene ? "video_context" : named + "video_encoding", video_width);
    const TensorInfo& audio =
        encoding(scene ? "audio_context" : named + "audio_encoding", audio_width);
    const std::int64_t tokens = video.shape[video.shape.size() - 2];
    require(audio.shape[audio.shape.size() - 2] == tokens,
            "the video and audio encodings must have as many rows");
    std::vector<std::int64_t> valid;
    if (const TensorInfo* mask = station.find(named + "attention_mask"); mask != nullptr) {
        std::int64_t count = 1;
        for (const std::int64_t extent : mask->shape) {
            count *= extent;
        }
        require(count == tokens,
                "attention_mask must have the encodings' " + std::to_string(tokens) + " rows");
        const std::span<const std::byte> bytes = station.bytes(*mask);
        for (std::int64_t row = 0; row < tokens; ++row) {
            if (runtime::read_element(bytes, mask->dtype, static_cast<std::size_t>(row)) != 0.0) {
                valid.push_back(row);
            }
        }
    } else {
        for (std::int64_t row = 0; row < tokens; ++row) {
            valid.push_back(row);
        }
    }
    require(!valid.empty(), "the attention mask leaves no valid row");
    TextConditioning text;
    text.rows = static_cast<std::int64_t>(valid.size());
    // The valid rows are copied out as F16: a dtype conversion, and the masked rows left behind.
    const auto upload = [&](const TensorInfo& info, std::int64_t width, const char* label) {
        Buffer buffer =
            gpu.new_buffer(static_cast<std::size_t>(text.rows * width) * 2,
                           runtime::Storage::shared, runtime::Residency::activations, label);
        const std::span<const std::byte> bytes = station.bytes(info);
        for (std::size_t r = 0; r < valid.size(); ++r) {
            const auto first = static_cast<std::size_t>(valid[r] * width);
            for (std::int64_t n = 0; n < width; ++n) {
                const auto value = static_cast<_Float16>(
                    runtime::read_element(bytes, info.dtype, first + static_cast<std::size_t>(n)));
                // The message is built only for a value refused.
                if (!std::isfinite(static_cast<float>(value))) {
                    require(false, station.path().string() + ": " + info.name +
                                       " must hold only finite values within F16's range");
                }
                buffer.bytes().store<_Float16>(
                    r * static_cast<std::size_t>(width) + static_cast<std::size_t>(n), value);
            }
        }
        return buffer;
    };
    text.video = upload(video, video_width, "video context");
    text.audio = upload(audio, audio_width, "audio context");
    // Each stream's prompt weights, of the valid rows, when the station holds them.
    const auto read_weights = [&](std::string_view tensor) {
        const std::string name = named + std::string(tensor);
        const TensorInfo* weights = station.find(name);
        std::vector<float> rows;
        if (weights == nullptr) {
            return rows;
        }
        require(weights->dtype == DType::f32 &&
                    (weights->shape == std::vector<std::int64_t>{1, tokens} ||
                     weights->shape == std::vector<std::int64_t>{tokens}),
                station.path().string() + ": " + name + " must be F32 [1, " +
                    std::to_string(tokens) + "], the encodings' rows");
        const std::span<const std::byte> bytes = station.bytes(*weights);
        rows.reserve(valid.size());
        for (const std::int64_t row : valid) {
            rows.push_back(static_cast<float>(
                runtime::read_element(bytes, weights->dtype, static_cast<std::size_t>(row))));
        }
        return rows;
    };
    set_text_weights(gpu, text, read_weights(kVideoPromptWeightsTensor),
                     read_weights(kAudioPromptWeightsTensor));
    return text;
}

namespace {

// `weights`, one per row of `rows` or empty for none, as `stream`'s prompt weights: on the GPU when
// one is nonzero, none otherwise.
void set_stream_weights(runtime::Gpu& gpu, std::int64_t rows, StreamWeights& stream,
                        std::vector<float> weights, const char* name) {
    stream = StreamWeights();
    if (weights.empty()) {
        return;
    }
    require(static_cast<std::int64_t>(weights.size()) == rows,
            std::string("a text's ") + name + " weights are one for each of its " +
                std::to_string(rows) + " rows, not " + std::to_string(weights.size()));
    std::int64_t first = -1;
    std::int64_t end = 0;
    for (std::size_t row = 0; row < weights.size(); ++row) {
        require(std::isfinite(weights[row]) && std::fabs(weights[row]) <= kMaxPromptWeight,
                "row " + std::to_string(row) + "'s " + name +
                    " weight must be finite and at most " + text::shortest(kMaxPromptWeight) +
                    " in magnitude, not " + text::shortest(weights[row]));
        if (weights[row] != 0.0f) {
            if (first < 0) {
                first = static_cast<std::int64_t>(row);
            }
            end = static_cast<std::int64_t>(row) + 1;
        }
    }
    if (first < 0) {
        return;
    }
    stream.buffer =
        gpu.new_buffer(weights.size() * sizeof(float), runtime::Storage::shared,
                       runtime::Residency::activations, std::string(name) + " prompt weights");
    stream.buffer.bytes().copy_from(std::as_bytes(std::span(weights)));
    stream.first = first;
    stream.end = end;
    stream.values = std::move(weights);
}

}  // namespace

void set_text_weights(runtime::Gpu& gpu, TextConditioning& text, std::vector<float> video,
                      std::vector<float> audio) {
    set_stream_weights(gpu, text.rows, text.video_weights, std::move(video), "video");
    set_stream_weights(gpu, text.rows, text.audio_weights, std::move(audio), "audio");
}

bool has_text_weights(const TextConditioning& text) noexcept {
    return !text.video_weights.values.empty() || !text.audio_weights.values.empty();
}

void write_text_station(const std::filesystem::path& path, Leftovers* leftovers,
                        const TensorView& video, const TensorView& audio,
                        const std::optional<std::string>& prompt, ModelGeneration generation,
                        const std::filesystem::path& text_encoder,
                        std::span<const runtime::TensorData> extra,
                        const std::map<std::string, std::string, std::less<>>& extra_metadata) {
    for (const TensorView* view : {&video, &audio}) {
        require(view->dtype == DType::f16 && view->rank == 2 && view->is_dense() && view->host &&
                    view->dim(0) == video.dim(0) && view->dim(0) > 0,
                "a text context must be dense F16 [rows, width] in shared memory, both with the "
                "same rows, not " +
                    view->describe());
    }
    const std::int64_t rows = video.dim(0);
    const std::vector<std::int32_t> mask(static_cast<std::size_t>(rows), 1);
    std::vector<runtime::TensorData> tensors = {
        {"video_encoding",
         DType::f16,
         {1, rows, video.dim(1)},
         video.host.subspan(0, video.nbytes()).read()},
        {"audio_encoding",
         DType::f16,
         {1, rows, audio.dim(1)},
         audio.host.subspan(0, audio.nbytes()).read()},
        {"attention_mask", DType::i32, {1, rows}, std::as_bytes(std::span(mask))},
    };
    tensors.insert(tensors.end(), extra.begin(), extra.end());
    std::map<std::string, std::string, std::less<>> metadata = {
        {"artifact", "ltx2_text_conditioning"},
        {"producer", std::string("kinomtl ") + version()},
        {std::string(kGenerationMetadata), "LTX-" + std::string(generation_name(generation))},
    };
    if (!text_encoder.empty()) {
        metadata[std::string(kTextEncoderMetadata)] = text_encoder.string();
    }
    if (prompt) {
        metadata["prompt"] = *prompt;
    }
    for (const auto& [key, value] : extra_metadata) {
        metadata.emplace(key, value);
    }
    runtime::write_safetensors(path, leftovers, tensors, metadata);
}

void write_latent_station(const std::filesystem::path& path, Leftovers* leftovers,
                          const TensorView& video, const VideoLatentShape& shape,
                          const TensorView* audio,
                          const std::map<std::string, std::string, std::less<>>& metadata,
                          const TensorView* keyframes) {
    // A text-to-audio run's station holds the audio alone.
    const bool with_video = video.rank != 0;
    require(with_video || (audio != nullptr && keyframes == nullptr),
            "a station without the video latent holds the audio latent alone");
    require(!with_video || (video.dtype == DType::f16 && video.rank == 2 && video.is_dense() &&
                            video.host && video.dim(0) == shape.tokens()),
            "the video latent must be dense F16 [" + std::to_string(shape.tokens()) +
                ", C] in shared memory, not " + video.describe());
    const std::int64_t frame_tokens = shape.height * shape.width;
    require(keyframes == nullptr ||
                (keyframes->dtype == DType::f16 && keyframes->rank == 2 && keyframes->is_dense() &&
                 keyframes->host && keyframes->dim(0) > 0 &&
                 keyframes->dim(0) % frame_tokens == 0 && keyframes->dim(1) == video.dim(1)),
            "the generated keyframes must be dense F16 [K * " + std::to_string(frame_tokens) +
                ", C] in shared memory, not " + (keyframes ? keyframes->describe() : ""));
    require(
        audio == nullptr || (audio->dtype == DType::f16 && audio->rank == 2 && audio->is_dense() &&
                             audio->host && audio->dim(1) == kAudioChannels * kAudioBins),
        "the audio latent must be dense F16 [T, 128] in shared memory, not " +
            (audio ? audio->describe() : ""));
    // The station's layout is channels first.
    const std::int64_t channels = with_video ? video.dim(1) : 0;
    const std::vector<_Float16> video_out =
        with_video ? channels_first(video) : std::vector<_Float16>();
    std::vector<runtime::TensorData> tensors;
    std::vector<_Float16> audio_out;
    if (audio != nullptr) {
        const std::int64_t frames = audio->dim(0);
        audio_out.resize(static_cast<std::size_t>(frames * audio->dim(1)));
        const auto audio_in = audio->host.values<_Float16>();
        for (std::int64_t t = 0; t < frames; ++t) {
            for (std::int64_t c = 0; c < kAudioChannels; ++c) {
                for (std::int64_t m = 0; m < kAudioBins; ++m) {
                    audio_out[static_cast<std::size_t>((c * frames + t) * kAudioBins + m)] =
                        audio_in[static_cast<std::size_t>((t * kAudioChannels + c) * kAudioBins +
                                                          m)];
                }
            }
        }
        tensors.push_back({"audio_latent",
                           DType::f16,
                           {1, kAudioChannels, frames, kAudioBins},
                           std::as_bytes(std::span(audio_out))});
    }
    if (with_video) {
        tensors.push_back({"video_latent",
                           DType::f16,
                           {1, channels, shape.frames, shape.height, shape.width},
                           std::as_bytes(std::span(video_out))});
    }
    std::vector<_Float16> keyframes_out;
    if (keyframes != nullptr) {
        keyframes_out = channels_first(*keyframes);
        tensors.push_back(
            {"generated_keyframes",
             DType::f16,
             {1, channels, keyframes->dim(0) / frame_tokens, shape.height, shape.width},
             std::as_bytes(std::span(keyframes_out))});
    }
    runtime::write_safetensors(path, leftovers, tensors, metadata);
}

std::map<std::string, std::string, std::less<>> distilled_latent_metadata(
    int stage, bool final, const kernels::NoiseStream& initial) {
    return {{"schema_version", "2"},
            {"pipeline", "distilled_two_stage"},
            {"stage", std::to_string(stage)},
            {"final", final ? "true" : "false"},
            {"initial_noise_backend", initial.backend_name()},
            {"initial_noise_compatibility_profile", initial.profile()},
            {"initial_noise_seed", std::to_string(initial.seed())},
            {"initial_noise_draws", std::to_string(initial.draws())},
            {"initial_noise_elements", std::to_string(initial.elements())},
            {"initial_noise_philox_blocks", std::to_string(initial.philox_blocks())}};
}

std::optional<NoiseState> station_noise(
    const std::map<std::string, std::string, std::less<>>& metadata, const std::string& source) {
    const std::string prefix = "initial_noise_";
    if (!metadata.contains(prefix + "backend")) {
        return std::nullopt;
    }
    const std::string where = source + ": ";
    std::string missing;
    for (const char* name :
         {"compatibility_profile", "draws", "elements", "philox_blocks", "seed"}) {
        if (!metadata.contains(prefix + name)) {
            missing += (missing.empty() ? "" : ", ") + prefix + name;
        }
    }
    require(missing.empty(), where + "the noise position lacks " + missing);
    // A count in decimal digits, at most `most`.
    const auto count = [&](const char* name,
                           std::uint64_t most = std::numeric_limits<std::uint64_t>::max()) {
        const std::string key = prefix + name;
        const std::string& text = metadata.find(key)->second;
        std::uint64_t out = 0;
        const auto [end, error] = std::from_chars(text.data(), std::to_address(text.end()), out);
        require(error == std::errc() && end == std::to_address(text.end()) && out <= most,
                where + key + " must be a whole number, not " + text);
        return out;
    };
    constexpr std::uint64_t kSignedMax = std::numeric_limits<std::int64_t>::max();
    NoiseState state;
    state.backend = metadata.find(prefix + "backend")->second;
    require(state.backend == kTorchMpsBackend || state.backend == kMlxBackend,
            where + prefix + "backend must be " + kTorchMpsBackend + " or " + kMlxBackend +
                ", not " + state.backend);
    state.profile = metadata.find(prefix + "compatibility_profile")->second;
    state.seed = count("seed");
    state.draws = static_cast<std::int64_t>(count("draws", kSignedMax));
    state.elements = static_cast<std::int64_t>(count("elements", kSignedMax));
    state.philox_blocks = count("philox_blocks");
    return state;
}

bool read_latent_station(const runtime::SafetensorsFile& station, const std::string& label,
                         const VideoLatentShape& shape, const TensorView& video,
                         const TensorView* audio, const TensorView* keyframes,
                         bool require_keyframes) {
    // Each message names the file, then the latents, as "PATH: the LTX-2.5 stage-1 latents".
    const std::string where = station.path().string() + ": the " + label + " latents";
    // A text-to-audio run's station holds the audio alone.
    const bool with_video = video.rank != 0;
    require(with_video || (audio != nullptr && keyframes == nullptr),
            "latents read without the video latent are the audio latent alone");
    const std::int64_t channels = with_video ? video.dim(1) : 0;
    const auto load = [&](const TensorInfo& info, const std::string& name, const TensorView& out,
                          const auto& place) {
        load_latent(station, where, info, name, out, place);
    };
    const auto shaped = [&](const TensorInfo* info, const char* name,
                            const std::vector<std::int64_t>& expected) -> const TensorInfo& {
        return shaped_tensor(where, info, name, expected);
    };

    if (with_video) {
        const TensorInfo& video_info =
            shaped(station.find("video_latent"), "video_latent",
                   {1, channels, shape.frames, shape.height, shape.width});
        require(video.dim(0) == shape.tokens(), "the video latent's rows must be its tokens");
        load(video_info, "video_latent", video, token_major(shape.tokens(), channels));
    }

    if (audio != nullptr) {
        const std::int64_t frames = audio->dim(0);
        const TensorInfo& audio_info = shaped(station.find("audio_latent"), "audio_latent",
                                              {1, kAudioChannels, frames, kAudioBins});
        // [8, T, 16] into [T, 8 * 16].
        load(audio_info, "audio_latent", *audio, [frames](std::size_t i) {
            const auto bin = static_cast<std::int64_t>(i) % kAudioBins;
            const auto t = static_cast<std::int64_t>(i) / kAudioBins % frames;
            const auto c = static_cast<std::int64_t>(i) / (kAudioBins * frames);
            return static_cast<std::size_t>((t * kAudioChannels + c) * kAudioBins + bin);
        });
    }

    if (keyframes == nullptr) {
        return false;
    }
    const TensorInfo* slots_info = station.find("generated_keyframes");
    if (slots_info == nullptr) {
        require(!require_keyframes, where +
                                        " have no generated_keyframes tensor, the keyframe slots "
                                        "stage 2 refines; generate stage 1 again with this "
                                        "version to write them");
        return false;
    }
    const std::int64_t count = keyframes->dim(0) / (shape.height * shape.width);
    load(shaped(slots_info, "generated_keyframes", {1, channels, count, shape.height, shape.width}),
         "generated_keyframes", *keyframes, token_major(keyframes->dim(0), channels));
    return true;
}

std::string chunk_latent_name(std::size_t k) {
    return "chunk_" + std::to_string(k) + ".video_latent";
}

Stage2Station::Stage2Station(std::span<const LatentPart> parts, const TensorView* keyframes) {
    require(!parts.empty(), "stage 2's input holds a video latent");
    require(keyframes == nullptr || parts.size() == 1,
            "the generated keyframe slots are a run of one pass's, which has one video latent");
    tensors_.reserve(parts.size() + (keyframes != nullptr));
    for (const LatentPart& part : parts) {
        const TensorView& video = part.video;
        require(video.dtype == DType::f16 && video.rank == 2 && video.is_dense() && video.host &&
                    video.dim(0) == part.shape.tokens(),
                part.name + " must be dense F16 [" + std::to_string(part.shape.tokens()) +
                    ", C] in shared memory, not " + video.describe());
        tensors_.push_back(
            {part.name,
             {1, video.dim(1), part.shape.frames, part.shape.height, part.shape.width},
             channels_first(video)});
    }
    if (keyframes != nullptr) {
        const VideoLatentShape& grid = parts.front().shape;
        const std::int64_t frame_tokens = grid.height * grid.width;
        const std::int64_t channels = parts.front().video.dim(1);
        require(keyframes->dtype == DType::f16 && keyframes->rank == 2 && keyframes->is_dense() &&
                    keyframes->host && keyframes->dim(0) > 0 &&
                    keyframes->dim(0) % frame_tokens == 0 && keyframes->dim(1) == channels,
                "the generated keyframes must be dense F16 [K * " + std::to_string(frame_tokens) +
                    ", C] in shared memory, not " + keyframes->describe());
        tensors_.push_back(
            {"generated_keyframes",
             {1, channels, keyframes->dim(0) / frame_tokens, grid.height, grid.width},
             channels_first(*keyframes)});
    }
}

void Stage2Station::write(const std::filesystem::path& path, Leftovers* leftovers,
                          const std::map<std::string, std::string, std::less<>>& metadata) const {
    std::vector<runtime::TensorData> tensors;
    for (const Tensor& tensor : tensors_) {
        tensors.push_back(
            {tensor.name, DType::f16, tensor.shape, std::as_bytes(std::span(tensor.samples))});
    }
    runtime::write_safetensors(path, leftovers, tensors, metadata);
}

void read_stage2_start(const runtime::SafetensorsFile& station, std::span<const LatentPart> parts,
                       const TensorView* keyframes,
                       const std::map<std::string, std::string, std::less<>>& expected_metadata) {
    // Each message names the file, then the latents, as "PATH: the stage-2 start latents".
    const std::string where = station.path().string() + ": the stage-2 start latents";
    require(!parts.empty(), "a stage-2 start holds a video latent");
    require(keyframes == nullptr || parts.size() == 1,
            "the generated keyframe slots are a run of one pass's, which has one video latent");
    const auto& metadata = station.metadata();
    for (const char* key :
         {"generation", "chunks", "chunk_first_latent_frames", "chunk_latent_frames",
          "chunk_carried_latent_frames", "keyframe_indices"}) {
        const auto declared = metadata.find(key);
        if (declared != metadata.end()) {
            const auto expected = expected_metadata.find(key);
            require(expected != expected_metadata.end() && declared->second == expected->second,
                    where + " declare " + key + "=" + declared->second +
                        ", which differs from this run");
        }
    }
    // A run of one pass reads `video_latent`; a chunked run, each chunk's own tensor.
    const bool chunked = parts.front().name != "video_latent";
    const std::string first_chunk = chunk_latent_name(1);
    if (chunked && station.find(parts.front().name) == nullptr &&
        station.find("video_latent") != nullptr) {
        require(false, where +
                           " hold one video_latent, the start of a clip refined in one pass, "
                           "and this run's stage 2 refines " +
                           std::to_string(parts.size()) + " chunks, each from its own: " +
                           first_chunk + " to " + chunk_latent_name(parts.size()));
    }
    if (!chunked && station.find("video_latent") == nullptr &&
        station.find(first_chunk) != nullptr) {
        require(false, where + " hold " + first_chunk +
                           " and on, a chunked run's start, and this run's stage 2 refines the "
                           "clip in one pass, from one video_latent");
    }
    const auto video_tensors = std::ranges::count_if(station.tensors(), [](const TensorInfo& info) {
        return info.name == "video_latent" ||
               (info.name.starts_with("chunk_") && info.name.ends_with(".video_latent"));
    });
    require(static_cast<std::size_t>(video_tensors) == parts.size(),
            where + " contain a different number of video latents than this run");
    require(keyframes || !station.find("generated_keyframes"),
            where + " include generated keyframe slots, and this run has none");
    for (const LatentPart& part : parts) {
        const TensorView& video = part.video;
        require(video.rank == 2 && video.dim(0) == part.shape.tokens(),
                "a stage-2 start's rows must be its tokens");
        const std::int64_t channels = video.dim(1);
        const TensorInfo& info =
            shaped_tensor(where, station.find(part.name), part.name,
                          {1, channels, part.shape.frames, part.shape.height, part.shape.width});
        load_latent(station, where, info, part.name, video,
                    token_major(part.shape.tokens(), channels));
    }
    if (keyframes != nullptr) {
        const VideoLatentShape& grid = parts.front().shape;
        const std::int64_t channels = parts.front().video.dim(1);
        const TensorInfo* slots_info = station.find("generated_keyframes");
        require(slots_info != nullptr,
                where +
                    " have no generated_keyframes tensor, the keyframe slots this run's stage "
                    "2 refines beside its video");
        const std::int64_t count = keyframes->dim(0) / (grid.height * grid.width);
        load_latent(station, where,
                    shaped_tensor(where, slots_info, "generated_keyframes",
                                  {1, channels, count, grid.height, grid.width}),
                    "generated_keyframes", *keyframes, token_major(keyframes->dim(0), channels));
    }
}

std::int64_t station_audio_frames(const runtime::SafetensorsFile& station,
                                  const std::string& label) {
    const std::string where = station.path().string() + ": the " + label + " latents";
    const TensorInfo* info = station.find("audio_latent");
    require(info != nullptr, where + " have no audio_latent tensor, the audio this restart reads");
    require(info->shape.size() == 4 && info->shape[0] == 1 && info->shape[1] == kAudioChannels &&
                info->shape[2] > 0 && info->shape[3] == kAudioBins,
            where + "' audio_latent is " + runtime::shape_text(info->shape) + ", not [1, " +
                std::to_string(kAudioChannels) + ", T, " + std::to_string(kAudioBins) + "]");
    return info->shape[2];
}

std::int64_t restart_audio_frames(const runtime::SafetensorsFile& station, const std::string& label,
                                  FrameRate rate, std::int64_t clip_frames) {
    const std::int64_t held = station_audio_frames(station, label);
    const auto recorded = station.metadata().find("fps");
    if (recorded == station.metadata().end()) {
        return clip_frames;
    }
    // "N/D", as a run writes it, each a positive whole number.
    const std::string& text = recorded->second;
    const std::size_t slash = text.find('/');
    const auto whole = [](std::string_view digits, std::int64_t& out) {
        const auto [end, error] =
            std::from_chars(digits.data(), std::to_address(digits.end()), out);
        return error == std::errc() && end == std::to_address(digits.end()) && out > 0;
    };
    std::int64_t numerator = 0;
    std::int64_t denominator = 0;
    if (slash == std::string::npos || !whole(std::string_view(text).substr(0, slash), numerator) ||
        !whole(std::string_view(text).substr(slash + 1), denominator)) {
        return clip_frames;
    }
    // The same rate however written, 48/2 as 24/1, in 128 bits for any whole numbers.
    if (static_cast<__int128>(numerator) * rate.denominator ==
        static_cast<__int128>(rate.numerator) * denominator) {
        return held;
    }
    const auto shape = [](std::int64_t frames) {
        const std::int64_t extents[] = {1, kAudioChannels, frames, kAudioBins};
        return runtime::shape_text(extents);
    };
    require(held == clip_frames, station.path().string() + ": the " + label +
                                     " latents' audio_latent is " + shape(held) + ", made at " +
                                     text + " fps, not the run's " + shape(clip_frames) + " at " +
                                     std::to_string(rate.numerator) + "/" +
                                     std::to_string(rate.denominator) + " fps");
    return held;
}

std::string_view hdr_authoring_name(HdrAuthoring authoring) noexcept {
    switch (authoring) {
        case HdrAuthoring::acescg:
            return "ACESCG";
        case HdrAuthoring::acescct:
            return "ACESCCT";
        case HdrAuthoring::srgb_linear:
            break;
    }
    return "SRGB_LINEAR";
}

void write_media_conditioning(const std::filesystem::path& path, Leftovers* leftovers, int stage,
                              std::span<const MediaCondition> conditions,
                              std::string_view first_frame_mode, std::int64_t frames,
                              std::int64_t width, std::int64_t height, double fps) {
    require(stage == 1 || stage == 2,
            "a media-conditioning stage is 1 or 2, not " + std::to_string(stage));
    require(!conditions.empty(), "a media-conditioning sidecar needs a condition");
    std::map<std::string, std::string, std::less<>> metadata = {
        {"schema_version", "1"},
        {"artifact", "ltx2_media_conditioning"},
        {"stage", std::to_string(stage)},
        {"condition_count", std::to_string(conditions.size())},
        {"first_frame_mode", std::string(first_frame_mode)},
        {"frame_count", std::to_string(frames)},
        {"width", std::to_string(width)},
        {"height", std::to_string(height)},
        {"fps", text::shortest(fps)},
        {"producer", std::string("kinomtl ") + version()}};
    std::vector<std::vector<float>> planar(conditions.size());
    std::vector<runtime::TensorData> tensors;
    for (std::size_t i = 0; i < conditions.size(); ++i) {
        const MediaCondition& condition = conditions[i];
        const TensorView& latent = condition.latent;
        using Reference = MediaCondition::Reference;
        const bool reference = condition.reference != Reference::none;
        require(condition.frames >= 1 && (reference || condition.frames == 1),
                "condition " + std::to_string(i) + " holds " + std::to_string(condition.frames) +
                    " latent frames; an image holds one");
        const std::int64_t tokens = condition.frames * condition.height * condition.width;
        require(latent.dtype == DType::f16 && latent.is_dense() && latent.host &&
                    latent.numel() > 0 && latent.numel() % tokens == 0,
                "condition " + std::to_string(i) + "'s latent must be dense F16 [" +
                    std::to_string(tokens) + ", C] the CPU can read, not " + latent.describe());
        const std::int64_t channels = latent.numel() / tokens;
        const auto in = latent.host.values<_Float16>();
        std::vector<float>& out = planar[i];
        out.resize(static_cast<std::size_t>(latent.numel()));
        for (std::int64_t t = 0; t < tokens; ++t) {
            for (std::int64_t c = 0; c < channels; ++c) {
                out[static_cast<std::size_t>(c * tokens + t)] =
                    static_cast<float>(in[static_cast<std::size_t>(t * channels + c)]);
            }
        }
        const std::string prefix = "condition_" + std::to_string(i);
        metadata.emplace(prefix + "_family", condition.reference == Reference::hdr ? "hdr-reference"
                                             : condition.reference == Reference::sdr
                                                 ? "reference-video"
                                             : condition.frame == 0 ? "image"
                                                                    : "keyframe");
        metadata.emplace(prefix + "_source_path", condition.source.string());
        if (!reference) {
            metadata.emplace(prefix + "_frame_index", std::to_string(condition.frame));
            if (condition.each_chunk) {
                metadata.emplace(prefix + "_each_chunk", "true");
            }
            if (condition.last) {
                metadata.emplace(prefix + "_last", "true");
            }
        }
        metadata.emplace(prefix + "_strength", text::shortest(condition.strength));
        if (!reference) {
            metadata.emplace(prefix + "_hdr_authoring",
                             condition.hdr ? hdr_authoring_name(*condition.hdr) : "none");
        }
        metadata.emplace(prefix + "_tensor", prefix + "_latent");
        tensors.push_back({prefix + "_latent",
                           DType::f32,
                           {1, channels, condition.frames, condition.height, condition.width},
                           std::as_bytes(std::span(out))});
    }
    runtime::write_safetensors(path, leftovers, tensors, metadata);
}

StageMediaConditioning read_media_conditioning(const std::filesystem::path& path) {
    const runtime::SafetensorsFile file(path);
    const std::string where = path.string() + ": ";
    const auto value = [&](const std::string& key) -> const std::string& {
        const auto found = file.metadata().find(key);
        require(found != file.metadata().end(), where + "no metadata " + key);
        return found->second;
    };
    const auto integer = [&](const std::string& key, bool allow_negative = false) {
        const std::string& text = value(key);
        std::int64_t number = -1;
        const auto [end, error] = std::from_chars(text.data(), std::to_address(text.end()), number);
        require(
            error == std::errc() && end == std::to_address(text.end()) &&
                (allow_negative || number >= 0),
            where + key +
                (allow_negative ? " must be an integer, not " : " must be a whole number, not ") +
                text);
        return number;
    };
    const auto flag = [&](const std::string& key) {
        const auto found = file.metadata().find(key);
        if (found == file.metadata().end()) {
            return false;
        }
        require(found->second == "true" || found->second == "false",
                where + key + " must be true or false");
        return found->second == "true";
    };
    const auto real = [&](const std::string& key) {
        const std::string& text = value(key);
        double number = 0.0;
        const auto [end, error] = std::from_chars(text.data(), std::to_address(text.end()), number);
        require(error == std::errc() && end == std::to_address(text.end()),
                where + key + " must be a number, not " + text);
        return number;
    };
    require(value("artifact") == "ltx2_media_conditioning" && value("schema_version") == "1",
            where + "not a media-conditioning sidecar of schema 1");
    StageMediaConditioning out;
    const std::int64_t stage = integer("stage");
    require(stage == 1 || stage == 2, where + "stage must be 1 or 2");
    out.stage = static_cast<int>(stage);
    const std::string& mode = value("first_frame_mode");
    require(mode == "anchor" || mode == "guide",
            where + "first_frame_mode must be anchor or guide, not " + mode);
    out.anchor_first_frame = mode == "anchor";
    const std::int64_t count = integer("condition_count");
    require(count > 0, where + "condition_count must be at least 1");
    for (std::int64_t i = 0; i < count; ++i) {
        const std::string prefix = "condition_" + std::to_string(i) + "_";
        const std::string& family = value(prefix + "family");
        require(family == "image" || family == "keyframe",
                where + prefix + "family must be image or keyframe, not " + family);
        StageMediaConditioning::Condition condition;
        condition.frame = integer(prefix + "frame_index", true);
        condition.strength = real(prefix + "strength");
        condition.each_chunk = flag(prefix + "each_chunk");
        condition.last = flag(prefix + "last");
        const TensorInfo& latent = file.tensor(value(prefix + "tensor"));
        const std::vector<std::int64_t>& shape = latent.shape;
        require(latent.dtype == DType::f32 && shape.size() == 5 && shape[0] == 1 && shape[1] > 0 &&
                    shape[2] == 1 && shape[3] > 0 && shape[4] > 0 &&
                    (out.channels == 0 || shape[1] == out.channels),
                where + latent.name + " must be F32 [1, C, 1, h, w], one C for every condition");
        out.channels = shape[1];
        condition.height = shape[3];
        condition.width = shape[4];
        const std::int64_t tokens = condition.height * condition.width;
        std::vector<float> planar(static_cast<std::size_t>(out.channels * tokens));
        const std::span<const std::byte> bytes = file.bytes(latent);
        runtime::HostBytes(std::as_writable_bytes(std::span(planar))).copy_from(bytes);
        condition.latent.resize(planar.size());
        for (std::int64_t c = 0; c < out.channels; ++c) {
            for (std::int64_t t = 0; t < tokens; ++t) {
                condition.latent[static_cast<std::size_t>(t * out.channels + c)] =
                    planar[static_cast<std::size_t>(c * tokens + t)];
            }
        }
        out.conditions.push_back(std::move(condition));
    }
    return out;
}

}  // namespace kinomtl::ltx2
