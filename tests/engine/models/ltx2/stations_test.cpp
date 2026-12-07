// Stations: a text station's encodings read as the rows its attention mask marks valid, in order,
// rounded once to F16, from BF16 and F32 alike, every row without a mask, and refused when
// misshapen, when the mask leaves no row, or when a value F16 cannot hold finite; a Lightricks
// scene embedding's two contexts, with a batch axis or without, read the same way, every row
// valid, and refused beside any other tensor; the checks a run makes of its text: an unconditional
// run's needs the empty prompt's station, never a scene embedding, and a scene embedding that
// declares a model_version must name the run's generation, compared lowercase without an "ltx-"
// prefix, a blank one unchecked; a text station that records another generation than the run's
// warns, LTX-2.3's on LTX-2.5 that LTX-2.5 follows it poorly, and one that records none is not
// checked; a text context written in the station layout, with the generation and the text encoder
// it was encoded with, and read back bit for bit; token-major latents written in the station
// layout, every value where video_latent [1, C, F, H, W] and audio_latent [1, 8, T, 16] hold it,
// with LTX-2.5's generated keyframe slots as generated_keyframes [1, C, K, H, W] when a run has
// them, read back for a restart bit for bit and refused, each message naming the file, for a
// missing tensor, a shape that does not match, missing slots, or a value that is not finite or
// beyond F16; and the metadata for a two-stage distilled run's latents, with the torch-mps stream's
// position after each stage's initial noise, the numbers a 768x448x121 run's latents record, read
// back as the position a restart resumes from, and refused when a key is missing or a value is out
// of its form. A chunked run's station: a chunk prompt's encoding beside the run's, its tensors
// named chunk_prompt_1., its text in the metadata, each read back bit for bit by its prefix. Prompt
// weights: each text's video_prompt_weights and audio_prompt_weights read for the rows its mask
// keeps.
#include "engine/models/ltx2/stations.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "engine/kernels/noise.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/version.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace {

using namespace kinomtl;
using runtime::DType;

constexpr std::int64_t kRows = 6, kVideoWidth = 8, kAudioWidth = 4;

struct TextFile {
    std::vector<std::uint16_t> video;  // BF16
    std::vector<float> audio;
    std::vector<std::int32_t> mask;
};

TextFile make_text(std::uint64_t seed) {
    TextFile text;
    const test::Stored video =
        test::normal_values(static_cast<std::size_t>(kRows * kVideoWidth), 2.0f, DType::bf16, seed);
    text.video = video.bits;
    const std::vector<_Float16> audio =
        test::normal_f16(static_cast<std::size_t>(kRows * kAudioWidth), 0.0f, 3.0f, seed + 1);
    for (const _Float16 value : audio) {
        // FP32 values FP16 cannot hold exactly, so the read must round them.
        text.audio.push_back(static_cast<float>(value) * 1.0001f);
    }
    text.mask = {1, 0, 1, 1, 0, 1};
    return text;
}

void write_text(const std::filesystem::path& path, const TextFile& text, bool with_mask,
                std::int64_t audio_width = kAudioWidth) {
    const std::span<const std::byte> audio =
        test::as_bytes(text.audio).first(static_cast<std::size_t>(kRows * audio_width) * 4);
    std::vector<runtime::TensorData> tensors = {
        {"video_encoding", DType::bf16, {1, kRows, kVideoWidth}, test::as_bytes(text.video)},
        {"audio_encoding", DType::f32, {1, kRows, audio_width}, audio},
    };
    if (with_mask) {
        tensors.push_back({"attention_mask", DType::i32, {1, kRows}, test::as_bytes(text.mask)});
    }
    runtime::write_safetensors(path, nullptr, tensors);
}

void check_text(runtime::Gpu& gpu, const std::filesystem::path& directory) {
    const TextFile text = make_text(5);
    for (const bool with_mask : {true, false}) {
        const std::filesystem::path path =
            directory / (with_mask ? "masked.safetensors" : "unmasked.safetensors");
        write_text(path, text, with_mask);
        const ltx2::TextConditioning read = ltx2::read_text_conditioning(
            gpu, runtime::SafetensorsFile(path), kVideoWidth, kAudioWidth);
        std::vector<std::int64_t> rows;
        for (std::int64_t r = 0; r < kRows; ++r) {
            if (!with_mask || text.mask[static_cast<std::size_t>(r)] != 0) {
                rows.push_back(r);
            }
        }
        bool same = read.rows == static_cast<std::int64_t>(rows.size());
        const auto video = read.video.bytes().values<_Float16>();
        const auto audio = read.audio.bytes().values<_Float16>();
        for (std::size_t i = 0; same && i < rows.size(); ++i) {
            for (std::int64_t n = 0; n < kVideoWidth; ++n) {
                const double bf16 = test::from_bf16(
                    text.video[static_cast<std::size_t>(rows[i] * kVideoWidth + n)]);
                same = same && video[i * kVideoWidth + static_cast<std::size_t>(n)] ==
                                   static_cast<_Float16>(bf16);
            }
            for (std::int64_t n = 0; n < kAudioWidth; ++n) {
                same = same &&
                       audio[i * kAudioWidth + static_cast<std::size_t>(n)] ==
                           static_cast<_Float16>(
                               text.audio[static_cast<std::size_t>(rows[i] * kAudioWidth + n)]);
            }
        }
        KINOMTL_EXPECT(same, std::string(with_mask ? "masked" : "unmasked") +
                                 ": the valid rows, in order, each value rounded once to F16");
    }

    TextFile none = text;
    none.mask.assign(none.mask.size(), 0);
    write_text(directory / "none.safetensors", none, true);
    write_text(directory / "narrow.safetensors", text, true, kAudioWidth - 1);
    // A valid row's value that F16 cannot hold finite, infinite or past 65504, in the F32 audio.
    TextFile infinite = text;
    infinite.audio[2] = std::numeric_limits<float>::infinity();
    write_text(directory / "infinite.safetensors", infinite, true);
    TextFile beyond = text;
    beyond.audio[kAudioWidth * 5 + 1] = 70000.0f;
    write_text(directory / "beyond.safetensors", beyond, true);
    const std::string not_f16 = ": audio_encoding must hold only finite values within F16's range";
    const struct {
        const char* file;
        std::string says;
    } refusals[] = {{"none.safetensors", "leaves no valid row"},
                    {"narrow.safetensors", "audio_encoding must be"},
                    {"infinite.safetensors",
                     "station: " + (directory / "infinite.safetensors").string() + not_f16},
                    {"beyond.safetensors",
                     "station: " + (directory / "beyond.safetensors").string() + not_f16}};
    for (const auto& refusal : refusals) {
        std::string message;
        try {
            ltx2::read_text_conditioning(gpu, runtime::SafetensorsFile(directory / refusal.file),
                                         kVideoWidth, kAudioWidth);
        } catch (const Error& error) {
            message = error.what();
        }
        KINOMTL_EXPECT(message.find(refusal.says) != std::string::npos,
                       std::string(refusal.file) + " must be refused with \"" + refusal.says +
                           "\", not with: " + message);
    }
}

// A scene embedding as Lightricks ships them: LTX-2.3's contexts [1, T, width] with no metadata,
// LTX-2.5's [T, width] declaring its model_version; each read as its rows, every one valid, rounded
// once from BF16; then each refusal and the checks a run makes of its text.
void check_scene_embedding(runtime::Gpu& gpu, const std::filesystem::path& directory) {
    const test::Stored video =
        test::normal_values(static_cast<std::size_t>(kRows * kVideoWidth), 2.0f, DType::bf16, 21);
    const test::Stored audio =
        test::normal_values(static_cast<std::size_t>(kRows * kAudioWidth), 2.0f, DType::bf16, 22);
    const auto write = [&](const std::string& name, bool batch,
                           const std::map<std::string, std::string, std::less<>>& metadata,
                           std::span<const std::uint16_t> video_bits, bool with_mask = false) {
        const std::vector<std::int32_t> ones(static_cast<std::size_t>(kRows), 1);
        std::vector<std::int64_t> video_shape = {kRows, kVideoWidth};
        std::vector<std::int64_t> audio_shape = {kRows, kAudioWidth};
        if (batch) {
            video_shape.insert(video_shape.begin(), 1);
            audio_shape.insert(audio_shape.begin(), 1);
        }
        std::vector<runtime::TensorData> tensors = {
            {"video_context", DType::bf16, video_shape, std::as_bytes(video_bits)},
            {"audio_context", DType::bf16, audio_shape, test::as_bytes(audio.bits)}};
        if (with_mask) {
            tensors.push_back({"attention_mask", DType::i32, {1, kRows}, test::as_bytes(ones)});
        }
        const std::filesystem::path path = directory / name;
        runtime::write_safetensors(path, nullptr, tensors, metadata);
        return path;
    };
    const std::filesystem::path ltx23 = write("ltx23-scene-emb.safetensors", true, {}, video.bits);
    const std::filesystem::path ltx25 =
        write("ltx25-scene-emb.safetensors", false, {{"model_version", "LTX-2.5"}}, video.bits);
    for (const std::filesystem::path& path : {ltx23, ltx25}) {
        const runtime::SafetensorsFile file(path);
        const ltx2::TextConditioning read =
            ltx2::read_text_conditioning(gpu, file, kVideoWidth, kAudioWidth);
        const auto rounded = [](const test::Stored& stored) {
            std::vector<_Float16> out;
            for (const double value : stored.values) {
                out.push_back(static_cast<_Float16>(value));
            }
            return out;
        };
        const auto equal = [](const runtime::Buffer& buffer, const std::vector<_Float16>& values) {
            return std::ranges::equal(buffer.bytes().read().first(values.size() * 2),
                                      std::as_bytes(std::span(values)));
        };
        KINOMTL_EXPECT(ltx2::is_scene_embedding(file) && read.rows == kRows &&
                           equal(read.video, rounded(video)) && equal(read.audio, rounded(audio)),
                       path.filename().string() + ": every row, rounded once from BF16");
    }

    const auto refused = [&](const std::filesystem::path& path, std::string_view says) {
        test::expect_refused(
            [&] {
                ltx2::read_text_conditioning(gpu, runtime::SafetensorsFile(path), kVideoWidth,
                                             kAudioWidth);
            },
            path.filename().string(), says);
    };
    refused(write("masked-scene-emb.safetensors", true, {}, video.bits, true),
            "station: " + (directory / "masked-scene-emb.safetensors").string() +
                ": a scene embedding holds only video_context and audio_context, got "
                "attention_mask, audio_context, video_context");
    std::vector<std::uint16_t> infinite = video.bits;
    infinite[3] = 0x7F80;  // BF16 infinity
    refused(write("infinite-scene-emb.safetensors", true, {}, infinite),
            "infinite-scene-emb.safetensors: video_context must hold only finite values within "
            "F16's range");
    std::vector<std::uint16_t> beyond = video.bits;
    beyond[5] = test::to_bf16(1.0e5f);  // finite in BF16, past F16's 65504
    refused(write("beyond-scene-emb.safetensors", true, {}, beyond),
            "video_context must hold only finite values within F16's range");

    // A check's refusal, "warning: " and its warning, or "none".
    const auto check = [&](const std::filesystem::path& path, ltx2::ModelGeneration generation,
                           bool unconditional) {
        std::optional<std::string> warning;
        const std::string refusal = test::thrown([&] {
            warning = ltx2::check_text_conditioning(runtime::SafetensorsFile(path), generation,
                                                    unconditional);
        });
        return refusal != "none" ? refusal : warning ? "warning: " + *warning : refusal;
    };
    const std::filesystem::path plain =
        write("plain-scene-emb.safetensors", false, {{"model_version", "2.5"}}, video.bits);
    const std::filesystem::path blank =
        write("blank-scene-emb.safetensors", false, {{"model_version", ""}}, video.bits);
    KINOMTL_EXPECT(check(ltx25, ltx2::ModelGeneration::ltx25, false) == "none" &&
                       check(ltx23, ltx2::ModelGeneration::ltx25, false) == "none" &&
                       check(ltx23, ltx2::ModelGeneration::ltx23, false) == "none" &&
                       check(blank, ltx2::ModelGeneration::ltx23, false) == "none",
                   "a scene embedding of the run's generation, or declaring none, conditions it");
    KINOMTL_EXPECT(check(plain, ltx2::ModelGeneration::ltx23, false) ==
                       "station: " + plain.string() +
                           ": this scene embedding was made for LTX-2.5, not LTX-2.3",
                   "a scene embedding made for the other generation: " +
                       check(plain, ltx2::ModelGeneration::ltx23, false));
    KINOMTL_EXPECT(check(ltx23, ltx2::ModelGeneration::ltx23, true) ==
                       "station: " + ltx23.string() +
                           ": a scene embedding is a fixed caption, not the empty prompt that "
                           "--prompt-unconditional asks for",
                   "an unconditional run of a scene embedding: " +
                       check(ltx23, ltx2::ModelGeneration::ltx23, true));
    // A text station: an unconditional run's must be the empty prompt's.
    const std::vector<_Float16> context =
        test::normal_f16(static_cast<std::size_t>(kRows * kVideoWidth), 0.0f, 1.0f, 23);
    const std::vector<_Float16> audio_context =
        test::normal_f16(static_cast<std::size_t>(kRows * kAudioWidth), 0.0f, 1.0f, 24);
    const auto view = [](const std::vector<_Float16>& values, std::int64_t width) {
        const std::int64_t shape[2] = {kRows, width};
        return runtime::TensorView::dense(DType::f16, shape, 0,
                                          runtime::HostBytes(std::as_bytes(std::span(values))));
    };
    const std::filesystem::path cat = directory / "cat.safetensors";
    const std::filesystem::path empty = directory / "empty.safetensors";
    ltx2::write_text_station(cat, nullptr, view(context, kVideoWidth),
                             view(audio_context, kAudioWidth), "a cat",
                             ltx2::ModelGeneration::ltx23, "gemma-3");
    ltx2::write_text_station(empty, nullptr, view(context, kVideoWidth),
                             view(audio_context, kAudioWidth), "", ltx2::ModelGeneration::ltx25,
                             "gemma-4.safetensors");
    KINOMTL_EXPECT(check(empty, ltx2::ModelGeneration::ltx25, true) == "none" &&
                       check(cat, ltx2::ModelGeneration::ltx23, false) == "none" &&
                       !ltx2::is_scene_embedding(runtime::SafetensorsFile(cat)),
                   "a station conditions a run of its generation, an unconditional one the empty "
                   "prompt's");
    KINOMTL_EXPECT(check(cat, ltx2::ModelGeneration::ltx25, true) ==
                       "station: --prompt-unconditional needs the empty prompt's station, and " +
                           cat.string() + " is not one",
                   "an unconditional run of a prompt's station: " +
                       check(cat, ltx2::ModelGeneration::ltx25, true));
    // A station that records the other generation conditions the run with a warning; one that
    // records none, blank or named another way, as earlier stations and other tools' are, as
    // before.
    KINOMTL_EXPECT(
        check(cat, ltx2::ModelGeneration::ltx25, false) ==
            "warning: " + cat.string() +
                ": this text station was encoded for LTX-2.3, not LTX-2.5; LTX-2.5 "
                "follows LTX-2.3's text poorly",
        "an LTX-2.3 station on an LTX-2.5 run: " + check(cat, ltx2::ModelGeneration::ltx25, false));
    KINOMTL_EXPECT(check(empty, ltx2::ModelGeneration::ltx23, true) ==
                       "warning: " + empty.string() +
                           ": this text station was encoded for LTX-2.5, not LTX-2.3",
                   "an LTX-2.5 station on an LTX-2.3 run: " +
                       check(empty, ltx2::ModelGeneration::ltx23, true));
    const auto station_of = [&](const std::string& name,
                                const std::map<std::string, std::string, std::less<>>& metadata) {
        const std::vector<std::int32_t> ones(static_cast<std::size_t>(kRows), 1);
        const runtime::TensorData tensors[] = {
            {"video_encoding", DType::f16, {1, kRows, kVideoWidth}, test::as_bytes(context)},
            {"audio_encoding", DType::f16, {1, kRows, kAudioWidth}, test::as_bytes(audio_context)},
            {"attention_mask", DType::i32, {1, kRows}, test::as_bytes(ones)}};
        const std::filesystem::path path = directory / name;
        runtime::write_safetensors(path, nullptr, tensors, metadata);
        return path;
    };
    const std::filesystem::path unrecorded = station_of(
        "unrecorded.safetensors", {{"artifact", "ltx2_text_conditioning"}, {"prompt", "a cat"}});
    const std::filesystem::path unnamed =
        station_of("unnamed.safetensors", {{"prompt", "a cat"}, {"generation", ""}});
    const std::filesystem::path short_name =
        station_of("bare_generation.safetensors", {{"prompt", "a cat"}, {"generation", "2.5"}});
    bool unchecked = true;
    for (const ltx2::ModelGeneration generation :
         {ltx2::ModelGeneration::ltx23, ltx2::ModelGeneration::ltx25}) {
        unchecked = unchecked && check(unrecorded, generation, false) == "none" &&
                    check(unnamed, generation, false) == "none";
    }
    KINOMTL_EXPECT(unchecked && check(short_name, ltx2::ModelGeneration::ltx25, false) == "none" &&
                       check(short_name, ltx2::ModelGeneration::ltx23, false)
                           .starts_with("warning: " + short_name.string() +
                                        ": this text station was encoded for 2.5, not LTX-2.3"),
                   "a station that records no generation conditions either one, and one named "
                   "without LTX- is compared as LTX-2.5 is");
}

// A text context written in the station layout: the encodings [1, rows, width] as they are, every
// row valid in an I32 mask, the extra tensors beside them, and metadata naming the artifact,
// KinoMTL as the producer and the prompt when the run has one, the empty one included; the station
// reader takes it back bit for bit. Encodings of different rows are refused.
void check_chunk_prompts(runtime::Gpu& gpu, const std::filesystem::path& directory) {
    const std::vector<_Float16> video =
        test::normal_f16(static_cast<std::size_t>(kRows * kVideoWidth), 0.0f, 1.0f, 21);
    const std::vector<_Float16> audio =
        test::normal_f16(static_cast<std::size_t>(kRows * kAudioWidth), 0.0f, 1.0f, 22);
    const std::int64_t chunk_rows = kRows - 1;
    const std::vector<_Float16> chunk_video =
        test::normal_f16(static_cast<std::size_t>(chunk_rows * kVideoWidth), 0.0f, 1.0f, 23);
    const std::vector<_Float16> chunk_audio =
        test::normal_f16(static_cast<std::size_t>(chunk_rows * kAudioWidth), 0.0f, 1.0f, 24);
    const std::vector<std::int32_t> chunk_mask(static_cast<std::size_t>(chunk_rows), 1);
    const auto view = [](const std::vector<_Float16>& values, std::int64_t rows,
                         std::int64_t width) {
        const std::int64_t shape[2] = {rows, width};
        return runtime::TensorView::dense(DType::f16, shape, 0,
                                          runtime::HostBytes(std::as_bytes(std::span(values))));
    };
    const std::string prefix = ltx2::chunk_prompt_prefix(1);
    const runtime::TensorData extra[] = {
        {prefix + "video_encoding",
         DType::f16,
         {1, chunk_rows, kVideoWidth},
         test::as_bytes(chunk_video)},
        {prefix + "audio_encoding",
         DType::f16,
         {1, chunk_rows, kAudioWidth},
         test::as_bytes(chunk_audio)},
        {prefix + "attention_mask", DType::i32, {1, chunk_rows}, test::as_bytes(chunk_mask)}};
    const std::filesystem::path path = directory / "chunked_text.safetensors";
    ltx2::write_text_station(path, nullptr, view(video, kRows, kVideoWidth),
                             view(audio, kRows, kAudioWidth), "the opening",
                             ltx2::ModelGeneration::ltx25, {}, extra,
                             {{"chunk_prompt_1", "the event, with rain"}});
    const runtime::SafetensorsFile file(path);
    KINOMTL_EXPECT(prefix == "chunk_prompt_1." &&
                       file.metadata().at("chunk_prompt_1") == "the event, with rain" &&
                       file.metadata().at("prompt") == "the opening",
                   "the chunk prompt's text in the metadata beside the run's");
    const auto equal = [](const runtime::Buffer& buffer, const std::vector<_Float16>& values) {
        return std::ranges::equal(buffer.bytes().read().first(values.size() * 2),
                                  std::as_bytes(std::span(values)).first(values.size() * 2));
    };
    const ltx2::TextConditioning own =
        ltx2::read_text_conditioning(gpu, file, kVideoWidth, kAudioWidth);
    const ltx2::TextConditioning chunk =
        ltx2::read_text_conditioning(gpu, file, kVideoWidth, kAudioWidth, prefix);
    KINOMTL_EXPECT(own.rows == kRows && equal(own.video, video) && equal(own.audio, audio) &&
                       chunk.rows == chunk_rows && equal(chunk.video, chunk_video) &&
                       equal(chunk.audio, chunk_audio),
                   "the run's and the chunk prompt's encodings read back bit for bit");
    test::expect_refused(
        [&] {
            ltx2::read_text_conditioning(gpu, file, kVideoWidth, kAudioWidth,
                                         ltx2::chunk_prompt_prefix(2));
        },
        "a chunk prompt the station does not hold");
}

// A text's prompt weights, each stream's: the rows its mask keeps, read beside its encodings by
// their prefix, on the GPU as on the CPU, with the range of the nonzero ones; none for a stream
// without its tensor or with every weight 0; refused when misshapen, not finite or beyond 128.
void check_text_weights(runtime::Gpu& gpu, const std::filesystem::path& directory) {
    const TextFile text = make_text(31);  // rows 1 and 4 masked
    const std::vector<float> video = {5.0f, 7.0f, 0.0f, 3.0f, 9.0f, 0.0f};
    const std::vector<float> audio = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, -1.5f};
    const std::vector<float> chunk_audio = {0.0f, 0.0f, -2.5f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> zero(static_cast<std::size_t>(kRows));
    const auto write = [&](const std::string& name,
                           std::vector<runtime::TensorData> extra) -> std::filesystem::path {
        std::vector<runtime::TensorData> tensors = {
            {"video_encoding", DType::bf16, {1, kRows, kVideoWidth}, test::as_bytes(text.video)},
            {"audio_encoding", DType::f32, {1, kRows, kAudioWidth}, test::as_bytes(text.audio)},
            {"attention_mask", DType::i32, {1, kRows}, test::as_bytes(text.mask)}};
        for (runtime::TensorData& one : extra) {
            tensors.push_back(std::move(one));
        }
        const std::filesystem::path path = directory / name;
        runtime::write_safetensors(path, nullptr, tensors);
        return path;
    };
    const std::string prefix = ltx2::chunk_prompt_prefix(1);
    const runtime::SafetensorsFile weighted(write(
        "weighted.safetensors",
        {{"video_prompt_weights", DType::f32, {1, kRows}, test::as_bytes(video)},
         {"audio_prompt_weights", DType::f32, {1, kRows}, test::as_bytes(audio)},
         {prefix + "video_encoding",
          DType::bf16,
          {1, kRows, kVideoWidth},
          test::as_bytes(text.video)},
         {prefix + "audio_encoding",
          DType::f32,
          {1, kRows, kAudioWidth},
          test::as_bytes(text.audio)},
         {prefix + "audio_prompt_weights", DType::f32, {kRows}, test::as_bytes(chunk_audio)}}));
    const auto on_gpu = [](const ltx2::StreamWeights& stream, std::int64_t rows) {
        const auto values = stream.buffer.bytes().values<float>();
        std::vector<float> out;
        for (std::int64_t row = 0; row < rows; ++row) {
            out.push_back(values[static_cast<std::size_t>(row)]);
        }
        return out;
    };
    const auto none = [](const ltx2::StreamWeights& stream) {
        return stream.values.empty() && !stream.buffer.valid() && stream.first == stream.end;
    };
    const ltx2::TextConditioning own =
        ltx2::read_text_conditioning(gpu, weighted, kVideoWidth, kAudioWidth);
    KINOMTL_EXPECT((own.video_weights.values == std::vector<float>{5.0f, 0.0f, 3.0f, 0.0f}) &&
                       on_gpu(own.video_weights, own.rows) == own.video_weights.values &&
                       own.video_weights.first == 0 && own.video_weights.end == 3,
                   "the run's video weights of the rows the mask keeps, on the GPU too, the "
                   "nonzero ones in [0, 3)");
    KINOMTL_EXPECT((own.audio_weights.values == std::vector<float>{0.0f, 0.0f, 0.0f, -1.5f}) &&
                       on_gpu(own.audio_weights, own.rows) == own.audio_weights.values &&
                       own.audio_weights.first == 3 && own.audio_weights.end == 4,
                   "the run's audio weights, apart from the video's");
    const ltx2::TextConditioning chunk =
        ltx2::read_text_conditioning(gpu, weighted, kVideoWidth, kAudioWidth, prefix);
    KINOMTL_EXPECT(none(chunk.video_weights) && chunk.audio_weights.values == chunk_audio &&
                       chunk.audio_weights.first == 2 && chunk.audio_weights.end == 3 &&
                       ltx2::has_text_weights(chunk),
                   "a chunk prompt's weights by its prefix, the audio's alone, every row without "
                   "a mask of its own, without a batch axis");

    const ltx2::TextConditioning plain = ltx2::read_text_conditioning(
        gpu, runtime::SafetensorsFile(write("plain.safetensors", {})), kVideoWidth, kAudioWidth);
    const ltx2::TextConditioning zeros = ltx2::read_text_conditioning(
        gpu,
        runtime::SafetensorsFile(
            write("zeros.safetensors",
                  {{"video_prompt_weights", DType::f32, {1, kRows}, test::as_bytes(zero)}})),
        kVideoWidth, kAudioWidth);
    for (const ltx2::TextConditioning* without : {&plain, &zeros}) {
        KINOMTL_EXPECT(none(without->video_weights) && none(without->audio_weights) &&
                           !ltx2::has_text_weights(*without),
                       "no weights without the tensors, or with every weight 0");
    }

    const std::vector<_Float16> half(static_cast<std::size_t>(kRows));
    const std::vector<float> short_weights(static_cast<std::size_t>(kRows - 1));
    for (const auto& [name, extra, what] :
         {std::tuple{"half.safetensors",
                     runtime::TensorData{
                         "video_prompt_weights", DType::f16, {1, kRows}, test::as_bytes(half)},
                     "F16 weights"},
          std::tuple{"short.safetensors",
                     runtime::TensorData{"audio_prompt_weights",
                                         DType::f32,
                                         {1, kRows - 1},
                                         test::as_bytes(short_weights)},
                     "weights for fewer rows than the encodings"}}) {
        const std::filesystem::path path = write(name, {extra});
        test::expect_refused(
            [&] {
                ltx2::read_text_conditioning(gpu, runtime::SafetensorsFile(path), kVideoWidth,
                                             kAudioWidth);
            },
            what);
    }
    ltx2::TextConditioning target = ltx2::read_text_conditioning(
        gpu, runtime::SafetensorsFile(directory / "plain.safetensors"), kVideoWidth, kAudioWidth);
    for (const auto& [values, what] :
         {std::pair{std::vector<float>{1.0f, 2.0f}, "a weight for each row"},
          std::pair{std::vector<float>{0.0f, 128.5f, 0.0f, 0.0f}, "a weight beyond 128"},
          std::pair{std::vector<float>{0.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f},
                    "a weight that is not finite"}}) {
        test::expect_refused([&] { ltx2::set_text_weights(gpu, target, values, {}); },
                             std::string("video: ") + what);
        test::expect_refused([&] { ltx2::set_text_weights(gpu, target, {}, values); },
                             std::string("audio: ") + what);
    }
    ltx2::set_text_weights(gpu, target, {0.0f, 0.0f, 0.0f, 128.0f}, {-128.0f, 0.0f, 0.0f, 0.0f});
    KINOMTL_EXPECT(target.video_weights.first == 3 && target.video_weights.end == 4 &&
                       on_gpu(target.video_weights, target.rows) == target.video_weights.values &&
                       target.audio_weights.first == 0 && target.audio_weights.end == 1,
                   "128 is the largest weight either way");
}

void check_text_writer(runtime::Gpu& gpu, const std::filesystem::path& directory) {
    const std::vector<_Float16> video =
        test::normal_f16(static_cast<std::size_t>(kRows * kVideoWidth), 0.0f, 1.0f, 11);
    const std::vector<_Float16> audio =
        test::normal_f16(static_cast<std::size_t>(kRows * kAudioWidth), 0.0f, 1.0f, 12);
    const auto view = [](const std::vector<_Float16>& values, std::int64_t rows,
                         std::int64_t width) {
        const std::int64_t shape[2] = {rows, width};
        return runtime::TensorView::dense(DType::f16, shape, 0,
                                          runtime::HostBytes(std::as_bytes(std::span(values))));
    };
    const std::vector<float> extra_values = {1.0f, 2.0f, 3.0f};
    const runtime::TensorData extra[] = {
        {"video_projection", DType::f32, {3}, test::as_bytes(extra_values)}};
    const std::array<std::optional<std::string>, 3> prompts = {"a cat", "", std::nullopt};
    const std::array<ltx2::ModelGeneration, 3> generations = {
        ltx2::ModelGeneration::ltx25, ltx2::ModelGeneration::ltx23, ltx2::ModelGeneration::ltx25};
    const std::array<std::filesystem::path, 3> encoders = {"gemma-4.safetensors", "gemma-3", ""};
    for (std::size_t p = 0; p < 3; ++p) {
        const std::optional<std::string>& prompt = prompts[p];
        const std::filesystem::path path =
            directory / ("written_" + std::to_string(p) + ".safetensors");
        ltx2::write_text_station(path, nullptr, view(video, kRows, kVideoWidth),
                                 view(audio, kRows, kAudioWidth), prompt, generations[p],
                                 encoders[p], extra);
        const runtime::SafetensorsFile file(path);
        const auto same = [&](const char* name, DType dtype, std::vector<std::int64_t> shape,
                              std::span<const std::byte> bytes) {
            const runtime::TensorInfo* info = file.find(name);
            return info != nullptr && info->dtype == dtype && info->shape == shape &&
                   std::equal(bytes.begin(), bytes.end(), file.bytes(*info).begin(),
                              file.bytes(*info).end());
        };
        const std::vector<std::int32_t> ones(static_cast<std::size_t>(kRows), 1);
        KINOMTL_EXPECT(
            same("video_encoding", DType::f16, {1, kRows, kVideoWidth}, test::as_bytes(video)) &&
                same("audio_encoding", DType::f16, {1, kRows, kAudioWidth},
                     test::as_bytes(audio)) &&
                same("attention_mask", DType::i32, {1, kRows}, test::as_bytes(ones)) &&
                same("video_projection", DType::f32, {3}, test::as_bytes(extra_values)) &&
                file.tensors().size() == 4,
            "the station's tensors, every row valid, and the extra one");
        const auto& metadata = file.metadata();
        const auto found = metadata.find("prompt");
        const auto encoder = metadata.find("text_encoder");
        const bool named = !encoders[p].empty();
        KINOMTL_EXPECT(metadata.at("artifact") == "ltx2_text_conditioning" &&
                           metadata.at("producer") == std::string("kinomtl ") + version() &&
                           metadata.at("generation") ==
                               (p == 1 ? std::string("LTX-2.3") : std::string("LTX-2.5")) &&
                           (named ? encoder != metadata.end() && encoder->second == encoders[p]
                                  : encoder == metadata.end()) &&
                           (prompt ? found != metadata.end() && found->second == *prompt
                                   : found == metadata.end()) &&
                           metadata.size() == 3u + (prompt ? 1u : 0u) + (named ? 1u : 0u),
                       "the station's metadata, with prompt " + prompt.value_or("(none)") +
                           ", its generation and its text encoder when named");
        const ltx2::TextConditioning read =
            ltx2::read_text_conditioning(gpu, file, kVideoWidth, kAudioWidth);
        const auto equal = [](const runtime::Buffer& buffer, const std::vector<_Float16>& values) {
            return std::ranges::equal(buffer.bytes().read().first(values.size() * 2),
                                      std::as_bytes(std::span(values)).first(values.size() * 2));
        };
        KINOMTL_EXPECT(read.rows == kRows && equal(read.video, video) && equal(read.audio, audio),
                       "the station reader takes the written station back bit for bit");
    }
    const std::filesystem::path uneven = directory / "uneven.safetensors";
    bool refused = false;
    try {
        ltx2::write_text_station(uneven, nullptr, view(video, kRows, kVideoWidth),
                                 view(audio, kRows - 1, kAudioWidth), std::nullopt,
                                 ltx2::ModelGeneration::ltx25, {});
    } catch (const Error&) {
        refused = true;
    }
    KINOMTL_EXPECT(refused && !std::filesystem::exists(uneven),
                   "encodings of different rows are refused, writing nothing");
}

void check_latents(runtime::Gpu& gpu, const std::filesystem::path& directory) {
    const ltx2::VideoLatentShape shape{2, 3, 4};
    constexpr std::int64_t kChannels = 128, kAudioFrames = 5;
    const std::int64_t tokens = shape.tokens();
    runtime::Buffer video =
        gpu.new_buffer(static_cast<std::size_t>(tokens * kChannels) * 2, runtime::Storage::shared,
                       runtime::Residency::activations, "video");
    runtime::Buffer audio =
        gpu.new_buffer(static_cast<std::size_t>(kAudioFrames * 128) * 2, runtime::Storage::shared,
                       runtime::Residency::activations, "audio");
    // Each value names its place: token t and channel c as t + c / 256, exact in F16.
    for (std::int64_t t = 0; t < tokens; ++t) {
        for (std::int64_t c = 0; c < kChannels; ++c) {
            video.bytes().store<_Float16>(
                static_cast<std::size_t>(t * kChannels + c),
                static_cast<_Float16>(static_cast<double>(t) + c / 256.0));
        }
    }
    for (std::int64_t t = 0; t < kAudioFrames; ++t) {
        for (std::int64_t f = 0; f < 128; ++f) {
            audio.bytes().store<_Float16>(
                static_cast<std::size_t>(t * 128 + f),
                static_cast<_Float16>(static_cast<double>(t) + f / 256.0));
        }
    }
    const std::filesystem::path path = directory / "station.safetensors";
    const runtime::TensorView audio_view = runtime::view(audio, DType::f16, {kAudioFrames, 128});
    write_latent_station(path, nullptr, runtime::view(video, DType::f16, {tokens, kChannels}),
                         shape, &audio_view, {{"producer", "test"}});
    const runtime::SafetensorsFile file(path);
    const runtime::TensorInfo& video_info = file.tensor("video_latent");
    const runtime::TensorInfo& audio_info = file.tensor("audio_latent");
    const std::vector<std::int64_t> video_shape = {1, kChannels, 2, 3, 4};
    const std::vector<std::int64_t> audio_shape = {1, 8, kAudioFrames, 16};
    KINOMTL_EXPECT(video_info.dtype == DType::f16 && video_info.shape == video_shape &&
                       audio_info.dtype == DType::f16 && audio_info.shape == audio_shape &&
                       file.metadata().at("producer") == "test",
                   "the station holds video_latent [1, 128, 2, 3, 4] and audio_latent "
                   "[1, 8, 5, 16], F16, with its metadata");
    const auto video_out = runtime::HostBytes(file.bytes(video_info)).values<_Float16>();
    const auto audio_out = runtime::HostBytes(file.bytes(audio_info)).values<_Float16>();
    const auto v = video.bytes().values<_Float16>();
    const auto a = audio.bytes().values<_Float16>();
    bool placed = true;
    for (std::int64_t c = 0; c < kChannels; ++c) {
        for (std::int64_t t = 0; t < tokens; ++t) {
            placed = placed && video_out[c * tokens + t] == v[t * kChannels + c];
        }
    }
    for (std::int64_t c = 0; c < 8; ++c) {
        for (std::int64_t t = 0; t < kAudioFrames; ++t) {
            for (std::int64_t m = 0; m < 16; ++m) {
                placed =
                    placed && audio_out[(c * kAudioFrames + t) * 16 + m] == a[t * 128 + c * 16 + m];
            }
        }
    }
    KINOMTL_EXPECT(placed, "every latent value is where the station layout holds it");
    KINOMTL_EXPECT(file.find("generated_keyframes") == nullptr,
                   "no generated_keyframes without slots");

    // Two slots of one frame each on the same grid: the first two frames' tokens as their values.
    const runtime::TensorView slots =
        runtime::view(video, DType::f16, {2 * shape.height * shape.width, kChannels});
    const std::filesystem::path slotted = directory / "station_slots.safetensors";
    write_latent_station(slotted, nullptr, runtime::view(video, DType::f16, {tokens, kChannels}),
                         shape, &audio_view, {{"producer", "test"}}, &slots);
    const runtime::SafetensorsFile slot_file(slotted);
    const runtime::TensorInfo& slot_info = slot_file.tensor("generated_keyframes");
    const std::vector<std::int64_t> slot_shape = {1, kChannels, 2, 3, 4};
    const auto slot_out = runtime::HostBytes(slot_file.bytes(slot_info)).values<_Float16>();
    bool slot_placed = slot_info.dtype == DType::f16 && slot_info.shape == slot_shape;
    for (std::int64_t c = 0; slot_placed && c < kChannels; ++c) {
        for (std::int64_t token = 0; token < 2 * shape.height * shape.width; ++token) {
            slot_placed = slot_placed && slot_out[c * 2 * shape.height * shape.width + token] ==
                                             v[token * kChannels + c];
        }
    }
    KINOMTL_EXPECT(slot_placed, "generated_keyframes [1, 128, 2, 3, 4], channels first");

    // A run without audio writes its video alone.
    const std::filesystem::path silent = directory / "station_silent.safetensors";
    write_latent_station(silent, nullptr, runtime::view(video, DType::f16, {tokens, kChannels}),
                         shape, nullptr, {{"producer", "test"}});
    const runtime::SafetensorsFile silent_file(silent);
    KINOMTL_EXPECT(silent_file.find("audio_latent") == nullptr &&
                       silent_file.tensor("video_latent").shape == video_shape,
                   "a station without audio holds video_latent and no audio_latent");
}

// A latents station read back for a restart: every value where it was, token-major F16, the slots
// when asked for; and refused with exact messages for a missing tensor, a shape that does not
// match, slots stage 2 needs, or a value that is not finite. Reads check_latents' stations.
void check_read_back(runtime::Gpu& gpu, const std::filesystem::path& directory) {
    const ltx2::VideoLatentShape shape{2, 3, 4};
    constexpr std::int64_t kChannels = 128, kAudioFrames = 5;
    const std::int64_t tokens = shape.tokens();
    const auto buffer = [&](std::int64_t rows, const char* label) {
        return gpu.new_buffer(static_cast<std::size_t>(rows * kChannels) * 2,
                              runtime::Storage::shared, runtime::Residency::activations, label);
    };
    runtime::Buffer video = buffer(tokens, "video");
    runtime::Buffer audio = buffer(kAudioFrames, "audio");
    runtime::Buffer slots = buffer(2 * shape.height * shape.width, "slots");
    const runtime::TensorView video_view = runtime::view(video, DType::f16, {tokens, kChannels});
    const runtime::TensorView audio_view = runtime::view(audio, DType::f16, {kAudioFrames, 128});
    const runtime::TensorView slots_view =
        runtime::view(slots, DType::f16, {2 * shape.height * shape.width, kChannels});
    const runtime::SafetensorsFile slotted(directory / "station_slots.safetensors");
    const std::string label = "LTX-2.5 stage-1";
    KINOMTL_EXPECT(
        read_latent_station(slotted, label, shape, video_view, &audio_view, &slots_view, true),
        "the slots read back when asked for");
    bool exact = true;
    const auto v = video.bytes().values<_Float16>();
    const auto a = audio.bytes().values<_Float16>();
    const auto s = slots.bytes().values<_Float16>();
    for (std::int64_t t = 0; t < tokens; ++t) {
        for (std::int64_t c = 0; c < kChannels; ++c) {
            const auto want = static_cast<_Float16>(static_cast<double>(t) + c / 256.0);
            exact = exact && v[t * kChannels + c] == want &&
                    (t >= 2 * shape.height * shape.width || s[t * kChannels + c] == want);
        }
    }
    for (std::int64_t t = 0; t < kAudioFrames; ++t) {
        for (std::int64_t f = 0; f < 128; ++f) {
            exact = exact &&
                    a[t * 128 + f] == static_cast<_Float16>(static_cast<double>(t) + f / 256.0);
        }
    }
    KINOMTL_EXPECT(exact, "the station's latents read back token-major, bit for bit");

    const ltx2::LatentPart part{"video_latent", shape, video_view};
    const auto parts = std::span(&part, 1);
    const auto start_file = directory / "stage2_start.safetensors";
    ltx2::Stage2Station(parts, &slots_view).write(start_file, nullptr, {{"generation", "LTX-2.5"}});
    video.bytes().store<_Float16>(0, -2);
    slots.bytes().store<_Float16>(0, -3);
    const runtime::SafetensorsFile start(start_file);
    ltx2::read_stage2_start(start, parts, &slots_view, {{"generation", "LTX-2.5"}});
    KINOMTL_EXPECT(v[0] == 0 && s[0] == 0 && start.find("audio_latent") == nullptr,
                   "the start restores both video and generated slots with no audio");
    test::expect_refused(
        [&] { ltx2::read_stage2_start(start, parts, &slots_view, {{"generation", "LTX-2.3"}}); },
        "a start from another generation", "generation");
    test::expect_refused(
        [&] { ltx2::read_stage2_start(start, parts, nullptr, {{"generation", "LTX-2.5"}}); },
        "unexpected generated slots", "keyframe slots");
    const ltx2::LatentPart chunk_parts[] = {{"chunk_1.video_latent", shape, video_view},
                                            {"chunk_2.video_latent", shape, video_view}};
    const auto chunks_file = directory / "stage2_chunks.safetensors";
    ltx2::Stage2Station(chunk_parts, nullptr)
        .write(chunks_file, nullptr, {{"chunk_first_latent_frames", "0,1"}});
    const runtime::SafetensorsFile chunks(chunks_file);
    test::expect_refused(
        [&] {
            ltx2::read_stage2_start(chunks, chunk_parts, nullptr,
                                    {{"chunk_first_latent_frames", "0,2"}});
        },
        "equal chunk shapes at different locations", "chunk_first_latent_frames");
    test::expect_refused(
        [&] {
            ltx2::read_stage2_start(chunks, parts, nullptr, {{"chunk_first_latent_frames", "0,1"}});
        },
        "a chunked station for one pass", "chunked run");
    const auto plain_start = directory / "stage2_no_metadata.safetensors";
    ltx2::Stage2Station(parts, nullptr).write(plain_start, nullptr, {});
    const runtime::SafetensorsFile plain_input(plain_start);
    ltx2::read_stage2_start(plain_input, parts, nullptr, {{"generation", "LTX-2.5"}});
    test::expect_refused([&] { ltx2::read_stage2_start(plain_input, parts, &slots_view, {}); },
                         "missing generated slots", "no generated_keyframes");

    const auto refusal = [&](const runtime::SafetensorsFile& file, const ltx2::VideoLatentShape& as,
                             bool with_slots) {
        try {
            read_latent_station(file, label, as, video_view, &audio_view,
                                with_slots ? &slots_view : nullptr, with_slots);
        } catch (const Error& error) {
            return std::string(error.what());
        }
        return std::string();
    };
    const auto where = [&](const std::filesystem::path& path) {
        return "station: " + path.string() + ": the " + label + " latents";
    };
    // A run without audio reads a station without it; a run with audio refuses that station.
    const runtime::SafetensorsFile silent(directory / "station_silent.safetensors");
    KINOMTL_EXPECT(!read_latent_station(silent, label, shape, video_view, nullptr, nullptr, false),
                   "a station without audio reads back for a run without audio");
    KINOMTL_EXPECT(
        refusal(silent, shape, false) == where(silent.path()) + " have no audio_latent tensor",
        "a run with audio refuses latents without it");
    const runtime::SafetensorsFile plain(directory / "station.safetensors");
    KINOMTL_EXPECT(refusal(plain, shape, true) ==
                       where(plain.path()) +
                           " have no generated_keyframes tensor, the keyframe slots stage 2 "
                           "refines; generate stage 1 again with this version to write them",
                   "stage 2 refuses latents without the slots it refines");
    KINOMTL_EXPECT(refusal(plain, {2, 3, 2}, false) ==
                       where(plain.path()) +
                           "' video_latent is [1, 128, 2, 3, 4], not the run's [1, 128, 2, 3, 2]",
                   "latents of another size, refused");
    const runtime::SafetensorsFile text(directory / "written_0.safetensors");
    KINOMTL_EXPECT(
        refusal(text, shape, false) == where(text.path()) + " have no video_latent tensor",
        "a station that holds no latents, refused");
    // A value that is not finite, at token 0's channel 7, element 7 * tokens of the station's
    // channels-first video_latent.
    video.bytes().store<_Float16>(7, static_cast<_Float16>(std::numeric_limits<float>::infinity()));
    const std::filesystem::path bad = directory / "station_inf.safetensors";
    write_latent_station(bad, nullptr, video_view, shape, &audio_view, {{"producer", "test"}});
    const std::string not_finite = refusal(runtime::SafetensorsFile(bad), shape, false);
    KINOMTL_EXPECT(not_finite == where(bad) + "' video_latent holds inf at element " +
                                     std::to_string(7 * tokens) + "; every value must be finite",
                   "a latent that is not finite, refused: " + not_finite);
    // An F32 value beyond F16's range, its spelling the shortest that reads back.
    std::vector<float> wide(static_cast<std::size_t>(tokens * kChannels), 0.0f);
    wide[5] = 70000.5f;
    const std::filesystem::path beyond = directory / "station_beyond.safetensors";
    const runtime::TensorData tensors[] = {{"video_latent",
                                            DType::f32,
                                            {1, kChannels, shape.frames, shape.height, shape.width},
                                            test::as_bytes(wide)}};
    runtime::write_safetensors(beyond, nullptr, tensors);
    const std::string too_wide = refusal(runtime::SafetensorsFile(beyond), shape, false);
    KINOMTL_EXPECT(too_wide == where(beyond) +
                                   "' video_latent holds 70000.5 at element 5, beyond F16, the "
                                   "latents' type",
                   "a latent beyond F16, refused: " + too_wide);
}

void check_metadata(runtime::Gpu& gpu) {
    // 768x448x121 with seed 42: stage 1 draws 1,344 video tokens' and 127 audio frames' noise,
    // 128 values each; stage 2 draws 5,376 tokens' and the audio's again.
    const kernels::TorchMpsNormal normal(gpu);
    kernels::NoiseStream initial(normal, 42);
    initial.advance(1344 * 128);
    initial.advance(127 * 128);
    const std::map<std::string, std::string, std::less<>> stage1{
        {"schema_version", "2"},
        {"pipeline", "distilled_two_stage"},
        {"stage", "1"},
        {"final", "false"},
        {"initial_noise_backend", "torch-mps"},
        {"initial_noise_compatibility_profile", "pytorch-2.13.0-mps"},
        {"initial_noise_seed", "42"},
        {"initial_noise_draws", "2"},
        {"initial_noise_elements", "188288"},
        {"initial_noise_philox_blocks", "47072"}};
    KINOMTL_EXPECT(ltx2::distilled_latent_metadata(1, false, initial) == stage1,
                   "stage 1's metadata, keys and values");
    initial.advance(5376 * 128);
    initial.advance(127 * 128);
    std::map<std::string, std::string, std::less<>> stage2 = stage1;
    stage2["stage"] = "2";
    stage2["final"] = "true";
    stage2["initial_noise_draws"] = "4";
    stage2["initial_noise_elements"] = "892672";
    stage2["initial_noise_philox_blocks"] = "223168";
    KINOMTL_EXPECT(ltx2::distilled_latent_metadata(2, true, initial) == stage2,
                   "the final latents' metadata, at the stream's later position");

    // Read back, the position a restart resumes from; none for a station without one.
    const std::string source = "stage1.safetensors";
    const std::optional<ltx2::NoiseState> read = ltx2::station_noise(stage1, source);
    KINOMTL_EXPECT(read && read->backend == "torch-mps" && read->profile == "pytorch-2.13.0-mps" &&
                       read->seed == 42 && read->draws == 2 && read->elements == 188288 &&
                       read->philox_blocks == 47072,
                   "the station's noise position, read back");
    KINOMTL_EXPECT(!ltx2::station_noise({{"stage", "1"}}, source),
                   "a station without a position has none");
    const auto refusal = [&](std::map<std::string, std::string, std::less<>> changes) {
        std::map<std::string, std::string, std::less<>> metadata = stage1;
        for (const auto& [key, value] : changes) {
            if (value.empty()) {
                metadata.erase(key);
            } else {
                metadata[key] = value;
            }
        }
        try {
            ltx2::station_noise(metadata, source);
        } catch (const Error& error) {
            return std::string(error.what());
        }
        return std::string();
    };
    const std::string where = "station: " + source + ": ";
    KINOMTL_EXPECT(refusal({{"initial_noise_draws", ""}, {"initial_noise_seed", ""}}) ==
                       where + "the noise position lacks initial_noise_draws, initial_noise_seed",
                   "an incomplete position, each missing key named");
    KINOMTL_EXPECT(refusal({{"initial_noise_elements", "many"}}) ==
                           where + "initial_noise_elements must be a whole number, not many" &&
                       refusal({{"initial_noise_draws", "-1"}}) ==
                           where + "initial_noise_draws must be a whole number, not -1" &&
                       refusal({{"initial_noise_backend", "cuda"}}) ==
                           where + "initial_noise_backend must be torch-mps or mlx, not cuda",
                   "a count that is not a whole number, and another generator, refused");
    // A stream resumed there continues the counts.
    kernels::NoiseStream resumed(normal, 42, 47072, 2, 188288);
    resumed.advance(5376 * 128);
    KINOMTL_EXPECT(resumed.draws() == 3 && resumed.elements() == 188288 + 5376 * 128 &&
                       resumed.philox_blocks() == 47072 + 5376 * 32,
                   "a resumed torch-mps stream counts on from its position");
}

}  // namespace

int main() {
    return test::run("stations", [] {
        const test::TemporaryDirectory directory;
        runtime::Gpu gpu;
        check_text(gpu, directory.path);
        check_scene_embedding(gpu, directory.path);
        check_text_writer(gpu, directory.path);
        check_chunk_prompts(gpu, directory.path);
        check_text_weights(gpu, directory.path);
        check_latents(gpu, directory.path);
        check_read_back(gpu, directory.path);
        check_metadata(gpu);
    });
}
