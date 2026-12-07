// Stations, the files a run passes between its stages: a text station's prompt tensors read for the
// transformer, and latents written in the station layout.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/kernels/noise.hpp"
#include "engine/models/ltx2/latents.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/frame_rate.hpp"
#include "kinomtl/leftovers.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/ltx2/stations.hpp"

namespace kinomtl::ltx2 {

// The metadata written with a two-stage distilled run's latents after `stage`, schema 2: the
// pipeline, the stage, whether it is the last, and where the run's initial-noise stream `initial`
// stands once the stage has drawn its noise, the position a restart resumes from.
std::map<std::string, std::string, std::less<>> distilled_latent_metadata(
    int stage, bool final, const kernels::NoiseStream& initial);

// Where a latents station records the run's initial-noise stream: none for a station that does not
// record it. Throws kinomtl::Error naming `source`, the station's file, for a record that lacks a
// key or holds a value out of its form.
std::optional<NoiseState> station_noise(
    const std::map<std::string, std::string, std::less<>>& metadata, const std::string& source);

// A latents station read back for a restart: `video_latent` [1, C, F, H, W] of `shape` into
// `video`, token-major F16 [F * H * W, C]; with `audio`, `audio_latent` [1, 8, T, 16] into it,
// [T, 128]; and with `keyframes`, `generated_keyframes` [1, C, K, H, W] into it, [K * H * W, C],
// when the station holds them, whether it does returned. With `video` an empty view (rank 0), the
// audio alone, as a text-to-audio run's station holds it. Each tensor BF16, F16 or F32, every value
// finite and within F16's range. Every view must be writable by the CPU. Throws kinomtl::Error
// naming the file and `label`, the latents' generation and stage (as "LTX-2.5 stage-1"), for a
// missing tensor, a shape that does not match, another dtype, or a value that is not finite or
// beyond F16; with `require_keyframes`, for a station without the slots too.
bool read_latent_station(const runtime::SafetensorsFile& station, const std::string& label,
                         const ltx2::VideoLatentShape& shape, const runtime::TensorView& video,
                         const runtime::TensorView* audio, const runtime::TensorView* keyframes,
                         bool require_keyframes);

// The frames T of a latents station's `audio_latent` [1, 8, T, 16], read from its header alone.
// Throws kinomtl::Error naming the file and `label`, as read_latent_station does, for a station
// without an audio latent or with one of another shape.
std::int64_t station_audio_frames(const runtime::SafetensorsFile& station,
                                  const std::string& label);

// The audio latent frames a decode or stage-2 restart of one chunk reads from `station`, for a
// clip whose frames take `clip_frames` at `rate`. The station's own (station_audio_frames), which
// a chunked run's stitch, or a video restart that held such audio, can have made more or fewer
// than the clip's, when the station records the run's frame rate (`fps`, "N/D"), as every station
// a run writes does: its audio is on the run's clock. `clip_frames` otherwise, for a station that
// records no rate, or one this reader cannot read, as another tool's stations, which
// read_latent_station then requires. Throws kinomtl::Error naming the file and `label`, as
// read_latent_station does, for a station without an audio latent or with one of another shape,
// and for one that records another rate and holds other than `clip_frames`: audio made for
// another clock, which would end early or late against the run's video.
std::int64_t restart_audio_frames(const runtime::SafetensorsFile& station, const std::string& label,
                                  FrameRate rate, std::int64_t clip_frames);

// A stream's prompt weights (prompt_weights.hpp): each context row's weight in its text
// attention, [rows], the same F32 on the GPU, and the rows [first, end) that hold the nonzero
// ones. Without weights, none: no values, no buffer and an empty range.
struct StreamWeights {
    std::vector<float> values;
    runtime::Buffer buffer;
    std::int64_t first = 0;
    std::int64_t end = 0;
};

// A text station's valid rows of both encodings, F16 on the GPU, as the transformer takes them,
// with each stream's prompt weights.
struct TextConditioning {
    runtime::Buffer video;  // [rows, video width]
    runtime::Buffer audio;  // [rows, audio width]
    std::int64_t rows = 0;
    StreamWeights video_weights;
    StreamWeights audio_weights;
};

// Gives `text` each stream's row weights, `video` and `audio`, each one per row or empty for none:
// a stream's on the GPU when one is nonzero, none otherwise. Throws kinomtl::Error for a count
// other than its rows, or a weight that is not finite or exceeds kMaxPromptWeight in magnitude.
void set_text_weights(runtime::Gpu& gpu, TextConditioning& text, std::vector<float> video,
                      std::vector<float> audio);
// Whether some stream of `text` holds prompt weights.
bool has_text_weights(const TextConditioning& text) noexcept;

// Whether `file` is a scene embedding, the caption contexts Lightricks ships beside an HDR IC-LoRA:
// a file holding `video_context`, which tells it from a text station.
bool is_scene_embedding(const runtime::SafetensorsFile& file);

// That `station`, a text station or a scene embedding, can condition a run of `generation`: an
// unconditional run's must be the empty prompt's station, which a scene embedding, a fixed
// caption, never is; and a scene embedding that declares a model_version must name `generation`,
// compared lowercase without an "ltx-" prefix. Throws kinomtl::Error. Returns a warning, naming
// the file, for a text station that records another generation (write_text_station), compared the
// same way, which the run goes on with; none for one that records `generation`, or none, as
// stations written before the record and other tools' stations do.
[[nodiscard]] std::optional<std::string> check_text_conditioning(
    const runtime::SafetensorsFile& station, ModelGeneration generation, bool unconditional);

// The rows of `station`'s `video_encoding` [1, T, video width] and `audio_encoding` [1, T, audio
// width] (BF16, F16 or F32) that its `attention_mask` [1, T] marks valid (nonzero), every row
// without a mask, as F16, with the same rows of its `video_prompt_weights` and
// `audio_prompt_weights` [1, T] when it holds them (set_text_weights). A
// scene embedding holds `video_context` and `audio_context` instead, [1, T, width] or [T, width],
// every row valid, and nothing else. With `prefix`, the tensors of that name prefix, as a chunked
// run's station holds each chunk prompt's (chunk_prompt_prefix). Throws kinomtl::Error for
// missing or misshapen tensors, a mask that leaves no row, a value F16 cannot hold finite, or a
// weight set_text_weights refuses.
TextConditioning read_text_conditioning(runtime::Gpu& gpu, const runtime::SafetensorsFile& station,
                                        std::int64_t video_width, std::int64_t audio_width,
                                        std::string_view prefix = {});

// A chunked run's text station holds each chunk prompt's encoding beside the run's own, its
// tensors named with this prefix, "chunk_prompt_K." for chunk prompt K from 1, and its text in the
// metadata under the prefix's name, "chunk_prompt_K".
std::string chunk_prompt_prefix(std::size_t k);

// Writes the transformer's text context, `video` [rows, video width] and `audio` [rows, audio
// width], dense F16 in shared memory, to a new file in the text station layout: `video_encoding`
// [1, rows, video width] and `audio_encoding` [1, rows, audio width], F16, and `attention_mask`
// [1, rows], I32, every row valid, with `extra` tensors beside them. Its metadata names the
// artifact, the prompt when the run has one (an unconditional run's is empty), KinoMTL as its
// producer, the generation whose text connectors encoded it (`generation`, as "LTX-2.5"), and
// the text encoder its prompts went through, as named (`text_encoder`, when one is named), with
// `extra_metadata` beside them.
void write_text_station(const std::filesystem::path& path, Leftovers* leftovers,
                        const runtime::TensorView& video, const runtime::TensorView& audio,
                        const std::optional<std::string>& prompt, ModelGeneration generation,
                        const std::filesystem::path& text_encoder,
                        std::span<const runtime::TensorData> extra = {},
                        const std::map<std::string, std::string, std::less<>>& extra_metadata = {});

// Writes token-major F16 latents, `video` [F * H * W, C] of `shape` and, with `audio`, [T, 8 * 16],
// to a new file in the station layout: `video_latent` [1, C, F, H, W] and `audio_latent`
// [1, 8, T, 16], F16, with `metadata`, a run without audio's station holding no `audio_latent`
// and a text-to-audio run's, `video` an empty view (rank 0), no `video_latent`; and with
// `keyframes`, LTX-2.5's generated keyframe slots [K * H * W, C] on the same grid,
// `generated_keyframes` [1, C, K, H, W], for a stage-2 restart. Every view must be readable by the
// CPU.
void write_latent_station(const std::filesystem::path& path, Leftovers* leftovers,
                          const runtime::TensorView& video, const ltx2::VideoLatentShape& shape,
                          const runtime::TensorView* audio,
                          const std::map<std::string, std::string, std::less<>>& metadata,
                          const runtime::TensorView* keyframes = nullptr);

// One video latent of a station that holds several, as a chunked run's stage-2 start holds each
// chunk's: its tensor's name, its latent grid, and its rows, token-major F16 [F * H * W, C] in
// shared memory, which the CPU reads to write them and writes to read them.
struct LatentPart {
    std::string name;
    ltx2::VideoLatentShape shape;
    runtime::TensorView video;
};

// The tensor of chunk `k`, from 1, in a station of a chunked run's stage-2 input, which holds each
// chunk's latent on its own: "chunk_K.video_latent". A run of one pass holds its latent as
// `video_latent`, as the station layout does.
std::string chunk_latent_name(std::size_t k);

// Captures stage 2's input before its buffers change, and writes it to a new file: each
// part's video latent under its name, [1, C, F, H, W] F16 channels first, as the station layout
// holds one; with `keyframes`, the generated keyframe slots [K * H * W, C] on the first part's
// grid, `generated_keyframes` [1, C, K, H, W], for a run of one pass; and `metadata`. It holds no
// audio: stage 2's audio starts from the stage-1 latents'. Every view must be readable by the CPU.
class Stage2Station {
   public:
    Stage2Station(std::span<const LatentPart> parts, const runtime::TensorView* keyframes);
    void write(const std::filesystem::path& path, Leftovers* leftovers,
               const std::map<std::string, std::string, std::less<>>& metadata) const;

   private:
    struct Tensor {
        std::string name;
        std::vector<std::int64_t> shape;
        std::vector<_Float16> samples;
    };
    std::vector<Tensor> tensors_;
};

// A stage-2 start read back for a stage-2 restart (GenerateRequest::stage2_start): each part's
// tensor into its rows, BF16, F16 or F32, every value finite and within F16's range; with
// `keyframes`, the generated keyframe slots, which it must hold. Metadata that names a generation
// must match the run, as "LTX-2.5"; a file without metadata, as a script may write one, is read
// by its tensors alone. Throws kinomtl::Error naming the file: for a missing tensor, saying how
// this run's start is laid out when the file holds the other layout (one video_latent for a chunked
// run, or chunk tensors for a run of one pass), and for a chunk past this run's; for a tensor of
// another shape or dtype; for a value that is not finite or beyond F16; and for another generation.
void read_stage2_start(const runtime::SafetensorsFile& station, std::span<const LatentPart> parts,
                       const runtime::TensorView* keyframes,
                       const std::map<std::string, std::string, std::less<>>& expected_metadata);

// One condition of a stage, for its media-conditioning sidecar: its source as given, the pixel
// frame it conditions, the strength the stage gave it, its encoding, the latent tokens of `frames`
// latent frames, F16 [frames * height * width, C] token-major on a height x width latent grid, in
// memory the CPU can read, and for an EXR what its samples hold, as the run's --hdr says. An image
// has one frame; a reference video, every frame of the stage's latent.
struct MediaCondition {
    enum class Reference { none, hdr, sdr };

    std::filesystem::path source;
    std::int64_t frame = 0;
    double strength = 1.0;
    runtime::TensorView latent;
    std::int64_t height = 0;
    std::int64_t width = 0;
    std::optional<HdrAuthoring> hdr = std::nullopt;  // unset for an SDR image
    Reference reference = Reference::none;
    std::int64_t frames = 1;
    bool each_chunk = false;
    bool last = false;
};

// Writes one stage's media-conditioning sidecar to a new file, schema 1: each condition's encoding
// as `condition_N_latent`, F32 [1, C, frames, height, width], in author order, and the metadata
// naming the stage, its geometry (`frames` frames of `width` x `height` pixels, at `fps`),
// `first_frame_mode` and each condition's family, source, strength and tensor, an image's frame and
// HDR authoring too (--hdr's name for an EXR's samples, none for an SDR image). Image records
// keep the signed frame and, when set, each_chunk and last. A reference's family is hdr-reference
// or reference-video. Its fps and strengths are written in the shortest
// spelling that reads back as the same double, as 24 or 0.9.
void write_media_conditioning(const std::filesystem::path& path, Leftovers* leftovers, int stage,
                              std::span<const MediaCondition> conditions,
                              std::string_view first_frame_mode, std::int64_t frames,
                              std::int64_t width, std::int64_t height, double fps);

// One stage's media-conditioning sidecar read back: the stage, whether a condition on frame 0
// anchors (`first_frame_mode` anchor) or guides, and each condition in the file's order, its
// frame, its strength and its encoding, F32 [height * width, channels] token-major.
struct StageMediaConditioning {
    struct Condition {
        std::int64_t frame = 0;
        double strength = 1.0;
        std::int64_t height = 0;
        std::int64_t width = 0;
        std::vector<float> latent;
        bool each_chunk = false;
        bool last = false;
    };
    int stage = 0;
    bool anchor_first_frame = true;
    std::int64_t channels = 0;
    std::vector<Condition> conditions;
};

// Reads a sidecar as write_media_conditioning writes it, schema 1, whose conditions are images:
// family image or keyframe, each encoding F32 [1, C, 1, h, w] with one C. Each strength is read
// as std::from_chars reads a double: an optional minus, digits with an optional point and
// exponent, as 1, 0.9, 1.0 or 1e-05, or inf or nan, which a stage then refuses; no spaces, plus
// sign or underscores. Throws kinomtl::Error, naming the file and the key, for another artifact or
// schema, a missing or malformed value, another family, or a misshapen encoding.
StageMediaConditioning read_media_conditioning(const std::filesystem::path& path);

}  // namespace kinomtl::ltx2
