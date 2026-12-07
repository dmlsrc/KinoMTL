// A run's output names: the stem it generates, the files it writes beside the MP4, and the
// reservation that keeps a name the run's until it ends.
#pragma once

#include <ctime>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "kinomtl/leftovers.hpp"

namespace kinomtl::config {

// The generated stem, without an extension: DIRECTORY/NAME_YYYYMMDD_HHMMSS, `now` in local
// time and a leading ~ of DIRECTORY expanded (expand_user). NAME is `prefix` with whitespace
// stripped from both ends and every character but a letter, a number, '-', '_' and '.' replaced
// by '_', each byte that is not UTF-8 included, then '.' and '_' stripped from both ends;
// "kinomtl" when nothing is left. Letters and numbers are Unicode's general categories L and N,
// not M.
std::filesystem::path timestamped_output_base(const std::filesystem::path& directory,
                                              std::string_view prefix, std::time_t now);

// The MP4 a run writes for `path`: `path` when its extension is .mp4 in any case, otherwise
// `path` with its extension, if it has one, replaced by .mp4.
std::filesystem::path normalized_video_path(const std::filesystem::path& path);

// Every file a run may write beside STEM.mp4, the files KinoMTL writes among them.
struct OutputBundle {
    std::filesystem::path video;           // STEM.mp4
    std::filesystem::path audio;           // STEM.m4a, a text-to-audio run's in its place
    std::filesystem::path stage1_latents;  // STEM_stage1.safetensors
    std::filesystem::path final_latents;   // STEM.safetensors
    std::filesystem::path intermediates;   // STEM_intermediates/
    std::filesystem::path stage2_upscaled;
    std::filesystem::path stage2_start;
    std::filesystem::path text_conditioning;    // STEM_text.safetensors
    std::filesystem::path stage1_conditioning;  // STEM_stage1_conditioning.safetensors
    std::filesystem::path stage2_conditioning;  // STEM_stage2_conditioning.safetensors
    std::filesystem::path run_log;              // STEM_run.json
    std::filesystem::path console_log;          // STEM_console.log
    std::filesystem::path effective_config;     // STEM_config.toml
    std::filesystem::path audio_waveform;       // STEM.wav
    std::filesystem::path original_video;       // STEM_orig.mp4
    std::filesystem::path vae_frames;           // STEM_vae_frames, a directory of PNGs
    std::filesystem::path frames;               // STEM_frames.safetensors, a restart's frames
    std::filesystem::path exr_frames;           // STEM_exr, an HDR run's EXR frames
    std::filesystem::path heic_frames;          // STEM_heic, an HDR run's PQ HEIC frames
};

// The bundle of normalized_video_path(video).
OutputBundle output_bundle(const std::filesystem::path& video);

// The file beside `target` that reserves it for a KinoMTL run, NAME.kinomtl-reservation, in
// sight.
std::filesystem::path reservation_marker(const std::filesystem::path& target);

// A reservation of a target: its marker, made new with mode 600 and holding "pid=PID\n" and
// "target=NAME\n", and removed when this is destroyed or released; registered with the program's
// leftovers host, if it has one (kinomtl/leftovers.hpp), so a signal that ends the process
// removes it too.
class OutputReservation {
   public:
    OutputReservation() = default;
    // Throws kinomtl::Error when the marker exists, naming it, or cannot be made.
    OutputReservation(const std::filesystem::path& target, Leftovers* leftovers);
    // The reservation of `target`, or none when its marker exists. Throws kinomtl::Error when the
    // marker cannot be made.
    static std::optional<OutputReservation> try_reserve(const std::filesystem::path& target,
                                                        Leftovers* leftovers);
    OutputReservation(OutputReservation&& other) noexcept;
    OutputReservation& operator=(OutputReservation&& other) noexcept;
    OutputReservation(const OutputReservation&) = delete;
    OutputReservation& operator=(const OutputReservation&) = delete;
    ~OutputReservation();

    const std::filesystem::path& marker() const noexcept { return marker_; }
    void release() noexcept;

   private:
    struct Adopt {};
    OutputReservation(std::filesystem::path marker, Leftovers* leftovers, Adopt)
        : marker_(std::move(marker)), leftover_(leftovers, marker_, Leftovers::Kind::file) {}

    std::filesystem::path marker_;
    Leftover leftover_;
};

struct OutputRequest {
    // --output, an exact path that is never renamed; empty to generate a name.
    std::filesystem::path output;
    // --output-dir and --output-prefix, for a generated name; an empty prefix takes
    // `default_prefix`. A suffix, KinoMTL's own, follows the prefix as _SUFFIX.
    std::filesystem::path directory;
    std::string prefix;
    std::string default_prefix;
    std::string suffix;
    // Whether the run writes the frame directory, which then must not exist either.
    bool vae_frames = false;
    // Whether the run writes its frames file in the bundle, which then must not exist either.
    bool frames = false;
    // Whether an HDR run writes its EXR frames and its HEIC frames, which then must not exist
    // either.
    bool exr_frames = false;
    bool heic_frames = false;
    // Whether the run is text to audio, whose output is STEM.m4a in place of STEM.mp4: the bundle
    // stays the same, and the M4A is reserved.
    bool audio_only = false;
    bool intermediates = false;
};

struct ReservedOutput {
    OutputBundle bundle;
    OutputReservation reservation;  // the MP4's, or a text-to-audio run's M4A's
};

// The run's outputs, their MP4 reserved, or a text-to-audio run's M4A, its directory made if it
// is missing. An exact output, its leading ~ expanded and its extension replaced as
// normalized_video_path replaces it, is refused when any bundle file exists or is reserved. A
// generated name tries _2, _3 and on until the same check finds a free bundle. Symbolic links
// count, broken or not; the frame directories and the frames file count only when requested.
// Only KinoMTL's own reservation markers count. The marker is created exclusively, then
// registered with `leftovers`. This coordinates KinoMTL runs; other programs need not honor it.
// Throws kinomtl::Error, naming the conflicting path for an exact output.
ReservedOutput reserve_output(const OutputRequest& request, std::time_t now, Leftovers* leftovers);

}  // namespace kinomtl::config
