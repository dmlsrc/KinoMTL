// Video out: HEVC Main 10 in an MP4 through AVAssetWriter, with an optional ALAC audio track. Each
// frame is converted on the GPU straight into one of the writer's own IOSurface pool buffers,
// 10-bit video-range 4:2:0 with chroma sited left, so a frame reaches the encoder with no copy and
// no color conversion: by the YUV kernel, BT.709, for an SDR run, or for an HDR run by the hdr
// kernels' HLG (kernels/hdr.hpp), BT.2100 HLG in BT.2020. The stream is tagged with what it holds
// (primaries, transfer and matrix) at a quality from 0 to 1, 0.65 by default; presentation times
// count 24000ths of a second, each frame's rounded once from its exact rational position (half to
// even), and the track keeps that timescale, so long NTSC-family runs do not drift.
//
// The audio, when given, is encoded as Apple Lossless with a 24-bit hint (audio_track.hpp): the
// writer pulls it on a queue of its own as the encoder drains, in sample buffers that wrap the
// samples' memory (a custom block source holds their owner, no copy). The session ends at the last
// frame's end, so the file's audio and video last as long as each other.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>

#include "engine/kernels/hdr.hpp"
#include "engine/media/audio_samples.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/frame_rate.hpp"
#include "kinomtl/leftovers.hpp"
#include "kinomtl/staged_file.hpp"

namespace kinomtl::media {

// The video timescale: 24000 ticks a second, exact for 24, 25, 30, 48, 50, 60 and 24000/1001.
constexpr std::int32_t kVideoTimescale = 24000;
// The HEVC encoder's quality when none is given.
constexpr double kDefaultVideoQuality = 0.65;

// Frame `index`'s presentation time in ticks of kVideoTimescale: index / rate, rounded half to
// even. Throws kinomtl::Error for a rate that is not positive.
std::int64_t frame_ticks(std::int64_t index, FrameRate rate);

class VideoWriter {
   public:
    // Starts an encode of `width` x `height` frames (both even) to `path`, which must not exist,
    // with `audio` as its sound track if given. The file is written beside `path` as a partial,
    // NAME.partial-HEX, registered with `leftovers` (StagedFile), and appears at `path` only when
    // finish() completes; a writer destroyed before then cancels and leaves nothing. `quality` is
    // the HEVC encoder's, 0 to 1. With `hlg`, the frames are an HDR run's codes of that working
    // signal, encoded as BT.2100 HLG.
    VideoWriter(runtime::Gpu& gpu, const std::filesystem::path& path, Leftovers* leftovers,
                std::int64_t width, std::int64_t height, FrameRate rate,
                const AudioSamples* audio = nullptr, double quality = kDefaultVideoQuality,
                std::optional<kernels::HdrWorking> hlg = std::nullopt);
    VideoWriter(const VideoWriter&) = delete;
    VideoWriter& operator=(const VideoWriter&) = delete;
    ~VideoWriter();

    // Converts and appends frames, dense FP16 [n, H, W, 3] on the GPU in the decoder's [-1, 1].
    // Waits for the encoder to take each frame, and throws kinomtl::Error if it fails or takes
    // none for 30 s.
    void append(const runtime::TensorView& frames);
    // Ends the stream at the last frame's end, waits for the audio and the file, and moves it to
    // its path.
    void finish();
    // finish() but the move, which staged() then makes, alone or with other outputs
    // (StagedFile::publish_all).
    void complete();
    StagedFile& staged() noexcept;

    std::int64_t frames() const noexcept;

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace kinomtl::media
