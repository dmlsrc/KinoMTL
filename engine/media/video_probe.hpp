// What a run that holds a video fixed needs to know of it before reading it: its first video
// track's frames, frame rate and size, read through AVFoundation from the samples as they are
// stored (media/stored_video.hpp), so nothing is decoded.
//
// The frames are the samples the track shows, those its edit list does not hide (a sample hidden
// by a trim stays in the file only for the frames decoded from it): as many as media::VideoReader
// returns for any track whose edits show media from its start. For a track that starts with an
// empty edit, VideoReader returns one frame more, the composition's for the gap. A track whose
// frames end more than a frame before it does, as a file cut short ends, is refused: AVAssetReader
// reads such a file to where it ends without an error.
//
// The rate is the track's nominal frame rate, AVFoundation's frames a second over its samples'
// durations, as an exact fraction, by the first of these that applies:
//   1. Within 0.05% of an integer N or of N x 1000/1001, the NTSC family, the nearer of the two:
//      24, 25 or 30, or 24000/1001 for 23.976, 30000/1001 for 29.97 and 60000/1001 for 59.94.
//      A writer that rounds each frame's time to its timescale, as VideoWriter rounds 29.97 to
//      24000ths, moves the nominal rate by at most half a tick over the whole clip.
//   2. Every frame lasting the track's minFrameDuration, the nominal rate within 0.01% of its
//      inverse: that inverse exactly, 25/2 for frames of 1920/24000 s.
//   3. Otherwise, a variable rate: the samples over the time they last, exactly.
#pragma once

#include <cstdint>
#include <filesystem>

#include "kinomtl/frame_rate.hpp"

namespace kinomtl::media {

// A video file's first video track as a run that holds it reads it: its frames, counted from
// its samples without decoding them, its nominal frame rate as a fraction (24, 25,
// 30000/1001...), and its size as shown, its orientation applied.
struct VideoInfo {
    std::int64_t frames = 0;
    FrameRate rate;
    std::int64_t width = 0;
    std::int64_t height = 0;
};

// Throws kinomtl::Error for a path that is not a file, a file with no video track, or one
// AVFoundation cannot read, and for a video track that shows no frames, ends early as a file cut
// short does, or has no frame rate.
VideoInfo probe_video(const std::filesystem::path& path);

}  // namespace kinomtl::media
