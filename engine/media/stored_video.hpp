// Opens the first video track with an AVAssetReader for compressed samples. The reader reports
// media timestamps, presentation after the track's edits, and marker buffers at edit boundaries.
// It can omit unneeded samples hidden by edits. Objective-C++ only.
#pragma once

#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>

#include <cstdint>
#include <filesystem>
#include <string>

namespace kinomtl::media {

struct StoredVideo {
    AVAssetTrack* track = nil;  // its time range, timing, size, transform and formats loaded
    AVAssetReader* reader = nil;
    AVAssetReaderTrackOutput* output = nil;
};

// Loads the track and sets up its reader without starting it.
StoredVideo open_stored_video(const std::filesystem::path& path);

// Opens `path` and starts reading its first video track as stored. Throws kinomtl::Error, naming
// "the video PATH", for a path that is not a file, a file with no video track, or one AVFoundation
// cannot read. Called outside an autorelease pool, since an exception does not drain one.
StoredVideo read_stored_video(const std::filesystem::path& path);

// The frames a track shows, counted from its samples as the reader hands them out: a sample whose
// presentation after the edit list starts in the track's time range. A sample the edits hide,
// kept only for the frames decoded from it, is not one; a sample partly hidden by a trim is, its
// presentation starting where the trim ends.
class ShownFrames {
   public:
    explicit ShownFrames(AVAssetTrack* track);

    // Counts the samples of `sample`, a sample buffer of the track, if the track shows them.
    void add(CMSampleBufferRef sample);
    void add(CMTime start, CMTime duration, std::int64_t count);
    std::int64_t frames() const noexcept { return frames_; }
    // Why the frames counted are not the track's: none at all, or the last ending more than a
    // frame before the track does, as a file cut short ends, which AVAssetReader reads to its end
    // without an error. Empty when they are.
    std::string shortfall() const;

   private:
    CMTimeRange range_;
    CMTime frame_;  // the shortest frame, or zero
    CMTime end_;    // where the frames counted end
    std::int64_t frames_ = 0;
};

}  // namespace kinomtl::media
