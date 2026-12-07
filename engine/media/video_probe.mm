#include "engine/media/video_probe.hpp"

#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <numeric>
#include <optional>
#include <string>

#include "engine/media/stored_video.hpp"
#include "engine/runtime/foundation.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/frame_rate.hpp"

#if !__has_feature(objc_arc)
#error "Objective-C++ files must be compiled with ARC"
#endif

namespace kinomtl::media {

namespace {

using runtime::describe;

// How near the nominal rate must be to an integer or an NTSC rate to be that rate, relative to it:
// half the 0.1% between N and N x 1000/1001.
constexpr double kStandardTolerance = 5e-4;
// How near the nominal rate must be to the shortest frame's rate for every frame to last as long.
constexpr double kConstantTolerance = 1e-4;

FrameRate reduced(std::int64_t numerator, std::int64_t denominator) {
    const std::int64_t divisor = std::gcd(numerator, denominator);
    return {numerator / divisor, denominator / divisor};
}

// The integer or NTSC rate within kStandardTolerance of `nominal`, the nearer, if there is one.
// A rate past a million frames a second, which no video has, is none, and the casts stay in range.
std::optional<FrameRate> standard_rate(double nominal) {
    if (nominal > 1e6) {
        return std::nullopt;
    }
    const double integer = std::round(nominal);
    const double ntsc = std::round(nominal * 1.001);
    const double integer_error = integer >= 1 ? std::fabs(nominal / integer - 1) : 1;
    const double ntsc_error = ntsc >= 1 ? std::fabs(nominal * 1.001 / ntsc - 1) : 1;
    if (integer_error <= kStandardTolerance && integer_error <= ntsc_error) {
        return FrameRate{static_cast<std::int64_t>(integer), 1};
    }
    if (ntsc_error <= kStandardTolerance) {
        return reduced(static_cast<std::int64_t>(ntsc) * 1000, 1001);
    }
    return std::nullopt;
}

// The rate by the rule in video_probe.hpp, from the track's nominal rate and shortest frame and
// its `samples` lasting `span` in all, or none.
std::optional<FrameRate> track_rate(double nominal, CMTime shortest, std::int64_t samples,
                                    CMTime span) {
    if (std::isfinite(nominal) && nominal > 0) {
        if (const std::optional<FrameRate> standard = standard_rate(nominal)) {
            return standard;
        }
        if (CMTIME_IS_NUMERIC(shortest) && shortest.value > 0 && shortest.timescale > 0 &&
            std::fabs(nominal * CMTimeGetSeconds(shortest) - 1) <= kConstantTolerance) {
            return reduced(shortest.timescale, shortest.value);
        }
    }
    if (samples > 0 && CMTIME_IS_NUMERIC(span) && span.value > 0 && span.timescale > 0) {
        return reduced(samples * span.timescale, span.value);
    }
    return std::nullopt;
}

}  // namespace

VideoInfo probe_video(const std::filesystem::path& path) {
    const StoredVideo video = read_stored_video(path);
    VideoInfo info;
    std::int64_t samples = 0;
    CMTime span = kCMTimeZero;  // the samples' durations
    std::string problem;
    @autoreleasepool {
        AVAssetTrack* track = video.track;
        ShownFrames shown(track);
        bool more = true;
        while (more) {
            @autoreleasepool {
                CMSampleBufferRef sample = [video.output copyNextSampleBuffer];
                if (sample == nullptr) {
                    more = false;
                } else {
                    // A marker buffer, such as an edit's boundary, holds no sample.
                    const CMItemCount count = CMSampleBufferGetNumSamples(sample);
                    if (count > 0) {
                        samples += count;
                        const CMTime duration = CMSampleBufferGetDuration(sample);
                        if (CMTIME_IS_NUMERIC(duration)) {
                            span = CMTimeAdd(span, duration);
                        }
                        shown.add(sample);
                    }
                    CFRelease(sample);
                }
            }
        }
        if (video.reader.status != AVAssetReaderStatusCompleted) {
            problem = "reading its samples failed after " + std::to_string(shown.frames()) +
                      " frames: " + describe(video.reader.error);
        } else {
            problem = shown.shortfall();
        }
        if (problem.empty()) {
            info.frames = shown.frames();
            const std::optional<FrameRate> rate =
                track_rate(track.nominalFrameRate, track.minFrameDuration, samples, span);
            if (!rate) {
                problem = "its video track has no frame rate";
            } else {
                info.rate = *rate;
            }
            // As shown: the stored size turned by the track's transform.
            const CGSize stored = track.naturalSize;
            const CGRect turned = CGRectApplyAffineTransform(
                CGRectMake(0, 0, stored.width, stored.height), track.preferredTransform);
            info.width = std::lround(std::fabs(turned.size.width));
            info.height = std::lround(std::fabs(turned.size.height));
        }
    }
    if (!problem.empty()) {
        throw Error("the video " + path.string() + ": " + problem);
    }
    return info;
}

}  // namespace kinomtl::media
