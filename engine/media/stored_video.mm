#include "engine/media/stored_video.hpp"

#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>

#include <dispatch/dispatch.h>

#include <cstdint>
#include <filesystem>
#include <format>
#include <string>
#include <system_error>

#include "engine/runtime/foundation.hpp"
#include "kinomtl/error.hpp"

#if !__has_feature(objc_arc)
#error "Objective-C++ files must be compiled with ARC"
#endif

namespace kinomtl::media {

namespace {

using runtime::describe;

// AVFoundation's loads of the tracks and of the track's properties fail past this.
constexpr std::int64_t kLoadLimitSeconds = 30;

bool waited(dispatch_semaphore_t done) {
    return dispatch_semaphore_wait(
               done, dispatch_time(DISPATCH_TIME_NOW, kLoadLimitSeconds * NSEC_PER_SEC)) == 0;
}

// The track's properties that the probe and the remux read.
NSArray<NSString*>* track_keys() {
    return @[
        @"timeRange", @"naturalTimeScale", @"nominalFrameRate", @"minFrameDuration", @"naturalSize",
        @"preferredTransform", @"formatDescriptions", @"segments"
    ];
}

}  // namespace

StoredVideo open_stored_video(const std::filesystem::path& path) {
    std::error_code error_code;
    if (!std::filesystem::is_regular_file(path, error_code)) {
        throw Error("the video " + path.string() + " is not a file");
    }
    StoredVideo video;
    std::string problem;
    @autoreleasepool {
        AVURLAsset* asset = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:@(path.c_str())]
                                                options:nil];
        __block NSArray<AVAssetTrack*>* tracks = nil;
        __block NSError* tracks_error = nil;
        dispatch_semaphore_t tracks_loaded = dispatch_semaphore_create(0);
        [asset loadTracksWithMediaType:AVMediaTypeVideo
                     completionHandler:^(NSArray<AVAssetTrack*>* loaded, NSError* error) {
                       tracks = loaded;
                       tracks_error = error;
                       dispatch_semaphore_signal(tracks_loaded);
                     }];
        if (!waited(tracks_loaded)) {
            problem = "AVFoundation did not load its tracks within " +
                      std::to_string(kLoadLimitSeconds) + " s";
        } else if (tracks == nil) {
            problem = "AVFoundation cannot read it: " + describe(tracks_error);
        } else if (tracks.count == 0) {
            problem = "it has no video track";
        } else {
            video.track = tracks.firstObject;
            dispatch_semaphore_t keys_loaded = dispatch_semaphore_create(0);
            [video.track loadValuesAsynchronouslyForKeys:track_keys()
                                       completionHandler:^{
                                         dispatch_semaphore_signal(keys_loaded);
                                       }];
            if (!waited(keys_loaded)) {
                problem = "AVFoundation did not load its video track within " +
                          std::to_string(kLoadLimitSeconds) + " s";
            }
            for (NSString* key in track_keys()) {
                NSError* error = nil;
                if (problem.empty() &&
                    [video.track statusOfValueForKey:key error:&error] != AVKeyValueStatusLoaded) {
                    problem = "AVFoundation cannot read its video track's " +
                              runtime::from_ns(key) + ": " + describe(error);
                }
            }
        }
        if (problem.empty()) {
            NSError* error = nil;
            video.reader = [[AVAssetReader alloc] initWithAsset:asset error:&error];
            // No output settings: each sample as it is stored.
            video.output = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:video.track
                                                                      outputSettings:nil];
            if (video.reader == nil) {
                problem = "AVAssetReader refused it: " + describe(error);
            } else if (![video.reader canAddOutput:video.output]) {
                problem = "AVAssetReader cannot read its video samples as stored";
            } else {
                video.output.alwaysCopiesSampleData = NO;
                [video.reader addOutput:video.output];
            }
        }
    }
    if (!problem.empty()) {
        throw Error("the video " + path.string() + ": " + problem);
    }
    return video;
}

StoredVideo read_stored_video(const std::filesystem::path& path) {
    StoredVideo video = open_stored_video(path);
    if (![video.reader startReading]) {
        throw Error("the video " + path.string() +
                    ": AVAssetReader cannot start: " + describe(video.reader.error));
    }
    return video;
}

ShownFrames::ShownFrames(AVAssetTrack* track)
    : range_(track.timeRange), frame_(track.minFrameDuration), end_(range_.start) {
    if (!CMTIME_IS_NUMERIC(frame_) || CMTimeCompare(frame_, kCMTimeZero) < 0) {
        frame_ = kCMTimeZero;
    }
}

void ShownFrames::add(CMSampleBufferRef sample) {
    add(CMSampleBufferGetOutputPresentationTimeStamp(sample),
        CMSampleBufferGetOutputDuration(sample), CMSampleBufferGetNumSamples(sample));
}

void ShownFrames::add(CMTime start, CMTime duration, std::int64_t count) {
    if (count <= 0 || !CMTIME_IS_NUMERIC(start) || !CMTimeRangeContainsTime(range_, start)) {
        return;
    }
    frames_ += count;
    const CMTime end = CMTIME_IS_NUMERIC(duration) ? CMTimeAdd(start, duration) : start;
    if (CMTimeCompare(end, end_) > 0) {
        end_ = end;
    }
}

std::string ShownFrames::shortfall() const {
    const CMTime track_end = CMTimeRangeGetEnd(range_);
    if (CMTimeCompare(CMTimeAdd(end_, frame_), track_end) < 0) {
        return "its video samples end at " + std::format("{:.3f}", CMTimeGetSeconds(end_)) +
               " s, before its video track's end at " +
               std::format("{:.3f}", CMTimeGetSeconds(track_end)) + " s: the file is cut short";
    }
    if (frames_ == 0) {
        return "its video track shows no frames";
    }
    return {};
}

}  // namespace kinomtl::media
