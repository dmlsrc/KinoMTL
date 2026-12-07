#include "engine/media/audio_reader.hpp"

#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioFormat.h>
#import <CoreAudio/CoreAudioTypes.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>

#include <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <limits>
#include <span>
#include <string>
#include <system_error>
#include <vector>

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
constexpr std::int64_t kNoLimit = std::numeric_limits<std::int64_t>::max();

bool waited(dispatch_semaphore_t done) {
    return dispatch_semaphore_wait(
               done, dispatch_time(DISPATCH_TIME_NOW, kLoadLimitSeconds * NSEC_PER_SEC)) == 0;
}

// The track's properties the reader reads.
NSArray<NSString*>* track_keys() { return @[ @"timeRange", @"formatDescriptions" ]; }

// Whether AVFoundation can mix channels laid out as `layout` to stereo: Core Audio's matrix for
// that conversion has a coefficient that is not zero. Not for no layout, nor for one Core Audio
// cannot mix, such as discrete channels, which AVFoundation mixes to silence.
bool mixes_to_stereo(const AudioChannelLayout* layout) {
    if (layout == nullptr) {
        return false;
    }
    AudioChannelLayout stereo{};
    stereo.mChannelLayoutTag = kAudioChannelLayoutTag_Stereo;
    const AudioChannelLayout* layouts[] = {layout, &stereo};
    UInt32 size = 0;
    if (AudioFormatGetPropertyInfo(kAudioFormatProperty_MatrixMixMap, sizeof layouts, layouts,
                                   &size) != noErr ||
        size < sizeof(Float32)) {
        return false;
    }
    std::vector<Float32> matrix(size / sizeof(Float32));
    return AudioFormatGetProperty(kAudioFormatProperty_MatrixMixMap, sizeof layouts, layouts, &size,
                                  matrix.data()) == noErr &&
           std::ranges::any_of(matrix, [](Float32 coefficient) { return coefficient != 0; });
}

// A file's first audio track, set up to decode as read_audio reads it, not yet reading.
struct Track {
    AVAssetReader* reader = nil;
    AVAssetReaderTrackOutput* output = nil;
    CMTime end = kCMTimeInvalid;  // where the track's presentation ends
    int stored_channels = 0;
    int channels = 0;  // as read
    double stored_rate = 0;
    std::int64_t packet_frames = 0;  // a stored packet's frames at the stored rate, or 0
};

// Opens `path`'s first audio track. Throws kinomtl::Error, naming "the audio PATH". Called outside
// an autorelease pool, since an exception does not drain one.
Track open_track(const std::filesystem::path& path) {
    std::error_code error_code;
    if (!std::filesystem::is_regular_file(path, error_code)) {
        throw Error("the audio " + path.string() + " is not a file");
    }
    Track track;
    std::string problem;
    @autoreleasepool {
        // Precise timing: an MP3's end comes from a scan of its frames, not from its bit rate.
        AVURLAsset* asset =
            [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:@(path.c_str())]
                                options:@{
                                    AVURLAssetPreferPreciseDurationAndTimingKey : @YES
                                }];
        __block NSArray<AVAssetTrack*>* tracks = nil;
        __block NSError* tracks_error = nil;
        dispatch_semaphore_t tracks_loaded = dispatch_semaphore_create(0);
        [asset loadTracksWithMediaType:AVMediaTypeAudio
                     completionHandler:^(NSArray<AVAssetTrack*>* loaded, NSError* error) {
                       tracks = loaded;
                       tracks_error = error;
                       dispatch_semaphore_signal(tracks_loaded);
                     }];
        AVAssetTrack* audio = nil;
        if (!waited(tracks_loaded)) {
            problem = "AVFoundation did not load its tracks within " +
                      std::to_string(kLoadLimitSeconds) + " s";
        } else if (tracks == nil) {
            problem = "AVFoundation cannot read it: " + describe(tracks_error);
        } else if (tracks.count == 0) {
            problem = "it has no audio track";
        } else {
            audio = tracks.firstObject;
            dispatch_semaphore_t keys_loaded = dispatch_semaphore_create(0);
            [audio loadValuesAsynchronouslyForKeys:track_keys()
                                 completionHandler:^{
                                   dispatch_semaphore_signal(keys_loaded);
                                 }];
            if (!waited(keys_loaded)) {
                problem = "AVFoundation did not load its audio track within " +
                          std::to_string(kLoadLimitSeconds) + " s";
            }
            for (NSString* key in track_keys()) {
                NSError* error = nil;
                if (problem.empty() &&
                    [audio statusOfValueForKey:key error:&error] != AVKeyValueStatusLoaded) {
                    problem = "AVFoundation cannot read its audio track's " +
                              runtime::from_ns(key) + ": " + describe(error);
                }
            }
        }
        const AudioStreamBasicDescription* stored = nullptr;
        const AudioChannelLayout* layout = nullptr;
        if (problem.empty()) {
            const auto description =
                (__bridge CMAudioFormatDescriptionRef)audio.formatDescriptions.firstObject;
            // The stored layout is the one the decoder gives: the richest format the system
            // decodes. A stream of layers describes its base layer alone: HE-AAC v2's is mono at
            // half the rate, which its parametric stereo and spectral band replication make
            // stereo at the full rate.
            const AudioFormatListItem* richest =
                description != nullptr
                    ? CMAudioFormatDescriptionGetRichestDecodableFormat(description)
                    : nullptr;
            stored = richest != nullptr ? &richest->mASBD
                     : description != nullptr
                         ? CMAudioFormatDescriptionGetStreamBasicDescription(description)
                         : nullptr;
            size_t layout_size = 0;
            layout = description != nullptr
                         ? CMAudioFormatDescriptionGetChannelLayout(description, &layout_size)
                         : nullptr;
            if (stored == nullptr || stored->mChannelsPerFrame == 0) {
                problem = "its audio track has no format";
            } else if (CMTimeCompare(audio.timeRange.duration, kCMTimeZero) <= 0) {
                // AVAssetReader will not start on an empty track.
                problem = "its audio track holds no samples";
            }
        }
        if (problem.empty()) {
            track.end = CMTimeRangeGetEnd(audio.timeRange);
            track.stored_channels = static_cast<int>(stored->mChannelsPerFrame);
            track.stored_rate = stored->mSampleRate;
            track.packet_frames = stored->mFramesPerPacket;
            NSMutableDictionary* settings = [@{
                AVFormatIDKey : @(kAudioFormatLinearPCM),
                AVLinearPCMIsFloatKey : @YES,
                AVLinearPCMBitDepthKey : @32,
                AVLinearPCMIsNonInterleaved : @NO,
                AVLinearPCMIsBigEndianKey : @NO,
            } mutableCopy];
            track.channels = std::min(track.stored_channels, 2);
            if (track.stored_channels > 2) {
                // Mixed by position, or the first two channels in order when there is none.
                AudioChannelLayout out{};
                out.mChannelLayoutTag = mixes_to_stereo(layout)
                                            ? kAudioChannelLayoutTag_Stereo
                                            : (kAudioChannelLayoutTag_DiscreteInOrder | 2);
                settings[AVNumberOfChannelsKey] = @2;
                settings[AVChannelLayoutKey] = [NSData dataWithBytes:&out length:sizeof out];
            }
            NSError* error = nil;
            track.reader = [[AVAssetReader alloc] initWithAsset:asset error:&error];
            track.output = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:audio
                                                                      outputSettings:settings];
            if (track.reader == nil) {
                problem = "AVAssetReader refused it: " + describe(error);
            } else if (![track.reader canAddOutput:track.output]) {
                problem = "AVAssetReader cannot decode its audio to F32";
            } else {
                // Each buffer is copied once, into its place, so the reader need not copy it.
                track.output.alwaysCopiesSampleData = NO;
                [track.reader addOutput:track.output];
            }
        }
    }
    if (!problem.empty()) {
        throw Error("the audio " + path.string() + ": " + problem);
    }
    return track;
}

// The frames of `rate` that start from `start` before `end`, or kNoLimit when either is not a time.
std::int64_t presented(CMTime start, CMTime end, int rate) {
    if (!CMTIME_IS_NUMERIC(start) || !CMTIME_IS_NUMERIC(end)) {
        return kNoLimit;
    }
    const CMTime span = CMTimeSubtract(end, start);
    if (CMTimeCompare(span, kCMTimeZero) <= 0) {
        return 0;
    }
    const CMTime frames =
        CMTimeConvertScale(span, rate, kCMTimeRoundingMethod_RoundTowardPositiveInfinity);
    return CMTIME_IS_NUMERIC(frames) ? frames.value : kNoLimit;
}

// Why a decoded buffer's format is not interleaved F32 of `channels` at `rate`, the rate of the
// buffers before it (0 for the first, which sets it), or nothing.
std::string format_problem(const AudioStreamBasicDescription* format, int channels, double rate) {
    if (format == nullptr || format->mFormatID != kAudioFormatLinearPCM ||
        (format->mFormatFlags & kAudioFormatFlagIsFloat) == 0 ||
        (format->mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0 ||
        format->mBitsPerChannel != 32 ||
        format->mChannelsPerFrame != static_cast<UInt32>(channels) ||
        format->mBytesPerFrame != sizeof(float) * static_cast<UInt32>(channels)) {
        return "AVAssetReader returned its audio in another format than " +
               std::to_string(channels) + " interleaved F32 channels";
    }
    if (rate != 0 && format->mSampleRate != rate) {
        return std::format("its sample rate changes from {} Hz to {} Hz", rate,
                           format->mSampleRate);
    }
    return {};
}

// What a decode read.
struct Decoded {
    std::int64_t frames = 0;
    int sample_rate = 0;
};

// Decodes `track` from its start until the first of its end, the end of its samples, and the
// limit: ceil(max_seconds x rate) frames, and at most `max_frames`. Copies the frames into
// `destination` unless it is empty. `problem` says what went wrong, with the frames read so far.
Decoded decode(Track& track, double max_seconds, std::int64_t max_frames,
               std::span<float> destination, std::string& problem) {
    Decoded decoded;
    double rate = 0;
    std::int64_t stop = kNoLimit;      // the frames to read: the limit, or the track's end
    std::int64_t presents = kNoLimit;  // the frames the track presents
    CMTime start = kCMTimeInvalid;
    bool ended = false;
    @autoreleasepool {
        if (![track.reader startReading]) {
            problem = "AVAssetReader cannot start: " + describe(track.reader.error);
            return decoded;
        }
        while (problem.empty() && decoded.frames < stop && !ended) {
            @autoreleasepool {
                CMSampleBufferRef sample = [track.output copyNextSampleBuffer];
                if (sample == nullptr) {
                    ended = true;
                    continue;
                }
                const CMItemCount count = CMSampleBufferGetNumSamples(sample);
                // A marker buffer holds no samples.
                if (count > 0) {
                    const AudioStreamBasicDescription* format =
                        CMAudioFormatDescriptionGetStreamBasicDescription(
                            CMSampleBufferGetFormatDescription(sample));
                    problem = format_problem(format, track.channels, rate);
                    if (problem.empty() && rate == 0) {
                        rate = format->mSampleRate;
                        if (!(rate >= 1 && rate <= std::numeric_limits<int>::max() &&
                              std::floor(rate) == rate)) {
                            problem = std::format(
                                "its sample rate, {} Hz, is not a positive whole number of Hz",
                                rate);
                        } else {
                            decoded.sample_rate = static_cast<int>(rate);
                            start = CMSampleBufferGetPresentationTimeStamp(sample);
                            presents = presented(start, track.end, decoded.sample_rate);
                            stop = std::min(max_frames, presents);
                            const double cap = std::ceil(max_seconds * rate);
                            if (cap < static_cast<double>(stop)) {
                                stop = static_cast<std::int64_t>(cap);
                            }
                        }
                    }
                    CMBlockBufferRef block = CMSampleBufferGetDataBuffer(sample);
                    const auto frame_bytes =
                        sizeof(float) * static_cast<std::size_t>(track.channels);
                    if (problem.empty() &&
                        (block == nullptr || CMBlockBufferGetDataLength(block) <
                                                 static_cast<std::size_t>(count) * frame_bytes)) {
                        problem = "AVAssetReader returned a buffer without its samples";
                    }
                    const std::int64_t take = std::min<std::int64_t>(count, stop - decoded.frames);
                    if (problem.empty() && !destination.empty() && take > 0) {
                        const std::span<float> place =
                            destination.subspan(static_cast<std::size_t>(decoded.frames) *
                                                    static_cast<std::size_t>(track.channels),
                                                static_cast<std::size_t>(take) *
                                                    static_cast<std::size_t>(track.channels));
                        const OSStatus copied =
                            CMBlockBufferCopyDataBytes(block, 0, place.size_bytes(), place.data());
                        if (copied != kCMBlockBufferNoErr) {
                            problem = "CMBlockBufferCopyDataBytes failed (" +
                                      std::to_string(copied) + ")";
                        }
                    }
                    if (problem.empty()) {
                        decoded.frames += std::max<std::int64_t>(take, 0);
                    }
                }
                CFRelease(sample);
            }
        }
        if (problem.empty() && ended && track.reader.status != AVAssetReaderStatusCompleted) {
            problem = "reading its samples failed after " + std::to_string(decoded.frames) +
                      " frames: " + describe(track.reader.error);
        }
        if (problem.empty() && decoded.frames == 0) {
            problem = "its audio track holds no samples";
        }
        // Ended where the samples end, before the track's end by more than a packet, or than a
        // tick of the time its end counts in, which an edit's end may be rounded up to.
        if (problem.empty() && ended && presents != kNoLimit) {
            const double packet =
                std::ceil(static_cast<double>(track.packet_frames) * rate / track.stored_rate);
            const double tick = std::ceil(rate / track.end.timescale);
            const double slack = std::max(
                {1.0, std::isfinite(packet) ? packet : 1.0, std::isfinite(tick) ? tick : 1.0});
            if (static_cast<double>(decoded.frames) + slack < static_cast<double>(presents)) {
                problem = std::format(
                    "its audio samples end at {:.3f} s, before its audio track's end at {:.3f} s: "
                    "the file is cut short",
                    CMTimeGetSeconds(start) + static_cast<double>(decoded.frames) / rate,
                    CMTimeGetSeconds(track.end));
            }
        }
        if (track.reader.status == AVAssetReaderStatusReading) {
            [track.reader cancelReading];
        }
    }
    return decoded;
}

}  // namespace

AudioInfo probe_audio(const std::filesystem::path& path, double max_seconds) {
    if (!(max_seconds > 0)) {
        throw Error(std::format("the audio {}: a probe of {} s counts no frames", path.string(),
                                max_seconds));
    }
    Track track = open_track(path);
    std::string problem;
    const Decoded decoded = decode(track, max_seconds, kNoLimit, {}, problem);
    if (!problem.empty()) {
        throw Error("the audio " + path.string() + ": " + problem);
    }
    return {.frames = decoded.frames,
            .sample_rate = decoded.sample_rate,
            .channels = track.channels,
            .stored_channels = track.stored_channels};
}

void read_audio(const std::filesystem::path& path, std::int64_t frames,
                std::span<float> destination) {
    if (frames <= 0) {
        throw Error("the audio " + path.string() + ": " + std::to_string(frames) +
                    " frames is no audio to read");
    }
    Track track = open_track(path);
    const auto channels = static_cast<std::size_t>(track.channels);
    if (destination.size() % channels != 0 ||
        destination.size() / channels != static_cast<std::size_t>(frames)) {
        throw Error("the audio " + path.string() + ": " + std::to_string(frames) + " frames of " +
                    std::to_string(channels) + " channels take " +
                    std::to_string(static_cast<std::size_t>(frames) * channels) + " floats, not " +
                    std::to_string(destination.size()));
    }
    std::string problem;
    const Decoded decoded =
        decode(track, std::numeric_limits<double>::infinity(), frames, destination, problem);
    if (problem.empty() && decoded.frames < frames) {
        problem = "it holds " + std::to_string(decoded.frames) + " frames, fewer than the " +
                  std::to_string(frames) + " asked for";
    }
    if (!problem.empty()) {
        throw Error("the audio " + path.string() + ": " + problem);
    }
}

}  // namespace kinomtl::media
