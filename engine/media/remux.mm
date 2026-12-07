#include "engine/media/remux.hpp"

#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>

#include <dispatch/dispatch.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <string>

#include "engine/media/audio_samples.hpp"
#include "engine/media/audio_track.hpp"
#include "engine/media/stored_video.hpp"
#include "engine/runtime/core_foundation.hpp"
#include "engine/runtime/foundation.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/staged_file.hpp"

#if !__has_feature(objc_arc)
#error "Objective-C++ files must be compiled with ARC"
#endif

namespace kinomtl::media {

namespace {

using runtime::describe;

constexpr auto kTakeLimit = std::chrono::seconds(30);  // no sample taken for this long fails

// A codec's four characters, such as 'hvc1', or its number when they are not printable.
std::string codec_name(FourCharCode code) {
    std::string name;
    for (int shift = 24; shift >= 0; shift -= 8) {
        const char c = static_cast<char>((code >> shift) & 0xff);
        if (c < ' ' || c > '~') {
            return std::to_string(code);
        }
        name += c;
    }
    return "'" + name + "'";
}

// Waits until `input` takes another sample: empty, or why it will not.
std::string wait_for_input(AVAssetWriter* writer, AVAssetWriterInput* input) {
    const auto start = std::chrono::steady_clock::now();
    while (!input.readyForMoreMediaData) {
        const AVAssetWriterStatus status = writer.status;
        if (status == AVAssetWriterStatusFailed || status == AVAssetWriterStatusCancelled) {
            return "the writer stopped: " + describe(writer.error);
        }
        if (std::chrono::steady_clock::now() - start > kTakeLimit) {
            return "the writer took no video sample for 30 s";
        }
        usleep(1000);
    }
    return {};
}

std::string append_video_sample(AVAssetWriter* writer, AVAssetWriterInput* input,
                                CMSampleBufferRef sample, std::int64_t frames) {
    if (std::string problem = wait_for_input(writer, input); !problem.empty()) {
        return problem;
    }
    if (![input appendSampleBuffer:sample]) {
        return "the writer refused a video sample after " + std::to_string(frames) +
               " frames: " + describe(writer.error);
    }
    return {};
}

// Check that the stored presentation span reaches the declared end after mapping it through the
// source edits. The generator also reads every packet, including packets hidden by those edits.
std::string video_shortfall(AVAssetTrack* track, CMTime earliest, CMTime latest) {
    ShownFrames shown(track);
    const CMTimeRange media = CMTimeRangeFromTimeToTime(earliest, latest);
    for (AVAssetTrackSegment* segment in track.segments) {
        if (segment.empty) {
            continue;
        }
        const CMTimeMapping edit = segment.timeMapping;
        const CMTimeRange covered = CMTimeRangeGetIntersection(media, edit.source);
        if (CMTIME_IS_NUMERIC(covered.duration) && covered.duration.value > 0) {
            const CMTime start =
                CMTimeMapTimeFromRangeToRange(covered.start, edit.source, edit.target);
            const CMTime end =
                CMTimeMapTimeFromRangeToRange(CMTimeRangeGetEnd(covered), edit.source, edit.target);
            shown.add(start, CMTimeSubtract(end, start), 1);
        }
    }
    return shown.shortfall();
}

std::string copy_media_samples(const StoredVideo& video, AVSampleCursor* cursor,
                               AVAssetWriter* writer, AVAssetWriterInput* input,
                               const std::string& source_label) {
    AVSampleBufferGenerator* generator =
        [[AVSampleBufferGenerator alloc] initWithAsset:video.reader.asset timebase:nullptr];
    CMTime earliest = kCMTimePositiveInfinity;
    CMTime latest = kCMTimeNegativeInfinity;
    std::int64_t frames = 0;
    do {
        @autoreleasepool {
            NSError* error = nil;
            AVSampleBufferRequest* request =
                [[AVSampleBufferRequest alloc] initWithStartCursor:cursor];
            const runtime::Released<CMSampleBufferRef> sample(
                [generator createSampleBufferForRequest:request error:&error]);
            if (!sample || !CMSampleBufferDataIsReady(sample.get()) ||
                CMSampleBufferGetDataBuffer(sample.get()) == nullptr) {
                return source_label + "reading its samples failed after " + std::to_string(frames) +
                       " frames: " + describe(error);
            }
            const CMTime start = CMSampleBufferGetPresentationTimeStamp(sample.get());
            if (CMTIME_IS_NUMERIC(start)) {
                const CMTime duration = CMSampleBufferGetDuration(sample.get());
                const CMTime end = CMTIME_IS_NUMERIC(duration) ? CMTimeAdd(start, duration) : start;
                earliest = CMTimeMinimum(earliest, start);
                latest = CMTimeMaximum(latest, end);
            }
            if (std::string problem = append_video_sample(writer, input, sample.get(), frames);
                !problem.empty()) {
                return problem;
            }
            frames += CMSampleBufferGetNumSamples(sample.get());
        }
    } while ([cursor stepInDecodeOrderByCount:1] == 1);
    if (!CMTIME_IS_NUMERIC(earliest)) {
        return source_label + "its video track shows no frames";
    }
    if (std::string problem = video_shortfall(video.track, earliest, latest); !problem.empty()) {
        return source_label + problem;
    }
    return {};
}

// Some sources only support AVAssetReader. Preserve its existing compressed passthrough when
// it starts at the stored origin and the writer reproduces the source's edit list.
std::string copy_reader_samples(const StoredVideo& video, AVAssetWriter* writer,
                                AVAssetWriterInput* input, const std::string& source_label) {
    if (![video.reader startReading]) {
        return source_label + "AVAssetReader cannot start: " + describe(video.reader.error);
    }
    ShownFrames shown(video.track);
    bool first = true;
    while (true) {
        @autoreleasepool {
            const runtime::Released<CMSampleBufferRef> sample([video.output copyNextSampleBuffer]);
            if (!sample) {
                break;
            }
            if (first && CMSampleBufferGetNumSamples(sample.get()) > 0) {
                first = false;
                const CMTime dts = CMSampleBufferGetDecodeTimeStamp(sample.get());
                if (CMTIME_IS_NUMERIC(dts) && CMTimeCompare(dts, kCMTimeZero) > 0) {
                    return source_label + "AVAssetReader omitted the start of its video media";
                }
            }
            if (std::string problem =
                    append_video_sample(writer, input, sample.get(), shown.frames());
                !problem.empty()) {
                return problem;
            }
            shown.add(sample.get());
        }
    }
    if (video.reader.status != AVAssetReaderStatusCompleted) {
        return source_label + "reading its samples failed after " + std::to_string(shown.frames()) +
               " frames: " + describe(video.reader.error);
    }
    if (std::string problem = shown.shortfall(); !problem.empty()) {
        return source_label + problem;
    }
    return {};
}

// The media timestamps count in the track clock. The movie clock must also represent the
// original edit boundaries even if the input's movie and track use different timescales.
CMTimeScale movie_timescale(AVAssetTrack* track) {
    const CMTimeScale media = track.naturalTimeScale;
    AVAssetTrackSegment* first = track.segments.firstObject;
    if (first == nil) {
        return media;
    }
    const CMTimeScale timeline = first.timeMapping.target.duration.timescale;
    if (timeline <= 0) {
        return media;
    }
    const auto both = std::lcm<std::int64_t>(media, timeline);
    return both <= std::numeric_limits<CMTimeScale>::max() ? static_cast<CMTimeScale>(both)
                                                           : timeline;
}

bool same_edits(NSArray<AVAssetTrackSegment*>* source, NSArray<AVAssetTrackSegment*>* output) {
    if (source.count != output.count) {
        return false;
    }
    for (NSUInteger i = 0; i < source.count; ++i) {
        AVAssetTrackSegment* a = source[i];
        AVAssetTrackSegment* b = output[i];
        if (a.empty != b.empty || !CMTimeRangeEqual(a.timeMapping.target, b.timeMapping.target) ||
            (!a.empty && !CMTimeRangeEqual(a.timeMapping.source, b.timeMapping.source))) {
            return false;
        }
    }
    return true;
}

AVMutableMovieTrack* movie_video_track(AVMutableMovie* movie) {
    for (AVMutableMovieTrack* track in movie.tracks) {
        if ([track.mediaType isEqualToString:AVMediaTypeVideo]) {
            return track;
        }
    }
    return nil;
}

// AVAssetWriter makes its own edit for the packet stream. Change only the staged video's
// timeline, leaving the written packet data and the ALAC track's timing in place.
std::string restore_edits(NSURL* url, NSArray<AVAssetTrackSegment*>* edits, bool copied_media) {
    NSError* error = nil;
    AVMutableMovie* movie = [AVMutableMovie movieWithURL:url options:nil error:&error];
    if (movie == nil) {
        return "AVFoundation could not open the staged MP4: " + describe(error);
    }
    AVMutableMovieTrack* video = movie_video_track(movie);
    if (video == nil) {
        return "the staged MP4 has no video track";
    }
    if (same_edits(edits, video.segments)) {
        return {};
    }
    if (!copied_media) {
        return "AVAssetWriter changed the source video's edits and its stored packets are "
               "unavailable";
    }
    [video removeTimeRange:CMTimeRangeMake(kCMTimeZero, CMTimeRangeGetEnd(video.timeRange))];
    for (AVAssetTrackSegment* segment in edits) {
        const CMTimeMapping edit = segment.timeMapping;
        // Inserting a media edit after the current end creates its preceding empty interval.
        if (!segment.empty && ![video insertMediaTimeRange:edit.source intoTimeRange:edit.target]) {
            return "AVFoundation could not restore a source video edit";
        }
    }
    if (![movie writeMovieHeaderToURL:url
                             fileType:AVFileTypeMPEG4
                              options:AVMovieWritingAddMovieHeaderToDestination
                                error:&error]) {
        return "AVFoundation could not write the source video's edits: " + describe(error);
    }
    AVMutableMovie* written = [AVMutableMovie movieWithURL:url options:nil error:&error];
    if (written == nil) {
        return "AVFoundation could not reopen the staged MP4: " + describe(error);
    }
    if (!same_edits(edits, movie_video_track(written).segments)) {
        return "AVFoundation could not reproduce the source video's edit list";
    }
    return {};
}

}  // namespace

void remux_with_audio(const std::filesystem::path& source, const std::filesystem::path& path,
                      Leftovers* leftovers, const AudioSamples& audio) {
    if (!holds_samples(audio)) {
        throw Error(path.string() + ": the audio track has no samples");
    }
    const StoredVideo video = open_stored_video(source);
    // AVMutableMovie uses the staged filename extension when writing an edited MP4 header.
    StagedFile staged(path, leftovers, StagedFile::Kind::file, ".mp4");
    // AVAssetWriter will not start over an existing file, so the empty partial that took the name
    // goes first; AVAssetWriter makes it again.
    std::filesystem::remove(staged.temporary());
    std::string problem;
    std::shared_ptr<AudioPump> pump;
    @autoreleasepool {
        AVAssetTrack* track = video.track;
        AVSampleCursor* cursor = [track makeSampleCursorAtFirstSampleInDecodeOrder];
        const auto format = (__bridge CMFormatDescriptionRef)track.formatDescriptions.firstObject;
        NSError* error = nil;
        NSURL* url = [NSURL fileURLWithPath:@(staged.temporary().c_str())];
        AVAssetWriter* writer = [[AVAssetWriter alloc] initWithURL:url
                                                          fileType:AVFileTypeMPEG4
                                                             error:&error];
        AVAssetWriterInput* input = nil;
        if (writer == nil) {
            problem = "AVAssetWriter refused it: " + describe(error);
        } else if (format == nullptr) {
            problem = "the video " + source.string() + " has no format description";
        } else {
            writer.movieTimeScale = movie_timescale(track);
            // No output settings: each sample is written as it is read.
            input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                                       outputSettings:nil
                                                     sourceFormatHint:format];
            input.expectsMediaDataInRealTime = NO;
            input.mediaTimeScale = track.naturalTimeScale;
            input.transform = track.preferredTransform;
            input.naturalSize = track.naturalSize;
            if (![writer canAddInput:input]) {
                problem = "AVAssetWriter cannot take its video, " +
                          codec_name(CMFormatDescriptionGetMediaSubType(format)) + ", in an MP4";
            } else {
                [writer addInput:input];
                pump = add_audio_track(writer, audio, problem);
            }
        }
        if (problem.empty()) {
            if (![writer startWriting]) {
                problem = "AVAssetWriter did not start: " + describe(writer.error);
            } else {
                // Audio starts at movie time zero and ends no later than the source video.
                [writer startSessionAtSourceTime:kCMTimeZero];
                start_audio_track(pump);
            }
        }
        if (problem.empty()) {
            const std::string source_label = "the video " + source.string() + ": ";
            // A sample cursor sees physical packets that AVAssetReader skips for the edits.
            // Without those packets the writer can rebase the first surviving DTS to zero.
            problem = cursor != nil ? copy_media_samples(video, cursor, writer, input, source_label)
                                    : copy_reader_samples(video, writer, input, source_label);
        }
        if (problem.empty()) {
            [input markAsFinished];
            problem = finish_audio_track(*pump, writer);
        }
        if (problem.empty()) {
            [writer endSessionAtSourceTime:CMTimeRangeGetEnd(track.timeRange)];
            dispatch_semaphore_t done = dispatch_semaphore_create(0);
            [writer finishWritingWithCompletionHandler:^{
              dispatch_semaphore_signal(done);
            }];
            if (dispatch_semaphore_wait(
                    done, dispatch_time(DISPATCH_TIME_NOW, kFinishLimitSeconds * NSEC_PER_SEC)) !=
                0) {
                problem =
                    "the file did not finish within " + std::to_string(kFinishLimitSeconds) + " s";
            } else if (writer.status != AVAssetWriterStatusCompleted) {
                problem = "the file did not finish: " + describe(writer.error);
            } else {
                problem = restore_edits(url, track.segments, cursor != nil);
            }
        }
        if (!problem.empty()) {
            // The pump stops first: AVAssetWriter may not cancel while an input appends.
            drain_audio_track(pump);
            if (video.reader.status == AVAssetReaderStatusReading) {
                [video.reader cancelReading];
            }
            if (writer.status == AVAssetWriterStatusWriting) {
                [writer cancelWriting];
            }
        }
    }
    // A pull still waiting on the queue returns at once; the pump goes once it has.
    drain_audio_track(pump);
    if (!problem.empty()) {
        throw Error(path.string() + ": " + problem);
    }
    staged.publish();
}

}  // namespace kinomtl::media
