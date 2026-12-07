#include "engine/media/m4a_writer.hpp"

#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>

#include <dispatch/dispatch.h>

#include <filesystem>
#include <memory>
#include <string>

#include "engine/media/audio_track.hpp"
#include "engine/runtime/foundation.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/staged_file.hpp"

namespace kinomtl::media {

namespace {

using runtime::describe;

}  // namespace

void write_m4a(const std::filesystem::path& path, Leftovers* leftovers, const AudioSamples& audio) {
    if (!holds_samples(audio)) {
        throw Error(path.string() + ": no audio to write");
    }
    StagedFile staged(path, leftovers);
    // AVAssetWriter will not start over an existing file, so the empty partial that took the name
    // goes first; AVAssetWriter makes it again.
    std::filesystem::remove(staged.temporary());
    std::string problem;
    std::shared_ptr<AudioPump> pump;
    @autoreleasepool {
        NSError* error = nil;
        NSURL* url = [NSURL fileURLWithPath:@(staged.temporary().c_str())];
        AVAssetWriter* writer = [[AVAssetWriter alloc] initWithURL:url
                                                          fileType:AVFileTypeAppleM4A
                                                             error:&error];
        if (writer == nil) {
            problem = "AVAssetWriter refused it: " + describe(error);
        } else {
            // The movie counts in the samples' own rate, so the file lasts exactly as long as they
            // do.
            writer.movieTimeScale = audio.sample_rate;
            pump = add_audio_track(writer, audio, problem);
            if (problem.empty() && ![writer startWriting]) {
                problem = "AVAssetWriter did not start: " + describe(writer.error);
            }
            if (problem.empty()) {
                [writer startSessionAtSourceTime:CMTimeMake(0, audio.sample_rate)];
                start_audio_track(pump);
                problem = finish_audio_track(*pump, writer);
            }
            if (problem.empty()) {
                [writer endSessionAtSourceTime:CMTimeMake(audio.frames, audio.sample_rate)];
                dispatch_semaphore_t done = dispatch_semaphore_create(0);
                [writer finishWritingWithCompletionHandler:^{
                  dispatch_semaphore_signal(done);
                }];
                if (dispatch_semaphore_wait(
                        done, dispatch_time(DISPATCH_TIME_NOW,
                                            kFinishLimitSeconds * NSEC_PER_SEC)) != 0) {
                    problem = "the file did not finish within " +
                              std::to_string(kFinishLimitSeconds) + " s";
                } else if (writer.status != AVAssetWriterStatusCompleted) {
                    problem = "the file did not finish: " + describe(writer.error);
                }
            }
            if (!problem.empty()) {
                // The pump stops first: AVAssetWriter may not cancel while an input appends.
                drain_audio_track(pump);
                if (writer.status == AVAssetWriterStatusWriting) {
                    [writer cancelWriting];
                }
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
