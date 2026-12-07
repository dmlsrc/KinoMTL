// The Apple Lossless track the writers give an AVAssetWriter: interleaved F32 PCM encoded as ALAC
// with a 24-bit hint, pulled on a queue of its own as the encoder drains, in sample buffers that
// wrap the samples' memory (a custom block source holds their owner, no copy). The MP4's audio
// track and a text-to-audio run's M4A are the same track. Objective-C++ only.
#pragma once

#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#include <dispatch/dispatch.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

#include "engine/media/audio_samples.hpp"

namespace kinomtl::media {

// How long a writer waits for its audio, and then its file, to finish.
inline constexpr std::int64_t kFinishLimitSeconds = 120;

// Whether `audio` holds its `frames` frames of `channels` samples, at a positive rate, with their
// owner: what a track can take.
bool holds_samples(const AudioSamples& audio) noexcept;

// The track's pump: on the writer's request it appends sample buffers of at most a quarter second
// each until the samples run out, then marks the input finished. It runs on a queue of its own,
// beside whatever else the writer takes.
struct AudioPump {
    AudioSamples samples;
    AVAssetWriterInput* input = nil;
    CMAudioFormatDescriptionRef format = nullptr;
    dispatch_queue_t queue = nullptr;
    dispatch_semaphore_t done = nullptr;  // signaled once, when finished or failed
    std::int64_t position = 0;            // touched on the queue only
    bool finished = false;                // on the queue only
    std::mutex mutex;
    std::string error;  // under mutex

    AudioPump() = default;
    AudioPump(const AudioPump&) = delete;
    AudioPump& operator=(const AudioPump&) = delete;
    ~AudioPump();

    // A sample buffer over frames [start, end), or a reason it cannot be made.
    CMSampleBufferRef make(std::int64_t start, std::int64_t end, std::string& reason) const;
    // Ends the pump, with `reason` when it failed.
    void stop(const std::string& reason);
    // The block the writer calls whenever the input wants more.
    void pull();
};

// Adds `audio`, which must hold its samples (holds_samples), to `writer` as an Apple Lossless input
// before it starts writing: the pump, or none with `problem` saying why.
std::shared_ptr<AudioPump> add_audio_track(AVAssetWriter* writer, const AudioSamples& audio,
                                           std::string& problem);
// Starts `pump` pulling on its queue, once its writer has started writing.
void start_audio_track(const std::shared_ptr<AudioPump>& pump);
// Waits, at most kFinishLimitSeconds, for `pump` to append every sample: what went wrong, the
// writer's error with it, or nothing.
std::string finish_audio_track(AudioPump& pump, AVAssetWriter* writer);
// Waits out a pull in progress; any later pull returns at once. For a writer that will not finish
// the track, before it cancels writing, which AVAssetWriter does not allow while an input appends,
// and before it goes.
void drain_audio_track(const std::shared_ptr<AudioPump>& pump);

}  // namespace kinomtl::media
