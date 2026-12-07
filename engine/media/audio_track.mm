#include "engine/media/audio_track.hpp"

#import <AVFoundation/AVFoundation.h>
#import <CoreAudio/CoreAudioTypes.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>

#include <dispatch/dispatch.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

#include "engine/runtime/foundation.hpp"

namespace kinomtl::media {

namespace {

using runtime::describe;

constexpr int kAudioBitDepthHint = 24;  // the ALAC hint

// A sample buffer's block source keeps the samples' owner until Core Media frees the block.
void release_samples(void* owner, void*, size_t) {
    delete static_cast<std::shared_ptr<const void>*>(owner);
}

}  // namespace

bool holds_samples(const AudioSamples& audio) noexcept {
    return !audio.data.empty() && audio.owner != nullptr && audio.frames > 0 &&
           audio.channels > 0 && audio.sample_rate > 0 &&
           static_cast<std::uint64_t>(audio.frames) <=
               audio.data.size() / static_cast<std::size_t>(audio.channels);
}

AudioPump::~AudioPump() {
    if (format != nullptr) {
        CFRelease(format);
    }
}

CMSampleBufferRef AudioPump::make(std::int64_t start, std::int64_t end, std::string& reason) const {
    const std::size_t bytes =
        static_cast<std::size_t>((end - start) * samples.channels) * sizeof(float);
    const auto part = samples.data.subspan(static_cast<std::size_t>(start * samples.channels),
                                           bytes / sizeof(float));
    auto* owner = new std::shared_ptr<const void>(samples.owner);
    const CMBlockBufferCustomBlockSource source{kCMBlockBufferCustomBlockSourceVersion, nullptr,
                                                release_samples, owner};
    CMBlockBufferRef block = nullptr;
    OSStatus status =
        CMBlockBufferCreateWithMemoryBlock(kCFAllocatorDefault, const_cast<float*>(part.data()),
                                           bytes, nullptr, &source, 0, bytes, 0, &block);
    if (status != noErr || block == nullptr) {
        delete owner;
        reason = "CMBlockBufferCreateWithMemoryBlock failed (" + std::to_string(status) + ")";
        return nullptr;
    }
    CMSampleBufferRef sample = nullptr;
    status = CMAudioSampleBufferCreateReadyWithPacketDescriptions(
        kCFAllocatorDefault, block, format, static_cast<CMItemCount>(end - start),
        CMTimeMake(start, samples.sample_rate), nullptr, &sample);
    CFRelease(block);
    if (status != noErr || sample == nullptr) {
        reason = "CMAudioSampleBufferCreateReadyWithPacketDescriptions failed (" +
                 std::to_string(status) + ")";
        return nullptr;
    }
    return sample;
}

void AudioPump::stop(const std::string& reason) {
    if (!reason.empty()) {
        std::lock_guard lock(mutex);
        error = reason;
    }
    finished = true;
    dispatch_semaphore_signal(done);
}

void AudioPump::pull() {
    if (finished) {
        return;
    }
    const std::int64_t chunk = std::max<std::int64_t>(4096, samples.sample_rate / 4);
    while (input.readyForMoreMediaData) {
        if (position >= samples.frames) {
            [input markAsFinished];
            stop("");
            return;
        }
        const std::int64_t end = std::min(position + chunk, samples.frames);
        std::string reason;
        CMSampleBufferRef sample = make(position, end, reason);
        if (sample == nullptr) {
            stop(reason);
            return;
        }
        const bool appended = [input appendSampleBuffer:sample];
        CFRelease(sample);
        if (!appended) {
            stop("the encoder refused audio at frame " + std::to_string(position));
            return;
        }
        position = end;
    }
}

std::shared_ptr<AudioPump> add_audio_track(AVAssetWriter* writer, const AudioSamples& audio,
                                           std::string& problem) {
    auto pump = std::make_shared<AudioPump>();
    pump->samples = audio;
    NSDictionary* settings = @{
        AVFormatIDKey : @(kAudioFormatAppleLossless),
        AVSampleRateKey : @(audio.sample_rate),
        AVNumberOfChannelsKey : @(audio.channels),
        AVEncoderBitDepthHintKey : @(kAudioBitDepthHint),
    };
    pump->input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeAudio
                                                     outputSettings:settings];
    pump->input.expectsMediaDataInRealTime = NO;
    // The samples: interleaved packed float32.
    const auto frame_bytes = static_cast<UInt32>(sizeof(float) * audio.channels);
    const AudioStreamBasicDescription description{
        static_cast<Float64>(audio.sample_rate),
        kAudioFormatLinearPCM,
        kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
        frame_bytes,
        1,
        frame_bytes,
        static_cast<UInt32>(audio.channels),
        32,
        0};
    const OSStatus status = CMAudioFormatDescriptionCreate(
        kCFAllocatorDefault, &description, 0, nullptr, 0, nullptr, nullptr, &pump->format);
    if (status != noErr || pump->format == nullptr) {
        problem = "the audio format cannot be described (" + std::to_string(status) + ")";
        return nullptr;
    }
    if (![writer canAddInput:pump->input]) {
        problem = "AVAssetWriter cannot take Apple Lossless audio of " +
                  std::to_string(audio.channels) + " channels at " +
                  std::to_string(audio.sample_rate) + " Hz";
        return nullptr;
    }
    [writer addInput:pump->input];
    pump->queue = dispatch_queue_create("kinomtl.audio-track", nullptr);
    pump->done = dispatch_semaphore_create(0);
    return pump;
}

void start_audio_track(const std::shared_ptr<AudioPump>& pump) {
    // The block holds the pump, which outlives every call because its writer drains the queue
    // before it goes.
    const std::shared_ptr<AudioPump> held = pump;
    [held->input requestMediaDataWhenReadyOnQueue:held->queue
                                       usingBlock:^{
                                         held->pull();
                                       }];
}

std::string finish_audio_track(AudioPump& pump, AVAssetWriter* writer) {
    if (dispatch_semaphore_wait(
            pump.done, dispatch_time(DISPATCH_TIME_NOW, kFinishLimitSeconds * NSEC_PER_SEC)) != 0) {
        return "the audio track did not finish within " + std::to_string(kFinishLimitSeconds) +
               " s";
    }
    std::lock_guard lock(pump.mutex);
    if (!pump.error.empty()) {
        return pump.error + ": " + describe(writer.error);
    }
    return {};
}

void drain_audio_track(const std::shared_ptr<AudioPump>& pump) {
    if (pump == nullptr || pump->queue == nullptr) {
        return;
    }
    const std::shared_ptr<AudioPump> held = pump;
    dispatch_sync(held->queue, ^{
      held->finished = true;
    });
}

}  // namespace kinomtl::media
