// Video files for the probe and remux tests and what AVFoundation reads back from them: clips of
// flat frames that VideoWriter encodes on the GPU, clips written straight through AVAssetWriter
// at chosen frame times, session, codec and transform, a file cut short, a video track's samples
// as they are stored, the frames VideoReader returns, stereo sines, and an audio track decoded to
// F32. Objective-C++ only.
#pragma once

#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

#include "engine/media/audio_samples.hpp"
#include "engine/media/video_reader.hpp"
#include "engine/media/video_writer.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/frame_rate.hpp"
#include "tests/support/pixel_buffer.hpp"

namespace kinomtl::test {

// The file's asset.
inline AVURLAsset* open_asset(const std::filesystem::path& path) {
    return [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:@(path.c_str())] options:nil];
}

// The asset's tracks of `type`, or nil.
inline NSArray<AVAssetTrack*>* load_tracks(AVURLAsset* asset, AVMediaType type) {
    __block NSArray<AVAssetTrack*>* found = nil;
    dispatch_semaphore_t loaded = dispatch_semaphore_create(0);
    [asset loadTracksWithMediaType:type
                 completionHandler:^(NSArray<AVAssetTrack*>* tracks, NSError*) {
                   found = tracks;
                   dispatch_semaphore_signal(loaded);
                 }];
    dispatch_semaphore_wait(loaded, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC));
    return found;
}

// The names in `directory`, sorted.
inline std::vector<std::filesystem::path> entries(const std::filesystem::path& directory) {
    std::vector<std::filesystem::path> found;
    for (const std::filesystem::directory_entry& entry :
         std::filesystem::directory_iterator(directory)) {
        found.push_back(entry.path().filename());
    }
    std::sort(found.begin(), found.end());
    return found;
}

// `frames` frames of `width` x `height` through VideoWriter at `rate`, with `audio` as its sound
// track if given: four vertical bands whose levels move with the frame.
inline void write_video(runtime::Gpu& gpu, const std::filesystem::path& path, int frames, int width,
                        int height, FrameRate rate, const media::AudioSamples* audio = nullptr) {
    const auto count = static_cast<std::size_t>(frames) * static_cast<std::size_t>(width) *
                       static_cast<std::size_t>(height) * 3;
    runtime::Buffer buffer = gpu.new_buffer(count * sizeof(_Float16), runtime::Storage::shared,
                                            runtime::Residency::activations, "fixture frames");
    std::size_t index = 0;
    for (int frame = 0; frame < frames; ++frame) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                for (int channel = 0; channel < 3; ++channel) {
                    const int band = x * 4 / width;
                    const float level = std::sin(0.3f * static_cast<float>(frame) +
                                                 static_cast<float>(band + channel));
                    buffer.bytes().store<_Float16>(index++, static_cast<_Float16>(0.8f * level));
                }
            }
        }
    }
    media::VideoWriter writer(gpu, path, nullptr, width, height, rate, audio);
    writer.append(runtime::view(buffer, runtime::DType::f16, {frames, height, width, 3}));
    writer.finish();
}

// A clip written straight through AVAssetWriter: a flat gray frame, a shade lighter each time, at
// each of `ticks`, in `timescale`ths of a second, the session from `start` to `end`.
struct Clip {
    std::int32_t timescale = 24000;
    std::vector<std::int64_t> ticks;
    std::int64_t start = 0;
    std::int64_t end = 0;
    int width = 64;
    int height = 32;
    CGAffineTransform transform = CGAffineTransformIdentity;
    AVVideoCodecType codec = AVVideoCodecTypeHEVC;
    AVFileType type = AVFileTypeMPEG4;
    NSDictionary<NSString*, id>* compression = nil;
    bool index_first = false;  // the movie's index before its media data, as for streaming
};

// Frames every `step` ticks from 0, `count` of them, and the session over all of them.
inline Clip even_clip(std::int32_t timescale, std::int64_t step, int count) {
    Clip clip;
    clip.timescale = timescale;
    for (int i = 0; i < count; ++i) {
        clip.ticks.push_back(step * i);
    }
    clip.end = step * count;
    return clip;
}

// Writes `clip` to `path`, its track tagged BT.709. Empty, or what failed.
inline std::string write_clip(const std::filesystem::path& path, const Clip& clip) {
    std::string problem;
    @autoreleasepool {
        NSError* error = nil;
        AVAssetWriter* writer =
            [[AVAssetWriter alloc] initWithURL:[NSURL fileURLWithPath:@(path.c_str())]
                                      fileType:clip.type
                                         error:&error];
        NSMutableDictionary<NSString*, id>* settings = [@{
            AVVideoCodecKey : clip.codec,
            AVVideoWidthKey : @(clip.width),
            AVVideoHeightKey : @(clip.height),
            AVVideoColorPropertiesKey : @{
                AVVideoColorPrimariesKey : AVVideoColorPrimaries_ITU_R_709_2,
                AVVideoTransferFunctionKey : AVVideoTransferFunction_ITU_R_709_2,
                AVVideoYCbCrMatrixKey : AVVideoYCbCrMatrix_ITU_R_709_2,
            },
        } mutableCopy];
        if (clip.compression != nil) {
            settings[AVVideoCompressionPropertiesKey] = clip.compression;
        }
        AVAssetWriterInput* input =
            [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                               outputSettings:settings];
        input.transform = clip.transform;
        input.expectsMediaDataInRealTime = NO;
        input.mediaTimeScale = clip.timescale;
        AVAssetWriterInputPixelBufferAdaptor* adaptor = [AVAssetWriterInputPixelBufferAdaptor
            assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input
                                       sourcePixelBufferAttributes:nil];
        if (writer == nil || ![writer canAddInput:input]) {
            return "AVAssetWriter cannot write the clip";
        }
        writer.movieTimeScale = clip.timescale;
        writer.shouldOptimizeForNetworkUse = clip.index_first;
        [writer addInput:input];
        [writer startWriting];
        [writer startSessionAtSourceTime:CMTimeMake(clip.start, clip.timescale)];
        for (std::size_t i = 0; i < clip.ticks.size() && problem.empty(); ++i) {
            const auto gray = static_cast<std::uint8_t>(40 + 7 * (i % 24));
            std::vector<std::uint8_t> bgra;
            for (int pixel = 0; pixel < clip.width * clip.height; ++pixel) {
                bgra.insert(bgra.end(), {gray, gray, gray, 255});
            }
            const auto pixels = bgra_pixel_buffer(clip.width, clip.height, bgra);
            for (int wait = 0; !input.readyForMoreMediaData && wait < 10000; ++wait) {
                usleep(1000);
            }
            if (![adaptor appendPixelBuffer:pixels.get()
                       withPresentationTime:CMTimeMake(clip.ticks[i], clip.timescale)]) {
                problem = "frame " + std::to_string(i) + " was not taken";
            }
        }
        [input markAsFinished];
        [writer endSessionAtSourceTime:CMTimeMake(clip.end, clip.timescale)];
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        [writer finishWritingWithCompletionHandler:^{
          dispatch_semaphore_signal(done);
        }];
        if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 30 * NSEC_PER_SEC)) !=
                0 ||
            writer.status != AVAssetWriterStatusCompleted) {
            problem = "the clip did not finish";
        }
    }
    return problem;
}

// Cuts the file at `path` short a third of the way into its media data, as an interrupted copy
// leaves a file whose index comes first. False, leaving it whole, when its index does not come
// before its media data. A box's header is its 32-bit size and type, the size 1 when a 64-bit
// size follows, as AVAssetWriter gives its media data.
inline bool cut_short(const std::filesystem::path& path) {
    const std::uintmax_t size = std::filesystem::file_size(path);
    std::ifstream file(path, std::ios::binary);
    const auto number = [&](int bytes) {
        std::uintmax_t value = 0;
        for (int i = 0; i < bytes; ++i) {
            value = (value << 8) | static_cast<unsigned char>(file.get());
        }
        return value;
    };
    bool index = false;
    for (std::uintmax_t offset = 0; offset + 16 <= size;) {
        file.seekg(static_cast<std::streamoff>(offset));
        std::uintmax_t box = number(4);
        std::string type;
        for (int i = 0; i < 4; ++i) {
            type += static_cast<char>(file.get());
        }
        std::uintmax_t header = 8;
        if (box == 1) {
            box = number(8);
            header = 16;
        }
        if (!file || box < header) {
            return false;
        }
        if (type == "mdat") {
            file.close();
            if (!index) {
                return false;
            }
            std::filesystem::resize_file(path, offset + header + (box - header) / 3);
            return true;
        }
        index = index || type == "moov";
        offset += box;
    }
    return false;
}

// A sample of a video track as it is stored, read with no output settings: its bytes, its media
// times, its presentation after the track's edits, and whether that presentation lasts into the
// track's time range, so that the track shows it.
struct StoredSample {
    std::vector<std::uint8_t> bytes;
    CMTime presentation = kCMTimeInvalid;
    CMTime decode = kCMTimeInvalid;
    CMTime duration = kCMTimeInvalid;
    CMTime output = kCMTimeInvalid;
    CMTime output_duration = kCMTimeInvalid;
    bool shown = false;
};

// The first video track's samples, in decode order, marker buffers left out.
inline std::vector<StoredSample> stored_samples(const std::filesystem::path& path) {
    std::vector<StoredSample> samples;
    @autoreleasepool {
        AVURLAsset* asset = open_asset(path);
        AVAssetTrack* track = load_tracks(asset, AVMediaTypeVideo).firstObject;
        NSError* error = nil;
        AVAssetReader* reader = [[AVAssetReader alloc] initWithAsset:asset error:&error];
        if (track == nil || reader == nil) {
            return samples;
        }
        AVAssetReaderTrackOutput* output =
            [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track outputSettings:nil];
        [reader addOutput:output];
        [reader startReading];
        while (CMSampleBufferRef sample = [output copyNextSampleBuffer]) {
            if (CMSampleBufferGetNumSamples(sample) > 0) {
                StoredSample stored;
                CMBlockBufferRef block = CMSampleBufferGetDataBuffer(sample);
                stored.bytes.resize(block != nullptr ? CMBlockBufferGetDataLength(block) : 0);
                if (!stored.bytes.empty()) {
                    CMBlockBufferCopyDataBytes(block, 0, stored.bytes.size(), stored.bytes.data());
                }
                stored.presentation = CMSampleBufferGetPresentationTimeStamp(sample);
                stored.decode = CMSampleBufferGetDecodeTimeStamp(sample);
                stored.duration = CMSampleBufferGetDuration(sample);
                stored.output = CMSampleBufferGetOutputPresentationTimeStamp(sample);
                stored.output_duration = CMSampleBufferGetOutputDuration(sample);
                const CMTimeRange presented =
                    CMTimeRangeMake(stored.output, stored.output_duration);
                stored.shown =
                    CMTimeCompare(CMTimeRangeGetIntersection(presented, track.timeRange).duration,
                                  kCMTimeZero) > 0;
                samples.push_back(std::move(stored));
            }
            CFRelease(sample);
        }
    }
    return samples;
}

// The frames VideoReader returns for `path`, and the size of the first.
struct ReadFrames {
    std::int64_t count = 0;
    std::int64_t width = 0;
    std::int64_t height = 0;
};

inline ReadFrames read_frames(runtime::Gpu& gpu, const std::filesystem::path& path) {
    ReadFrames read;
    media::VideoReader reader(gpu, path);
    for (runtime::Texture frame = reader.next(); frame.valid(); frame = reader.next()) {
        if (read.width == 0) {
            read.width = static_cast<std::int64_t>(frame.width());
            read.height = static_cast<std::int64_t>(frame.height());
        }
    }
    read.count = reader.frames();
    return read;
}

// `frames` frames of 48 kHz stereo: a sine of `left_hz` at `left` on the left and of `right_hz`
// at `right` on the right, in memory the samples own.
inline media::AudioSamples stereo_sines(std::int64_t frames, double left_hz, double left,
                                        double right_hz, double right) {
    constexpr int kRate = 48000;
    auto memory = std::make_shared<std::vector<float>>(static_cast<std::size_t>(frames) * 2);
    for (std::int64_t s = 0; s < frames; ++s) {
        const double t = static_cast<double>(s) / kRate;
        (*memory)[static_cast<std::size_t>(s * 2)] =
            static_cast<float>(left * std::sin(2 * std::numbers::pi * left_hz * t));
        (*memory)[static_cast<std::size_t>(s * 2 + 1)] =
            static_cast<float>(right * std::sin(2 * std::numbers::pi * right_hz * t));
    }
    return media::AudioSamples{memory, *memory, frames, 2, kRate};
}

// An audio track decoded to interleaved F32, with its stored format.
struct DecodedAudio {
    AudioFormatID format = 0;
    AudioFormatFlags flags = 0;
    double sample_rate = 0;
    std::uint32_t channels = 0;
    std::vector<float> samples;
    bool completed = false;
};

inline DecodedAudio decode_audio(AVURLAsset* asset, AVAssetTrack* track) {
    DecodedAudio decoded;
    @autoreleasepool {
        const auto description =
            (__bridge CMAudioFormatDescriptionRef)track.formatDescriptions.firstObject;
        const AudioStreamBasicDescription* stored =
            CMAudioFormatDescriptionGetStreamBasicDescription(description);
        if (stored != nullptr) {
            decoded.format = stored->mFormatID;
            decoded.flags = stored->mFormatFlags;
            decoded.sample_rate = stored->mSampleRate;
            decoded.channels = stored->mChannelsPerFrame;
        }
        NSError* error = nil;
        AVAssetReader* reader = [[AVAssetReader alloc] initWithAsset:asset error:&error];
        AVAssetReaderTrackOutput* output =
            [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track
                                                       outputSettings:@{
                                                           AVFormatIDKey : @(kAudioFormatLinearPCM),
                                                           AVLinearPCMIsFloatKey : @YES,
                                                           AVLinearPCMBitDepthKey : @32,
                                                           AVLinearPCMIsNonInterleaved : @NO,
                                                           AVLinearPCMIsBigEndianKey : @NO,
                                                       }];
        [reader addOutput:output];
        [reader startReading];
        while (CMSampleBufferRef sample = [output copyNextSampleBuffer]) {
            CMBlockBufferRef block = CMSampleBufferGetDataBuffer(sample);
            if (block != nullptr) {
                const std::size_t length = CMBlockBufferGetDataLength(block);
                std::vector<float> values(length / sizeof(float));
                CMBlockBufferCopyDataBytes(block, 0, values.size() * sizeof(float), values.data());
                decoded.samples.insert(decoded.samples.end(), values.begin(), values.end());
            }
            CFRelease(sample);
        }
        decoded.completed = reader.status == AVAssetReaderStatusCompleted;
    }
    return decoded;
}

}  // namespace kinomtl::test
