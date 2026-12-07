// A text-to-audio run's M4A: 1.05 s of stereo audio, a 440 Hz sine at 0.5 on the left and 660 Hz
// at -0.25 on the right, gives a file that appears only when finished, an MPEG-4 audio file whose
// brand is M4A, holding one track and no video: Apple Lossless stereo at 48 kHz with the 24-bit
// hint, lasting exactly the samples' 1.05 s in a movie that counts in the sample rate, whose
// samples decode within the 24-bit hint's quantization of what went in, each channel in its place.
// The writer lets go of the samples' memory once finished. It refuses an existing file and leaves
// it alone, and refuses an audio span short of its frames, leaving nothing.
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numbers>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/media/audio_samples.hpp"
#include "engine/media/m4a_writer.hpp"
#include "kinomtl/error.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;

constexpr int kRate = 48000;
constexpr std::int64_t kSamples = 50400;  // 1.05 s

// The asset's tracks of `type`.
NSArray<AVAssetTrack*>* tracks(AVURLAsset* asset, AVMediaType type) {
    __block NSArray<AVAssetTrack*>* found = nil;
    dispatch_semaphore_t loaded = dispatch_semaphore_create(0);
    [asset loadTracksWithMediaType:type
                 completionHandler:^(NSArray<AVAssetTrack*>* result, NSError*) {
                   found = result;
                   dispatch_semaphore_signal(loaded);
                 }];
    dispatch_semaphore_wait(loaded, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC));
    return found;
}

std::vector<fs::path> entries(const fs::path& directory) {
    std::vector<fs::path> found;
    for (const fs::directory_entry& entry : fs::directory_iterator(directory)) {
        found.push_back(entry.path().filename());
    }
    std::sort(found.begin(), found.end());
    return found;
}

void check_m4a(const fs::path& directory) {
    auto memory = std::make_shared<std::vector<float>>(kSamples * 2);
    for (std::int64_t s = 0; s < kSamples; ++s) {
        const double t = static_cast<double>(s) / kRate;
        (*memory)[static_cast<std::size_t>(s * 2)] =
            static_cast<float>(0.5 * std::sin(2 * std::numbers::pi * 440 * t));
        (*memory)[static_cast<std::size_t>(s * 2 + 1)] =
            static_cast<float>(-0.25 * std::sin(2 * std::numbers::pi * 660 * t));
    }
    const std::vector<float> sent = *memory;
    std::weak_ptr<std::vector<float>> watch = memory;
    const fs::path path = directory / "sound.m4a";
    {
        const media::AudioSamples audio{memory, *memory, kSamples, 2, kRate};
        memory.reset();
        media::write_m4a(path, nullptr, audio);
    }
    // AVFoundation lets go of its sample buffers soon after the file finishes.
    for (int wait = 0; wait < 100 && !watch.expired(); ++wait) {
        @autoreleasepool {
            usleep(10000);
        }
    }
    KINOMTL_EXPECT(watch.expired(), "the writer still holds the samples after finishing");
    KINOMTL_EXPECT(entries(directory) == std::vector<fs::path>{"sound.m4a"},
                   "the M4A alone is left, its partial gone");
    {
        std::array<char, 12> header{};
        std::ifstream(path, std::ios::binary).read(header.data(), header.size());
        const std::string_view text(header.data(), header.size());
        KINOMTL_EXPECT(text.substr(4, 4) == "ftyp" && text.substr(8, 4) == "M4A ",
                       "the file is an MPEG-4 file of brand M4A");
    }

    NSURL* url = [NSURL fileURLWithPath:@(path.c_str())];
    AVURLAsset* asset = [AVURLAsset URLAssetWithURL:url options:nil];
    NSArray<AVAssetTrack*>* audio_tracks = tracks(asset, AVMediaTypeAudio);
    NSArray<AVAssetTrack*>* video_tracks = tracks(asset, AVMediaTypeVideo);
    KINOMTL_EXPECT(audio_tracks.count == 1 && video_tracks.count == 0,
                   "the file has one audio track and no video");
    if (audio_tracks.count != 1) {
        return;
    }
    AVAssetTrack* track = audio_tracks.firstObject;
    const auto description =
        (__bridge CMAudioFormatDescriptionRef)track.formatDescriptions.firstObject;
    const AudioStreamBasicDescription* format =
        CMAudioFormatDescriptionGetStreamBasicDescription(description);
    const CMTime duration = track.timeRange.duration;
    std::print("M4A track: {}, {:.0f} Hz, {:d} channels, source bits flag {:d}, {:.6f} s; movie "
               "timescale {:d}\n",
               format->mFormatID == kAudioFormatAppleLossless ? "alac" : "other",
               format->mSampleRate, format->mChannelsPerFrame, format->mFormatFlags,
               CMTimeGetSeconds(duration), duration.timescale);
    KINOMTL_EXPECT(format->mFormatID == kAudioFormatAppleLossless && format->mSampleRate == kRate &&
                       format->mChannelsPerFrame == 2,
                   "the audio is Apple Lossless stereo at 48 kHz");
    KINOMTL_EXPECT(format->mFormatFlags == kAppleLosslessFormatFlag_24BitSourceData,
                   "the audio carries the 24-bit hint");
    KINOMTL_EXPECT(
        CMTimeCompare(duration, CMTimeMake(kSamples, kRate)) == 0 && duration.timescale == kRate,
        "the track lasts exactly the samples' 1.05 s, in a movie counting in the "
        "sample rate");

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
    KINOMTL_EXPECT([reader startReading], "the audio reader starts");
    std::int64_t decoded = 0;
    double worst = 0.0;
    while (CMSampleBufferRef sample = [output copyNextSampleBuffer]) {
        CMBlockBufferRef block = CMSampleBufferGetDataBuffer(sample);
        const std::size_t length = CMBlockBufferGetDataLength(block);
        std::vector<float> values(length / sizeof(float));
        CMBlockBufferCopyDataBytes(block, 0, length, values.data());
        for (std::size_t i = 0; i < values.size(); ++i) {
            const std::size_t at = static_cast<std::size_t>(decoded * 2) + i;
            if (at < sent.size()) {
                worst = std::max(worst, std::fabs(static_cast<double>(values[i]) - sent[at]));
            }
        }
        decoded += static_cast<std::int64_t>(values.size() / 2);
        CFRelease(sample);
    }
    std::print("decoded {:d} audio frames, worst difference {:.3g}\n",
               static_cast<long long>(decoded), worst);
    KINOMTL_EXPECT(reader.status == AVAssetReaderStatusCompleted && decoded == kSamples,
                   "every sample decodes");
    // A 24-bit integer per sample: within half a step, 2^-24 of full scale; a swapped channel or
    // a sample out of place is off by the signal itself.
    KINOMTL_EXPECT(worst <= 1.0 / 8388608.0, "a decoded sample is not the one written");
}

void check_refusals(const fs::path& directory) {
    const fs::path existing = directory / "existing.m4a";
    std::ofstream(existing) << "not audio";
    const auto memory = std::make_shared<std::vector<float>>(64, 0.25f);
    const media::AudioSamples audio{memory, *memory, 32, 2, kRate};
    try {
        media::write_m4a(existing, nullptr, audio);
        KINOMTL_EXPECT(false, "an M4A aimed at an existing file was written");
    } catch (const Error& error) {
        KINOMTL_EXPECT(std::string(error.what()).find("already exists") != std::string::npos,
                       "the refusal names the existing file");
    }
    std::ifstream contents(existing);
    std::string text;
    std::getline(contents, text);
    KINOMTL_EXPECT(text == "not audio", "the existing file was changed");

    const auto short_view = std::span(*memory).first(memory->size() - 1);
    const media::AudioSamples incomplete{memory, short_view, 32, 2, kRate};
    const auto before = entries(directory);
    try {
        media::write_m4a(directory / "short.m4a", nullptr, incomplete);
        KINOMTL_EXPECT(false, "an M4A accepted an audio span missing the last channel sample");
    } catch (const Error& error) {
        KINOMTL_EXPECT(std::string(error.what()).find("no audio to write") != std::string::npos,
                       "the refusal names the incomplete audio");
    }
    KINOMTL_EXPECT(entries(directory) == before,
                   "an incomplete audio span created an output or staging file");
}

}  // namespace

int main() {
    return kinomtl::test::run("m4a_writer", [] {
        const test::TemporaryDirectory directory;
        @autoreleasepool {
            check_m4a(directory.path);
            check_refusals(directory.path);
        }
    });
}
