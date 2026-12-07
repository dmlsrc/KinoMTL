// The WAV sidecar: interleaved float32 samples written through AVAudioFile and read back with it
// are the same bits, values outside [-1, 1] included (a float WAV does not clip), at the rate and
// channel count written, in an IEEE float RIFF WAVE file that appears only when complete. The
// writer lets go of the samples' memory when done, refuses an existing file and leaves it alone.
#import <AVFoundation/AVFoundation.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/media/wav_writer.hpp"
#include "kinomtl/error.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;

void check_round_trip(const fs::path& directory) {
    constexpr int kRate = 48000;
    constexpr std::int64_t kFrames = 1001;
    auto memory = std::make_shared<std::vector<float>>(kFrames * 2);
    for (std::int64_t s = 0; s < kFrames; ++s) {
        (*memory)[static_cast<std::size_t>(s * 2)] = static_cast<float>(s) / 997.0f - 0.5f;
        (*memory)[static_cast<std::size_t>(s * 2 + 1)] = -1.5f + static_cast<float>(s % 7) * 0.5f;
    }
    const std::vector<float> sent = *memory;
    std::weak_ptr<std::vector<float>> watch = memory;
    const fs::path path = directory / "audio.wav";
    {
        const media::AudioSamples audio{memory, *memory, kFrames, 2, kRate};
        memory.reset();
        media::write_wav(path, nullptr, audio);
    }
    KINOMTL_EXPECT(watch.expired(), "the WAV writer still holds the samples");
    KINOMTL_EXPECT(fs::exists(path), "the WAV file is at its path");
    // A RIFF WAVE file, whatever name it was written under: AVAudioFile reads CAF as well, so the
    // header is checked itself.
    {
        std::array<char, 12> header{};
        std::ifstream(path, std::ios::binary).read(header.data(), header.size());
        const std::string_view text(header.data(), header.size());
        KINOMTL_EXPECT(text.substr(0, 4) == "RIFF" && text.substr(8, 4) == "WAVE",
                       "the file is a RIFF WAVE file");
    }

    @autoreleasepool {
        NSError* error = nil;
        AVAudioFile* file =
            [[AVAudioFile alloc] initForReading:[NSURL fileURLWithPath:@(path.c_str())]
                                   commonFormat:AVAudioPCMFormatFloat32
                                    interleaved:YES
                                          error:&error];
        KINOMTL_EXPECT(file != nil, "AVAudioFile opens the WAV");
        if (file == nil) {
            return;
        }
        const AudioStreamBasicDescription* stored = file.fileFormat.streamDescription;
        std::print("WAV: {:.0f} Hz, {:d} channels, {:d} bits, float {}, {:d} frames\n",
                   stored->mSampleRate, stored->mChannelsPerFrame, stored->mBitsPerChannel,
                   (stored->mFormatFlags & kAudioFormatFlagIsFloat) ? "yes" : "no",
                   static_cast<long long>(file.length));
        KINOMTL_EXPECT(stored->mFormatID == kAudioFormatLinearPCM &&
                           (stored->mFormatFlags & kAudioFormatFlagIsFloat) != 0 &&
                           stored->mBitsPerChannel == 32 && stored->mSampleRate == kRate &&
                           stored->mChannelsPerFrame == 2,
                       "the WAV holds IEEE float32 stereo at 48 kHz");
        KINOMTL_EXPECT(file.length == kFrames, "the WAV holds every frame");
        // One read of exactly the file's length: reads at the end fail on macOS 27.0.1.
        AVAudioPCMBuffer* __attribute__((objc_precise_lifetime)) buffer =
            [[AVAudioPCMBuffer alloc] initWithPCMFormat:file.processingFormat
                                          frameCapacity:static_cast<AVAudioFrameCount>(kFrames)];
        if (!KINOMTL_EXPECT(
                [file readIntoBuffer:buffer error:&error] && buffer.frameLength == kFrames,
                "the WAV reads back")) {
            return;
        }
        const AudioBufferList* list = buffer.audioBufferList;
        const Require require("WAV test: ");
        require(list != nullptr && list->mNumberBuffers == 1, "expected one interleaved buffer");
        const AudioBuffer& audio = list->mBuffers[0];
        const auto expected = std::as_bytes(std::span(sent));
        require(audio.mData != nullptr && audio.mDataByteSize >= expected.size(),
                "the decoded buffer does not contain every sample");
        // The precisely retained PCM buffer owns mData; mDataByteSize describes its current
        // frame length. Compare representations so signed zeros and all float bits stay exact.
#pragma clang unsafe_buffer_usage begin
        const std::span<const std::byte> values(static_cast<const std::byte*>(audio.mData),
                                                audio.mDataByteSize);
#pragma clang unsafe_buffer_usage end
        KINOMTL_EXPECT(std::ranges::equal(values.first(expected.size()), expected),
                       "the samples read back differ from those written");
    }
}

void check_existing(const fs::path& directory) {
    const fs::path existing = directory / "existing.wav";
    std::ofstream(existing) << "not audio";
    auto memory = std::make_shared<std::vector<float>>(64, 0.25f);
    try {
        media::write_wav(existing, nullptr, {memory, *memory, 32, 2, 48000});
        KINOMTL_EXPECT(false, "a WAV was written over an existing file");
    } catch (const Error& error) {
        KINOMTL_EXPECT(std::string(error.what()).find("already exists") != std::string::npos,
                       "the refusal names the existing file");
    }
    std::ifstream contents(existing);
    std::string text;
    std::getline(contents, text);
    KINOMTL_EXPECT(text == "not audio", "the existing file was changed");
}

void check_short_view() {
    const test::TemporaryDirectory directory;
    const auto memory = std::make_shared<std::vector<float>>(64, 0.25f);
    const auto short_view = std::span(*memory).first(memory->size() - 1);
    const fs::path path = directory.path / "short_audio.wav";
    try {
        media::write_wav(path, nullptr, {memory, short_view, 32, 2, 48000});
        KINOMTL_EXPECT(false, "a WAV accepted an audio span missing the last channel sample");
    } catch (const Error& error) {
        KINOMTL_EXPECT(std::string(error.what()).find("no audio to write") != std::string::npos,
                       "the WAV refusal names the incomplete audio");
    }
    KINOMTL_EXPECT(fs::is_empty(directory.path),
                   "an incomplete audio span created an output or staging file");
}

}  // namespace

int main() {
    return kinomtl::test::run("wav_writer", [] {
        const test::TemporaryDirectory directory;
        check_round_trip(directory.path);
        check_existing(directory.path);
        check_short_view();
    });
}
