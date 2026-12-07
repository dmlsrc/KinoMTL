#include "engine/media/wav_writer.hpp"

#import <AVFoundation/AVFoundation.h>
#import <CoreAudio/CoreAudioTypes.h>
#import <Foundation/Foundation.h>

#include <limits>
#include <memory>
#include <string>

#include "engine/runtime/foundation.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/staged_file.hpp"

namespace kinomtl::media {

namespace {

using runtime::describe;

}  // namespace

void write_wav(const std::filesystem::path& path, Leftovers* leftovers, const AudioSamples& audio) {
    if (audio.data.empty() || audio.owner == nullptr || audio.frames <= 0 || audio.channels <= 0 ||
        audio.sample_rate <= 0 ||
        static_cast<std::uint64_t>(audio.frames) >
            audio.data.size() / static_cast<std::size_t>(audio.channels)) {
        throw Error(path.string() + ": no audio to write");
    }
    const std::uint64_t bytes = static_cast<std::uint64_t>(audio.frames) *
                                static_cast<std::uint64_t>(audio.channels) * sizeof(float);
    // An AudioBuffer counts its bytes in 32 bits.
    if (bytes > std::numeric_limits<UInt32>::max()) {
        throw Error(path.string() + ": " + std::to_string(audio.frames) +
                    " frames are more than one WAV write takes");
    }
    StagedFile staged(path, leftovers);
    std::string problem;
    @autoreleasepool {
        NSError* error = nil;
        NSURL* url = [NSURL fileURLWithPath:@(staged.temporary().c_str())];
        // IEEE float32, interleaved, in a WAV file: named here, since AVAudioFile would infer the
        // type from the partial's name otherwise and write CAF.
        NSDictionary* settings = @{
            AVAudioFileTypeKey : @(kAudioFileWAVEType),
            AVFormatIDKey : @(kAudioFormatLinearPCM),
            AVSampleRateKey : @(audio.sample_rate),
            AVNumberOfChannelsKey : @(audio.channels),
            AVLinearPCMBitDepthKey : @32,
            AVLinearPCMIsFloatKey : @YES,
            AVLinearPCMIsBigEndianKey : @NO,
            AVLinearPCMIsNonInterleaved : @NO,
        };
        AVAudioFile* file = [[AVAudioFile alloc] initForWriting:url
                                                       settings:settings
                                                   commonFormat:AVAudioPCMFormatFloat32
                                                    interleaved:YES
                                                          error:&error];
        if (file == nil) {
            problem = "AVAudioFile refused it: " + describe(error);
        } else {
            AVAudioFormat* format = [[AVAudioFormat alloc]
                initWithCommonFormat:AVAudioPCMFormatFloat32
                          sampleRate:audio.sample_rate
                            channels:static_cast<AVAudioChannelCount>(audio.channels)
                         interleaved:YES];
            AudioBufferList list;
            list.mNumberBuffers = 1;
            list.mBuffers[0].mNumberChannels = static_cast<UInt32>(audio.channels);
            list.mBuffers[0].mDataByteSize = static_cast<UInt32>(bytes);
            list.mBuffers[0].mData = const_cast<float*>(audio.data.data());
            // The buffer reads the samples in place; the deallocator lets go of their owner.
            auto* owner = new std::shared_ptr<const void>(audio.owner);
            AVAudioPCMBuffer* buffer =
                [[AVAudioPCMBuffer alloc] initWithPCMFormat:format
                                           bufferListNoCopy:&list
                                                deallocator:^(const AudioBufferList*) {
                                                  delete owner;
                                                }];
            if (buffer == nil) {
                delete owner;
                problem = "AVAudioPCMBuffer cannot wrap the samples";
            } else {
                buffer.frameLength = static_cast<AVAudioFrameCount>(audio.frames);
                if (![file writeFromBuffer:buffer error:&error]) {
                    problem = "AVAudioFile could not write it: " + describe(error);
                }
            }
        }
        // The file closes when released, before it moves into place.
        file = nil;
    }
    if (!problem.empty()) {
        throw Error(path.string() + ": " + problem);
    }
    staged.publish();
}

}  // namespace kinomtl::media
