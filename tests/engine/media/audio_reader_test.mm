// The audio reader (media/audio_reader.hpp), on sources written here through AVAudioFile,
// AVAssetWriter, AVMutableMovie and VideoWriter, and MP3 by hand, which AVFoundation cannot
// encode. The probe counts the frames the read returns, everywhere:
// - PCM in WAV, AIFF, AIFF-C and CAF, int16, int24 and float, mono and stereo, at 16, 44.1 and 48
//   kHz, of odd lengths: every sample as written.
// - Apple Lossless at 24 bits through write_m4a and at 16 through AVAudioFile: every sample.
// - AAC through AVAssetWriter, whose priming its gapless metadata names: the frames written, near
//   the samples with no delay. HE-AAC: 48 kHz where its track stores 24, and the frames its track
//   presents on every read, though AVAssetReader decodes past them on some. HE-AAC v2: stereo of
//   2, where its base layer stores one channel, and the frames its track presents on every read.
// - An MP4 with video and sound from VideoWriter, and the same trimmed a quarter second in by
//   AVMutableMovie, a MOV whose edits trim both tracks: the sound from the trim. AAC trimmed the
//   same way: the frames its track presents, which AVAssetReader decodes past, near the samples
//   from the trim. A sound track whose samples start a quarter second into its movie: that much
//   silence first.
// - 5.1 in a float CAF and in AAC stored center first: mixed to stereo by position. Four discrete
//   channels, and four with no layout: their first two.
// - MP3, stereo and mono, with a LAME header's delay and padding or none, and at a variable bit
//   rate: the frames its track presents and the same samples on every read, where AVAssetReader
//   decodes 529 frames more on some reads.
// - A cap: ceil(max_seconds x rate) frames, the first of a whole read, and the public wrapper's.
// - An edit a tick of 600ths past the media: the media to its end. Half a second past: refused.
// - Refusals by message: no file, a folder, a file that is not audio, a video with no sound, an
//   empty track, 8000.5 Hz, media data cut short, a probe with no time, and reads of no frames, of
//   more than the file holds, or into the wrong size.
#import <AVFoundation/AVFoundation.h>
#import <CoreAudio/CoreAudioTypes.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <numbers>
#include <print>
#include <span>
#include <string>
#include <vector>

#include "engine/media/audio_reader.hpp"
#include "engine/media/audio_samples.hpp"
#include "engine/media/m4a_writer.hpp"
#include "engine/runtime/foundation.hpp"
#include "engine/runtime/gpu.hpp"
#include "kinomtl/audio_file.hpp"
#include "tests/engine/media/video_fixture.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;
using runtime::describe;

constexpr double kInt16 = 1.0 / 32768;
constexpr double kInt24 = 1.0 / 8388608;
constexpr double kEverything = std::numeric_limits<double>::infinity();

// `frames` frames of `channels` at `rate`: three sines per channel at frequencies and phases of
// its own, rounded to multiples of `step` unless it is 0, so a format of that many bits holds them
// exactly.
std::vector<float> signal(int channels, std::int64_t frames, double rate, double step) {
    std::vector<float> samples(static_cast<std::size_t>(frames * channels));
    for (std::int64_t f = 0; f < frames; ++f) {
        const double t = static_cast<double>(f) / rate;
        for (int c = 0; c < channels; ++c) {
            const double k = c + 1;
            double value = 0.3 * std::sin(2 * std::numbers::pi * 440 * k * t) +
                           0.2 * std::sin(2 * std::numbers::pi * 1234.5 * t + k) +
                           0.1 * std::sin(2 * std::numbers::pi * 97 * k * t);
            if (step > 0) {
                value = std::round(value / step) * step;
            }
            samples[static_cast<std::size_t>(f * channels + c)] = static_cast<float>(value);
        }
    }
    return samples;
}

// The first `channels` of each frame of `samples`, which has `of` channels a frame.
std::vector<float> first_channels(const std::vector<float>& samples, int of, int channels) {
    std::vector<float> kept;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        if (static_cast<int>(i % static_cast<std::size_t>(of)) < channels) {
            kept.push_back(samples[i]);
        }
    }
    return kept;
}

// What the probe, uncapped, and a read of its frames make of a file.
struct Read {
    media::AudioInfo info;
    std::vector<float> samples;
};

Read read_all(const fs::path& path) {
    Read read;
    read.info = media::probe_audio(path, kEverything);
    read.samples.resize(static_cast<std::size_t>(read.info.frames * read.info.channels));
    media::read_audio(path, read.info.frames, read.samples);
    return read;
}

std::string show(const media::AudioInfo& info) {
    return std::format("{} frames at {} Hz, {} channels of {}", info.frames, info.sample_rate,
                       info.channels, info.stored_channels);
}

// The RMS difference of `read` from `sent` from frame `offset` on, over the frames both hold.
double rms_from(const std::vector<float>& read, const std::vector<float>& sent, int channels,
                std::int64_t offset) {
    double sum = 0;
    std::size_t count = 0;
    const auto skip = static_cast<std::size_t>(offset * channels);
    for (std::size_t i = 0; i < read.size() && skip + i < sent.size(); ++i) {
        const double difference = static_cast<double>(read[i]) - sent[skip + i];
        sum += difference * difference;
        ++count;
    }
    return count > 0 ? std::sqrt(sum / static_cast<double>(count)) : 1e9;
}

// The largest difference of `read` from `sent` from frame `offset` on.
double worst_from(const std::vector<float>& read, const std::vector<float>& sent, int channels,
                  std::int64_t offset) {
    double worst = 0;
    const auto skip = static_cast<std::size_t>(offset * channels);
    for (std::size_t i = 0; i < read.size() && skip + i < sent.size(); ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(read[i]) - sent[skip + i]));
    }
    return worst;
}

// The frames `path`'s first audio track presents at `rate`: those that start before its end, by
// its time range with precise timing.
std::int64_t presented(const fs::path& path, int rate) {
    AVURLAsset* asset = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:@(path.c_str())]
                                            options:@{
                                                AVURLAssetPreferPreciseDurationAndTimingKey : @YES
                                            }];
    AVAssetTrack* track = test::load_tracks(asset, AVMediaTypeAudio).firstObject;
    if (track == nil) {
        return -1;
    }
    return CMTimeConvertScale(CMTimeRangeGetEnd(track.timeRange), rate,
                              kCMTimeRoundingMethod_RoundTowardPositiveInfinity)
        .value;
}

// The frames AVAssetReader decodes of `path`'s first audio track, none dropped.
std::int64_t decoded_frames(const fs::path& path) {
    AVURLAsset* asset = test::open_asset(path);
    AVAssetTrack* track = test::load_tracks(asset, AVMediaTypeAudio).firstObject;
    const test::DecodedAudio decoded = test::decode_audio(asset, track);
    return decoded.channels > 0 ? static_cast<std::int64_t>(decoded.samples.size()) /
                                      static_cast<std::int64_t>(decoded.channels)
                                : -1;
}

NSDictionary* pcm_settings(AudioFileTypeID type, double rate, int channels, int bits, bool real,
                           bool big_endian) {
    return @{
        AVAudioFileTypeKey : @(type),
        AVFormatIDKey : @(kAudioFormatLinearPCM),
        AVSampleRateKey : @(rate),
        AVNumberOfChannelsKey : @(channels),
        AVLinearPCMBitDepthKey : @(bits),
        AVLinearPCMIsFloatKey : @(real),
        AVLinearPCMIsBigEndianKey : @(big_endian),
    };
}

NSData* layout_data(AudioChannelLayoutTag tag) {
    AudioChannelLayout layout{};
    layout.mChannelLayoutTag = tag;
    return [NSData dataWithBytes:&layout length:sizeof layout];
}

// Writes interleaved `samples` of `channels` at `rate` through AVAudioFile as `settings` say, laid
// out as `tag` unless it is 0. Empty, or what failed.
std::string write_file(const fs::path& path, NSDictionary* settings,
                       const std::vector<float>& samples, int channels, double rate,
                       AudioChannelLayoutTag tag = 0) {
    std::string problem;
    @autoreleasepool {
        NSError* error = nil;
        AVAudioFile* file =
            [[AVAudioFile alloc] initForWriting:[NSURL fileURLWithPath:@(path.c_str())]
                                       settings:settings
                                   commonFormat:AVAudioPCMFormatFloat32
                                    interleaved:YES
                                          error:&error];
        AVAudioFormat* format =
            tag != 0 ? [[AVAudioFormat alloc]
                           initWithCommonFormat:AVAudioPCMFormatFloat32
                                     sampleRate:rate
                                    interleaved:YES
                                  channelLayout:[AVAudioChannelLayout layoutWithLayoutTag:tag]]
                     : [[AVAudioFormat alloc]
                           initWithCommonFormat:AVAudioPCMFormatFloat32
                                     sampleRate:rate
                                       channels:static_cast<AVAudioChannelCount>(channels)
                                    interleaved:YES];
        const auto frames =
            static_cast<AVAudioFrameCount>(samples.size() / static_cast<std::size_t>(channels));
        if (file == nil || format == nil) {
            return "AVAudioFile refused it: " + describe(error);
        }
        if (frames > 0) {
            // The buffer reads the samples in place, for the write alone.
            AudioBufferList list;
            list.mNumberBuffers = 1;
            list.mBuffers[0].mNumberChannels = static_cast<UInt32>(channels);
            list.mBuffers[0].mDataByteSize = static_cast<UInt32>(samples.size() * sizeof(float));
            list.mBuffers[0].mData = const_cast<float*>(samples.data());
            AVAudioPCMBuffer* buffer = [[AVAudioPCMBuffer alloc] initWithPCMFormat:format
                                                                  bufferListNoCopy:&list
                                                                       deallocator:nil];
            buffer.frameLength = frames;
            if (![file writeFromBuffer:buffer error:&error]) {
                problem = "AVAudioFile could not write it: " + describe(error);
            }
        }
        // The file closes when released.
        file = nil;
    }
    return problem;
}

// Writes interleaved `samples` of `channels` at `rate` through AVAssetWriter as a file of `type`,
// encoded as `settings` say, the first sample `first` frames into a session from 0, the movie's
// index before its media data when `index_first`. Empty, or what failed.
std::string write_track(const fs::path& path, AVFileType type, NSDictionary* settings,
                        const std::vector<float>& samples, int channels, int rate,
                        std::int64_t first = 0, bool index_first = false,
                        AudioChannelLayoutTag tag = 0) {
    std::string problem;
    @autoreleasepool {
        NSError* error = nil;
        AVAssetWriter* writer =
            [[AVAssetWriter alloc] initWithURL:[NSURL fileURLWithPath:@(path.c_str())]
                                      fileType:type
                                         error:&error];
        AVAssetWriterInput* input =
            [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeAudio
                                               outputSettings:settings];
        input.expectsMediaDataInRealTime = NO;
        if (writer == nil || ![writer canAddInput:input]) {
            return "AVAssetWriter cannot write it: " + describe(error);
        }
        writer.movieTimeScale = rate;
        writer.shouldOptimizeForNetworkUse = index_first;
        [writer addInput:input];
        const auto frame_bytes = static_cast<UInt32>(sizeof(float) * channels);
        const AudioStreamBasicDescription description{
            static_cast<Float64>(rate),
            kAudioFormatLinearPCM,
            kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
            frame_bytes,
            1,
            frame_bytes,
            static_cast<UInt32>(channels),
            32,
            0};
        AudioChannelLayout layout{};
        layout.mChannelLayoutTag = tag;
        CMAudioFormatDescriptionRef format = nullptr;
        CMAudioFormatDescriptionCreate(kCFAllocatorDefault, &description,
                                       tag != 0 ? sizeof layout : 0, tag != 0 ? &layout : nullptr,
                                       0, nullptr, nullptr, &format);
        [writer startWriting];
        [writer startSessionAtSourceTime:kCMTimeZero];
        const auto frames = static_cast<std::int64_t>(samples.size()) / channels;
        const std::span<const float> all(samples);
        for (std::int64_t at = 0; at < frames && problem.empty(); at += 4096) {
            const std::int64_t count = std::min<std::int64_t>(4096, frames - at);
            const std::span<const float> part =
                all.subspan(static_cast<std::size_t>(at * channels),
                            static_cast<std::size_t>(count * channels));
            CMBlockBufferRef block = nullptr;
            CMBlockBufferCreateWithMemoryBlock(kCFAllocatorDefault, nullptr, part.size_bytes(),
                                               kCFAllocatorDefault, nullptr, 0, part.size_bytes(),
                                               0, &block);
            CMBlockBufferReplaceDataBytes(part.data(), block, 0, part.size_bytes());
            CMSampleBufferRef sample = nullptr;
            CMAudioSampleBufferCreateReadyWithPacketDescriptions(
                kCFAllocatorDefault, block, format, count, CMTimeMake(first + at, rate), nullptr,
                &sample);
            CFRelease(block);
            for (int wait = 0; !input.readyForMoreMediaData && wait < 10000; ++wait) {
                usleep(1000);
            }
            if (![input appendSampleBuffer:sample]) {
                problem = "the writer refused audio at frame " + std::to_string(at) + ": " +
                          describe(writer.error);
            }
            CFRelease(sample);
        }
        CFRelease(format);
        [input markAsFinished];
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        [writer finishWritingWithCompletionHandler:^{
          dispatch_semaphore_signal(done);
        }];
        if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 30 * NSEC_PER_SEC)) !=
                0 ||
            writer.status != AVAssetWriterStatusCompleted) {
            problem = "the file did not finish: " + describe(writer.error);
        }
    }
    return problem;
}

NSDictionary* aac_settings(AudioFormatID format, int rate, int channels,
                           AudioChannelLayoutTag tag = 0) {
    NSMutableDictionary* settings = [@{
        AVFormatIDKey : @(format),
        AVSampleRateKey : @(rate),
        AVNumberOfChannelsKey : @(channels),
    } mutableCopy];
    if (tag != 0) {
        settings[AVChannelLayoutKey] = layout_data(tag);
    }
    return settings;
}

NSDictionary* alac_settings(int rate, int channels, int bits) {
    return @{
        AVFormatIDKey : @(kAudioFormatAppleLossless),
        AVSampleRateKey : @(rate),
        AVNumberOfChannelsKey : @(channels),
        AVEncoderBitDepthHintKey : @(bits),
    };
}

// `source` from `from` to its end as a self-contained QuickTime movie, as an editor trims a clip
// without encoding it again: AVMutableMovie copies the samples the range needs and edits each track
// to the range. Empty, or what failed.
std::string trim_movie(const fs::path& source, const fs::path& path, CMTime from) {
    @autoreleasepool {
        NSError* error = nil;
        AVURLAsset* asset =
            [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:@(source.c_str())]
                                options:@{
                                    AVURLAssetPreferPreciseDurationAndTimingKey : @YES
                                }];
        AVMutableMovie* movie = [AVMutableMovie movieWithSettingsFromMovie:nil
                                                                   options:nil
                                                                     error:&error];
        NSURL* url = [NSURL fileURLWithPath:@(path.c_str())];
        movie.defaultMediaDataStorage = [[AVMediaDataStorage alloc] initWithURL:url options:nil];
        if (movie == nil ||
            ![movie insertTimeRange:CMTimeRangeMake(from, CMTimeSubtract(asset.duration, from))
                            ofAsset:asset
                             atTime:kCMTimeZero
                     copySampleData:YES
                              error:&error] ||
            ![movie writeMovieHeaderToURL:url
                                 fileType:AVFileTypeQuickTimeMovie
                                  options:AVMovieWritingAddMovieHeaderToDestination
                                    error:&error]) {
            return "AVMutableMovie cannot trim it: " + describe(error);
        }
    }
    return {};
}

// Lengthens the first edit of the first edit list in `path` by `ticks` of its movie's timescale,
// so its track promises more than its media holds. False if it has no edit list.
bool lengthen_edit(const fs::path& path, std::uint64_t ticks) {
    std::vector<char> bytes(static_cast<std::size_t>(fs::file_size(path)));
    std::ifstream(path, std::ios::binary)
        .read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    const std::string type = "elst";
    const auto found = std::search(bytes.begin(), bytes.end(), type.begin(), type.end());
    if (found == bytes.end() || found - bytes.begin() < 4) {
        return false;
    }
    // The box's size and type, its version and flags, its entry count, then each entry's duration.
    const auto box = static_cast<std::size_t>(found - bytes.begin()) - 4;
    const std::size_t width = bytes.at(box + 8) == 1 ? 8 : 4;
    const std::size_t at = box + 16;
    std::uint64_t duration = 0;
    for (std::size_t i = 0; i < width; ++i) {
        duration = (duration << 8) | static_cast<unsigned char>(bytes.at(at + i));
    }
    duration += ticks;
    for (std::size_t i = width; i-- > 0;) {
        bytes.at(at + i) = static_cast<char>(duration & 0xff);
        duration >>= 8;
    }
    std::ofstream(path, std::ios::binary)
        .write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    return true;
}

// Bits written most significant first.
struct Bits {
    std::vector<char> bytes;
    int used = 0;  // of the last byte

    void put(std::uint32_t value, int count) {
        for (int i = count - 1; i >= 0; --i) {
            if (used == 0) {
                bytes.push_back(0);
            }
            if (((value >> i) & 1) != 0) {
                bytes.back() =
                    static_cast<char>(static_cast<unsigned char>(bytes.back()) | (0x80u >> used));
            }
            used = (used + 1) % 8;
        }
    }
};

// MPEG-1 Layer III at 48 kHz by hand: `frames` frames of 1152 samples at 128 kbps, 384 bytes each,
// or with `variable` the second half at 320 kbps, 960 bytes, and no header to say so. Their side
// information makes them silent but frame `loud`, whose first granule holds one spectral line in
// each channel (the count1 quadruple 1000 of table B, at a global gain of 200), a short burst. With
// `lame`, an "Info" frame comes first whose LAME header gives an encoder delay of 576 and a
// padding of 1000.
void write_mp3(const fs::path& path, int frames, bool stereo, int loud, bool lame,
               bool variable = false) {
    const int channels = stereo ? 2 : 1;
    std::vector<char> file;
    const auto frame = [&](bool tone, bool info, bool fast) {
        Bits bits;
        bits.put(0xFFFB, 16);             // sync, MPEG-1, Layer III, no CRC
        bits.put(fast ? 0xE4 : 0x94, 8);  // 320 or 128 kbps, 48 kHz, no padding
        bits.put(stereo ? 0x00 : 0xC0, 8);
        bits.put(0, 9);               // main_data_begin
        bits.put(0, stereo ? 3 : 5);  // private bits
        bits.put(0, 4 * channels);    // scfsi
        for (int granule = 0; granule < 2; ++granule) {
            for (int channel = 0; channel < channels; ++channel) {
                const bool on = tone && granule == 0;
                bits.put(on ? 5 : 0, 12);   // part2_3_length
                bits.put(0, 9);             // big_values
                bits.put(on ? 200 : 0, 8);  // global_gain
                bits.put(0, 4 + 1 + 15 + 4 + 3 + 1 + 1);
                bits.put(1, 1);  // count1table_select: table B
            }
        }
        if (tone) {
            for (int channel = 0; channel < channels; ++channel) {
                bits.put(0x0E, 5);  // 1000 is 0111 in table B, then its sign
            }
        }
        if (info) {
            const std::string header = "Info";
            bits.bytes.insert(bits.bytes.end(), header.begin(), header.end());
            const auto total = static_cast<std::uint32_t>(frames + 1);
            const std::array<std::uint32_t, 3> fields = {3, total, total * 384};  // frames, bytes
            for (const std::uint32_t field : fields) {
                bits.put(field, 32);
            }
            const std::string encoder = "LAME3.100";
            bits.bytes.insert(bits.bytes.end(), encoder.begin(), encoder.end());
            bits.bytes.resize(bits.bytes.size() + 12, 0);
            bits.put(576, 12);   // encoder delay
            bits.put(1000, 12);  // padding
        }
        bits.bytes.resize(fast ? 960 : 384, 0);
        file.insert(file.end(), bits.bytes.begin(), bits.bytes.end());
    };
    if (lame) {
        frame(false, true, false);
    }
    for (int i = 0; i < frames; ++i) {
        frame(i == loud, false, variable && i >= frames / 2);
    }
    std::ofstream(path, std::ios::binary)
        .write(file.data(), static_cast<std::streamsize>(file.size()));
}

// Expects `path` to probe and read as `frames` frames of `channels` at `rate` of `stored`, and
// returns the read.
Read expect_read(const fs::path& path, std::int64_t frames, int rate, int channels, int stored) {
    const Read read = read_all(path);
    std::print("{}: {}\n", path.filename().string(), show(read.info));
    KINOMTL_EXPECT(read.info.frames == frames && read.info.sample_rate == rate &&
                       read.info.channels == channels && read.info.stored_channels == stored,
                   path.filename().string() + " probes as " + show(read.info) + ", not " +
                       show({frames, rate, channels, stored}));
    return read;
}

// PCM: each sample as written.
void check_pcm(const fs::path& dir) {
    struct Source {
        const char* name;
        AudioFileTypeID type;
        int bits;
        bool real;
        bool big_endian;
        int rate;
        int channels;
        std::int64_t frames;
    };
    const std::vector<Source> sources = {
        {"int16.wav", kAudioFileWAVEType, 16, false, false, 48000, 2, 4801},
        {"int24.wav", kAudioFileWAVEType, 24, false, false, 44100, 1, 4411},
        {"float.wav", kAudioFileWAVEType, 32, true, false, 16000, 2, 1601},
        {"int16.aiff", kAudioFileAIFFType, 16, false, true, 16000, 1, 1603},
        {"int24.aiff", kAudioFileAIFFType, 24, false, true, 48000, 2, 4799},
        {"float.aifc", kAudioFileAIFCType, 32, true, true, 44100, 2, 4409},
        {"float.caf", kAudioFileCAFType, 32, true, false, 48000, 1, 4802},
        {"int16.caf", kAudioFileCAFType, 16, false, false, 44100, 2, 4413},
        {"int24.caf", kAudioFileCAFType, 24, false, false, 16000, 1, 1597},
    };
    for (const Source& source : sources) {
        const double step = source.real ? 0 : source.bits == 16 ? kInt16 : kInt24;
        const std::vector<float> sent = signal(source.channels, source.frames, source.rate, step);
        const fs::path path = dir / source.name;
        const std::string problem =
            write_file(path,
                       pcm_settings(source.type, source.rate, source.channels, source.bits,
                                    source.real, source.big_endian),
                       sent, source.channels, source.rate);
        KINOMTL_EXPECT(problem.empty(), std::string(source.name) + " is written: " + problem);
        const Read read =
            expect_read(path, source.frames, source.rate, source.channels, source.channels);
        KINOMTL_EXPECT(read.samples == sent,
                       std::string(source.name) + ": a sample read is not the one written");
    }
}

// Apple Lossless: each sample, at 24 bits through the text-to-audio writer and at 16 through
// AVAudioFile.
void check_lossless(const fs::path& dir) {
    auto sent = std::make_shared<std::vector<float>>(signal(2, 12345, 48000, kInt24));
    media::write_m4a(dir / "lossless24.m4a", nullptr,
                     media::AudioSamples{sent, *sent, 12345, 2, 48000});
    const Read read24 = expect_read(dir / "lossless24.m4a", 12345, 48000, 2, 2);
    KINOMTL_EXPECT(read24.samples == *sent, "lossless24.m4a: a sample read is not the one written");

    const std::vector<float> sent16 = signal(1, 4417, 44100, kInt16);
    NSMutableDictionary* settings = [alac_settings(44100, 1, 16) mutableCopy];
    settings[AVAudioFileTypeKey] = @(kAudioFileM4AType);
    const std::string problem = write_file(dir / "lossless16.m4a", settings, sent16, 1, 44100);
    KINOMTL_EXPECT(problem.empty(), "lossless16.m4a is written: " + problem);
    const Read read16 = expect_read(dir / "lossless16.m4a", 4417, 44100, 1, 1);
    KINOMTL_EXPECT(read16.samples == sent16,
                   "lossless16.m4a: a sample read is not the one written");
}

// AAC through AVAssetWriter, which names its priming in gapless metadata: the frames written, and
// samples near those written with no delay; 2112 frames of priming left in would put them a
// tenth of full scale or more away. HE-AAC: decoded at 48 kHz, stored at 24, and the frames its
// track presents, the same on two reads. HE-AAC v2: the same, as stereo.
void check_aac(const fs::path& dir) {
    const std::vector<float> sent = signal(2, 24123, 48000, 0);
    const std::string problem =
        write_track(dir / "aac.m4a", AVFileTypeAppleM4A,
                    aac_settings(kAudioFormatMPEG4AAC, 48000, 2), sent, 2, 48000);
    KINOMTL_EXPECT(problem.empty(), "aac.m4a is written: " + problem);
    const Read read = expect_read(dir / "aac.m4a", 24123, 48000, 2, 2);
    const double aligned = rms_from(read.samples, sent, 2, 0);
    const std::vector<float> primed(read.samples.begin() + 2 * 2112, read.samples.end());
    const double delayed = rms_from(primed, sent, 2, 0);
    std::print("aac.m4a: RMS difference {:.4f}; taken as 2112 frames late, as priming left in "
               "would make it, {:.4f}\n",
               aligned, delayed);
    KINOMTL_EXPECT(
        aligned < 0.01 && delayed > 0.1,
        std::format("aac.m4a's samples are the ones written with no delay: RMS {:.4f}", aligned));

    const std::string he_problem =
        write_track(dir / "heaac.m4a", AVFileTypeAppleM4A,
                    aac_settings(kAudioFormatMPEG4AAC_HE, 48000, 2), sent, 2, 48000);
    KINOMTL_EXPECT(he_problem.empty(), "heaac.m4a is written: " + he_problem);
    const std::int64_t shown = presented(dir / "heaac.m4a", 48000);
    const Read he = expect_read(dir / "heaac.m4a", shown, 48000, 2, 2);
    const Read again = read_all(dir / "heaac.m4a");
    const double he_rms = rms_from(he.samples, sent, 2, 0);
    std::print("heaac.m4a: its track presents {} frames; RMS difference {:.4f}\n", shown, he_rms);
    KINOMTL_EXPECT(shown >= 24123 && shown < 24123 + 2 && again.samples == he.samples,
                   "heaac.m4a reads as the frames its track presents, the same each time");
    KINOMTL_EXPECT(he_rms < 0.05, std::format("heaac.m4a's samples are near the ones written with "
                                              "no delay: RMS {:.4f}",
                                              he_rms));

    // HE-AAC v2 stores a mono base layer at 24 kHz, which its parametric stereo makes stereo.
    const std::string v2_problem =
        write_track(dir / "heaac2.m4a", AVFileTypeAppleM4A,
                    aac_settings(kAudioFormatMPEG4AAC_HE_V2, 48000, 2), sent, 2, 48000);
    KINOMTL_EXPECT(v2_problem.empty(), "heaac2.m4a is written: " + v2_problem);
    const std::int64_t v2_shown = presented(dir / "heaac2.m4a", 48000);
    const Read v2 = expect_read(dir / "heaac2.m4a", v2_shown, 48000, 2, 2);
    const Read v2_again = read_all(dir / "heaac2.m4a");
    const double v2_rms = rms_from(v2.samples, sent, 2, 0);
    std::print("heaac2.m4a: its track presents {} frames; RMS difference {:.4f}\n", v2_shown,
               v2_rms);
    KINOMTL_EXPECT(v2_shown >= 24123 && v2_shown < 24123 + 2 && v2_again.samples == v2.samples,
                   "heaac2.m4a reads as stereo, the frames its track presents, the same each time");
}

// A second of video at 24 fps with a second of sound from VideoWriter, Apple Lossless with the
// 24-bit hint, and the same trimmed a quarter second in: a MOV with both tracks edited, whose sound
// starts at the trim. Then AAC trimmed the same way, which AVAssetReader decodes past the end its
// edit gives. Then a sound track whose samples start a quarter second into its movie: silence
// before them.
void check_movies(runtime::Gpu& gpu, const fs::path& dir) {
    const media::AudioSamples sound = test::stereo_sines(48000, 220, 0.4, 330, 0.3);
    const std::vector<float> sent(sound.data.begin(), sound.data.end());
    test::write_video(gpu, dir / "film.mp4", 24, 64, 32, {24, 1}, &sound);
    const Read film = expect_read(dir / "film.mp4", 48000, 48000, 2, 2);
    KINOMTL_EXPECT(worst_from(film.samples, sent, 2, 0) <= kInt24,
                   "film.mp4: a sample read is not the one written");

    const std::string film_problem =
        trim_movie(dir / "film.mp4", dir / "film_trim.mov", CMTimeMake(1, 4));
    KINOMTL_EXPECT(film_problem.empty(), "film_trim.mov is written: " + film_problem);
    AVURLAsset* trimmed = test::open_asset(dir / "film_trim.mov");
    KINOMTL_EXPECT(test::load_tracks(trimmed, AVMediaTypeVideo).count == 1,
                   "film_trim.mov keeps its video");
    const Read film_trim = expect_read(dir / "film_trim.mov", 36000, 48000, 2, 2);
    KINOMTL_EXPECT(worst_from(film_trim.samples, sent, 2, 12000) <= kInt24,
                   "film_trim.mov: the sound is not the film's from the trim");

    const std::vector<float> aac_sent = signal(2, 48123, 48000, 0);
    const std::string aac_problem =
        write_track(dir / "speech.m4a", AVFileTypeAppleM4A,
                    aac_settings(kAudioFormatMPEG4AAC, 48000, 2), aac_sent, 2, 48000);
    const std::string trim_problem =
        trim_movie(dir / "speech.m4a", dir / "speech_trim.mov", CMTimeMake(1, 4));
    KINOMTL_EXPECT(aac_problem.empty() && trim_problem.empty(),
                   "speech_trim.mov is written: " + aac_problem + trim_problem);
    const std::int64_t shown = presented(dir / "speech_trim.mov", 48000);
    const Read speech = expect_read(dir / "speech_trim.mov", shown, 48000, 2, 2);
    const double from_trim = rms_from(speech.samples, aac_sent, 2, 12000);
    std::print("speech_trim.mov: presents {} frames, AVAssetReader decodes {}; RMS difference "
               "from the trim {:.4f}\n",
               shown, decoded_frames(dir / "speech_trim.mov"), from_trim);
    KINOMTL_EXPECT(shown > 30000 && shown <= 36123 && from_trim < 0.01,
                   "speech_trim.mov reads as the AAC from the trim to the end its track presents");

    const std::vector<float> late_sent = signal(2, 9600, 48000, kInt16);
    const std::string late_problem =
        write_track(dir / "late.mov", AVFileTypeQuickTimeMovie, alac_settings(48000, 2, 16),
                    late_sent, 2, 48000, 12000);
    KINOMTL_EXPECT(late_problem.empty(), "late.mov is written: " + late_problem);
    const Read late = expect_read(dir / "late.mov", 21600, 48000, 2, 2);
    const std::vector<float> silence(2 * 12000, 0.0f);
    KINOMTL_EXPECT(
        late.samples.size() == 2 * 21600 &&
            std::equal(silence.begin(), silence.end(), late.samples.begin()) &&
            std::equal(late_sent.begin(), late_sent.end(), late.samples.begin() + 2 * 12000),
        "late.mov reads as a quarter second of silence, then its samples");
}

// 5.1 as L R C LFE Ls Rs in a float CAF, each channel alone at 0.5 in a segment of its own: L and
// R at full level into their side, C into both and Ls and Rs into theirs at 0.7071, LFE nowhere.
// 5.1 AAC stored C L R Ls Rs LFE mixes the same by position. Four discrete channels in a CAF, and
// four with no layout in a WAV: the first two as left and right.
void check_channels(const fs::path& dir) {
    constexpr int kSegment = 480;
    std::vector<float> six(static_cast<std::size_t>(kSegment * 6 * 6), 0.0f);
    for (int k = 0; k < 6; ++k) {
        for (int f = 0; f < kSegment; ++f) {
            six[static_cast<std::size_t>((k * kSegment + f) * 6 + k)] = 0.5f;
        }
    }
    const std::string problem = write_file(
        dir / "surround.caf",
        [&] {
            NSMutableDictionary* settings =
                [pcm_settings(kAudioFileCAFType, 48000, 6, 32, true, false) mutableCopy];
            settings[AVChannelLayoutKey] = layout_data(kAudioChannelLayoutTag_MPEG_5_1_A);
            return settings;
        }(),
        six, 6, 48000, kAudioChannelLayoutTag_MPEG_5_1_A);
    KINOMTL_EXPECT(problem.empty(), "surround.caf is written: " + problem);
    const Read surround = expect_read(dir / "surround.caf", 6 * kSegment, 48000, 2, 6);
    const double half = 0.5 * std::numbers::sqrt2 / 2;
    const std::array<double, 6> left = {0.5, 0, half, 0, half, 0};
    const std::array<double, 6> right = {0, 0.5, half, 0, 0, half};
    double worst = surround.samples.size() == static_cast<std::size_t>(2 * 6 * kSegment) ? 0 : 1;
    for (std::size_t i = 0; i + 1 < surround.samples.size() && worst < 1; i += 2) {
        const std::size_t k = i / 2 / kSegment;
        worst = std::max({worst, std::fabs(surround.samples[i] - left[k]),
                          std::fabs(surround.samples[i + 1] - right[k])});
    }
    KINOMTL_EXPECT(worst < 1e-6, std::format("surround.caf mixes to stereo by position: off by "
                                             "{:.3g}",
                                             worst));

    // A sine at 0.5, RMS 0.3536, in each stored channel in turn.
    constexpr int kAacSegment = 4800;
    std::vector<float> stored(static_cast<std::size_t>(kAacSegment * 6 * 6), 0.0f);
    for (int k = 0; k < 6; ++k) {
        for (int f = 0; f < kAacSegment; ++f) {
            stored[static_cast<std::size_t>((k * kAacSegment + f) * 6 + k)] =
                static_cast<float>(0.5 * std::sin(2 * std::numbers::pi * 440 * f / 48000.0));
        }
    }
    const std::string aac_problem =
        write_track(dir / "surround.m4a", AVFileTypeAppleM4A,
                    aac_settings(kAudioFormatMPEG4AAC, 48000, 6, kAudioChannelLayoutTag_MPEG_5_1_D),
                    stored, 6, 48000, 0, false, kAudioChannelLayoutTag_MPEG_5_1_D);
    KINOMTL_EXPECT(aac_problem.empty(), "surround.m4a is written: " + aac_problem);
    const Read aac = expect_read(dir / "surround.m4a", 6 * kAacSegment, 48000, 2, 6);
    // C, L, R, Ls, Rs, LFE: the RMS each gives the left and the right.
    const double sine = 0.5 / std::numbers::sqrt2;
    const std::array<double, 6> aac_left = {sine * half * 2, sine, 0, sine * half * 2, 0, 0};
    const std::array<double, 6> aac_right = {sine * half * 2, 0, sine, 0, sine * half * 2, 0};
    std::string off;
    for (int k = 0; k < 6 && aac.samples.size() == static_cast<std::size_t>(2 * 6 * kAacSegment);
         ++k) {
        double l = 0;
        double r = 0;
        const int from = k * kAacSegment + kAacSegment / 4;
        for (int f = from; f < from + kAacSegment / 2; ++f) {
            l += aac.samples[static_cast<std::size_t>(2 * f)] *
                 aac.samples[static_cast<std::size_t>(2 * f)];
            r += aac.samples[static_cast<std::size_t>(2 * f + 1)] *
                 aac.samples[static_cast<std::size_t>(2 * f + 1)];
        }
        l = std::sqrt(l / (kAacSegment / 2));
        r = std::sqrt(r / (kAacSegment / 2));
        const auto at = static_cast<std::size_t>(k);
        if (std::fabs(l - aac_left[at]) > 0.03 || std::fabs(r - aac_right[at]) > 0.03) {
            off += std::format(" stored channel {} gives L {:.4f} R {:.4f};", k, l, r);
        }
    }
    KINOMTL_EXPECT(
        aac.samples.size() == static_cast<std::size_t>(2 * 6 * kAacSegment) && off.empty(),
        "surround.m4a mixes to stereo by position:" + off);

    const std::vector<float> four = signal(4, 2400, 48000, 0);
    const std::string discrete_problem = write_file(
        dir / "discrete.caf",
        [&] {
            NSMutableDictionary* settings =
                [pcm_settings(kAudioFileCAFType, 48000, 4, 32, true, false) mutableCopy];
            settings[AVChannelLayoutKey] = layout_data(kAudioChannelLayoutTag_DiscreteInOrder | 4);
            return settings;
        }(),
        four, 4, 48000, kAudioChannelLayoutTag_DiscreteInOrder | 4);
    KINOMTL_EXPECT(discrete_problem.empty(), "discrete.caf is written: " + discrete_problem);
    const Read discrete = expect_read(dir / "discrete.caf", 2400, 48000, 2, 4);
    KINOMTL_EXPECT(discrete.samples == first_channels(four, 4, 2),
                   "discrete.caf reads as its first two channels");

    const std::vector<float> plain = signal(4, 2400, 48000, kInt16);
    const std::string plain_problem =
        write_file(dir / "plain.wav", pcm_settings(kAudioFileWAVEType, 48000, 4, 16, false, false),
                   plain, 4, 48000, kAudioChannelLayoutTag_DiscreteInOrder | 4);
    KINOMTL_EXPECT(plain_problem.empty(), "plain.wav is written: " + plain_problem);
    const Read plain_read = expect_read(dir / "plain.wav", 2400, 48000, 2, 4);
    KINOMTL_EXPECT(plain_read.samples == first_channels(plain, 4, 2),
                   "plain.wav reads as its first two channels");
}

// MP3 by hand: 40 frames of 1152 samples; with a LAME header, less its delay and padding; 200
// frames at a variable bit rate with no header to say so, which AVFoundation, unless asked for
// precise timing, takes for 6.312 s of 128 kbps from its first frames where it holds 4.8; the same
// samples on every read, which hold the burst.
void check_mp3(const fs::path& dir) {
    write_mp3(dir / "burst.mp3", 40, true, 10, false);
    write_mp3(dir / "lame.mp3", 40, true, 10, true);
    write_mp3(dir / "mono.mp3", 40, false, 10, false);
    write_mp3(dir / "variable.mp3", 200, true, 10, false, true);
    struct Expected {
        const char* name;
        std::int64_t frames;
        int channels;
    };
    for (const Expected& expected :
         {Expected{"burst.mp3", 46080, 2}, Expected{"lame.mp3", 40 * 1152 - 576 - 1000, 2},
          Expected{"mono.mp3", 46080, 1}, Expected{"variable.mp3", 200 * 1152, 2}}) {
        const fs::path path = dir / expected.name;
        const Read read =
            expect_read(path, expected.frames, 48000, expected.channels, expected.channels);
        const Read again = read_all(path);
        float peak = 0;
        for (const float sample : read.samples) {
            peak = std::max(peak, std::fabs(sample));
        }
        const std::int64_t shown = presented(path, 48000);
        std::print("{}: its track presents {} frames; peak {:.4f}\n", expected.name, shown, peak);
        KINOMTL_EXPECT(shown == expected.frames, std::string(expected.name) +
                                                     "'s track presents the frames its frames "
                                                     "and LAME header give");
        KINOMTL_EXPECT(again.samples == read.samples && peak > 0.01f,
                       std::string(expected.name) + " reads as the same burst each time");
    }
}

// The cap: ceil(max_seconds x rate) frames, the first frames of a whole read, all of them past
// the end, and the public wrapper's count.
void check_cap(const fs::path& dir) {
    const fs::path path = dir / "int16.wav";  // 4801 frames at 48 kHz
    const Read whole = read_all(path);
    struct Cap {
        double seconds;
        std::int64_t frames;
    };
    for (const Cap& cap :
         {Cap{0.0625, 3000}, Cap{0.0625 + 1.0 / 96000, 3001}, Cap{1e-9, 1}, Cap{10, 4801}}) {
        const media::AudioInfo info = media::probe_audio(path, cap.seconds);
        KINOMTL_EXPECT(info.frames == cap.frames,
                       std::format("a probe of {} s counts {} frames, not {}", cap.seconds,
                                   cap.frames, info.frames));
        std::vector<float> first(static_cast<std::size_t>(info.frames * 2));
        media::read_audio(path, info.frames, first);
        KINOMTL_EXPECT(
            std::equal(first.begin(), first.end(), whole.samples.begin()),
            std::format("a read of {} frames is not the first of a whole read", info.frames));
    }
    const media::AudioInfo aac = media::probe_audio(dir / "aac.m4a", 0.25);
    const Read aac_whole = read_all(dir / "aac.m4a");
    std::vector<float> aac_first(static_cast<std::size_t>(aac.frames * 2));
    media::read_audio(dir / "aac.m4a", aac.frames, aac_first);
    KINOMTL_EXPECT(aac.frames == 12000 &&
                       std::equal(aac_first.begin(), aac_first.end(), aac_whole.samples.begin()),
                   "a probe of aac.m4a capped at 0.25 s counts the first 12000 frames of a read");
    const AudioFileInfo file = audio_file_info(path, 0.0625);
    KINOMTL_EXPECT(file.frames == 3000 && file.sample_rate == 48000 && file.channels == 2 &&
                       file.stored_channels == 2,
                   "kinomtl::audio_file_info reads as the probe");
}

// Edits that run past the media, which AVAssetReader reads to the media's end without an error: by
// half a second, a file cut short, refused; by a tick of the movie's 600ths, as a muxer that rounds
// an edit's end up leaves it, read to the media's end.
void check_overruns(const fs::path& dir) {
    const fs::path longer = dir / "longer.mov";
    const std::string trim_problem = trim_movie(dir / "lossless16.m4a", longer, CMTimeMake(1, 20));
    KINOMTL_EXPECT(trim_problem.empty() && lengthen_edit(longer, 300),
                   "longer.mov is written with its edit lengthened: " + trim_problem);
    const std::string longer_refusal =
        test::thrown([&] { media::probe_audio(longer, kEverything); });
    std::print("an edit past the media: {}\n", longer_refusal);
    KINOMTL_EXPECT(longer_refusal.starts_with("the audio " + longer.string() + ": ") &&
                       longer_refusal.ends_with("s: the file is cut short"),
                   "an edit past the media is refused as a file cut short: " + longer_refusal);
    const std::int64_t promised = presented(longer, 44100);
    std::vector<float> all(static_cast<std::size_t>(std::max<std::int64_t>(promised, 1)));
    test::expect_refused([&] { media::read_audio(longer, promised, all); },
                         "a read to the end of an edit past the media", "the file is cut short");

    const fs::path tick = dir / "tick.mov";
    const std::string tick_problem = trim_movie(dir / "int16.wav", tick, CMTimeMake(1, 20));
    KINOMTL_EXPECT(tick_problem.empty() && lengthen_edit(tick, 1),
                   "tick.mov is written with its edit a tick longer: " + tick_problem);
    const Read whole = read_all(dir / "int16.wav");
    const Read ticked = expect_read(tick, 4801 - 2400, 48000, 2, 2);
    std::print("tick.mov: its track presents {} frames\n", presented(tick, 48000));
    KINOMTL_EXPECT(
        std::equal(ticked.samples.begin(), ticked.samples.end(), whole.samples.begin() + 2 * 2400),
        "tick.mov reads as int16.wav from the trim");
}

void check_refusals(const fs::path& dir) {
    const fs::path missing = dir / "missing.wav";
    test::expect_refused([&] { media::probe_audio(missing, 1); }, "a missing file",
                         "the audio " + missing.string() + " is not a file");
    test::expect_refused([&] { media::probe_audio(dir, 1); }, "a folder",
                         "the audio " + dir.string() + " is not a file");
    const fs::path text = dir / "text.wav";
    std::ofstream(text) << "not audio\n";
    const std::string text_refusal = test::thrown([&] { media::probe_audio(text, 1); });
    std::print("a file that is not audio: {}\n", text_refusal);
    KINOMTL_EXPECT(text_refusal.starts_with("the audio " + text.string() + ": "),
                   "a file that is not audio is refused: " + text_refusal);
    const fs::path video = dir / "video.mp4";
    const std::string video_problem = test::write_clip(video, test::even_clip(24000, 1000, 3));
    KINOMTL_EXPECT(video_problem.empty(), "video.mp4 is written: " + video_problem);
    test::expect_refused([&] { media::probe_audio(video, 1); }, "a video with no sound",
                         "the audio " + video.string() + ": it has no audio track");

    const fs::path empty = dir / "empty.wav";
    const std::string empty_problem = write_file(
        empty, pcm_settings(kAudioFileWAVEType, 48000, 2, 16, false, false), {}, 2, 48000);
    KINOMTL_EXPECT(empty_problem.empty(), "empty.wav is written: " + empty_problem);
    test::expect_refused([&] { media::probe_audio(empty, 1); }, "an empty track",
                         "the audio " + empty.string() + ": its audio track holds no samples");

    const fs::path odd = dir / "odd.caf";
    const std::string odd_problem =
        write_file(odd, pcm_settings(kAudioFileCAFType, 8000.5, 1, 32, true, false),
                   signal(1, 800, 8000.5, 0), 1, 8000.5);
    KINOMTL_EXPECT(odd_problem.empty(), "odd.caf is written: " + odd_problem);
    test::expect_refused([&] { media::probe_audio(odd, 1); }, "8000.5 Hz",
                         "its sample rate, 8000.5 Hz, is not a positive whole number of Hz");

    // The media data cut a third of the way in: AVAssetReader fails on it.
    const fs::path cut = dir / "cut.m4a";
    const std::string cut_problem =
        write_track(cut, AVFileTypeAppleM4A, aac_settings(kAudioFormatMPEG4AAC, 48000, 2),
                    signal(2, 48000, 48000, 0), 2, 48000, 0, true);
    KINOMTL_EXPECT(cut_problem.empty() && test::cut_short(cut),
                   "cut.m4a is written with its index first and cut short: " + cut_problem);
    const std::string cut_refusal = test::thrown([&] { media::probe_audio(cut, kEverything); });
    std::print("media data cut short: {}\n", cut_refusal);
    KINOMTL_EXPECT(cut_refusal.starts_with("the audio " + cut.string() + ": ") &&
                       (cut_refusal.contains("reading its samples failed after") ||
                        cut_refusal.contains("the file is cut short")),
                   "media data cut short is refused as such: " + cut_refusal);

    const fs::path wav = dir / "int16.wav";  // 4801 stereo frames
    for (const double seconds : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN()}) {
        test::expect_refused([&] { media::probe_audio(wav, seconds); },
                             std::format("a probe of {} s", seconds), "counts no frames");
    }
    std::vector<float> none;
    test::expect_refused([&] { media::read_audio(wav, 0, none); }, "a read of no frames",
                         "0 frames is no audio to read");
    std::vector<float> more(2 * 4802);
    test::expect_refused([&] { media::read_audio(wav, 4802, more); },
                         "a read of more frames than the file holds",
                         "it holds 4801 frames, fewer than the 4802 asked for");
    std::vector<float> odd_size(2 * 100 + 1);
    test::expect_refused([&] { media::read_audio(wav, 100, odd_size); },
                         "a read into the wrong size", "take 200 floats, not 201");
    std::vector<float> place(2);
    test::expect_refused([&] { media::read_audio(missing, 1, place); }, "a read of a missing file",
                         "the audio " + missing.string() + " is not a file");
}

}  // namespace

int main() {
    return test::run("audio_reader", [] {
        const test::TemporaryDirectory dir;
        runtime::Gpu gpu;
        @autoreleasepool {
            check_pcm(dir.path);
            check_lossless(dir.path);
            check_aac(dir.path);
            check_movies(gpu, dir.path);
            check_channels(dir.path);
            check_mp3(dir.path);
            check_cap(dir.path);
            check_overruns(dir.path);
            check_refusals(dir.path);
        }
    });
}
