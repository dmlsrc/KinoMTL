// The video writer's media contract. Presentation times are each frame's exact rational position
// in 24000ths of a second, rounded half to even. Four flat patches, red, green, blue and 50%
// gray, written as 24 frames of 256x128 at 24 fps in two appends, give an MP4 that appears only
// when finished: HEVC on a 24000 track and movie timescale, tagged BT.709 (primaries, transfer
// and matrix) with chroma sited left, video range and 10 bits. AVAssetReader decodes it into
// native x420 planes, 24 frames at the exact times, each patch within a few codes of its BT.709
// video-range code after the lossy encode. With an audio track a little longer than the video, as
// a generated clip's is, the file holds Apple Lossless stereo at 48 kHz lasting exactly as long as
// the video, whose samples decode within the 24-bit hint's quantization of what went in, each
// channel in its place, and the writer lets go of the samples' memory once finished. In an HDR
// run's HLG mode, the patches at half strength as ACEScct codes give a track tagged BT.2020
// primaries, HLG transfer and BT.2020 matrix, chroma sited left and 10 bits, whose patches decode
// within a few codes of what the HLG kernel writes for the frame. A writer destroyed unfinished
// leaves nothing, and one aimed at an existing file is refused and leaves it alone.
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include <unistd.h>
#include <array>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numbers>
#include <print>
#include <string>
#include <vector>

#include "engine/kernels/hdr.hpp"
#include "engine/media/audio_samples.hpp"
#include "engine/media/video_writer.hpp"
#include "engine/runtime/core_foundation.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/frame_rate.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/pixel_buffer.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;

constexpr int kWidth = 256;
constexpr int kHeight = 128;
constexpr int kFrames = 24;
// HEVC at quality 0.65 keeps a flat patch's center within a few codes of what went in.
constexpr int kTolerance = 2;

const std::array<std::array<float, 3>, 4> kBands = {
    {{1, -1, -1}, {-1, 1, -1}, {-1, -1, 1}, {0, 0, 0}}};
const std::array<std::array<int, 3>, 4> kExpected = {
    {{250, 409, 960}, {691, 167, 105}, {127, 960, 471}, {502, 512, 512}}};
const std::array<const char*, 4> kNames = {"red", "green", "blue", "gray"};

void check_frame_ticks() {
    const FrameRate film{24, 1};
    const FrameRate ntsc_film{24000, 1001};
    const FrameRate ntsc{30000, 1001};
    const FrameRate fast{48000, 1};
    KINOMTL_EXPECT(media::frame_ticks(0, film) == 0 && media::frame_ticks(7, film) == 7000,
                   "24 fps: 1000 ticks a frame");
    KINOMTL_EXPECT(media::frame_ticks(100000, ntsc_film) == 100100000,
                   "24000/1001 fps: 1001 ticks a frame, exactly, however long the run");
    KINOMTL_EXPECT(media::frame_ticks(1, ntsc) == 801 && media::frame_ticks(2, ntsc) == 1602 &&
                       media::frame_ticks(5, ntsc) == 4004,
                   "30000/1001 fps: 800.8 ticks a frame, each frame's time rounded once");
    KINOMTL_EXPECT(media::frame_ticks(1, fast) == 0 && media::frame_ticks(3, fast) == 2 &&
                       media::frame_ticks(5, fast) == 2,
                   "an exact half rounds to even");
    try {
        media::frame_ticks(1, {0, 1});
        KINOMTL_EXPECT(false, "a zero frame rate was accepted");
    } catch (const Error&) {
    }
}

// The patches' frames, [kFrames, kHeight, kWidth, 3] in the decoder's [-1, 1], each value times
// `strength`.
runtime::Buffer patch_frames(runtime::Gpu& gpu, float strength = 1.0f) {
    const auto count = static_cast<std::size_t>(kFrames) * kHeight * kWidth * 3;
    runtime::Buffer buffer = gpu.new_buffer(count * sizeof(_Float16), runtime::Storage::shared,
                                            runtime::Residency::activations, "patch frames");
    std::size_t index = 0;
    for (int frame = 0; frame < kFrames; ++frame) {
        for (int y = 0; y < kHeight; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                for (int channel = 0; channel < 3; ++channel) {
                    buffer.bytes().store<_Float16>(
                        index++,
                        static_cast<_Float16>(strength * kBands[x / (kWidth / 4)][channel]));
                }
            }
        }
    }
    return buffer;
}

runtime::TensorView frames_view(const runtime::Buffer& buffer, int first, int count) {
    const std::size_t frame_bytes = static_cast<std::size_t>(kHeight) * kWidth * 3 * 2;
    return runtime::view(buffer, runtime::DType::f16, {count, kHeight, kWidth, 3},
                         static_cast<std::size_t>(first) * frame_bytes);
}

bool equal_extension(CMFormatDescriptionRef description, CFStringRef key, CFTypeRef value) {
    const CFTypeRef found = CMFormatDescriptionGetExtension(description, key);
    return found != nullptr && CFEqual(found, value);
}

// The asset's one video track, or nil.
AVAssetTrack* video_track(AVURLAsset* asset) {
    __block NSArray<AVAssetTrack*>* tracks = nil;
    dispatch_semaphore_t loaded = dispatch_semaphore_create(0);
    [asset loadTracksWithMediaType:AVMediaTypeVideo
                 completionHandler:^(NSArray<AVAssetTrack*>* found, NSError*) {
                   tracks = found;
                   dispatch_semaphore_signal(loaded);
                 }];
    dispatch_semaphore_wait(loaded, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC));
    return tracks.count == 1 ? tracks.firstObject : nil;
}

int bits_per_component(CMFormatDescriptionRef description) {
    const CFTypeRef bits = CMFormatDescriptionGetExtension(
        description, kCMFormatDescriptionExtension_BitsPerComponent);
    int bit_depth = 0;
    if (bits != nullptr && CFGetTypeID(bits) == CFNumberGetTypeID()) {
        CFNumberGetValue(static_cast<CFNumberRef>(bits), kCFNumberIntType, &bit_depth);
    }
    return bit_depth;
}

void check_file(const fs::path& path) {
    NSURL* url = [NSURL fileURLWithPath:@(path.c_str())];
    AVURLAsset* asset = [AVURLAsset URLAssetWithURL:url options:nil];
    AVAssetTrack* track = video_track(asset);
    KINOMTL_EXPECT(track != nil, "the file has one video track");
    if (track == nil) {
        return;
    }
    std::print("track timescale {:d}, movie timescale {:d}\n", track.naturalTimeScale,
               track.timeRange.duration.timescale);
    KINOMTL_EXPECT(track.naturalTimeScale == media::kVideoTimescale,
                   "the track keeps the 24000 timescale its frame times count in");
    KINOMTL_EXPECT(track.timeRange.duration.timescale == media::kVideoTimescale,
                   "the movie counts in the same 24000 timescale");

    const auto description = (__bridge CMFormatDescriptionRef)track.formatDescriptions.firstObject;
    const CMVideoDimensions dimensions = CMVideoFormatDescriptionGetDimensions(description);
    const CFTypeRef full_range =
        CMFormatDescriptionGetExtension(description, kCMFormatDescriptionExtension_FullRangeVideo);
    const int bit_depth = bits_per_component(description);
    std::print(
        "track: {:d}x{:d}, codec {}, bits {:d}, full range {}\n", dimensions.width,
        dimensions.height,
        CMFormatDescriptionGetMediaSubType(description) == kCMVideoCodecType_HEVC ? "HEVC"
                                                                                  : "other",
        bit_depth,
        full_range == nullptr ? "absent" : (CFEqual(full_range, kCFBooleanTrue) ? "yes" : "no"));
    KINOMTL_EXPECT(CMFormatDescriptionGetMediaSubType(description) == kCMVideoCodecType_HEVC &&
                       dimensions.width == kWidth && dimensions.height == kHeight,
                   "the track is HEVC at 256x128");
    KINOMTL_EXPECT(equal_extension(description, kCMFormatDescriptionExtension_ColorPrimaries,
                                   kCMFormatDescriptionColorPrimaries_ITU_R_709_2) &&
                       equal_extension(description, kCMFormatDescriptionExtension_TransferFunction,
                                       kCMFormatDescriptionTransferFunction_ITU_R_709_2) &&
                       equal_extension(description, kCMFormatDescriptionExtension_YCbCrMatrix,
                                       kCMFormatDescriptionYCbCrMatrix_ITU_R_709_2),
                   "the track is tagged BT.709 primaries, transfer and matrix");
    KINOMTL_EXPECT(
        equal_extension(description, kCMFormatDescriptionExtension_ChromaLocationTopField,
                        kCMFormatDescriptionChromaLocation_Left),
        "the track's chroma is tagged as sited left");
    KINOMTL_EXPECT(full_range == nullptr || CFEqual(full_range, kCFBooleanFalse),
                   "the track is video range");
    KINOMTL_EXPECT(bit_depth == 10, "the track is 10 bits");

    NSError* error = nil;
    AVAssetReader* reader = [[AVAssetReader alloc] initWithAsset:asset error:&error];
    KINOMTL_EXPECT(reader != nil, "an AVAssetReader can read the file");
    AVAssetReaderTrackOutput* output = [AVAssetReaderTrackOutput
        assetReaderTrackOutputWithTrack:track
                         outputSettings:@{
                             (__bridge NSString*)kCVPixelBufferPixelFormatTypeKey :
                                 @(kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange),
                         }];
    output.alwaysCopiesSampleData = NO;
    [reader addOutput:output];
    KINOMTL_EXPECT([reader startReading], "the reader starts");
    int frames = 0;
    bool times_exact = true;
    int worst = 0;
    while (CMSampleBufferRef sample = [output copyNextSampleBuffer]) {
        const CMTime time = CMSampleBufferGetPresentationTimeStamp(sample);
        times_exact =
            times_exact && CMTimeCompare(time, CMTimeMake(media::frame_ticks(frames, {24, 1}),
                                                          media::kVideoTimescale)) == 0;
        CVImageBufferRef image = CMSampleBufferGetImageBuffer(sample);
        const test::LockedPixelBuffer locked(image);
        for (int band = 0; band < 4; ++band) {
            const int x = band * (kWidth / 4) + kWidth / 8;  // the patch's center
            const runtime::HostBytes luma_row = locked.row(0, kHeight / 2);
            const runtime::HostBytes chroma_row = locked.row(1, kHeight / 4);
            const std::array<int, 3> codes = {
                luma_row.load<std::uint16_t>(static_cast<std::size_t>(x)) >> 6,
                chroma_row.load<std::uint16_t>(static_cast<std::size_t>(x)) >> 6,
                chroma_row.load<std::uint16_t>(static_cast<std::size_t>(x + 1)) >> 6};
            for (int component = 0; component < 3; ++component) {
                worst = std::max(worst, std::abs(codes[component] - kExpected[band][component]));
            }
            if (frames == 0) {
                std::print("frame 0, {}: Y {:d}, Cb {:d}, Cr {:d}\n", kNames[band], codes[0],
                           codes[1], codes[2]);
            }
        }
        CFRelease(sample);
        ++frames;
    }
    std::print("decoded {:d} frames, worst patch difference {:d} codes\n", frames, worst);
    KINOMTL_EXPECT(reader.status == AVAssetReaderStatusCompleted, "the whole file decodes");
    KINOMTL_EXPECT(frames == kFrames, "the file holds 24 frames");
    KINOMTL_EXPECT(times_exact, "frame i is at i / 24 s exactly");
    KINOMTL_EXPECT(worst <= kTolerance, "a patch decodes more than 2 codes from its BT.709 code");
}

void check_writer(runtime::Gpu& gpu, const fs::path& directory) {
    const runtime::Buffer frames = patch_frames(gpu);
    const fs::path path = directory / "patches.mp4";
    {
        media::VideoWriter writer(gpu, path, nullptr, kWidth, kHeight, {24, 1});
        writer.append(frames_view(frames, 0, 10));
        writer.append(frames_view(frames, 10, kFrames - 10));
        KINOMTL_EXPECT(!fs::exists(path), "an unfinished file is not at its path");
        writer.finish();
        KINOMTL_EXPECT(writer.frames() == kFrames, "the writer counted 24 frames");
    }
    KINOMTL_EXPECT(fs::exists(path), "a finished file is at its path");
    check_file(path);
}

void check_hlg_writer(runtime::Gpu& gpu, const fs::path& directory) {
    constexpr int kHlgFrames = 8;
    const runtime::Buffer frames = patch_frames(gpu, 0.5f);
    const fs::path path = directory / "hlg.mp4";
    {
        media::VideoWriter writer(gpu, path, nullptr, kWidth, kHeight, {24, 1}, nullptr,
                                  media::kDefaultVideoQuality, kernels::HdrWorking::acescct);
        writer.append(frames_view(frames, 0, kHlgFrames));
        writer.finish();
    }
    // What the HLG kernel writes for a frame, every frame being the same.
    const runtime::Released<CVPixelBufferRef> pixels = test::x420_pixel_buffer(kWidth, kHeight);
    {
        const kernels::HdrKernels hdr(gpu);
        const runtime::Texture luma =
            gpu.plane_texture(pixels.get(), 0, runtime::PlaneFormat::r16_uint, "expected luma");
        const runtime::Texture chroma =
            gpu.plane_texture(pixels.get(), 1, runtime::PlaneFormat::rg16_uint, "expected chroma");
        runtime::CommandBuffer commands = gpu.begin("expected hlg");
        kernels::encode_hdr_hlg(hdr, commands,
                                runtime::view(frames, runtime::DType::f16, {kHeight, kWidth, 3}),
                                kernels::HdrWorking::acescct, luma, chroma);
        gpu.wait(gpu.commit(commands));
    }
    const test::X420Codes expected = test::read_x420(pixels.get(), kWidth, kHeight);

    NSURL* url = [NSURL fileURLWithPath:@(path.c_str())];
    AVURLAsset* asset = [AVURLAsset URLAssetWithURL:url options:nil];
    AVAssetTrack* track = video_track(asset);
    KINOMTL_EXPECT(track != nil, "the HLG file has one video track");
    if (track == nil) {
        return;
    }
    const auto description = (__bridge CMFormatDescriptionRef)track.formatDescriptions.firstObject;
    KINOMTL_EXPECT(equal_extension(description, kCMFormatDescriptionExtension_ColorPrimaries,
                                   kCMFormatDescriptionColorPrimaries_ITU_R_2020) &&
                       equal_extension(description, kCMFormatDescriptionExtension_TransferFunction,
                                       kCMFormatDescriptionTransferFunction_ITU_R_2100_HLG) &&
                       equal_extension(description, kCMFormatDescriptionExtension_YCbCrMatrix,
                                       kCMFormatDescriptionYCbCrMatrix_ITU_R_2020),
                   "the HLG track is tagged BT.2020 primaries, HLG transfer and BT.2020 matrix");
    KINOMTL_EXPECT(
        equal_extension(description, kCMFormatDescriptionExtension_ChromaLocationTopField,
                        kCMFormatDescriptionChromaLocation_Left) &&
            bits_per_component(description) == 10,
        "the HLG track's chroma is tagged as sited left, at 10 bits");

    NSError* error = nil;
    AVAssetReader* reader = [[AVAssetReader alloc] initWithAsset:asset error:&error];
    AVAssetReaderTrackOutput* output = [AVAssetReaderTrackOutput
        assetReaderTrackOutputWithTrack:track
                         outputSettings:@{
                             (__bridge NSString*)kCVPixelBufferPixelFormatTypeKey :
                                 @(kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange),
                         }];
    output.alwaysCopiesSampleData = NO;
    [reader addOutput:output];
    KINOMTL_EXPECT(reader != nil && [reader startReading], "the HLG file reads");
    int decoded = 0;
    int worst = 0;
    while (CMSampleBufferRef sample = [output copyNextSampleBuffer]) {
        const test::LockedPixelBuffer locked(CMSampleBufferGetImageBuffer(sample));
        for (int band = 0; band < 4; ++band) {
            const int x = band * (kWidth / 4) + kWidth / 8;  // the patch's center, even
            const runtime::HostBytes luma_row = locked.row(0, kHeight / 2);
            const runtime::HostBytes chroma_row = locked.row(1, kHeight / 4);
            const std::array<int, 3> codes = {
                luma_row.load<std::uint16_t>(static_cast<std::size_t>(x)) >> 6,
                chroma_row.load<std::uint16_t>(static_cast<std::size_t>(x)) >> 6,
                chroma_row.load<std::uint16_t>(static_cast<std::size_t>(x + 1)) >> 6};
            const std::size_t chroma_index =
                static_cast<std::size_t>((kHeight / 4) * (kWidth / 2) + x / 2);
            const std::array<int, 3> wanted = {
                expected.luma[static_cast<std::size_t>((kHeight / 2) * kWidth + x)],
                expected.cb[chroma_index], expected.cr[chroma_index]};
            for (int component = 0; component < 3; ++component) {
                worst = std::max(worst, std::abs(codes[component] - wanted[component]));
            }
            if (decoded == 0) {
                std::print("HLG frame 0, {}: Y {:d} Cb {:d} Cr {:d}, the kernel's {:d} {:d} {:d}\n",
                           kNames[band], codes[0], codes[1], codes[2], wanted[0], wanted[1],
                           wanted[2]);
            }
        }
        CFRelease(sample);
        ++decoded;
    }
    std::print("HLG: decoded {:d} frames, worst patch difference {:d} codes\n", decoded, worst);
    KINOMTL_EXPECT(decoded == kHlgFrames && reader.status == AVAssetReaderStatusCompleted,
                   "the whole HLG file decodes, every frame");
    KINOMTL_EXPECT(worst <= kTolerance,
                   "an HLG patch decodes within 2 codes of what the HLG kernel writes");
}

// One second of video with 1.05 s of audio: a 440 Hz sine at 0.5 on the left, 660 Hz at -0.25 on
// the right. The session ends with the video, so the audio track lasts 1 s too.
void check_writer_with_audio(runtime::Gpu& gpu, const fs::path& directory) {
    constexpr int kRate = 48000;
    constexpr std::int64_t kSamples = 50400;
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
    const runtime::Buffer frames = patch_frames(gpu);
    const fs::path path = directory / "with_audio.mp4";
    {
        const media::AudioSamples audio{memory, *memory, kSamples, 2, kRate};
        memory.reset();
        media::VideoWriter writer(gpu, path, nullptr, kWidth, kHeight, {24, 1}, &audio);
        writer.append(frames_view(frames, 0, kFrames));
        writer.finish();
    }
    // AVFoundation lets go of its sample buffers soon after the file finishes.
    for (int wait = 0; wait < 100 && !watch.expired(); ++wait) {
        @autoreleasepool {
            usleep(10000);
        }
    }
    KINOMTL_EXPECT(watch.expired(), "the writer still holds the samples after finishing");

    NSURL* url = [NSURL fileURLWithPath:@(path.c_str())];
    AVURLAsset* asset = [AVURLAsset URLAssetWithURL:url options:nil];
    __block NSArray<AVAssetTrack*>* audio_tracks = nil;
    __block NSArray<AVAssetTrack*>* video_tracks = nil;
    dispatch_semaphore_t loaded = dispatch_semaphore_create(0);
    [asset loadTracksWithMediaType:AVMediaTypeAudio
                 completionHandler:^(NSArray<AVAssetTrack*>* found, NSError*) {
                   audio_tracks = found;
                   dispatch_semaphore_signal(loaded);
                 }];
    dispatch_semaphore_wait(loaded, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC));
    [asset loadTracksWithMediaType:AVMediaTypeVideo
                 completionHandler:^(NSArray<AVAssetTrack*>* found, NSError*) {
                   video_tracks = found;
                   dispatch_semaphore_signal(loaded);
                 }];
    dispatch_semaphore_wait(loaded, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC));
    KINOMTL_EXPECT(audio_tracks.count == 1 && video_tracks.count == 1,
                   "the file has one audio and one video track");
    if (audio_tracks.count != 1 || video_tracks.count != 1) {
        return;
    }
    AVAssetTrack* track = audio_tracks.firstObject;
    const auto description =
        (__bridge CMAudioFormatDescriptionRef)track.formatDescriptions.firstObject;
    const AudioStreamBasicDescription* format =
        CMAudioFormatDescriptionGetStreamBasicDescription(description);
    const CMTime audio_duration = track.timeRange.duration;
    const CMTime video_duration = video_tracks.firstObject.timeRange.duration;
    std::print("audio track: {}, {:.0f} Hz, {:d} channels, source bits flag {:d}, {:.6f} s; video "
               "{:.6f} s; movie timescale {:d}\n",
               format->mFormatID == kAudioFormatAppleLossless ? "alac" : "other",
               format->mSampleRate, format->mChannelsPerFrame, format->mFormatFlags,
               CMTimeGetSeconds(audio_duration), CMTimeGetSeconds(video_duration),
               video_duration.timescale);
    KINOMTL_EXPECT(format->mFormatID == kAudioFormatAppleLossless && format->mSampleRate == kRate &&
                       format->mChannelsPerFrame == 2,
                   "the audio is Apple Lossless stereo at 48 kHz");
    KINOMTL_EXPECT(format->mFormatFlags == kAppleLosslessFormatFlag_24BitSourceData,
                   "the audio carries the 24-bit hint");
    KINOMTL_EXPECT(CMTimeCompare(audio_duration, CMTimeMake(1, 1)) == 0 &&
                       CMTimeCompare(video_duration, CMTimeMake(1, 1)) == 0,
                   "audio and video both last exactly one second");
    // A track's time range counts in the movie's timescale.
    KINOMTL_EXPECT(audio_duration.timescale == media::kVideoTimescale &&
                       video_duration.timescale == media::kVideoTimescale,
                   "the movie counts in the video's 24000 timescale");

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
    KINOMTL_EXPECT(reader.status == AVAssetReaderStatusCompleted && decoded == kRate,
                   "one second of audio decodes");
    // A 24-bit integer per sample: within half a step, 2^-24 of full scale; a swapped channel or
    // a sample out of place is off by the signal itself.
    KINOMTL_EXPECT(worst <= 1.0 / 8388608.0, "a decoded sample is not the one written");
}

std::vector<fs::path> entries(const fs::path& directory) {
    std::vector<fs::path> found;
    for (const fs::directory_entry& entry : fs::directory_iterator(directory)) {
        found.push_back(entry.path().filename());
    }
    std::sort(found.begin(), found.end());
    return found;
}

void check_unfinished_and_existing(runtime::Gpu& gpu, const fs::path& directory) {
    const runtime::Buffer frames = patch_frames(gpu);
    const std::vector<fs::path> before = entries(directory);
    {
        media::VideoWriter writer(gpu, directory / "cancelled.mp4", nullptr, kWidth, kHeight,
                                  {24, 1});
        writer.append(frames_view(frames, 0, 4));
    }
    KINOMTL_EXPECT(entries(directory) == before,
                   "a writer destroyed unfinished left something behind");

    const fs::path existing = directory / "existing.mp4";
    std::ofstream(existing) << "not a video";
    try {
        media::VideoWriter writer(gpu, existing, nullptr, kWidth, kHeight, {24, 1});
        KINOMTL_EXPECT(false, "a writer aimed at an existing file was made");
    } catch (const Error& error) {
        KINOMTL_EXPECT(std::string(error.what()).find("already exists") != std::string::npos,
                       "the refusal names the existing file");
    }
    std::ifstream contents(existing);
    std::string text;
    std::getline(contents, text);
    KINOMTL_EXPECT(text == "not a video", "the existing file was changed");
}

void check_short_audio_view(runtime::Gpu& gpu, const fs::path& directory) {
    const auto memory = std::make_shared<std::vector<float>>(64, 0.25f);
    const auto short_view = std::span(*memory).first(memory->size() - 1);
    const media::AudioSamples audio{memory, short_view, 32, 2, 48000};
    const auto before = entries(directory);
    try {
        media::VideoWriter writer(gpu, directory / "short_audio.mp4", nullptr, kWidth, kHeight,
                                  {24, 1}, &audio);
        KINOMTL_EXPECT(false, "a movie accepted an audio span missing the last channel sample");
    } catch (const Error& error) {
        KINOMTL_EXPECT(
            std::string(error.what()).find("audio track has no samples") != std::string::npos,
            "the movie refusal names the incomplete audio");
    }
    KINOMTL_EXPECT(entries(directory) == before,
                   "an incomplete audio span created an output or staging file");
}

}  // namespace

int main() {
    return kinomtl::test::run("video_writer", [] {
        check_frame_ticks();
        const test::TemporaryDirectory directory;
        runtime::Gpu gpu;
        @autoreleasepool {
            check_writer(gpu, directory.path);
            check_writer_with_audio(gpu, directory.path);
            check_hlg_writer(gpu, directory.path);
            check_unfinished_and_existing(gpu, directory.path);
            check_short_audio_view(gpu, directory.path);
        }
    });
}
