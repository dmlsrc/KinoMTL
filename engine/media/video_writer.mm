#include "engine/media/video_writer.hpp"

#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <VideoToolbox/VideoToolbox.h>

#include <dispatch/dispatch.h>
#include <unistd.h>

#include <chrono>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <string>

#include "engine/kernels/hdr.hpp"
#include "engine/kernels/yuv.hpp"
#include "engine/media/audio_track.hpp"
#include "engine/runtime/foundation.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/frame_rate.hpp"
#include "kinomtl/staged_file.hpp"

namespace kinomtl::media {

namespace {

using runtime::describe;

constexpr auto kTakeLimit = std::chrono::seconds(30);  // no frame taken for this long fails

// A pixel buffer released however the frame's work ends.
struct PixelBuffer {
    CVPixelBufferRef ref = nullptr;
    PixelBuffer() = default;
    PixelBuffer(const PixelBuffer&) = delete;
    PixelBuffer& operator=(const PixelBuffer&) = delete;
    ~PixelBuffer() {
        if (ref != nullptr) {
            CVPixelBufferRelease(ref);
        }
    }
};

}  // namespace

std::int64_t frame_ticks(std::int64_t index, FrameRate rate) {
    if (rate.numerator <= 0 || rate.denominator <= 0) {
        throw Error("a frame rate must be positive, not " + std::to_string(rate.numerator) + "/" +
                    std::to_string(rate.denominator));
    }
    if (index < 0) {
        throw Error("frame " + std::to_string(index) + " has no presentation time");
    }
    const __int128 ticks = static_cast<__int128>(index) * kVideoTimescale * rate.denominator;
    const __int128 quotient = ticks / rate.numerator;
    const __int128 twice = 2 * (ticks % rate.numerator);
    const bool up = twice > rate.numerator || (twice == rate.numerator && (quotient & 1) != 0);
    const __int128 rounded = quotient + (up ? 1 : 0);
    if (rounded > std::numeric_limits<std::int64_t>::max()) {
        throw Error("frame " + std::to_string(index) + "'s time overflows the video timescale");
    }
    return static_cast<std::int64_t>(rounded);
}

struct VideoWriter::Impl {
    runtime::Gpu& gpu;
    kernels::YuvKernels kernels;
    std::optional<kernels::HdrWorking> hlg;
    std::optional<kernels::HdrKernels> hdr_kernels;  // with `hlg`
    std::optional<StagedFile> staged;
    std::int64_t width = 0;
    std::int64_t height = 0;
    FrameRate rate;
    AVAssetWriter* writer = nil;
    AVAssetWriterInput* input = nil;
    AVAssetWriterInputPixelBufferAdaptor* adaptor = nil;
    std::shared_ptr<AudioPump> audio;
    std::int64_t written = 0;
    bool finished = false;

    explicit Impl(runtime::Gpu& gpu_) : gpu(gpu_), kernels(gpu_) {}
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    // The audio pump is drained, then an unfinished file is cancelled and its partial removed
    // (StagedFile).
    ~Impl() {
        // Waits out a pull in progress; any later call returns at once. The pump stops first:
        // AVAssetWriter may not cancel while an input appends, and an append into a cancelled
        // writer crashes.
        drain_audio_track(audio);
        if (!finished) {
            @autoreleasepool {
                if (writer != nil && writer.status == AVAssetWriterStatusWriting) {
                    [writer cancelWriting];
                }
            }
        }
    }

    const std::filesystem::path& path() const { return staged->destination(); }

    [[noreturn]] void fail(const std::string& problem) const {
        throw Error(path().string() + ": " + problem);
    }

    // Waits until the encoder takes another frame.
    void wait_for_input() const {
        const auto start = std::chrono::steady_clock::now();
        while (!input.readyForMoreMediaData) {
            const AVAssetWriterStatus status = writer.status;
            if (status == AVAssetWriterStatusFailed || status == AVAssetWriterStatusCancelled) {
                std::string reason;
                @autoreleasepool {
                    reason = describe(writer.error);
                }
                fail("the encoder stopped: " + reason);
            }
            if (std::chrono::steady_clock::now() - start > kTakeLimit) {
                fail("the encoder took no frame for 30 s");
            }
            usleep(1000);
        }
    }
};

VideoWriter::VideoWriter(runtime::Gpu& gpu, const std::filesystem::path& path, Leftovers* leftovers,
                         std::int64_t width, std::int64_t height, FrameRate rate,
                         const AudioSamples* audio, double quality,
                         std::optional<kernels::HdrWorking> hlg)
    : impl_(std::make_unique<Impl>(gpu)) {
    Impl& s = *impl_;
    s.hlg = hlg;
    if (hlg) {
        s.hdr_kernels.emplace(gpu);
    }
    s.width = width;
    s.height = height;
    s.rate = rate;
    if (width <= 0 || height <= 0 || width % 2 != 0 || height % 2 != 0) {
        throw Error(path.string() + ": 4:2:0 video needs an even width and height, not " +
                    std::to_string(width) + "x" + std::to_string(height));
    }
    frame_ticks(0, rate);
    if (audio != nullptr && !holds_samples(*audio)) {
        throw Error(path.string() + ": the audio track has no samples");
    }
    s.staged.emplace(path, leftovers);
    // AVAssetWriter will not start over an existing file, so the empty partial that took the
    // name goes first; AVAssetWriter makes it again.
    std::filesystem::remove(s.staged->temporary());

    std::string problem;
    @autoreleasepool {
        NSError* error = nil;
        NSURL* url = [NSURL fileURLWithPath:@(s.staged->temporary().c_str())];
        s.writer = [[AVAssetWriter alloc] initWithURL:url fileType:AVFileTypeMPEG4 error:&error];
        if (s.writer == nil) {
            problem = "AVAssetWriter refused it: " + describe(error);
        } else {
            // The movie counts in the video's timescale as well. Left to itself, AVAssetWriter
            // takes 600, which rounds a 30000/1001 track's edit, or the audio's 48000 when there
            // is audio.
            s.writer.movieTimeScale = kVideoTimescale;
            NSDictionary* settings = @{
                AVVideoCodecKey : AVVideoCodecTypeHEVC,
                AVVideoWidthKey : @(width),
                AVVideoHeightKey : @(height),
                AVVideoCompressionPropertiesKey : @{
                    AVVideoProfileLevelKey :
                        (__bridge NSString*)kVTProfileLevel_HEVC_Main10_AutoLevel,
                    AVVideoQualityKey : @(quality),
                },
                AVVideoColorPropertiesKey : hlg
                    ? @{
                          AVVideoColorPrimariesKey : AVVideoColorPrimaries_ITU_R_2020,
                          AVVideoTransferFunctionKey : AVVideoTransferFunction_ITU_R_2100_HLG,
                          AVVideoYCbCrMatrixKey : AVVideoYCbCrMatrix_ITU_R_2020,
                      }
                    : @{
                          AVVideoColorPrimariesKey : AVVideoColorPrimaries_ITU_R_709_2,
                          AVVideoTransferFunctionKey : AVVideoTransferFunction_ITU_R_709_2,
                          AVVideoYCbCrMatrixKey : AVVideoYCbCrMatrix_ITU_R_709_2,
                      },
            };
            s.input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                                         outputSettings:settings];
            s.input.expectsMediaDataInRealTime = NO;
            // The track keeps the times' own timescale; AVAssetWriter's default of 600 would
            // round 30000/1001's frame times again.
            s.input.mediaTimeScale = kVideoTimescale;
            NSDictionary* attributes = @{
                (__bridge NSString*)kCVPixelBufferPixelFormatTypeKey :
                    @(kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange),
                (__bridge NSString*)kCVPixelBufferWidthKey : @(width),
                (__bridge NSString*)kCVPixelBufferHeightKey : @(height),
                (__bridge NSString*)kCVPixelBufferIOSurfacePropertiesKey : @{},
                (__bridge NSString*)kCVPixelBufferMetalCompatibilityKey : @YES,
            };
            s.adaptor = [AVAssetWriterInputPixelBufferAdaptor
                assetWriterInputPixelBufferAdaptorWithAssetWriterInput:s.input
                                           sourcePixelBufferAttributes:attributes];
            if (![s.writer canAddInput:s.input]) {
                problem = "AVAssetWriter cannot take an HEVC Main 10 input of " +
                          std::to_string(width) + "x" + std::to_string(height);
            } else {
                [s.writer addInput:s.input];
            }
        }
        if (problem.empty() && audio != nullptr) {
            s.audio = add_audio_track(s.writer, *audio, problem);
        }
        if (problem.empty()) {
            if (![s.writer startWriting]) {
                problem = "AVAssetWriter did not start: " + describe(s.writer.error);
            } else {
                [s.writer startSessionAtSourceTime:CMTimeMake(0, kVideoTimescale)];
                if (s.adaptor.pixelBufferPool == nullptr) {
                    problem = "AVAssetWriter made no pixel buffer pool";
                }
            }
        }
        if (problem.empty() && s.audio != nullptr) {
            // The writer's destructor drains the queue.
            start_audio_track(s.audio);
        }
    }
    if (!problem.empty()) {
        s.fail(problem);
    }
}

VideoWriter::~VideoWriter() = default;

std::int64_t VideoWriter::frames() const noexcept { return impl_->written; }

void VideoWriter::append(const runtime::TensorView& frames) {
    Impl& s = *impl_;
    if (s.finished) {
        s.fail("frames were appended after it was finished");
    }
    if (frames.dtype != runtime::DType::f16 || frames.rank != 4 || !frames.is_dense() ||
        frames.address == 0 || frames.dim(1) != s.height || frames.dim(2) != s.width ||
        frames.dim(3) != 3) {
        s.fail("frames must be dense F16 [n, " + std::to_string(s.height) + ", " +
               std::to_string(s.width) + ", 3], not " + frames.describe());
    }
    const std::int64_t extents[3] = {s.height, s.width, 3};
    const std::uint64_t frame_bytes = static_cast<std::uint64_t>(s.height * s.width * 3) * 2;
    for (std::int64_t index = 0; index < frames.dim(0); ++index) {
        s.wait_for_input();
        PixelBuffer pixels;
        const CVReturn made = CVPixelBufferPoolCreatePixelBuffer(
            kCFAllocatorDefault, s.adaptor.pixelBufferPool, &pixels.ref);
        if (made != kCVReturnSuccess || pixels.ref == nullptr) {
            s.fail("the writer's pool gave no pixel buffer (" + std::to_string(made) + ")");
        }
        // The buffer says what the kernel writes, so nothing downstream converts it.
        CVBufferSetAttachment(pixels.ref, kCVImageBufferColorPrimariesKey,
                              s.hlg ? kCVImageBufferColorPrimaries_ITU_R_2020
                                    : kCVImageBufferColorPrimaries_ITU_R_709_2,
                              kCVAttachmentMode_ShouldPropagate);
        CVBufferSetAttachment(pixels.ref, kCVImageBufferTransferFunctionKey,
                              s.hlg ? kCVImageBufferTransferFunction_ITU_R_2100_HLG
                                    : kCVImageBufferTransferFunction_ITU_R_709_2,
                              kCVAttachmentMode_ShouldPropagate);
        CVBufferSetAttachment(
            pixels.ref, kCVImageBufferYCbCrMatrixKey,
            s.hlg ? kCVImageBufferYCbCrMatrix_ITU_R_2020 : kCVImageBufferYCbCrMatrix_ITU_R_709_2,
            kCVAttachmentMode_ShouldPropagate);
        CVBufferSetAttachment(pixels.ref, kCVImageBufferChromaLocationTopFieldKey,
                              kCVImageBufferChromaLocation_Left, kCVAttachmentMode_ShouldPropagate);
        CVBufferSetAttachment(pixels.ref, kCVImageBufferChromaLocationBottomFieldKey,
                              kCVImageBufferChromaLocation_Left, kCVAttachmentMode_ShouldPropagate);
        {
            const std::uint64_t offset = static_cast<std::uint64_t>(index) * frame_bytes;
            const runtime::TensorView frame = runtime::TensorView::dense(
                runtime::DType::f16, extents, frames.address + offset,
                frames.host ? frames.host.subspan(offset, frame_bytes) : runtime::HostBytes{});
            const runtime::Texture luma =
                s.gpu.plane_texture(pixels.ref, 0, runtime::PlaneFormat::r16_uint, "video luma");
            const runtime::Texture chroma =
                s.gpu.plane_texture(pixels.ref, 1, runtime::PlaneFormat::rg16_uint, "video chroma");
            runtime::CommandBuffer commands =
                s.gpu.begin("video frame " + std::to_string(s.written));
            if (s.hlg) {
                kernels::encode_hdr_hlg(*s.hdr_kernels, commands, frame, *s.hlg, luma, chroma);
            } else {
                kernels::encode_rgb_to_x420(s.kernels, commands, frame, luma, chroma);
            }
            s.gpu.wait(s.gpu.commit(commands));
        }
        bool appended = false;
        std::string reason;
        @autoreleasepool {
            appended = [s.adaptor
                   appendPixelBuffer:pixels.ref
                withPresentationTime:CMTimeMake(frame_ticks(s.written, s.rate), kVideoTimescale)];
            if (!appended) {
                reason = describe(s.writer.error);
            }
        }
        if (!appended) {
            s.fail("the encoder refused frame " + std::to_string(s.written) + ": " + reason);
        }
        ++s.written;
    }
}

void VideoWriter::finish() {
    complete();
    impl_->staged->publish();
}

StagedFile& VideoWriter::staged() noexcept { return *impl_->staged; }

void VideoWriter::complete() {
    Impl& s = *impl_;
    if (s.finished) {
        s.fail("it was finished twice");
    }
    std::string problem;
    @autoreleasepool {
        [s.input markAsFinished];
        if (s.audio != nullptr) {
            problem = finish_audio_track(*s.audio, s.writer);
        }
        if (problem.empty()) {
            [s.writer
                endSessionAtSourceTime:CMTimeMake(frame_ticks(s.written, s.rate), kVideoTimescale)];
            dispatch_semaphore_t done = dispatch_semaphore_create(0);
            [s.writer finishWritingWithCompletionHandler:^{
              dispatch_semaphore_signal(done);
            }];
            if (dispatch_semaphore_wait(
                    done, dispatch_time(DISPATCH_TIME_NOW, kFinishLimitSeconds * NSEC_PER_SEC)) !=
                0) {
                problem =
                    "the file did not finish within " + std::to_string(kFinishLimitSeconds) + " s";
            } else if (s.writer.status != AVAssetWriterStatusCompleted) {
                problem = "the file did not finish: " + describe(s.writer.error);
            }
        }
    }
    if (!problem.empty()) {
        s.fail(problem);
    }
    s.finished = true;
}

}  // namespace kinomtl::media
