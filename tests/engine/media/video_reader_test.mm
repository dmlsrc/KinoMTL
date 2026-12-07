// The reference video reader (media/video_reader.hpp), its frames read through the reference
// kernel (kernels/image.hpp) at their own size, which gives back each code as 2 x / 255 - 1. Three
// flat grays written by KinoMTL's own SDR writer, 10-bit HEVC as generated references are, read
// back as three frames, each code within 3 of what went in and each frame's mean within 1, and then
// the end: the decoder's codes, where CoreImage's display curve would move these grays up by 7 to
// 11 codes. A clip tagged with a quarter turn, as a phone records portrait video, reads turned,
// each quadrant where a viewer shows it; and a clip the HDR writer tags BT.2020 HLG, a missing file
// and a file that is not a video are refused by message.
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include <unistd.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <print>
#include <string>
#include <vector>

#include "engine/kernels/hdr.hpp"
#include "engine/kernels/image.hpp"
#include "engine/media/video_reader.hpp"
#include "engine/media/video_writer.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/pixel_buffer.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;

constexpr int kSide = 64;
// AVFoundation dithers the 10-bit stream into 8-bit BGRA: a flat frame spreads over a few codes
// around what went in, its mean on it.
constexpr int kTolerance = 3;
constexpr double kMeanTolerance = 1.0;
constexpr std::array<double, 3> kGrays = {0.2, 0.45, 0.7};

// A frame's codes, [height][width][3], as the reference kernel gives them back at the frame's own
// size: round((x + 1) / 2 * 255) of each 2 x / 255 - 1.
std::vector<int> frame_codes(runtime::Gpu& gpu, const kernels::ImageKernels& kernels,
                             const runtime::Texture& frame) {
    const int width = static_cast<int>(frame.width());
    const int height = static_cast<int>(frame.height());
    const std::size_t count =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3;
    runtime::Buffer out = gpu.new_buffer(count * 2, runtime::Storage::shared,
                                         runtime::Residency::activations, "reader test out");
    runtime::CommandBuffer commands = gpu.begin("reader test");
    kernels::encode_reference_in(
        kernels, commands, frame, kernels::HdrWorking::logc3, kernels::ReferenceFit::pad,
        runtime::view(out, runtime::DType::f16, {height / 4, width / 4, 48}));
    gpu.wait(gpu.commit(commands));
    const auto patches = out.bytes().values<_Float16>();
    std::vector<int> codes(count);
    for (int r = 0; r < height; ++r) {
        for (int c = 0; c < width; ++c) {
            for (int k = 0; k < 3; ++k) {
                const std::size_t patch = static_cast<std::size_t>((r / 4) * (width / 4) + c / 4);
                const double x = static_cast<double>(
                    patches[patch * 48 + static_cast<std::size_t>(k * 16 + (c % 4) * 4 + r % 4)]);
                codes[static_cast<std::size_t>((r * width + c) * 3 + k)] =
                    static_cast<int>(std::lround((x + 1.0) / 2.0 * 255.0));
            }
        }
    }
    return codes;
}

// Flat frames through KinoMTL's own writer, one per gray, BT.709, or tagged HLG with `hlg`.
void write_grays(runtime::Gpu& gpu, const fs::path& path, bool hlg) {
    const std::size_t frame = static_cast<std::size_t>(kSide) * kSide * 3;
    runtime::Buffer frames = gpu.new_buffer(frame * kGrays.size() * 2, runtime::Storage::shared,
                                            runtime::Residency::activations, "reader test frames");
    for (std::size_t f = 0; f < kGrays.size(); ++f) {
        for (std::size_t i = 0; i < frame; ++i) {
            frames.bytes().store<_Float16>(f * frame + i,
                                           static_cast<_Float16>(2.0 * kGrays[f] - 1.0));
        }
    }
    media::VideoWriter writer(gpu, path, nullptr, kSide, kSide, {24, 1}, nullptr,
                              media::kDefaultVideoQuality,
                              hlg ? std::optional(kernels::HdrWorking::acescct) : std::nullopt);
    writer.append(runtime::view(frames, runtime::DType::f16,
                                {static_cast<std::int64_t>(kGrays.size()), kSide, kSide, 3}));
    writer.finish();
}

// One BGRA frame, 64 wide and 32 high, of four flat quadrants, through AVAssetWriter's HEVC
// encoder tagged BT.709, with the track turned a quarter clockwise as a phone records portrait
// video: the transform (0, 1, -1, 0) moved right by the stored height. Empty, or what failed.
std::string write_turned(const fs::path& path, const std::array<std::uint8_t, 4>& quadrants) {
    constexpr int kWidth = 64;
    constexpr int kHeight = 32;
    std::vector<std::uint8_t> bgra;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const std::uint8_t gray = quadrants[static_cast<std::size_t>((y < kHeight / 2 ? 0 : 2) +
                                                                         (x < kWidth / 2 ? 0 : 1))];
            bgra.insert(bgra.end(), {gray, gray, gray, 255});
        }
    }
    const auto pixels = test::bgra_pixel_buffer(kWidth, kHeight, bgra);
    std::string problem;
    @autoreleasepool {
        NSError* error = nil;
        AVAssetWriter* writer =
            [[AVAssetWriter alloc] initWithURL:[NSURL fileURLWithPath:@(path.c_str())]
                                      fileType:AVFileTypeMPEG4
                                         error:&error];
        AVAssetWriterInput* input = [AVAssetWriterInput
            assetWriterInputWithMediaType:AVMediaTypeVideo
                           outputSettings:@{
                               AVVideoCodecKey : AVVideoCodecTypeHEVC,
                               AVVideoWidthKey : @(kWidth),
                               AVVideoHeightKey : @(kHeight),
                               AVVideoColorPropertiesKey : @{
                                   AVVideoColorPrimariesKey : AVVideoColorPrimaries_ITU_R_709_2,
                                   AVVideoTransferFunctionKey : AVVideoTransferFunction_ITU_R_709_2,
                                   AVVideoYCbCrMatrixKey : AVVideoYCbCrMatrix_ITU_R_709_2,
                               },
                           }];
        input.transform = CGAffineTransformMake(0, 1, -1, 0, kHeight, 0);
        input.expectsMediaDataInRealTime = NO;
        AVAssetWriterInputPixelBufferAdaptor* adaptor = [AVAssetWriterInputPixelBufferAdaptor
            assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input
                                       sourcePixelBufferAttributes:nil];
        if (writer == nil || ![writer canAddInput:input]) {
            problem = "AVAssetWriter cannot write the turned clip";
        } else {
            [writer addInput:input];
            [writer startWriting];
            [writer startSessionAtSourceTime:kCMTimeZero];
            for (int wait = 0; !input.readyForMoreMediaData && wait < 1000; ++wait) {
                usleep(1000);
            }
            if (![adaptor appendPixelBuffer:pixels.get() withPresentationTime:kCMTimeZero]) {
                problem = "the turned frame was not taken";
            }
            [input markAsFinished];
            [writer endSessionAtSourceTime:CMTimeMake(1, 24)];
            dispatch_semaphore_t done = dispatch_semaphore_create(0);
            [writer finishWritingWithCompletionHandler:^{
              dispatch_semaphore_signal(done);
            }];
            if (dispatch_semaphore_wait(done,
                                        dispatch_time(DISPATCH_TIME_NOW, 30 * NSEC_PER_SEC)) != 0 ||
                writer.status != AVAssetWriterStatusCompleted) {
                problem = "the turned clip did not finish";
            }
        }
    }
    return problem;
}

void check_grays(runtime::Gpu& gpu, const kernels::ImageKernels& kernels, const fs::path& dir) {
    const fs::path path = dir / "grays.mp4";
    write_grays(gpu, path, false);
    media::VideoReader reader(gpu, path);
    for (std::size_t f = 0; f < kGrays.size(); ++f) {
        const runtime::Texture frame = reader.next();
        KINOMTL_EXPECT(frame.valid() && frame.width() == kSide && frame.height() == kSide &&
                           frame.format() == runtime::PlaneFormat::rgba8_uint,
                       "gray " + std::to_string(f) + " reads as a 64x64 frame of BGRA codes");
        if (!frame.valid()) {
            return;
        }
        const int expected = static_cast<int>(std::lround(kGrays[f] * 255.0));
        int low = 255;
        int high = 0;
        double sum = 0.0;
        const std::vector<int> codes = frame_codes(gpu, kernels, frame);
        for (const int code : codes) {
            low = std::min(low, code);
            high = std::max(high, code);
            sum += code;
        }
        const double mean = sum / static_cast<double>(codes.size());
        std::print("gray {:d}: codes {:d} to {:d}, mean {:.2f}, written as {:d}\n", f, low, high,
                   mean, expected);
        KINOMTL_EXPECT(expected - low <= kTolerance && high - expected <= kTolerance &&
                           std::fabs(mean - expected) <= kMeanTolerance,
                       "gray " + std::to_string(f) + ": every code within " +
                           std::to_string(kTolerance) + " of " + std::to_string(expected) +
                           " and the mean within 1, not " + std::to_string(low) + " to " +
                           std::to_string(high) + ", mean " + std::to_string(mean));
    }
    KINOMTL_EXPECT(!reader.next().valid() && !reader.next().valid() && reader.frames() == 3,
                   "the three frames and then the end, which stays the end");
}

void check_turned(runtime::Gpu& gpu, const kernels::ImageKernels& kernels, const fs::path& dir) {
    // Stored: 40 top left, 100 top right, 160 bottom left, 220 bottom right.
    const fs::path path = dir / "turned.mp4";
    const std::string problem = write_turned(path, {40, 100, 160, 220});
    KINOMTL_EXPECT(problem.empty(), "the turned clip is written: " + problem);
    if (!problem.empty()) {
        return;
    }
    media::VideoReader reader(gpu, path);
    const runtime::Texture frame = reader.next();
    KINOMTL_EXPECT(frame.valid() && frame.width() == 32 && frame.height() == 64,
                   "a 64x32 clip turned a quarter reads 32 wide and 64 high");
    if (!frame.valid() || frame.width() != 32 || frame.height() != 64) {
        return;
    }
    const std::vector<int> codes = frame_codes(gpu, kernels, frame);
    const auto at = [&](int x, int y) { return codes[static_cast<std::size_t>((y * 32 + x) * 3)]; };
    // Turned clockwise: the stored bottom left shows top left, the top left top right, the bottom
    // right bottom left and the top right bottom right.
    const bool placed = std::abs(at(8, 16) - 160) <= 3 && std::abs(at(24, 16) - 40) <= 3 &&
                        std::abs(at(8, 48) - 220) <= 3 && std::abs(at(24, 48) - 100) <= 3;
    KINOMTL_EXPECT(placed, "each quadrant where a viewer shows it: " + std::to_string(at(8, 16)) +
                               ", " + std::to_string(at(24, 16)) + ", " +
                               std::to_string(at(8, 48)) + ", " + std::to_string(at(24, 48)) +
                               " for 160, 40, 220 and 100");
}

void check_refusals(runtime::Gpu& gpu, const fs::path& dir) {
    const fs::path hlg = dir / "hlg.mp4";
    write_grays(gpu, hlg, true);
    test::expect_refused([&] { media::VideoReader reader(gpu, hlg); }, "an HLG clip",
                         "its video track is tagged with BT.2020 primaries; a reference video "
                         "must be SDR Rec.709");
    const fs::path missing = dir / "missing.mp4";
    test::expect_refused([&] { media::VideoReader reader(gpu, missing); }, "a missing file",
                         "the reference video " + missing.string() + " is not a file");
    const fs::path text = dir / "text.mp4";
    std::ofstream(text) << "not a video\n";
    test::expect_refused([&] { media::VideoReader reader(gpu, text); },
                         "a file that is not a video",
                         "the reference video " + text.string() + ": ");
}

}  // namespace

int main() {
    return test::run("video_reader", [] {
        test::TemporaryDirectory dir;
        runtime::Gpu gpu;
        const kernels::ImageKernels kernels(gpu);
        check_grays(gpu, kernels, dir.path);
        check_turned(gpu, kernels, dir.path);
        check_refusals(gpu, dir.path);
    });
}
