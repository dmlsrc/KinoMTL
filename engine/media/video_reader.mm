#include "engine/media/video_reader.hpp"

#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include <dispatch/dispatch.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include "engine/runtime/foundation.hpp"
#include "kinomtl/error.hpp"

#if !__has_feature(objc_arc)
#error "Objective-C++ files must be compiled with ARC"
#endif

namespace kinomtl::media {

namespace {

using runtime::describe;

// AVFoundation's loads of the track and the composition fail past this.
constexpr std::int64_t kLoadLimitSeconds = 30;

bool waited(dispatch_semaphore_t done) {
    return dispatch_semaphore_wait(
               done, dispatch_time(DISPATCH_TIME_NOW, kLoadLimitSeconds * NSEC_PER_SEC)) == 0;
}

// What a track's format description tags as HDR, which a reference may not be: BT.2020
// primaries or matrix, or an HLG or PQ transfer. Empty for an SDR track or one tagged nothing.
std::string hdr_tags(AVAssetTrack* track) {
    NSArray* descriptions = track.formatDescriptions;
    if (descriptions.count == 0) {
        return {};
    }
    const auto description = (__bridge CMFormatDescriptionRef)descriptions.firstObject;
    const auto tag = [&](CFStringRef key) -> NSString* {
        const CFPropertyListRef value = CMFormatDescriptionGetExtension(description, key);
        id object = (__bridge id)value;
        return [object isKindOfClass:[NSString class]] ? object : nil;
    };
    NSString* primaries = tag(kCMFormatDescriptionExtension_ColorPrimaries);
    NSString* transfer = tag(kCMFormatDescriptionExtension_TransferFunction);
    NSString* matrix = tag(kCMFormatDescriptionExtension_YCbCrMatrix);
    if ([primaries
            isEqualToString:(__bridge NSString*)kCMFormatDescriptionColorPrimaries_ITU_R_2020]) {
        return "BT.2020 primaries";
    }
    if ([transfer isEqualToString:(__bridge NSString*)
                                      kCMFormatDescriptionTransferFunction_ITU_R_2100_HLG]) {
        return "an HLG transfer";
    }
    if ([transfer isEqualToString:(__bridge NSString*)
                                      kCMFormatDescriptionTransferFunction_SMPTE_ST_2084_PQ]) {
        return "a PQ transfer";
    }
    if ([matrix isEqualToString:(__bridge NSString*)kCMFormatDescriptionYCbCrMatrix_ITU_R_2020]) {
        return "a BT.2020 matrix";
    }
    return {};
}

}  // namespace

struct VideoReader::Impl {
    explicit Impl(runtime::Gpu& gpu) : gpu(gpu) {}

    runtime::Gpu& gpu;
    std::filesystem::path path;
    AVAssetReader* reader = nil;
    AVAssetReaderVideoCompositionOutput* output = nil;
    std::int64_t frames = 0;
    bool ended = false;
};

VideoReader::VideoReader(runtime::Gpu& gpu, const std::filesystem::path& path)
    : impl_(std::make_unique<Impl>(gpu)) {
    Impl& s = *impl_;
    s.path = path;
    std::error_code error_code;
    if (!std::filesystem::is_regular_file(path, error_code)) {
        throw Error("the reference video " + path.string() + " is not a file");
    }
    std::string problem;
    @autoreleasepool {
        AVURLAsset* asset = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:@(path.c_str())]
                                                options:nil];
        __block NSArray<AVAssetTrack*>* tracks = nil;
        __block NSError* tracks_error = nil;
        dispatch_semaphore_t tracks_loaded = dispatch_semaphore_create(0);
        [asset loadTracksWithMediaType:AVMediaTypeVideo
                     completionHandler:^(NSArray<AVAssetTrack*>* loaded, NSError* error) {
                       tracks = loaded;
                       tracks_error = error;
                       dispatch_semaphore_signal(tracks_loaded);
                     }];
        AVAssetTrack* track = nil;
        if (!waited(tracks_loaded)) {
            problem = "AVFoundation did not load its tracks within " +
                      std::to_string(kLoadLimitSeconds) + " s";
        } else if (tracks == nil) {
            problem = "AVFoundation cannot read it: " + describe(tracks_error);
        } else if (tracks.count == 0) {
            problem = "it has no video track";
        } else {
            track = tracks.firstObject;
            const std::string tags = hdr_tags(track);
            if (!tags.empty()) {
                problem = "its video track is tagged with " + tags +
                          "; a reference video must be SDR Rec.709";
            }
        }
        __block AVVideoComposition* composition = nil;
        if (problem.empty()) {
            __block NSError* composition_error = nil;
            dispatch_semaphore_t composed = dispatch_semaphore_create(0);
            [AVVideoComposition
                videoCompositionWithPropertiesOfAsset:asset
                                    completionHandler:^(AVVideoComposition* made, NSError* error) {
                                      composition = made;
                                      composition_error = error;
                                      dispatch_semaphore_signal(composed);
                                    }];
            if (!waited(composed)) {
                problem = "AVFoundation did not compose it within " +
                          std::to_string(kLoadLimitSeconds) + " s";
            } else if (composition == nil) {
                problem = "AVFoundation cannot compose it: " + describe(composition_error);
            }
        }
        if (problem.empty()) {
            NSError* error = nil;
            s.reader = [[AVAssetReader alloc] initWithAsset:asset error:&error];
            NSDictionary* settings = @{
                (__bridge NSString*)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
                (__bridge NSString*)kCVPixelBufferIOSurfacePropertiesKey : @{},
                (__bridge NSString*)kCVPixelBufferMetalCompatibilityKey : @YES,
            };
            s.output = [[AVAssetReaderVideoCompositionOutput alloc] initWithVideoTracks:@[ track ]
                                                                          videoSettings:settings];
            if (s.reader == nil) {
                problem = "AVAssetReader refused it: " + describe(error);
            } else if (s.output == nil) {
                problem = "AVFoundation cannot make its BGRA decoder";
            } else {
                s.output.videoComposition = composition;
                s.output.alwaysCopiesSampleData = NO;
                if (![s.reader canAddOutput:s.output]) {
                    problem = "AVAssetReader cannot decode its frames to BGRA";
                } else {
                    [s.reader addOutput:s.output];
                    if (![s.reader startReading]) {
                        problem = "AVAssetReader cannot start: " + describe(s.reader.error);
                    }
                }
            }
        }
    }
    if (!problem.empty()) {
        throw Error("the reference video " + path.string() + ": " + problem);
    }
}

VideoReader::~VideoReader() {
    if (impl_ && impl_->reader != nil && impl_->reader.status == AVAssetReaderStatusReading) {
        [impl_->reader cancelReading];
    }
}

runtime::Texture VideoReader::next() {
    Impl& s = *impl_;
    if (s.ended) {
        return {};
    }
    std::string problem;
    runtime::Texture texture;
    @autoreleasepool {
        while (problem.empty() && !texture.valid() && !s.ended) {
            CMSampleBufferRef sample = [s.output copyNextSampleBuffer];
            if (sample == nullptr) {
                s.ended = true;
                if (s.reader.status == AVAssetReaderStatusFailed) {
                    problem = "decoding failed after " + std::to_string(s.frames) +
                              " frames: " + describe(s.reader.error);
                }
                break;
            }
            // A marker-only sample carries no image.
            CVImageBufferRef pixels = CMSampleBufferGetImageBuffer(sample);
            if (pixels != nullptr) {
                if (CVPixelBufferGetPixelFormatType(pixels) != kCVPixelFormatType_32BGRA) {
                    problem = "the decoder returned a frame that is not BGRA";
                } else {
                    try {
                        texture = s.gpu.plane_texture(pixels, 0, runtime::PlaneFormat::rgba8_uint,
                                                      "reference frame");
                    } catch (const Error& error) {
                        problem = error.what();
                    }
                }
            }
            CFRelease(sample);
        }
    }
    if (!problem.empty()) {
        s.ended = true;
        throw Error("the reference video " + s.path.string() + ": " + problem);
    }
    if (texture.valid()) {
        ++s.frames;
    }
    return texture;
}

std::int64_t VideoReader::frames() const noexcept { return impl_->frames; }

}  // namespace kinomtl::media
