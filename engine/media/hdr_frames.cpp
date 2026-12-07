#include "engine/media/hdr_frames.hpp"

#include <CoreFoundation/CFBase.h>
#include <CoreFoundation/CFDictionary.h>
#include <CoreFoundation/CFNumber.h>
#include <CoreFoundation/CFString.h>
#include <CoreFoundation/CFURL.h>
#include <CoreGraphics/CGColorSpace.h>
#include <CoreGraphics/CGDataProvider.h>
#include <CoreGraphics/CGImage.h>
#include <ImageIO/CGImageDestination.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <mutex>
#include <span>
#include <string>
#include <system_error>

#include "engine/media/exr_file.hpp"
#include "engine/media/png_sequence.hpp"
#include "engine/runtime/autorelease_pool.hpp"
#include "engine/runtime/core_foundation.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::media {

namespace {

using runtime::Released;

constexpr std::int64_t kGroup = 8;  // frames converted together, their files written in parallel
constexpr double kHeicQuality = 0.95;

// What an EXR frame holds, as its header and the manifest name it.
struct ExrSpace {
    ExrChromaticities chromaticities;
    const char* color_space;  // the header's colorSpace and the manifest's color_space_tag
    const char* primaries;
    const char* transfer;
};

ExrSpace exr_space(kernels::HdrAuthoring authoring) {
    switch (authoring) {
        case kernels::HdrAuthoring::srgb_linear:
            break;
        case kernels::HdrAuthoring::acescg:
            return {kAp1Chromaticities, "ACEScg", "acescg", "linear"};
        case kernels::HdrAuthoring::acescct:
            return {kAp1Chromaticities, "ACEScct", "acescg", "acescct"};
    }
    return {kRec709Chromaticities, "Linear sRGB", "rec709", "linear"};
}

// A PQ HEIC frame at `path` from 16-bit codes [height][width][3]; the reason on failure.
std::string write_heic(const std::filesystem::path& path, std::span<const std::byte> codes,
                       std::int64_t width, std::int64_t height, CGColorSpaceRef pq,
                       CFDictionaryRef options) {
    const runtime::AutoreleasePool pool;
    const Released<CGDataProviderRef> provider{
        CGDataProviderCreateWithData(nullptr, codes.data(), codes.size(), nullptr)};
    const Released<CGImageRef> image{
        CGImageCreate(static_cast<std::size_t>(width), static_cast<std::size_t>(height), 16, 48,
                      static_cast<std::size_t>(width) * 6, pq,
                      static_cast<CGBitmapInfo>(kCGImageAlphaNone) | kCGBitmapByteOrder16Little,
                      provider.get(), nullptr, false, kCGRenderingIntentDefault)};
    const std::string name = path.string();
    const Released<CFURLRef> url{CFURLCreateFromFileSystemRepresentation(
        kCFAllocatorDefault, reinterpret_cast<const UInt8*>(name.data()),
        static_cast<CFIndex>(name.size()), false)};
    const Released<CGImageDestinationRef> destination{
        url != nullptr
            ? CGImageDestinationCreateWithURL(url.get(), CFSTR("public.heic"), 1, nullptr)
            : nullptr};
    if (image == nullptr || destination == nullptr) {
        return "the image or its destination cannot be made";
    }
    CGImageDestinationAddImage(destination.get(), image.get(), options);
    if (!CGImageDestinationFinalize(destination.get())) {
        return "ImageIO did not finish it";
    }
    return {};
}

}  // namespace

HdrFrames::HdrFrames(runtime::Gpu& gpu, Format format, const std::filesystem::path& directory,
                     Leftovers* leftovers, std::int64_t width, std::int64_t height,
                     std::int64_t frame_count, FrameRate rate, kernels::HdrWorking working,
                     kernels::HdrAuthoring authoring)
    : gpu_(gpu),
      kernels_(gpu),
      format_(format),
      staged_(directory, leftovers, StagedFile::Kind::directory),
      width_(width),
      height_(height),
      frame_count_(frame_count),
      rate_(rate),
      working_(working),
      authoring_(authoring) {
    if (width <= 0 || height <= 0 || frame_count <= 0 || rate.numerator <= 0 ||
        rate.denominator <= 0) {
        throw Error(directory.string() + ": " + std::to_string(frame_count) + " frames of " +
                    std::to_string(width) + " x " + std::to_string(height) + " at " +
                    std::to_string(rate.numerator) + "/" + std::to_string(rate.denominator) +
                    " are not a sequence to write");
    }
    // Both formats store 6 bytes a pixel: three half floats, or three 16-bit codes.
    const auto frame_bytes = static_cast<std::size_t>(width * height * 6);
    for (std::int64_t slot = 0; slot < std::min(kGroup, frame_count); ++slot) {
        staging_.push_back(runtime::shared_buffer(gpu, frame_bytes, runtime::Residency::activations,
                                                  "hdr frame staging"));
    }
}

HdrFrames::~HdrFrames() {
    if (written_ == 0) {
        return;  // the partial goes, with whatever a failed first group left in it
    }
    // An unpublished sequence keeps the frames its appends wrote. A frame past them is from the
    // group that failed, and may not be whole.
    std::error_code ignored;
    for (std::int64_t index = written_; index < frame_count_; ++index) {
        std::filesystem::remove(staged_.temporary() / file_name(format_, index, frame_count_),
                                ignored);
    }
    staged_.keep();
}

void HdrFrames::append(const runtime::TensorView& frames) {
    const std::string where = staged_.destination().string();
    if (frames.dtype != runtime::DType::f16 || frames.rank != 4 || !frames.is_dense() ||
        frames.address == 0 || frames.dim(1) != height_ || frames.dim(2) != width_ ||
        frames.dim(3) != 3) {
        throw Error(where + ": frames must be dense F16 [n, " + std::to_string(height_) + ", " +
                    std::to_string(width_) + ", 3] on the GPU, not " + frames.describe());
    }
    const std::int64_t count = frames.dim(0);
    if (written_ + count > frame_count_) {
        throw Error(where + ": " + std::to_string(written_ + count) + " frames are more than its " +
                    std::to_string(frame_count_));
    }
    const std::int64_t extents[3] = {height_, width_, 3};
    const auto frame_bytes = static_cast<std::uint64_t>(height_ * width_ * 3) * 2;
    const ExrSpace space = exr_space(authoring_);
    const Released<CGColorSpaceRef> pq_space{CGColorSpaceCreateWithName(kCGColorSpaceITUR_2100_PQ)};
    const Released<CFNumberRef> quality{
        CFNumberCreate(kCFAllocatorDefault, kCFNumberDoubleType, &kHeicQuality)};
    const void* option_keys[] = {kCGImageDestinationLossyCompressionQuality};
    const void* option_values[] = {quality.get()};
    const Released<CFDictionaryRef> options{
        CFDictionaryCreate(kCFAllocatorDefault, option_keys, option_values, 1,
                           &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks)};
    CGColorSpaceRef const pq = pq_space.get();
    CFDictionaryRef const heic_options = options.get();
    for (std::int64_t done = 0; done < count; done += kGroup) {
        const std::int64_t group = std::min(kGroup, count - done);
        {
            runtime::CommandBuffer commands = gpu_.begin("hdr frames " + std::to_string(written_));
            for (std::int64_t i = 0; i < group; ++i) {
                const runtime::TensorView frame = runtime::TensorView::dense(
                    runtime::DType::f16, extents,
                    frames.address + static_cast<std::uint64_t>(done + i) * frame_bytes, {});
                const runtime::Buffer& staging = staging_.at(static_cast<std::size_t>(i));
                if (format_ == Format::exr) {
                    kernels::encode_hdr_exr(
                        kernels_, commands, frame, working_, authoring_,
                        runtime::view(staging, runtime::DType::f16, {height_, 3, width_}));
                } else {
                    kernels::encode_hdr_pq(
                        kernels_, commands, frame, working_,
                        runtime::view(staging, runtime::DType::u16, {height_, width_, 3}));
                }
            }
            gpu_.wait(gpu_.commit(commands));
        }
        // dispatch_apply returns once every file is written, so the block can reach these locals
        // through pointers; a block would copy them otherwise.
        std::mutex lock;
        std::string problem;
        std::mutex* const lock_of = &lock;
        std::string* const problem_of = &problem;
        const ExrSpace* const space_of = &space;
        const std::int64_t first = written_;
        dispatch_apply(static_cast<std::size_t>(group),
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(std::size_t i) {
                         const std::int64_t index = first + static_cast<std::int64_t>(i);
                         const std::string name = file_name(format_, index, frame_count_);
                         const std::filesystem::path path = staged_.temporary() / name;
                         const std::span<const std::byte> pixels = staging_.at(i).bytes().read();
                         const std::string failed =
                             format_ == Format::exr
                                 ? write_exr(path, pixels, width_, height_,
                                             space_of->chromaticities, space_of->color_space)
                                 : write_heic(path, pixels, width_, height_, pq, heic_options);
                         if (!failed.empty()) {
                             const std::lock_guard<std::mutex> guard(*lock_of);
                             if (problem_of->empty()) {
                                 *problem_of = name + ": " + failed;
                             }
                         }
                       });
        if (!problem.empty()) {
            throw Error(where + ": " + problem);
        }
        written_ += group;
    }
}

void HdrFrames::complete() {
    const std::string where = staged_.destination().string();
    if (written_ != frame_count_) {
        throw Error(where + ": " + std::to_string(written_) + " of its " +
                    std::to_string(frame_count_) + " frames were written");
    }
    std::ofstream file(staged_.temporary() / "manifest.json", std::ios::binary);
    file << manifest(format_, width_, height_, frame_count_, rate_, working_, authoring_);
    file.close();
    if (!file) {
        throw Error(where + ": its manifest cannot be written");
    }
}

void HdrFrames::finish() {
    complete();
    staged_.publish();
}

std::string HdrFrames::file_name(Format format, std::int64_t index, std::int64_t frame_count) {
    return frame_file_name(index, frame_count, format == Format::exr ? "exr" : "heic");
}

std::string HdrFrames::manifest(Format format, std::int64_t width, std::int64_t height,
                                std::int64_t frame_count, FrameRate rate,
                                kernels::HdrWorking working, kernels::HdrAuthoring authoring) {
    const std::string cadence =
        std::to_string(rate.numerator) + "/" + std::to_string(rate.denominator);
    const std::string pattern = "frame_%0" + std::to_string(frame_digits(frame_count)) + "d.";
    if (format == Format::exr) {
        const ExrSpace space = exr_space(authoring);
        return "{\n"
               "  \"cadence\": \"" +
               cadence +
               "\",\n"
               "  \"color_space_tag\": \"" +
               space.color_space +
               "\",\n"
               "  \"format\": \"openexr-sequence\",\n"
               "  \"frame_count\": " +
               std::to_string(frame_count) +
               ",\n"
               "  \"height\": " +
               std::to_string(height) +
               ",\n"
               "  \"pattern\": \"" +
               pattern +
               "exr\",\n"
               "  \"primaries\": \"" +
               space.primaries +
               "\",\n"
               "  \"sample_type\": \"float16\",\n"
               "  \"schema_version\": 1,\n"
               "  \"transfer\": \"" +
               space.transfer +
               "\",\n"
               "  \"width\": " +
               std::to_string(width) + "\n}\n";
    }
    return "{\n"
           "  \"bit_depth\": 10,\n"
           "  \"cadence\": \"" +
           cadence +
           "\",\n"
           "  \"codec\": \"hevc\",\n"
           "  \"compression_quality\": 0.95,\n"
           "  \"format\": \"heic-sequence\",\n"
           "  \"frame_count\": " +
           std::to_string(frame_count) +
           ",\n"
           "  \"height\": " +
           std::to_string(height) +
           ",\n"
           "  \"pattern\": \"" +
           pattern +
           "heic\",\n"
           "  \"pq_peak_nits\": 10000.0,\n"
           "  \"primaries\": \"bt2020\",\n"
           "  \"reference_white_nits\": 203.0,\n"
           "  \"schema_version\": 1,\n"
           "  \"source_primaries\": \"" +
           (working == kernels::HdrWorking::acescct ? "acescg" : "rec709") +
           "\",\n"
           "  \"transfer\": \"pq\",\n"
           "  \"width\": " +
           std::to_string(width) + "\n}\n";
}

}  // namespace kinomtl::media
