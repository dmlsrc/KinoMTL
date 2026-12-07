#include "engine/media/png_sequence.hpp"

#include <CoreFoundation/CFBase.h>
#include <CoreFoundation/CFString.h>
#include <CoreFoundation/CFURL.h>
#include <CoreGraphics/CGColorSpace.h>
#include <CoreGraphics/CGDataProvider.h>
#include <CoreGraphics/CGImage.h>
#include <ImageIO/CGImageDestination.h>
#include <dispatch/dispatch.h>

#include <format>
#include <fstream>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>

#include "engine/runtime/autorelease_pool.hpp"
#include "engine/runtime/core_foundation.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/frame_rate.hpp"

namespace kinomtl::media {

namespace {

using runtime::Released;

// round(clamp((x + 1) / 2, 0, 1) * 255) with halves rounded up; NaN gives 0.
std::uint8_t to_byte(_Float16 x) {
    float v = (static_cast<float>(x) + 1.0f) * 0.5f;
    if (!(v > 0.0f)) {
        v = 0.0f;
    } else if (v > 1.0f) {
        v = 1.0f;
    }
    return static_cast<std::uint8_t>(v * 255.0f + 0.5f);
}

// One frame, [height, width, 3] F16, as an sRGB PNG at `path`; the reason on failure.
std::string write_png(const std::filesystem::path& path, runtime::HostBytes frame,
                      std::int64_t width, std::int64_t height, CGColorSpaceRef srgb) {
    const auto pixels = static_cast<std::size_t>(width * height);
    std::vector<std::uint8_t> rgbx(pixels * 4);
    for (std::size_t p = 0; p < pixels; ++p) {
        rgbx[4 * p + 0] = to_byte(frame.load<_Float16>(3 * p + 0));
        rgbx[4 * p + 1] = to_byte(frame.load<_Float16>(3 * p + 1));
        rgbx[4 * p + 2] = to_byte(frame.load<_Float16>(3 * p + 2));
        rgbx[4 * p + 3] = 255;
    }
    const runtime::AutoreleasePool pool;
    const Released<CGDataProviderRef> provider{
        CGDataProviderCreateWithData(nullptr, rgbx.data(), rgbx.size(), nullptr)};
    const Released<CGImageRef> image{CGImageCreate(
        static_cast<std::size_t>(width), static_cast<std::size_t>(height), 8, 32,
        static_cast<std::size_t>(width) * 4, srgb,
        static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast) | kCGBitmapByteOrderDefault,
        provider.get(), nullptr, false, kCGRenderingIntentDefault)};
    const std::string name = path.string();
    const Released<CFURLRef> url{CFURLCreateFromFileSystemRepresentation(
        kCFAllocatorDefault, reinterpret_cast<const UInt8*>(name.data()),
        static_cast<CFIndex>(name.size()), false)};
    const Released<CGImageDestinationRef> destination{
        url != nullptr ? CGImageDestinationCreateWithURL(url.get(), CFSTR("public.png"), 1, nullptr)
                       : nullptr};
    if (image == nullptr || destination == nullptr) {
        return "the image or its destination cannot be made";
    }
    CGImageDestinationAddImage(destination.get(), image.get(), nullptr);
    if (!CGImageDestinationFinalize(destination.get())) {
        return "ImageIO did not finish it";
    }
    return {};
}

}  // namespace

int frame_digits(std::int64_t frame_count) {
    int count = 1;
    for (std::int64_t n = frame_count - 1; n >= 10; n /= 10) {
        ++count;
    }
    return count < 6 ? 6 : count;
}

std::string frame_file_name(std::int64_t index, std::int64_t frame_count,
                            std::string_view extension) {
    return std::format("frame_{:0{}d}.{}", index, frame_digits(frame_count), extension);
}

PngSequence::PngSequence(const std::filesystem::path& directory, Leftovers* leftovers,
                         std::int64_t width, std::int64_t height, std::int64_t frame_count,
                         FrameRate rate)
    : staged_(directory, leftovers, StagedFile::Kind::directory),
      width_(width),
      height_(height),
      frame_count_(frame_count),
      rate_(rate) {
    if (width <= 0 || height <= 0 || frame_count <= 0 || rate.numerator <= 0 ||
        rate.denominator <= 0) {
        throw Error(directory.string() + ": " + std::to_string(frame_count) + " frames of " +
                    std::to_string(width) + " x " + std::to_string(height) + " at " +
                    std::to_string(rate.numerator) + "/" + std::to_string(rate.denominator) +
                    " are not a sequence to write");
    }
}

PngSequence::~PngSequence() {
    if (written_ == 0) {
        return;  // the partial goes, with whatever a failed first append() left in it
    }
    // An unfinished sequence keeps the frames its appends wrote. A frame past them is from the
    // append that failed, and may not be whole.
    std::error_code ignored;
    for (std::int64_t index = written_; index < frame_count_; ++index) {
        std::filesystem::remove(staged_.temporary() / file_name(index, frame_count_), ignored);
    }
    staged_.keep();
}

void PngSequence::append(const runtime::TensorView& frames) {
    const std::string where = staged_.destination().string();
    if (frames.dtype != runtime::DType::f16 || frames.rank != 4 || !frames.is_dense() ||
        frames.dim(1) != height_ || frames.dim(2) != width_ || frames.dim(3) != 3 || !frames.host) {
        throw Error(where + ": frames must be dense F16 [n, " + std::to_string(height_) + ", " +
                    std::to_string(width_) + ", 3] the CPU can read, not " + frames.describe());
    }
    const std::int64_t count = frames.dim(0);
    if (written_ + count > frame_count_) {
        throw Error(where + ": " + std::to_string(written_ + count) + " frames are more than its " +
                    std::to_string(frame_count_));
    }
    const auto data = frames.host;
    const auto frame_values = static_cast<std::size_t>(height_ * width_ * 3);
    const std::int64_t first = written_;
    const Released<CGColorSpaceRef> color_space{CGColorSpaceCreateWithName(kCGColorSpaceSRGB)};
    CGColorSpaceRef const srgb = color_space.get();
    // dispatch_apply returns once every frame is done, so the block can reach these locals
    // through pointers; a block would copy them otherwise.
    std::mutex lock;
    std::string problem;
    std::mutex* const lock_of = &lock;
    std::string* const problem_of = &problem;
    dispatch_apply(
        static_cast<std::size_t>(count), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(std::size_t i) {
          const std::int64_t index = first + static_cast<std::int64_t>(i);
          const std::filesystem::path path = staged_.temporary() / file_name(index, frame_count_);
          const std::string failed = write_png(
              path,
              data.subspan(i * frame_values * sizeof(_Float16), frame_values * sizeof(_Float16)),
              width_, height_, srgb);
          if (!failed.empty()) {
              const std::lock_guard<std::mutex> guard(*lock_of);
              if (problem_of->empty()) {
                  *problem_of = file_name(index, frame_count_) + ": " + failed;
              }
          }
        });
    if (!problem.empty()) {
        throw Error(where + ": " + problem);
    }
    written_ += count;
}

void PngSequence::finish() {
    const std::string where = staged_.destination().string();
    if (written_ != frame_count_) {
        throw Error(where + ": " + std::to_string(written_) + " of its " +
                    std::to_string(frame_count_) + " frames were written");
    }
    {
        std::ofstream file(staged_.temporary() / "manifest.json", std::ios::binary);
        file << manifest(width_, height_, frame_count_, rate_);
        file.close();
        if (!file) {
            throw Error(where + ": its manifest cannot be written");
        }
    }
    staged_.publish();
}

std::string PngSequence::file_name(std::int64_t index, std::int64_t frame_count) {
    return frame_file_name(index, frame_count, "png");
}

std::string PngSequence::manifest(std::int64_t width, std::int64_t height, std::int64_t frame_count,
                                  FrameRate rate) {
    // The manifest for such frames, mapped from the decoder's [-1, 1].
    return "{\n"
           "  \"file_pattern\": \"frame_%0" +
           std::to_string(frame_digits(frame_count)) +
           "d.png\",\n"
           "  \"format\": \"png\",\n"
           "  \"frame_count\": " +
           std::to_string(frame_count) +
           ",\n"
           "  \"schema_version\": 1,\n"
           "  \"source_signal\": {\n"
           "    \"cadence\": \"" +
           std::to_string(rate.numerator) + "/" + std::to_string(rate.denominator) +
           "\",\n"
           "    \"dtype\": \"float16\",\n"
           "    \"height\": " +
           std::to_string(height) +
           ",\n"
           "    \"layout\": \"hwc-rgb\",\n"
           "    \"matrix\": \"rgb\",\n"
           "    \"primaries\": \"rec709\",\n"
           "    \"range\": \"full\",\n"
           "    \"transfer\": \"srgb\",\n"
           "    \"value_domain\": \"normalized-sdr\",\n"
           "    \"width\": " +
           std::to_string(width) +
           "\n"
           "  },\n"
           "  \"stored_dtype\": \"uint8\",\n"
           "  \"value_mapping\": \"round(clamp((source + 1) / 2, 0, 1) * 255)\"\n"
           "}\n";
}

}  // namespace kinomtl::media
