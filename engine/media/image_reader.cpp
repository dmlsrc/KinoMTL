#include "engine/media/image_reader.hpp"

#include <CoreFoundation/CFBase.h>
#include <CoreFoundation/CFData.h>
#include <CoreFoundation/CFDictionary.h>
#include <CoreFoundation/CFNumber.h>
#include <CoreFoundation/CFString.h>
#include <CoreFoundation/CFURL.h>
#include <CoreGraphics/CGBitmapContext.h>
#include <CoreGraphics/CGColorSpace.h>
#include <CoreGraphics/CGContext.h>
#include <CoreGraphics/CGDataProvider.h>
#include <CoreGraphics/CGGeometry.h>
#include <CoreGraphics/CGImage.h>
#include <ImageIO/CGImageProperties.h>
#include <ImageIO/CGImageSource.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <system_error>
#include <utility>

#include "engine/runtime/autorelease_pool.hpp"
#include "engine/runtime/core_foundation.hpp"
#include "engine/runtime/host_bytes.hpp"
#include "engine/runtime/process.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::media {

namespace {

using runtime::Released;

// An alpha-less view of `image` when its storage is 8-bit straight RGBA, so the draw copies the
// stored color and drops alpha rather than compositing over black; nullptr for any other image,
// which is drawn as it is.
CGImageRef alpha_ignored(CGImageRef image) {
    const CGImageAlphaInfo alpha = CGImageGetAlphaInfo(image);
    if ((alpha != kCGImageAlphaLast && alpha != kCGImageAlphaFirst) ||
        CGImageGetBitsPerComponent(image) != 8 || CGImageGetBitsPerPixel(image) != 32) {
        return nullptr;
    }
    CGBitmapInfo info = CGImageGetBitmapInfo(image) & ~kCGBitmapAlphaInfoMask;
    info |= static_cast<CGBitmapInfo>(alpha == kCGImageAlphaLast ? kCGImageAlphaNoneSkipLast
                                                                 : kCGImageAlphaNoneSkipFirst);
    return CGImageCreate(CGImageGetWidth(image), CGImageGetHeight(image),
                         CGImageGetBitsPerComponent(image), CGImageGetBitsPerPixel(image),
                         CGImageGetBytesPerRow(image), CGImageGetColorSpace(image), info,
                         CGImageGetDataProvider(image), CGImageGetDecode(image),
                         CGImageGetShouldInterpolate(image), CGImageGetRenderingIntent(image));
}

// An EXR's float samples, copied as ImageIO gives them into FP32 RGBX pages.
DecodedImage exr_samples(const std::string& name, CGImageRef image, DecodedImage decoded) {
    const std::size_t width = CGImageGetWidth(image);
    const std::size_t height = CGImageGetHeight(image);
    const std::size_t bits = CGImageGetBitsPerComponent(image);
    const std::size_t pixel_bits = CGImageGetBitsPerPixel(image);
    const CGBitmapInfo info = CGImageGetBitmapInfo(image);
    const CGBitmapInfo order = info & kCGBitmapByteOrderMask;
    const std::size_t channels = bits != 0 ? pixel_bits / bits : 0;
    if ((info & kCGBitmapFloatComponents) == 0 || (bits != 16 && bits != 32) ||
        pixel_bits % bits != 0 || channels < 3 ||
        order != (bits == 16 ? kCGBitmapByteOrder16Little : kCGBitmapByteOrder32Little)) {
        throw Error("Failed to decode image " + name + ": ImageIO gives this EXR's samples as " +
                    std::to_string(bits) + "-bit components, " + std::to_string(pixel_bits) +
                    " bits a pixel, not little-endian floats");
    }
    const CGImageAlphaInfo alpha = CGImageGetAlphaInfo(image);
    const std::size_t first = alpha == kCGImageAlphaFirst ||
                                      alpha == kCGImageAlphaPremultipliedFirst ||
                                      alpha == kCGImageAlphaNoneSkipFirst
                                  ? 1
                                  : 0;
    const std::size_t row_bytes = CGImageGetBytesPerRow(image);
    std::size_t bytes = 0;
    if (width == 0 || height == 0 || height > SIZE_MAX / 16 ||
        __builtin_mul_overflow(width, height * 16, &bytes)) {
        throw Error("Failed to decode image " + name + ": " + std::to_string(width) + " x " +
                    std::to_string(height) + " pixels");
    }
    const Released<CFDataRef> data{CGDataProviderCopyData(CGImageGetDataProvider(image))};
    const std::size_t size = bits / 8;
    if (data == nullptr || static_cast<std::size_t>(CFDataGetLength(data.get())) <
                               row_bytes * (height - 1) + width * channels * size) {
        throw Error("Failed to decode image " + name + ": its samples are shorter than its size");
    }
    // CoreGraphics supplies the copy's base and length together.
#pragma clang unsafe_buffer_usage begin
    const runtime::HostBytes samples(
        std::span(reinterpret_cast<const std::byte*>(CFDataGetBytePtr(data.get())),
                  static_cast<std::size_t>(CFDataGetLength(data.get()))));
#pragma clang unsafe_buffer_usage end
    try {
        decoded.pages = runtime::allocate_pages(bytes);
    } catch (const Error& error) {
        throw Error("Failed to decode image " + name + ": " + error.what());
    }
    const runtime::HostBytes pixels(decoded.pages.bytes());
    for (std::size_t y = 0; y < height; ++y) {
        const std::size_t row = y * row_bytes / size;
        for (std::size_t x = 0; x < width; ++x) {
            for (std::size_t c = 0; c < 3; ++c) {
                const std::size_t index = row + x * channels + first + c;
                pixels.store<float>((y * width + x) * 4 + c,
                                    bits == 16 ? static_cast<float>(samples.load<_Float16>(index))
                                               : samples.load<float>(index));
            }
            pixels.store<float>((y * width + x) * 4 + 3, 1.0f);
        }
    }
    decoded.width = static_cast<std::int64_t>(width);
    decoded.height = static_cast<std::int64_t>(height);
    decoded.orientation = 1;
    decoded.exr = true;
    return decoded;
}

}  // namespace

SampleRange sample_range(const DecodedImage& image) {
    if (!image.exr) {
        throw Error("only an EXR's samples have a range to read");
    }
    const runtime::HostBytes pixels(image.pixels());
    SampleRange range{true, std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity()};
    const auto count = static_cast<std::size_t>(image.width * image.height);
    for (std::size_t pixel = 0; pixel < count; ++pixel) {
        for (std::size_t c = 0; c < 3; ++c) {
            const float value = pixels.load<float>(pixel * 4 + c);
            if (!std::isfinite(value)) {
                range.finite = false;
                continue;
            }
            range.lowest = std::min(range.lowest, value);
            range.highest = std::max(range.highest, value);
        }
    }
    return range;
}

DecodedImage read_image(const std::filesystem::path& path) {
    std::error_code missing;
    if (!std::filesystem::exists(path, missing)) {
        throw Error("Image not found: " + path.string());
    }
    const runtime::AutoreleasePool pool;
    DecodedImage decoded;
    const std::string name = path.string();
    const Released<CFURLRef> url{CFURLCreateFromFileSystemRepresentation(
        kCFAllocatorDefault, reinterpret_cast<const UInt8*>(name.data()),
        static_cast<CFIndex>(name.size()), false)};
    const Released<CGImageSourceRef> source{
        url != nullptr ? CGImageSourceCreateWithURL(url.get(), nullptr) : nullptr};
    if (source == nullptr) {
        throw Error("Failed to open image " + name + ": unrecognized format");
    }
    const Released<CGImageRef> image{CGImageSourceCreateImageAtIndex(source.get(), 0, nullptr)};
    if (image == nullptr) {
        throw Error("Failed to decode image " + name);
    }
    const Released<CFDictionaryRef> properties{
        CGImageSourceCopyPropertiesAtIndex(source.get(), 0, nullptr)};
    if (properties != nullptr) {
        const auto number = static_cast<CFNumberRef>(
            CFDictionaryGetValue(properties.get(), kCGImagePropertyOrientation));
        int orientation = 1;
        if (number != nullptr && CFGetTypeID(number) == CFNumberGetTypeID() &&
            CFNumberGetValue(number, kCFNumberIntType, &orientation) && orientation >= 1 &&
            orientation <= 8) {
            decoded.orientation = orientation;
        }
    }
    const CFStringRef type = CGImageSourceGetType(source.get());
    if (type != nullptr && CFEqual(type, CFSTR("com.ilm.openexr-image"))) {
        return exr_samples(name, image.get(), std::move(decoded));
    }
    const Released<CGImageRef> view{alpha_ignored(image.get())};
    CGImageRef drawn = view != nullptr ? view.get() : image.get();

    const std::size_t width = CGImageGetWidth(drawn);
    const std::size_t height = CGImageGetHeight(drawn);
    std::size_t bytes = 0;
    if (width == 0 || height == 0 || height > SIZE_MAX / 4 ||
        __builtin_mul_overflow(width, height * 4, &bytes)) {
        throw Error("Failed to decode image " + name + ": " + std::to_string(width) + " x " +
                    std::to_string(height) + " pixels");
    }
    // Zeroed whole pages, which Metal wraps without a copy.
    try {
        decoded.pages = runtime::allocate_pages(bytes);
    } catch (const Error& error) {
        throw Error("Failed to decode image " + name + ": " + error.what());
    }
    decoded.width = static_cast<std::int64_t>(width);
    decoded.height = static_cast<std::int64_t>(height);

    const Released<CGColorSpaceRef> srgb{CGColorSpaceCreateWithName(kCGColorSpaceSRGB)};
    const Released<CGContextRef> context{CGBitmapContextCreate(
        decoded.pages.memory.get(), width, height, 8, width * 4, srgb.get(),
        static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast) | kCGBitmapByteOrderDefault)};
    if (context == nullptr) {
        throw Error("Failed to decode image " + name +
                    ": CGBitmapContextCreate failed (sRGB/RGBX)");
    }
    CGContextDrawImage(context.get(),
                       CGRectMake(0, 0, static_cast<CGFloat>(width), static_cast<CGFloat>(height)),
                       drawn);
    return decoded;
}

}  // namespace kinomtl::media
