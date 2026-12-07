// An image file as ImageIO decodes it: its size, its float pixels' RGB in doubles, what its
// properties say of its depth, profile and EXR chromaticities, and its pixels drawn into a 16-bit
// RGBA bitmap of a color space, for images ImageIO does not decode as floats.
#pragma once

#include <CoreFoundation/CFArray.h>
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
#include <CoreGraphics/CGImage.h>
#include <ImageIO/CGImageProperties.h>
#include <ImageIO/CGImageSource.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "engine/runtime/core_foundation.hpp"
#include "engine/runtime/host_bytes.hpp"

namespace kinomtl::test {

struct DecodedImage {
    bool ok = false;
    int width = 0;
    int height = 0;
    std::vector<double> rgb;             // [height][width][3], for an image decoded as floats
    std::vector<double> chromaticities;  // what an EXR's properties report
    int depth = 0;                       // the properties' bits per component
    std::string profile;                 // the properties' profile name
    std::vector<std::uint16_t> rgba16;   // [height][width][4], drawn into `draw_space`
};

inline double cf_number(CFTypeRef value) {
    double number = std::nan("");
    if (value != nullptr && CFGetTypeID(value) == CFNumberGetTypeID()) {
        CFNumberGetValue(static_cast<CFNumberRef>(value), kCFNumberDoubleType, &number);
    } else if (value != nullptr && CFGetTypeID(value) == CFStringGetTypeID()) {
        number = CFStringGetDoubleValue(static_cast<CFStringRef>(value));
    }
    return number;
}

inline std::string cf_text(CFTypeRef value) {
    if (value == nullptr || CFGetTypeID(value) != CFStringGetTypeID()) {
        return {};
    }
    std::vector<char> buffer(1024);
    if (!CFStringGetCString(static_cast<CFStringRef>(value), buffer.data(),
                            static_cast<CFIndex>(buffer.size()), kCFStringEncodingUTF8)) {
        return {};
    }
    return std::string(buffer.data());
}

// ImageIO's decode of `path`. With `draw_space`, the image is also drawn into a 16-bit RGBA bitmap
// of that color space.
inline DecodedImage decode_image(const std::filesystem::path& path,
                                 CGColorSpaceRef draw_space = nullptr) {
    using runtime::Released;
    DecodedImage result;
    const std::string name = path.string();
    const Released<CFURLRef> url{CFURLCreateFromFileSystemRepresentation(
        kCFAllocatorDefault, reinterpret_cast<const UInt8*>(name.data()),
        static_cast<CFIndex>(name.size()), false)};
    const Released<CGImageSourceRef> source{CGImageSourceCreateWithURL(url.get(), nullptr)};
    if (source == nullptr) {
        return result;
    }
    const Released<CGImageRef> image{CGImageSourceCreateImageAtIndex(source.get(), 0, nullptr)};
    const Released<CFDictionaryRef> properties{
        CGImageSourceCopyPropertiesAtIndex(source.get(), 0, nullptr)};
    if (image == nullptr || properties == nullptr) {
        return result;
    }
    result.depth =
        static_cast<int>(cf_number(CFDictionaryGetValue(properties.get(), kCGImagePropertyDepth)));
    result.profile = cf_text(CFDictionaryGetValue(properties.get(), kCGImagePropertyProfileName));
    const auto exr = static_cast<CFDictionaryRef>(
        CFDictionaryGetValue(properties.get(), kCGImagePropertyOpenEXRDictionary));
    if (exr != nullptr) {
        const auto list =
            static_cast<CFArrayRef>(CFDictionaryGetValue(exr, CFSTR("Chromaticities")));
        if (list != nullptr && CFGetTypeID(list) == CFArrayGetTypeID()) {
            for (CFIndex i = 0; i < CFArrayGetCount(list); ++i) {
                result.chromaticities.push_back(cf_number(CFArrayGetValueAtIndex(list, i)));
            }
        }
    }
    result.width = static_cast<int>(CGImageGetWidth(image.get()));
    result.height = static_cast<int>(CGImageGetHeight(image.get()));
    const std::size_t bits = CGImageGetBitsPerComponent(image.get());
    const std::size_t channels = bits > 0 ? CGImageGetBitsPerPixel(image.get()) / bits : 0;
    const bool is_float = (CGImageGetBitmapInfo(image.get()) & kCGBitmapFloatComponents) != 0;
    if (is_float && (bits == 16 || bits == 32) && channels >= 3) {
        const std::size_t row_bytes = CGImageGetBytesPerRow(image.get());
        const Released<CFDataRef> data{CGDataProviderCopyData(CGImageGetDataProvider(image.get()))};
        // CoreGraphics supplies the copy's base and length together.
#pragma clang unsafe_buffer_usage begin
        const runtime::HostBytes bytes(
            std::span(reinterpret_cast<const std::byte*>(CFDataGetBytePtr(data.get())),
                      static_cast<std::size_t>(CFDataGetLength(data.get()))));
#pragma clang unsafe_buffer_usage end
        const std::size_t size = bits / 8;
        for (int y = 0; y < result.height; ++y) {
            for (int x = 0; x < result.width; ++x) {
                for (std::size_t c = 0; c < 3; ++c) {
                    const std::size_t index = (static_cast<std::size_t>(y) * row_bytes) / size +
                                              static_cast<std::size_t>(x) * channels + c;
                    result.rgb.push_back(bits == 16
                                             ? static_cast<double>(bytes.load<_Float16>(index))
                                             : static_cast<double>(bytes.load<float>(index)));
                }
            }
        }
    }
    if (draw_space != nullptr) {
        result.rgba16.assign(static_cast<std::size_t>(result.width * result.height * 4), 0);
        const Released<CGContextRef> context{
            CGBitmapContextCreate(result.rgba16.data(), static_cast<std::size_t>(result.width),
                                  static_cast<std::size_t>(result.height), 16,
                                  static_cast<std::size_t>(result.width) * 8, draw_space,
                                  static_cast<CGBitmapInfo>(kCGImageAlphaPremultipliedLast) |
                                      kCGBitmapByteOrder16Little)};
        if (context == nullptr) {
            return result;
        }
        CGContextDrawImage(context.get(), CGRectMake(0, 0, result.width, result.height),
                           image.get());
    }
    result.ok = true;
    return result;
}

}  // namespace kinomtl::test
