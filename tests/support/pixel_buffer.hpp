// A retained, read-locked CoreVideo pixel buffer and bounded views of its plane rows; new x420 and
// BGRA pixel buffers that Metal textures can view, and an x420 frame's 10-bit codes read back.
#pragma once

#include <CoreFoundation/CFBase.h>
#include <CoreFoundation/CFDictionary.h>
#include <CoreFoundation/CFNumber.h>
#include <CoreVideo/CoreVideo.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "engine/runtime/core_foundation.hpp"
#include "engine/runtime/host_bytes.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::test {

class LockedPixelBuffer {
   public:
    explicit LockedPixelBuffer(CVPixelBufferRef pixels) : pixels_(CVPixelBufferRetain(pixels)) {
        if (pixels_ == nullptr) {
            throw Error("pixel buffer test: no pixel buffer");
        }
        if (CVPixelBufferLockBaseAddress(pixels_, kCVPixelBufferLock_ReadOnly) !=
            kCVReturnSuccess) {
            CVPixelBufferRelease(pixels_);
            throw Error("pixel buffer test: cannot lock the pixel buffer");
        }
    }
    LockedPixelBuffer(const LockedPixelBuffer&) = delete;
    LockedPixelBuffer& operator=(const LockedPixelBuffer&) = delete;
    ~LockedPixelBuffer() {
        CVPixelBufferUnlockBaseAddress(pixels_, kCVPixelBufferLock_ReadOnly);
        CVPixelBufferRelease(pixels_);
    }

    // The returned row borrows this object's retained, locked buffer. Byte loads avoid claiming
    // that framework memory contains a C++ typed array or requires its alignment.
    runtime::HostBytes row(std::size_t plane, std::size_t index) const {
        const Require require("pixel buffer test: ");
        require(plane < CVPixelBufferGetPlaneCount(pixels_), "no such plane");
        const std::size_t height = CVPixelBufferGetHeightOfPlane(pixels_, plane);
        const std::size_t stride = CVPixelBufferGetBytesPerRowOfPlane(pixels_, plane);
        std::size_t extent = 0;
        require(index < height && !__builtin_mul_overflow(height, stride, &extent),
                "row does not fit in the plane");
        const auto* data =
            static_cast<const std::byte*>(CVPixelBufferGetBaseAddressOfPlane(pixels_, plane));
        require(data != nullptr, "the locked plane has no bytes");
        // CoreVideo supplies this plane's base, row stride and height while the lock is held.
        // The checked product is its byte extent; index < height also bounds index * stride.
#pragma clang unsafe_buffer_usage begin
        const std::span<const std::byte> bytes(data, extent);
#pragma clang unsafe_buffer_usage end
        return runtime::HostBytes(bytes).subspan(index * stride, stride);
    }

   private:
    CVPixelBufferRef pixels_;
};

// A pixel buffer of `format` on an IOSurface, which Metal textures can view.
inline runtime::Released<CVPixelBufferRef> surface_pixel_buffer(int width, int height,
                                                                OSType format) {
    const runtime::Released<CFDictionaryRef> surface{
        CFDictionaryCreate(kCFAllocatorDefault, nullptr, nullptr, 0, &kCFTypeDictionaryKeyCallBacks,
                           &kCFTypeDictionaryValueCallBacks)};
    std::array<const void*, 2> keys = {kCVPixelBufferIOSurfacePropertiesKey,
                                       kCVPixelBufferMetalCompatibilityKey};
    std::array<const void*, 2> values = {surface.get(), kCFBooleanTrue};
    const runtime::Released<CFDictionaryRef> attributes{CFDictionaryCreate(
        kCFAllocatorDefault, keys.data(), values.data(), static_cast<CFIndex>(keys.size()),
        &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks)};
    CVPixelBufferRef pixels = nullptr;
    const CVReturn made =
        CVPixelBufferCreate(kCFAllocatorDefault, width, height, format, attributes.get(), &pixels);
    runtime::Released<CVPixelBufferRef> owned{pixels};
    if (made != kCVReturnSuccess || owned == nullptr) {
        throw Error("an IOSurface pixel buffer of " + std::to_string(width) + " x " +
                    std::to_string(height) + " cannot be made");
    }
    return owned;
}

// An x420 pixel buffer (10-bit 4:2:0, video range) on an IOSurface, which Metal textures can view.
inline runtime::Released<CVPixelBufferRef> x420_pixel_buffer(int width, int height) {
    return surface_pixel_buffer(width, height, kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange);
}

// A BGRA pixel buffer on an IOSurface holding `bgra`, each row's B, G, R and A codes in turn, the
// top row first, as a video decoder leaves a frame.
inline runtime::Released<CVPixelBufferRef> bgra_pixel_buffer(int width, int height,
                                                             std::span<const std::uint8_t> bgra) {
    const Require require("pixel buffer test: ");
    const auto row_bytes = static_cast<std::size_t>(width) * 4;
    require(width > 0 && height > 0 && bgra.size() == row_bytes * static_cast<std::size_t>(height),
            "the BGRA codes must cover the frame");
    runtime::Released<CVPixelBufferRef> pixels =
        surface_pixel_buffer(width, height, kCVPixelFormatType_32BGRA);
    require(CVPixelBufferLockBaseAddress(pixels.get(), 0) == kCVReturnSuccess,
            "cannot lock the pixel buffer");
    const std::size_t stride = CVPixelBufferGetBytesPerRow(pixels.get());
    auto* data = static_cast<std::uint8_t*>(CVPixelBufferGetBaseAddress(pixels.get()));
    std::size_t extent = 0;
    const bool fits = data != nullptr && stride >= row_bytes &&
                      !__builtin_mul_overflow(stride, static_cast<std::size_t>(height), &extent);
    if (fits) {
        // CoreVideo supplies the buffer's base, row stride and height while the lock is held.
#pragma clang unsafe_buffer_usage begin
        const std::span<std::uint8_t> bytes(data, extent);
#pragma clang unsafe_buffer_usage end
        for (std::size_t y = 0; y < static_cast<std::size_t>(height); ++y) {
            const auto source = bgra.subspan(y * row_bytes, row_bytes);
            std::copy(source.begin(), source.end(), bytes.subspan(y * stride, row_bytes).begin());
        }
    }
    CVPixelBufferUnlockBaseAddress(pixels.get(), 0);
    require(fits, "the locked pixel buffer has no room for the codes");
    return pixels;
}

// An x420 frame's 10-bit codes, each row in order: luma W x H, Cb and Cr W / 2 x H / 2; and
// whether every sample's low 6 bits are zero, as x420 stores its 10 bits in the top of 16.
struct X420Codes {
    std::vector<int> luma;
    std::vector<int> cb;
    std::vector<int> cr;
    bool low_bits_clear = true;
};

inline X420Codes read_x420(CVPixelBufferRef pixels, int width, int height) {
    X420Codes codes;
    const LockedPixelBuffer locked(pixels);
    for (int y = 0; y < height; ++y) {
        const runtime::HostBytes row = locked.row(0, static_cast<std::size_t>(y));
        for (int x = 0; x < width; ++x) {
            const auto value = row.load<std::uint16_t>(static_cast<std::size_t>(x));
            codes.low_bits_clear = codes.low_bits_clear && (value & 63) == 0;
            codes.luma.push_back(value >> 6);
        }
    }
    for (int y = 0; y < height / 2; ++y) {
        const runtime::HostBytes row = locked.row(1, static_cast<std::size_t>(y));
        for (int x = 0; x < width / 2; ++x) {
            const auto cb = row.load<std::uint16_t>(static_cast<std::size_t>(2 * x));
            const auto cr = row.load<std::uint16_t>(static_cast<std::size_t>(2 * x + 1));
            codes.low_bits_clear = codes.low_bits_clear && (cb & 63) == 0 && (cr & 63) == 0;
            codes.cb.push_back(cb >> 6);
            codes.cr.push_back(cr >> 6);
        }
    }
    return codes;
}

}  // namespace kinomtl::test
