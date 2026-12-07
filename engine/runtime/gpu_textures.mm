#include "engine/runtime/gpu.hpp"

#include <algorithm>
#include <utility>

#include "engine/runtime/foundation.hpp"
#include "engine/runtime/gpu_state.hpp"

#if !__has_feature(objc_arc)
#error "Objective-C++ files must be compiled with ARC"
#endif

namespace kinomtl::runtime {

// Texture

Texture::Texture() noexcept = default;

Texture::Texture(std::unique_ptr<Impl> impl, std::uint32_t width, std::uint32_t height,
                 PlaneFormat format) noexcept
    : impl_(std::move(impl)), width_(width), height_(height), format_(format) {}

Texture::Texture(Texture&& other) noexcept
    : impl_(std::move(other.impl_)),
      width_(std::exchange(other.width_, 0)),
      height_(std::exchange(other.height_, 0)),
      format_(other.format_) {}

Texture& Texture::operator=(Texture&& other) noexcept {
    if (this != &other) {
        Texture released(std::move(*this));
        impl_ = std::move(other.impl_);
        width_ = std::exchange(other.width_, 0);
        height_ = std::exchange(other.height_, 0);
        format_ = other.format_;
    }
    return *this;
}

Texture::~Texture() {
    if (impl_) {
        impl_->state->retire(impl_->texture, impl_->placement, impl_->cv_texture);
    }
}

// Gpu

Texture Gpu::plane_texture(CVPixelBufferRef pixel_buffer, std::size_t plane, PlaneFormat format,
                           std::string_view label) {
    GpuState& s = *state_;
    if (pixel_buffer == nullptr) {
        throw Error("no pixel buffer for " + std::string(label));
    }
    MTLPixelFormat pixel_format = MTLPixelFormatInvalid;
    switch (format) {
        case PlaneFormat::r16_uint:
            pixel_format = MTLPixelFormatR16Uint;
            break;
        case PlaneFormat::rg16_uint:
            pixel_format = MTLPixelFormatRG16Uint;
            break;
        case PlaneFormat::rgba8_uint:
            pixel_format = MTLPixelFormatRGBA8Uint;
            break;
    }
    if (pixel_format == MTLPixelFormatInvalid) {
        throw Error(std::string(label) + ": unsupported plane format");
    }
    if (s.texture_cache == nullptr) {
        const CVReturn made = CVMetalTextureCacheCreate(kCFAllocatorDefault, nullptr, s.device,
                                                        nullptr, &s.texture_cache);
        if (made != kCVReturnSuccess || s.texture_cache == nullptr) {
            s.texture_cache = nullptr;
            throw Error("CoreVideo could not create a Metal texture cache (" +
                        std::to_string(made) + ")");
        }
    }
    // Lets the cache drop what it holds for pixel buffers the pool has since reused.
    CVMetalTextureCacheFlush(s.texture_cache, 0);
    // A pixel buffer that is not planar counts no planes and is its own plane 0.
    const std::size_t planes = CVPixelBufferGetPlaneCount(pixel_buffer);
    if (plane >= std::max<std::size_t>(planes, 1)) {
        throw Error(std::string(label) + ": plane " + std::to_string(plane) +
                    " of a pixel buffer with " + std::to_string(planes));
    }
    const std::size_t width = planes == 0 ? CVPixelBufferGetWidth(pixel_buffer)
                                          : CVPixelBufferGetWidthOfPlane(pixel_buffer, plane);
    const std::size_t height = planes == 0 ? CVPixelBufferGetHeight(pixel_buffer)
                                           : CVPixelBufferGetHeightOfPlane(pixel_buffer, plane);
    CVMetalTextureRef cv_texture = nullptr;
    std::string problem;
    id<MTLTexture> texture = nil;
    @autoreleasepool {
        NSDictionary* attributes = @{
            (__bridge NSString*)
            kCVMetalTextureUsage : @(MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite),
        };
        const CVReturn made = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault, s.texture_cache, pixel_buffer,
            (__bridge CFDictionaryRef)attributes, pixel_format, width, height, plane, &cv_texture);
        if (made != kCVReturnSuccess || cv_texture == nullptr) {
            problem = std::string(label) + ": CoreVideo could not view plane " +
                      std::to_string(plane) + " as a Metal texture (" + std::to_string(made) +
                      "); the pixel buffer must be IOSurface-backed and Metal compatible";
        } else {
            texture = CVMetalTextureGetTexture(cv_texture);
            if (texture == nil) {
                problem = std::string(label) + ": CoreVideo returned no texture";
            } else if (texture.pixelFormat != pixel_format) {
                problem = std::string(label) + ": CoreVideo returned a different pixel format";
            }
        }
    }
    if (!problem.empty()) {
        if (cv_texture != nullptr) {
            CFRelease(cv_texture);
        }
        throw Error(problem);
    }
    texture.label = to_ns(label);
    const Placement placement = s.add_to_set(texture, Residency::media);
    auto impl = std::make_unique<Texture::Impl>();
    impl->state = state_;
    impl->texture = texture;
    impl->cv_texture = cv_texture;
    impl->placement = placement;
    return Texture(std::move(impl), static_cast<std::uint32_t>(width),
                   static_cast<std::uint32_t>(height), format);
}

}  // namespace kinomtl::runtime
