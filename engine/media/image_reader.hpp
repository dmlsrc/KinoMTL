// A still image as read_image reads one: ImageIO's first image of the file, drawn by CoreGraphics
// into 8-bit sRGB RGBX, the top row first, with the EXIF orientation the file declares. An 8-bit
// image with straight alpha is drawn without it, so a transparent pixel keeps its stored color; any
// other alpha layout is composited over black by the draw. The orientation is not applied here: the
// image kernel (kernels/image.hpp) reads the stored pixels through it.
//
// An OpenEXR is not drawn, for the draw would convert it: its samples are copied as ImageIO's
// exact EXR reader gives them, 16- or 32-bit floats, into FP32 RGBX, the first three channels its
// color, whatever primaries or encoding its header claims; what they hold is the run's to say
// (--hdr). An EXR has no orientation.
//
// The pixels sit in page-aligned memory of whole pages, which Metal wraps without a copy
// (runtime::Gpu::wrap_memory).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>

#include "engine/runtime/process.hpp"

namespace kinomtl::media {

struct DecodedImage {
    runtime::Pages pages;    // whole page-aligned pages: 4 bytes a pixel, or an EXR's 16
    std::int64_t width = 0;  // as stored, before the orientation
    std::int64_t height = 0;
    int orientation = 1;  // EXIF's 1 to 8; 1 for none and for any other value, which shows as is
    bool exr = false;     // an OpenEXR's float samples rather than 8-bit sRGB

    // RGBX, U8 or an EXR's FP32, row after row, the top row first, then the last page's padding.
    std::span<const std::byte> pixels() const [[clang::lifetimebound]] { return pages.bytes(); }
    // The size as shown, the orientation applied: width and height swap for 5 to 8.
    std::int64_t shown_width() const noexcept { return orientation >= 5 ? height : width; }
    std::int64_t shown_height() const noexcept { return orientation >= 5 ? width : height; }
};

// Throws kinomtl::Error: "Image not found: PATH" for a path with nothing there, "Failed to open
// image PATH: unrecognized format" for one ImageIO cannot open, such as a directory, and "Failed to
// decode image PATH" for a file whose first image it cannot decode, which is what a file of no
// image format gets, or an EXR whose samples ImageIO does not give as little-endian floats.
DecodedImage read_image(const std::filesystem::path& path);

// An EXR's color samples: whether every one is finite, and the least and greatest of the finite
// ones over the three channels.
struct SampleRange {
    bool finite = true;
    float lowest = 0.0f;
    float highest = 0.0f;
};
// Throws kinomtl::Error for an image that is not an EXR.
SampleRange sample_range(const DecodedImage& image);

}  // namespace kinomtl::media
