// OpenEXR files of half-float RGB, written here: ImageIO's EXR writer passes every image through a
// near-identity color matrix, up to 1.8e-5 of each channel leaking into the others, and stamps
// sRGB primaries on it whatever it holds, while its reader is exact. A file here is single-part and
// scanline (version 2), its channels B, G and R in half float, ZIP-compressed in blocks of 16 lines
// as OpenEXR defines it (the bytes split into their even and odd halves, each byte after the first
// replaced by its difference from the one before plus 128, then zlib at level 4; a block that
// deflate does not shrink is stored raw), with the chromaticities of its primaries and a
// colorSpace string naming its encoding, the attributes upstream LTX's EXRs carry.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace kinomtl::media {

// CIE 1931 xy of red, green, blue and white, as EXR's chromaticities attribute holds them.
using ExrChromaticities = std::array<float, 8>;

// ITU-R BT.709's primaries with D65, and ACES AP1's with the ACES white point.
inline constexpr ExrChromaticities kRec709Chromaticities = {0.64f, 0.33f, 0.30f,   0.60f,
                                                            0.15f, 0.06f, 0.3127f, 0.3290f};
inline constexpr ExrChromaticities kAp1Chromaticities = {0.713f, 0.293f, 0.165f,   0.830f,
                                                         0.128f, 0.044f, 0.32168f, 0.33767f};

// Writes a frame to `path`, a new file, from `rows`: its pixels as an EXR stores them uncompressed,
// half float [height][3][width] (rows from the top, each row's B, G and R values in turn),
// little-endian. Returns the reason it cannot, or nothing.
std::string write_exr(const std::filesystem::path& path, std::span<const std::byte> rows,
                      std::int64_t width, std::int64_t height,
                      const ExrChromaticities& chromaticities, std::string_view color_space);

}  // namespace kinomtl::media
