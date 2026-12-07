// Image conditioning's input: the reader (media/image_reader.hpp) and the image kernel
// (kernels/image.hpp). The reader's refusals and their messages; page-aligned pixels of whole
// pages; a PNG's colors exactly, the top row first; gray as equal channels; straight alpha dropped
// without compositing; each of EXIF's eight orientations read from a TIFF, and a ninth shown as
// stored. The kernel against literal maps of the shown pixels for all eight orientations, at the
// shown size, where nothing is resized and each value is exactly 2 x / 255 - 1 in FP16; against the
// resize computed on the CPU, rows first in FP32 with each product and sum rounded apart, exactly,
// for crops of a wide image to a narrower and to a square target, an upscale, a crop of a tall
// image and an image turned by its orientation; and the cover crop's integers for a few sizes, the
// ceiling's overshoot among them. The PNGs and TIFFs are written here byte by byte, stored deflate
// blocks and all, so ImageIO's own writers are not what they test. An OpenEXR, written by KinoMTL's
// own writer (media/exr_file.hpp), reads as its float samples exactly, negative values, highlights
// and NaN among them, with the sample range that sees the NaN; its encoder input, resized as above
// and then taken as ACEScct codes of linear Rec.709, linear ACEScg or ACEScct codes as stored, lies
// within one FP16 spacing of the CPU's resize and an FP64 transform, and exactly on it for codes.
// A reference video's decoded BGRA frame, its alpha ignored, prepared at each fit: a pad that
// mirrors, one that repeats, a downscale by an inexact ratio, a frame one column wide, and crops
// that upscale and downscale; its codes, as LogC3 and an SDR frame with no working signal take
// them, exactly on the CPU's, and as ACEScct within one FP16 spacing of the CPU's resize after an
// FP64 transform. The fit's integers: the
// cat clip's sizes, half-to-even rounding both ways, a side kept at one pixel, the pads that mirror
// and that repeat, and the crop as the cover crop.
#include "engine/kernels/image.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numbers>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/kernels/hdr.hpp"
#include "engine/kernels/primaries.hpp"
#include "engine/media/exr_file.hpp"
#include "engine/media/image_reader.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/pixel_buffer.hpp"

namespace {

using namespace kinomtl;
using media::DecodedImage;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Storage;

// --- PNG files, byte by byte ---

std::uint32_t crc32(std::span<const std::uint8_t> data, std::uint32_t crc = 0) {
    crc = ~crc;
    for (const std::uint8_t byte : data) {
        crc ^= byte;
        for (int k = 0; k < 8; ++k) {
            crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

void put32(std::vector<std::uint8_t>& out, std::uint32_t value) {
    for (int shift = 24; shift >= 0; shift -= 8) {
        out.push_back(static_cast<std::uint8_t>(value >> shift));
    }
}

void chunk(std::vector<std::uint8_t>& png, std::string_view type,
           const std::vector<std::uint8_t>& data) {
    put32(png, static_cast<std::uint32_t>(data.size()));
    std::vector<std::uint8_t> body(type.begin(), type.end());
    body.insert(body.end(), data.begin(), data.end());
    png.insert(png.end(), body.begin(), body.end());
    put32(png, crc32(body));
}

// An untagged 8-bit PNG of `channels` 1 (gray), 3 (RGB) or 4 (straight RGBA) per pixel.
void write_png(const std::filesystem::path& path, int width, int height, int channels,
               const std::vector<std::uint8_t>& pixels) {
    std::vector<std::uint8_t> raw;
    const std::size_t row = static_cast<std::size_t>(width * channels);
    for (int y = 0; y < height; ++y) {
        raw.push_back(0);  // filter: none
        raw.insert(raw.end(), pixels.begin() + static_cast<std::ptrdiff_t>(y * row),
                   pixels.begin() + static_cast<std::ptrdiff_t>((y + 1) * row));
    }
    std::vector<std::uint8_t> z = {0x78, 0x01};
    for (std::size_t at = 0; at < raw.size() || at == 0; at += 65535) {
        const std::size_t n = std::min<std::size_t>(65535, raw.size() - at);
        z.push_back(at + n >= raw.size() ? 1 : 0);
        z.push_back(static_cast<std::uint8_t>(n));
        z.push_back(static_cast<std::uint8_t>(n >> 8));
        z.push_back(static_cast<std::uint8_t>(~n));
        z.push_back(static_cast<std::uint8_t>(~n >> 8));
        z.insert(z.end(), raw.begin() + static_cast<std::ptrdiff_t>(at),
                 raw.begin() + static_cast<std::ptrdiff_t>(at + n));
    }
    std::uint32_t a = 1;
    std::uint32_t b = 0;
    for (const std::uint8_t byte : raw) {
        a = (a + byte) % 65521;
        b = (b + a) % 65521;
    }
    put32(z, (b << 16) | a);
    std::vector<std::uint8_t> png = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    std::vector<std::uint8_t> header;
    put32(header, static_cast<std::uint32_t>(width));
    put32(header, static_cast<std::uint32_t>(height));
    const std::uint8_t color = channels == 1 ? 0 : channels == 3 ? 2 : 6;
    header.insert(header.end(), {8, color, 0, 0, 0});
    chunk(png, "IHDR", header);
    chunk(png, "IDAT", z);
    chunk(png, "IEND", {});
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
}

// A test pattern: every pixel different enough to tell where it came from.
std::vector<std::uint8_t> pattern(int width, int height) {
    std::vector<std::uint8_t> rgb;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            rgb.push_back(static_cast<std::uint8_t>(x * 7 % 256));
            rgb.push_back(static_cast<std::uint8_t>(y * 5 % 256));
            rgb.push_back(static_cast<std::uint8_t>((x + y) * 3 % 256));
        }
    }
    return rgb;
}

// An uncompressed RGB TIFF whose Orientation tag is `orientation`, byte by byte, so any value can
// be declared: ImageIO's writer keeps only EXIF's eight.
void write_tiff(const std::filesystem::path& path, int width, int height,
                const std::vector<std::uint8_t>& rgb, int orientation) {
    std::vector<std::uint8_t> tiff = {'I', 'I', 42, 0, 8, 0, 0, 0};
    const auto put16 = [&](std::uint32_t value) {
        tiff.push_back(static_cast<std::uint8_t>(value));
        tiff.push_back(static_cast<std::uint8_t>(value >> 8));
    };
    const auto put32le = [&](std::uint32_t value) {
        put16(value & 0xffffu);
        put16(value >> 16);
    };
    constexpr std::uint32_t kEntries = 11;
    constexpr std::uint32_t kBits = 8 + 2 + kEntries * 12 + 4;  // BitsPerSample's three values
    constexpr std::uint32_t kData = kBits + 6;
    const auto entry = [&](std::uint32_t tag, std::uint32_t type, std::uint32_t count,
                           std::uint32_t value) {
        put16(tag);
        put16(type);
        put32le(count);
        if (type == 3 && count == 1) {
            put16(value);
            put16(0);
        } else {
            put32le(value);
        }
    };
    const auto bytes = static_cast<std::uint32_t>(width * height * 3);
    put16(kEntries);
    entry(256, 4, 1, static_cast<std::uint32_t>(width));   // ImageWidth
    entry(257, 4, 1, static_cast<std::uint32_t>(height));  // ImageLength
    entry(258, 3, 3, kBits);                               // BitsPerSample
    entry(259, 3, 1, 1);                                   // Compression: none
    entry(262, 3, 1, 2);                                   // PhotometricInterpretation: RGB
    entry(273, 4, 1, kData);                               // StripOffsets
    entry(274, 3, 1, static_cast<std::uint32_t>(orientation));
    entry(277, 3, 1, 3);                                   // SamplesPerPixel
    entry(278, 4, 1, static_cast<std::uint32_t>(height));  // RowsPerStrip
    entry(279, 4, 1, bytes);                               // StripByteCounts
    entry(284, 3, 1, 1);                                   // PlanarConfiguration: chunky
    put32le(0);
    put16(8);
    put16(8);
    put16(8);
    tiff.insert(tiff.end(), rgb.begin(), rgb.end());
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<const char*>(tiff.data()),
               static_cast<std::streamsize>(tiff.size()));
}

// --- the shown image and its preparation, on the CPU ---

// The stored RGB pixels as shown under `orientation`, by literal coordinate maps.
std::vector<std::uint8_t> shown_pixels(const std::vector<std::uint8_t>& rgb, int width, int height,
                                       int orientation, int& shown_width, int& shown_height) {
    const bool turned = orientation >= 5;
    shown_width = turned ? height : width;
    shown_height = turned ? width : height;
    std::vector<std::uint8_t> out;
    for (int r = 0; r < shown_height; ++r) {
        for (int c = 0; c < shown_width; ++c) {
            int y = r;
            int x = c;
            switch (orientation) {
                case 2:
                    x = width - 1 - c;
                    break;
                case 3:
                    y = height - 1 - r;
                    x = width - 1 - c;
                    break;
                case 4:
                    y = height - 1 - r;
                    break;
                case 5:
                    y = c;
                    x = r;
                    break;
                case 6:
                    y = height - 1 - c;
                    x = r;
                    break;
                case 7:
                    y = height - 1 - c;
                    x = width - 1 - r;
                    break;
                case 8:
                    y = c;
                    x = width - 1 - r;
                    break;
                default:
                    break;
            }
            for (int k = 0; k < 3; ++k) {
                out.push_back(rgb[static_cast<std::size_t>((y * width + x) * 3 + k)]);
            }
        }
    }
    return out;
}

struct Taps {
    int first;
    int second;
    float weight;
};

Taps taps(int index, float step, int extent) {
    float y = static_cast<float>(index) + 0.5f;
    y = y * step;
    y = y - 0.5f;
    y = std::clamp(y, 0.0f, static_cast<float>(extent - 1));
    const float lower = std::floor(y);
    return {static_cast<int>(lower), std::min(static_cast<int>(lower) + 1, extent - 1), y - lower};
}

float blend(float a, float b, float weight) {
    const float kept = a * (1.0f - weight);
    const float taken = b * weight;
    return kept + taken;
}

// RGB pixels `x`, sw x sh, resized to nw x nh: bilinear, rows first in FP32, each product and sum
// rounded apart, as the kernels resize; `x` itself at its own size.
std::vector<float> resize(const std::vector<float>& x, int sw, int sh, int nw, int nh, float step_x,
                          float step_y) {
    if (nw == sw && nh == sh) {
        return x;
    }
    std::vector<float> rows(static_cast<std::size_t>(nh * sw * 3));
    for (int i = 0; i < nh; ++i) {
        const Taps t = taps(i, step_y, sh);
        for (int c = 0; c < sw * 3; ++c) {
            rows[static_cast<std::size_t>(i * sw * 3 + c)] =
                blend(x[static_cast<std::size_t>(t.first * sw * 3 + c)],
                      x[static_cast<std::size_t>(t.second * sw * 3 + c)], t.weight);
        }
    }
    std::vector<float> resized(static_cast<std::size_t>(nh * nw * 3));
    for (int j = 0; j < nw; ++j) {
        const Taps t = taps(j, step_x, sw);
        for (int i = 0; i < nh; ++i) {
            for (int k = 0; k < 3; ++k) {
                resized[static_cast<std::size_t>((i * nw + j) * 3 + k)] =
                    blend(rows[static_cast<std::size_t>((i * sw + t.first) * 3 + k)],
                          rows[static_cast<std::size_t>((i * sw + t.second) * 3 + k)], t.weight);
            }
        }
    }
    return resized;
}

// The expected input: the shown pixels as x / 255, cover-resized and cropped, then [th, tw, 3] F16
// values of 2 x - 1.
std::vector<_Float16> reference(const std::vector<std::uint8_t>& shown, int sw, int sh, int tw,
                                int th) {
    std::vector<float> x(shown.size());
    for (std::size_t i = 0; i < shown.size(); ++i) {
        x[i] = static_cast<float>(shown[i]) / 255.0f;
    }
    const kernels::CoverCrop crop = kernels::cover_crop(sw, sh, tw, th);
    const int nw = static_cast<int>(crop.resized_width);
    const int nh = static_cast<int>(crop.resized_height);
    const std::vector<float> resized = resize(x, sw, sh, nw, nh, crop.scale_x, crop.scale_y);
    std::vector<_Float16> out;
    for (int i = 0; i < th; ++i) {
        for (int j = 0; j < tw; ++j) {
            for (int k = 0; k < 3; ++k) {
                const float value = resized[static_cast<std::size_t>(
                    ((i + crop.top) * nw + j + crop.left) * 3 + k)];
                const float doubled = 2.0f * value;
                out.push_back(static_cast<_Float16>(doubled - 1.0f));
            }
        }
    }
    return out;
}

// --- running the kernel ---

// A kernel's patchified output, tw x th, as [th, tw, 3]: channel c * 16 + dx * 4 + dy of patch
// (y, x) holds color c of row 4 y + dy, column 4 x + dx.
std::vector<_Float16> unpatchified(const Buffer& out_buffer, int tw, int th) {
    const auto patches = out_buffer.bytes().values<_Float16>();
    std::vector<_Float16> out(static_cast<std::size_t>(th) * static_cast<std::size_t>(tw) * 3);
    for (int r = 0; r < th; ++r) {
        for (int c = 0; c < tw; ++c) {
            for (int k = 0; k < 3; ++k) {
                const std::size_t patch = static_cast<std::size_t>((r / 4) * (tw / 4) + c / 4);
                out[static_cast<std::size_t>((r * tw + c) * 3 + k)] =
                    patches[patch * 48 + static_cast<std::size_t>(k * 16 + (c % 4) * 4 + r % 4)];
            }
        }
    }
    return out;
}

// A new F16 output of tw x th pixels, patchified, every value NaN, so that what the kernel leaves
// unwritten shows.
Buffer nan_output(runtime::Gpu& gpu, int tw, int th, const char* label) {
    const std::size_t count = static_cast<std::size_t>(th) * static_cast<std::size_t>(tw) * 3;
    Buffer out = gpu.new_buffer(count * 2, Storage::shared, Residency::activations, label);
    std::vector<_Float16> nan(count, test::fp16_nan());
    out.bytes().copy_from(std::as_bytes(std::span(nan)).first(count * 2));
    return out;
}

// The kernel's output for `decoded` at tw x th, unpatchified to [th, tw, 3].
std::vector<_Float16> prepared(runtime::Gpu& gpu, const kernels::ImageKernels& kernels,
                               const DecodedImage& decoded, int tw, int th) {
    Buffer pixels = gpu.wrap_memory(runtime::HostBytes(decoded.pixels()), decoded.pages.memory,
                                    Residency::media, "image test pixels");
    const runtime::TensorView in =
        runtime::view(pixels, DType::u8, {decoded.height, decoded.width, 4});
    const Buffer out_buffer = nan_output(gpu, tw, th, "image test out");
    const runtime::TensorView out = runtime::view(out_buffer, DType::f16, {th / 4, tw / 4, 48});
    runtime::CommandBuffer commands = gpu.begin("image test");
    kernels::encode_image_in(kernels, commands, in, decoded.orientation, out);
    gpu.wait(gpu.commit(commands));
    return unpatchified(out_buffer, tw, th);
}

// The largest difference between two F16 vectors in units of FP16 spacing, NaN counting as
// infinitely far.
double spacings_apart(const std::vector<_Float16>& a, const std::vector<_Float16>& b) {
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        if (std::isnan(x) || std::isnan(y)) {
            return INFINITY;
        }
        const double magnitude = std::max(std::fabs(x), std::fabs(y));
        const double spacing = magnitude < 6.103515625e-05
                                   ? 5.9604644775390625e-08
                                   : std::ldexp(1.0, std::ilogb(magnitude) - 10);
        worst = std::max(worst, std::fabs(x - y) / spacing);
    }
    return worst;
}

// What reading `path` throws: its message, or "none".
std::string thrown(const std::filesystem::path& path) {
    return test::thrown([&] { media::read_image(path); });
}

// --- checks ---

void check_reader(const std::filesystem::path& dir) {
    const std::filesystem::path missing = dir / "missing.png";
    KINOMTL_EXPECT(thrown(missing) == "Image not found: " + missing.string(),
                   "a missing file: " + thrown(missing));
    // ImageIO opens any file; the decode is what fails.
    const std::filesystem::path text = dir / "notes.png";
    std::ofstream(text) << "not an image\n";
    KINOMTL_EXPECT(thrown(text) == "Failed to decode image " + text.string(),
                   "a file that is no image: " + thrown(text));
    KINOMTL_EXPECT(thrown(dir) == "Failed to open image " + dir.string() + ": unrecognized format",
                   "a directory: " + thrown(dir));

    const std::filesystem::path png = dir / "pattern.png";
    const std::vector<std::uint8_t> rgb = pattern(64, 48);
    write_png(png, 64, 48, 3, rgb);
    const DecodedImage image = media::read_image(png);
    const auto page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    KINOMTL_EXPECT(image.width == 64 && image.height == 48 && image.orientation == 1 &&
                       image.pages.length % page == 0 && image.pages.length >= 64 * 48 * 4 &&
                       reinterpret_cast<std::uintptr_t>(image.pixels().data()) % page == 0,
                   "the size, no orientation, whole page-aligned pages");
    bool exact = true;
    for (std::size_t p = 0; p < 64 * 48; ++p) {
        for (std::size_t k = 0; k < 3; ++k) {
            exact =
                exact && std::to_integer<std::uint8_t>(image.pixels()[p * 4 + k]) == rgb[p * 3 + k];
        }
    }
    KINOMTL_EXPECT(exact, "a PNG's colors exactly, the top row first");

    const std::filesystem::path gray = dir / "gray.png";
    write_png(gray, 8, 6, 1, std::vector<std::uint8_t>(48, 137));
    const DecodedImage g = media::read_image(gray);
    bool equal = g.width == 8 && g.height == 6;
    for (std::size_t p = 0; p < 48 && equal; ++p) {
        const auto v = g.pixels().subspan(p * 4, 4);
        equal = v[0] == v[1] && v[1] == v[2] && std::abs(std::to_integer<int>(v[0]) - 137) <= 2;
    }
    KINOMTL_EXPECT(equal, "gray decodes to equal channels within 2 of the stored value");

    const std::filesystem::path alpha = dir / "alpha.png";
    const std::vector<std::uint8_t> rgba = {255, 0,  0,  0,  0,   255, 0,  128,
                                            10,  20, 30, 64, 200, 100, 50, 255};
    write_png(alpha, 4, 1, 4, rgba);
    const DecodedImage a = media::read_image(alpha);
    bool kept = a.width == 4 && a.height == 1;
    for (std::size_t p = 0; p < 4 && kept; ++p) {
        kept = std::ranges::equal(a.pixels().subspan(p * 4, 3),
                                  std::as_bytes(std::span(rgba)).subspan(p * 4, 3));
    }
    KINOMTL_EXPECT(kept, "straight alpha dropped, the stored colors kept, transparent or not");
}

void check_orientations(runtime::Gpu& gpu, const kernels::ImageKernels& kernels,
                        const std::filesystem::path& dir) {
    const std::vector<std::uint8_t> rgb = pattern(32, 48);
    for (int orientation = 1; orientation <= 8; ++orientation) {
        const std::filesystem::path tiff =
            dir / ("oriented_" + std::to_string(orientation) + ".tiff");
        write_tiff(tiff, 32, 48, rgb, orientation);
        const DecodedImage image = media::read_image(tiff);
        bool stored = image.width == 32 && image.height == 48;
        for (std::size_t p = 0; p < 32 * 48 && stored; ++p) {
            stored = std::ranges::equal(image.pixels().subspan(p * 4, 3),
                                        std::as_bytes(std::span(rgb)).subspan(p * 3, 3));
        }
        const std::string name = "orientation " + std::to_string(orientation);
        KINOMTL_EXPECT(image.orientation == orientation && stored,
                       name + ": read from the file, the pixels as stored");
        int sw = 0;
        int sh = 0;
        const std::vector<std::uint8_t> shown = shown_pixels(rgb, 32, 48, orientation, sw, sh);
        KINOMTL_EXPECT(image.shown_width() == sw && image.shown_height() == sh,
                       name + ": the shown size");
        std::vector<_Float16> expected;
        for (const std::uint8_t code : shown) {
            const float x = static_cast<float>(code) / 255.0f;
            const float doubled = 2.0f * x;
            expected.push_back(static_cast<_Float16>(doubled - 1.0f));
        }
        const std::vector<_Float16> actual = prepared(gpu, kernels, image, sw, sh);
        KINOMTL_EXPECT(
            actual.size() == expected.size() &&
                std::ranges::equal(std::as_bytes(std::span(actual)).first(actual.size() * 2),
                                   std::as_bytes(std::span(expected)).first(actual.size() * 2)),
            name + ": the shown pixels as 2 x / 255 - 1 exactly, unresized; " +
                std::to_string(spacings_apart(actual, expected)) + " spacings apart");
    }
    // An orientation EXIF does not define shows the image as stored (ImageIO itself reports such a
    // file's orientation as 1).
    const std::filesystem::path odd = dir / "oriented_9.tiff";
    write_tiff(odd, 32, 48, rgb, 9);
    const DecodedImage as_stored = media::read_image(odd);
    KINOMTL_EXPECT(
        as_stored.orientation == 1 &&
            prepared(gpu, kernels, as_stored, 32, 48) ==
                prepared(gpu, kernels, media::read_image(dir / "oriented_1.tiff"), 32, 48),
        "a file declaring orientation 9 shows as stored");
}

void check_resize(runtime::Gpu& gpu, const kernels::ImageKernels& kernels,
                  const std::filesystem::path& dir) {
    const std::vector<std::uint8_t> wide = pattern(50, 30);
    const std::filesystem::path wide_png = dir / "wide.png";
    write_png(wide_png, 50, 30, 3, wide);
    const DecodedImage wide_image = media::read_image(wide_png);
    const std::vector<std::uint8_t> tall = pattern(28, 60);
    const std::filesystem::path tall_png = dir / "tall.png";
    write_png(tall_png, 28, 60, 3, tall);
    const DecodedImage tall_image = media::read_image(tall_png);
    // The tall pattern stored turned, shown 60 wide and 28 high.
    const std::filesystem::path turned_tiff = dir / "turned.tiff";
    write_tiff(turned_tiff, 28, 60, tall, 6);
    const DecodedImage turned_image = media::read_image(turned_tiff);
    int tsw = 0;
    int tsh = 0;
    const std::vector<std::uint8_t> turned_shown = shown_pixels(tall, 28, 60, 6, tsw, tsh);

    struct Case {
        const char* name;
        const DecodedImage* image;
        const std::vector<std::uint8_t>* shown;
        int sw;
        int sh;
        int tw;
        int th;
    };
    for (const Case& c : {Case{"a wide image cropped down", &wide_image, &wide, 50, 30, 32, 24},
                          Case{"a wide image upscaled", &wide_image, &wide, 50, 30, 64, 48},
                          Case{"a wide image to a square", &wide_image, &wide, 50, 30, 16, 16},
                          Case{"a tall image cropped", &tall_image, &tall, 28, 60, 24, 32},
                          Case{"a turned image", &turned_image, &turned_shown, tsw, tsh, 40, 20}}) {
        const std::vector<_Float16> expected = reference(*c.shown, c.sw, c.sh, c.tw, c.th);
        const std::vector<_Float16> actual = prepared(gpu, kernels, *c.image, c.tw, c.th);
        const double apart = spacings_apart(actual, expected);
        KINOMTL_EXPECT(apart == 0.0, std::string(c.name) + ": the CPU's resize exactly, not " +
                                         std::to_string(apart) + " FP16 spacings apart");
    }
}

// --- EXR conditions ---

// A frame's EXR rows, half float [height][3][width] (B, G, R), from a value per pixel and channel.
template <class Value>
std::vector<_Float16> exr_rows(int width, int height, Value value) {
    std::vector<_Float16> rows(static_cast<std::size_t>(width * height * 3));
    for (int y = 0; y < height; ++y) {
        for (int plane = 0; plane < 3; ++plane) {
            for (int x = 0; x < width; ++x) {
                rows[static_cast<std::size_t>((y * 3 + plane) * width + x)] =
                    static_cast<_Float16>(value(x, y, 2 - plane));
            }
        }
    }
    return rows;
}

DecodedImage written_exr(const std::filesystem::path& path, int width, int height,
                         const std::vector<_Float16>& rows) {
    const std::string problem = media::write_exr(path, std::as_bytes(std::span(rows)), width,
                                                 height, media::kRec709Chromaticities, "test");
    KINOMTL_EXPECT(problem.empty(), "the EXR is written: " + problem);
    return media::read_image(path);
}

void check_exr_reader(const std::filesystem::path& dir) {
    constexpr int kWidth = 7;
    constexpr int kHeight = 5;
    const auto value = [](int x, int y, int c) { return -0.5 + 0.75 * x - 0.3 * y + 40.0 * c; };
    const std::vector<_Float16> rows = exr_rows(kWidth, kHeight, value);
    const DecodedImage image = written_exr(dir / "plate.exr", kWidth, kHeight, rows);
    bool exact =
        image.exr && image.width == kWidth && image.height == kHeight && image.orientation == 1;
    const runtime::HostBytes pixels(image.pixels());
    for (int y = 0; exact && y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            for (int c = 0; c < 3; ++c) {
                exact = exact &&
                        pixels.load<float>(static_cast<std::size_t>((y * kWidth + x) * 4 + c)) ==
                            static_cast<float>(static_cast<_Float16>(value(x, y, c)));
            }
            exact = exact &&
                    pixels.load<float>(static_cast<std::size_t>((y * kWidth + x) * 4 + 3)) == 1.0f;
        }
    }
    KINOMTL_EXPECT(exact, "an EXR reads as its float samples exactly, RGBX with X 1");
    const media::SampleRange range = media::sample_range(image);
    KINOMTL_EXPECT(range.finite &&
                       range.lowest == static_cast<float>(static_cast<_Float16>(value(0, 4, 0))) &&
                       range.highest == static_cast<float>(static_cast<_Float16>(value(6, 0, 2))),
                   "the sample range is the least and greatest sample");
    std::vector<_Float16> with_nan = rows;
    with_nan[3] = test::fp16_nan();
    const DecodedImage bad = written_exr(dir / "nan.exr", kWidth, kHeight, with_nan);
    KINOMTL_EXPECT(!media::sample_range(bad).finite, "the sample range sees a NaN");
}

double acescct(double light) {
    const double x = std::max(light, 0.0);
    return std::clamp(
        x > 0.0078125 ? (std::log2(x) + 9.72) / 17.52 : 10.5402377416545 * x + 0.0729055341958355,
        0.0, 1.0);
}

// The expected EXR input: the stored samples cover-resized and cropped as reference() does it, in
// FP32, then as ACEScct codes in FP64, then 2 x - 1, rounded to F16.
std::vector<_Float16> exr_reference(const DecodedImage& image, int tw, int th,
                                    kernels::HdrAuthoring authoring) {
    const int sw = static_cast<int>(image.width);
    const int sh = static_cast<int>(image.height);
    const runtime::HostBytes pixels(image.pixels());
    std::vector<float> x(static_cast<std::size_t>(sw * sh * 3));
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = pixels.load<float>(i / 3 * 4 + i % 3);
    }
    const kernels::CoverCrop crop = kernels::cover_crop(sw, sh, tw, th);
    const int nw = static_cast<int>(crop.resized_width);
    const int nh = static_cast<int>(crop.resized_height);
    const std::vector<float> resized = resize(x, sw, sh, nw, nh, crop.scale_x, crop.scale_y);
    const kernels::Matrix3 m = kernels::primaries_matrix(
        authoring == kernels::HdrAuthoring::srgb_linear ? kernels::Primaries::rec709
                                                        : kernels::Primaries::acescg,
        kernels::Primaries::acescg);
    std::vector<_Float16> out;
    for (int i = 0; i < th; ++i) {
        for (int j = 0; j < tw; ++j) {
            const std::size_t at =
                static_cast<std::size_t>(((i + crop.top) * nw + j + crop.left) * 3);
            for (int k = 0; k < 3; ++k) {
                double code = resized[at + static_cast<std::size_t>(k)];
                if (authoring != kernels::HdrAuthoring::acescct) {
                    double light = 0.0;
                    for (int c = 0; c < 3; ++c) {
                        light += m[static_cast<std::size_t>(k * 3 + c)] *
                                 resized[at + static_cast<std::size_t>(c)];
                    }
                    code = acescct(light);
                }
                out.push_back(static_cast<_Float16>(2.0 * code - 1.0));
            }
        }
    }
    return out;
}

// The EXR kernel's output for `image` at tw x th, unpatchified to [th, tw, 3].
std::vector<_Float16> prepared_exr(runtime::Gpu& gpu, const kernels::ImageKernels& kernels,
                                   const DecodedImage& image, int tw, int th,
                                   kernels::HdrAuthoring authoring) {
    Buffer pixels = gpu.wrap_memory(runtime::HostBytes(image.pixels()), image.pages.memory,
                                    Residency::media, "exr test pixels");
    const Buffer out_buffer = nan_output(gpu, tw, th, "exr test out");
    runtime::CommandBuffer commands = gpu.begin("exr test");
    kernels::encode_image_in_exr(
        kernels, commands, runtime::view(pixels, DType::f32, {image.height, image.width, 4}),
        authoring, runtime::view(out_buffer, DType::f16, {th / 4, tw / 4, 48}));
    gpu.wait(gpu.commit(commands));
    return unpatchified(out_buffer, tw, th);
}

void check_exr_resize(runtime::Gpu& gpu, const kernels::ImageKernels& kernels,
                      const std::filesystem::path& dir) {
    // Linear light from below black to well past white, and ACEScct codes within [0, 1].
    const DecodedImage linear =
        written_exr(dir / "linear.exr", 50, 30, exr_rows(50, 30, [](int x, int y, int c) {
                        return -0.05 + 0.3 * x * (c + 1) * 0.1 + 0.4 * y - 0.02 * c;
                    }));
    const DecodedImage codes =
        written_exr(dir / "codes.exr", 50, 30, exr_rows(50, 30, [](int x, int y, int c) {
                        return 0.05 + 0.017 * x + 0.003 * y + 0.1 * c;
                    }));
    struct Case {
        const char* name;
        const DecodedImage* image;
        kernels::HdrAuthoring authoring;
        int tw;
        int th;
    };
    for (const Case& c :
         {Case{"linear Rec.709 cropped down", &linear, kernels::HdrAuthoring::srgb_linear, 32, 24},
          Case{"linear ACEScg upscaled", &linear, kernels::HdrAuthoring::acescg, 64, 48},
          Case{"ACEScct codes to a square", &codes, kernels::HdrAuthoring::acescct, 16, 16},
          Case{"linear Rec.709 at its own size", &linear, kernels::HdrAuthoring::srgb_linear, 48,
               28}}) {
        const std::vector<_Float16> expected = exr_reference(*c.image, c.tw, c.th, c.authoring);
        const std::vector<_Float16> actual =
            prepared_exr(gpu, kernels, *c.image, c.tw, c.th, c.authoring);
        const double apart = spacings_apart(actual, expected);
        const double allowed = c.authoring == kernels::HdrAuthoring::acescct ? 0.0 : 1.0;
        std::print("EXR {}: {:.2f} FP16 spacings from the CPU at most\n", c.name, apart);
        KINOMTL_EXPECT(apart <= allowed,
                       std::string(c.name) + ": within " + std::to_string(allowed) +
                           " FP16 spacings of the CPU, not " + std::to_string(apart));
    }
    test::expect_refused(
        [&] {
            Buffer pixels = gpu.wrap_memory(runtime::HostBytes(linear.pixels()),
                                            linear.pages.memory, Residency::media, "exr refusal");
            runtime::CommandBuffer commands = gpu.begin("exr refusal");
            Buffer out =
                gpu.new_buffer(16 * 16 * 3 * 2, Storage::shared, Residency::activations, "out");
            kernels::encode_image_in_exr(
                kernels, commands,
                runtime::view(pixels, DType::u8, {linear.height, linear.width, 4}),
                kernels::HdrAuthoring::acescg, runtime::view(out, DType::f16, {4, 4, 48}));
        },
        "8-bit pixels for an EXR", "an EXR's pixels must be dense F32");
}

// --- reference video frames ---

double srgb_linear(double code) {
    return code <= 0.04045 ? code / 12.92 : std::pow((code + 0.055) / 1.055, 2.4);
}

// A pad's index into a resized side of `extent`: itself within it, past it mirrored about the
// side's last index, or the last index.
int padded_index(int index, int extent, bool reflect) {
    if (index < extent) {
        return index;
    }
    return reflect && extent > 1 ? 2 * extent - 2 - index : extent - 1;
}

// The expected encoder input from a frame of RGB codes, fw x fh: each source pixel as x / 255 in
// FP32, for ACEScct through the sRGB EOTF, the matrix and the curve in FP64; the fit's resize as
// reference() does it; a pad's rows and columns mirrored or repeated, or a crop's rectangle; then
// 2 x - 1, rounded to F16, as [th, tw, 3].
std::vector<_Float16> reference_frame(const std::vector<std::uint8_t>& rgb, int fw, int fh, int tw,
                                      int th, kernels::ReferenceFit fit,
                                      std::optional<kernels::HdrWorking> working) {
    const kernels::Matrix3 m =
        kernels::primaries_matrix(kernels::Primaries::rec709, kernels::Primaries::acescg);
    std::vector<float> x(rgb.size());
    for (std::size_t p = 0; p < rgb.size() / 3; ++p) {
        std::array<float, 3> code{};
        for (std::size_t k = 0; k < 3; ++k) {
            code[k] = static_cast<float>(rgb[p * 3 + k]) / 255.0f;
        }
        for (std::size_t k = 0; k < 3; ++k) {
            if (working != kernels::HdrWorking::acescct) {
                x[p * 3 + k] = code[k];
                continue;
            }
            double light = 0.0;
            for (std::size_t c = 0; c < 3; ++c) {
                light += m[k * 3 + c] * srgb_linear(code[c]);
            }
            x[p * 3 + k] = static_cast<float>(acescct(light));
        }
    }
    const kernels::ReferenceGeometry g = kernels::reference_geometry(fw, fh, tw, th, fit);
    const int nw = static_cast<int>(g.resized_width);
    const int nh = static_cast<int>(g.resized_height);
    const std::vector<float> resized = resize(x, fw, fh, nw, nh, g.scale_x, g.scale_y);
    std::vector<_Float16> out;
    for (int i = 0; i < th; ++i) {
        const int r = padded_index(static_cast<int>(g.top) + i, nh, g.reflect);
        for (int j = 0; j < tw; ++j) {
            const int c = padded_index(static_cast<int>(g.left) + j, nw, g.reflect);
            for (int k = 0; k < 3; ++k) {
                const float doubled =
                    2.0f * resized[static_cast<std::size_t>((r * nw + c) * 3 + k)];
                out.push_back(static_cast<_Float16>(doubled - 1.0f));
            }
        }
    }
    return out;
}

// The reference kernel's output for a decoded BGRA frame of the RGB codes `rgb`, fw x fh, at
// tw x th, as [th, tw, 3]. Its alpha codes vary, for the kernel to ignore.
std::vector<_Float16> prepared_reference(runtime::Gpu& gpu, const kernels::ImageKernels& kernels,
                                         const std::vector<std::uint8_t>& rgb, int fw, int fh,
                                         int tw, int th, kernels::ReferenceFit fit,
                                         std::optional<kernels::HdrWorking> working,
                                         bool lanczos = false) {
    std::vector<std::uint8_t> bgra;
    for (std::size_t p = 0; p < rgb.size() / 3; ++p) {
        bgra.insert(bgra.end(), {rgb[p * 3 + 2], rgb[p * 3 + 1], rgb[p * 3],
                                 static_cast<std::uint8_t>(p * 13 % 256)});
    }
    const auto pixels = test::bgra_pixel_buffer(fw, fh, bgra);
    const runtime::Texture frame =
        gpu.plane_texture(pixels.get(), 0, runtime::PlaneFormat::rgba8_uint, "reference frame");
    const Buffer out_buffer = nan_output(gpu, tw, th, "reference test out");
    const auto output = runtime::view(out_buffer, DType::f16, {th / 4, tw / 4, 48});
    std::optional<kernels::ReferenceLanczos> plan;
    if (lanczos) {
        plan.emplace(gpu, frame.width(), frame.height(), tw, th, fit);
    }
    runtime::CommandBuffer commands = gpu.begin("reference test");
    if (plan) {
        plan->encode(kernels, commands, frame, output);
    } else {
        kernels::encode_reference_in(kernels, commands, frame, working, fit, output);
    }
    gpu.wait(gpu.commit(commands));
    return unpatchified(out_buffer, tw, th);
}

// Direct FP64 convolution over all source pixels. This computes the edge normalization from
// the definition, independently of the GPU's two passes and the host's table indexing.
std::vector<double> lanczos_weights(int source, int resized, int pixel) {
    const double step = static_cast<double>(source) / resized;
    const double center = (pixel + 0.5) * step - 0.5;
    const auto sinc = [](double x) {
        const double angle = std::numbers::pi * x;
        return x == 0.0 ? 1.0 : std::sin(angle) / angle;
    };
    std::vector<double> weights;
    double total = 0.0;
    for (int i = 0; i < source; ++i) {
        const double d = (i - center) / std::max(1.0, step);
        const double w = std::abs(d) < 3.0 ? sinc(d) * sinc(d / 3.0) : 0.0;
        weights.push_back(w);
        total += w;
    }
    for (double& w : weights) {
        w /= total;
    }
    return weights;
}

void check_reference_lanczos(runtime::Gpu& gpu, const kernels::ImageKernels& kernels) {
    using kernels::ReferenceFit;
    struct Case {
        int fw, fh, tw, th;
        ReferenceFit fit;
    };
    for (const Case c :
         {Case{7, 5, 16, 16, ReferenceFit::crop}, Case{61, 43, 12, 12, ReferenceFit::pad},
          Case{39, 13, 12, 12, ReferenceFit::pad}, Case{1, 17, 4, 8, ReferenceFit::pad},
          Case{48, 24, 8, 8, ReferenceFit::crop}, Case{16, 8, 16, 8, ReferenceFit::crop},
          Case{16, 8, 8, 8, ReferenceFit::crop}, Case{5, 5, 8, 8, ReferenceFit::pad}}) {
        auto rgb = pattern(c.fw, c.fh);
        for (int i = 0; i < c.fw * c.fh; ++i) {
            rgb[3 * i] = (i + i / c.fw) % 2 ? 255 : 0;
            rgb[3 * i + 2] = 59;
        }
        const auto g = kernels::reference_geometry(c.fw, c.fh, c.tw, c.th, c.fit);
        const auto out = prepared_reference(gpu, kernels, rgb, c.fw, c.fh, c.tw, c.th, c.fit,
                                            std::nullopt, true);
        if (g.resized_width == c.fw && g.resized_height == c.fh) {
            KINOMTL_EXPECT(out == prepared_reference(gpu, kernels, rgb, c.fw, c.fh, c.tw, c.th,
                                                     c.fit, std::nullopt),
                           "identity, crop-only, and pad-only Lanczos read the original codes");
            continue;
        }
        double worst = 0.0;
        for (int y = 0; y < c.th; ++y) {
            const auto wy =
                lanczos_weights(c.fh, static_cast<int>(g.resized_height),
                                padded_index(static_cast<int>(g.top) + y,
                                             static_cast<int>(g.resized_height), g.reflect));
            for (int x = 0; x < c.tw; ++x) {
                const auto wx =
                    lanczos_weights(c.fw, static_cast<int>(g.resized_width),
                                    padded_index(static_cast<int>(g.left) + x,
                                                 static_cast<int>(g.resized_width), g.reflect));
                std::array<double, 3> expected{};
                for (int r = 0; r < c.fh; ++r) {
                    for (int s = 0; s < c.fw; ++s) {
                        for (int k = 0; k < 3; ++k) {
                            expected[k] += wy[r] * wx[s] * rgb[(r * c.fw + s) * 3 + k];
                        }
                    }
                }
                for (int k = 0; k < 3; ++k) {
                    const double centered = 2.0 * std::clamp(expected[k] / 255.0, 0.0, 1.0) - 1.0;
                    const double actual = out[(y * c.tw + x) * 3 + k];
                    if (!std::isfinite(actual)) {
                        worst = std::numeric_limits<double>::infinity();
                    }
                    worst = std::max(worst, std::abs(actual - centered));
                }
            }
        }
        KINOMTL_EXPECT(worst < 0.00025, "Lanczos RGB against direct FP64 convolution, max error " +
                                            std::to_string(worst));
    }
}

void check_reference_geometry() {
    using kernels::ReferenceFit;
    const kernels::ReferenceGeometry cat =
        kernels::reference_geometry(448, 768, 320, 512, ReferenceFit::pad);
    KINOMTL_EXPECT(cat.resized_width == 299 && cat.resized_height == 512 && cat.left == 0 &&
                       cat.top == 0 && cat.reflect &&
                       cat.scale_x == static_cast<float>(448.0 / 299.0) && cat.scale_y == 1.5f,
                   "a 448x768 frame padded to 320x512: resized to 299x512, 21 columns mirrored");
    const kernels::ReferenceGeometry half =
        kernels::reference_geometry(448, 768, 224, 384, ReferenceFit::pad);
    KINOMTL_EXPECT(half.resized_width == 224 && half.resized_height == 384 &&
                       half.scale_x == 2.0f && half.scale_y == 2.0f,
                   "a frame halved exactly");
    const kernels::ReferenceGeometry fits =
        kernels::reference_geometry(22, 13, 24, 16, ReferenceFit::pad);
    KINOMTL_EXPECT(fits.resized_width == 22 && fits.resized_height == 13 && fits.scale_x == 1.0f &&
                       fits.scale_y == 1.0f && fits.reflect,
                   "a frame that fits is not upscaled, and pads of 2 and 3 mirror it");
    KINOMTL_EXPECT(!kernels::reference_geometry(6, 5, 16, 16, ReferenceFit::pad).reflect,
                   "a pad of 10 columns past a 6-column frame repeats its last");
    const kernels::ReferenceGeometry down =
        kernels::reference_geometry(8, 5, 4, 4, ReferenceFit::pad);
    const kernels::ReferenceGeometry up =
        kernels::reference_geometry(8, 7, 4, 4, ReferenceFit::pad);
    KINOMTL_EXPECT(down.resized_height == 2 && down.resized_width == 4 && !down.reflect &&
                       up.resized_height == 4 && up.resized_width == 4,
                   "resized sides of 2.5 and 3.5 round half to even, to 2 and 4");
    const kernels::ReferenceGeometry thin =
        kernels::reference_geometry(1, 8, 4, 4, ReferenceFit::pad);
    KINOMTL_EXPECT(thin.resized_width == 1 && thin.resized_height == 4 && !thin.reflect,
                   "a side that rounds to 0 keeps one pixel");
    const kernels::ReferenceGeometry crop =
        kernels::reference_geometry(448, 768, 512, 512, ReferenceFit::crop);
    const kernels::CoverCrop cover = kernels::cover_crop(448, 768, 512, 512);
    KINOMTL_EXPECT(crop.resized_width == cover.resized_width &&
                       crop.resized_height == cover.resized_height && crop.left == cover.left &&
                       crop.top == cover.top && crop.scale_x == cover.scale_x &&
                       crop.scale_y == cover.scale_y && !crop.reflect,
                   "a crop is an image's cover crop");
    test::expect_refused([] { kernels::reference_geometry(0, 8, 4, 4, ReferenceFit::pad); },
                         "a frame of no columns", "needs positive sizes");
}

void check_reference_frames(runtime::Gpu& gpu, const kernels::ImageKernels& kernels) {
    using kernels::ReferenceFit;
    struct Case {
        const char* name;
        int fw;
        int fh;
        int tw;
        int th;
        ReferenceFit fit;
    };
    for (const Case& c :
         {Case{"a pad of a frame that fits, mirrored", 22, 13, 24, 16, ReferenceFit::pad},
          Case{"a pad too long to mirror, repeated", 6, 5, 16, 16, ReferenceFit::pad},
          Case{"a downscale by an inexact ratio, mirrored below", 37, 23, 16, 16,
               ReferenceFit::pad},
          Case{"a frame one column wide", 1, 8, 4, 4, ReferenceFit::pad},
          Case{"a crop that upscales", 10, 6, 16, 16, ReferenceFit::crop},
          Case{"a crop that downscales", 40, 18, 16, 16, ReferenceFit::crop}}) {
        const std::vector<std::uint8_t> rgb = pattern(c.fw, c.fh);
        // LogC3 takes the codes as they are, as an SDR frame does with no working signal.
        for (const std::optional<kernels::HdrWorking> working :
             {std::optional(kernels::HdrWorking::logc3),
              std::optional(kernels::HdrWorking::acescct), std::optional<kernels::HdrWorking>()}) {
            const bool codes = working != kernels::HdrWorking::acescct;
            const std::vector<_Float16> expected =
                reference_frame(rgb, c.fw, c.fh, c.tw, c.th, c.fit, working);
            const std::vector<_Float16> actual =
                prepared_reference(gpu, kernels, rgb, c.fw, c.fh, c.tw, c.th, c.fit, working);
            const double apart = spacings_apart(actual, expected);
            const double allowed = codes ? 0.0 : 1.0;
            KINOMTL_EXPECT(apart <= allowed, std::string(c.name) +
                                                 (!working ? ", an SDR frame's codes"
                                                  : codes  ? ", the codes"
                                                           : ", as ACEScct") +
                                                 ": within " + std::to_string(allowed) +
                                                 " FP16 spacings of the CPU, not " +
                                                 std::to_string(apart));
        }
    }
    const auto x420 = test::x420_pixel_buffer(16, 16);
    const runtime::Texture luma =
        gpu.plane_texture(x420.get(), 0, runtime::PlaneFormat::r16_uint, "luma refusal");
    const Buffer out = nan_output(gpu, 16, 16, "reference refusal");
    test::expect_refused(
        [&] {
            runtime::CommandBuffer commands = gpu.begin("reference refusal");
            kernels::encode_reference_in(kernels, commands, luma, kernels::HdrWorking::logc3,
                                         ReferenceFit::pad,
                                         runtime::view(out, DType::f16, {4, 4, 48}));
        },
        "a luma plane for a reference frame", "a reference frame must be an rgba8_uint texture");
}

void check_cover_crop() {
    const kernels::CoverCrop hd = kernels::cover_crop(1920, 1080, 768, 448);
    KINOMTL_EXPECT(
        hd.resized_width == 797 && hd.resized_height == 448 && hd.left == 14 && hd.top == 0,
        "1920x1080 to 768x448: 797x448 at (14, 0)");
    const kernels::CoverCrop half = kernels::cover_crop(1920, 1080, 384, 224);
    KINOMTL_EXPECT(
        half.resized_width == 399 && half.resized_height == 224 && half.left == 7 && half.top == 0,
        "1920x1080 to 384x224: 399x224 at (7, 0)");
    const kernels::CoverCrop photo = kernels::cover_crop(4032, 3024, 768, 448);
    KINOMTL_EXPECT(photo.resized_width == 768 && photo.resized_height == 576 && photo.left == 0 &&
                       photo.top == 64,
                   "4032x3024 to 768x448: 768x576 at (0, 64)");
    const kernels::CoverCrop over = kernels::cover_crop(275, 100, 768, 256);
    KINOMTL_EXPECT(
        over.resized_width == 769 && over.left == 0 && over.resized_height == 280 && over.top == 12,
        "275 * (768 / 275) is 768.00000000000011 in double: 769 wide");
    const kernels::CoverCrop same = kernels::cover_crop(64, 48, 64, 48);
    KINOMTL_EXPECT(same.resized_width == 64 && same.resized_height == 48 && same.left == 0 &&
                       same.top == 0 && same.scale_x == 1.0f && same.scale_y == 1.0f,
                   "the target's own size: no resize, no crop");
    KINOMTL_EXPECT(hd.scale_x == static_cast<float>(1920.0 / 797.0) &&
                       hd.scale_y == static_cast<float>(1080.0 / 448.0),
                   "the steps: the quotients in double, rounded to FP32");
    const auto refused = [](std::int64_t source_width, std::int64_t source_height,
                            std::int64_t width, std::int64_t height) {
        try {
            kernels::cover_crop(source_width, source_height, width, height);
        } catch (const Error&) {
            return true;
        }
        return false;
    };
    constexpr auto maximum = std::numeric_limits<std::int64_t>::max();
    KINOMTL_EXPECT(refused(maximum, 1, 1, 2), "a cover width past signed 64 bits is refused");
    KINOMTL_EXPECT(refused(1, maximum, 2, 1), "a cover height past signed 64 bits is refused");
    KINOMTL_EXPECT(refused(maximum, 1, 1, 1),
                   "a resize rounded to exactly 2^63 is refused before integer conversion");
}

void check_refusals(runtime::Gpu& gpu, const kernels::ImageKernels& kernels) {
    Buffer pixels = gpu.new_buffer(16 * 16 * 4 + 4, Storage::shared, Residency::activations,
                                   "image refusal pixels");
    Buffer out = gpu.new_buffer(4 * 4 * 48 * 2 + 2, Storage::shared, Residency::activations,
                                "image refusal out");
    const runtime::TensorView in = runtime::view(pixels, DType::u8, {16, 16, 4});
    const runtime::TensorView output = runtime::view(out, DType::f16, {4, 4, 48}, 2);
    const auto refused = [&](const runtime::TensorView& a, int orientation,
                             const runtime::TensorView& b) {
        // Even an unexpectedly admitted invalid view is never submitted to the GPU.
        runtime::CommandBuffer commands = gpu.begin("image refusal");
        try {
            kernels::encode_image_in(kernels, commands, a, orientation, b);
        } catch (const Error&) {
            return true;
        }
        return false;
    };
    KINOMTL_EXPECT(refused(runtime::view(pixels, DType::u8, {16, 16, 3}), 1, output) &&
                       refused(runtime::view(pixels, DType::f16, {16, 8, 4}), 1, output) &&
                       refused(in, 0, output) && refused(in, 9, output) &&
                       refused(in, 1, runtime::view(out, DType::f16, {4, 4, 24})) &&
                       refused(in, 1, runtime::view(out, DType::f32, {2, 4, 48})),
                   "pixels or outputs of another type or shape, orientations outside 1 to 8");
    KINOMTL_EXPECT(!refused(in, 1, output), "aligned image views are admitted");
    KINOMTL_EXPECT(!refused(runtime::view(pixels, DType::u8, {16, 16, 4}, 4), 1, output),
                   "packed RGBA needs only four-byte input alignment");
    KINOMTL_EXPECT(refused(runtime::view(pixels, DType::u8, {16, 16, 4}, 2), 1, output),
                   "the packed RGBA input needs uchar4 alignment");
    KINOMTL_EXPECT(refused(in, 1, runtime::view(out, DType::f16, {4, 4, 48}, 1)),
                   "the output needs F16 alignment");

    // Both buffers fit, but covering this tall target would resize the wide source to 2^32.
    Buffer wide = gpu.new_buffer(65536 * 4, Storage::shared, Residency::activations,
                                 "wide image refusal pixels");
    Buffer tall = gpu.new_buffer(16384 * 48 * 2, Storage::shared, Residency::activations,
                                 "tall image refusal output");
    KINOMTL_EXPECT(refused(runtime::view(wide, DType::u8, {1, 65536, 4}), 1,
                           runtime::view(tall, DType::f16, {16384, 1, 48})),
                   "a cover resize past the kernel's 32-bit dimensions is refused");
}

}  // namespace

int main() {
    return test::run("image", [] {
        test::TemporaryDirectory dir;
        check_reader(dir.path);
        check_cover_crop();
        runtime::Gpu gpu;
        const kernels::ImageKernels kernels(gpu);
        check_orientations(gpu, kernels, dir.path);
        check_resize(gpu, kernels, dir.path);
        check_refusals(gpu, kernels);
        check_exr_reader(dir.path);
        check_exr_resize(gpu, kernels, dir.path);
        check_reference_geometry();
        check_reference_frames(gpu, kernels);
        check_reference_lanczos(gpu, kernels);
    });
}
