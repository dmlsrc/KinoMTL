// The EXR writer (media/exr_file.hpp) against ImageIO's EXR reader, which returns a file's half
// floats exactly. Frames of 37 rows, so that the last ZIP block holds 5 lines: a smooth gradient,
// which deflate shrinks, and seeded noise with negative values and highlights, whose blocks it
// does not, stored raw; one pixel wide and one pixel high as well. Every value reads back
// bit for bit in its channel, from both primaries' files; the header holds ZIP compression, the
// chromaticities given and the colorSpace string, and ImageIO reports the same chromaticities. A
// file that exists already is refused and left alone, and so are pixels of the wrong size.
#include "engine/media/exr_file.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <print>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "tests/support/harness.hpp"
#include "tests/support/imageio.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;

// A frame's B, G and R planes per row, half float [height][3][width], from a value per pixel and
// channel (0 red, 1 green, 2 blue).
template <class Value>
std::vector<_Float16> planar(int width, int height, Value value) {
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

// A little-endian T from the first bytes of `bytes`.
template <class T>
T read(std::span<const char> bytes) {
    std::array<char, sizeof(T)> raw{};
    std::ranges::copy(bytes.first(sizeof(T)), raw.begin());
    return std::bit_cast<T>(raw);
}

// The header's attributes by name: their raw values.
struct Header {
    std::uint8_t compression = 255;
    std::vector<float> chromaticities;
    std::string color_space;
};

Header header(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    const std::vector<char> bytes{std::istreambuf_iterator<char>(file),
                                  std::istreambuf_iterator<char>()};
    Header found;
    std::size_t at = 8;
    const auto text = [&]() {
        std::string value;
        while (at < bytes.size() && bytes[at] != 0) {
            value.push_back(bytes[at++]);
        }
        ++at;
        return value;
    };
    while (at < bytes.size() && bytes[at] != 0) {
        const std::string name = text();
        text();  // the type
        const auto size = read<std::int32_t>(std::span(bytes).subspan(at));
        at += sizeof(size);
        const auto value = std::span(bytes).subspan(at, static_cast<std::size_t>(size));
        if (name == "compression") {
            found.compression = static_cast<std::uint8_t>(value[0]);
        } else if (name == "chromaticities") {
            for (std::size_t i = 0; i < 8; ++i) {
                found.chromaticities.push_back(read<float>(value.subspan(i * 4, 4)));
            }
        } else if (name == "colorSpace") {
            found.color_space.assign(value.begin(), value.end());
        }
        at += static_cast<std::size_t>(size);
    }
    return found;
}

void check_frame(const fs::path& directory, const char* label, int width, int height,
                 const std::vector<_Float16>& rows, const media::ExrChromaticities& chromaticities,
                 std::string_view color_space) {
    const fs::path path = directory / (std::string(label) + ".exr");
    const std::string problem = media::write_exr(path, std::as_bytes(std::span(rows)), width,
                                                 height, chromaticities, color_space);
    KINOMTL_EXPECT(problem.empty(), std::string(label) + ": the frame is written: " + problem);
    const test::DecodedImage decoded = test::decode_image(path);
    KINOMTL_EXPECT(decoded.ok && decoded.width == width && decoded.height == height,
                   std::string(label) + ": ImageIO decodes a float frame of its size");
    std::size_t exact = 0;
    std::size_t count = 0;
    if (decoded.ok) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                for (int c = 0; c < 3; ++c) {
                    const auto written = static_cast<double>(
                        rows[static_cast<std::size_t>((y * 3 + 2 - c) * width + x)]);
                    exact +=
                        decoded.rgb[static_cast<std::size_t>((y * width + x) * 3 + c)] == written;
                    ++count;
                }
            }
        }
    }
    const Header found = header(path);
    std::print("{}: {:d} of {:d} values read back exactly, {:d} bytes, colorSpace \"{}\"\n", label,
               exact, count, fs::file_size(path), found.color_space);
    KINOMTL_EXPECT(count == static_cast<std::size_t>(width * height * 3) && exact == count,
                   std::string(label) + ": every value reads back bit for bit");
    KINOMTL_EXPECT(found.compression == 3, std::string(label) + ": the file is ZIP-compressed");
    KINOMTL_EXPECT(found.color_space == color_space,
                   std::string(label) + ": the colorSpace string is the one given");
    bool chromaticities_match =
        found.chromaticities.size() == 8 && decoded.chromaticities.size() == 8;
    for (std::size_t i = 0; chromaticities_match && i < 8; ++i) {
        chromaticities_match = found.chromaticities[i] == chromaticities[i] &&
                               std::fabs(decoded.chromaticities[i] - chromaticities[i]) < 1e-6;
    }
    KINOMTL_EXPECT(chromaticities_match,
                   std::string(label) + ": the header and ImageIO hold the chromaticities given");
}

void check_frames(const fs::path& directory) {
    constexpr int kWidth = 24;
    constexpr int kHeight = 37;  // two whole blocks of 16 lines, then 5
    const auto smooth =
        planar(kWidth, kHeight, [](int x, int y, int c) { return 0.05 * x + 0.02 * y + 0.3 * c; });
    std::mt19937_64 generator(20261108);
    std::normal_distribution<double> normal(0.0, 30.0);
    std::vector<double> draws(static_cast<std::size_t>(kWidth * kHeight * 3));
    for (double& draw : draws) {
        draw = normal(generator);
    }
    const auto noise = planar(kWidth, kHeight, [&](int x, int y, int c) {
        return draws[static_cast<std::size_t>((y * kWidth + x) * 3 + c)];
    });
    check_frame(directory, "smooth", kWidth, kHeight, smooth, media::kRec709Chromaticities,
                "Linear sRGB");
    check_frame(directory, "noise", kWidth, kHeight, noise, media::kAp1Chromaticities, "ACEScg");
    check_frame(directory, "column", 1, kHeight,
                planar(1, kHeight, [](int, int y, int c) { return -0.5 + 0.1 * y - c; }),
                media::kAp1Chromaticities, "ACEScct");
    check_frame(directory, "row", kWidth, 1,
                planar(kWidth, 1, [](int x, int, int c) { return 200.0 - x * c; }),
                media::kRec709Chromaticities, "Linear sRGB");
}

void check_refusals(const fs::path& directory) {
    const fs::path existing = directory / "existing.exr";
    std::ofstream(existing) << "not an image";
    const std::vector<_Float16> rows(2 * 2 * 3, static_cast<_Float16>(0.5f));
    const auto bytes = std::as_bytes(std::span(rows));
    const std::string over =
        media::write_exr(existing, bytes, 2, 2, media::kRec709Chromaticities, "Linear sRGB");
    std::ifstream contents(existing);
    std::string text;
    std::getline(contents, text);
    KINOMTL_EXPECT(over.find("cannot be created") != std::string::npos && text == "not an image",
                   "a file that exists is refused and left alone: " + over);
    const std::string short_rows = media::write_exr(directory / "short.exr", bytes.first(10), 2, 2,
                                                    media::kRec709Chromaticities, "ACEScg");
    KINOMTL_EXPECT(short_rows.find("not the frame's") != std::string::npos &&
                       !fs::exists(directory / "short.exr"),
                   "pixels of the wrong size are refused before a file is made: " + short_rows);
}

}  // namespace

int main() {
    return kinomtl::test::run("exr_file", [] {
        const test::TemporaryDirectory directory;
        check_frames(directory.path);
        check_refusals(directory.path);
    });
}
