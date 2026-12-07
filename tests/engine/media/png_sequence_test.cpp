// Decoded frames dumped for review: each frame an 8-bit RGB PNG tagged sRGB, named frame_000000.png
// onward across appends, every value round(clamp(v, 0, 1) * 255) of v = (x + 1) / 2 in FP32, so
// -1 is 0, 0 is 128 and +1 is 255, and values beyond [-1, 1] clamp; six digits in a name until the
// last frame's number needs more; the manifest beside them. The directory appears only once every
// frame and the manifest are written. A sequence left short, finished early or destroyed keeps its
// partial, NAME.partial-HEX, with the whole frames its appends wrote and without one an append
// that failed may have left; with no frames written it leaves nothing. An existing directory is
// refused and left as it was, and so are frames of another type or shape, or more than the
// sequence holds.
#include "engine/media/png_sequence.hpp"

#include <CoreFoundation/CFBase.h>
#include <CoreFoundation/CFData.h>
#include <CoreFoundation/CFDictionary.h>
#include <CoreFoundation/CFNumber.h>
#include <CoreFoundation/CFString.h>
#include <CoreFoundation/CFURL.h>
#include <CoreGraphics/CGDataProvider.h>
#include <CoreGraphics/CGImage.h>
#include <ImageIO/CGImageProperties.h>
#include <ImageIO/CGImageSource.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <print>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "engine/runtime/autorelease_pool.hpp"
#include "engine/runtime/core_foundation.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/json.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using runtime::DType;
using runtime::Released;
namespace fs = std::filesystem;

constexpr std::int64_t kWidth = 7, kHeight = 5;

// The mapping, in FP32, rounded by a cast of v * 255 + 0.5.
std::uint8_t expected_byte(_Float16 x) {
    float v = (static_cast<float>(x) + 1.0f) * 0.5f;
    v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    return static_cast<std::uint8_t>(v * 255.0f + 0.5f);
}

// Frame values: the anchors -1, 0, +1, two beyond the range and a spread between.
std::vector<_Float16> frame_values(std::int64_t frames) {
    std::vector<_Float16> values(static_cast<std::size_t>(frames * kHeight * kWidth * 3));
    const std::array<float, 5> anchors = {-1.0f, 0.0f, 1.0f, -1.5f, 1.5f};
    for (std::size_t i = 0; i < values.size(); ++i) {
        const float spread = std::sin(static_cast<float>(i) * 0.71f) * 1.1f;
        values[i] = static_cast<_Float16>(i < 5 ? anchors[i] : spread);
    }
    return values;
}

runtime::TensorView frames_view(std::vector<_Float16>& values, std::int64_t first,
                                std::int64_t count, DType dtype = DType::f16,
                                std::int64_t width = kWidth) {
    const std::vector<std::int64_t> shape = {count, kHeight, width, 3};
    return runtime::TensorView::dense(
        dtype, shape, 0,
        runtime::HostBytes(std::as_bytes(std::span(values)))
            .subspan(static_cast<std::size_t>(first * kHeight * kWidth * 3) * sizeof(_Float16)));
}

struct Png {
    bool read = false;
    std::int64_t width = 0, height = 0;
    std::size_t bits_per_component = 0;
    bool alpha = true;
    std::string profile;
    std::vector<std::uint8_t> rgb;  // [height, width, 3]
};

Png read_png(const fs::path& path) {
    Png png;
    const runtime::AutoreleasePool pool;
    const std::string name = path.string();
    const Released<CFURLRef> url{CFURLCreateFromFileSystemRepresentation(
        kCFAllocatorDefault, reinterpret_cast<const UInt8*>(name.data()),
        static_cast<CFIndex>(name.size()), false)};
    const Released<CGImageSourceRef> source{
        url != nullptr ? CGImageSourceCreateWithURL(url.get(), nullptr) : nullptr};
    if (source == nullptr) {
        return png;
    }
    const Released<CFDictionaryRef> properties{
        CGImageSourceCopyPropertiesAtIndex(source.get(), 0, nullptr)};
    if (properties != nullptr) {
        const auto profile = static_cast<CFStringRef>(
            CFDictionaryGetValue(properties.get(), kCGImagePropertyProfileName));
        std::array<char, 256> profile_name{};
        if (profile != nullptr && CFGetTypeID(profile) == CFStringGetTypeID() &&
            CFStringGetCString(profile, profile_name.data(), profile_name.size(),
                               kCFStringEncodingUTF8)) {
            png.profile = profile_name.data();
        }
        // ImageIO lists HasAlpha, as true, only for an image with alpha.
        const CFTypeRef alpha = CFDictionaryGetValue(properties.get(), kCGImagePropertyHasAlpha);
        png.alpha = alpha != nullptr && (CFGetTypeID(alpha) != CFBooleanGetTypeID() ||
                                         CFBooleanGetValue(static_cast<CFBooleanRef>(alpha)));
    }
    const Released<CGImageRef> image{CGImageSourceCreateImageAtIndex(source.get(), 0, nullptr)};
    if (image == nullptr) {
        return png;
    }
    png.width = static_cast<std::int64_t>(CGImageGetWidth(image.get()));
    png.height = static_cast<std::int64_t>(CGImageGetHeight(image.get()));
    png.bits_per_component = CGImageGetBitsPerComponent(image.get());
    const std::size_t pixel_bytes = CGImageGetBitsPerPixel(image.get()) / 8;
    const std::size_t row_bytes = CGImageGetBytesPerRow(image.get());
    const Released<CFDataRef> data{CGDataProviderCopyData(CGImageGetDataProvider(image.get()))};
    if (data == nullptr) {
        return png;
    }
    // The CFData owns this complete copy through the reads below. Byte elements need no extra
    // alignment, and indexed access retains the length supplied by the same owner.
#pragma clang unsafe_buffer_usage begin
    const std::span<const std::uint8_t> bytes(
        CFDataGetBytePtr(data.get()), static_cast<std::size_t>(CFDataGetLength(data.get())));
#pragma clang unsafe_buffer_usage end
    png.rgb.resize(static_cast<std::size_t>(png.width * png.height * 3));
    for (std::int64_t y = 0; y < png.height; ++y) {
        for (std::int64_t x = 0; x < png.width; ++x) {
            for (int c = 0; c < 3; ++c) {
                png.rgb[static_cast<std::size_t>((y * png.width + x) * 3 + c)] =
                    bytes[static_cast<std::size_t>(y) * row_bytes +
                          static_cast<std::size_t>(x) * pixel_bytes + static_cast<std::size_t>(c)];
            }
        }
    }
    png.read = pixel_bytes >= 3;
    return png;
}

std::set<std::string> entries(const fs::path& directory) {
    std::set<std::string> names;
    for (const fs::directory_entry& entry : fs::directory_iterator(directory)) {
        names.insert(entry.path().filename().string());
    }
    return names;
}

void check_sequence(const fs::path& parent) {
    constexpr std::int64_t kFrames = 3;
    std::vector<_Float16> values = frame_values(kFrames);
    const fs::path destination = parent / "clip_vae_frames";
    {
        media::PngSequence sequence(destination, nullptr, kWidth, kHeight, kFrames, {24, 1});
        sequence.append(frames_view(values, 0, 2));
        sequence.append(frames_view(values, 2, 1));
        KINOMTL_EXPECT(!fs::exists(destination) && sequence.written() == kFrames,
                       "every frame written, the directory is not there before finish");
        sequence.finish();
    }
    KINOMTL_EXPECT(fs::is_directory(destination), "finish moves the directory into place");
    const std::set<std::string> want = {"frame_000000.png", "frame_000001.png", "frame_000002.png",
                                        "manifest.json"};
    KINOMTL_EXPECT(entries(destination) == want,
                   "the directory holds frame_000000.png to frame_000002.png and manifest.json");
    KINOMTL_EXPECT(entries(parent) == std::set<std::string>{"clip_vae_frames"},
                   "nothing else is left beside it");

    std::size_t wrong = 0;
    bool images = true;
    for (std::int64_t f = 0; f < kFrames; ++f) {
        const Png png = read_png(destination / media::PngSequence::file_name(f, kFrames));
        images = images && png.read && png.width == kWidth && png.height == kHeight &&
                 png.bits_per_component == 8 && !png.alpha && png.profile == "sRGB IEC61966-2.1";
        if (!png.read) {
            continue;
        }
        for (std::size_t i = 0; i < png.rgb.size(); ++i) {
            wrong += png.rgb[i] !=
                     expected_byte(values[static_cast<std::size_t>(f) * png.rgb.size() + i]);
        }
        if (f == 0) {
            std::print("frame 0 starts {:d} {:d} {:d} {:d} {:d} for -1, 0, +1, -1.5, +1.5\n",
                       png.rgb[0], png.rgb[1], png.rgb[2], png.rgb[3], png.rgb[4]);
            KINOMTL_EXPECT(png.rgb[0] == 0 && png.rgb[1] == 128 && png.rgb[2] == 255 &&
                               png.rgb[3] == 0 && png.rgb[4] == 255,
                           "-1 is 0, 0 is 128, +1 is 255, and beyond the range clamps");
        }
    }
    KINOMTL_EXPECT(images, "each frame is a 7 x 5 8-bit RGB PNG without alpha, tagged sRGB");
    KINOMTL_EXPECT(wrong == 0, std::to_string(wrong) + " values differ from the mapping");

    std::ifstream file(destination / "manifest.json");
    std::stringstream contents;
    contents << file.rdbuf();
    const std::string json = contents.str();
    const text::JsonValue manifest = text::parse_json(std::as_bytes(std::span(json)));
    const text::JsonValue* signal = manifest.find("source_signal");
    const auto is_text = [](const text::JsonValue* value, std::string_view want) {
        return value != nullptr && value->is(text::JsonValue::Kind::string) &&
               value->string() == want;
    };
    const auto is_integer = [](const text::JsonValue* value, std::int64_t want) {
        return value != nullptr && value->is(text::JsonValue::Kind::integer) &&
               value->integer() == want;
    };
    const bool described =
        is_text(manifest.find("file_pattern"), "frame_%06d.png") &&
        is_text(manifest.find("format"), "png") && is_integer(manifest.find("frame_count"), 3) &&
        is_integer(manifest.find("schema_version"), 1) &&
        is_text(manifest.find("stored_dtype"), "uint8") &&
        is_text(manifest.find("value_mapping"), "round(clamp((source + 1) / 2, 0, 1) * 255)") &&
        signal != nullptr && is_text(signal->find("cadence"), "24/1") &&
        is_text(signal->find("dtype"), "float16") && is_integer(signal->find("width"), 7) &&
        is_integer(signal->find("height"), 5) && is_text(signal->find("layout"), "hwc-rgb") &&
        is_text(signal->find("matrix"), "rgb") && is_text(signal->find("primaries"), "rec709") &&
        is_text(signal->find("range"), "full") && is_text(signal->find("transfer"), "srgb") &&
        is_text(signal->find("value_domain"), "normalized-sdr") && manifest.members().size() == 7 &&
        signal->members().size() == 10;
    KINOMTL_EXPECT(described, "the manifest describes these frames:\n" + json);
}

void check_names() {
    KINOMTL_EXPECT(media::PngSequence::file_name(7, 1) == "frame_000007.png" &&
                       media::PngSequence::file_name(999999, 1000000) == "frame_999999.png" &&
                       media::PngSequence::file_name(5, 1000001) == "frame_0000005.png",
                   "six digits until the last frame's number needs more");
}

void check_refusals(const fs::path& parent) {
    std::vector<_Float16> values = frame_values(3);
    const auto refused = [](const auto& action) {
        try {
            action();
        } catch (const Error&) {
            return true;
        }
        return false;
    };

    // The partials beside `name` in `directory`, NAME.partial-HEX.
    const auto partials = [](const fs::path& directory, const std::string& name) {
        std::vector<fs::path> found;
        for (const std::string& entry : entries(directory)) {
            if (entry.starts_with(name + ".partial-") && entry.size() == name.size() + 25) {
                found.push_back(directory / entry);
            }
        }
        return found;
    };

    // Left short and finished early, then destroyed: its partial stays with its two whole frames,
    // and without the frame a failed append might have left, here planted.
    const fs::path unfinished = parent / "unfinished";
    fs::create_directory(unfinished);
    const fs::path short_run = unfinished / "short_vae_frames";
    {
        media::PngSequence sequence(short_run, nullptr, kWidth, kHeight, 3, {24, 1});
        sequence.append(frames_view(values, 0, 2));
        KINOMTL_EXPECT(refused([&] { sequence.finish(); }),
                       "finish refuses a sequence missing a frame");
        const std::vector<fs::path> partial = partials(unfinished, "short_vae_frames");
        KINOMTL_EXPECT(partial.size() == 1, "the sequence is written in a partial beside it");
        if (partial.size() == 1) {
            std::ofstream(partial[0] / "frame_000002.png") << "half a frame";
        }
    }
    const std::vector<fs::path> kept = partials(unfinished, "short_vae_frames");
    const std::set<std::string> two_frames = {"frame_000000.png", "frame_000001.png"};
    KINOMTL_EXPECT(!fs::exists(short_run) && kept.size() == 1 && entries(kept[0]) == two_frames,
                   "an unfinished sequence keeps its partial with the whole frames written");
    if (kept.size() == 1) {
        const Png png = read_png(kept[0] / "frame_000001.png");
        KINOMTL_EXPECT(png.read && png.width == kWidth && png.height == kHeight,
                       "a kept frame is a whole image");
    }
    // Destroyed with no frame written: nothing is left.
    {
        media::PngSequence sequence(unfinished / "empty_vae_frames", nullptr, kWidth, kHeight, 3,
                                    {24, 1});
    }
    KINOMTL_EXPECT(partials(unfinished, "empty_vae_frames").empty() &&
                       !fs::exists(unfinished / "empty_vae_frames"),
                   "a sequence with no frames written leaves nothing");

    // An existing directory is refused and left as it was.
    const fs::path taken_parent = parent / "taken";
    fs::create_directory(taken_parent);
    const fs::path taken = taken_parent / "taken_vae_frames";
    fs::create_directory(taken);
    std::ofstream(taken / "keep.txt") << "keep";
    KINOMTL_EXPECT(
        refused([&] { media::PngSequence(taken, nullptr, kWidth, kHeight, 3, {24, 1}); }),
        "an existing directory is refused");
    KINOMTL_EXPECT(entries(taken) == std::set<std::string>{"keep.txt"} &&
                       entries(taken_parent) == std::set<std::string>{"taken_vae_frames"},
                   "the existing directory is left as it was, with nothing beside it");

    // Frames of another type or shape, or past the sequence's end.
    media::PngSequence sequence(parent / "shapes_vae_frames", nullptr, kWidth, kHeight, 2, {24, 1});
    std::vector<_Float16> wider(static_cast<std::size_t>(kHeight * (kWidth + 1) * 3));
    KINOMTL_EXPECT(
        refused([&] { sequence.append(frames_view(wider, 0, 1, DType::f16, kWidth + 1)); }) &&
            refused([&] { sequence.append(frames_view(values, 0, 1, DType::bf16)); }) &&
            refused([&] { sequence.append(frames_view(values, 0, 3)); }) && sequence.written() == 0,
        "frames of another width or type, or more than the sequence holds, are refused");
}

}  // namespace

int main() {
    return kinomtl::test::run("png_sequence", [] {
        const test::TemporaryDirectory written;
        check_sequence(written.path);
        check_names();
        const test::TemporaryDirectory refusals;
        check_refusals(refusals.path);
    });
}
