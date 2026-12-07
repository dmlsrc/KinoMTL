#include "engine/media/exr_file.hpp"

#include <fcntl.h>
#include <unistd.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kinomtl::media {

namespace {

static_assert(std::endian::native == std::endian::little,
              "EXR's fields are little-endian, as this machine's are");

constexpr std::int64_t kLinesPerBlock = 16;  // ZIP_COMPRESSION's
constexpr int kZipLevel = 4;
constexpr std::uint8_t kZipCompression = 3;
constexpr std::int32_t kHalf = 1;  // the channel's pixel type

// A file's bytes as they are built.
class Bytes {
   public:
    void append(std::span<const std::byte> bytes) {
        data_.insert(data_.end(), bytes.begin(), bytes.end());
    }
    template <class T>
    void put(T value) {
        const auto bytes = std::bit_cast<std::array<std::byte, sizeof(T)>>(value);
        append(bytes);
    }
    // `text` and its terminating zero.
    void name(std::string_view text) {
        append(std::as_bytes(std::span(text)));
        put<std::uint8_t>(0);
    }
    // An attribute: its name, its type's name, its value's size and its value.
    void attribute(std::string_view name_text, std::string_view type, const Bytes& value) {
        name(name_text);
        name(type);
        put<std::int32_t>(static_cast<std::int32_t>(value.data_.size()));
        append(value.data_);
    }
    std::size_t size() const noexcept { return data_.size(); }
    std::span<const std::byte> view() const noexcept { return data_; }
    // Overwrites a value already put, at `offset`.
    void put_at(std::size_t offset, std::uint64_t value) {
        const auto bytes = std::bit_cast<std::array<std::byte, sizeof(value)>>(value);
        std::ranges::copy(bytes, std::span(data_).subspan(offset, bytes.size()).begin());
    }

   private:
    std::vector<std::byte> data_;
};

// A block in ZIP's form: deflated by zlib after OpenEXR's byte split and delta predictor. Empty
// when deflate does not shrink the block, which is then stored raw.
std::vector<std::byte> zip_block(std::span<const std::byte> raw) {
    const std::size_t count = raw.size();
    std::vector<unsigned char> shuffled(count);
    const std::size_t half = (count + 1) / 2;
    for (std::size_t i = 0; i < count; ++i) {
        shuffled[i % 2 == 0 ? i / 2 : half + i / 2] = static_cast<unsigned char>(raw[i]);
    }
    if (count > 0) {
        unsigned char previous = shuffled[0];
        for (std::size_t i = 1; i < count; ++i) {
            const unsigned char value = shuffled[i];
            shuffled[i] = static_cast<unsigned char>(value - previous + 128);
            previous = value;
        }
    }
    uLongf size = compressBound(static_cast<uLong>(count));
    std::vector<std::byte> packed(size);
    if (compress2(reinterpret_cast<Bytef*>(packed.data()), &size, shuffled.data(),
                  static_cast<uLong>(count), kZipLevel) != Z_OK ||
        size >= count) {
        return {};
    }
    packed.resize(size);
    return packed;
}

// Writes `bytes` to the new file `path`; the reason on failure.
std::string write_new_file(const std::filesystem::path& path, std::span<const std::byte> bytes) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
    if (fd < 0) {
        return "it cannot be created: " + std::string(std::strerror(errno));
    }
    std::string problem;
    while (!bytes.empty() && problem.empty()) {
        const ssize_t written = ::write(fd, bytes.data(), bytes.size());
        if (written > 0) {
            bytes = bytes.subspan(static_cast<std::size_t>(written));
        } else if (written < 0 && errno != EINTR) {
            problem = "writing it failed: " + std::string(std::strerror(errno));
        }
    }
    if (::close(fd) != 0 && problem.empty()) {
        problem = "closing it failed: " + std::string(std::strerror(errno));
    }
    return problem;
}

}  // namespace

std::string write_exr(const std::filesystem::path& path, std::span<const std::byte> rows,
                      std::int64_t width, std::int64_t height,
                      const ExrChromaticities& chromaticities, std::string_view color_space) {
    constexpr auto kLimit = std::numeric_limits<std::int32_t>::max();
    if (width <= 0 || height <= 0 || width > kLimit / 6 || height > kLimit) {
        return "a frame of " + std::to_string(width) + " x " + std::to_string(height) +
               " is not one to write";
    }
    const auto row_bytes = static_cast<std::size_t>(width) * 3 * sizeof(_Float16);
    if (rows.size() != row_bytes * static_cast<std::size_t>(height)) {
        return "its pixels are " + std::to_string(rows.size()) + " bytes, not the frame's " +
               std::to_string(row_bytes * static_cast<std::size_t>(height));
    }

    Bytes file;
    file.put<std::uint32_t>(20000630);  // the magic number
    file.put<std::uint32_t>(2);         // version 2: single-part, scanline, short names
    Bytes channels;
    for (const std::string_view channel : {"B", "G", "R"}) {
        channels.name(channel);
        channels.put<std::int32_t>(kHalf);
        channels.put<std::uint32_t>(0);  // pLinear and three reserved bytes
        channels.put<std::int32_t>(1);   // x sampling
        channels.put<std::int32_t>(1);   // y sampling
    }
    channels.put<std::uint8_t>(0);
    file.attribute("channels", "chlist", channels);
    Bytes compression;
    compression.put<std::uint8_t>(kZipCompression);
    file.attribute("compression", "compression", compression);
    Bytes window;
    for (const std::int32_t value :
         {0, 0, static_cast<std::int32_t>(width - 1), static_cast<std::int32_t>(height - 1)}) {
        window.put<std::int32_t>(value);
    }
    file.attribute("dataWindow", "box2i", window);
    file.attribute("displayWindow", "box2i", window);
    Bytes line_order;
    line_order.put<std::uint8_t>(0);  // increasing y
    file.attribute("lineOrder", "lineOrder", line_order);
    Bytes one;
    one.put<float>(1.0f);
    file.attribute("pixelAspectRatio", "float", one);
    Bytes center;
    center.put<float>(0.0f);
    center.put<float>(0.0f);
    file.attribute("screenWindowCenter", "v2f", center);
    file.attribute("screenWindowWidth", "float", one);
    Bytes primaries;
    for (const float value : chromaticities) {
        primaries.put<float>(value);
    }
    file.attribute("chromaticities", "chromaticities", primaries);
    Bytes space;
    space.append(std::as_bytes(std::span(color_space)));
    file.attribute("colorSpace", "string", space);
    file.put<std::uint8_t>(0);  // the header's end

    const auto blocks = static_cast<std::size_t>((height + kLinesPerBlock - 1) / kLinesPerBlock);
    const std::size_t offsets = file.size();
    for (std::size_t block = 0; block < blocks; ++block) {
        file.put<std::uint64_t>(0);
    }
    for (std::size_t block = 0; block < blocks; ++block) {
        const auto first = static_cast<std::int64_t>(block) * kLinesPerBlock;
        const std::int64_t lines = std::min(kLinesPerBlock, height - first);
        const std::span<const std::byte> raw =
            rows.subspan(static_cast<std::size_t>(first) * row_bytes,
                         static_cast<std::size_t>(lines) * row_bytes);
        file.put_at(offsets + block * sizeof(std::uint64_t), file.size());
        const std::vector<std::byte> packed = zip_block(raw);
        const std::span<const std::byte> stored = packed.empty() ? raw : std::span(packed);
        file.put<std::int32_t>(static_cast<std::int32_t>(first));
        file.put<std::int32_t>(static_cast<std::int32_t>(stored.size()));
        file.append(stored);
    }
    return write_new_file(path, file.view());
}

}  // namespace kinomtl::media
