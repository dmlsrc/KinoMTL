#include "kinomtl/whole_file.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cerrno>

namespace kinomtl {

std::expected<std::string, std::error_code> read_whole_file(const std::filesystem::path& path,
                                                            std::size_t limit) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return std::unexpected(std::error_code(errno, std::generic_category()));
    }
    // The descriptor, closed on every return.
    const struct Closer {
        int fd;
        ~Closer() { ::close(fd); }
    } closer{fd};
    struct stat info{};
    if (::fstat(fd, &info) == 0 && S_ISDIR(info.st_mode)) {
        return std::unexpected(std::make_error_code(std::errc::is_a_directory));
    }
    std::string bytes;
    std::array<char, 1 << 16> chunk;
    while (true) {
        const ssize_t got = ::read(fd, chunk.data(), chunk.size());
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            return std::unexpected(std::error_code(errno, std::generic_category()));
        }
        if (got == 0) {
            return bytes;
        }
        const auto count = static_cast<std::size_t>(got);
        if (count > limit - bytes.size()) {
            return std::unexpected(std::make_error_code(std::errc::file_too_large));
        }
        bytes.append(chunk.data(), count);
    }
}

}  // namespace kinomtl
