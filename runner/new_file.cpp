#include "runner/new_file.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>

#include "kinomtl/text/print.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::runner {

namespace {

void report_failure(std::string_view operation, const std::filesystem::path& destination,
                    const std::string& error) {
    text::print(stderr, "kinomtl: {} failed for {}: {}\n",
                operation.substr(0, operation.find('\0')),
                text::display_bytes(destination.native()).c_str(), error.c_str());
}

}  // namespace

bool write_new_file(std::string_view operation, const std::filesystem::path& destination,
                    std::string_view text, Leftovers* leftovers) {
    // O_EXCL fails on whatever is at the path, without following a link there.
    const int descriptor =
        ::open(destination.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
    if (descriptor < 0) {
        const int code = errno;
        if (code == EEXIST) {
            text::print(stderr,
                        "kinomtl: {} refused: output already exists: {}; choose another path "
                        "or remove the existing file\n",
                        operation.substr(0, operation.find('\0')),
                        text::display_bytes(destination.native()).c_str());
        } else {
            report_failure(operation, destination, std::strerror(code));
        }
        return false;
    }
    // Registered only once created, so that a signal never removes a file that was there before.
    const Leftover partial(leftovers, destination, Leftovers::Kind::file);
    int code = 0;
    for (std::size_t written = 0; written < text.size() && code == 0;) {
        const auto remaining = text.substr(written);
        const ssize_t count = ::write(descriptor, remaining.data(), remaining.size());
        if (count >= 0) {
            written += static_cast<std::size_t>(count);
        } else if (errno != EINTR) {
            code = errno;
        }
    }
    // A close that EINTR interrupts is no failure.
    if (::close(descriptor) != 0 && errno != EINTR && code == 0) {
        code = errno;
    }
    if (code != 0) {
        // The file it created is removed.
        ::unlink(destination.c_str());
        report_failure(operation, destination, std::strerror(code));
        return false;
    }
    return true;
}

}  // namespace kinomtl::runner
