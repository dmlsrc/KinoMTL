#include "kinomtl/version.hpp"

#include <sys/sysctl.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <string>
#include <system_error>

#include "kinomtl/error.hpp"

namespace kinomtl {

const char* version() noexcept { return KINOMTL_VERSION; }

std::string os_version() {
    std::array<char, 32> buffer{};
    std::size_t size = buffer.size();
    if (sysctlbyname("kern.osproductversion", buffer.data(), &size, nullptr, 0) != 0) {
        const int error = errno;
        throw Error("the macOS version cannot be read: " + std::generic_category().message(error));
    }
    // "27.2" or "27.2.1": macOS leaves out a patch number of 0, which is written here.
    std::string text(buffer.data());
    for (auto points = std::ranges::count(text, '.'); points < 2; ++points) {
        text += ".0";
    }
    return text;
}

}  // namespace kinomtl
