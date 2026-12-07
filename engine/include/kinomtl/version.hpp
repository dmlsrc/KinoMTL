// Version information for the command-line tool and run reports.
#pragma once

#include <string>

namespace kinomtl {

// The KinoMTL version, from the CMake project version.
const char* version() noexcept;

// The running macOS version, such as "27.0.1".
std::string os_version();

}  // namespace kinomtl
