// The clock the engine and its developer commands time their phases by, and the seconds since a
// point on it.
#pragma once

#include <chrono>

namespace kinomtl::runtime {

using Clock = std::chrono::steady_clock;

inline double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

}  // namespace kinomtl::runtime
