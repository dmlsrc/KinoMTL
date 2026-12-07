// A video's frame rate.
#pragma once

#include <cstdint>

namespace kinomtl {

// Frames per second as an exact fraction: 24, or 24000/1001.
struct FrameRate {
    std::int64_t numerator = 24;
    std::int64_t denominator = 1;
};

}  // namespace kinomtl
