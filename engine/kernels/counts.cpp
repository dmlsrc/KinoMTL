#include "engine/kernels/counts.hpp"

#include <limits>
#include <string>

#include "kinomtl/error.hpp"

namespace kinomtl::kernels {

std::uint32_t u32(std::int64_t value, std::string_view what) {
    if (value < 0 || value > std::int64_t{std::numeric_limits<std::uint32_t>::max()}) {
        throw Error(std::string(what) + " (" + std::to_string(value) +
                    ") is outside the kernels' 32-bit range");
    }
    return static_cast<std::uint32_t>(value);
}

std::int32_t i32(std::int64_t value, std::string_view what) {
    if (value < std::numeric_limits<std::int32_t>::min() ||
        value > std::numeric_limits<std::int32_t>::max()) {
        throw Error(std::string(what) + " (" + std::to_string(value) +
                    ") is outside the kernels' 32-bit range");
    }
    return static_cast<std::int32_t>(value);
}

std::uint32_t groups(std::int64_t count, std::uint32_t per_group) {
    if (count < 0 || per_group == 0) {
        throw Error("a dispatch needs a nonnegative count and positive threadgroup size");
    }
    return u32(count / per_group + (count % per_group != 0), "a dispatch's threadgroup count");
}

std::int64_t checked_product(std::initializer_list<std::int64_t> factors, std::string_view what) {
    std::int64_t result = 1;
    for (const std::int64_t factor : factors) {
        if (factor < 0 ||
            (factor != 0 && result > std::numeric_limits<std::int64_t>::max() / factor)) {
            throw Error(std::string(what) + " exceeds the nonnegative signed 64-bit count range");
        }
        result *= factor;
    }
    return result;
}

std::int64_t checked_sum(std::initializer_list<std::int64_t> terms, std::string_view what) {
    std::int64_t result = 0;
    for (const std::int64_t term : terms) {
        if (term < 0 || result > std::numeric_limits<std::int64_t>::max() - term) {
            throw Error(std::string(what) + " exceeds the nonnegative signed 64-bit count range");
        }
        result += term;
    }
    return result;
}

}  // namespace kinomtl::kernels
