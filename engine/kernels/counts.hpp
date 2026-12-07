// Counts, extents and offsets as the kernels take them: 32-bit, checked, a value outside the range
// refused with what it counts named; and the threadgroups that cover a count.
#pragma once

#include <cstdint>
#include <initializer_list>
#include <string_view>

namespace kinomtl::kernels {

// `value` as a kernel's uint32 or int32. Throws kinomtl::Error naming `what` for a value outside.
std::uint32_t u32(std::int64_t value, std::string_view what);
std::int32_t i32(std::int64_t value, std::string_view what);

// The product of nonnegative counts, refusing an intermediate outside signed 64-bit range.
std::int64_t checked_product(std::initializer_list<std::int64_t> factors, std::string_view what);
std::int64_t checked_sum(std::initializer_list<std::int64_t> terms, std::string_view what);

// The threadgroups of `per_group` items each that cover `count` items.
std::uint32_t groups(std::int64_t count, std::uint32_t per_group);

}  // namespace kinomtl::kernels
