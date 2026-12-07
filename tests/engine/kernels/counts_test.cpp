// Counts as the kernels take them (counts.hpp): a count, extent or offset within 32 bits passes
// unchanged, and one outside is refused with what it counts named; and the threadgroups that cover
// a count round up, a count that needs more than 32 bits of them refused. Products of nonnegative
// extents retain their signed 64-bit boundary and reject negative factors and overflow.
#include "engine/kernels/counts.hpp"

#include <cstdint>
#include <limits>
#include <string>

#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

using test::thrown;

void check_u32() {
    KINOMTL_EXPECT(
        kernels::u32(0, "tokens") == 0 && kernels::u32(4294967295, "tokens") == 4294967295u,
        "a count within 32 bits passes unchanged");
    KINOMTL_EXPECT(thrown([] { kernels::u32(-1, "tokens"); }) ==
                       "tokens (-1) is outside the kernels' 32-bit range",
                   "a negative count is refused, named");
    KINOMTL_EXPECT(thrown([] { kernels::u32(4294967296, "tokens"); }) ==
                       "tokens (4294967296) is outside the kernels' 32-bit range",
                   "a count past 32 bits is refused, named");
}

void check_i32() {
    KINOMTL_EXPECT(kernels::i32(-2147483648, "offset") == -2147483647 - 1 &&
                       kernels::i32(2147483647, "offset") == 2147483647,
                   "an offset within 32 bits passes unchanged");
    KINOMTL_EXPECT(thrown([] { kernels::i32(2147483648, "offset"); }) ==
                       "offset (2147483648) is outside the kernels' 32-bit range",
                   "an offset past 32 bits is refused, named");
    KINOMTL_EXPECT(thrown([] { kernels::i32(-2147483649, "offset"); }) ==
                       "offset (-2147483649) is outside the kernels' 32-bit range",
                   "an offset below 32 bits is refused, named");
}

void check_groups() {
    KINOMTL_EXPECT(kernels::groups(0, 256) == 0 && kernels::groups(1, 256) == 1 &&
                       kernels::groups(256, 256) == 1 && kernels::groups(257, 256) == 2,
                   "threadgroups cover a count, rounding up");
    KINOMTL_EXPECT(thrown([] { kernels::groups(std::int64_t{1} << 40, 1); }) ==
                       "a dispatch's threadgroup count (1099511627776) is outside the kernels' "
                       "32-bit range",
                   "a dispatch of more than 32 bits of threadgroups is refused");
    constexpr auto max_count = std::numeric_limits<std::int64_t>::max();
    constexpr auto max_groups = std::numeric_limits<std::uint32_t>::max();
    KINOMTL_EXPECT(kernels::groups(max_groups, 1) == max_groups &&
                       kernels::groups(max_count, max_groups) == 2147483649u,
                   "ceil division handles the largest count without an overflowing addition");
    KINOMTL_EXPECT(thrown([] { kernels::groups(-1, 256); }) != "none",
                   "a negative dispatch count is refused");
    KINOMTL_EXPECT(thrown([] { kernels::groups(0, 0); }) != "none" &&
                       thrown([] { kernels::groups(1, 0); }) != "none",
                   "a zero threadgroup size is refused, including an empty dispatch");
    KINOMTL_EXPECT(thrown([=] { kernels::groups(std::int64_t{max_groups} + 1, 1); }) != "none",
                   "one threadgroup beyond the 32-bit limit is refused");
}

void check_products() {
    constexpr auto maximum = std::numeric_limits<std::int64_t>::max();
    KINOMTL_EXPECT(kernels::checked_product({}, "empty product") == 1 &&
                       kernels::checked_product({2, 3, 5}, "volume") == 30 &&
                       kernels::checked_product({maximum, 1}, "extent") == maximum &&
                       kernels::checked_product({maximum / 2, 2}, "extent") == maximum - 1,
                   "nonnegative products preserve their identity and signed 64-bit boundary");
    KINOMTL_EXPECT(kernels::checked_product({0, maximum, maximum}, "empty extent") == 0 &&
                       kernels::checked_product({maximum, 0}, "empty extent") == 0,
                   "a zero extent leaves a zero product");
    KINOMTL_EXPECT(thrown([=] {
                       kernels::checked_product({maximum / 2 + 1, 2}, "volume");
                   }).find("volume") != std::string::npos,
                   "the first product past signed 64 bits is refused with the extent named");
    KINOMTL_EXPECT(thrown([] { kernels::checked_product({-1}, "extent"); }) != "none" &&
                       thrown([] { kernels::checked_product({0, -1}, "extent"); }) != "none" &&
                       thrown([] {
                           kernels::checked_product({std::numeric_limits<std::int64_t>::min()},
                                                    "extent");
                       }) != "none",
                   "negative factors are refused, even after a zero factor");
}

void check_sums() {
    constexpr auto maximum = std::numeric_limits<std::int64_t>::max();
    KINOMTL_EXPECT(kernels::checked_sum({}, "empty sum") == 0 &&
                       kernels::checked_sum({maximum - 2, 2, 0}, "extent") == maximum,
                   "nonnegative sums preserve their identity and signed 64-bit boundary");
    KINOMTL_EXPECT(thrown([=] { kernels::checked_sum({maximum, 1}, "extent"); }) != "none" &&
                       thrown([] { kernels::checked_sum({1, -1}, "extent"); }) != "none",
                   "overflow and negative extents are refused before addition");
}

}  // namespace

int main() {
    return test::run("counts", [] {
        check_u32();
        check_i32();
        check_groups();
        check_products();
        check_sums();
    });
}
