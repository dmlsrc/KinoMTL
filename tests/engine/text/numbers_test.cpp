// Numbers in text (kinomtl/text/numbers.hpp): integers, seeds, numbers and floats read whole as
// std::from_chars reads them, and what each refuses; a frame rate's fraction; a double's and a
// float's shortest spelling; an integer's digits.
#include "kinomtl/text/numbers.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

void check_integers() {
    KINOMTL_EXPECT(
        text::integer_text("768") == 768 && text::integer_text("-5") == -5 &&
            text::integer_text("007") == 7 &&
            text::integer_text("9223372036854775807") == std::numeric_limits<std::int64_t>::max(),
        "an optional minus and digits, leading zeros among them");
    for (const std::string_view text :
         {"", " 7", "7 ", "+7", "7_0", "7.0", "0x10", "9223372036854775808", "\xd9\xa7"}) {
        KINOMTL_EXPECT(!text::integer_text(text), "'" + std::string(text) + "' is no integer");
    }
    KINOMTL_EXPECT(
        text::unsigned_text("18446744073709551615") == std::numeric_limits<std::uint64_t>::max() &&
            text::unsigned_text("0") == 0u && text::unsigned_text("042") == 42u,
        "a seed's digits, from 0 to 2^64 - 1");
    for (const std::string_view text :
         {"", "-1", "-0", "+5", "18446744073709551616", "1,2", " 5", "5 "}) {
        KINOMTL_EXPECT(!text::unsigned_text(text), "'" + std::string(text) + "' is no seed");
    }
}

void check_numbers() {
    for (const auto& [text, value] : {std::pair{"0.5", 0.5},
                                      {"-0.25", -0.25},
                                      {"1e-1", 0.1},
                                      {"1E+1", 10.0},
                                      {".5", 0.5},
                                      {"5.", 5.0},
                                      {"inf", HUGE_VAL},
                                      {"-Infinity", -HUGE_VAL}}) {
        const std::optional<double> read = text::number_text(text);
        KINOMTL_EXPECT(read && *read == value, std::string(text) + " is a number");
    }
    KINOMTL_EXPECT(text::number_text("NaN") && std::isnan(*text::number_text("NaN")),
                   "nan in any case");
    for (const std::string_view text : {"", " 0.5", "0.5\t", "+1", "1_0", "1e", "e1", "0x1",
                                        "1.2.3", "--1", "1,5", "png", "1e400"}) {
        KINOMTL_EXPECT(!text::number_text(text), "'" + std::string(text) + "' is not a number");
    }
    // Just below the point halfway between two floats that a double holds exactly: read as a
    // float it rounds down once, where read as a double and narrowed it ties to the even float.
    const std::optional<float> once = text::float_text("1.00000017881393432617187499");
    KINOMTL_EXPECT(once && std::bit_cast<std::uint32_t>(*once) == 0x3f800001u &&
                       text::float_text("0.5") == 0.5f && !text::float_text("1e39") &&
                       !text::float_text("0.5f"),
                   "a float read whole and rounded once");
    KINOMTL_EXPECT(text::fraction_text("24000/1001") && !text::fraction_text("24/") &&
                       !text::fraction_text("/1") && !text::fraction_text("23.976/1") &&
                       !text::fraction_text("24"),
                   "a fraction: digits, one slash and digits");
}

void check_spellings() {
    KINOMTL_EXPECT(text::shortest(24.0) == "24" && text::shortest(0.9) == "0.9" &&
                       text::shortest(1e-05) == "1e-05" && text::shortest(-0.5) == "-0.5",
                   "a double in the shortest spelling that reads back");
    KINOMTL_EXPECT(text::shortest(0.1F) == "0.1" &&
                       text::shortest(static_cast<double>(0.1F)) == "0.10000000149011612",
                   "a float in the shortest spelling that reads back as the float");
    KINOMTL_EXPECT(text::decimal(0) == "0" && text::decimal(-5) == "-5" &&
                       text::decimal(static_cast<__int128>(1) << 64) == "18446744073709551616",
                   "an integer's digits, past 64 bits too");
}

}  // namespace

int main() {
    return kinomtl::test::run("numbers", [] {
        check_integers();
        check_numbers();
        check_spellings();
    });
}
