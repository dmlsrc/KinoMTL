// The engine's text rules: UTF-8 decoded strictly, refused with the first bad sequence's position
// and reason, or with each byte that is not UTF-8 reported separately; scalar values encoded at
// each length's bounds; Unicode's white
// space stripped from both ends, a byte that is not UTF-8 none of it, and ASCII's trimmed; and
// Unicode's decimal digits.

#include "kinomtl/text/unicode.hpp"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

using test::thrown;

// Each code point of `text`, read one at a time.
std::vector<std::optional<char32_t>> code_points(std::string_view text) {
    std::vector<std::optional<char32_t>> points;
    for (std::size_t at = 0; at < text.size();) {
        points.push_back(text::next_code_point(text, at));
    }
    return points;
}

void check_decoding() {
    KINOMTL_EXPECT(
        text::decode_utf8("a\xc3\xa9\xe3\x80\x80\xf0\x9f\x99\x82") == U"a\u00e9\u3000\U0001F642",
        "UTF-8 decodes to its code points");
    KINOMTL_EXPECT(
        text::is_valid_utf8("a\xc3\xa9") && !text::is_valid_utf8("a\xff") &&
            !text::is_valid_utf8("\xed\xa0\x80") && !text::is_valid_utf8("\xc0\xaf") &&
            !text::is_valid_utf8("\xe0\x80\xaf") && !text::is_valid_utf8("\xf0\x80\x80\xaf") &&
            !text::is_valid_utf8("\xf4\x90\x80\x80"),
        "a stray byte, an encoded surrogate, overlong forms and a code point past U+10FFFF "
        "are not UTF-8");
    KINOMTL_EXPECT(thrown([] { text::decode_utf8("x\xff"); }) ==
                       "invalid UTF-8 at byte 1 (\\xff): invalid start byte",
                   "a stray byte is refused with its value and position");
    KINOMTL_EXPECT(thrown([] { text::check_utf8("ab\xe3\x81"); }) ==
                       "invalid UTF-8 at bytes 2-3 (\\xe3\\x81): incomplete sequence",
                   "a truncated sequence is refused with its positions");
    KINOMTL_EXPECT(thrown([] { text::check_utf8("ok"); }) == "none", "UTF-8 passes the check");
    using Points = std::vector<std::optional<char32_t>>;
    KINOMTL_EXPECT(
        code_points("a\xe3\x81"
                    "b") == Points({U'a', std::nullopt, std::nullopt, U'b'}) &&
            code_points("\xed\xa0\x80") == Points({std::nullopt, std::nullopt, std::nullopt}) &&
            code_points("\xe3\x80\x80") == Points{U'\u3000'},
        "an invalid byte advances by one without inventing a code point");
}

void check_encoding() {
    std::string encoded;
    for (const char32_t code :
         {0x7F, 0x80, 0x7FF, 0x800, 0xD7FF, 0xE000, 0xFFFF, 0x10000, 0x10FFFF}) {
        text::append_utf8(encoded, code);
    }
    KINOMTL_EXPECT(encoded ==
                       "\x7f\xc2\x80\xdf\xbf\xe0\xa0\x80\xed\x9f\xbf\xee\x80\x80\xef\xbf\xbf"
                       "\xf0\x90\x80\x80\xf4\x8f\xbf\xbf",
                   "each scalar value at a length boundary encodes as UTF-8");
    KINOMTL_EXPECT(text::decode_utf8(encoded) ==
                       U"\u007f\u0080\u07ff\u0800\ud7ff\ue000\uffff\U00010000\U0010ffff",
                   "what is encoded decodes to the same code points");
}

void check_strips() {
    KINOMTL_EXPECT(text::strip_white_space("\xe3\x80\x80 x\x1c\xc2\x85") == "x",
                   "Unicode's whitespace and U+001C are stripped");
    KINOMTL_EXPECT(text::strip_white_space("\xe3\x80\x80\x80") == "\x80",
                   "a byte that is not UTF-8 is no whitespace, wherever it ends");
    KINOMTL_EXPECT(text::strip_white_space("\xe2\x80\x83\n").empty(),
                   "whitespace alone strips to nothing");
    KINOMTL_EXPECT(text::ascii_trim(" \t\n\v\f\rx y\r\n") == "x y",
                   "ASCII's spaces, tabs and line breaks are trimmed, not a space inside");
    KINOMTL_EXPECT(text::ascii_trim("\xe3\x80\x80x\xc2\xa0") == "\xe3\x80\x80x\xc2\xa0" &&
                       text::ascii_trim("\x1cx\x0b") == "\x1cx",
                   "Unicode's other white space and U+001C stay");
    KINOMTL_EXPECT(text::ascii_trim(" \t ").empty(), "spaces alone trim to nothing");
}

void check_digits() {
    KINOMTL_EXPECT(text::decimal_digit(U'7') == 7 && text::decimal_digit(0x0663) == 3 &&
                       text::decimal_digit(0x1D7CE) == 0 && text::decimal_digit(0x1D7FF) == 9 &&
                       text::decimal_digit(0x1FBF9) == 9,
                   "Unicode's decimal digits, ASCII's among them");
    KINOMTL_EXPECT(text::decimal_digit(0x066A) == -1 && text::decimal_digit(U'a') == -1 &&
                       text::decimal_digit(0x00B2) == -1 && text::decimal_digit(0xDCFF) == -1,
                   "a sign, a letter, a superscript and a surrogate are no digits");
}

}  // namespace

int main() {
    return kinomtl::test::run("unicode", [] {
        check_decoding();
        check_encoding();
        check_strips();
        check_digits();
    });
}
