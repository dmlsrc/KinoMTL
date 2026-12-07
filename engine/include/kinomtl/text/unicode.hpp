// Text's encoding and the Unicode properties KinoMTL reads it by: UTF-8, decoded strictly or with
// each byte that is not UTF-8 reported separately; Unicode's white space and U+001C to U+001F,
// which a prompt is stripped of at both ends; Unicode's decimal digits, which the tokenizer's
// vocabulary derivation reads; and ASCII lowercase and trimming, as configuration values are read.
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace kinomtl::text {

// The code point at text[at], with `at` moved past it: a well-formed UTF-8 sequence's (no
// overlong form, no surrogate, nothing past U+10FFFF), or, for a byte that does not start one,
// no value with `at` moved one byte. Any bytes read: a command line, the environment
// and file names may hold bytes that are not UTF-8.
std::optional<char32_t> next_code_point(std::string_view text, std::size_t& at) noexcept;

// The code points of `bytes`, which must be UTF-8. Throws kinomtl::Error naming the first sequence
// that is not, its zero-based byte offset and the reason, such as
// "invalid UTF-8 at byte 3 (\xff): invalid start byte".
std::u32string decode_utf8(std::string_view bytes);
// Throws as decode_utf8 does, and returns nothing.
void check_utf8(std::string_view bytes);
// Whether decode_utf8 reads `bytes`.
bool is_valid_utf8(std::string_view bytes) noexcept;

// `code` appended to `out` as UTF-8. `code` must be a Unicode scalar value: no surrogate, nothing
// past U+10FFFF.
void append_utf8(std::string& out, char32_t code);

// Whether `c` is Unicode's white space or one of U+001C to U+001F: U+0009 to U+000D, U+001C to
// U+0020, U+0085, U+00A0, U+1680, U+2000 to U+200A, U+2028, U+2029, U+202F, U+205F and U+3000.
bool is_white_space(char32_t c) noexcept;

// `text` without the white space at both ends (is_white_space). A byte that is not UTF-8 is no
// white space.
std::string_view strip_white_space(std::string_view text);

// The digit a Unicode decimal digit (general category Nd, Unicode 17.0) stands for, 0 to 9, or -1
// for any other character.
int decimal_digit(char32_t code) noexcept;

// `text` with A to Z lowered and every other byte as it is.
std::string ascii_lower(std::string_view text);

// `text` without ASCII's spaces, tabs and line breaks at both ends: space, \t, \n, \v, \f and
// \r. A configuration value is trimmed of these alone; a prompt is stripped of Unicode's white
// space (strip_white_space), which decides what the tokenizer reads.
std::string_view ascii_trim(std::string_view text) noexcept;

}  // namespace kinomtl::text
