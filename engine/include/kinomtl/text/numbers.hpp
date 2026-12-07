// Numbers in text, read and spelled through the standard library: an integer or a number read as
// std::from_chars reads one, in ASCII, an optional minus and no spaces, plus sign or underscores;
// a frame rate's fraction, N/D; and a number spelled in the shortest digits that read back.
#pragma once

#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>

namespace kinomtl::text {

// Whether `c` is an ASCII digit, 0 to 9.
bool ascii_digit(char c) noexcept;

// A decimal integer in 64 bits: an optional minus and digits. None for any other text.
std::optional<std::int64_t> integer_text(std::string_view text);

// A decimal integer from 0 to 2^64 - 1, digits alone, as a seed is given. None for any other text.
std::optional<std::uint64_t> unsigned_text(std::string_view text);

// A number as std::from_chars reads a double: an optional minus, digits with an optional point
// and exponent, or inf, infinity or nan in any case. None for any other text, or one past a
// double's range.
std::optional<double> number_text(std::string_view text);
// The same grammar read as a float, rounded once from the text rather than through a double,
// which can round differently. None for any other text, or one past a float's range.
std::optional<float> float_text(std::string_view text);

enum class NumberTextError { syntax, range };
// The same number grammar, distinguishing nonnumeric text from a whole number outside double's
// range. A shorthand can keep a literal path suffix while refusing an unrepresentable strength.
std::expected<double, NumberTextError> read_number_text(std::string_view text);

// Whether `text` is a fraction N/D: digits, one slash and digits, as a frame rate may be given.
bool fraction_text(std::string_view text) noexcept;

// A double in the shortest spelling that reads back as the same double, as 24, 0.9 or 1e-05; a
// float in the shortest that reads back as the same float, 0.1 for 0.1f.
std::string shortest(double value);
std::string shortest(float value);

// An integer's decimal digits, a minus before a negative one's.
std::string decimal(__int128 value);

}  // namespace kinomtl::text
