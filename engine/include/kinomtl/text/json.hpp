// A JSON reader for documents KinoMTL parses into exact values. Foundation's parser drops a leading
// U+FEFF from each string, raw or escaped, which merges three pieces of Gemma 4's vocabulary into
// others; and on macOS 27 it reads a number with more digits than a double holds
// through NSDecimalNumber, up to 9 units in the last place from the nearest double, which a run
// log's timings have. This reader keeps both exact.
//
// Integers are exact to 128 bits, including every unsigned 64-bit seed. Reals use std::from_chars
// and must fit in a double. An object keeps member order and the last value of a repeated name.
// Strings must be Unicode: raw UTF-8 or escaped scalars, with no lone surrogate. Nonstandard
// numbers (NaN and Infinity) are refused. Nesting is limited and every read is bounded.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kinomtl::text {

class JsonValue {
   public:
    enum class Kind : std::uint8_t { null, boolean, integer, real, string, array, object };
    using Member = std::pair<std::string, JsonValue>;

    JsonValue() = default;

    Kind kind() const noexcept { return kind_; }
    bool is(Kind kind) const noexcept { return kind_ == kind; }
    // Each throws kinomtl::Error for a value of another kind.
    bool boolean() const;
    std::int64_t integer() const;  // and for an integer outside 64 bits
    __int128 wide_integer() const;
    double real() const;                // an integer or a real
    const std::string& string() const;  // UTF-8
    const std::vector<JsonValue>& array() const;
    const std::vector<Member>& members() const;  // in document order, repeats included

    // The last member named `name` of an object, or nullptr when it has none or is not an object.
    const JsonValue* find(std::string_view name) const;
    // False for null, false, 0, an empty string, array or object; true for any other value.
    bool truthy() const noexcept;

   private:
    friend class JsonParser;
    Kind kind_ = Kind::null;
    bool boolean_ = false;
    __int128 integer_ = 0;
    double real_ = 0.0;
    std::string string_;
    std::vector<JsonValue> array_;
    std::vector<Member> members_;
};

// Parses a whole document, skipping a UTF-8 byte order mark before it. Members at `skip`, each a
// path of member names from the root, are checked as JSON and left out of the result, so a large
// part a caller never reads costs no memory. Throws kinomtl::Error, naming the byte offset, for
// anything that is not JSON, nesting deeper than 256, an integer outside 128 bits, or a real
// outside double range.
JsonValue parse_json(std::span<const std::byte> document,
                     std::span<const std::vector<std::string_view>> skip = {});

}  // namespace kinomtl::text
