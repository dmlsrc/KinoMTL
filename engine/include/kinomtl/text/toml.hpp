// A TOML reader, a port of tomllib's parser (CPython v3.15.0, Lib/tomllib/_parser.py and _re.py,
// MIT; see THIRD_PARTY_LICENSES.md), for TOML 1.1: an inline table may span lines, hold comments
// and end with a comma, a basic string takes \e and \xHH, and a time may leave out its seconds.
//
// A document it refuses is refused with the reason and its position, counted in characters after
// "\r\n" becomes "\n": "a is defined twice", "1979-13-01 is not a date", "\q is not an escape". The
// reader keeps to bounds of its own: an integer is held in 128 bits and one past them is refused,
// and arrays and inline tables nest at most 256 deep.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kinomtl/error.hpp"

namespace kinomtl::text {

class TomlValue {
   public:
    enum class Kind : std::uint8_t {
        boolean,
        integer,
        real,
        string,
        offset_datetime,  // a date and time with an offset from UTC
        local_datetime,
        local_date,
        local_time,
        array,
        table,
    };
    // A date, a time or both: a date's year from 1 to 9999; microseconds from a fraction's first
    // six digits, the rest dropped; the offset from UTC in minutes.
    struct DateTime {
        int year = 0, month = 0, day = 0;
        int hour = 0, minute = 0, second = 0, microsecond = 0;
        int offset_minutes = 0;
    };
    using Member = std::pair<std::string, TomlValue>;

    TomlValue() = default;

    Kind kind() const noexcept { return kind_; }
    bool is(Kind kind) const noexcept { return kind_ == kind; }
    // Each throws kinomtl::Error for a value of another kind.
    bool boolean() const;
    __int128 integer() const;
    double real() const;
    const std::string& string() const;  // UTF-8
    const DateTime& datetime() const;   // for any of the four date and time kinds
    const std::vector<TomlValue>& array() const;
    const std::vector<Member>& members() const;  // a table's, in document order

    // A table's member named `name`, or nullptr when it has none or is not a table.
    const TomlValue* find(std::string_view name) const;

   private:
    friend class TomlBuilder;
    Kind kind_ = Kind::table;
    bool boolean_ = false;
    __int128 integer_ = 0;
    double real_ = 0.0;
    std::string string_;
    DateTime datetime_;
    std::vector<TomlValue> array_;
    std::vector<Member> members_;
};

// A document the reader refuses: the reason, in TOML's terms with the key as TOML spells it, and
// where. what() is the whole text, "<reason> (at line L, column C)" or "<reason> (at the end of
// the document)".
class TomlError : public Error {
   public:
    TomlError(std::string reason, std::size_t line, std::size_t column, bool at_end);

    const std::string& reason() const noexcept { return reason_; }
    std::size_t line() const noexcept { return line_; }
    std::size_t column() const noexcept { return column_; }
    bool at_end() const noexcept { return at_end_; }

   private:
    std::string reason_;
    std::size_t line_;
    std::size_t column_;
    bool at_end_;
};

// Reads a whole document, its bytes well-formed UTF-8, into its root table. Throws TomlError for a
// document it refuses, and kinomtl::Error, naming the first bad byte's position and the reason,
// for bytes that are not UTF-8.
TomlValue parse_toml(std::span<const std::byte> document);
TomlValue parse_toml(std::string_view document);

}  // namespace kinomtl::text
