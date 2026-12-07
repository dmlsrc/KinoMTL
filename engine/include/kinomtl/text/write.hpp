// The TOML writer: its value and document rendering, which the effective-configuration sidecar
// and printed configurations use.
#pragma once

#include <set>
#include <string>
#include <string_view>

#include "kinomtl/text/value.hpp"

namespace kinomtl::text {

// Standard-library shortest digits, with .0 added when needed to retain the real type;
// nan, inf and -inf for TOML's non-finite values.
std::string toml_float(double value);

// A string in double quotes, as TOML and JSON read it: the quote and backslash escaped, \b, \f,
// \n, \r and \t as such, any other control as \u00NN and DEL, which TOML does not take raw, as
// \u007F; other characters as they are. Refuses invalid UTF-8.
std::string quoted(std::string_view text);

// A value as a message shows it: as TOML spells it, an integer outside 64 bits by its digits, and a
// string with each character a message does not show as it is escaped (shown_as_is), a byte that
// is not UTF-8 as \xNN; null as null; and a date or a time, of which the tree keeps only the type,
// as "a date", "a time" or "a date-time".
std::string shown_value(const Value& value);

// One scalar, array or inline table. `multiline` writes a string as a multi-line literal when it
// holds no ''' and no control character but tab and newline; `stringify_large_int` writes an
// integer outside signed 64 bits as a quoted decimal, where any other integer that size throws
// kinomtl::Error.
std::string dump_value(const Value& value, bool multiline = false,
                       bool stringify_large_int = false);

// dump_config: the root's scalars, then each table that holds a value, a block per table with its
// [header], blocks a blank line apart, one trailing newline. `multiline` and `stringify` name the
// dotted paths those renderings apply to.
std::string dump_config(const Value& root, const std::set<std::string>& multiline = {},
                        const std::set<std::string>& stringify = {});

// Standard JSON with sorted keys, UTF-8 strings and finite numbers. Indented puts each member
// and item on its own line, two spaces deeper; compact has no whitespace. Throws kinomtl::Error
// for invalid UTF-8, non-finite numbers, or a date or time, which JSON cannot hold.
enum class JsonLayout { indented, compact };
std::string dump_json(const Value& value, JsonLayout layout);

}  // namespace kinomtl::text
