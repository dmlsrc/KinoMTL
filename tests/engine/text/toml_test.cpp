// The TOML reader (kinomtl/text/toml.hpp) on tomllib's own test files (data/toml, CPython
// v3.15.0's Lib/test/test_tomllib/data), each valid one read to the values its JSON file gives and
// each invalid one refused; each refusal's reason and position; integers exact to 128 bits and
// floats to the nearest double; bytes that are not UTF-8 refused, the bytes, their position and the
// reason named; and the reader's bounds on integers, nesting and a key's parts.
#include "kinomtl/text/toml.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include "kinomtl/error.hpp"
#include "kinomtl/text/json.hpp"
#include "kinomtl/text/numbers.hpp"
#include "tests/support/files.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using text::TomlError;
using text::TomlValue;
using Kind = text::TomlValue::Kind;
namespace fs = std::filesystem;

using test::file_text;

// A float's comparison key: its exact value in hexadecimal, which tells every double apart; zeros
// are "0" and every NaN "nan".
std::string float_key(double value) {
    if (value == 0.0) {
        return "0";
    }
    if (std::isnan(value)) {
        return "nan";
    }
    if (std::isinf(value)) {
        return value < 0 ? "-inf" : "inf";
    }
    // Keep the normalized hexadecimal spelling, including subnormal values.
    int exponent = 0;
    const double significand = 2.0 * std::frexp(std::abs(value), &exponent);
    std::string digits = std::format("{:a}", significand);
    digits.resize(digits.find('p'));
    return std::format("{}0x{}p{:+d}", std::signbit(value) ? "-" : "", digits, exponent - 1);
}

double python_float(const std::string& text) {
    std::string digits;
    for (const char c : text) {
        if (c != '_') {
            digits.push_back(c);
        }
    }
    if (digits == "inf" || digits == "+inf") {
        return INFINITY;
    }
    if (digits == "-inf") {
        return -INFINITY;
    }
    if (digits == "nan" || digits == "+nan" || digits == "-nan") {
        return NAN;
    }
    // The C library's conversion, which the reader also uses (strtod_l in the C locale): this
    // checks the TOML grammar around it, not the rounding. digits owns a terminated string.
#pragma clang unsafe_buffer_usage begin
    const double value = std::strtod(digits.c_str(), nullptr);
#pragma clang unsafe_buffer_usage end
    return value;
}

// A date-time's comparison form: Z written as +00:00, a T between the date and the time, and a
// fraction's trailing zeros dropped; a local time's, its fraction's trailing zeros dropped.
std::string normalize_datetime(std::string text) {
    if (!text.empty() && (text.back() == 'z' || text.back() == 'Z')) {
        text = text.substr(0, text.size() - 1) + "+00:00";
    }
    const std::string date = text.substr(0, 10);
    const std::string rest = text.size() > 11 ? text.substr(11) : "";
    char sign = 0;
    if (rest.find('+') != std::string::npos) {
        sign = '+';
    } else if (rest.find('-') != std::string::npos) {
        sign = '-';
    }
    std::string time = rest, offset;
    if (sign != 0) {
        time = rest.substr(0, rest.find(sign));
        offset = rest.substr(rest.find(sign) + 1);
    }
    if (time.find('.') != std::string::npos) {
        time.erase(time.find_last_not_of('0') + 1);
    }
    return date + "T" + time + (sign != 0 ? std::string(1, sign) : "") + offset;
}

std::string normalize_localtime(std::string text) {
    if (text.find('.') != std::string::npos) {
        text.erase(text.find_last_not_of('0') + 1);
    }
    return text;
}

// A date, a time or both: YYYY-MM-DD, then THH:MM:SS (HH:MM:SS alone for a local time), .ffffff
// when the microseconds are not zero, and an offset as +HH:MM.
std::string isoformat(const text::TomlValue::DateTime& t, Kind kind) {
    std::string out;
    if (kind != Kind::local_time) {
        out += std::format("{:04d}-{:02d}-{:02d}", t.year, t.month, t.day);
    }
    if (kind == Kind::local_date) {
        return out;
    }
    out += std::format("{}{:02d}:{:02d}:{:02d}", kind == Kind::local_time ? "" : "T", t.hour,
                       t.minute, t.second);
    if (t.microsecond != 0) {
        out += std::format(".{:06d}", t.microsecond);
    }
    if (kind == Kind::offset_datetime) {
        const int minutes = std::abs(t.offset_minutes);
        out += std::format("{}{:02d}:{:02d}", t.offset_minutes < 0 ? '-' : '+', minutes / 60,
                           minutes % 60);
    }
    return out;
}

// A string keyed by its length, so no text in it can pass for a separator.
std::string keyed(const std::string& text) { return std::to_string(text.size()) + ":" + text; }

// A value tagged with its type, as the test files' JSON tags it, written out with each table's keys
// sorted, so tables compare equal whatever their order.
std::string tagged(const text::TomlValue& value) {
    switch (value.kind()) {
        case Kind::boolean:
            return std::string("bool:") + (value.boolean() ? "true" : "false");
        case Kind::integer:
            return "integer:" + text::decimal(value.integer());
        case Kind::real:
            return "float:" + float_key(value.real());
        case Kind::string:
            return "string:" + keyed(value.string());
        case Kind::offset_datetime:
            return "datetime:" + normalize_datetime(isoformat(value.datetime(), value.kind()));
        case Kind::local_datetime:
            return "datetime-local:" +
                   normalize_datetime(isoformat(value.datetime(), value.kind()));
        case Kind::local_date:
            return "date-local:" + isoformat(value.datetime(), value.kind());
        case Kind::local_time:
            return "time-local:" + normalize_localtime(isoformat(value.datetime(), value.kind()));
        case Kind::array: {
            std::string out = "[";
            for (const text::TomlValue& item : value.array()) {
                out += tagged(item) + ",";
            }
            return out + "]";
        }
        case Kind::table: {
            std::vector<std::string> members;
            for (const auto& [name, item] : value.members()) {
                members.push_back(keyed(name) + "=" + tagged(item));
            }
            std::sort(members.begin(), members.end());
            std::string out = "{";
            for (const std::string& member : members) {
                out += member + ",";
            }
            return out + "}";
        }
    }
    return "";
}

// An expected JSON file's value in tagged()'s form, floats, date-times and times keyed alike.
std::string expected(const text::JsonValue& value) {
    if (value.is(text::JsonValue::Kind::array)) {
        std::string out = "[";
        for (const text::JsonValue& item : value.array()) {
            out += expected(item) + ",";
        }
        return out + "]";
    }
    const text::JsonValue* type = value.find("type");
    const text::JsonValue* inner = value.find("value");
    if (type != nullptr && inner != nullptr) {
        const std::string& kind = type->string();
        if (kind == "array") {
            return expected(*inner);
        }
        const std::string& text = inner->string();
        if (kind == "float") {
            return "float:" + float_key(python_float(text));
        }
        if (kind == "datetime" || kind == "datetime-local") {
            return kind + ":" + normalize_datetime(text);
        }
        if (kind == "time-local") {
            return kind + ":" + normalize_localtime(text);
        }
        if (kind == "string") {
            return "string:" + keyed(text);
        }
        return kind + ":" + text;
    }
    std::vector<std::string> members;
    for (const auto& [name, item] : value.members()) {
        members.push_back(keyed(name) + "=" + expected(item));
    }
    std::sort(members.begin(), members.end());
    std::string out = "{";
    for (const std::string& member : members) {
        out += member + ",";
    }
    return out + "}";
}

std::vector<fs::path> toml_files(const fs::path& root) {
    std::vector<fs::path> out;
    for (const auto& entry : fs::recursive_directory_iterator(root)) {
        if (entry.is_regular_file() && entry.path().extension() == ".toml") {
            out.push_back(entry.path());
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

void check_vectors() {
    const fs::path root = KINOMTL_TOML_VECTORS;
    const std::vector<fs::path> valid = toml_files(root / "valid");
    const std::vector<fs::path> invalid = toml_files(root / "invalid");
    KINOMTL_EXPECT(valid.size() == 14 && invalid.size() == 50,
                   "the test data's 14 valid and 50 invalid files are there");
    for (const fs::path& path : valid) {
        const std::string name = fs::relative(path, root).string();
        try {
            const std::string json = file_text(fs::path(path).replace_extension(".json"));
            const std::string want = expected(text::parse_json(std::as_bytes(std::span(json))));
            const std::string got = tagged(text::parse_toml(file_text(path)));
            KINOMTL_EXPECT(got == want, name + " reads as " + got + ", not " + want);
        } catch (const Error& error) {
            KINOMTL_EXPECT(false, name + " is refused: " + error.what());
        }
    }
    for (const fs::path& path : invalid) {
        bool refused = false;
        try {
            text::parse_toml(file_text(path));
        } catch (const Error&) {
            refused = true;
        }
        KINOMTL_EXPECT(refused, fs::relative(path, root).string() + " is refused");
    }
}

// Each case's message: its reason in TOML's terms, the key as TOML spells it, then (at line L,
// column C) or (at the end of the document), a refusal of a key pointing at the key or its header.
// A date, a time, an offset or a number that does not read is refused as that, where the text
// after it would otherwise be.
void check_messages() {
    const std::string escapes =
        "; TOML takes \\b, \\t, \\n, \\f, \\r, \\e, \\\", \\\\, \\xHH, \\uHHHH and \\UHHHHHHHH";
    const std::pair<std::string, std::string> cases[] = {
        {"a = 1\nb = ", "expected a value (at the end of the document)"},
        {"b = c", "expected a value; a string takes quotes (at line 1, column 5)"},
        {"a = 1 b", "expected the end of the line (at line 1, column 7)"},
        {"width 768", "expected = after the key (at line 1, column 7)"},
        {"a. = 1", "expected a key (at line 1, column 4)"},
        {"[a", "expected ] to close the table header (at the end of the document)"},
        {"[[a]", "expected ]] to close the array of tables header (at line 1, column 4)"},
        {"x = [1 2]", "expected , or ] after the array's value (at line 1, column 8)"},
        {"x = {a = 1 b = 2}",
         "expected , or } after the inline table's value (at line 1, column 12)"},
        {"[a]\n[a]", "a is defined twice (at line 2, column 1)"},
        {"a.b = 1\n[a]", "a is defined twice (at line 2, column 1)"},
        {"[[a]]\n[a]", "a is defined twice (at line 2, column 1)"},
        {"a = 1\na = 2", "a is defined twice (at line 2, column 1)"},
        {"x = {a = 1, a = 2}", "a is defined twice (at line 1, column 13)"},
        {"[\"it's\"]\n[\"it's\"]", "\"it's\" is defined twice (at line 2, column 1)"},
        {"[\"\xc3\xa9\"]\n[\"\xc3\xa9\"]", "\"\xc3\xa9\" is defined twice (at line 2, column 1)"},
        {"[a.b]\n[a]\nb.c = 1",
         "a.b is already defined, and a dotted key cannot extend it (at line 3, column 1)"},
        {"a = {b = 1}\na.c = 2",
         "a is an inline table and cannot be extended (at line 2, column 1)"},
        {"x = {a = {b = 1}, a.c = 2}",
         "a is an inline table and cannot be extended (at line 1, column 19)"},
        {"a = [1]\n[[a]]", "a is an array and cannot be extended (at line 2, column 1)"},
        {"a = 'x'\n[a.b]", "a is a string, not a table (at line 2, column 1)"},
        {"a = 1\na.b = 2", "a is an integer, not a table (at line 2, column 1)"},
        {"x = {a = 1, a.b = 2}", "a is an integer, not a table (at line 1, column 13)"},
        {"x = 1\n[[x]]", "x is an integer, not an array of tables (at line 2, column 1)"},
        {"x = \"a", "the string is not closed (at the end of the document)"},
        {"x = 'a\nb'", "the string is not closed on its line (at line 1, column 7)"},
        {"x = 'a", "the string is not closed with an apostrophe (at the end of the document)"},
        {"x = '''abc",
         "the string is not closed with three apostrophes (at the end of the document)"},
        {"x = \"\\q\"", "\\q is not an escape" + escapes + " (at line 1, column 6)"},
        {"x = \"a\\ b\"", "a backslash must begin an escape" + escapes + " (at line 1, column 7)"},
        {"x = \"\"\"a \\   b\"\"\"",
         "only spaces may follow a backslash that ends a line (at line 1, column 14)"},
        {"x = \"\\x4\"", "\\x takes 2 hexadecimal digits (at line 1, column 6)"},
        {"x = \"\\ud800\"", "\\ud800 is not a Unicode scalar value (at line 1, column 6)"},
        {"x = \"a\x7f"
         "b\"",
         "a string cannot hold the control character U+007F (at line 1, column 7)"},
        {std::string("# comment \0", 11),
         "a comment cannot hold the control character U+0000 (at line 1, column 11)"},
        {"d = 2023-02-29", "2023-02-29 is not a date (at line 1, column 5)"},
        {"x = 0000-01-01", "0000-01-01 is not a date (at line 1, column 5)"},
        {"w = 1979-13-01", "1979-13-01 is not a date (at line 1, column 5)"},
        {"t = 24:00", "24:00 is not a time (at line 1, column 5)"},
        {"t = 07:32:60", "07:32:60 is not a time (at line 1, column 5)"},
        {"w = 1979-05-27T25:00:00", "25:00:00 is not a time (at line 1, column 16)"},
        {"w = 1979-05-27T07:32:00+25:00",
         "+25:00 is not an offset from UTC (at line 1, column 24)"},
        {"a = 0x", "0x is not a number (at line 1, column 5)"},
        {"a = 01", "01 is not a number (at line 1, column 5)"},
        {"a = 1__0", "1__0 is not a number (at line 1, column 5)"},
        {"a = 1.", "1. is not a number (at line 1, column 5)"},
        {"\xef\xbb\xbf"
         "a = 1",
         "the document begins with a byte order mark, which TOML does not take (at line 1, "
         "column 1)"},
        {"= 1", "expected a key, a table header or a comment (at line 1, column 1)"},
        {"a = 1\r\nb = 2\rc = 3", "expected the end of the line (at line 2, column 6)"},
    };
    for (const auto& [document, message] : cases) {
        std::string got = "nothing";
        try {
            text::parse_toml(document);
        } catch (const TomlError& error) {
            got = error.what();
        }
        KINOMTL_EXPECT(got == message, "a case gives " + got + ", not " + message);
    }
    try {
        text::parse_toml("a = 1\n\nb = c");
        KINOMTL_EXPECT(false, "an invalid value is refused");
    } catch (const TomlError& error) {
        KINOMTL_EXPECT(error.reason() == "expected a value; a string takes quotes" &&
                           error.line() == 3 && error.column() == 5 && !error.at_end(),
                       "an error carries its reason, line and column apart");
    }
}

text::TomlValue value_of(const std::string& text) {
    return *text::parse_toml("v = " + text).find("v");
}

std::string reason_of(const std::string& document) {
    try {
        text::parse_toml(document);
    } catch (const TomlError& error) {
        return error.reason();
    }
    return "nothing";
}

// Integers exact to 128 bits, in hexadecimal, octal and binary too; floats to the nearest double,
// overflowing to infinity and underflowing to a signed zero; underscores between digits; the sign
// of nan kept.
void check_values() {
    const std::pair<std::string, std::string> integers[] = {
        {"9223372036854775807", "9223372036854775807"},
        {"-9223372036854775808", "-9223372036854775808"},
        {"18446744073709551615", "18446744073709551615"},
        {"170141183460469231731687303715884105727", "170141183460469231731687303715884105727"},
        {"-170141183460469231731687303715884105728", "-170141183460469231731687303715884105728"},
        {"0x7FFF_FFFF", "2147483647"},
        {"0o755", "493"},
        {"0b1101", "13"},
        {"+42", "42"},
        {"-0", "0"},
        {"1_000", "1000"},
    };
    for (const auto& [text, want] : integers) {
        const text::TomlValue value = value_of(text);
        KINOMTL_EXPECT(value.is(Kind::integer) && text::decimal(value.integer()) == want,
                       text + " reads as the integer " + want);
    }
    const std::pair<std::string, double> floats[] = {
        {"1e400", INFINITY},
        {"-1e-400", -0.0},
        {"6.02214076e23", 6.02214076e23},
        {"0.1", 0.1},
        {"-0.0", -0.0},
        {"+inf", INFINITY},
        {"-inf", -INFINITY},
        {"3_141.5_9", 3141.59},
        {"1E+2", 100.0},
        {"2.2250738585072014e-308", 2.2250738585072014e-308},
    };
    for (const auto& [text, want] : floats) {
        const text::TomlValue value = value_of(text);
        KINOMTL_EXPECT(value.is(Kind::real) && value.real() == want &&
                           std::signbit(value.real()) == std::signbit(want),
                       text + " reads as the nearest double");
    }
    KINOMTL_EXPECT(std::isnan(value_of("nan").real()) && !std::signbit(value_of("nan").real()) &&
                       std::signbit(value_of("-nan").real()),
                   "nan and -nan keep their signs");

    // Dates: each month's days, February's 29th in leap years only.
    KINOMTL_EXPECT(
        value_of("2024-02-29").datetime().day == 29 && value_of("2000-02-29").datetime().day == 29,
        "February 29th is a date in 2024 and 2000");
    KINOMTL_EXPECT(reason_of("v = 1900-02-29") == "1900-02-29 is not a date",
                   "February 29th is not a date in 1900");
    const text::TomlValue offset = value_of("1979-05-27 07:32:59.5-07:30");
    KINOMTL_EXPECT(offset.is(Kind::offset_datetime) && offset.datetime().second == 59 &&
                       offset.datetime().microsecond == 500000 &&
                       offset.datetime().offset_minutes == -450,
                   "a date-time takes a space, a fraction and a negative offset");

    const text::TomlValue strings = text::parse_toml(
        "a = \"\\e\\x41\\u00e9\\U0001F600\"\r\n"
        "b = \"\"\"\r\nline\r\nnext \\\r\n   joined\"\"\"\n"
        "c = '''\n'quoted''''\n");
    KINOMTL_EXPECT(strings.find("a")->string() ==
                       "\x1b"
                       "A\xc3\xa9\xf0\x9f\x98\x80",
                   "escapes give their characters, \\e and \\xHH among them");
    KINOMTL_EXPECT(strings.find("b")->string() == "line\nnext joined",
                   "a multi-line string drops its first newline and a line-ending backslash's "
                   "whitespace, its \\r\\n read as \\n");
    KINOMTL_EXPECT(strings.find("c")->string() == "'quoted'",
                   "a literal multi-line string ends at its last three apostrophes");

    const text::TomlValue document = text::parse_toml(
        "b = 1\na = 2\n[t]\nz = 1\ny = { q = [1, 2,], p = {} }\n[[list]]\nx = 1\n[[list]]\n");
    std::vector<std::string> order;
    for (const auto& member : document.members()) {
        order.push_back(member.first);
    }
    KINOMTL_EXPECT((order == std::vector<std::string>{"b", "a", "t", "list"}),
                   "a table keeps its members in document order");
    KINOMTL_EXPECT(document.find("list")->array().size() == 2 &&
                       document.find("list")->array()[1].members().empty(),
                   "an array of tables holds a table for each header");
    KINOMTL_EXPECT(document.find("t")->find("y")->find("q")->array().size() == 2,
                   "an inline table's array may end with a comma");
}

// Bytes that are not UTF-8: each case's message names the bytes, their position and the reason.
void check_decoding() {
    const std::pair<std::string, std::string> cases[] = {
        {"a = '\xff'", "invalid UTF-8 at byte 5 (\\xff): invalid start byte"},
        {"a = '\xe2\x82'", "invalid UTF-8 at bytes 5-6 (\\xe2\\x82): invalid continuation byte"},
        {"a = '\xe2(\xa1'", "invalid UTF-8 at byte 5 (\\xe2): invalid continuation byte"},
        {"a = '\xed\xa0\x80'", "invalid UTF-8 at byte 5 (\\xed): invalid continuation byte"},
        {"a = '\xf0\x90"
         "A'",
         "invalid UTF-8 at bytes 5-6 (\\xf0\\x90): invalid continuation byte"},
        {"a = '\xc0\x80'", "invalid UTF-8 at byte 5 (\\xc0): invalid start byte"},
        {"a = '\xe0\x80\x80'", "invalid UTF-8 at byte 5 (\\xe0): invalid continuation byte"},
        {"a = '\xe2\x82", "invalid UTF-8 at bytes 5-6 (\\xe2\\x82): incomplete sequence"},
    };
    for (const auto& [document, message] : cases) {
        std::string got = "nothing";
        try {
            text::parse_toml(document);
        } catch (const Error& error) {
            got = error.what();
        }
        KINOMTL_EXPECT(got == message, "bytes that are not UTF-8 give " + got + ", not " + message);
    }
}

// The reader's bounds: 128-bit integers, 256 levels of nesting, and 1,000 parts to a key.
void check_bounds() {
    KINOMTL_EXPECT(reason_of("v = 170141183460469231731687303715884105728") ==
                       "the integer does not fit in 128 bits",
                   "an integer past 128 bits is refused");
    KINOMTL_EXPECT(reason_of("v = 0x8000_0000_0000_0000_0000_0000_0000_0000") ==
                       "the integer does not fit in 128 bits",
                   "a hexadecimal integer past 128 bits is refused");
    const auto nested = [](int depth) {
        return "v = " + std::string(static_cast<std::size_t>(depth), '[') +
               std::string(static_cast<std::size_t>(depth), ']');
    };
    KINOMTL_EXPECT(reason_of(nested(256)) == "nothing", "arrays nest 256 deep");
    KINOMTL_EXPECT(reason_of(nested(257)) == "arrays and inline tables nest more than 256 deep",
                   "arrays 257 deep are refused");
    std::string key = "k";
    for (int i = 1; i < 1000; ++i) {
        key += ".k";
    }
    KINOMTL_EXPECT(reason_of(key + " = 1") == "nothing", "a key takes 1,000 parts");
    KINOMTL_EXPECT(reason_of(key + ".k = 1") == "a key has more than 1000 parts",
                   "a key of 1,001 parts is refused");
}

}  // namespace

int main() {
    return kinomtl::test::run("toml", [] {
        check_vectors();
        check_messages();
        check_values();
        check_decoding();
        check_bounds();
    });
}
