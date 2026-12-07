// The JSON reader (kinomtl/text/json.hpp) on what a run log holds and Foundation's parser gets
// wrong, and text::from_json: a leading U+FEFF kept, raw or escaped; integers to 128 bits, the
// largest 64-bit seed among them, integer() refusing one outside 64 bits and the reader one outside
// 128; nonstandard numbers refused; two run-log timings Foundation rounds wrong, read to the
// nearest double; every lone surrogate refused; raw
// UTF-8 kept and raw text that is not UTF-8 refused; a member left out at a skip path; and a
// repeated name, which from_json keeps in its first place with its last value.
#include "kinomtl/text/json.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kinomtl/error.hpp"
#include "kinomtl/text/toml.hpp"
#include "kinomtl/text/value.hpp"
#include "kinomtl/text/write.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using Kind = text::JsonValue::Kind;
using V = text::Value;

text::JsonValue parse(std::string_view text,
                      std::span<const std::vector<std::string_view>> skip = {}) {
    return text::parse_json(std::as_bytes(std::span(text)), skip);
}

// The message parse_json refuses `text` with, or "none" when it reads it.
std::string refusal(std::string_view text) {
    return test::thrown([&] { parse(text); });
}

std::uint64_t bits(double value) { return std::bit_cast<std::uint64_t>(value); }

void check_strings() {
    KINOMTL_EXPECT(parse(R"(["\ufeffa"])").array()[0].string() ==
                       "\xef\xbb\xbf"
                       "a",
                   "an escaped leading U+FEFF is kept");
    KINOMTL_EXPECT(parse("[\"\xef\xbb\xbf"
                         "a\"]")
                           .array()[0]
                           .string() ==
                       "\xef\xbb\xbf"
                       "a",
                   "a raw leading U+FEFF is kept");
    KINOMTL_EXPECT(parse("\xef\xbb\xbf[]").array().empty(),
                   "a byte order mark before the document is its encoding's");
    for (const char* invalid : {R"(["\udc80"])", R"(["\udcff"])"}) {
        KINOMTL_EXPECT(refusal(invalid).starts_with("JSON: a lone low surrogate"),
                       "a former byte escape is not a Unicode character");
    }
    KINOMTL_EXPECT(parse(R"(["\ud83d\ude00"])").array()[0].string() == "\xf0\x9f\x98\x80",
                   "a surrogate pair is one character");
    KINOMTL_EXPECT(refusal(R"(["\udc7f"])").starts_with("JSON: a lone low surrogate"),
                   "a lone low surrogate below \\udc80 is refused: " + refusal(R"(["\udc7f"])"));
    KINOMTL_EXPECT(refusal(R"(["\ud800"])").starts_with("JSON: a lone high surrogate"),
                   "a lone high surrogate is refused: " + refusal(R"(["\ud800"])"));
    KINOMTL_EXPECT(
        parse("[\"\xc3\xa9\xf0\x9f\x98\x80\"]").array()[0].string() == "\xc3\xa9\xf0\x9f\x98\x80",
        "raw UTF-8 is kept as it is");
    for (const char* bad : {"[\"\xff\"]", "[\"\xc3\"]", "[\"\xe3\x81\"]", "[\"\xed\xa0\x80\"]",
                            "[\"\xc0\xaf\"]", "[\"\xf4\x90\x80\x80\"]"}) {
        KINOMTL_EXPECT(refusal(bad).starts_with("JSON: invalid UTF-8"),
                       "raw text that is not UTF-8 is refused: " + refusal(bad));
    }
}

void check_numbers() {
    constexpr auto top = static_cast<unsigned __int128>(1) << 127;
    const text::JsonValue integers = parse(
        "[18446744073709551615, -9223372036854775808, 170141183460469231731687303715884105727, "
        "-170141183460469231731687303715884105728, 7]");
    const std::vector<text::JsonValue>& n = integers.array();
    KINOMTL_EXPECT(n[0].wide_integer() == std::numeric_limits<std::uint64_t>::max(),
                   "the largest 64-bit seed is exact");
    KINOMTL_EXPECT(n[1].integer() == std::numeric_limits<std::int64_t>::min(),
                   "the smallest 64-bit integer reads as one");
    KINOMTL_EXPECT(n[2].wide_integer() == static_cast<__int128>(top - 1), "2^127 - 1 is exact");
    KINOMTL_EXPECT(n[3].wide_integer() == -static_cast<__int128>(top - 1) - 1, "-2^127 is exact");
    KINOMTL_EXPECT(n[4].integer() == 7 && n[4].real() == 7.0, "a small integer reads both ways");
    bool refused = false;
    try {
        (void)n[0].integer();
    } catch (const Error&) {
        refused = true;
    }
    KINOMTL_EXPECT(refused, "integer() refuses one outside 64 bits rather than wrap it");
    for (const char* past :
         {"[170141183460469231731687303715884105728]", "[-170141183460469231731687303715884105729]",
          "[1000000000000000000000000000000000000000000]"}) {
        KINOMTL_EXPECT(refusal(past) == "JSON: an integer outside 128 bits at byte 1",
                       std::string(past) + ": " + refusal(past));
    }

    const text::JsonValue reals =
        parse("[-0.0, 1.0, 0.0020548749999997895, 0.007479640366625517, 5e-324]");
    const std::vector<text::JsonValue>& r = reals.array();
    KINOMTL_EXPECT(std::signbit(r[0].real()) && r[0].real() == 0.0, "-0.0 keeps its sign");
    KINOMTL_EXPECT(r[1].is(Kind::real), "1.0 is a float, not an integer");
    // The nearest doubles to two timings Foundation reads 2 and 3 units in the last place off.
    KINOMTL_EXPECT(
        bits(r[2].real()) == 0x3f60d5629d840800 && bits(r[3].real()) == 0x3f7ea2f8ac2b0000,
        "the nearest double to each timing");
    KINOMTL_EXPECT(bits(r[4].real()) == 1, "the smallest subnormal remains nonzero");
    for (const char* invalid : {"NaN", "Infinity", "-Infinity", "1e400", "-1e400", "1e-400"}) {
        KINOMTL_EXPECT(refusal(invalid) != "none",
                       std::string("a nonstandard or out-of-range number is refused: ") + invalid);
    }
    KINOMTL_EXPECT(refusal("[-Infinit]") != "none", "-Infinit is not a number");
}

void check_objects() {
    const std::vector<std::vector<std::string_view>> skip = {{"model", "merges"}};
    const text::JsonValue doc = parse(
        R"({"b": 1, "model": {"merges": [1, [2, {"x": 3}]], "vocab": {"a": 0}}, "b": 2})", skip);
    KINOMTL_EXPECT(
        doc.find("model")->find("merges") == nullptr && doc.find("model")->find("vocab") != nullptr,
        "a member at a skip path is left out, its neighbors kept");
    KINOMTL_EXPECT(doc.find("b")->integer() == 2, "a repeated name reads as its last value");

    const V table = text::from_json(doc);
    KINOMTL_EXPECT(table.members().size() == 2 && table.members()[0].first == "b" &&
                       table.members()[0].second == V::from_integer(2),
                   "from_json keeps a repeated name in its first place with its last value");
    const V values =
        text::from_json(parse(R"({"z": null, "a": [true, 18446744073709551615, 1.5, "s"]})"));
    const V* a = values.find("a");
    KINOMTL_EXPECT(values.members()[0].first == "z" && values.find("z")->is(V::Kind::null),
                   "from_json keeps member order and null");
    KINOMTL_EXPECT(
        a != nullptr && a->items().size() == 4 && a->items()[0] == V::from_bool(true) &&
            a->items()[1] == V::from_integer(std::numeric_limits<std::uint64_t>::max()) &&
            a->items()[2] == V::from_real(1.5) && a->items()[3] == V::from_string("s"),
        "from_json keeps each value's kind and a 64-bit unsigned seed");
}

void check_writer() {
    V sample;
    sample.set("z", V::make_array());
    sample.set("s", V::from_string("\xc3\xa9"));
    sample.set("a", V::from_real(1.0));
    KINOMTL_EXPECT(text::dump_json(sample, text::JsonLayout::compact) ==
                       "{\"a\":1.0,\"s\":\"\xc3\xa9\",\"z\":[]}",
                   "sorted keys, UTF-8 text and a real type marker");
    sample.set("controls", V::from_string(std::string("\"\\\b\f\n\r\t\x7f") + '\0'));
    sample.set("nested", V::make_array({sample, V::make_null(), V::from_bool(true)}));
    sample.set("seed", V::from_integer(std::numeric_limits<std::uint64_t>::max()));
    for (const auto layout : {text::JsonLayout::compact, text::JsonLayout::indented}) {
        const V saved = text::from_json(parse(text::dump_json(sample, layout)));
        const auto& nested = saved.find("nested")->items();
        KINOMTL_EXPECT(*saved.find("controls") == *sample.find("controls") &&
                           *saved.find("seed") == *sample.find("seed") && nested.size() == 3 &&
                           nested[0].find("s")->as_string() == "\xc3\xa9" &&
                           *nested[0].find("controls") == *sample.find("controls") &&
                           nested[1].is(V::Kind::null) && nested[2].as_bool() &&
                           saved.find("z")->items().empty(),
                       "both layouts retain strings, controls, collections and the largest seed");
    }
    for (const V& invalid :
         {V::from_real(std::numeric_limits<double>::quiet_NaN()),
          V::from_real(std::numeric_limits<double>::infinity()),
          V::from_real(-std::numeric_limits<double>::infinity()), V::from_string("a\xff"),
          V::from_string("\xe2\x98"), V::from_string("\xed\xa0\x80")}) {
        bool refused = false;
        try {
            (void)text::dump_json(invalid, text::JsonLayout::compact);
        } catch (const Error&) {
            refused = true;
        }
        KINOMTL_EXPECT(refused, "the writer refuses values standard JSON cannot represent");
    }
    // Deterministic finite bit patterns across the double range, plus the sign of zero.
    std::uint64_t pattern = std::uint64_t{1} << 63;
    for (int i = 0; i < 1024; ++i) {
        const double value = std::bit_cast<double>(pattern);
        if (std::isfinite(value)) {
            const std::string written =
                text::dump_json(V::from_real(value), text::JsonLayout::compact);
            const text::JsonValue json = parse(written);
            const V toml = text::from_toml(*text::parse_toml("v = " + written).find("v"));
            KINOMTL_EXPECT(json.is(Kind::real) && bits(json.real()) == pattern &&
                               toml.is(V::Kind::real) && bits(toml.as_real()) == pattern,
                           "JSON and TOML retain the real type and every double bit: " + written);
        }
        pattern = pattern * 6364136223846793005ULL + 1442695040888963407ULL;
    }
}

}  // namespace

int main() {
    return test::run("json", [] {
        check_strings();
        check_numbers();
        check_objects();
        check_writer();
    });
}
