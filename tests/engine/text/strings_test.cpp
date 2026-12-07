// Values as messages show them: a command line's text as typed or quoted (strings.hpp, shown), and
// a configuration value as TOML spells it (write.hpp, shown_value), a string's invisible characters
// escaped so the reader sees them, a byte that is not UTF-8 as \xNN, null, a date and a time by
// name, and arrays and tables of them. And prose: a fragment as a sentence, wrapped in lines.
#include "kinomtl/text/strings.hpp"

#include <string>
#include <utility>
#include <vector>

#include "kinomtl/text/toml.hpp"
#include "kinomtl/text/value.hpp"
#include "kinomtl/text/write.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using V = text::Value;

void check_shown() {
    KINOMTL_EXPECT(text::shown("768") == "768" && text::shown("a.png@8") == "a.png@8",
                   "printable ASCII as typed");
    KINOMTL_EXPECT(text::shown("") == "''" && text::shown(" 768") == "' 768'" &&
                       text::shown("a\tb") == "'a\\tb'",
                   "empty text, a space at an end and a tab quoted");
    KINOMTL_EXPECT(!text::shown_as_is(U'\u200b') && !text::shown_as_is(U'\u3000') &&
                       !text::shown_as_is(0x85) && text::shown_as_is(U'\u00e9') &&
                       text::shown_as_is(U' '),
                   "a zero-width space, an ideographic space and NEL escaped; a letter and the "
                   "space as they are");
    KINOMTL_EXPECT(
        text::shown_quoted("bad\xff") == "'bad\\xff'" && text::shown("\xe2\x98"
                                                                     "A") == "'\\xe2\\x98A'",
        "each invalid UTF-8 byte in a message is visible as \\xNN");
    KINOMTL_EXPECT(text::display_bytes("a\xc3\xa9\n\xff\xe2\x98"
                                       "A") == "a\xc3\xa9\n\\xff\\xe2\\x98A",
                   "console text keeps Unicode and line breaks and displays each invalid byte");
}

void check_shown_values() {
    KINOMTL_EXPECT(
        text::shown_value(V::from_string("a.mov")) == "\"a.mov\"" &&
            text::shown_value(V::from_string("say \"hi\"\\")) == "\"say \\\"hi\\\"\\\\\"" &&
            text::shown_value(V::from_string("a\tb\n")) == "\"a\\tb\\n\"",
        "a string in TOML's quotes, its quote, backslash, tab and newline escaped");
    KINOMTL_EXPECT(
        text::shown_value(V::from_string("\xe3\x80\x80last\xc2\x85")) == "\"\\u3000last\\u0085\"" &&
            text::shown_value(V::from_string("a\xe2\x80\x8b")) == "\"a\\u200b\"" &&
            text::shown_value(V::from_string("\xc3\xa9t\xc3\xa9")) == "\"\xc3\xa9t\xc3\xa9\"",
        "invisible characters escaped, letters as they are");
    KINOMTL_EXPECT(text::shown_value(V::from_string("bad\xff")) == "\"bad\\xff\"",
                   "a byte that is not UTF-8 as \\xNN");
    KINOMTL_EXPECT(text::shown_value(V::from_integer(-1)) == "-1" &&
                       text::shown_value(V::from_integer(static_cast<__int128>(1) << 64)) ==
                           "18446744073709551616" &&
                       text::shown_value(V::from_real(768.0)) == "768.0" &&
                       text::shown_value(V::from_bool(true)) == "true",
                   "numbers and booleans as TOML spells them, an integer past 64 bits too");
    const V date = text::from_toml(*text::parse_toml("d = 1979-05-27").find("d"));
    KINOMTL_EXPECT(
        text::shown_value(V::make_null()) == "null" && text::shown_value(date) == "a date",
        "null, and a date by name");
    std::vector<V> items;
    items.push_back(V::from_integer(1));
    items.push_back(V::make_null());
    items.push_back(V::from_string("\xe2\x80\x8b"));
    V table;
    table.set("path", V::from_string("a.png"));
    table.set("when", date);
    KINOMTL_EXPECT(text::shown_value(V::make_array(std::move(items))) == "[1, null, \"\\u200b\"]" &&
                       text::shown_value(table) == "{ path = \"a.png\", when = a date }" &&
                       text::shown_value(V()) == "{}",
                   "an array and a table of any values, an empty table as {}");
}

// Prose as the help and the starter write it: a fragment as a sentence, and words in lines of a
// width, each with its prefix.
void check_prose() {
    KINOMTL_EXPECT(text::sentence("the seed (default 42)") == "The seed (default 42)." &&
                       text::sentence("STEM.wav, the audio.") == "STEM.wav, the audio." &&
                       text::sentence("2.3 or 2.5") == "2.3 or 2.5." && text::sentence("") == ".",
                   "a lowercase first letter in capitals and a period at the end, once");
    KINOMTL_EXPECT(text::wrap("one two three four", 10, "# ") == "# one two\n# three\n# four\n" &&
                       text::wrap("a bb ccc", 8, "  ") == "  a bb\n  ccc\n",
                   "lines of at most the width, the prefix counted");
    KINOMTL_EXPECT(
        text::wrap("--image-stage2-strength x", 10, "# ") == "# --image-stage2-strength\n# x\n" &&
            text::wrap("", 10, "# ") == "# \n",
        "a word longer than a line on a line of its own; no words, the prefix alone");
}

}  // namespace

int main() {
    return kinomtl::test::run("strings", [] {
        check_shown();
        check_shown_values();
        check_prose();
    });
}
