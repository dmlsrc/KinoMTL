// Strings as messages show them: a value quoted, its invisible characters escaped, or as typed
// where nothing in it would hide; lists joined by a separator or as "a, b or c"; text cut at
// commas; and prose as a sentence, wrapped in lines of a width.
#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kinomtl::text {

// Whether a message shows the character `c` as it is: false for controls, format characters,
// separators other than the space, surrogates and private use, which it escapes, so that the reader
// sees them.
bool shown_as_is(char32_t c) noexcept;

// A string quoted as messages print one: single quotes unless the text holds one and no double
// quote; backslash, tab, newline and carriage return escaped; a control, format, surrogate or
// private-use character, or a separator but the space, as \xNN, \uNNNN or \UNNNNNNNN, the shortest
// that holds its code point; a byte that is not UTF-8 as \xNN; other characters as they are.
std::string shown_quoted(std::string_view text);

// Text for a message or console: valid UTF-8 kept as given, each invalid byte shown as \xNN.
// This is display text, never a path passed to the filesystem or a serialized value.
std::string display_bytes(std::string_view text);

// `text` as a refusal shows it: as typed when it is printable ASCII, not empty and without a space
// at either end; otherwise as shown_quoted gives it.
std::string shown(std::string_view text);

// `parts` with `separator` between them.
std::string join(const std::vector<std::string>& parts, std::string_view separator);

// `names` as a message lists them: "a", "a or b", "a, b or c".
std::string either(const std::vector<std::string>& names);

// `text` cut at each comma, each piece kept as written, empty ones included.
std::vector<std::string_view> split_commas(std::string_view text);

// `fragment` as a sentence: its first character in capitals when it is a lowercase ASCII letter,
// and a period at its end unless it ends with one.
std::string sentence(std::string_view fragment);

// `words` in lines of at most `width` columns, the first begun with `first` and the rest with
// `indent`, a space between words on a line and no newline after the last; a word too long for a
// line has one of its own.
std::string wrap_words(std::span<const std::string> words, std::size_t width,
                       std::string_view first, std::string_view indent);

// `text`'s words, which single spaces part, in lines of at most `width` columns, each begun with
// `prefix` and ended with a newline; a word too long for a line has one of its own.
std::string wrap(std::string_view text, std::size_t width, std::string_view prefix);

}  // namespace kinomtl::text
