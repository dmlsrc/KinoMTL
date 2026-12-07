// The suggestion an unknown-field message makes: the closest possibility by a port of difflib's
// get_close_matches(word, possibilities, n=1, cutoff=0.6) and SequenceMatcher's ratio (Python
// 3.15's Lib/difflib.py, PSF License; see THIRD_PARTY_LICENSES.md), over the strings' bytes.
#pragma once

#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace kinomtl::text {

// The similarity of `a` and `b`, 2 M / T: M the characters of their matching blocks, without
// junk, and T those of both; 1 when both are empty.
double sequence_ratio(std::string_view a, std::string_view b);

// The possibility closest to `word` with a ratio of at least 0.6, the greater string winning a
// tie; nothing when none is that close.
std::optional<std::string> close_match(std::string_view word,
                                       std::span<const std::string> possibilities);

// The end of a message about an unknown `word`: "; did you mean PREFIXMATCH?", the close match
// after `prefix`, or "" when nothing is close.
std::string did_you_mean(std::string_view word, std::span<const std::string> possibilities,
                         std::string_view prefix = {});

}  // namespace kinomtl::text
