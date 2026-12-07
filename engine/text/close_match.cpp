// A port of difflib's SequenceMatcher.find_longest_match, get_matching_blocks and ratio, and of
// get_close_matches, from Python 3.15.0's Lib/difflib.py (PSF License Version 2; see
// THIRD_PARTY_LICENSES.md), without junk: isjunk is None, and autojunk drops a character more
// common than len(b) / 100 + 1 only once b has 200 characters, as difflib's does.
#include "kinomtl/text/close_match.hpp"

#include <map>
#include <tuple>
#include <vector>

namespace kinomtl::text {

namespace {

struct Match {
    std::size_t i = 0, j = 0, size = 0;
};

class SequenceMatcher {
   public:
    SequenceMatcher(std::string_view a, std::string_view b) : a_(a), b_(b) {
        for (std::size_t j = 0; j < b_.size(); ++j) {
            b2j_[b_[j]].push_back(j);
        }
        // autojunk: a popular character of a long b is not matched.
        if (b_.size() >= 200) {
            const std::size_t ntest = b_.size() / 100 + 1;
            for (auto entry = b2j_.begin(); entry != b2j_.end();) {
                entry = entry->second.size() > ntest ? b2j_.erase(entry) : std::next(entry);
            }
        }
    }

    Match find_longest_match(std::size_t alo, std::size_t ahi, std::size_t blo,
                             std::size_t bhi) const {
        Match best{alo, blo, 0};
        std::map<std::size_t, std::size_t> j2len;
        for (std::size_t i = alo; i < ahi; ++i) {
            std::map<std::size_t, std::size_t> next;
            const auto found = b2j_.find(a_[i]);
            if (found != b2j_.end()) {
                for (const std::size_t j : found->second) {
                    if (j < blo) {
                        continue;
                    }
                    if (j >= bhi) {
                        break;
                    }
                    const auto previous = j > 0 ? j2len.find(j - 1) : j2len.end();
                    const std::size_t k = (previous != j2len.end() ? previous->second : 0) + 1;
                    next[j] = k;
                    if (k > best.size) {
                        best = {i - k + 1, j - k + 1, k};
                    }
                }
            }
            j2len = std::move(next);
        }
        // The match extended over every equal neighbor, which only a popular character autojunk
        // dropped can be; with no junk, nothing extends it further.
        while (best.i > alo && best.j > blo && a_[best.i - 1] == b_[best.j - 1]) {
            --best.i;
            --best.j;
            ++best.size;
        }
        while (best.i + best.size < ahi && best.j + best.size < bhi &&
               a_[best.i + best.size] == b_[best.j + best.size]) {
            ++best.size;
        }
        return best;
    }

    std::size_t matched() const {
        std::size_t total = 0;
        std::vector<std::tuple<std::size_t, std::size_t, std::size_t, std::size_t>> queue = {
            {0, a_.size(), 0, b_.size()}};
        while (!queue.empty()) {
            const auto [alo, ahi, blo, bhi] = queue.back();
            queue.pop_back();
            const Match m = find_longest_match(alo, ahi, blo, bhi);
            if (m.size > 0) {
                total += m.size;
                if (alo < m.i && blo < m.j) {
                    queue.emplace_back(alo, m.i, blo, m.j);
                }
                if (m.i + m.size < ahi && m.j + m.size < bhi) {
                    queue.emplace_back(m.i + m.size, ahi, m.j + m.size, bhi);
                }
            }
        }
        return total;
    }

   private:
    std::string_view a_, b_;
    std::map<char, std::vector<std::size_t>> b2j_;
};

}  // namespace

double sequence_ratio(std::string_view a, std::string_view b) {
    const std::size_t length = a.size() + b.size();
    if (length == 0) {
        return 1.0;
    }
    return 2.0 * static_cast<double>(SequenceMatcher(a, b).matched()) / static_cast<double>(length);
}

std::optional<std::string> close_match(std::string_view word,
                                       std::span<const std::string> possibilities) {
    std::optional<std::pair<double, std::string>> best;
    for (const std::string& possibility : possibilities) {
        // Each possibility as `a` and the word as `b`, an order the matching blocks depend on.
        const double score = sequence_ratio(possibility, word);
        if (score < 0.6) {
            continue;
        }
        if (!best || std::tie(score, possibility) > std::tie(best->first, best->second)) {
            best = std::pair{score, possibility};
        }
    }
    if (!best) {
        return std::nullopt;
    }
    return best->second;
}

std::string did_you_mean(std::string_view word, std::span<const std::string> possibilities,
                         std::string_view prefix) {
    const std::optional<std::string> match = close_match(word, possibilities);
    return match ? "; did you mean " + std::string(prefix) + *match + "?" : std::string();
}

}  // namespace kinomtl::text
