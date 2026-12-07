#include "kinomtl/ltx2/prompt_weights.hpp"

#include <cmath>
#include <expected>
#include <limits>
#include <optional>

#include "engine/kernels/attention.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/numbers.hpp"

namespace kinomtl::ltx2 {

namespace {

constexpr Require require("prompt weights: ");

static_assert(kMaxPromptWeight == kernels::DenseAttention::kMaxKeyBias,
              "a weight is a key bias of the text attention");

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

std::string_view trim(std::string_view text) {
    while (!text.empty() && is_space(text.front())) {
        text.remove_prefix(1);
    }
    while (!text.empty() && is_space(text.back())) {
        text.remove_suffix(1);
    }
    return text;
}

// The weight `text` spells, white space around it allowed: an optional sign, then digits with an
// optional point and digits, or a point and digits, an infinity of its sign for one past a
// double's range; none for anything else.
std::optional<double> weight_of(std::string_view text) {
    text = trim(text);
    bool negative = false;
    if (!text.empty() && (text.front() == '+' || text.front() == '-')) {
        negative = text.front() == '-';
        text.remove_prefix(1);
    }
    // Digits and points alone, so that no exponent, infinity or NaN is a weight; the number's
    // grammar refuses the rest, a second point or no digit.
    for (const char c : text) {
        if (!text::ascii_digit(c) && c != '.') {
            return std::nullopt;
        }
    }
    const std::expected<double, text::NumberTextError> value = text::read_number_text(text);
    if (!value && value.error() == text::NumberTextError::syntax) {
        return std::nullopt;
    }
    const double magnitude = value ? *value : std::numeric_limits<double>::infinity();
    return negative ? -magnitude : magnitude;
}

// A weighted phrase's parentheses: the opening one, the colon before its weight and the closing
// one, as bytes of the prompt, with its weight and streams.
struct Group {
    std::size_t open = 0;
    std::size_t colon = 0;
    std::size_t close = 0;
    double weight = 0.0;
    WeightedStreams streams = WeightedStreams::both;
};

// The weight and streams that the text inside a pair of parentheses ends with, and the colon
// before the weight: ":WEIGHT", or ":WEIGHT:v" or ":WEIGHT:a", white space around each allowed;
// none when it ends otherwise.
struct Ending {
    std::size_t colon = 0;
    double weight = 0.0;
    WeightedStreams streams = WeightedStreams::both;
};

std::optional<Ending> ending_of(std::string_view inside) {
    std::size_t colon = inside.rfind(':');
    if (colon == std::string_view::npos) {
        return std::nullopt;
    }
    WeightedStreams streams = WeightedStreams::both;
    std::string_view weight_text = inside.substr(colon + 1);
    const std::string_view last = trim(weight_text);
    if (last == "v" || last == "a") {
        streams = last == "v" ? WeightedStreams::video : WeightedStreams::audio;
        const std::size_t before =
            colon == 0 ? std::string_view::npos : inside.rfind(':', colon - 1);
        if (before == std::string_view::npos) {
            return std::nullopt;
        }
        weight_text = inside.substr(before + 1, colon - before - 1);
        colon = before;
    }
    const std::optional<double> weight = weight_of(weight_text);
    if (!weight) {
        return std::nullopt;
    }
    return Ending{colon, *weight, streams};
}

}  // namespace

std::string_view weighted_streams_name(WeightedStreams streams) noexcept {
    switch (streams) {
        case WeightedStreams::video:
            return "video";
        case WeightedStreams::audio:
            return "audio";
        case WeightedStreams::both:
            break;
    }
    return "both";
}

WeightedPrompt read_prompt_weights(std::string_view prompt) {
    // Each pair of parentheses closes in order; one whose text ends in a weight is a weighted
    // phrase. One that holds an earlier weighted phrase closes after it.
    std::vector<Group> groups;
    std::vector<std::size_t> opens;
    for (std::size_t i = 0; i < prompt.size(); ++i) {
        if (prompt[i] == '(') {
            opens.push_back(i);
            continue;
        }
        if (prompt[i] != ')' || opens.empty()) {
            continue;
        }
        const std::size_t open = opens.back();
        opens.pop_back();
        const std::string_view inside = prompt.substr(open + 1, i - open - 1);
        const std::optional<Ending> ending = ending_of(inside);
        if (!ending) {
            continue;
        }
        const std::size_t colon = ending->colon;
        const double weight = ending->weight;
        const std::string group(prompt.substr(open, i - open + 1));
        if (!groups.empty() && groups.back().open > open) {
            const Group& inner = groups.back();
            throw Error("prompt weights: the weighted phrase " +
                        std::string(prompt.substr(inner.open, inner.close - inner.open + 1)) +
                        " is inside another, " + group + "; weighted phrases do not nest");
        }
        require(!trim(inside.substr(0, colon)).empty(), group + " weights no text");
        require(std::isfinite(weight) && std::fabs(weight) <= kMaxPromptWeight,
                group + "'s weight must be at most " + text::shortest(kMaxPromptWeight) +
                    " in magnitude");
        groups.push_back({open, open + 1 + colon, i, weight, ending->streams});
    }
    // The groups are in order and apart: each closes after the one before closed.
    WeightedPrompt out;
    out.text.reserve(prompt.size());
    std::size_t at = 0;
    for (const Group& group : groups) {
        out.text.append(prompt.substr(at, group.open - at));
        const std::string_view phrase =
            trim(prompt.substr(group.open + 1, group.colon - group.open - 1));
        out.phrases.push_back(
            {out.text.size(), out.text.size() + phrase.size(), group.weight, group.streams});
        out.text.append(phrase);
        at = group.close + 1;
    }
    out.text.append(prompt.substr(at));
    return out;
}

}  // namespace kinomtl::ltx2
