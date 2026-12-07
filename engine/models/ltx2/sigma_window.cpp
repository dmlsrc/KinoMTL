#include "kinomtl/ltx2/sigma_window.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <string_view>
#include <vector>

#include "kinomtl/error.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/unicode.hpp"

namespace kinomtl::ltx2 {

namespace {

constexpr Require require("LTX-2: ");

// Every part of `text` between the separators `mark`, empty parts included.
std::vector<std::string_view> split(std::string_view text, char mark) {
    std::vector<std::string_view> parts;
    for (;;) {
        const std::size_t at = text.find(mark);
        parts.push_back(text.substr(0, at));
        if (at == std::string_view::npos) {
            return parts;
        }
        text.remove_prefix(at + 1);
    }
}

// A band's level, a number from 0 to 1; -0 as 0, so that the band reads and prints as 0 does.
double band_level(std::string_view text, std::string_view band) {
    const auto number = text::read_number_text(text::ascii_trim(text));
    require(number && std::isfinite(*number) && *number >= 0.0 && *number <= 1.0,
            "sigma window band " + text::shown(band) + " takes levels from 0 to 1, not " +
                text::shown(text::ascii_trim(text)));
    return *number == 0.0 ? 0.0 : *number;
}

// A band's @ value as `value` takes it.
double band_value(std::string_view text, std::string_view band, BandValue value) {
    const auto number = text::read_number_text(text::ascii_trim(text));
    const bool tau = value == BandValue::tau;
    require(number && std::isfinite(*number) && (!tau || *number >= 0.0),
            "sigma window band " + text::shown(band) + " takes " +
                (tau ? "a finite tau from 0 after @" : "a finite strength after @") + ", not " +
                text::shown(text::ascii_trim(text)));
    return *number;
}

}  // namespace

std::vector<SigmaBand> parse_sigma_window(std::string_view text, BandValue value) {
    const std::string_view window = text::ascii_trim(text);
    require(!window.empty(), "a sigma window needs a band of levels, such as 0.909375:0 or 0.93");
    std::vector<SigmaBand> bands;
    for (const std::string_view part : split(window, ',')) {
        const std::string_view band = text::ascii_trim(part);
        require(!band.empty(), "sigma window " + text::shown(window) +
                                   " has an empty band; join bands with one comma");
        const std::size_t at = band.find('@');
        const std::string_view levels = band.substr(0, at);
        const std::size_t colon = levels.find(':');
        // One level: from it up to 1. Two: their ends in either order, since a schedule's levels
        // only fall, so the order they are written in says nothing; the larger is the top.
        const double first = band_level(levels.substr(0, colon), band);
        SigmaBand parsed{.low = first};
        if (colon != std::string_view::npos) {
            const double second = band_level(levels.substr(colon + 1), band);
            parsed.low = std::min(first, second);
            parsed.high = std::max(first, second);
        }
        if (at != std::string_view::npos) {
            parsed.strength = band_value(band.substr(at + 1), band, value);
        }
        bands.push_back(parsed);
    }
    return bands;
}

std::string sigma_window_text(std::span<const SigmaBand> bands) {
    std::string out;
    for (const SigmaBand& band : bands) {
        out +=
            (out.empty() ? "" : ",") + text::shortest(band.high) + ":" + text::shortest(band.low);
        if (band.strength) {
            out += "@" + text::shortest(*band.strength);
        }
    }
    return out;
}

const SigmaBand* band_holding(std::span<const SigmaBand> window, float level) {
    const auto band = std::ranges::find_if(window, [&](const SigmaBand& b) {
        return static_cast<float>(b.low) <= level && level <= static_cast<float>(b.high);
    });
    return band == window.end() ? nullptr : &*band;
}

std::vector<double> step_values(std::span<const SigmaBand> window, double value,
                                std::span<const float> sigmas) {
    require(sigmas.size() >= 2, "a schedule needs at least two levels, one more than its steps");
    std::vector<double> out;
    for (std::size_t step = 0; step + 1 < sigmas.size(); ++step) {
        if (value == 0.0 || window.empty()) {
            out.push_back(value);
            continue;
        }
        const SigmaBand* band = band_holding(window, sigmas[step]);
        out.push_back(band == nullptr ? 0.0 : band->strength.value_or(value));
    }
    return out;
}

bool holds_a_step(std::span<const SigmaBand> window, std::span<const float> sigmas) {
    for (std::size_t step = 0; step + 1 < sigmas.size(); ++step) {
        if (band_holding(window, sigmas[step]) != nullptr) {
            return true;
        }
    }
    return false;
}

std::string step_levels_text(std::span<const float> sigmas) {
    std::vector<std::string> out;
    for (std::size_t step = 0; step + 1 < sigmas.size(); ++step) {
        out.push_back(text::shortest(sigmas[step]));
    }
    return text::join(out, ", ");
}

}  // namespace kinomtl::ltx2
