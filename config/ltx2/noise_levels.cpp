#include "config/ltx2/noise_levels.hpp"

#include <cmath>
#include <utility>

#include "config/value_paths.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/write.hpp"

namespace kinomtl::config::ltx2 {

std::optional<double> ladder_level(std::string_view name) {
    for (const NoiseRung& rung : kNoiseLadder) {
        if (rung.name == name) {
            return rung.level;
        }
    }
    return std::nullopt;
}

NoiseLevel noise_level(const text::Value& value) {
    if (value.is(VKind::string)) {
        if (const std::optional<double> level = ladder_level(value.as_string())) {
            return {*level, value.as_string()};
        }
    } else if (value.is(VKind::integer) || value.is(VKind::real)) {
        const double level = value.as_real();
        if (std::isfinite(level) && level > 0.0 && level <= 1.0) {
            return {level, ""};
        }
    }
    throw Error(
        "a noise level is high, upper, mid, low or a number greater than 0 and at most 1, "
        "not " +
        text::shown_value(value));
}

std::string noise_level_text(const NoiseLevel& level) {
    return text::shortest(level.level) + (level.name.empty() ? "" : " (" + level.name + ")");
}

text::Value sigma_window_value(std::span<const kinomtl::ltx2::SigmaBand> bands) {
    text::Value out = text::Value::make_array();
    for (const kinomtl::ltx2::SigmaBand& band : bands) {
        text::Value ends = text::Value::make_array(
            {text::Value::from_real(band.high), text::Value::from_real(band.low)});
        if (band.strength) {
            ends.items().push_back(text::Value::from_real(*band.strength));
        }
        out.items().push_back(std::move(ends));
    }
    return out;
}

}  // namespace kinomtl::config::ltx2
