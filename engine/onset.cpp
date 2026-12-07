#include "kinomtl/onset.hpp"

#include <cctype>
#include <cmath>
#include <format>
#include <string>
#include <string_view>

#include "kinomtl/error.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/unicode.hpp"

namespace kinomtl {

// The text trimmed and lowered in ASCII, then a name or a number.
OnsetTrim OnsetTrim::parse(std::string_view text) {
    const std::string value = text::ascii_lower(text::ascii_trim(text));
    if (value == "auto") {
        return {Mode::automatic, 120.0};
    }
    if (value == "off" || value == "none") {
        return {Mode::off, 0.0};
    }
    const std::optional<double> ms = text::number_text(value);
    if (!ms || !std::isfinite(*ms) || *ms < 0.0) {
        throw Error("the onset trim takes auto, off, none or milliseconds of at least 0, not " +
                    std::string(text));
    }
    return *ms == 0.0 ? OnsetTrim{Mode::off, 0.0} : OnsetTrim{Mode::forced, *ms};
}

std::string OnsetTrim::describe() const {
    switch (mode) {
        case Mode::automatic:
            return "auto";
        case Mode::off:
            return "off";
        case Mode::forced:
            break;
    }
    return std::format("{:.6g} ms", trim_ms);
}

}  // namespace kinomtl
