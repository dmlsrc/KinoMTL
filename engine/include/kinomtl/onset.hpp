// The repair of generated audio that opens with a short loud click followed by silence, as a run
// asks for it and as it reports what it did.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace kinomtl {

// What the repair does: detect and trim (the default), nothing, or always trim.
struct OnsetTrim {
    enum class Mode { automatic, off, forced };
    Mode mode = Mode::automatic;
    double trim_ms = 120.0;

    // The --audio-onset-trim grammar: "auto", "off" or "none" in any case, or a duration in
    // milliseconds, a finite number of at least 0 as std::from_chars reads it (0 is off, more
    // always trims that long), trimmed of ASCII's spaces. Throws kinomtl::Error otherwise.
    static OnsetTrim parse(std::string_view text);
    std::string describe() const;
};

struct OnsetResult {
    bool detected = false;    // the detector's verdict, also reported when forced
    bool applied = false;     // the leading samples were zeroed
    std::int64_t zeroed = 0;  // samples per channel zeroed
};

}  // namespace kinomtl
