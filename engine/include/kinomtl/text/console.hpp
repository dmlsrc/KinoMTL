// The text forms the console prints: arguments quoted for a shell, elapsed times, phase durations
// and summaries, and sizes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace kinomtl::text {

// An argument quoted for a shell: one of only ASCII letters, digits and @%+=:,./-_ as it is, the
// empty one as '', any other in single quotes, each single quote in it written '"'"'.
std::string shell_quote(std::string_view argument);

// Elapsed times: the tenths of a second rounded half up, as "1h 2m 3.4s", "26m 32.1s" or "37.3s".
std::string format_elapsed(double seconds);

// Phase durations: "3.6s" from a second, "18.0ms" below.
std::string format_phase(double seconds);

// A phase's summary: "DESCRIPTION: completed in 3.6s", or with a count of `unit`,
// "DESCRIPTION: 8 steps in 37.3s (4.666s/step)", the unit's plural an s added unless it ends in
// one; phase_result is the part after "DESCRIPTION: ", for a phase whose start named it.
std::string phase_summary(std::string_view description, double seconds, std::size_t count = 0,
                          std::string_view unit = {});
std::string phase_result(double seconds, std::size_t count = 0, std::string_view unit = {});

// Sizes: one decimal in the largest binary unit, B to TiB, the value stays below 1024, such as
// "37.9 GiB".
std::string format_size(std::uint64_t bytes);

}  // namespace kinomtl::text
