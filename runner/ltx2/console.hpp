// An LTX run's console lines, built from its events: a summary as each phase ends; and for a
// denoising stage, the video decode and the prompt's encoding, a header as they start, then each
// step and the stage's result, the decode's result with its tiles, or the prompt's tokens and
// times.
#pragma once

#include <optional>
#include <string>

#include "kinomtl/ltx2/events.hpp"

namespace kinomtl::runner::ltx2 {

// The line `event` prints, or none for an event that prints nothing.
std::optional<std::string> console_line(const kinomtl::ltx2::GenerateEvent& event);

}  // namespace kinomtl::runner::ltx2
