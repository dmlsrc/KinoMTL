// Shared LTX report serialization for records and console output.
#pragma once

#include "kinomtl/ltx2/report.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// A prompt encoding's measurements, shared by the run record and console reports.
text::Value prompt_report(const kinomtl::ltx2::PromptReport& report);

// An automatic duration's prediction, as the run record holds it.
text::Value duration_report(const kinomtl::ltx2::DurationReport& report);

}  // namespace kinomtl::config::ltx2
