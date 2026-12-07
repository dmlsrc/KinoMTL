// Adapter schedules, placement, and source identity shown in plans and run records.
#pragma once

#include <cstddef>
#include <span>
#include <string>

#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// An entry's base strength, window, and evaluated strengths for each denoised stage. Leave a
// stage's schedule empty when the run skips it.
std::string adapter_schedule_text(const kinomtl::ltx2::AdapterSelection& entry,
                                  std::span<const float> draft, std::span<const float> refine);

text::Value adapter_strengths_record(std::span<const double> strengths);

text::Value adapter_report(const kinomtl::ltx2::AdapterReceipt& receipt);

// The run log's distilled_adapter: that marked entry's place among the adapters, the file it used
// and its strength in each stage, which a restart compares with its own.
text::Value marked_entry_report(const kinomtl::ltx2::AdapterSelection& selection,
                                std::size_t entry);

}  // namespace kinomtl::config::ltx2
