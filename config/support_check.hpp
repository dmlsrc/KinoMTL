// KinoMTL's refusals of what it does not run, after composition's own checks: a fixed field at
// another value, and a field KinoMTL takes only absent, each named with its reason.
#pragma once

#include "config/generate_config.hpp"

namespace kinomtl::config {

// KinoMTL's own refusals, once composition's rules have passed both layers: a fixed field whose
// effective value is not KinoMTL's, named in the highest layer that gives it, so a lower layer's
// value that a higher one replaces is not refused. A source-only field, which its layer rule
// consumes, as its model says the effective values keep it.
void check_support(const GenerateConfiguration& c);

}  // namespace kinomtl::config
