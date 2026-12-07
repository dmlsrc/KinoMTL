// The process's footprint as a run log samples it: the footprint now and its peak since the
// previous sample, that peak then reset, by libproc's footprint interval (proc_pid_rusage's
// ri_interval_max_phys_footprint, reset by proc_reset_footprint_interval).
#pragma once

#include <cstdint>

namespace kinomtl::config {

struct FootprintSample {
    std::uint64_t current = 0;
    std::uint64_t peak_since_previous = 0;
};

// One sample, the interval's peak reset after it. Throws kinomtl::Error when either call fails.
FootprintSample sample_footprint();

// Starts the footprint interval afresh, so the first sample's peak covers only what follows.
// Throws kinomtl::Error when it cannot.
void reset_footprint_interval();

}  // namespace kinomtl::config
