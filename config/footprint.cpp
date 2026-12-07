#include "config/footprint.hpp"

#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <string>

#include "kinomtl/error.hpp"

// libproc's own; declared in its private header, exported by libsystem_kernel.
extern "C" int proc_reset_footprint_interval(int pid);

namespace kinomtl::config {

void reset_footprint_interval() {
    if (proc_reset_footprint_interval(getpid()) != 0) {
        throw Error("the footprint's interval cannot be reset: " +
                    std::string(std::strerror(errno)));
    }
}

FootprintSample sample_footprint() {
    rusage_info_v4 info{};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t*>(&info)) != 0) {
        throw Error("the process's footprint cannot be read: " + std::string(std::strerror(errno)));
    }
    reset_footprint_interval();
    return {info.ri_phys_footprint, info.ri_interval_max_phys_footprint};
}

}  // namespace kinomtl::config
