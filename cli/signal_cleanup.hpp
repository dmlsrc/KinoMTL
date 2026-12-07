// The command-line programs' leftovers host (kinomtl/leftovers.hpp): what a run leaves behind when
// a signal ends it, removed. SIGINT (^C), SIGTERM and SIGHUP, and a crash's SIGSEGV, SIGBUS,
// SIGABRT, SIGILL, SIGFPE and SIGTRAP, end a process by their default action, without unwinding,
// so no destructor removes a reservation marker, a lock or a partial file. Each registration
// records a path for the handler, which first moves every staged file still registered onto its
// target, replacing it, as a run log's aborted record is put in place; then removes every file
// still registered, then every directory still registered (only an empty one), each path only
// while it matches the checksum taken when it was registered, so memory a crash overwrote moves
// and removes nothing; writes "kinomtl: interrupted", or after a crash's signal "kinomtl:
// crashed", to stderr; then puts the signal's default action back and raises the signal again,
// which ends the process by that action, so the exit status and a crash report still name it. A
// process that SIGKILL ends, or a machine that stops, keeps them.
#pragma once

#include <filesystem>

#include "kinomtl/leftovers.hpp"

namespace kinomtl::cli {

// Every SignalCleanup shares the process's one table of registrations, the only one a signal
// handler can reach.
class SignalCleanup final : public Leftovers {
   public:
    // Registers a path, installing the handlers the first time, for each of the signals whose
    // action is still the default: one the process ignores stays ignored. Registration is
    // best effort: past 1,024 registrations in a process, or for a path longer than PATH_MAX,
    // the path is not registered, and the first registration refused warns once on stderr what a
    // signal will then skip: that it will leave the path behind, or for a move, that it will not
    // make the move, so the target keeps its earlier contents.
    int add(Kind kind, const std::filesystem::path& path,
            const std::filesystem::path& target) override;
    void withdraw(int registration) noexcept override;
};

}  // namespace kinomtl::cli
