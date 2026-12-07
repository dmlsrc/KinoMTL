// The workspace's GPU lock, which the jobs that share this machine's GPU take before using it: the
// directory $SHARED_TEMP_DIR/gpu.lock, whose making is the taking, holding a file `owner` whose
// first line is "pid PID". A job that the holder started itself goes ahead under the holder's
// lock, as KinoMTL's core suite guard reads it.
#pragma once

#include <sys/types.h>

#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "kinomtl/leftovers.hpp"

namespace kinomtl::cli {

// Whoever holds a lock this process did not take.
struct GpuLockHolder {
    std::string owner;        // the owner file's text, empty without one
    pid_t pid = 0;            // its "pid PID" line's, 0 without one
    bool started_us = false;  // the holder is this process or one of its ancestors
    // The holder's process is alive and started before the lock was made: a process that started
    // later has only been given the holder's pid again, as after a restart.
    bool running = false;
};

class GpuLock {
   public:
    // $SHARED_TEMP_DIR/gpu.lock; empty when SHARED_TEMP_DIR is not set.
    static std::filesystem::path workspace_path();

    // Takes the lock at `path` for this process: its directory, then its owner file, "pid PID"
    // and `lines` after it. When the directory exists, takes nothing and reports the holder,
    // unless the holder is not running and its owner file has the same "session: " line as
    // `lines`, a stale lock that a job like this one left after a crash: that lock is removed,
    // reported as replaced(), and this one taken. The directory and its owner file are registered
    // with `leftovers`. Throws kinomtl::Error when the directory cannot be made for another
    // reason, or its owner file cannot be written.
    static GpuLock take(const std::filesystem::path& path, Leftovers* leftovers,
                        std::string_view lines);

    GpuLock(GpuLock&& other) noexcept;
    GpuLock& operator=(GpuLock&& other) noexcept;
    GpuLock(const GpuLock&) = delete;
    GpuLock& operator=(const GpuLock&) = delete;
    // Releases a lock this process took, its owner file and its directory, unless the owner file
    // no longer names this process. A signal that ends the process releases it too, through the
    // host it was taken with.
    ~GpuLock();

    bool held() const noexcept { return !path_.empty(); }
    const std::optional<GpuLockHolder>& holder() const noexcept { return holder_; }
    // The stale lock this one replaced.
    const std::optional<GpuLockHolder>& replaced() const noexcept { return replaced_; }

   private:
    GpuLock() = default;
    void release() noexcept;

    std::filesystem::path path_;
    std::optional<GpuLockHolder> holder_;
    std::optional<GpuLockHolder> replaced_;
    Leftover owner_leftover_;
    Leftover directory_leftover_;
};

// The lock's messages. The owner file's lines after its pid for a kinomtl run with `arguments`,
// as the workspace's lock wrapper writes them: its session, its job (the command line, quoted for
// a shell), when it started and when it ends.
std::string lock_owner_lines(std::span<const std::string_view> arguments);
// The warning for the lock at `path` that another job holds.
std::string lock_held_warning(const std::filesystem::path& path, const GpuLockHolder& holder);
// The warning for the stale lock at `path` that this one replaced.
std::string lock_replaced_warning(const std::filesystem::path& path, const GpuLockHolder& replaced);

}  // namespace kinomtl::cli
