#include "cli/gpu_lock.hpp"

#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <utility>

#include "kinomtl/error.hpp"
#include "kinomtl/text/console.hpp"
#include "kinomtl/whole_file.hpp"

namespace kinomtl::cli {

namespace {

pid_t parent_of(pid_t pid) {
    struct kinfo_proc info{};
    std::size_t size = sizeof info;
    int name[4] = {CTL_KERN, KERN_PROC, KERN_PROC_PID, pid};
    if (::sysctl(name, 4, &info, &size, nullptr, 0) != 0 || size == 0) {
        return 0;
    }
    return info.kp_eproc.e_ppid;
}

bool self_or_ancestor(pid_t pid) {
    pid_t process = ::getpid();
    for (int hops = 0; process > 1 && hops < 256; ++hops) {
        if (process == pid) {
            return true;
        }
        process = parent_of(process);
    }
    return false;
}

// The file's text, or "" when it cannot be read.
std::string read_text(const std::filesystem::path& path) {
    return read_whole_file(path).value_or(std::string());
}

// The pid of an owner file's first line, "pid PID"; 0 without one.
pid_t owner_pid(std::string_view owner) {
    if (!owner.starts_with("pid ")) {
        return 0;
    }
    owner.remove_prefix(4);
    pid_t pid = 0;
    const auto [end, error] = std::from_chars(owner.data(), std::to_address(owner.end()), pid);
    const bool line_ends = end == std::to_address(owner.end()) || *end == '\n';
    return error == std::errc() && line_ends && pid > 0 ? pid : 0;
}

// When `pid`'s process started, in microseconds since the epoch; 0 when that cannot be read.
std::int64_t start_microseconds(pid_t pid) {
    struct kinfo_proc info{};
    std::size_t size = sizeof info;
    int name[4] = {CTL_KERN, KERN_PROC, KERN_PROC_PID, pid};
    if (::sysctl(name, 4, &info, &size, nullptr, 0) != 0 || size == 0) {
        return 0;
    }
    const timeval& start = info.kp_proc.p_starttime;
    return std::int64_t{start.tv_sec} * 1'000'000 + start.tv_usec;
}

// When `path` was made, in microseconds since the epoch; 0 when that cannot be read.
std::int64_t birth_microseconds(const std::filesystem::path& path) {
    struct stat info{};
    if (::stat(path.c_str(), &info) != 0) {
        return 0;
    }
    return std::int64_t{info.st_birthtimespec.tv_sec} * 1'000'000 +
           info.st_birthtimespec.tv_nsec / 1000;
}

// The "session: " line of an owner file's text or lines, without its newline; empty without one.
std::string session_line(std::string_view text) {
    for (std::size_t at = 0; at < text.size();) {
        const std::size_t end = std::min(text.find('\n', at), text.size());
        const std::string_view line = text.substr(at, end - at);
        if (line.starts_with("session: ")) {
            return std::string(line);
        }
        at = end + 1;
    }
    return {};
}

GpuLockHolder read_holder(const std::filesystem::path& path) {
    GpuLockHolder holder;
    holder.owner = read_text(path / "owner");
    holder.pid = owner_pid(holder.owner);
    if (holder.pid > 0 && (::kill(holder.pid, 0) == 0 || errno == EPERM)) {
        const std::int64_t started = start_microseconds(holder.pid);
        const std::int64_t made = birth_microseconds(path);
        holder.running = started == 0 || made == 0 || started <= made;
    }
    holder.started_us = holder.pid > 0 && self_or_ancestor(holder.pid);
    return holder;
}

}  // namespace

std::filesystem::path GpuLock::workspace_path() {
    const char* root = std::getenv("SHARED_TEMP_DIR");
    return root != nullptr && *root != '\0' ? std::filesystem::path(root) / "gpu.lock"
                                            : std::filesystem::path();
}

GpuLock GpuLock::take(const std::filesystem::path& path, Leftovers* leftovers,
                      std::string_view lines) {
    std::optional<GpuLockHolder> replaced;
    for (int attempt = 0;; ++attempt) {
        if (::mkdir(path.c_str(), 0777) == 0) {
            break;
        }
        const int error = errno;
        if (error != EEXIST) {
            throw Error("cannot take the GPU lock " + path.string() + ": " + std::strerror(error));
        }
        GpuLockHolder holder = read_holder(path);
        const std::string session = session_line(holder.owner);
        if (attempt == 0 && !holder.running && !holder.started_us && !session.empty() &&
            session == session_line(lines) && read_text(path / "owner") == holder.owner) {
            // A stale lock that a job like this one left: removed, then taken anew.
            ::unlink((path / "owner").c_str());
            if (::rmdir(path.c_str()) == 0) {
                replaced = std::move(holder);
                continue;
            }
        }
        GpuLock lock;
        lock.holder_ = std::move(holder);
        return lock;
    }
    GpuLock lock;
    lock.path_ = path;
    lock.replaced_ = std::move(replaced);
    lock.directory_leftover_ = Leftover(leftovers, path, Leftovers::Kind::directory);
    const std::filesystem::path owner = path / "owner";
    std::string text = "pid " + std::to_string(::getpid()) + "\n" + std::string(lines);
    if (!text.ends_with('\n')) {
        text += '\n';
    }
    const int file = ::open(owner.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (file >= 0) {
        lock.owner_leftover_ = Leftover(leftovers, owner, Leftovers::Kind::file);
    }
    const bool written =
        file >= 0 && ::write(file, text.data(), text.size()) == static_cast<ssize_t>(text.size());
    const int error = errno;
    if (file >= 0) {
        ::close(file);
    }
    if (!written) {
        ::unlink(owner.c_str());
        ::rmdir(path.c_str());
        lock.path_.clear();
        throw Error("cannot write the GPU lock's owner file " + owner.string() + ": " +
                    std::strerror(error));
    }
    return lock;
}

GpuLock::GpuLock(GpuLock&& other) noexcept
    : path_(std::exchange(other.path_, {})),
      holder_(std::exchange(other.holder_, std::nullopt)),
      replaced_(std::exchange(other.replaced_, std::nullopt)),
      owner_leftover_(std::move(other.owner_leftover_)),
      directory_leftover_(std::move(other.directory_leftover_)) {}

GpuLock& GpuLock::operator=(GpuLock&& other) noexcept {
    if (this != &other) {
        release();
        path_ = std::exchange(other.path_, {});
        holder_ = std::exchange(other.holder_, std::nullopt);
        replaced_ = std::exchange(other.replaced_, std::nullopt);
        owner_leftover_ = std::move(other.owner_leftover_);
        directory_leftover_ = std::move(other.directory_leftover_);
    }
    return *this;
}

GpuLock::~GpuLock() { release(); }

void GpuLock::release() noexcept {
    if (path_.empty()) {
        return;
    }
    const std::filesystem::path owner = path_ / "owner";
    try {
        if (owner_pid(read_text(owner)) == ::getpid()) {
            ::unlink(owner.c_str());
            ::rmdir(path_.c_str());
        }
    } catch (...) {
        // Releasing never throws: a lock it cannot read is left for its holder.
    }
    path_.clear();
    owner_leftover_ = Leftover();
    directory_leftover_ = Leftover();
}

std::string lock_owner_lines(std::span<const std::string_view> arguments) {
    std::string job = "kinomtl";
    for (const std::string_view argument : arguments) {
        job += " " + text::shell_quote(argument);
    }
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    localtime_r(&now, &local);
    char started[64];
    std::strftime(started, sizeof started, "%a %b %e %H:%M:%S %Z %Y", &local);
    return "session: kinomtl\njob: " + job + "\nstarted: " + started +
           "\nexpected end: when the run ends, which removes this lock\n";
}

std::string lock_held_warning(const std::filesystem::path& path, const GpuLockHolder& holder) {
    std::string owner = holder.owner;
    while (!owner.empty() && owner.back() == '\n') {
        owner.pop_back();
    }
    for (std::size_t at = owner.find('\n'); at != std::string::npos; at = owner.find('\n', at)) {
        owner.replace(at, 1, "; ");
    }
    return "the GPU lock " + path.string() +
           " is held by another job, which shares the GPU with this run (" +
           (owner.empty() ? std::string("no owner file") : owner) + ")" +
           (holder.running ? std::string()
                           : std::string("; its process is not running, so the lock looks "
                                         "stale: remove it when no job is using the GPU"));
}

std::string lock_replaced_warning(const std::filesystem::path& path,
                                  const GpuLockHolder& replaced) {
    return "took over the GPU lock " + path.string() + " left by an earlier run, pid " +
           std::to_string(replaced.pid) + ", whose process ended without releasing it";
}

}  // namespace kinomtl::cli
