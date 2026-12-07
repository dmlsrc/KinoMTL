// The workspace's GPU lock (gpu_lock.hpp): a free lock taken, its owner file "pid PID" and the
// lines given, a newline ending them, released with its directory; a held one taken not, its
// holder reported: the owner file's text and pid, started by this process or an ancestor (this
// process, its parent), running (a live child started before the lock) or not (a reaped child, or
// a child started after the lock, which only has the holder's pid), and without an owner file or
// with a malformed one; a stale lock with this job's session line taken over and reported, while
// another session's stale lock, a live holder's of the same session, and any lock for lines
// without a session stay; a lock whose owner file names another process left at release; a lock
// that cannot be made refused; the workspace's path from SHARED_TEMP_DIR; and the lock's messages:
// the owner lines a run writes, a held lock's warning, stale or not, and a replaced one's.
#include "cli/gpu_lock.hpp"

#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

#include "kinomtl/error.hpp"
#include "tests/support/files.hpp"
#include "tests/support/harness.hpp"

extern char** environ;

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;

using test::file_text;

// A lock at `path` whose owner file is `owner`.
void hold(const fs::path& path, const std::string& owner) {
    fs::create_directory(path);
    std::ofstream(path / "owner") << owner;
}

pid_t spawn(const char* program, const char* argument) {
    pid_t pid = 0;
    char* const arguments[] = {const_cast<char*>(program), const_cast<char*>(argument), nullptr};
    if (posix_spawn(&pid, program, nullptr, nullptr, arguments, environ) != 0) {
        throw std::runtime_error(std::string("cannot start ") + program);
    }
    return pid;
}

// A reaped child's pid, which no process has.
pid_t ended_pid() {
    const pid_t pid = spawn("/usr/bin/true", nullptr);
    waitpid(pid, nullptr, 0);
    return pid;
}

void check_takeover(const fs::path& path) {
    const pid_t dead = ended_pid();
    const std::string ours = "session: kinomtl\njob: me\n";
    hold(path, "pid " + std::to_string(dead) + "\nsession: kinomtl\njob: crashed\n");
    {
        const cli::GpuLock lock = cli::GpuLock::take(path, nullptr, ours);
        KINOMTL_EXPECT(
            lock.held() && !lock.holder() && lock.replaced() && lock.replaced()->pid == dead &&
                file_text(path / "owner") == "pid " + std::to_string(getpid()) + "\n" + ours,
            "a stale lock of this session: taken over, the old holder reported");
    }
    KINOMTL_EXPECT(!fs::exists(path), "a lock taken over is released as any other");

    hold(path, "pid " + std::to_string(dead) + "\nsession: another job\n");
    KINOMTL_EXPECT(!cli::GpuLock::take(path, nullptr, ours).held() && fs::exists(path / "owner"),
                   "another session's stale lock stays");
    fs::remove_all(path);

    hold(path, "pid " + std::to_string(dead) + "\nsession: kinomtl\n");
    KINOMTL_EXPECT(!cli::GpuLock::take(path, nullptr, "job: no session").held(),
                   "lines without a session take over nothing");
    fs::remove_all(path);

    const pid_t sleeper = spawn("/bin/sleep", "30");
    hold(path, "pid " + std::to_string(sleeper) + "\nsession: kinomtl\n");
    {
        const cli::GpuLock lock = cli::GpuLock::take(path, nullptr, ours);
        KINOMTL_EXPECT(!lock.held() && lock.holder()->running && !lock.replaced(),
                       "a live holder of this session keeps its lock");
    }
    kill(sleeper, SIGKILL);
    waitpid(sleeper, nullptr, 0);
    fs::remove_all(path);
}

void check_take(const fs::path& directory) {
    const fs::path path = directory / "gpu.lock";
    {
        const cli::GpuLock lock =
            cli::GpuLock::take(path, nullptr, "session: test\njob: check_take");
        KINOMTL_EXPECT(lock.held() && !lock.holder() &&
                           file_text(path / "owner") == "pid " + std::to_string(getpid()) +
                                                            "\nsession: test\njob: check_take\n",
                       "a free lock: taken, its owner file the pid and the lines, a newline last");
        const cli::GpuLock again = cli::GpuLock::take(path, nullptr, "job: again\n");
        KINOMTL_EXPECT(!again.held() && again.holder() && again.holder()->started_us &&
                           again.holder()->running && again.holder()->pid == getpid(),
                       "a lock this process holds: not taken again, its holder this process");
    }
    KINOMTL_EXPECT(!fs::exists(path), "released with its directory");

    hold(path, "pid " + std::to_string(getppid()) + "\njob: the parent\n");
    {
        const cli::GpuLock lock = cli::GpuLock::take(path, nullptr, "job: child");
        KINOMTL_EXPECT(
            !lock.held() && lock.holder()->started_us && lock.holder()->running &&
                lock.holder()->owner == "pid " + std::to_string(getppid()) + "\njob: the parent\n",
            "a lock the parent holds: started by the holder, its text reported");
    }
    KINOMTL_EXPECT(fs::exists(path / "owner"), "a lock not taken is left as it was");
    fs::remove_all(path);

    const pid_t sleeper = spawn("/bin/sleep", "30");
    hold(path, "pid " + std::to_string(sleeper) + "\njob: another\n");
    {
        const cli::GpuLock lock = cli::GpuLock::take(path, nullptr, "job: me");
        KINOMTL_EXPECT(!lock.held() && lock.holder()->pid == sleeper &&
                           !lock.holder()->started_us && lock.holder()->running,
                       "a lock another live process holds: running, not started by it");
    }
    kill(sleeper, SIGKILL);
    waitpid(sleeper, nullptr, 0);
    {
        const cli::GpuLock lock = cli::GpuLock::take(path, nullptr, "job: me");
        KINOMTL_EXPECT(!lock.held() && lock.holder()->pid == sleeper && !lock.holder()->running &&
                           !lock.holder()->started_us,
                       "a lock whose process has ended: not running");
    }
    fs::remove_all(path);

    fs::create_directory(path);
    const pid_t later = spawn("/bin/sleep", "30");
    std::ofstream(path / "owner") << "pid " << later << "\njob: a pid given again\n";
    {
        const cli::GpuLock lock = cli::GpuLock::take(path, nullptr, "job: me");
        KINOMTL_EXPECT(!lock.held() && lock.holder()->pid == later && !lock.holder()->running,
                       "a live process that started after the lock was made: not its holder");
    }
    kill(later, SIGKILL);
    waitpid(later, nullptr, 0);
    fs::remove_all(path);

    fs::create_directory(path);
    {
        const cli::GpuLock lock = cli::GpuLock::take(path, nullptr, "job: me");
        KINOMTL_EXPECT(!lock.held() && lock.holder()->owner.empty() && lock.holder()->pid == 0 &&
                           !lock.holder()->running && !lock.holder()->started_us,
                       "a lock without an owner file: no pid, not running");
    }
    std::ofstream(path / "owner") << "pid12\n";
    KINOMTL_EXPECT(cli::GpuLock::take(path, nullptr, "job: me").holder()->pid == 0,
                   "a malformed pid line gives no pid");
    fs::remove_all(path);

    check_takeover(path);

    {
        const cli::GpuLock lock = cli::GpuLock::take(path, nullptr, "job: me");
        std::ofstream(path / "owner") << "pid 1\njob: someone else's now\n";
    }
    KINOMTL_EXPECT(fs::exists(path / "owner"),
                   "a lock whose owner file names another process is left at release");
    fs::remove_all(path);

    bool refused = false;
    try {
        cli::GpuLock::take(directory / "missing" / "gpu.lock", nullptr, "job: me");
    } catch (const Error&) {
        refused = true;
    }
    KINOMTL_EXPECT(refused, "a lock in a missing directory is refused");
}

void check_workspace_path() {
    const char* saved = std::getenv("SHARED_TEMP_DIR");
    const std::string previous = saved != nullptr ? saved : "";
    setenv("SHARED_TEMP_DIR", "/shared/temp", 1);
    KINOMTL_EXPECT(cli::GpuLock::workspace_path() == "/shared/temp/gpu.lock",
                   "the workspace's lock is SHARED_TEMP_DIR's gpu.lock");
    unsetenv("SHARED_TEMP_DIR");
    KINOMTL_EXPECT(cli::GpuLock::workspace_path().empty(), "no lock without SHARED_TEMP_DIR");
    if (saved != nullptr) {
        setenv("SHARED_TEMP_DIR", previous.c_str(), 1);
    }
}

void check_messages() {
    const std::string_view arguments[] = {"--prompt", "a cat's walk", "--seed", "7"};
    const std::string lines = cli::lock_owner_lines(arguments);
    KINOMTL_EXPECT(lines.starts_with("session: kinomtl\njob: kinomtl --prompt 'a cat'\"'\"'s walk' "
                                     "--seed 7\nstarted: ") &&
                       lines.ends_with("\nexpected end: when the run ends, which removes this "
                                       "lock\n"),
                   "the owner lines: the session, the job quoted for a shell, its start and end");
    cli::GpuLockHolder holder;
    holder.owner = "pid 42\nsession: probe\n";
    holder.pid = 42;
    holder.running = true;
    KINOMTL_EXPECT(cli::lock_held_warning("/t/gpu.lock", holder) ==
                       "the GPU lock /t/gpu.lock is held by another job, which shares the GPU "
                       "with this run (pid 42; session: probe)",
                   "a held lock's warning names its owner's lines on one line");
    holder.owner.clear();
    holder.running = false;
    KINOMTL_EXPECT(cli::lock_held_warning("/t/gpu.lock", holder) ==
                       "the GPU lock /t/gpu.lock is held by another job, which shares the GPU "
                       "with this run (no owner file); its process is not running, so the lock "
                       "looks stale: remove it when no job is using the GPU",
                   "a lock whose holder is gone is called stale");
    KINOMTL_EXPECT(cli::lock_replaced_warning("/t/gpu.lock", holder) ==
                       "took over the GPU lock /t/gpu.lock left by an earlier run, pid 42, whose "
                       "process ended without releasing it",
                   "a replaced lock's warning names the earlier run's pid");
}

}  // namespace

int main() {
    return test::run("gpu_lock", [] {
        test::TemporaryDirectory directory;
        check_take(directory.path);
        check_workspace_path();
        check_messages();
    });
}
