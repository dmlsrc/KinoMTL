#include "cli/signal_cleanup.hpp"

#include <limits.h>
#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <system_error>

#include "kinomtl/text/print.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::cli {

namespace {

// The registrations a process can make: 2 MiB of zero-filled memory, enough for the GPU lock and
// about 80 seeds of a run that saves every sidecar.
constexpr int kSlots = 1024;

// A slot is filled once and never reused: free, filling, active while registered, then retired,
// so the handler never reads a path while it is being written.
enum State : int { kFree, kFilling, kActive, kRetired };

struct Slot {
    std::atomic<int> state{kFree};
    Leftovers::Kind kind = Leftovers::Kind::file;
    std::uint64_t checksum = 0;
    std::array<char, PATH_MAX + 1> path{};
    std::array<char, PATH_MAX + 1> target{};  // a move's destination
};

constexpr std::array kEnding = {SIGINT, SIGTERM, SIGHUP};
constexpr std::array kCrash = {SIGSEGV, SIGBUS, SIGABRT, SIGILL, SIGFPE, SIGTRAP};

// FNV-1a over a slot's path and target, each with its NUL.
std::uint64_t checksum_of(std::span<const char> path, std::span<const char> target) {
    std::uint64_t hash = 0xcbf29ce484222325ull;
    for (const auto text : {path, target}) {
        for (const char c : text) {
            hash = (hash ^ static_cast<unsigned char>(c)) * 0x100000001b3ull;
            if (c == '\0') {
                break;
            }
        }
    }
    return hash;
}

std::array<Slot, kSlots> slots;
std::atomic<int> next_slot{0};
std::once_flag installed;
// Whether a refused registration has been reported, once per process: past a full table, every
// later registration is refused too.
std::atomic<bool> warned{false};

void remove_registered(Leftovers::Kind kind) {
    const int count = std::min(next_slot.load(std::memory_order_acquire), kSlots);
    for (int i = 0; i < count; ++i) {
        const Slot& slot = slots[i];
        if (slot.state.load(std::memory_order_acquire) == kActive && slot.kind == kind &&
            slot.path[0] == '/' && slot.path[PATH_MAX] == '\0' && slot.target[PATH_MAX] == '\0' &&
            checksum_of(slot.path, slot.target) == slot.checksum) {
            if (kind == Leftovers::Kind::move) {
                if (slot.target[0] == '/') {
                    ::rename(slot.path.data(), slot.target.data());
                }
            } else if (kind == Leftovers::Kind::file) {
                ::unlink(slot.path.data());
            } else {
                ::rmdir(slot.path.data());
            }
        }
    }
}

// Async-signal-safe: atomics, rename, unlink, rmdir, write, sigemptyset, sigaction and raise
// only. The handler puts the signal's default action back itself before raising it: SA_RESETHAND
// does that on entry, but macOS ignores it for SIGILL and SIGTRAP, whose handler would otherwise
// run again on its own raise without end. The raised signal, blocked while its handler runs, ends
// the process by that action as the handler returns, before the interrupted code resumes.
void on_signal(int signal) {
    remove_registered(Leftovers::Kind::move);
    remove_registered(Leftovers::Kind::file);
    remove_registered(Leftovers::Kind::directory);
    static constexpr char kInterrupted[] = "\nkinomtl: interrupted\n";
    static constexpr char kCrashed[] = "\nkinomtl: crashed\n";
    const bool crash = std::find(std::begin(kCrash), std::end(kCrash), signal) != std::end(kCrash);
    if (crash) {
        static_cast<void>(::write(STDERR_FILENO, kCrashed, sizeof kCrashed - 1));
    } else {
        static_cast<void>(::write(STDERR_FILENO, kInterrupted, sizeof kInterrupted - 1));
    }
    struct sigaction default_action{};
    default_action.sa_handler = SIG_DFL;
    sigemptyset(&default_action.sa_mask);
    static_cast<void>(::sigaction(signal, &default_action, nullptr));
    ::raise(signal);
}

void install() {
    std::array<int, std::size(kEnding) + std::size(kCrash)> signals{};
    std::copy(std::begin(kCrash), std::end(kCrash),
              std::copy(std::begin(kEnding), std::end(kEnding), signals.begin()));
    for (const int signal : signals) {
        struct sigaction current{};
        if (::sigaction(signal, nullptr, &current) != 0 || current.sa_handler != SIG_DFL) {
            continue;
        }
        struct sigaction action{};
        action.sa_handler = on_signal;
        sigemptyset(&action.sa_mask);
        action.sa_flags = SA_RESETHAND;
        ::sigaction(signal, &action, nullptr);
    }
}

// Why a path cannot go in a slot, given the path made `absolute` or the `error` that making it
// met, worded for `whose` path it is; empty when it can.
std::string slot_refusal(std::string_view whose, const std::string& absolute,
                         const std::error_code& error) {
    if (error) {
        return std::string(whose) + " absolute path cannot be formed: " + error.message();
    }
    if (absolute.empty()) {
        return std::string(whose) + " path is empty";
    }
    if (absolute.size() > PATH_MAX) {
        return std::string(whose) + " absolute path is longer than " + std::to_string(PATH_MAX) +
               " bytes";
    }
    return {};
}

// Fills a slot with `path` and, for a move, `target`; -1 when either cannot be registered, with
// the reason in `refusal`.
int register_slot(const std::filesystem::path& path, const std::filesystem::path& target,
                  Leftovers::Kind kind, std::string& refusal) {
    std::error_code error;
    const std::string text = std::filesystem::absolute(path, error).native();
    refusal = slot_refusal("its", text, error);
    if (!refusal.empty()) {
        return -1;
    }
    std::string destination;
    if (!target.empty()) {
        destination = std::filesystem::absolute(target, error).native();
        refusal = slot_refusal("its target's", destination, error);
        if (!refusal.empty()) {
            return -1;
        }
    }
    const int slot = next_slot.fetch_add(1, std::memory_order_acq_rel);
    if (slot >= kSlots) {
        refusal = "signal cleanup tracks at most " + std::to_string(kSlots) +
                  " paths and skips every later one as well";
        return -1;
    }
    std::call_once(installed, install);
    Slot& entry = slots[slot];
    entry.state.store(kFilling, std::memory_order_relaxed);
    entry.kind = kind;
    std::ranges::copy(text, entry.path.begin());
    entry.path[text.size()] = '\0';
    std::ranges::copy(destination, entry.target.begin());
    entry.target[destination.size()] = '\0';
    entry.checksum = checksum_of(entry.path, entry.target);
    entry.state.store(kActive, std::memory_order_release);
    return slot;
}

}  // namespace

int SignalCleanup::add(Kind kind, const std::filesystem::path& path,
                       const std::filesystem::path& target) {
    std::string refusal;
    const int registration = register_slot(path, target, kind, refusal);
    if (registration < 0 && !warned.exchange(true, std::memory_order_relaxed)) {
        // What a signal will skip: a file or directory stays; a move is not made, so its target
        // keeps what it held, while the staged file may still go by a removal registered for it.
        if (kind == Kind::move) {
            text::print(stderr,
                        "kinomtl: warning: a signal that ends this process will not move {} over "
                        "{}, which keeps its earlier contents: {}\n",
                        text::display_bytes(path.native()).c_str(),
                        text::display_bytes(target.native()).c_str(), refusal.c_str());
        } else {
            text::print(stderr,
                        "kinomtl: warning: a signal that ends this process will leave {} behind: "
                        "{}\n",
                        text::display_bytes(path.native()).c_str(), refusal.c_str());
        }
    }
    return registration;
}

void SignalCleanup::withdraw(int registration) noexcept {
    if (registration >= 0 && registration < kSlots) {
        slots[registration].state.store(kRetired, std::memory_order_release);
    }
}

}  // namespace kinomtl::cli
