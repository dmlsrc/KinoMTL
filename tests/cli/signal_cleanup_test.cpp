// What a signal that ends a run leaves behind (cli/signal_cleanup.hpp), each case in a child
// process that raises the signal itself: SIGINT, SIGTERM and SIGHUP each move a staged file onto
// its target, replacing it, then remove the registered files, then the registered directories,
// write "kinomtl: interrupted" to stderr and end the process by that signal; a path no longer
// registered stays, a move no longer registered too; a signal the process ignores stays
// ignored, and removes nothing; a crash's six signals get the same handler when previously at
// their default disposition, while existing handlers are preserved; every handled signal's
// handler, a crash's included, removes the registered file, writes its line, then puts the
// signal's default action back before it raises the signal again, so that the raise ends the
// process; a hundred registered files all go, and past the table's 1,024 registrations the
// first refusal warns once on stderr what a signal will then skip: a path left behind, or a move
// not made, its target keeping its earlier contents; a run's own pieces registered with it all
// go: its output reservations, exact and generated, its GPU lock, a partial safetensors file, a
// staged file and an empty partial directory, while a partial directory that holds a file stays,
// as an unfinished PNG sequence keeps its frames; and its run log (config/run_record.hpp), after
// SIGINT or SIGTERM, is the aborted record with nothing left beside it, while a signal after the
// run's end leaves the completed record.
#include "cli/signal_cleanup.hpp"

#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli/gpu_lock.hpp"
#include "config/output_paths.hpp"
#include "config/run_record.hpp"
#include "engine/runtime/safetensors.hpp"
#include "kinomtl/leftovers.hpp"
#include "kinomtl/staged_file.hpp"
#include "kinomtl/text/json.hpp"
#include "tests/support/files.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using text::Value;
namespace fs = std::filesystem;

struct Ending {
    int status = 0;
    std::string stderr_text;
};

// Runs `body` in a child process, its stderr captured, and waits for it.
Ending in_child(const std::function<void()>& body) {
    int pipe_ends[2];
    if (pipe(pipe_ends) != 0) {
        throw std::runtime_error("no pipe");
    }
    const pid_t child = fork();
    if (child == 0) {
        dup2(pipe_ends[1], STDERR_FILENO);
        close(pipe_ends[0]);
        body();
        _exit(0);
    }
    close(pipe_ends[1]);
    Ending ending;
    char buffer[256];
    for (ssize_t n; (n = read(pipe_ends[0], buffer, sizeof buffer)) > 0;) {
        ending.stderr_text.append(buffer, static_cast<std::size_t>(n));
    }
    close(pipe_ends[0]);
    waitpid(child, &ending.status, 0);
    return ending;
}

bool ended_by(const Ending& ending, int signal) {
    return WIFSIGNALED(ending.status) && WTERMSIG(ending.status) == signal;
}

using test::touch;

void check_signals(const fs::path& directory) {
    for (const int signal : {SIGINT, SIGTERM, SIGHUP}) {
        const fs::path folder = directory / ("folder_" + std::to_string(signal));
        const fs::path file = folder / "partial";
        const fs::path kept = directory / ("kept_" + std::to_string(signal));
        const fs::path staged = folder / "record";
        const fs::path target = directory / ("record_" + std::to_string(signal));
        const fs::path unmoved = directory / ("unmoved_" + std::to_string(signal));
        fs::create_directory(folder);
        touch(file);
        touch(kept);
        std::ofstream(staged) << "staged";
        std::ofstream(target) << "started";
        touch(unmoved);
        const Ending ending = in_child([&] {
            cli::SignalCleanup host;
            // The directory first: the handler moves and removes files before directories either
            // way.
            const Leftover folder_cleanup(&host, folder, Leftovers::Kind::directory);
            const Leftover file_cleanup(&host, file, Leftovers::Kind::file);
            const Leftover staged_cleanup(&host, staged, Leftovers::Kind::file);
            const Leftover move(&host, staged, target);
            {
                const Leftover gone(&host, kept, Leftovers::Kind::file);
            }
            {
                const Leftover withdrawn(&host, unmoved, target);
            }
            raise(signal);
        });
        std::ifstream moved(target);
        std::string text;
        std::getline(moved, text);
        KINOMTL_EXPECT(text == "staged" && fs::exists(unmoved),
                       "signal " + std::to_string(signal) +
                           ": the staged file replaces its target before the files go, and a "
                           "withdrawn move does nothing");
        KINOMTL_EXPECT(ended_by(ending, signal) && !fs::exists(file) && !fs::exists(folder),
                       "signal " + std::to_string(signal) +
                           ": the registered file, then its directory, removed, and the process "
                           "ended by the signal");
        KINOMTL_EXPECT(ending.stderr_text == "\nkinomtl: interrupted\n",
                       "signal " + std::to_string(signal) + ": the line on stderr, not \"" +
                           ending.stderr_text + "\"");
        KINOMTL_EXPECT(fs::exists(kept),
                       "signal " + std::to_string(signal) + ": a path no longer registered stays");
    }

    const Ending installed = in_child([&] {
        constexpr std::array crashes{SIGSEGV, SIGBUS, SIGABRT, SIGILL, SIGFPE, SIGTRAP};
        std::array<struct sigaction, crashes.size()> previous{};
        for (std::size_t i = 0; i < crashes.size(); ++i) {
            if (sigaction(crashes[i], nullptr, &previous[i]) != 0) {
                _exit(30 + crashes[i]);
            }
        }
        cli::SignalCleanup host;
        const Leftover cleanup(&host, directory / "any", Leftovers::Kind::file);
        struct sigaction interrupt{};
        sigaction(SIGINT, nullptr, &interrupt);
        for (std::size_t i = 0; i < crashes.size(); ++i) {
            struct sigaction action{};
            if (sigaction(crashes[i], nullptr, &action) != 0) {
                _exit(40 + crashes[i]);
            }
            // Sanitizers install crash handlers before main. Preserve those, just as an
            // embedding application or an ignored signal keeps its existing disposition.
            const auto& before = previous[i];
            if ((before.sa_flags & SA_SIGINFO) != 0) {
                if ((action.sa_flags & SA_SIGINFO) == 0 ||
                    action.sa_sigaction != before.sa_sigaction) {
                    _exit(10 + crashes[i]);
                }
            } else {
                const auto expected =
                    before.sa_handler == SIG_DFL ? interrupt.sa_handler : before.sa_handler;
                if (action.sa_handler != expected || action.sa_handler == SIG_DFL) {
                    _exit(10 + crashes[i]);
                }
            }
        }
    });
    KINOMTL_EXPECT(
        WIFEXITED(installed.status) && WEXITSTATUS(installed.status) == 0,
        "crash handlers are installed for default signals and existing handlers stay; exit " +
            std::to_string(WEXITSTATUS(installed.status)));

    const fs::path ignored = directory / "ignored";
    touch(ignored);
    const Ending ending = in_child([&] {
        signal(SIGINT, SIG_IGN);
        cli::SignalCleanup host;
        const Leftover cleanup(&host, ignored, Leftovers::Kind::file);
        raise(SIGINT);
    });
    KINOMTL_EXPECT(
        WIFEXITED(ending.status) && WEXITSTATUS(ending.status) == 0 && fs::exists(ignored),
        "an ignored SIGINT stays ignored and removes nothing");
}

std::string how_it_ended(const Ending& ending) {
    return WIFSIGNALED(ending.status) ? "ended by signal " + std::to_string(WTERMSIG(ending.status))
                                      : "exit " + std::to_string(WEXITSTATUS(ending.status));
}

// Each handled signal is raised while the child blocks it, then delivered in sigsuspend, which
// restores the blocking mask when the handler returns: the signal the handler raises again stays
// pending, and the child reports the action it finds instead of ending by it. A crash's signal
// that ended the child would leave a crash report every run. macOS ignores SA_RESETHAND for
// SIGILL and SIGTRAP, so only the handler's own reset keeps it from running again on its raise.
void check_default_restored(const fs::path& directory) {
    enum : int { kRestored = 0, kHandlerKept, kNotRaised, kSetupFailed, kPreviousHandler };
    constexpr std::array handled{SIGINT,  SIGTERM, SIGHUP, SIGSEGV, SIGBUS,
                                 SIGABRT, SIGILL,  SIGFPE, SIGTRAP};
    for (const int signal : handled) {
        const fs::path file = directory / ("restored_" + std::to_string(signal));
        touch(file);
        const Ending ending = in_child([&] {
            // A handler that runs again and again ends the child by SIGALRM.
            alarm(5);
            struct sigaction before{};
            sigset_t blocked{};
            sigset_t mask{};
            if (sigaction(signal, nullptr, &before) != 0 || sigemptyset(&blocked) != 0 ||
                sigaddset(&blocked, signal) != 0 || sigprocmask(SIG_BLOCK, &blocked, &mask) != 0) {
                _exit(kSetupFailed);
            }
            // A sanitizer's handler, installed before main, stays in place, as checked above.
            if ((before.sa_flags & SA_SIGINFO) != 0 || before.sa_handler != SIG_DFL) {
                _exit(kPreviousHandler);
            }
            cli::SignalCleanup host;
            const Leftover cleanup(&host, file, Leftovers::Kind::file);
            raise(signal);
            sigdelset(&mask, signal);
            sigsuspend(&mask);
            struct sigaction after{};
            sigset_t pending{};
            if (sigaction(signal, nullptr, &after) != 0 || sigpending(&pending) != 0) {
                _exit(kSetupFailed);
            }
            if ((after.sa_flags & SA_SIGINFO) != 0 || after.sa_handler != SIG_DFL) {
                _exit(kHandlerKept);
            }
            _exit(sigismember(&pending, signal) == 1 ? kRestored : kNotRaised);
        });
        const std::string name = "signal " + std::to_string(signal);
        if (WIFEXITED(ending.status) && WEXITSTATUS(ending.status) == kPreviousHandler) {
            continue;
        }
        KINOMTL_EXPECT(WIFEXITED(ending.status) && WEXITSTATUS(ending.status) == kRestored,
                       name +
                           ": the handler puts the default action back, then raises the signal "
                           "again (exit 1: the handler stays; 2: no raise); " +
                           how_it_ended(ending));
        KINOMTL_EXPECT(!fs::exists(file), name + ": the registered file is removed");
        const bool ending_signal = signal == SIGINT || signal == SIGTERM || signal == SIGHUP;
        const std::string line =
            ending_signal ? "\nkinomtl: interrupted\n" : "\nkinomtl: crashed\n";
        KINOMTL_EXPECT(ending.stderr_text == line,
                       name + ": the line on stderr, once, not \"" + ending.stderr_text + "\"");
    }
}

// A hundred registrations, all removed by SIGINT without a warning; then the table filled to its
// 1,024 registrations: the next is refused and warns once on stderr that a signal will leave its
// path behind, and a second refusal adds nothing; and a refused move, whose staged record a file
// registration still removes, warns instead that the move will not happen and its target keeps
// its earlier contents, as a signal then leaves it.
void check_many_paths(const fs::path& directory) {
    constexpr int kPaths = 100;
    std::vector<fs::path> paths;
    for (int i = 0; i < kPaths; ++i) {
        paths.push_back(directory / ("partial_" + std::to_string(i)));
        touch(paths.back());
    }
    const Ending interrupted = in_child([&] {
        cli::SignalCleanup host;
        std::vector<Leftover> cleanups;
        cleanups.reserve(paths.size());
        for (const fs::path& path : paths) {
            cleanups.emplace_back(&host, path, Leftovers::Kind::file);
        }
        raise(SIGINT);
    });
    const auto left =
        std::ranges::count_if(paths, [](const fs::path& path) { return fs::exists(path); });
    KINOMTL_EXPECT(ended_by(interrupted, SIGINT) && left == 0,
                   std::to_string(kPaths) + " registered files all removed; " +
                       std::to_string(left) + " stay");
    KINOMTL_EXPECT(
        interrupted.stderr_text == "\nkinomtl: interrupted\n",
        "no warning while every path is registered: \"" + interrupted.stderr_text + "\"");

    const fs::path first_refused = directory / "slot_1024";
    const fs::path refused_again = directory / "refused_again";
    const Ending full = in_child([&] {
        cli::SignalCleanup host;
        int registered = 0;
        // A registration records the path alone; nothing need exist there.
        while (registered <= 1024 &&
               host.add(Leftovers::Kind::file, directory / ("slot_" + std::to_string(registered)),
                        {}) >= 0) {
            ++registered;
        }
        const bool refused = host.add(Leftovers::Kind::file, refused_again, {}) < 0;
        _exit(registered == 1024 && refused ? 0 : 1);
    });
    KINOMTL_EXPECT(WIFEXITED(full.status) && WEXITSTATUS(full.status) == 0,
                   "1,024 registrations fit and the next is refused; " + how_it_ended(full));
    const std::string& warning = full.stderr_text;
    const std::string left_behind =
        "kinomtl: warning: a signal that ends this process will leave " + first_refused.string() +
        " behind: ";
    KINOMTL_EXPECT(
        std::ranges::count(warning, '\n') == 1 && warning.starts_with(left_behind) &&
            !warning.contains(refused_again.string()),
        "the first refused path warns once that a signal will leave it: \"" + warning + "\"");

    // The last free slot taken by the staged record's removal, as a run log registers it before
    // the move over the log.
    const fs::path staged = directory / "run.json.aborted";
    const fs::path log = directory / "run.json";
    std::ofstream(staged) << "aborted";
    std::ofstream(log) << "started";
    const Ending move_refused = in_child([&] {
        cli::SignalCleanup host;
        for (int i = 0; i < 1023; ++i) {
            if (host.add(Leftovers::Kind::file, directory / ("filler_" + std::to_string(i)), {}) <
                0) {
                _exit(1);
            }
        }
        if (host.add(Leftovers::Kind::file, staged, {}) < 0 ||
            host.add(Leftovers::Kind::move, staged, log) >= 0) {
            _exit(1);
        }
        raise(SIGINT);
    });
    KINOMTL_EXPECT(
        ended_by(move_refused, SIGINT) && test::file_text(log) == "started" && !fs::exists(staged),
        "after a refused move a signal leaves the target's earlier contents and removes "
        "the staged record; " +
            how_it_ended(move_refused));
    const std::string& notice = move_refused.stderr_text;
    const std::string not_moved =
        "kinomtl: warning: a signal that ends this process will not move " + staged.string() +
        " over " + log.string() + ", which keeps its earlier contents: ";
    KINOMTL_EXPECT(notice.starts_with(not_moved) &&
                       notice.ends_with("\n\nkinomtl: interrupted\n") &&
                       std::ranges::count(notice, '\n') == 3,
                   "a refused move warns once that it will not happen: \"" + notice + "\"");
}

void check_run_pieces(const fs::path& directory) {
    const fs::path video = directory / "run.mp4";
    const fs::path lock = directory / "gpu.lock";
    const fs::path latents = directory / "latents.safetensors";
    const fs::path staged = directory / "audio.wav";
    const Ending ending = in_child([&] {
        cli::SignalCleanup host;
        const config::OutputReservation reservation(video, &host);
        const std::optional<config::OutputReservation> generated =
            config::OutputReservation::try_reserve(directory / "generated.mp4", &host);
        const cli::GpuLock gpu_lock = cli::GpuLock::take(lock, &host, "job: test");
        const runtime::SafetensorsWriter::Entry entries[] = {{"x", runtime::DType::f16, {4}}};
        runtime::SafetensorsWriter writer(latents, &host, entries);
        StagedFile file(staged, &host);
        touch(file.temporary());
        const StagedFile empty(directory / "empty_vae_frames", &host, StagedFile::Kind::directory);
        const StagedFile frames(directory / "run_vae_frames", &host, StagedFile::Kind::directory);
        touch(frames.temporary() / "frame_000000.png");
        raise(SIGINT);
    });
    std::vector<std::string> left;
    for (const auto& entry : fs::directory_iterator(directory)) {
        left.push_back(entry.path().filename().string());
    }
    std::string names;
    for (const std::string& name : left) {
        names += " " + name;
    }
    const bool kept = left.size() == 1 && left[0].starts_with("run_vae_frames.partial-") &&
                      fs::exists(directory / left[0] / "frame_000000.png");
    KINOMTL_EXPECT(ended_by(ending, SIGINT) && kept,
                   "a run's reservation, GPU lock, partial safetensors, staged file and empty "
                   "partial directory all go, a partial directory with a frame stays; left:" +
                       names);
}

using test::beside;
using test::read_json;

std::string status_of(const fs::path& path) { return read_json(path).find("status")->string(); }

text::Value start_payload() {
    text::Value start;
    start.set("model", text::Value::from_string("ltx2"));
    return start;
}

void check_run_record(const fs::path& dir) {
    for (const int signal : {SIGINT, SIGTERM}) {
        const fs::path path = dir / ("signal_" + std::to_string(signal) + "_run.json");
        const Ending ending = in_child([&] {
            cli::SignalCleanup host;
            config::RunTimings timings;
            std::vector<config::SidecarFailure> errors;
            config::RunRecord record(path, &host, start_payload(), timings, errors);
            text::Value outputs;
            outputs.set("stage_1_latents", text::Value::from_string("x_stage1.safetensors"));
            text::Value fields;
            fields.set("outputs", outputs);
            fields.set("error", text::Value::from_string("Interrupted: a signal ended the run"));
            record.stage_aborted(fields);
            ::raise(signal);
        });
        KINOMTL_EXPECT(ended_by(ending, signal),
                       "the child ends by signal " + std::to_string(signal));
        const text::JsonValue aborted = read_json(path);
        KINOMTL_EXPECT(aborted.find("status")->string() == "aborted" &&
                           aborted.find("outputs")->find("stage_1_latents") != nullptr,
                       "signal " + std::to_string(signal) + " puts the aborted record in place");
        KINOMTL_EXPECT(beside(path).empty(), "and leaves nothing beside it");
    }
    const fs::path path = dir / "finished_run.json";
    const Ending ending = in_child([&] {
        cli::SignalCleanup host;
        config::RunTimings timings;
        std::vector<config::SidecarFailure> errors;
        config::RunRecord record(path, &host, start_payload(), timings, errors);
        record.stage_aborted(text::Value());
        record.finish("completed", text::Value());
        ::raise(SIGINT);
    });
    KINOMTL_EXPECT(ended_by(ending, SIGINT) && status_of(path) == "completed",
                   "a signal after the end leaves the completed record");
    KINOMTL_EXPECT(beside(path).empty(), "and nothing beside it");
}

}  // namespace

int main() {
    return test::run("signal_cleanup", [] {
        test::TemporaryDirectory signals;
        check_signals(signals.path);
        test::TemporaryDirectory restored;
        check_default_restored(restored.path);
        test::TemporaryDirectory many;
        check_many_paths(many.path);
        test::TemporaryDirectory run;
        check_run_pieces(run.path);
        test::TemporaryDirectory record;
        check_run_record(record.path);
    });
}
