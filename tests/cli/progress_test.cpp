// A run's progress (progress.hpp): console lines "[HH:MM:SS] message"; a console log that starts
// "Command: " and the arguments, each quoted for a shell, then a blank line, and whose lines are
// "YYYY-MM-DD HH:MM:SS [LEVEL] message", an existing file refused; a message's later lines
// as they are, without the time; ERROR lines in the file alone, DEBUG lines too unless the console
// shows them, as --verbose asks, no INFO line on the console of a quiet run, and WARNING lines on
// every console, after "Warning: "; sections contain one indented line per field and are omitted
// when empty.
#include "cli/progress.hpp"

#include <cstdio>
#include <ctime>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kinomtl/error.hpp"
#include "tests/support/files.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

using test::fixed_local_time;

std::string text_of(std::FILE* file) {
    std::fflush(file);
    std::rewind(file);
    std::string text;
    for (int c = std::fgetc(file); c != EOF; c = std::fgetc(file)) {
        text.push_back(static_cast<char>(c));
    }
    return text;
}

void check_log(const std::filesystem::path& directory) {
    std::FILE* console = std::tmpfile();
    const std::filesystem::path path = directory / "run_console.log";
    {
        cli::ProgressLog log(console, fixed_local_time);
        log.info("before");
        const std::vector<std::string> command = {"kinomtl", "--prompt", "a b",
                                                  "",        "it's",     "--seed=7"};
        log.open_file(path, command);
        KINOMTL_EXPECT(log.file() != nullptr && *log.file() == path, "the open file's path");
        log.info("LTX-2: distilled stage 1: 8 steps");
        log.info("Prompt:\nA cat.\nIt naps.");
        log.debug("stage1_step: 0 wall 4.982 gpu 4.950");
        log.warning("the GPU lock is held");
        log.warning("path: bad\xff");
        log.error("generate: it failed");
        bool refused = false;
        try {
            cli::ProgressLog(nullptr).open_file(path, command);
        } catch (const Error&) {
            refused = true;
        }
        KINOMTL_EXPECT(refused, "a console log that exists is refused");
    }
    KINOMTL_EXPECT(text_of(console) ==
                       "[14:02:11] before\n[14:02:11] LTX-2: distilled stage 1: "
                       "8 steps\n[14:02:11] Prompt:\nA cat.\nIt naps.\n"
                       "[14:02:11] Warning: the GPU lock is held\n"
                       "[14:02:11] Warning: path: bad\\xff\n",
                   "the console: the time and the message, its later lines without the time; no "
                   "DEBUG or ERROR line");
    KINOMTL_EXPECT(test::file_text(path) ==
                       "Command: kinomtl --prompt 'a b' '' 'it'\"'\"'s' --seed=7\n\n"
                       "2026-10-24 14:02:11 [INFO] LTX-2: distilled stage 1: "
                       "8 steps\n"
                       "2026-10-24 14:02:11 [INFO] Prompt:\nA cat.\nIt naps.\n"
                       "2026-10-24 14:02:11 [DEBUG] stage1_step: 0 wall 4.982 "
                       "gpu 4.950\n"
                       "2026-10-24 14:02:11 [WARNING] the GPU lock is held\n"
                       "2026-10-24 14:02:11 [WARNING] path: bad\\xff\n"
                       "2026-10-24 14:02:11 [ERROR] generate: it failed\n",
                   "the file: the command, then each line from its opening");
    std::fclose(console);
    KINOMTL_EXPECT(cli::ProgressLog(nullptr).file() == nullptr, "no file before one is opened");

    std::FILE* verbose = std::tmpfile();
    std::FILE* quiet = std::tmpfile();
    {
        cli::ProgressLog shown(verbose, fixed_local_time, cli::ProgressLog::Console::debug);
        cli::ProgressLog hidden(quiet, fixed_local_time, cli::ProgressLog::Console::quiet);
        for (cli::ProgressLog* log : {&shown, &hidden}) {
            log->info("phase");
            log->debug("detail");
            log->error("failure");
            log->warning("held");
        }
    }
    KINOMTL_EXPECT(
        text_of(verbose) == "[14:02:11] phase\n[14:02:11] detail\n[14:02:11] Warning: held\n",
        "a console that shows DEBUG lines: INFO, DEBUG and WARNING, no ERROR");
    KINOMTL_EXPECT(text_of(quiet) == "[14:02:11] Warning: held\n",
                   "a quiet console: the WARNING line alone");
    std::fclose(verbose);
    std::fclose(quiet);
}

void check_sections() {
    std::FILE* console = std::tmpfile();
    {
        cli::ProgressLog log(console, fixed_local_time);
        const std::string long_value(100, 'p');
        log.section("Run", std::vector<std::pair<std::string, std::string>>{
                               {"Model", "LTX-2.5 Distilled"},
                               {"Action", "generate"},
                               {"Resolution", "1024x576"},
                               {"Frames", "121"},
                               {"FPS", "24"},
                               {"Seed", "42"},
                               {"Path", long_value},
                               {"Rank-26 products", "feed-forward"}});
        log.section("Empty", std::vector<std::pair<std::string, std::string>>{});
    }
    KINOMTL_EXPECT(text_of(console) ==
                       "[14:02:11] Run:\n"
                       "[14:02:11]   Model: LTX-2.5 Distilled\n"
                       "[14:02:11]   Action: generate\n"
                       "[14:02:11]   Resolution: 1024x576\n"
                       "[14:02:11]   Frames: 121\n"
                       "[14:02:11]   FPS: 24\n"
                       "[14:02:11]   Seed: 42\n"
                       "[14:02:11]   Path: " +
                           std::string(100, 'p') +
                           "\n"
                           "[14:02:11]   Rank-26 products: feed-forward\n",
                   "a section shows each complete field on its own line and omits empty sections");
    std::fclose(console);
}

void check_message_bounds() {
    const std::unique_ptr<std::FILE, decltype(&std::fclose)> console(std::tmpfile(), &std::fclose);
    KINOMTL_EXPECT(console != nullptr, "the bounded-message console opens");
    if (console == nullptr) {
        return;
    }
    cli::ProgressLog log(console.get(), fixed_local_time);
    const std::string_view message = "bounded trailing text";
    log.info(message.substr(0, 7));
    log.info(std::string_view("before\0after", 12));
    KINOMTL_EXPECT(text_of(console.get()) == "[14:02:11] bounded\n[14:02:11] before\n",
                   "message views stop at their bound or first NUL");
}

}  // namespace

int main() {
    return test::run("progress", [] {
        test::TemporaryDirectory directory;
        check_log(directory.path);
        check_sections();
        check_message_bounds();
    });
}
