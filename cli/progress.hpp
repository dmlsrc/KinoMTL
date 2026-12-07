// A run's progress for the person watching it: a line per event, stamped with the time, and
// sections, a heading over one indented line per field; and, with the console log open,
// every line again in a text file.
#pragma once

#include <cstdio>
#include <ctime>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace kinomtl::cli {

class ProgressLog {
   public:
    // The lines the console shows, as --verbose and --quiet choose them: DEBUG lines too, INFO
    // lines (the default), or warnings alone. The command line reports a failure itself.
    enum class Console { debug, info, quiet };

    // Lines go to `console`, if given, as "[HH:MM:SS] message", the time local and read from
    // `now` (the system's clock when empty); a file's lines are "YYYY-MM-DD HH:MM:SS [LEVEL]
    // message". A message's later lines are
    // written as they are, without the time.
    explicit ProgressLog(std::FILE* console, std::function<std::time_t()> now = {},
                         Console shown = Console::info);
    ProgressLog(const ProgressLog&) = delete;
    ProgressLog& operator=(const ProgressLog&) = delete;
    ~ProgressLog();

    // Starts the console log, `path`, a new file: "Command: " and `arguments`, each quoted for a
    // shell (kinomtl/text/console.hpp) so the command can be pasted back into one, then a blank
    // line; every line after goes there too, written as it comes. Throws kinomtl::Error if the file
    // exists or cannot be made.
    void open_file(const std::filesystem::path& path, std::span<const std::string> arguments);

    // The console log, when it is open; null otherwise.
    const std::filesystem::path* file() const noexcept {
        return file_ != nullptr ? &path_ : nullptr;
    }

    void info(std::string_view message);
    // A WARNING line, on the console even when it is quiet, after "Warning: " there.
    void warning(std::string_view message);
    // A DEBUG line: in the file, and on the console only when it shows them.
    void debug(std::string_view message);
    // The run's failure, for the file alone: the command line reports it on its own.
    void error(std::string_view message);

    // A section: "HEADING:", then each field as "label: value" indented by two spaces;
    // nothing without fields.
    void section(std::string_view heading,
                 std::span<const std::pair<std::string, std::string>> fields);

   private:
    void write(std::string_view level, std::string_view message, bool console);

    std::FILE* console_;
    std::function<std::time_t()> now_;
    Console shown_;
    std::FILE* file_ = nullptr;
    std::filesystem::path path_;
};

}  // namespace kinomtl::cli
