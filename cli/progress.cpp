#include "cli/progress.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <string_view>

#include "kinomtl/error.hpp"
#include "kinomtl/text/console.hpp"
#include "kinomtl/text/print.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::cli {

namespace {

std::string stamp(std::time_t time, const char* format) {
    std::tm local{};
    localtime_r(&time, &local);
    char text[32];
    std::strftime(text, sizeof text, format, &local);
    return text;
}

}  // namespace

ProgressLog::ProgressLog(std::FILE* console, std::function<std::time_t()> now, Console shown)
    : console_(console), now_(std::move(now)), shown_(shown) {
    if (!now_) {
        now_ = [] { return std::time(nullptr); };
    }
}

ProgressLog::~ProgressLog() {
    if (file_ != nullptr) {
        std::fclose(file_);
    }
}

void ProgressLog::open_file(const std::filesystem::path& path,
                            std::span<const std::string> arguments) {
    if (file_ != nullptr) {
        throw Error("the console log is open already");
    }
    const int descriptor = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (descriptor < 0) {
        throw Error("cannot make the console log " + path.string() + ": " + std::strerror(errno));
    }
    file_ = ::fdopen(descriptor, "w");
    if (file_ == nullptr) {
        ::close(descriptor);
        throw Error("cannot write the console log " + path.string());
    }
    std::string command = "Command:";
    for (const std::string& argument : arguments) {
        command += " " + text::shell_quote(argument);
    }
    kinomtl::text::print(file_, "{}\n\n", text::display_bytes(command).c_str());
    std::fflush(file_);
    path_ = path;
}

void ProgressLog::info(std::string_view message) {
    write("INFO", message, shown_ != Console::quiet);
}

void ProgressLog::warning(std::string_view message) { write("WARNING", message, true); }

void ProgressLog::error(std::string_view message) { write("ERROR", message, false); }

void ProgressLog::debug(std::string_view message) {
    write("DEBUG", message, shown_ == Console::debug);
}

void ProgressLog::write(std::string_view level, std::string_view message, bool console) {
    const std::time_t time = now_();
    const std::string displayed = text::display_bytes(message);
    // Match a precision-limited C string: bounded by the view and stopped at a NUL.
    message = std::string_view(displayed).substr(0, displayed.find('\0'));
    if (console && console_ != nullptr) {
        const char* prefix = level == "WARNING" ? "Warning: " : "";
        text::print(console_, "{} {}{}\n", stamp(time, "[%H:%M:%S]").c_str(), prefix, message);
        std::fflush(console_);
    }
    if (file_ != nullptr) {
        text::print(file_, "{} [{}] {}\n", stamp(time, "%Y-%m-%d %H:%M:%S").c_str(), level,
                    message);
        std::fflush(file_);
    }
}

void ProgressLog::section(std::string_view heading,
                          std::span<const std::pair<std::string, std::string>> fields) {
    if (fields.empty()) {
        return;
    }
    info(std::string(heading) + ":");
    for (const auto& [label, value] : fields) {
        info("  " + label + ": " + value);
    }
}

}  // namespace kinomtl::cli
