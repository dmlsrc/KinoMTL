#include "kinomtl/text/console.hpp"

#include <cstring>
#include <format>
#include <iterator>
#include <string_view>
#include <utility>

namespace kinomtl::text {

namespace {

// A console field holds at most 63 characters.
std::string printed(std::format_string<double> format, double value) {
    std::string text;
    std::format_to_n(std::back_inserter(text), 63, format, std::move(value));
    return text;
}

}  // namespace

std::string shell_quote(std::string_view argument) {
    if (argument.empty()) {
        return "''";
    }
    const auto safe = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
               std::string_view("_@%+=:,./-").find(c) != std::string_view::npos;
    };
    bool plain = true;
    for (const char c : argument) {
        plain = plain && c != '\0' && safe(c);
    }
    if (plain) {
        return std::string(argument);
    }
    std::string quoted = "'";
    for (const char c : argument) {
        quoted += c == '\'' ? std::string("'\"'\"'") : std::string(1, c);
    }
    return quoted + "'";
}

std::string format_elapsed(double seconds) {
    const auto tenths = static_cast<long long>((seconds > 0.0 ? seconds : 0.0) * 10.0 + 0.5);
    const long long hours = tenths / 36000;
    const long long minutes = tenths % 36000 / 600;
    const std::string rest = printed("{:.1f}s", static_cast<double>(tenths % 600) / 10.0);
    if (hours != 0) {
        return std::to_string(hours) + "h " + std::to_string(minutes) + "m " + rest;
    }
    if (minutes != 0) {
        return std::to_string(minutes) + "m " + rest;
    }
    return rest;
}

std::string format_phase(double seconds) {
    return seconds >= 1.0 ? printed("{:.1f}s", seconds) : printed("{:.1f}ms", seconds * 1000.0);
}

std::string phase_result(double seconds, std::size_t count, std::string_view unit) {
    const std::string duration = format_phase(seconds);
    if (count == 0) {
        return "completed in " + duration;
    }
    const std::string units =
        count == 1 || unit.ends_with('s') ? std::string(unit) : std::string(unit) + "s";
    return std::to_string(count) + " " + units + " in " + duration + " (" +
           printed("{:.3f}s/", seconds / static_cast<double>(count)) + std::string(unit) + ")";
}

std::string phase_summary(std::string_view description, double seconds, std::size_t count,
                          std::string_view unit) {
    return std::string(description) + ": " + phase_result(seconds, count, unit);
}

std::string format_size(std::uint64_t bytes) {
    double size = static_cast<double>(bytes);
    for (const char* unit : {"B", "KiB", "MiB", "GiB"}) {
        if (size < 1024.0) {
            return printed("{:.1f} ", size) + unit;
        }
        size /= 1024.0;
    }
    return printed("{:.1f} TiB", size);
}

}  // namespace kinomtl::text
