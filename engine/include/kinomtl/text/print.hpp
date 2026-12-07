// Type-safe diagnostics that remain best-effort when their output stream fails.
#pragma once

#include <cstdio>
#include <format>
#include <print>
#include <utility>

namespace kinomtl::text {

// A diagnostic cannot replace an operation's result or interrupt cleanup during unwinding.
template <class... Args>
void print(std::FILE* stream, std::format_string<Args...> format, Args&&... args) noexcept {
    try {
        std::print(stream, format, std::forward<Args>(args)...);
    } catch (...) {
        // Formatting and write failures leave the operation's original result intact.
    }
}

}  // namespace kinomtl::text
