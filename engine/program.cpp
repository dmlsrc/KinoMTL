#include "kinomtl/program.hpp"

#include <cstddef>

extern char** environ;

namespace kinomtl {

std::span<char* const> program_arguments(int argc, char** argv) {
    // The C runtime supplies argc live pointers to NUL-terminated strings, valid through main.
#pragma clang unsafe_buffer_usage begin
    return {argv, static_cast<std::size_t>(argc)};
#pragma clang unsafe_buffer_usage end
}

std::vector<std::string_view> environment_entries() {
    std::vector<std::string_view> entries;
    // The C runtime owns this null-terminated pointer array and its NUL-terminated strings; read
    // before threads start, no change to the environment races the walk.
#pragma clang unsafe_buffer_usage begin
    for (char** entry = environ; *entry != nullptr; ++entry) {
        entries.emplace_back(*entry);
    }
#pragma clang unsafe_buffer_usage end
    return entries;
}

}  // namespace kinomtl
