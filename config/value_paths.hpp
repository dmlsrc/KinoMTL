// Flat configuration values read, written, or given (set and not cleared), and the marker the
// code writes an option's name with.
#pragma once

#include <cstddef>
#include <string_view>

#include "kinomtl/text/value.hpp"

namespace kinomtl::config {

using VKind = text::Value::Kind;

// An option's name as the code writes it, "width"_option: the build lists every name so marked
// (cmake/config_names.cmake), and the self-check holds each to the options of the models that run
// the code (self_check.hpp).
consteval std::string_view operator""_option(const char* name, std::size_t size) {
    return {name, size};
}

// The value of an option, or nullptr.
const text::Value* value_at(const text::Value& root, std::string_view path);

// A value at a path when it is set and not cleared.
const text::Value* given(const text::Value& root, std::string_view path);

void set_at(text::Value& root, std::string_view path, text::Value value);

}  // namespace kinomtl::config
