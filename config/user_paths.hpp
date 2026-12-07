// Paths as a person types them on the command line, a leading ~ naming a home folder.
#pragma once

#include <filesystem>

namespace kinomtl::config {

// A leading ~ alone or before a slash is replaced with a nonempty HOME. Every other byte stays,
// including repeated slashes, dot segments, a trailing slash and bytes that are not UTF-8.
// Without HOME, or with ~name, the whole path stays as given.
std::filesystem::path expand_user(const std::filesystem::path& path);

// Whether a leading ~ stays as given, as ~name does, or ~ alone or before a slash without a
// nonempty HOME. Such a path names a file or folder beginning with ~ in the working directory.
bool keeps_leading_tilde(const std::filesystem::path& path);

// The path joined to the working directory when relative, its spelling otherwise kept.
std::filesystem::path absolute_path(const std::filesystem::path& path);

// The path made absolute against the working directory, each symbolic link replaced by its target
// as the link spells it, "." and ".." taken in order, a part that cannot be read kept as it is.
// Unlike realpath(3), it keeps the spelling a path gives, where macOS would return each name's
// case on disk.
std::filesystem::path resolve_path(const std::filesystem::path& path);

// The Hugging Face home: HF_HOME, otherwise ~/.cache/huggingface.
std::filesystem::path default_hf_home();

}  // namespace kinomtl::config
