// A file read whole into memory, or the reason it could not be: how KinoMTL reads the files it
// takes at once, such as configuration files, prompts, run logs and tokenizers. Each caller words
// its own message from the error.
#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <limits>
#include <string>
#include <system_error>

namespace kinomtl {

// The bytes of the file at `path`, or the error that stopped the read: the open's or a read's,
// an interrupted read retried, is_a_directory for a directory, and file_too_large for a file of
// more than `limit` bytes.
std::expected<std::string, std::error_code> read_whole_file(
    const std::filesystem::path& path, std::size_t limit = std::numeric_limits<std::size_t>::max());

}  // namespace kinomtl
