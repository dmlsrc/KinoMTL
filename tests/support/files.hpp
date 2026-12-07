// Files the tests write and read back: a file's text, the JSON document it holds, a file made to
// exist, and the files a writer leaves beside a path.
#pragma once

#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "kinomtl/text/json.hpp"
#include "kinomtl/whole_file.hpp"

namespace kinomtl::test {

// The file's bytes, or "" when it cannot be read.
inline std::string file_text(const std::filesystem::path& path) {
    return read_whole_file(path).value_or(std::string());
}

// The JSON document the file holds.
inline text::JsonValue read_json(const std::filesystem::path& path) {
    const std::string bytes = file_text(path);
    return text::parse_json(std::as_bytes(std::span(bytes)));
}

// A file of one byte at `path`. Throws std::runtime_error when it cannot be written, as in a
// folder that does not exist.
inline void touch(const std::filesystem::path& path) {
    std::ofstream stream(path);
    stream.put('x');
    stream.close();
    if (stream.fail()) {
        throw std::runtime_error("cannot write " + path.string());
    }
}

// The files beside `path` whose names extend its own and a dot: what a writer stages or leaves
// there.
inline std::vector<std::filesystem::path> beside(const std::filesystem::path& path) {
    std::vector<std::filesystem::path> out;
    for (const auto& entry : std::filesystem::directory_iterator(path.parent_path())) {
        if (entry.path().filename().string().starts_with(path.filename().string() + ".")) {
            out.push_back(entry.path());
        }
    }
    return out;
}

}  // namespace kinomtl::test
