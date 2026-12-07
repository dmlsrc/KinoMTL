// The whole-file reader (whole_file.hpp): a file's bytes as written, NUL bytes and all, across
// many reads and up to the limit; an empty file as no bytes; and the error for a file past the
// limit, a missing file and a directory.
#include "kinomtl/whole_file.hpp"

#include <cstddef>
#include <expected>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>

#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

void write(const std::filesystem::path& path, const std::string& bytes) {
    std::ofstream(path, std::ios::binary) << bytes;
}

void check_reads() {
    const test::TemporaryDirectory directory;
    const std::filesystem::path small = directory.path / "small";
    const std::string four("a\0b\xff", 4);
    write(small, four);
    KINOMTL_EXPECT(read_whole_file(small) == four, "a file's bytes read as written, NUL included");
    KINOMTL_EXPECT(read_whole_file(small, 4) == four, "a file of exactly the limit is read");
    const std::expected<std::string, std::error_code> over = read_whole_file(small, 3);
    KINOMTL_EXPECT(!over && over.error() == std::errc::file_too_large,
                   "a file past the limit is refused as too large");

    std::string large;
    for (std::size_t i = 0; i < 200'000; ++i) {
        large.push_back(static_cast<char>(i * 7 % 251));
    }
    write(directory.path / "large", large);
    KINOMTL_EXPECT(read_whole_file(directory.path / "large") == large,
                   "a file longer than one read is read whole");

    write(directory.path / "empty", "");
    KINOMTL_EXPECT(read_whole_file(directory.path / "empty") == std::string(),
                   "an empty file reads as no bytes");
}

void check_errors() {
    const test::TemporaryDirectory directory;
    const std::expected<std::string, std::error_code> missing =
        read_whole_file(directory.path / "missing");
    KINOMTL_EXPECT(!missing && missing.error() == std::errc::no_such_file_or_directory &&
                       missing.error().message() == "No such file or directory",
                   "a missing file is refused with the system's reason");
    const std::expected<std::string, std::error_code> folder = read_whole_file(directory.path);
    KINOMTL_EXPECT(!folder && folder.error() == std::errc::is_a_directory &&
                       folder.error().message() == "Is a directory",
                   "a directory is refused as one");
}

}  // namespace

int main() {
    return kinomtl::test::run("whole_file", [] {
        check_reads();
        check_errors();
    });
}
