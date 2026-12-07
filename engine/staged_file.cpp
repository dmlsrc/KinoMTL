#include "kinomtl/staged_file.hpp"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstring>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <system_error>

#include "kinomtl/error.hpp"

namespace kinomtl {

namespace {

// Makes the partial beside `destination`, an empty file or directory under a name nothing has,
// and returns its path.
std::filesystem::path make_partial(const std::filesystem::path& destination, StagedFile::Kind kind,
                                   std::string_view format_suffix) {
    const std::filesystem::path parent =
        destination.has_parent_path() ? destination.parent_path() : ".";
    for (int attempt = 0; attempt < 8; ++attempt) {
        const std::filesystem::path candidate =
            parent / std::format("{}.partial-{:08x}{:08x}{}", destination.filename().string(),
                                 arc4random(), arc4random(), format_suffix);
        int made = -1;
        if (kind == StagedFile::Kind::directory) {
            made = ::mkdir(candidate.c_str(), 0777);
        } else {
            const int fd = ::open(candidate.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
            made = fd >= 0 ? ::close(fd) : -1;
        }
        if (made == 0) {
            return candidate;
        }
        if (errno != EEXIST) {
            throw Error(destination.string() + ": a partial " +
                        (kind == StagedFile::Kind::directory ? "directory" : "file") +
                        " beside it cannot be made: " + std::string(std::strerror(errno)));
        }
    }
    throw Error(destination.string() + ": no unused name for a partial beside it");
}

// The failure of a move to `destination`, from errno `error`.
std::string publish_failure(const std::filesystem::path& destination, int error) {
    return destination.string() + (error == EEXIST ? ": it already exists"
                                                   : ": moving it into place failed: " +
                                                         std::string(std::strerror(error)));
}

}  // namespace

StagedFile::StagedFile(const std::filesystem::path& destination, Leftovers* leftovers, Kind kind,
                       std::string_view format_suffix)
    : destination_(destination) {
    std::error_code error_code;
    if (std::filesystem::exists(std::filesystem::symlink_status(destination, error_code))) {
        throw Error(destination.string() + ": it already exists");
    }
    temporary_ = make_partial(destination, kind, format_suffix);
    leftover_ =
        Leftover(leftovers, temporary_,
                 kind == Kind::directory ? Leftovers::Kind::directory : Leftovers::Kind::file);
}

StagedFile::~StagedFile() {
    if (!settled_) {
        std::error_code ignored;
        std::filesystem::remove_all(temporary_, ignored);
    }
}

void StagedFile::publish() {
    if (renamex_np(temporary_.c_str(), destination_.c_str(), RENAME_EXCL) != 0) {
        throw Error(publish_failure(destination_, errno));
    }
    settled_ = true;
    leftover_ = Leftover();
}

void StagedFile::publish_all(std::span<StagedFile* const> files) {
    for (std::size_t moved = 0; moved < files.size(); ++moved) {
        const StagedFile& file = *files[moved];
        if (renamex_np(file.temporary_.c_str(), file.destination_.c_str(), RENAME_EXCL) == 0) {
            continue;
        }
        std::string failure = publish_failure(file.destination_, errno);
        for (std::size_t back = moved; back-- > 0;) {
            const StagedFile& done = *files[back];
            if (renamex_np(done.destination_.c_str(), done.temporary_.c_str(), RENAME_EXCL) != 0) {
                failure += "; " + done.destination_.string() +
                           " stays in place, for it cannot move back: " + std::strerror(errno);
            }
        }
        throw Error(failure);
    }
    for (StagedFile* const file : files) {
        file->settled_ = true;
        file->leftover_ = Leftover();
    }
}

void StagedFile::keep() noexcept {
    settled_ = true;
    leftover_ = Leftover();
}

}  // namespace kinomtl
