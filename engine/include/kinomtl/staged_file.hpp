// A file, or a directory of files, written beside its destination under a name of its own,
// NAME.partial- and 16 hexadecimal digits, optionally followed by a format suffix. The partial
// stays in sight until complete, when it is moved into place:
// publish() renames it to the destination, failing rather than replacing anything there. The
// partial is made at once, an empty file or an empty directory, so that its name is the writer's
// from the start; a writer that must create the file itself removes the empty one first.
// Destroyed unpublished, it removes the partial with whatever it holds, unless keep() said that
// what it holds is still of use. It is registered with the run's leftovers host, if it has one
// (kinomtl/leftovers.hpp), so a signal that ends the process removes a partial file, and a partial
// directory only while it is empty.
#pragma once

#include <filesystem>
#include <span>
#include <string_view>

#include "kinomtl/leftovers.hpp"

namespace kinomtl {

class StagedFile {
   public:
    enum class Kind { file, directory };

    // Throws kinomtl::Error if `destination` exists or the partial cannot be made.
    // A writer that requires a particular partial filename extension supplies it with its dot.
    StagedFile(const std::filesystem::path& destination, Leftovers* leftovers,
               Kind kind = Kind::file, std::string_view format_suffix = {});
    StagedFile(const StagedFile&) = delete;
    StagedFile& operator=(const StagedFile&) = delete;
    ~StagedFile();

    const std::filesystem::path& destination() const noexcept { return destination_; }
    // The partial, where the file or the directory's files are written.
    const std::filesystem::path& temporary() const noexcept { return temporary_; }
    // Moves the partial to the destination. Throws kinomtl::Error if something is there already.
    void publish();
    // Moves every one of `files` to its destination, in order, or none of them: when one cannot
    // move, those already moved go back to their partials, unpublished, and the failure is thrown,
    // naming any that could not go back.
    static void publish_all(std::span<StagedFile* const> files);
    // Leaves the unpublished partial where it is when this is destroyed, for what it holds.
    void keep() noexcept;

   private:
    std::filesystem::path destination_;
    std::filesystem::path temporary_;
    bool settled_ = false;  // published, or kept
    Leftover leftover_;
};

}  // namespace kinomtl
