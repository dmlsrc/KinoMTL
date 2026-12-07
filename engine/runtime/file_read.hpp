// Asynchronous file ranges packed into one reusable, resident shared buffer. The caller waits
// for the previous GPU consumers before starting another read into the same storage.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stop_token>

#include "engine/runtime/gpu.hpp"

namespace kinomtl::runtime {

class SafetensorsFile;

struct FileReadRange {
    const SafetensorsFile* file;
    std::uint64_t source_offset;
    std::size_t size;
    std::size_t destination_offset;
};

class FileRead {
   public:
    FileRead(Gpu& gpu, Residency residency);
    FileRead(const FileRead&) = delete;
    FileRead& operator=(const FileRead&) = delete;
    ~FileRead();

    // Validates every range and each source's current size before submitting I/O. Sources may
    // start on any byte; destination ranges must not overlap. File objects are borrowed only
    // during this call. An empty range list with total_bytes == 0 completes immediately.
    // Storage grows when needed and is reused
    // otherwise, so the caller must finish earlier GPU consumers before calling start again.
    void start(std::span<const FileReadRange> ranges, std::size_t total_bytes);
    // Waits for every read and checks its result before allowing buffer access. A stop cancels
    // and drains the read, then throws Canceled. Repeated calls preserve an earlier failure.
    void finish(std::stop_token stop = {});
    // Available only after successful finish (or the empty read). Its capacity can exceed the
    // requested byte count; only the submitted destination ranges contain newly read bytes.
    // An empty read allocates nothing, so its buffer can be empty.
    const Buffer& buffer() const;

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace kinomtl::runtime
