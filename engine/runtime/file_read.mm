#include "engine/runtime/file_read.hpp"

#import <Foundation/Foundation.h>

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "engine/runtime/safetensors.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/print.hpp"
#include "kinomtl/text/strings.hpp"

#if !__has_feature(objc_arc)
#error "Objective-C++ files must be compiled with ARC"
#endif

namespace kinomtl::runtime {

namespace {

constexpr Require require("file read: ");
constexpr std::size_t kChunkBytes = 32 * 1024 * 1024;
constexpr auto kReadLimit = std::chrono::minutes(30);
constexpr auto kStopPoll = std::chrono::milliseconds(100);
constexpr auto kDrainLimit = std::chrono::seconds(10);

dispatch_time_t after(std::chrono::nanoseconds duration) {
    return dispatch_time(DISPATCH_TIME_NOW, duration.count());
}

struct OpenFile {
    std::filesystem::path path;
    int fd = -1;
    ~OpenFile() {
        if (fd >= 0) close(fd);
    }
};

struct ReadChunk {
    const OpenFile* file;
    std::uint64_t offset;
    std::span<std::byte> destination;
};

}  // namespace

struct FileRead::Impl {
    Gpu& gpu;
    Residency residency;
    std::map<std::pair<dev_t, ino_t>, std::unique_ptr<OpenFile>> files;  // by device and inode
    Buffer storage;
    std::vector<ReadChunk> chunks;
    dispatch_group_t pending;
    std::atomic<std::size_t> next{0};
    std::atomic<bool> stopped{false}, failed{false};
    std::size_t failed_chunk = 0;
    std::uint64_t failed_offset = 0;
    int read_error = 0;
    bool ready = false, canceled = false;
    std::string failure;

    Impl(Gpu& gpu, Residency residency) : gpu(gpu), residency(residency) {}

    void throw_if_failed() const {
        if (!failure.empty()) {
            if (canceled) throw Canceled(failure);
            throw Error(failure);
        }
    }

    // The file a source's mapping reads. Opened by its path while that still names the mapped
    // file, so its reads can bypass the file cache. Once the path names another file, read
    // through the mapping's own descriptor instead, so a header checked against one file never
    // reads another's bytes; the duplicate shares the mapping's open file and leaves its caching.
    const OpenFile& open(const SafetensorsFile& source) {
        const std::filesystem::path& path = source.path();
        struct stat mapped{};
        if (::fstat(source.descriptor(), &mapped) != 0) {
            const int error = errno;
            require(false, "could not inspect " + text::display_bytes(path.string()) + ": " +
                               std::generic_category().message(error));
        }
        const std::pair key{mapped.st_dev, mapped.st_ino};
        if (const auto found = files.find(key); found != files.end()) return *found->second;
        auto file = std::make_unique<OpenFile>();
        file->path = path;
        file->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat opened{};
        if (file->fd >= 0 && ::fstat(file->fd, &opened) == 0 && opened.st_dev == mapped.st_dev &&
            opened.st_ino == mapped.st_ino) {
            if (fcntl(file->fd, F_NOCACHE, 1) != 0) {
                const int error = errno;
                require(false, "could not disable file caching for " +
                                   text::display_bytes(path.string()) + ": " +
                                   std::generic_category().message(error));
            }
        } else {
            if (file->fd >= 0) close(std::exchange(file->fd, -1));
            file->fd = fcntl(source.descriptor(), F_DUPFD_CLOEXEC, 0);
            if (file->fd < 0) {
                const int error = errno;
                require(false, "could not open " + text::display_bytes(path.string()) + ": " +
                                   std::generic_category().message(error));
            }
        }
        return *files.emplace(key, std::move(file)).first->second;
    }

    // Blocks borrow this owner until the dispatch group drains. No allocations or exceptions
    // occur here; one failing worker records its error, and the driver reports it after joining.
    void run() noexcept {
        for (std::size_t index = next++; index < chunks.size() && !stopped && !failed;
             index = next++) {
            const ReadChunk& chunk = chunks[index];
            auto destination = chunk.destination;
            std::uint64_t offset = chunk.offset;
            while (!destination.empty() && !stopped && !failed) {
                const ssize_t got = ::pread(chunk.file->fd, destination.data(), destination.size(),
                                            static_cast<off_t>(offset));
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0) {
                    const int error = got < 0 ? errno : 0;
                    bool expected = false;
                    if (failed.compare_exchange_strong(expected, true)) {
                        failed_chunk = index;
                        failed_offset = offset;
                        read_error = error;
                    }
                    return;
                }
                destination = destination.subspan(static_cast<std::size_t>(got));
                offset += static_cast<std::uint64_t>(got);
            }
        }
    }

    // A blocking pread cannot be revoked. Retain its descriptor and destination until every
    // worker finishes; an undrainable read cannot safely unwind the buffer owner.
    void cancel_and_drain() noexcept {
        stopped = true;
        if (dispatch_group_wait(pending, after(kDrainLimit)) != 0) {
            text::print(stderr, "file read: canceled I/O did not finish within 10 seconds\n");
            std::abort();
        }
        pending = nil;
    }

    ~Impl() {
        @autoreleasepool {
            if (pending != nil) cancel_and_drain();
            files.clear();
            storage = Buffer{};
        }
    }
};

FileRead::FileRead(Gpu& gpu, Residency residency) : impl_(std::make_unique<Impl>(gpu, residency)) {}

FileRead::~FileRead() = default;

void FileRead::start(std::span<const FileReadRange> ranges, std::size_t total_bytes) {
    finish();
    Impl& read = *impl_;
    read.ready = false;
    require(ranges.empty() == (total_bytes == 0), "empty ranges need a zero byte count");
    require(total_bytes <= read.gpu.max_buffer_length(), "packed read exceeds the buffer limit");
    std::vector<FileReadRange> ordered(ranges.begin(), ranges.end());
    for (const FileReadRange& range : ordered) {
        require(range.file != nullptr, "a source file is missing");
        require(range.size != 0, "a source range is empty");
        require(range.source_offset <= range.file->file_size() &&
                    range.size <= range.file->file_size() - range.source_offset,
                "source range exceeds the file");
        constexpr auto limit = static_cast<std::uint64_t>(std::numeric_limits<off_t>::max());
        require(range.source_offset <= limit && range.size <= limit - range.source_offset,
                "source range exceeds the file-offset limit");
        require(range.destination_offset <= total_bytes &&
                    range.size <= total_bytes - range.destination_offset,
                "destination range exceeds the packed buffer");
    }
    // Each source's file, as its mapping reads it, still the size its header was checked against.
    std::set<const OpenFile*> sized;
    for (const FileReadRange& range : ordered) {
        const OpenFile& file = read.open(*range.file);
        if (!sized.insert(&file).second) continue;
        struct stat now{};
        if (::fstat(file.fd, &now) != 0) {
            const int error = errno;
            require(false, "could not read the size of " + text::display_bytes(file.path.string()) +
                               ": " + std::generic_category().message(error));
        }
        if (static_cast<std::uint64_t>(now.st_size) != range.file->file_size()) {
            require(false, "source file size changed: " + text::display_bytes(file.path.string()));
        }
    }
    std::ranges::sort(ordered, {}, &FileReadRange::destination_offset);
    std::vector<FileReadRange> joined;
    for (const FileReadRange& range : ordered) {
        if (!joined.empty()) {
            FileReadRange& previous = joined.back();
            const std::size_t end = previous.destination_offset + previous.size;
            require(range.destination_offset >= end, "destination ranges overlap");
            if (range.file == previous.file && range.destination_offset == end &&
                range.source_offset == previous.source_offset + previous.size) {
                previous.size += range.size;
                continue;
            }
        }
        joined.push_back(range);
    }
    if (joined.empty()) {
        read.ready = true;
        return;
    }
    // The reads write directly into the one resident allocation, without a mapped-file copy.
    if (!read.storage.valid() || read.storage.size() < total_bytes) {
        read.storage = Buffer{};
        read.storage = shared_buffer(read.gpu, total_bytes, read.residency, "packed file read");
    }
    read.chunks.clear();
    const auto destination = read.storage.bytes().write();
    for (const FileReadRange& range : joined) {
        const OpenFile& file = read.open(*range.file);
        for (std::size_t offset = 0; offset < range.size;) {
            const auto size = std::min(kChunkBytes, range.size - offset);
            read.chunks.push_back({&file, range.source_offset + offset,
                                   destination.subspan(range.destination_offset + offset, size)});
            offset += size;
        }
    }
    read.next = 0;
    read.stopped = false;
    read.failed = false;
    read.pending = dispatch_group_create();
    require(read.pending != nil, "could not create an I/O completion group");
    const auto workers =
        std::min(read.chunks.size(),
                 std::clamp<std::size_t>(std::thread::hardware_concurrency() / 2, 4, 16));
    Impl* owner = &read;
    for (std::size_t worker = 0; worker < workers; ++worker) {
        dispatch_group_async(read.pending, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                             ^{
                               owner->run();
                             });
    }
}

void FileRead::finish(std::stop_token stop) {
    Impl& read = *impl_;
    read.throw_if_failed();
    if (read.pending == nil) return;
    const auto deadline = std::chrono::steady_clock::now() + kReadLimit;
    while (true) {
        if (stop.stop_requested() || std::chrono::steady_clock::now() >= deadline) {
            read.canceled = stop.stop_requested();
            read.failure = read.canceled ? "file read: canceled"
                                         : "file read: I/O has not finished after 30 minutes";
            read.cancel_and_drain();
            read.throw_if_failed();
        }
        if (dispatch_group_wait(read.pending, after(kStopPoll)) == 0) break;
    }
    read.pending = nil;
    if (read.failed) {
        read.failure = "file read: " +
                       text::display_bytes(read.chunks[read.failed_chunk].file->path.string()) +
                       ": reading byte " + std::to_string(read.failed_offset) + " failed: " +
                       (read.read_error != 0 ? std::generic_category().message(read.read_error)
                                             : "the file ended early");
        read.throw_if_failed();
    }
    read.ready = true;
}

const Buffer& FileRead::buffer() const {
    impl_->throw_if_failed();
    require(impl_->ready, "the read has not completed successfully");
    return impl_->storage;
}

}  // namespace kinomtl::runtime
