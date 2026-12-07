// The process's own resource readings, for run reports, and memory from the system for buffers
// the GPU and a framework share.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace kinomtl::runtime {

// The process's physical footprint, the measure Activity Monitor's Memory column and
// footprint(1) report, now and at its peak since the process started.
struct Footprint {
    std::uint64_t current = 0;
    std::uint64_t peak = 0;
};

Footprint process_footprint();

// Memory the system can still give without swapping: free pages (less speculative ones, which
// file-backed pages already count), file-backed pages and purgeable pages. Swap is not counted. A
// current estimate, not a reservation.
std::uint64_t reclaimable_memory();

// Zeroed, page-aligned memory of `bytes` rounded up to whole pages, mapped from the system rather
// than taken from the heap, and unmapped when the last owner lets go of `memory`. The GPU wraps
// it without a copy (Gpu::wrap_memory) and frameworks keep it alive by holding an owner, from any
// thread.
struct Pages {
    std::shared_ptr<void> memory;
    std::size_t length = 0;

    // Refuses a nonempty range without storage, including a moved-from record.
    std::span<std::byte> bytes() const [[clang::lifetimebound]];
};

Pages allocate_pages(std::size_t bytes);

}  // namespace kinomtl::runtime
