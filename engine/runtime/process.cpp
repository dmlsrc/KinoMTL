#include "engine/runtime/process.hpp"

#include <mach/mach.h>
#include <sys/mman.h>

#include <cerrno>
#include <cstring>
#include <string>

#include "kinomtl/error.hpp"

namespace kinomtl::runtime {

Footprint process_footprint() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    const kern_return_t result =
        task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count);
    if (result != KERN_SUCCESS || count < TASK_VM_INFO_REV4_COUNT) {
        throw Error("the process's memory footprint cannot be read (task_info returned " +
                    std::to_string(result) + ")");
    }
    return {info.phys_footprint, static_cast<std::uint64_t>(info.ledger_phys_footprint_peak)};
}

std::uint64_t reclaimable_memory() {
    vm_statistics64_data_t stats{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const mach_port_t host = mach_host_self();
    const kern_return_t result =
        host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&stats), &count);
    mach_port_deallocate(mach_task_self(), host);
    if (result != KERN_SUCCESS) {
        throw Error("the system's memory statistics cannot be read (host_statistics64 returned " +
                    std::to_string(result) + ")");
    }
    const std::uint64_t free =
        stats.free_count > stats.speculative_count ? stats.free_count - stats.speculative_count : 0;
    return (free + stats.external_page_count + stats.purgeable_count) *
           static_cast<std::uint64_t>(vm_page_size);
}

std::span<std::byte> Pages::bytes() const {
    if (length != 0 && !memory) {
        throw Error("page storage is absent for a nonempty range");
    }
    // allocate_pages pairs the actual mapping length with its owner. Borrowers retain that
    // owner until CPU and GPU users finish; the pointer/count conversion cannot prove this.
#pragma clang unsafe_buffer_usage begin
    return {static_cast<std::byte*>(memory.get()), length};
#pragma clang unsafe_buffer_usage end
}

Pages allocate_pages(std::size_t bytes) {
    const std::size_t page = vm_page_size;
    if (bytes == 0 || bytes > SIZE_MAX - page) {
        throw Error("cannot map " + std::to_string(bytes) + " bytes");
    }
    const std::size_t length = (bytes + page - 1) / page * page;
    void* memory = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (memory == MAP_FAILED) {
        throw Error("mapping " + std::to_string(length) + " bytes failed: " + std::strerror(errno));
    }
    return {std::shared_ptr<void>(memory, [length](void* pages) { munmap(pages, length); }),
            length};
}

}  // namespace kinomtl::runtime
