#include "engine/runtime/gpu.hpp"

#include <mach/mach.h>

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <utility>

#include "engine/runtime/foundation.hpp"
#include "engine/runtime/gpu_state.hpp"
#include "kinomtl/text/print.hpp"

#if !__has_feature(objc_arc)
#error "Objective-C++ files must be compiled with ARC"
#endif

namespace kinomtl::runtime {

namespace {

// A residency set's cap: this percentage of the recommended working set, and at least the floor,
// as MLX sizes its sets (mlx/backend/metal/resident.cpp, MLX_RESIDENCY_SET_MAX_PCT).
constexpr std::size_t kSetCapPercent = 5;
constexpr std::size_t kSetCapFloor = std::size_t{64} << 20;

}  // namespace

// Buffer

Buffer::Buffer() noexcept = default;

Buffer::Buffer(std::unique_ptr<Impl> impl, std::size_t size, std::uint64_t address,
               HostBytes host) noexcept
    : impl_(std::move(impl)), size_(size), address_(address), host_(host) {}

Buffer::Buffer(Buffer&& other) noexcept
    : impl_(std::move(other.impl_)),
      size_(std::exchange(other.size_, 0)),
      address_(std::exchange(other.address_, 0)),
      host_(std::exchange(other.host_, HostBytes())) {}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        Buffer released(std::move(*this));
        impl_ = std::move(other.impl_);
        size_ = std::exchange(other.size_, 0);
        address_ = std::exchange(other.address_, 0);
        host_ = std::exchange(other.host_, HostBytes());
    }
    return *this;
}

Buffer::~Buffer() {
    if (impl_) {
        impl_->state->retire(impl_->buffer, impl_->placement);
    }
}

// The state

GpuState::~GpuState() {
    if (renewal.joinable()) {
        {
            std::lock_guard<std::mutex> lock(residency_mutex);
            renewal_stop = true;
        }
        renewal_wake.notify_all();
        renewal.join();
    }
    if (texture_cache != nullptr) {
        CFRelease(texture_cache);
    }
}

// Gpu

Gpu::Gpu() : state_(std::make_shared<GpuState>()) {
    GpuState& s = *state_;
    std::string problem;
    @autoreleasepool {
        NSError* error = nil;
        s.device = MTLCreateSystemDefaultDevice();
        if (s.device == nil) {
            problem = "no Metal device is available";
        } else if (![s.device supportsFamily:MTLGPUFamilyMetal4]) {
            problem = from_ns(s.device.name) + " does not support Metal 4";
        }
        if (problem.empty()) {
            MTL4CommandQueueDescriptor* descriptor = [MTL4CommandQueueDescriptor new];
            descriptor.label = @"kinomtl";
            s.queue = [s.device newMTL4CommandQueueWithDescriptor:descriptor error:&error];
            if (s.queue == nil) {
                problem = "Metal could not create a command queue: " + describe(error);
            }
        }
        if (problem.empty()) {
            s.event = [s.device newSharedEvent];
            if (s.event == nil) {
                problem = "Metal could not create a shared event";
            }
        }
        if (problem.empty()) {
            const auto working_set =
                static_cast<std::size_t>(s.device.recommendedMaxWorkingSetSize);
            s.set_cap = std::max(working_set / 100 * kSetCapPercent, kSetCapFloor);
        }
        // Each residency has a set from the start, so an allocation always has one to fall back
        // to when Metal makes no more.
        for (const Residency residency :
             {Residency::weights, Residency::activations, Residency::media}) {
            std::string reason;
            if (problem.empty() && s.make_set(residency, &reason) == s.sets.size()) {
                problem = std::string("Metal could not create a ") + residency_name(residency) +
                          " residency set: " + reason;
            }
        }
        for (std::size_t index = 0; problem.empty() && index < s.slots.size(); ++index) {
            GpuState::Slot& slot = s.slots[index];
            slot.allocator =
                [s.device newCommandAllocatorWithDescriptor:[MTL4CommandAllocatorDescriptor new]
                                                      error:&error];
            slot.command_buffer = [s.device newCommandBuffer];
            if (slot.allocator == nil || slot.command_buffer == nil) {
                problem = "Metal could not create a command allocator or command buffer: " +
                          describe(error);
            }
        }
    }
    if (!problem.empty()) {
        throw Error(problem);
    }
    s.start_renewal();
}

Gpu::~Gpu() {
    GpuState& s = *state_;
    std::string unreported;
    {
        std::unique_lock<std::mutex> lock(s.feedback->mutex);
        s.feedback->arrived.wait_for(lock, kFeedbackLimit,
                                     [&] { return s.feedback->done >= s.submitted; });
        if (s.feedback->failed_commit != 0 && !s.feedback->failure_reported) {
            unreported = s.feedback->failure;
        }
    }
    if (s.submitted > 0 && [s.event waitUntilSignaledValue:s.submitted
                                                 timeoutMS:kEventLagLimitMs]) {
        s.completed = s.submitted;
    }
    s.sweep();
    if (!unreported.empty()) {
        kinomtl::text::print(stderr, "kinomtl: {}\n", unreported.c_str());
        if (std::uncaught_exceptions() == 0) {
            std::abort();
        }
    }
}

std::string Gpu::device_name() const { return from_ns(state_->device.name); }

std::size_t Gpu::max_buffer_length() const { return state_->device.maxBufferLength; }

std::size_t Gpu::allocated_size() const { return state_->device.currentAllocatedSize; }

std::size_t Gpu::recommended_working_set() const {
    return static_cast<std::size_t>(state_->device.recommendedMaxWorkingSetSize);
}

Buffer Gpu::new_buffer(std::size_t bytes, Storage storage, Residency residency,
                       std::string_view label) {
    // Metal's temporary objects can retain a new shared allocation. Drain them before returning
    // so a plain C++ caller can release the buffer without an outer autorelease pool.
    @autoreleasepool {
        GpuState& s = *state_;
        if (bytes == 0) {
            throw Error("a buffer for " + std::string(label) + " was requested with no bytes");
        }
        const MTLResourceOptions options =
            MTLResourceHazardTrackingModeUntracked |
            (storage == Storage::shared ? MTLResourceStorageModeShared
                                        : MTLResourceStorageModePrivate);
        id<MTLBuffer> buffer = [s.device newBufferWithLength:bytes options:options];
        if (buffer == nil) {
            throw Error("Metal could not allocate " + std::to_string(bytes) + " bytes for " +
                        std::string(label));
        }
        buffer.label = to_ns(label);
        const Placement placement = s.add_to_set(buffer, residency);
        const HostBytes host = storage == Storage::shared ? shared_bytes(buffer) : HostBytes();
        const std::uint64_t address = buffer.gpuAddress;
        auto impl = std::make_unique<Buffer::Impl>();
        impl->state = state_;
        impl->buffer = buffer;
        impl->placement = placement;
        return Buffer(std::move(impl), bytes, address, host);
    }
}

Buffer Gpu::wrap_memory(HostBytes pages, std::shared_ptr<const void> owner, Residency residency,
                        std::string_view label) {
    GpuState& s = *state_;
    // Metal accepts void* even for PROT_READ file mappings. Keep their CPU permission separately;
    // the shared owner remains alive until Metal has finished with its no-copy buffer.
    void* page_aligned = const_cast<std::byte*>(pages.read().data());
    const std::size_t length = pages.size();
    if (!owner) {
        throw Error("memory for " + std::string(label) + " has no lifetime owner");
    }
    const std::size_t page = vm_page_size;
    if (page_aligned == nullptr || reinterpret_cast<std::uintptr_t>(page_aligned) % page != 0 ||
        length == 0 || length % page != 0) {
        throw Error("memory for " + std::string(label) + " is not a whole number of " +
                    std::to_string(page) + "-byte pages");
    }
    if (length > s.device.maxBufferLength) {
        throw Error(std::to_string(length) + " bytes for " + std::string(label) +
                    " exceed the device's longest buffer, " +
                    std::to_string(s.device.maxBufferLength) + " bytes");
    }
    id<MTLBuffer> buffer = [s.device newBufferWithBytesNoCopy:page_aligned
                                                       length:length
                                                      options:MTLResourceStorageModeShared |
                                                              MTLResourceHazardTrackingModeUntracked
                                                  deallocator:^(void*, NSUInteger) {
                                                    // Releasing the owner here, after the buffer,
                                                    // unmaps the memory last.
                                                    (void)owner;
                                                  }];
    if (buffer == nil) {
        throw Error("Metal could not wrap " + std::to_string(length) + " bytes of memory for " +
                    std::string(label));
    }
    buffer.label = to_ns(label);
    const Placement placement = s.add_to_set(buffer, residency);
    auto impl = std::make_unique<Buffer::Impl>();
    impl->state = state_;
    impl->buffer = buffer;
    impl->placement = placement;
    return Buffer(std::move(impl), length, buffer.gpuAddress, pages);
}

}  // namespace kinomtl::runtime
