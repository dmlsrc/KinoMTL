// What a Gpu and everything made from it share (gpu.hpp), for the files that implement them: the
// device, its queue and the shared event; the residency sets and their renewal; the ring of
// command slots; what waits to be released; dispatch profiling; the kernel libraries; and the
// commit feedback. Each concern's code is a file of its own: gpu.mm (the device, the queue and
// buffers), gpu_residency.mm, gpu_commands.mm (command buffers and dispatch profiling),
// gpu_libraries.mm (libraries and pipelines), gpu_textures.mm and gpu_feedback.mm (retirement and
// the commit feedback).
#pragma once

#ifndef __OBJC__
#error "engine/runtime/gpu_state.hpp is for Objective-C++ files"
#endif

#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "engine/runtime/gpu.hpp"

namespace kinomtl::runtime {

// The CPU view of a shared MTLBuffer, the one place a buffer's contents become a bounded view.
// Metal keeps buffer.length bytes at buffer.contents for as long as the buffer is retained, so a
// view lives no longer than its holder retains the buffer.
inline HostBytes shared_bytes(id<MTLBuffer> buffer) {
#pragma clang unsafe_buffer_usage begin
    return HostBytes(std::span<std::byte>(static_cast<std::byte*>(buffer.contents), buffer.length));
#pragma clang unsafe_buffer_usage end
}

// Command allocators in the ring: a command buffer is recorded from the next one while the GPU
// still runs the earlier ones, and reusing one waits for the commit that last used it.
inline constexpr std::size_t kRingSize = 3;
// How long a wait gives a commit's feedback before reporting its GPU work as stuck.
inline constexpr auto kFeedbackLimit = std::chrono::minutes(30);
// How far the shared event may lag a commit's feedback.
inline constexpr std::uint64_t kEventLagLimitMs = 10'000;

// The name a residency's sets carry, for labels and messages (gpu_residency.mm).
const char* residency_name(Residency residency) noexcept;

// The residency set an allocation joined and the bytes it was counted with there.
struct Placement {
    std::size_t set = 0;
    std::size_t bytes = 0;
};

// What the commit feedback handlers write, on Metal's feedback queue. It holds no Metal objects,
// so a handler that outlives the Gpu never releases the queue from the queue's own thread.
struct FeedbackState {
    std::mutex mutex;
    std::condition_variable arrived;
    std::uint64_t done = 0;           // every commit up to this value has its feedback
    std::set<std::uint64_t> early;    // later commits whose feedback came first
    std::uint64_t failed_commit = 0;  // the first commit that reported an error, or 0
    std::string failure;              // its message
    bool failure_reported = false;    // whether a CommitError has carried it
    bool timing = false;              // whether to keep each commit's GPU times
    std::vector<CommitTiming> timings;

    void record(std::uint64_t value, const std::string& label, NSError* error, double gpu_start,
                double gpu_end);

    // Throws the recorded failure, if any. Call with `mutex` held.
    void throw_if_failed_locked();
};

struct GpuState {
    id<MTLDevice> device;
    id<MTL4CommandQueue> queue;
    id<MTLSharedEvent> event;
    // The residency sets, in the order they were made; an allocation names its set by index. The
    // renewal thread reads them, so changes take residency_mutex.
    struct ResidencySet {
        id<MTLResidencySet> set;
        Residency residency;
        std::size_t bytes = 0;  // of its allocations, each counted as it joined
        bool changed = false;   // holds a removal not yet committed
    };
    std::vector<ResidencySet> sets;
    std::size_t set_cap = 0;  // 0: one set per residency
    std::mutex residency_mutex;
    std::condition_variable renewal_wake;
    bool renewal_stop = false;
    bool renewing = true;    // off only in tests
    bool renew_now = false;  // a test resumed the renewal
    std::thread renewal;
    CVMetalTextureCacheRef texture_cache = nullptr;  // made on first use
    bool full_barriers = false;

    struct Slot {
        id<MTL4CommandAllocator> allocator;
        id<MTL4CommandBuffer> command_buffer;
        id<MTL4ArgumentTable> arguments;
        std::vector<id<MTLBuffer>> constants;   // the constants arena's chunks, kept for reuse
        std::vector<HostBytes> constant_bytes;  // each chunk's CPU view, read once
        std::size_t chunk = 0;                  // the chunk being filled
        std::size_t used = 0;                   // bytes used in that chunk
        std::uint64_t last_commit = 0;          // the commit that last used this slot
        id<MTL4CounterHeap> heap;               // with dispatch profiling
        std::uint64_t profiled_commit = 0;      // the commit whose timestamps the heap holds
        std::string profiled_label;
        std::vector<std::string> profiled_pipelines;
    };
    std::array<Slot, kRingSize> slots;
    std::size_t next_slot = 0;
    bool recording = false;

    std::uint64_t submitted = 0;  // the last commit's value
    std::uint64_t completed = 0;  // every commit up to this value is known to have finished

    // Buffers and textures released once the shared event reaches `after`, with what keeps a
    // texture's pixel buffer alive (its CVMetalTexture), released last.
    struct Retired {
        std::uint64_t after;
        id<MTLAllocation> allocation;
        Placement placement;
        CFTypeRef keep;
    };
    std::vector<Retired> retired;

    // Dispatch profiling: each slot's counter heap holds its last command buffer's timestamps
    // until the slot is reused or the timings are taken.
    bool dispatch_timing = false;
    std::vector<DispatchTiming> dispatch_timings;
    Pipeline profile_lead;  // the lead dispatch, built when profiling first starts

    // The kernel libraries, which pipeline builds on other threads may look up.
    std::mutex libraries_mutex;
    std::map<std::string, Library, std::less<>> libraries;
    std::shared_ptr<FeedbackState> feedback = std::make_shared<FeedbackState>();
    NSError* injected_failure;  // for the next commit; see Gpu::fail_next_commit_for_testing

    ~GpuState();

    // Renews every holding set's residency request each kResidencyRenewal until the state goes.
    void start_renewal();

    // A new residency set, attached to the queue, so that every command buffer the queue runs
    // finds what the set holds resident. Returns its index, or the number of sets if Metal made
    // none. Call with residency_mutex held.
    std::size_t make_set(Residency residency, std::string* problem = nullptr);

    // The set an allocation of `bytes` joins: the first of its residency with room under the cap,
    // else for an allocation larger than the cap an emptied one, else a new one, else (with as
    // many sets as a queue takes, or none made) the emptiest of its residency. Call with
    // residency_mutex held.
    std::size_t choose_set(Residency residency, std::size_t bytes);

    // Adds the allocation to a set, commits the set and requests its residency now, so the
    // allocation is wired from its allocation on rather than from the next command buffer. The
    // set's earlier request may have lapsed, so a standing one is not enough.
    Placement add_to_set(id<MTLAllocation> allocation, Residency residency);

    // Removes the allocation from its set; the removal is committed by commit_residency.
    void remove_from_set(id<MTLAllocation> allocation, const Placement& placement);

    void commit_residency();

    // Releases the retired buffers whose last possible use has finished. Their removal from the
    // residency sets is committed before the last reference goes, so no set lists a released
    // allocation even briefly.
    void sweep();

    // Releases `allocation` (and then `keep`, if any) now if no committed or recording work can
    // use it, otherwise once the event passes the last commit that could.
    void retire(id<MTLAllocation> allocation, const Placement& placement, CFTypeRef keep = nullptr);

    void throw_if_failed();

    // Reads the timestamps of the slot's last profiled command buffer, which has finished.
    void resolve(Slot& slot);
};

struct Buffer::Impl {
    std::shared_ptr<GpuState> state;
    id<MTLBuffer> buffer;
    Placement placement;
};

struct Texture::Impl {
    std::shared_ptr<GpuState> state;
    id<MTLTexture> texture;
    CVMetalTextureRef cv_texture;  // owns the texture's hold on the pixel buffer
    Placement placement;
};

struct Pipeline::Impl {
    id<MTLComputePipelineState> state;
    std::string label;
    ShaderValidation validation = ShaderValidation::default_policy;
};

struct Library::Impl {
    id<MTLLibrary> library;
    id<MTLDevice> device;
    std::string name;
};

struct CommandBuffer::Impl {
    std::shared_ptr<GpuState> state;
    GpuState::Slot* slot = nullptr;
    id<MTL4ComputeCommandEncoder> encoder;
    std::string label;
    bool open = false;
    std::size_t dispatches = 0;
    id<MTL4CounterHeap> heap;            // with dispatch profiling
    std::vector<std::string> pipelines;  // what each profiled dispatch ran

    Impl& require_open() {
        if (!open) {
            throw Error("the command buffer " + label + " is no longer being recorded");
        }
        return *this;
    }

    // Ends the encoder and the command buffer, which leaves it ready to commit or to abandon.
    void end() {
        [encoder endEncoding];
        [slot->command_buffer endCommandBuffer];
        open = false;
        state->recording = false;
    }
};

}  // namespace kinomtl::runtime
