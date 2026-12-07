#include "engine/runtime/gpu.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <utility>

#if __has_feature(thread_sanitizer)
#include <sanitizer/tsan_interface.h>
#endif

#include "engine/runtime/foundation.hpp"
#include "engine/runtime/gpu_state.hpp"

#if !__has_feature(objc_arc)
#error "Objective-C++ files must be compiled with ARC"
#endif

namespace kinomtl::runtime {

namespace {

// Each constants arena grows in chunks of this size. Apple GPUs need 4-byte alignment for a
// constant-buffer address; 16 also covers vector types.
constexpr std::size_t kConstantsChunkBytes = 64 * 1024;
constexpr std::size_t kConstantsAlignment = 16;
// The most buffer slots a Metal 4 argument table has.
constexpr std::uint32_t kArgumentSlots = 31;
constexpr std::uint32_t kTextureSlots = 8;

// Metal copies a handler before executing it and destroys it after use. TSan cannot observe
// these handoffs inside the prebuilt framework. Keep one immutable capture and annotate each
// copy's publication, use, and destruction. The callback body remains instrumented; shared
// FeedbackState still needs its own mutex. These annotations do not synchronize application data.
class FeedbackCapture {
    struct Values {
        std::shared_ptr<FeedbackState> feedback;
        std::uint64_t value;
        std::string label;
        NSError* injected;
    };
    Values values_;

    void acquire() const noexcept {
#if __has_feature(thread_sanitizer)
        __tsan_acquire(const_cast<FeedbackCapture*>(this));
#endif
    }
    void publish() const noexcept {
#if __has_feature(thread_sanitizer)
        __tsan_release(const_cast<FeedbackCapture*>(this));
#endif
    }
    const Values& read() const noexcept {
        acquire();
        return values_;
    }
    explicit FeedbackCapture(Values values) : values_(std::move(values)) { publish(); }

   public:
    FeedbackCapture(std::shared_ptr<FeedbackState> feedback, std::uint64_t value, std::string label,
                    NSError* injected)
        : FeedbackCapture(Values{std::move(feedback), value, std::move(label), injected}) {}
    FeedbackCapture(const FeedbackCapture& other) : FeedbackCapture(other.read()) {}
    FeedbackCapture& operator=(const FeedbackCapture&) = delete;
    ~FeedbackCapture() { acquire(); }

    void record(id<MTL4CommitFeedback> result) const {
        acquire();
        @autoreleasepool {
            // Metal's own error wins; the injected one stands in only when Metal reports none.
            NSError* error = result.error;
            if (error == nil) {
                error = values_.injected;
            }
            values_.feedback->record(values_.value, values_.label, error, result.GPUStartTime,
                                     result.GPUEndTime);
        }
        publish();
    }
};

std::size_t round_up(std::size_t value, std::size_t multiple) noexcept {
    return (value + multiple - 1) / multiple * multiple;
}

void encode_barrier(id<MTL4ComputeCommandEncoder> encoder) {
    [encoder barrierAfterEncoderStages:MTLStageDispatch | MTLStageBlit
                   beforeEncoderStages:MTLStageDispatch | MTLStageBlit
                     visibilityOptions:MTL4VisibilityOptionDevice];
}

}  // namespace

// CommandBuffer

CommandBuffer::CommandBuffer(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
CommandBuffer::CommandBuffer(CommandBuffer&& other) noexcept = default;

CommandBuffer::~CommandBuffer() {
    if (impl_ && impl_->open) {
        impl_->end();
    }
}

void CommandBuffer::bind(std::uint32_t slot, std::uint64_t gpu_address) {
    Impl& recording = impl_->require_open();
    if (slot >= kArgumentSlots) {
        throw Error("argument slot " + std::to_string(slot) + " is past the last slot, " +
                    std::to_string(kArgumentSlots - 1));
    }
    // An unbound slot reads zeros on Apple GPUs instead of failing, so binding address 0 is
    // always a bug.
    if (gpu_address == 0) {
        throw Error("GPU address 0 bound to slot " + std::to_string(slot) + " in " +
                    recording.label);
    }
    [recording.slot->arguments setAddress:gpu_address atIndex:slot];
}

void CommandBuffer::bind_texture(std::uint32_t slot, const Texture& texture) {
    Impl& recording = impl_->require_open();
    if (slot >= kTextureSlots) {
        throw Error("texture slot " + std::to_string(slot) + " is past the last slot, " +
                    std::to_string(kTextureSlots - 1));
    }
    if (!texture.valid()) {
        throw Error("an empty texture bound to slot " + std::to_string(slot) + " in " +
                    recording.label);
    }
    [recording.slot->arguments setTexture:texture.impl_->texture.gpuResourceID atIndex:slot];
}

void CommandBuffer::bind_bytes(std::uint32_t slot, std::span<const std::byte> bytes) {
    const std::size_t size = bytes.size();
    Impl& recording = impl_->require_open();
    GpuState::Slot& ring = *recording.slot;
    std::size_t offset = round_up(ring.used, kConstantsAlignment);
    while (ring.chunk < ring.constants.size() &&
           offset + size > ring.constants[ring.chunk].length) {
        ++ring.chunk;
        offset = 0;
    }
    if (ring.chunk == ring.constants.size()) {
        // Reading contents retains and autoreleases the buffer. Drained here, once per chunk, so
        // a plain C++ caller without an autorelease pool leaves no chunk behind when the Gpu
        // goes, and no bind reads it again.
        @autoreleasepool {
            const std::size_t length =
                std::max(kConstantsChunkBytes, round_up(size, kConstantsAlignment));
            id<MTLBuffer> chunk = [recording.state->device
                newBufferWithLength:length
                            options:MTLResourceStorageModeShared |
                                    MTLResourceHazardTrackingModeUntracked];
            if (chunk == nil) {
                throw Error("Metal could not allocate a constants arena of " +
                            std::to_string(length) + " bytes");
            }
            chunk.label = @"constants arena";
            // A chunk stays in its set, and in the slot for reuse, until the Gpu goes.
            (void)recording.state->add_to_set(chunk, Residency::activations);
            ring.constants.push_back(chunk);
            ring.constant_bytes.push_back(shared_bytes(chunk));
        }
        offset = 0;
    }
    id<MTLBuffer> chunk = ring.constants[ring.chunk];
    ring.constant_bytes[ring.chunk].subspan(offset, size).copy_from(bytes);
    ring.used = offset + size;
    bind(slot, chunk.gpuAddress + offset);
}

void CommandBuffer::dispatch(const Pipeline& pipeline, Size3 groups, Size3 threads) {
    Impl& recording = impl_->require_open();
    if (!pipeline.valid()) {
        throw Error("a dispatch in " + recording.label + " has no pipeline");
    }
    const std::uint64_t per_group = std::uint64_t{threads.x} * threads.y * threads.z;
    if (per_group == 0 || per_group > pipeline.max_threads_per_threadgroup()) {
        throw Error("a threadgroup of " + std::to_string(per_group) + " threads in " +
                    recording.label + " is outside the pipeline's limit of " +
                    std::to_string(pipeline.max_threads_per_threadgroup()));
    }
    if (std::uint64_t{groups.x} * groups.y * groups.z == 0) {
        return;
    }
    if (recording.dispatches > 0 && recording.state->full_barriers) {
        encode_barrier(recording.encoder);
    }
    [recording.encoder setComputePipelineState:pipeline.impl_->state];
    [recording.encoder dispatchThreadgroups:MTLSizeMake(groups.x, groups.y, groups.z)
                      threadsPerThreadgroup:MTLSizeMake(threads.x, threads.y, threads.z)];
    ++recording.dispatches;
    if (recording.heap != nil && recording.pipelines.size() + 1 < recording.heap.count) {
        recording.pipelines.push_back(pipeline.impl_->label);
        [recording.encoder writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                                intoHeap:recording.heap
                                                 atIndex:recording.pipelines.size()];
    }
}

void CommandBuffer::barrier() { encode_barrier(impl_->require_open().encoder); }

// Gpu

CommandBuffer Gpu::begin(std::string_view label) {
    GpuState& s = *state_;
    s.throw_if_failed();
    if (s.recording) {
        throw Error("a command buffer is already being recorded; commit it before beginning " +
                    std::string(label));
    }
    GpuState::Slot& slot = s.slots[s.next_slot];
    if (slot.last_commit > s.completed) {
        wait(slot.last_commit);
    }
    s.resolve(slot);
    if (s.dispatch_timing && slot.heap == nil) {
        @autoreleasepool {
            MTL4CounterHeapDescriptor* descriptor = [MTL4CounterHeapDescriptor new];
            descriptor.type = MTL4CounterHeapTypeTimestamp;
            descriptor.count = 4096;
            NSError* error = nil;
            slot.heap = [s.device newCounterHeapWithDescriptor:descriptor error:&error];
            if (slot.heap == nil) {
                throw Error("Metal could not create a timestamp heap: " + describe(error));
            }
        }
    }
    s.next_slot = (s.next_slot + 1) % s.slots.size();
    [slot.allocator reset];
    slot.chunk = 0;
    slot.used = 0;

    id<MTL4ComputeCommandEncoder> encoder = nil;
    id<MTL4CounterHeap> heap = nil;
    std::string problem;
    @autoreleasepool {
        // A fresh argument table for every command buffer: a slot a dispatch forgets to bind then
        // reads zeros, never an address bound for earlier work whose buffer may since have been
        // released and its memory reused.
        MTL4ArgumentTableDescriptor* table = [MTL4ArgumentTableDescriptor new];
        table.maxBufferBindCount = kArgumentSlots;
        table.maxTextureBindCount = kTextureSlots;
        table.initializeBindings = YES;
        NSError* error = nil;
        slot.arguments = [s.device newArgumentTableWithDescriptor:table error:&error];
        if (slot.arguments == nil) {
            problem = "Metal could not create an argument table: " + describe(error);
        }
    }
    if (!problem.empty()) {
        throw Error(problem);
    }
    @autoreleasepool {
        [slot.command_buffer beginCommandBufferWithAllocator:slot.allocator];
        slot.command_buffer.label = to_ns(label);
        encoder = [slot.command_buffer computeCommandEncoder];
        if (encoder != nil) {
            // Everything committed earlier runs before this command buffer, and its writes are
            // visible here.
            [encoder barrierAfterQueueStages:MTLStageDispatch | MTLStageBlit
                                beforeStages:MTLStageDispatch | MTLStageBlit
                           visibilityOptions:MTL4VisibilityOptionDevice];
            [encoder setArgumentTable:slot.arguments];
            if (s.dispatch_timing) {
                heap = slot.heap;
                // A timestamp taken before any dispatch here has finished can come out late, at
                // any point within the first dispatch (seen on macOS 27.0 with an M1 Max, for
                // dispatches of 0.1 s and more), so the first one follows a dispatch that does
                // nothing.
                [encoder setComputePipelineState:s.profile_lead.impl_->state];
                [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [encoder writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                              intoHeap:heap
                                               atIndex:0];
            }
        } else {
            [slot.command_buffer endCommandBuffer];
        }
    }
    if (encoder == nil) {
        throw Error("Metal returned no compute encoder for " + std::string(label));
    }
    auto impl = std::make_unique<CommandBuffer::Impl>();
    impl->state = state_;
    impl->slot = &slot;
    impl->encoder = encoder;
    impl->label = std::string(label);
    impl->open = true;
    impl->heap = heap;
    s.recording = true;
    return CommandBuffer(std::move(impl));
}

std::uint64_t Gpu::commit(CommandBuffer& command_buffer) {
    GpuState& s = *state_;
    CommandBuffer::Impl* recording = command_buffer.impl_.get();
    if (recording == nullptr || !recording->open) {
        throw Error("a command buffer was committed that is not being recorded");
    }
    if (recording->state != state_) {
        throw Error("the command buffer " + recording->label + " belongs to another Gpu");
    }
    recording->end();
    s.throw_if_failed();
    s.commit_residency();

    const std::uint64_t value = s.submitted + 1;
    const FeedbackCapture feedback(s.feedback, value, recording->label, s.injected_failure);
    s.injected_failure = nil;
    @autoreleasepool {
        MTL4CommitOptions* options = [MTL4CommitOptions new];
        [options addFeedbackHandler:^(id<MTL4CommitFeedback> result) {
          feedback.record(result);
        }];
        const id<MTL4CommandBuffer> buffers[1] = {recording->slot->command_buffer};
        [s.queue commit:buffers count:1 options:options];
        [s.queue signalEvent:s.event value:value];
    }
    s.submitted = value;
    recording->slot->last_commit = value;
    if (recording->heap != nil) {
        recording->slot->profiled_commit = value;
        recording->slot->profiled_label = recording->label;
        recording->slot->profiled_pipelines = std::move(recording->pipelines);
        recording->heap = nil;
    }
    s.sweep();
    return value;
}

void Gpu::set_full_barriers(bool on) noexcept { state_->full_barriers = on; }

// Dispatch profiling

void GpuState::resolve(Slot& slot) {
    const std::size_t count = slot.profiled_pipelines.size();
    if (slot.profiled_commit == 0 || count == 0) {
        slot.profiled_commit = 0;
        return;
    }
    __attribute__((objc_precise_lifetime)) NSData* data =
        [slot.heap resolveCounterRange:NSMakeRange(0, count + 1)];
    if (data == nil || data.length < (count + 1) * sizeof(MTL4TimestampHeapEntry)) {
        throw Error("the GPU timestamps of " + slot.profiled_label + " cannot be read");
    }
    const double period = 1.0 / static_cast<double>([device queryTimestampFrequency]);
    // NSData owns the readback until this loop ends. Byte loads need no structure alignment.
#pragma clang unsafe_buffer_usage begin
    const HostBytes stamps(
        std::span<const std::byte>(static_cast<const std::byte*>(data.bytes), data.length));
#pragma clang unsafe_buffer_usage end
    const auto timestamp = [&](std::size_t index) {
        return stamps
            .subspan(index * sizeof(MTL4TimestampHeapEntry) +
                     offsetof(MTL4TimestampHeapEntry, timestamp))
            .load<decltype(MTL4TimestampHeapEntry::timestamp)>(0);
    };
    for (std::size_t index = 0; index < count; ++index) {
        const double ticks =
            static_cast<double>(timestamp(index + 1)) - static_cast<double>(timestamp(index));
        dispatch_timings.push_back({slot.profiled_commit, slot.profiled_label,
                                    slot.profiled_pipelines[index], ticks * period});
    }
    slot.profiled_commit = 0;
    slot.profiled_pipelines.clear();
}

void Gpu::set_dispatch_timing(bool on) {
    if (on && !state_->profile_lead.valid()) {
        const Library& profile = library("profile");
        state_->profile_lead = profile.pipeline("kinomtl_profile_lead");
    }
    state_->dispatch_timing = on;
}

std::vector<DispatchTiming> Gpu::take_dispatch_timings() {
    GpuState& s = *state_;
    if (s.submitted > 0) {
        finish();
    }
    for (GpuState::Slot& slot : s.slots) {
        s.resolve(slot);
    }
    std::vector<DispatchTiming> taken;
    taken.swap(s.dispatch_timings);
    std::stable_sort(
        taken.begin(), taken.end(),
        [](const DispatchTiming& a, const DispatchTiming& b) { return a.commit < b.commit; });
    return taken;
}

}  // namespace kinomtl::runtime
