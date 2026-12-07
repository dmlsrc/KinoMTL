// The Metal 4 runtime: one device and one MTL4CommandQueue, a ring of command allocators with
// their argument tables and constants arenas, residency sets, and a shared event whose values
// order every lifetime. Every commit's feedback is read, and a GPU error stops the run.
//
// One thread drives a Gpu and everything made from it. Only the commit feedback arrives on
// another thread, and the runtime synchronizes that itself; and pipelines, which a Library and a
// PipelineCache build for any thread, so that run_concurrently can overlap their compiles.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/runtime/host_bytes.hpp"
#include "kinomtl/error.hpp"

// CoreVideo's pixel buffer, declared as <CoreVideo/CVPixelBuffer.h> declares it. That header
// brings in CoreServices, about 60,000 lines, which every file including this one would parse.
typedef struct __CVBuffer* CVPixelBufferRef;

namespace kinomtl::runtime {

class CommandBuffer;
class Gpu;
struct GpuState;  // internal: what a Gpu and everything made from it share

// A commit whose feedback reported a GPU error. After one, every later commit or wait on the same
// Gpu throws it again: the run cannot continue.
class CommitError : public Error {
   public:
    using Error::Error;
};

// Where a buffer's memory lives: shared memory is also visible to the CPU, gpu_only is not.
enum class Storage { shared, gpu_only };

// The residency sets a buffer or texture belongs to. Metal 4 keeps resident only what a residency
// set holds, and on Apple GPUs a dispatch that reads a non-resident buffer gets zeros without any
// error, so everything the runtime makes or wraps joins a set. Media holds the textures over
// frames that enter or leave through a framework, which come and go with every frame.
//
// Each residency is held in sets of at most 5% of the device's recommended working set (64 MiB at
// least), as MLX holds its allocations, and every set is attached to the queue as it is made. A
// set is committed and its residency requested as an allocation joins it, so the allocation is
// wired from then on and memory pressure evicts file cache rather than compressing it. macOS
// decides residency per set, so a set that loses its residency under pressure costs only its own
// allocations. A queue takes at most 32 sets (Metal asserts past that); past that, an allocation
// joins the emptiest set of its residency, which then grows past the cap.
//
// A request does not keep memory wired for long: macOS lets it lapse 2 to 3 s after the GPU goes
// idle. A thread of the runtime's own renews the request of every set that holds anything twice a
// second, so what the sets hold stays wired while the GPU idles.
enum class Residency { weights, activations, media };

// One residency set: its residency and the bytes of the allocations it holds.
struct ResidencySetSize {
    Residency residency = Residency::activations;
    std::size_t bytes = 0;
};

// One commit's GPU time, from its feedback: seconds on the GPU's clock.
struct CommitTiming {
    std::uint64_t value = 0;
    std::string label;
    double gpu_start = 0;
    double gpu_end = 0;
};

// One dispatch's GPU time, from timestamps around it: the pipeline it ran, the commit it was in,
// and the seconds from the end of the work before it to its own end.
struct DispatchTiming {
    std::uint64_t commit = 0;
    std::string command_buffer;
    std::string pipeline;
    double seconds = 0;
};

// Threadgroup or grid extents.
struct Size3 {
    std::uint32_t x = 1;
    std::uint32_t y = 1;
    std::uint32_t z = 1;
};

// A GPU buffer: an MTLBuffer the runtime owns, bound by address. Destroying one while committed
// work may still use it defers the release until the shared event shows that work finished.
class Buffer {
   public:
    Buffer() noexcept;
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;
    ~Buffer();

    bool valid() const noexcept { return impl_ != nullptr; }
    std::size_t size() const noexcept { return size_; }
    std::uint64_t gpu_address() const noexcept { return address_; }
    // Whether a CPU byte view is available.
    bool cpu_visible() const noexcept { return static_cast<bool>(host_); }
    // Borrowed CPU storage. Keep its storage owner alive and wait for GPU writes before reading.
    // Empty and gpu_only buffers have no CPU view.
    HostBytes bytes() const [[clang::lifetimebound]] {
        if (!valid() || !host_) {
            throw Error("an empty or GPU-only buffer has no CPU byte view");
        }
        return host_;
    }

   private:
    friend class Gpu;
    struct Impl;
    Buffer(std::unique_ptr<Impl> impl, std::size_t size, std::uint64_t address,
           HostBytes host) noexcept;

    std::unique_ptr<Impl> impl_;
    std::size_t size_ = 0;
    std::uint64_t address_ = 0;
    HostBytes host_;  // the CPU view, which impl_'s buffer keeps alive; none when gpu_only
};

// The pixel format a plane of a pixel buffer is viewed in.
enum class PlaneFormat {
    r16_uint,    // one 16-bit channel, such as a 10-bit 4:2:0 frame's luma
    rg16_uint,   // two 16-bit channels, such as its interleaved chroma
    rgba8_uint,  // four 8-bit channels in memory order, such as a BGRA frame's B, G, R and A
};

// A Metal texture over one plane of an IOSurface-backed pixel buffer, made through the device's
// CVMetalTextureCache, for a kernel to write a frame that a framework then encodes, or to read one
// a framework decoded, with no copy. It keeps the pixel buffer alive and resident
// (Residency::media) while held; destroying it while committed work may still use it defers the
// release until the shared event shows that work finished, as for buffers.
class Texture {
   public:
    Texture() noexcept;
    Texture(Texture&& other) noexcept;
    Texture& operator=(Texture&& other) noexcept;
    ~Texture();

    bool valid() const noexcept { return impl_ != nullptr; }
    std::uint32_t width() const noexcept { return width_; }
    std::uint32_t height() const noexcept { return height_; }
    PlaneFormat format() const noexcept { return format_; }

   private:
    friend class Gpu;
    friend class CommandBuffer;
    struct Impl;
    Texture(std::unique_ptr<Impl> impl, std::uint32_t width, std::uint32_t height,
            PlaneFormat format) noexcept;

    std::unique_ptr<Impl> impl_;
    std::uint32_t width_ = 0;
    std::uint32_t height_ = 0;
    PlaneFormat format_ = PlaneFormat::r16_uint;
};

enum class ShaderValidation { default_policy, enabled, disabled };

// A compute pipeline, built before any timed work.
class Pipeline {
   public:
    Pipeline() noexcept;
    Pipeline(Pipeline&& other) noexcept;
    Pipeline& operator=(Pipeline&& other) noexcept;
    ~Pipeline();

    bool valid() const noexcept { return impl_ != nullptr; }
    // The largest threadgroup this pipeline can run.
    std::uint32_t max_threads_per_threadgroup() const noexcept { return max_threads_; }
    // The state Metal reported when it created this pipeline, not the requested environment.
    ShaderValidation shader_validation() const noexcept;

   private:
    friend class CommandBuffer;
    friend class Gpu;
    friend class Library;
    struct Impl;
    Pipeline(std::unique_ptr<Impl> impl, std::uint32_t max_threads) noexcept;

    std::unique_ptr<Impl> impl_;
    std::uint32_t max_threads_ = 0;
};

// A value for one of a kernel's uint function constants.
struct FunctionConstant {
    std::uint32_t index;
    std::uint32_t value;
};

// One pipeline of a Library::build call: `function` specialized with `constants` and needing
// `threads` per threadgroup, as Library::pipeline takes them, written into `into`.
struct PipelineRequest {
    Pipeline* into = nullptr;
    std::string_view function;
    std::span<const FunctionConstant> constants = {};
    std::uint32_t threads = 0;
};

// Runs `jobs` at once on the system's worker threads and returns when every one has finished,
// then rethrows the first exception any of them threw. Metal compiles the pipelines that its cache
// does not hold in parallel (on an M1 Max, 24 products in 1.1 s against 0.26 s each one after
// another), so a model builds the pipelines it will run this way, before any timed work.
void run_concurrently(std::span<const std::function<void()>> jobs);

// A batch of pipeline-building jobs run on the system's worker threads while the thread that made
// it goes on, for builds that overlap other work: a lookup that needs a pipeline a job is building
// waits for it, and one no job has reached builds it itself (PipelineCache). Destroying the batch
// waits for its jobs, so it must go before anything they read. A job's failure is left to the
// encode that needs its pipeline, which builds it again and throws. Its jobs run at utility QoS,
// below the work beside them: at the same QoS as run_concurrently's, forty compiles slowed a
// tokenizer's load on the main thread from 0.17 to 0.59 s.
class PipelineBatch {
   public:
    explicit PipelineBatch(std::vector<std::function<void()>> jobs);
    ~PipelineBatch();
    PipelineBatch(const PipelineBatch&) = delete;
    PipelineBatch& operator=(const PipelineBatch&) = delete;

    // Waits for every job.
    void wait();

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Pipelines built in this process so far, by any Library and on any thread, each one a compile
// when Metal's cache does not hold it: a test counts the builds a component's first run makes
// after it built what it would run ahead, which must be none.
std::uint64_t pipeline_builds() noexcept;
// The same for the kernel library `library` alone, so that a test can tell which parts of a run
// built pipelines: a library one part alone uses counts that part's builds.
std::uint64_t pipeline_builds(std::string_view library);

// Pipelines built on first use, one for each key, that any thread may ask for: the first thread
// to ask for a key builds its pipeline while later ones wait for it, and different keys build at
// the same time. A kernel family keeps its pipelines in one, so that pipelines it will need can
// be built ahead on several threads.
template <class Key>
class PipelineCache {
   public:
    PipelineCache() : state_(std::make_unique<State>()) {}

    // The pipeline for `key`, from `build()` the first time it is asked for. A build that throws
    // leaves the key unbuilt, and the next request tries again.
    template <class Build>
    const Pipeline& get(const Key& key, const Build& build) const {
        Entry* entry = nullptr;
        {
            const std::lock_guard lock(state_->mutex);
            std::unique_ptr<Entry>& slot = state_->entries[key];
            if (!slot) {
                slot = std::make_unique<Entry>();
            }
            entry = slot.get();
        }
        std::call_once(entry->once, [&] { entry->pipeline = build(); });
        return entry->pipeline;
    }

   private:
    struct Entry {
        std::once_flag once;
        Pipeline pipeline;
    };
    struct State {
        std::mutex mutex;
        std::map<Key, std::unique_ptr<Entry>> entries;
    };
    std::unique_ptr<State> state_;
};

// A compiled .metallib.
class Library {
   public:
    Library() noexcept;
    Library(Library&& other) noexcept;
    Library& operator=(Library&& other) noexcept;
    ~Library();

    // The actual public entry points in the compiled library, for diagnostics and coverage.
    std::vector<std::string> function_names() const;

    // Specializes `function` with `constants` and builds its pipeline. Throws kinomtl::Error when
    // Metal cannot, or when the pipeline runs fewer than `threads` threads per threadgroup: the
    // most its kernel family dispatches it with, which 0 leaves to each dispatch's own check.
    Pipeline pipeline(std::string_view function, std::span<const FunctionConstant> constants = {},
                      std::uint32_t threads = 0) const;
    // Builds each request's pipeline into its `into`, all at once (run_concurrently). Throws
    // kinomtl::Error as pipeline() does, once every build has finished.
    void build(std::span<const PipelineRequest> requests) const;

   private:
    friend class Gpu;
    struct Impl;
    explicit Library(std::unique_ptr<Impl> impl) noexcept;

    std::unique_ptr<Impl> impl_;
};

// Commands being recorded, from Gpu::begin until Gpu::commit. Bindings are argument-table slots
// (a kernel's [[buffer(n)]] indices); each dispatch snapshots the slots bound so far.
class CommandBuffer {
   public:
    CommandBuffer(CommandBuffer&& other) noexcept;
    CommandBuffer& operator=(CommandBuffer&& other) = delete;
    // Abandons the commands if they were never committed.
    ~CommandBuffer();

    // Binds a GPU address to a slot.
    void bind(std::uint32_t slot, std::uint64_t gpu_address);
    // Binds a texture to a texture slot (a kernel's [[texture(n)]] index).
    void bind_texture(std::uint32_t slot, const Texture& texture);
    // Copies a small value into this command buffer's constants arena and binds its address,
    // for kernel parameters such as `constant float& eps [[buffer(n)]]`.
    template <class T>
    void bind_constant(std::uint32_t slot, const T& value) {
        bind_bytes(slot, std::as_bytes(std::span(&value, 1)));
    }
    // The same for a small array, such as a kernel's table of taps.
    template <class T>
    void bind_array(std::uint32_t slot, std::span<const T> values) {
        bind_bytes(slot, std::as_bytes(values));
    }
    // Dispatches `groups` threadgroups of `threads` threads each.
    void dispatch(const Pipeline& pipeline, Size3 groups, Size3 threads);
    // Makes later dispatches in this command buffer wait for the earlier ones and see their
    // writes. Work in earlier command buffers is always ordered before this one.
    void barrier();

   private:
    friend class Gpu;
    struct Impl;
    explicit CommandBuffer(std::unique_ptr<Impl> impl) noexcept;
    void bind_bytes(std::uint32_t slot, std::span<const std::byte> bytes);

    std::unique_ptr<Impl> impl_;
};

// The device, its queue and everything that orders and tracks work on it.
class Gpu {
   public:
    // The system's default Metal device, which must support the Metal 4 family.
    Gpu();
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;
    // Waits for committed work. A GPU error that was never reported is written to stderr, and the
    // process aborts unless another exception is already unwinding.
    ~Gpu();

    std::string device_name() const;
    // The longest buffer the device can make, which also bounds a window over a mapped file.
    std::size_t max_buffer_length() const;
    // The bytes the device has allocated for this process now (MTLDevice currentAllocatedSize).
    std::size_t allocated_size() const;
    // The most the device should hold resident (MTLDevice recommendedMaxWorkingSetSize), which
    // follows iogpu.wired_limit_mb; residency past it fails a commit with out of memory.
    std::size_t recommended_working_set() const;
    // The residency sets, in the order they were made, for run reports.
    std::vector<ResidencySetSize> residency_sets() const;
    // The most bytes an allocation's set may hold before the allocation starts another set.
    std::size_t residency_set_cap() const;

    // A new buffer of `bytes` bytes in `residency`.
    Buffer new_buffer(std::size_t bytes, Storage storage, Residency residency,
                      std::string_view label);
    // A shared buffer over `length` bytes of existing memory at `page_aligned`, without a copy.
    // Both must be multiples of the page size. `owner` is released with the buffer, after the
    // GPU has finished with it, and must keep the memory mapped until then.
    Buffer wrap_memory(HostBytes pages, std::shared_ptr<const void> owner, Residency residency,
                       std::string_view label);

    // A texture over plane `plane` of `pixel_buffer`, which must be IOSurface-backed and Metal
    // compatible, in `format`, for shader reads and writes. A pixel buffer that is not planar,
    // such as a BGRA frame, is its own plane 0.
    Texture plane_texture(CVPixelBufferRef pixel_buffer, std::size_t plane, PlaneFormat format,
                          std::string_view label);

    // The kernel library `name`, one the build embeds (cmake/kinomtl_metal.cmake), loaded on first
    // use. Throws kinomtl::Error for a name the build embeds no library under, or a library Metal
    // cannot load.
    const Library& library(std::string_view name);

    // Starts recording. One command buffer may be open at a time.
    CommandBuffer begin(std::string_view label);
    // Ends and commits the command buffer. Returns the value the shared event reaches when this
    // commit and every earlier one have finished.
    std::uint64_t commit(CommandBuffer& command_buffer);
    // Waits until every commit up to `value` has finished; throws CommitError if any reported an
    // error.
    void wait(std::uint64_t value);
    // Waits for everything committed so far.
    void finish();

    // Debug mode: a barrier before every dispatch. A result that changes when this is on comes
    // from a missing barrier.
    void set_full_barriers(bool on) noexcept;

    // Collects every later commit's GPU start and end times from its feedback, or stops.
    void set_timing(bool on);
    // The timings of commits whose feedback has arrived since the last call, in commit order.
    std::vector<CommitTiming> take_timings();

    // Profiling: writes a GPU timestamp after every dispatch of later command buffers, or stops.
    // The timestamps wait for the work before them, so a profiled run is slightly slower. Each
    // profiled command buffer starts with a one-thread dispatch of its own, and its first
    // timestamp follows that: one taken before any dispatch had finished could come out late,
    // within the first dispatch, and read it short.
    void set_dispatch_timing(bool on);
    // Waits for everything committed, then returns the dispatches profiled since the last call.
    std::vector<DispatchTiming> take_dispatch_timings();

    // For tests only: the next commit's feedback handler reports an error with the structure of
    // the real out-of-memory failure observed on the M1 Max, as if Metal had reported it, while
    // the GPU runs the work normally: MTL4CommandQueueErrorDomain 1, over `description` as
    // MTL4CommandQueueErrorDomain 3, over IOGPUCommandQueueErrorDomain 8. No ordinary dispatch
    // makes a real commit fail on Apple GPUs (bad accesses read zeros or are dropped; a real
    // failure needs more memory than the GPU's wired limit, or a timeout), so this is how a test
    // proves that a failed commit stops the run.
    void fail_next_commit_for_testing(const std::string& description);
    // For tests only: the residency set cap for later allocations, without the 64 MiB floor, so a
    // test reaches several sets with small buffers. 0 keeps one set per residency.
    void set_residency_set_cap_for_testing(std::size_t bytes);
    // For tests only: pauses the renewal of residency requests and ends every request now, as if
    // they had lapsed, or resumes the renewal with one at once. Allocations made while paused
    // still request their sets' residency.
    void set_residency_renewal_for_testing(bool on);

   private:
    std::shared_ptr<GpuState> state_;
};

// A shared buffer of `bytes` bytes in `residency`, at least 16, so that a buffer for nothing can
// still be made.
inline Buffer shared_buffer(Gpu& gpu, std::size_t bytes, Residency residency,
                            std::string_view label) {
    return gpu.new_buffer(std::max<std::size_t>(bytes, 16), Storage::shared, residency, label);
}

}  // namespace kinomtl::runtime
