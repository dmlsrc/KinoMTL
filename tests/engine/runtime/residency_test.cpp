// The runtime's residency sets, as the transformer's 38 GB of weights need them: a dispatch finds
// every set's buffers resident even when their residency requests have lapsed, sets hold at most
// the cap, a queue never takes more sets than Metal allows, and the sets of released allocations
// take later ones. Whether weights stay wired while the GPU idles is not checked: only the
// system's wired count shows it, which other processes move by hundreds of MiB, and a process's
// own wired size counts the allocation whether or not its pages are wired.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "engine/kernels/rms_norm.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/engine/kernels/rms_norm_reference.hpp"
#include "tests/support/fp16_tolerance.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using runtime::Buffer;
using runtime::Residency;
using runtime::Storage;

// An RMSNorm whose every input and output must be resident when its command buffer runs: a
// non-resident read gets zeros and a non-resident write is dropped, so the NaN the output starts
// with remains.
struct NormCase {
    static constexpr std::int64_t kRows = 4;
    static constexpr std::int64_t kWidth = 2048;
    std::vector<_Float16> x, w;
    Buffer x_buffer, w_buffer, y_buffer;
};

NormCase make_norm_case(runtime::Gpu& gpu) {
    constexpr auto count = static_cast<std::size_t>(NormCase::kRows * NormCase::kWidth);
    NormCase c;
    c.x = test::normal_f16(count, 0.0f, 1.0f, 20261024);
    c.w = test::normal_f16(NormCase::kWidth, 1.0f, 0.1f, 20261025);
    c.x_buffer = gpu.new_buffer(count * 2, Storage::shared, Residency::activations, "norm x");
    c.w_buffer =
        gpu.new_buffer(NormCase::kWidth * 2, Storage::shared, Residency::weights, "norm w");
    c.y_buffer = gpu.new_buffer(count * 2, Storage::shared, Residency::activations, "norm y");
    c.x_buffer.bytes().copy_from(std::as_bytes(std::span(c.x)).first(count * 2));
    c.w_buffer.bytes().copy_from(std::as_bytes(std::span(c.w)).first(NormCase::kWidth * 2));
    for (std::size_t i = 0; i < count; ++i) {
        c.y_buffer.bytes().store<_Float16>(i, test::fp16_nan());
    }
    return c;
}

void run_norm_case(runtime::Gpu& gpu, const kernels::RmsNormWeighted& norm, const NormCase& c,
                   const std::string& name) {
    constexpr std::int64_t rows = NormCase::kRows, width = NormCase::kWidth;
    constexpr auto count = static_cast<std::size_t>(rows * width);
    runtime::CommandBuffer commands = gpu.begin("residency test: " + name);
    norm.encode(commands, runtime::view(c.x_buffer, runtime::DType::f16, {rows, width}),
                runtime::view(c.w_buffer, runtime::DType::f16, {width}),
                runtime::view(c.y_buffer, runtime::DType::f16, {rows, width}), 1e-6f, 0.0f);
    gpu.wait(gpu.commit(commands));
    const auto y = c.y_buffer.bytes().values<_Float16>();
    const std::vector<double> exact = test::rms_norm_exact(c.x, c.w, width, 1e-6f, 0.0f);
    const test::Fp16Agreement agreement = test::compare_fp16(y | std::views::take(count), exact);
    KINOMTL_EXPECT(agreement.all_finite && agreement.worst <= 1.0,
                   name + ": the RMSNorm is wrong at element " +
                       std::to_string(agreement.worst_index) + " (" +
                       std::to_string(static_cast<double>(y[agreement.worst_index])) + ", exact " +
                       std::to_string(exact[agreement.worst_index]) + ")");
}

// A dispatch finds its buffers resident after every residency request has ended, because the
// queue holds their sets: the requests end as if they had lapsed, with the renewal paused, after
// the dispatch's buffers were allocated, which requests their residency.
void check_lapsed() {
    runtime::Gpu gpu;
    const kernels::RmsNormWeighted norm(gpu, static_cast<int>(NormCase::kWidth));
    gpu.set_residency_renewal_for_testing(false);
    const NormCase c = make_norm_case(gpu);
    gpu.set_residency_renewal_for_testing(false);
    run_norm_case(gpu, norm, c, "after every residency request ended");
}

std::size_t count_sets(const runtime::Gpu& gpu, Residency residency) {
    const std::vector<runtime::ResidencySetSize> sets = gpu.residency_sets();
    return static_cast<std::size_t>(std::count_if(
        sets.begin(), sets.end(),
        [&](const runtime::ResidencySetSize& set) { return set.residency == residency; }));
}

// Allocations pack into the first set with room under the cap: three 300 KiB buffers fit a 1 MiB
// set and a fourth does not, whatever page rounding the allocation takes.
void check_cap() {
    runtime::Gpu gpu;
    constexpr std::size_t kCap = std::size_t{1} << 20;
    gpu.set_residency_set_cap_for_testing(kCap);
    std::vector<Buffer> buffers;
    for (int i = 0; i < 10; ++i) {
        buffers.push_back(
            gpu.new_buffer(300 * 1024, Storage::gpu_only, Residency::weights, "packed weights"));
    }
    std::size_t total = 0;
    for (const runtime::ResidencySetSize& set : gpu.residency_sets()) {
        if (set.residency == Residency::weights) {
            KINOMTL_EXPECT(set.bytes <= kCap, "a weights set holds " + std::to_string(set.bytes) +
                                                  " bytes, over its cap of " +
                                                  std::to_string(kCap));
            total += set.bytes;
        }
    }
    KINOMTL_EXPECT(total >= 10 * 300 * 1024, "the weights sets hold " + std::to_string(total) +
                                                 " bytes for 10 buffers of " +
                                                 std::to_string(300 * 1024));
    KINOMTL_EXPECT(count_sets(gpu, Residency::weights) == 4,
                   "10 buffers of 300 KiB took " +
                       std::to_string(count_sets(gpu, Residency::weights)) +
                       " weights sets of 1 MiB, not 4");
}

// With a cap no allocation fits under, each allocation takes a set of its own, so the dispatch's
// three buffers sit in three sets made after the runtime's first ones.
void check_new_sets_resident() {
    runtime::Gpu gpu;
    const kernels::RmsNormWeighted norm(gpu, static_cast<int>(NormCase::kWidth));
    gpu.set_residency_set_cap_for_testing(1);
    Buffer weights =
        gpu.new_buffer(16 * 1024, Storage::shared, Residency::weights, "first weights");
    Buffer activations =
        gpu.new_buffer(16 * 1024, Storage::shared, Residency::activations, "first activations");
    const std::size_t sets = gpu.residency_sets().size();
    const NormCase c = make_norm_case(gpu);
    KINOMTL_EXPECT(gpu.residency_sets().size() == sets + 3,
                   "the dispatch's three buffers did not take a set each: " +
                       std::to_string(gpu.residency_sets().size()) + " sets, " +
                       std::to_string(sets) + " before them");
    run_norm_case(gpu, norm, c, "sets made after the first");
}

// A queue takes at most 32 residency sets. Past that, allocations join existing sets of their
// residency, and a dispatch over them still sees them resident.
void check_set_limit() {
    runtime::Gpu gpu;
    const kernels::RmsNormWeighted norm(gpu, static_cast<int>(NormCase::kWidth));
    gpu.set_residency_set_cap_for_testing(1);
    std::vector<Buffer> held;
    for (int i = 0; i < 40; ++i) {
        held.push_back(
            gpu.new_buffer(16 * 1024, Storage::shared, Residency::activations, "set limit filler"));
    }
    KINOMTL_EXPECT(gpu.residency_sets().size() == 32,
                   "40 allocations that each want a set of their own made " +
                       std::to_string(gpu.residency_sets().size()) + " sets, not 32");
    const NormCase c = make_norm_case(gpu);
    run_norm_case(gpu, norm, c, "past 32 sets");
    KINOMTL_EXPECT(gpu.residency_sets().size() == 32,
                   "the dispatch's buffers made " + std::to_string(gpu.residency_sets().size()) +
                       " sets, not 32");
}

// A released allocation leaves its set, whose room the next allocation takes: allocating and
// releasing one buffer 40 times makes no new sets, and the sets end empty.
void check_reuse() {
    runtime::Gpu gpu;
    gpu.set_residency_set_cap_for_testing(1);
    const std::size_t sets = gpu.residency_sets().size();
    for (int i = 0; i < 40; ++i) {
        Buffer transient =
            gpu.new_buffer(16 * 1024, Storage::gpu_only, Residency::weights, "transient weights");
    }
    KINOMTL_EXPECT(gpu.residency_sets().size() == sets,
                   "40 allocations released one after another made " +
                       std::to_string(gpu.residency_sets().size() - sets) + " new sets");
    for (const runtime::ResidencySetSize& set : gpu.residency_sets()) {
        KINOMTL_EXPECT(set.bytes == 0, "a set still counts " + std::to_string(set.bytes) +
                                           " bytes after every allocation was released");
    }
}

// Framework temporaries must not keep a released buffer's storage alive. The residency sets'
// byte counts alone cannot detect this: they already exclude an allocation awaiting an outer
// autorelease pool. Plain C++ callers do not own such a pool.
void check_released_storage(Storage storage) {
    runtime::Gpu gpu;
    constexpr std::size_t kBytes = std::size_t{1} << 20;
    const std::size_t before = gpu.allocated_size();
    for (int i = 0; i < 8; ++i) {
        Buffer transient =
            gpu.new_buffer(kBytes, storage, Residency::activations, "temporary storage");
    }
    const std::size_t after = gpu.allocated_size();
    KINOMTL_EXPECT(after <= before + kBytes,
                   "eight released buffers retained Metal storage: " + std::to_string(before) +
                       " bytes before, " + std::to_string(after) + " after");
}

void check_host_views() {
    runtime::Gpu gpu;
    const auto rejects = [](auto operation, const char* message) {
        bool rejected = false;
        try {
            operation();
        } catch (const Error&) {
            rejected = true;
        }
        KINOMTL_EXPECT(rejected, message);
    };
    Buffer empty;
    rejects([&] { empty.bytes(); }, "an empty buffer cannot expose host bytes");
    Buffer device = gpu.new_buffer(16, Storage::gpu_only, Residency::activations, "device view");
    rejects([&] { device.bytes(); }, "GPU-only storage cannot expose host bytes");
    const auto device_view = runtime::view(device, runtime::DType::f32, {4});
    KINOMTL_EXPECT(!device_view.host && device_view.address == device.gpu_address(),
                   "a GPU-only tensor keeps its address without inventing a host view");

    Buffer shared = gpu.new_buffer(16, Storage::shared, Residency::activations, "host view");
    const auto tail = runtime::view(shared, runtime::DType::f32, {2}, 8);
    KINOMTL_EXPECT(tail.host.size() == 8 && tail.address == shared.gpu_address() + 8,
                   "a view ending at the allocation boundary exposes only its own bytes");
    tail.host.store<float>(1, 3.5f);
    KINOMTL_EXPECT(shared.bytes().load<float>(3) == 3.5f,
                   "the exact-end view writes its last value");
    rejects([&] { runtime::view(shared, runtime::DType::f32, {2}, 9); },
            "a tensor that runs past its buffer is rejected");
    rejects(
        [&] {
            runtime::view(shared, runtime::DType::f32, {1},
                          std::numeric_limits<std::size_t>::max());
        },
        "an overflowing offset is rejected before address arithmetic");
}

}  // namespace

int main() {
    return kinomtl::test::run("residency", [] {
        check_lapsed();
        check_cap();
        check_new_sets_resident();
        check_set_limit();
        check_reuse();
        check_released_storage(Storage::shared);
        check_released_storage(Storage::gpu_only);
        check_host_views();
    });
}
