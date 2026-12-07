// The runtime's profiling, which `kinomtl-dev decode --profile` reports: with commit timing on,
// every commit reports its label and GPU start and end times, in commit order; with dispatch timing
// on, every dispatch reports its command buffer, the pipeline it ran and a duration, including
// command buffers that reuse an allocator slot; with both off, nothing is collected.
#include <cstddef>
#include <cstring>
#include <print>
#include <span>
#include <string>
#include <vector>

#include "engine/kernels/rms_norm.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

constexpr std::int64_t kRows = 64;
constexpr std::int64_t kWidth = 256;
// More command buffers than the runtime's ring of allocators, so slots are reused.
constexpr int kCommits = 5;

}  // namespace

int main() {
    return kinomtl::test::run("timing", [] {
        runtime::Gpu gpu;
        const kernels::RmsNormWeighted norm(gpu, kWidth);
        const std::vector<_Float16> x =
            test::normal_f16(static_cast<std::size_t>(kRows * kWidth), 0.0f, 1.0f, 7);
        const std::vector<_Float16> w = test::normal_f16(kWidth, 1.0f, 0.1f, 8);
        runtime::Buffer x_buffer = gpu.new_buffer(x.size() * 2, runtime::Storage::shared,
                                                  runtime::Residency::activations, "x");
        runtime::Buffer w_buffer = gpu.new_buffer(w.size() * 2, runtime::Storage::shared,
                                                  runtime::Residency::activations, "w");
        runtime::Buffer y_buffer = gpu.new_buffer(x.size() * 2, runtime::Storage::shared,
                                                  runtime::Residency::activations, "y");
        x_buffer.bytes().copy_from(std::as_bytes(std::span(x)).first(x.size() * 2));
        w_buffer.bytes().copy_from(std::as_bytes(std::span(w)).first(w.size() * 2));
        const auto run = [&](int commits) {
            for (int index = 0; index < commits; ++index) {
                runtime::CommandBuffer commands = gpu.begin("timed " + std::to_string(index));
                for (int dispatch = 0; dispatch < 2; ++dispatch) {
                    commands.barrier();
                    norm.encode(
                        commands, runtime::view(x_buffer, runtime::DType::f16, {kRows, kWidth}),
                        runtime::view(w_buffer, runtime::DType::f16, {kWidth}),
                        runtime::view(y_buffer, runtime::DType::f16, {kRows, kWidth}), 1e-6f, 0.0f);
                }
                gpu.commit(commands);
            }
            gpu.finish();
        };

        gpu.set_timing(true);
        gpu.set_dispatch_timing(true);
        run(kCommits);
        const std::vector<runtime::CommitTiming> commits = gpu.take_timings();
        const std::vector<runtime::DispatchTiming> dispatches = gpu.take_dispatch_timings();
        std::print("{:d} commits and {:d} dispatches timed\n", commits.size(), dispatches.size());
        KINOMTL_EXPECT(commits.size() == kCommits, "every commit is timed");
        for (std::size_t index = 0; index < commits.size(); ++index) {
            KINOMTL_EXPECT(
                commits[index].label == "timed " + std::to_string(index) &&
                    commits[index].gpu_start > 0 &&
                    commits[index].gpu_end >= commits[index].gpu_start &&
                    (index == 0 || commits[index].value > commits[index - 1].value),
                "commit " + std::to_string(index) + " has its label and GPU times, in order");
        }
        KINOMTL_EXPECT(dispatches.size() == 2 * kCommits, "every dispatch is timed");
        double total = 0;
        for (std::size_t index = 0; index < dispatches.size(); ++index) {
            const runtime::DispatchTiming& timing = dispatches[index];
            total += timing.seconds;
            KINOMTL_EXPECT(
                timing.command_buffer == "timed " + std::to_string(index / 2) &&
                    timing.pipeline.find("rms_norm_weighted_rows_half") != std::string::npos &&
                    timing.seconds >= 0,
                "dispatch " + std::to_string(index) + " names its command buffer and pipeline");
        }
        KINOMTL_EXPECT(total > 0, "the dispatches took time");

        gpu.set_timing(false);
        gpu.set_dispatch_timing(false);
        run(1);
        KINOMTL_EXPECT(gpu.take_timings().empty() && gpu.take_dispatch_timings().empty(),
                       "nothing is collected with timing off");
    });
}
