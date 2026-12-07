// A commit whose feedback reports an error stops the run: the error surfaces as a CommitError
// naming that commit and the cause under the error even when only a later commit is waited for,
// and nothing runs after it. The error is injected with Gpu::fail_next_commit_for_testing in the
// structure a real out-of-memory failure had on the M1 Max (provoked once with the GPU wired limit
// lowered by hand), because no ordinary dispatch makes a real commit fail on Apple GPUs; the GPU
// runs every command buffer here normally.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#include "engine/kernels/rms_norm.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

constexpr std::int64_t kRows = 4;
constexpr std::int64_t kWidth = 256;

struct Inputs {
    runtime::Buffer x;
    runtime::Buffer weight;
    runtime::Buffer y;
};

// Commits one small RMSNorm, an ordinary dispatch that succeeds on the GPU.
std::uint64_t commit_one(runtime::Gpu& gpu, const kernels::RmsNormWeighted& norm,
                         const Inputs& inputs, const char* label) {
    runtime::CommandBuffer commands = gpu.begin(label);
    norm.encode(commands, runtime::view(inputs.x, runtime::DType::f16, {kRows, kWidth}),
                runtime::view(inputs.weight, runtime::DType::f16, {kWidth}),
                runtime::view(inputs.y, runtime::DType::f16, {kRows, kWidth}), 1.0e-6f, 0.0f);
    return gpu.commit(commands);
}

}  // namespace

int main() {
    return kinomtl::test::run("commit_error", [] {
        runtime::Gpu gpu;
        const kernels::RmsNormWeighted norm(gpu, kWidth);
        const std::vector<_Float16> x = test::normal_f16(kRows * kWidth, 0.0f, 1.0f, 20261029);
        const std::vector<_Float16> weight = test::normal_f16(kWidth, 1.0f, 0.1f, 20261030);
        Inputs inputs{
            gpu.new_buffer(x.size() * sizeof(_Float16), runtime::Storage::shared,
                           runtime::Residency::activations, "x"),
            gpu.new_buffer(weight.size() * sizeof(_Float16), runtime::Storage::shared,
                           runtime::Residency::activations, "weight"),
            gpu.new_buffer(x.size() * sizeof(_Float16), runtime::Storage::shared,
                           runtime::Residency::activations, "y"),
        };
        inputs.x.bytes().copy_from(std::as_bytes(std::span(x)).first(x.size() * sizeof(_Float16)));
        inputs.weight.bytes().copy_from(
            std::as_bytes(std::span(weight)).first(weight.size() * sizeof(_Float16)));

        // A normal commit's feedback is read and the wait for it returns.
        gpu.wait(commit_one(gpu, norm, inputs, "first, normal"));

        // The second commit's feedback reports the injected error, and only the third commit is
        // waited for. The error must surface there, or at the third commit's begin or commit if
        // the second commit's feedback has already arrived by then.
        // The cause the real failure carried. Its top-level error had no description of its own
        // and code 1, which reads as Timeout, so a message must show what lies under it.
        const std::string cause =
            "Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)";
        gpu.fail_next_commit_for_testing(cause);
        std::string message;
        try {
            commit_one(gpu, norm, inputs, "second, failed");
            gpu.wait(commit_one(gpu, norm, inputs, "third, normal"));
        } catch (const runtime::CommitError& error) {
            message = error.what();
        }
        KINOMTL_EXPECT(!message.empty(),
                       "a commit whose feedback reported an error did not stop "
                       "the run");
        for (const std::string& part : {"GPU commit 2 (second, failed) failed: " + cause,
                                        std::string("MTL4CommandQueueErrorDomain 3"),
                                        std::string("IOGPUCommandQueueErrorDomain 8")}) {
            KINOMTL_EXPECT(message.find(part) != std::string::npos,
                           "the error names the failed commit, its cause and the codes under it, "
                           "but lacks \"" +
                               part + "\": " + message);
        }

        // Nothing runs after a failed commit.
        bool refused = false;
        try {
            const runtime::CommandBuffer more = gpu.begin("after the failure");
        } catch (const runtime::CommitError&) {
            refused = true;
        }
        KINOMTL_EXPECT(refused, "a command buffer was begun after a failed commit");
    });
}
