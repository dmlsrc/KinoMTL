// Kernel libraries and their pipelines (gpu.hpp): a library the build embeds loads by its name,
// once for a Gpu however often it is asked for, and a name the build embeds nothing under is
// refused, named; a pipeline is refused, named, when it runs fewer threads per threadgroup than its
// family dispatches it with, and built when it runs as many. Pipelines build on several threads
// at once: Library::build fills every request and names a failure once all have finished,
// run_concurrently runs every job and rethrows a failure after the rest, and a PipelineCache
// builds a key once however many threads ask for it, and again after a build that failed.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <print>
#include <string>
#include <string_view>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "metal_contracts.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

// The runtime's own kernel, dispatch profiling's lead dispatch.
constexpr char kFunction[] = "kinomtl_profile_lead";

using test::thrown;

void check_libraries(runtime::Gpu& gpu) {
    const runtime::Library& profile = gpu.library("profile");
    KINOMTL_EXPECT(&gpu.library("profile") == &profile, "a library loads once for a Gpu");
    KINOMTL_EXPECT(thrown([&] { gpu.library("nonesuch"); }) ==
                       "KinoMTL is built with no kernel library named nonesuch",
                   "a name the build embeds no library under is refused, named");
}

void check_exports(runtime::Gpu& gpu) {
    KINOMTL_EXPECT(thrown([] { runtime::Library{}.function_names(); }).contains("empty library"),
                   "an empty library cannot report compiled exports");
    for (const std::string_view library : test::kMetalLibraries) {
        std::vector<std::string> expected;
        for (const auto& contract : test::kMetalContracts) {
            if (contract.library == library) {
                expected.emplace_back(contract.entry_point);
            }
        }
        auto actual = gpu.library(library).function_names();
        std::ranges::sort(expected);
        std::ranges::sort(actual);
        for (const auto& name : actual) {
            if (!std::ranges::binary_search(expected, name)) {
                std::println("unmapped Metal entry point: {}/{}", library, name);
            }
        }
        for (const auto& name : expected) {
            if (!std::ranges::binary_search(actual, name)) {
                std::println("stale Metal entry point: {}/{}", library, name);
            }
        }
        KINOMTL_EXPECT(actual == expected,
                       std::string(library) + " must map every actual compiled entry point");
    }
}

void check_threads(runtime::Gpu& gpu) {
    const runtime::Library& profile = gpu.library("profile");
    const runtime::Pipeline plain = profile.pipeline(kFunction);
    const runtime::ShaderValidation validation = plain.shader_validation();
    std::println("library shader validation: {}", static_cast<int>(validation));
    const char* requested = std::getenv("MTL_SHADER_VALIDATION");
    if (requested != nullptr && std::string_view(requested) == "1") {
        KINOMTL_EXPECT(validation == runtime::ShaderValidation::enabled,
                       "the validation invocation must instrument the actual pipeline");
    }
    const std::uint32_t most = plain.max_threads_per_threadgroup();
    KINOMTL_EXPECT(most >= 32, "the pipeline runs at least a simdgroup: " + std::to_string(most));
    const runtime::Pipeline fitting = profile.pipeline(kFunction, {}, most);
    KINOMTL_EXPECT(fitting.valid() && fitting.max_threads_per_threadgroup() == most,
                   "a pipeline that runs the threads it needs is built");
    const std::string refused = thrown([&] { profile.pipeline(kFunction, {}, most + 1); });
    KINOMTL_EXPECT(refused == "the pipeline " + std::string(kFunction) + " runs at most " +
                                  std::to_string(most) + " threads per threadgroup, fewer than " +
                                  "the " + std::to_string(most + 1) + " it needs",
                   "one that runs fewer is refused, named: " + refused);
}

void check_concurrent_builds(runtime::Gpu& gpu) {
    const runtime::Library& profile = gpu.library("profile");
    std::array<runtime::Pipeline, 3> built;
    const runtime::PipelineRequest requests[] = {
        {&built[0], kFunction}, {&built[1], kFunction}, {&built[2], kFunction, {}, 32}};
    profile.build(requests);
    KINOMTL_EXPECT(std::ranges::all_of(built, [](const auto& p) { return p.valid(); }),
                   "Library::build fills every request");
    runtime::Pipeline other;
    const runtime::PipelineRequest failing[] = {{&other, kFunction}, {&other, "nonesuch"}};
    KINOMTL_EXPECT(thrown([&] { profile.build(failing); }).contains("no usable function nonesuch"),
                   "a request that cannot build is refused, named");

    std::atomic<int> ran = 0;
    std::vector<std::function<void()>> jobs(16, [&] { ++ran; });
    jobs[3] = [&] {
        ++ran;
        throw Error("job 3 failed");
    };
    KINOMTL_EXPECT(thrown([&] { runtime::run_concurrently(jobs); }) == "job 3 failed",
                   "run_concurrently rethrows a job's failure");
    KINOMTL_EXPECT(ran == 16, "and runs every job first: " + std::to_string(ran.load()));

    const runtime::PipelineCache<int> cache;
    std::atomic<int> builds = 0;
    std::vector<const runtime::Pipeline*> got(12, nullptr);
    std::vector<std::function<void()>> askers;
    for (std::size_t index = 0; index < got.size(); ++index) {
        askers.emplace_back([&, index] {
            got[index] = &cache.get(index % 2 == 0 ? 0 : 1, [&] {
                ++builds;
                return profile.pipeline(kFunction);
            });
        });
    }
    runtime::run_concurrently(askers);
    KINOMTL_EXPECT(builds == 2, "a cache builds each key once: " + std::to_string(builds.load()));
    bool one_each = got[0] != got[1] && got[0]->valid() && got[1]->valid();
    for (std::size_t index = 0; index < got.size(); ++index) {
        one_each = one_each && got[index] == got[index % 2];
    }
    KINOMTL_EXPECT(one_each, "and gives every thread asking for a key its one pipeline");
    KINOMTL_EXPECT(thrown([&] {
                       cache.get(2, []() -> runtime::Pipeline { throw Error("no build"); });
                   }) == "no build",
                   "a failed build throws");
    KINOMTL_EXPECT(cache.get(2, [&] { return profile.pipeline(kFunction); }).valid(),
                   "and leaves its key to build at the next request");
}

}  // namespace

int main() {
    return test::run("library", [] {
        runtime::Gpu gpu;
        check_libraries(gpu);
        check_exports(gpu);
        check_threads(gpu);
        check_concurrent_builds(gpu);
    });
}
