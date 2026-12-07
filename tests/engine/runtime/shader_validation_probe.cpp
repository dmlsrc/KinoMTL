// A child-process control for Metal's diagnostic coverage, separate from the ordinary suite.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <print>
#include <span>
#include <string_view>

#include "engine/runtime/gpu.hpp"
#include "kinomtl/program.hpp"
#include "tests/support/harness.hpp"

int main(int argc, char** argv) {
    const std::span<char* const> arguments = kinomtl::program_arguments(argc, argv);
    if (arguments.size() != 2 || (std::string_view(arguments[1]) != "valid" &&
                                  std::string_view(arguments[1]) != "invalid")) {
        std::println(stderr, "usage: shader_validation_probe valid|invalid");
        return 2;
    }
    const bool invalid = std::string_view(arguments[1]) == "invalid";
    return kinomtl::test::run("shader validation control", [invalid] {
        using namespace kinomtl::runtime;
        Gpu gpu;
        const Pipeline pipeline =
            gpu.library("shader_validation_control").pipeline("kinomtl_validation_read", {}, 1);
        const bool enabled = pipeline.shader_validation() == ShaderValidation::enabled;
        std::println("pipeline shader validation: {}", enabled ? "enabled" : "not enabled");
        std::fflush(stdout);
        if (invalid && !enabled) {
            KINOMTL_EXPECT(false, "the invalid control requires an instrumented pipeline");
            return;
        }
        Buffer input = gpu.new_buffer(16, Storage::shared, Residency::activations, "control input");
        Buffer output =
            gpu.new_buffer(16, Storage::shared, Residency::activations, "control output");
        constexpr std::uint32_t seed = 0x10203040;
        for (std::uint32_t index = 0; index < 4; ++index) {
            input.bytes().store<std::uint32_t>(index, seed + index);
        }
        output.bytes().store<std::uint32_t>(0, 0xffffffff);
        const std::uint32_t index = invalid ? 4 : 3;
        CommandBuffer commands = gpu.begin("shader validation read control");
        commands.bind(0, input.gpu_address());
        commands.bind(1, output.gpu_address());
        commands.bind_constant(2, index);
        commands.dispatch(pipeline, {1, 1, 1}, {1, 1, 1});
        gpu.wait(gpu.commit(commands));
        const std::uint32_t result = output.bytes().load<std::uint32_t>(0);
        std::println("read index: {}, result: {}", index, result);
        if (!invalid) {
            KINOMTL_EXPECT(result == seed + index, "the valid control must read the last element");
        }
    });
}
