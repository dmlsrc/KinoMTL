// kinomtl-adapter-bench: its arguments, for the measurement dev/adapter_bench_run.hpp describes.
#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <iostream>
#include <span>
#include <string_view>

#include "dev/adapter_bench_run.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/program.hpp"
#include "kinomtl/text/numbers.hpp"

namespace {
using namespace kinomtl;
constexpr Require require("adapter benchmark: ");
}  // namespace

int main(int argc, char** raw_arguments) {
    try {
        require(argc >= 3 && argc <= 15,
                "usage: kinomtl-adapter-bench ADAPTER NEW_OUTPUT_DIRECTORY [--reuse] [--distinct] "
                "[--iterations N] [--warmup N] [--strength S] [--second-strength S] "
                "[--checkpoint PATH]");
        const std::span<char* const> arguments = kinomtl::program_arguments(argc, raw_arguments);
        bool reuse = false, distinct = false;
        int iterations = 4, warmup = 0;
        double strength = 0.5, second_strength = -0.125;
        std::filesystem::path checkpoint;
        for (std::size_t index = 3; index < arguments.size(); ++index) {
            const std::string_view option(arguments[index]);
            if (option == "--reuse")
                reuse = true;
            else if (option == "--distinct")
                distinct = true;
            else if (option == "--iterations" || option == "--warmup") {
                require(++index < arguments.size(), "missing iteration count");
                const auto count = text::integer_text(arguments[index]);
                require(count && *count >= (option == "--warmup" ? 0 : 1) && *count <= 100,
                        "iteration count is outside its bounded range");
                (option == "--warmup" ? warmup : iterations) = static_cast<int>(*count);
            } else if (option == "--strength" || option == "--second-strength") {
                require(++index < arguments.size(), "missing strength");
                const auto value = text::number_text(arguments[index]);
                require(value && std::isfinite(*value), "strength must be finite");
                (option == "--strength" ? strength : second_strength) = *value;
            } else if (option == "--checkpoint") {
                require(++index < arguments.size(), "missing checkpoint path");
                checkpoint = arguments[index];
            } else
                throw Error("adapter benchmark: unknown option");
        }
        dev::run_adapter_bench(arguments[1], arguments[2], reuse, distinct, iterations, warmup,
                               strength, second_strength, checkpoint);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
