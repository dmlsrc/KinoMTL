// `kinomtl-dev kernel`: one kernel on inputs from a file.
#include <string>
#include <vector>

#include "dev/commands.hpp"
#include "dev/kernel_runs.hpp"

namespace kinomtl::dev {

namespace {

constexpr std::string_view kArguments = "NAME INPUT OUTPUT";

std::string help() {
    std::string about =
        "Runs one kernel: it reads the kernel's inputs from the "
        "safetensors file INPUT and writes its output, the tensor out, to OUTPUT, a new "
        "safetensors file. NAME is one of:";
    const std::span<const std::string_view> names = kernel_run_names();
    for (std::size_t i = 0; i < names.size(); ++i) {
        about += (i == 0 ? " " : i + 1 == names.size() ? " and " : ", ") + std::string(names[i]);
    }
    about += ".";
    return cli::command_help("kinomtl-dev", "kernel", kArguments, about, {});
}

int run(std::span<const std::string_view> arguments, Leftovers* leftovers) {
    const KernelArguments read = read_kernel(arguments);
    run_kernel(read.name, read.input, read.output, leftovers);
    return 0;
}

}  // namespace

KernelArguments read_kernel(std::span<const std::string_view> arguments) {
    const std::vector<std::string_view> positionals = cli::parse("kernel", arguments, {});
    cli::expect_positionals("kernel", positionals, {"NAME", "INPUT", "OUTPUT"});
    return {std::string(positionals[0]), std::string(positionals[1]), std::string(positionals[2])};
}

extern const Command kKernel{
    .name = "kernel",
    .summary = "one kernel on inputs from a file",
    .help = help,
    .run = run,
};

}  // namespace kinomtl::dev
