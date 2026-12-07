// `kinomtl-dev tokenize`: prompts through the Gemma tokenizer.
#include <cstdio>
#include <string>
#include <vector>

#include "dev/commands.hpp"
#include "kinomtl/text/print.hpp"

namespace kinomtl::dev {

namespace {

constexpr std::string_view kArguments = "SOURCE [INPUT OUTPUT]";
constexpr std::string_view kAbout =
    "Encodes prompts with the Gemma tokenizer of SOURCE (LTX-2.5's Gemma 4 file, a Gemma folder "
    "or a tokenizer.json): a BOS first and at most --max-length "
    "ids. With a prompt option it prints that prompt's ids; otherwise every U8 tensor "
    "prompt_NAME of INPUT, a prompt's UTF-8 bytes, gets its ids as ids_NAME, I32, in OUTPUT, a "
    "new safetensors file.";

struct Arguments {
    config::PromptSource prompt;
    TokenizeRunRequest request;
};

std::vector<cli::Option> options(Arguments& a) {
    std::vector<cli::Option> out = prompt_options(a.prompt);
    out.push_back(cli::count("--max-length", "N", "the most ids, the BOS among them (default 1024)",
                             a.request.max_length));
    return out;
}

std::string help() {
    Arguments scratch;
    return cli::command_help("kinomtl-dev", "tokenize", kArguments, kAbout, options(scratch));
}

int run(std::span<const std::string_view> arguments, Leftovers* leftovers) {
    TokenizeArguments read = read_tokenize(arguments);
    if (read.prompt) {
        const std::vector<int> ids =
            tokenize_prompt(read.request.source, *read.prompt, read.request.max_length);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            kinomtl::text::print(stdout, "{}{:d}", i ? "," : "", ids[i]);
        }
        kinomtl::text::print(stdout, "\n");
        return 0;
    }
    read.request.leftovers = leftovers;
    const TokenizeRunReport report = run_tokenize(read.request);
    kinomtl::text::print(stdout, "prompts: {:d}\nderive_seconds: {:.3f}\nencode_seconds: {:.4f}\n",
                         report.prompts, report.derive_seconds, report.encode_seconds);
    return 0;
}

}  // namespace

TokenizeArguments read_tokenize(std::span<const std::string_view> arguments) {
    Arguments a;
    const std::vector<std::string_view> positionals = cli::parse("tokenize", arguments, options(a));
    TokenizeArguments out;
    out.request = a.request;
    if (a.prompt.given()) {
        cli::expect_positionals("tokenize", positionals, {"SOURCE"});
        out.prompt = config::resolve_prompt(a.prompt);
    } else {
        cli::expect_positionals("tokenize", positionals, {"SOURCE", "INPUT", "OUTPUT"});
        out.request.input = std::string(positionals[1]);
        out.request.output = std::string(positionals[2]);
    }
    out.request.source = std::string(positionals[0]);
    return out;
}

extern const Command kTokenize{
    .name = "tokenize",
    .summary = "prompts through the Gemma tokenizer",
    .help = help,
    .run = run,
};

}  // namespace kinomtl::dev
