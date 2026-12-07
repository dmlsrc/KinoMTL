// `kinomtl-dev gemma`: LTX-2.5's Gemma 4 or LTX-2.3's Gemma 3, the whole forward or chosen layers.
#include <cstdio>
#include <string>
#include <vector>

#include "cli/usage.hpp"
#include "dev/commands.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/text/print.hpp"

namespace kinomtl::dev {

namespace {

constexpr std::string_view kArguments = "GEMMA OUTPUT";
constexpr std::string_view kAbout =
    "Runs LTX-2.5's Gemma 4, whose weights and tokenizer are in the file GEMMA, or with "
    "--model-generation 2.3 LTX-2.3's Gemma 3, whose shards and tokenizer.json are in the folder "
    "GEMMA, and reports times and memory. Without --layers it runs "
    "the whole forward over a prompt's ids, or the I32 tensor ids of --input, binding each layer "
    "as it goes, and writes ids and states [49, tokens, 3840] to OUTPUT, a new safetensors file: "
    "the scaled embedding, the outputs of layers 0 to 46 and the final norm. Each layer of "
    "--layers runs alone from the input's state_NN [tokens, 3840] (F32, F16 or BF16) into "
    "layer_NN, the last layer's output before the final norm.";

struct Arguments {
    config::PromptSource prompt;
    GemmaRunRequest request;
};

std::vector<cli::Option> options(Arguments& a) {
    GemmaRunRequest& r = a.request;
    std::vector<cli::Option> out = prompt_options(a.prompt);
    out.push_back(cli::path("--input", "INPUT",
                            "the ids, I32 ids; with --layers, each layer's input state_NN",
                            r.input));
    out.push_back(
        cli::value("--layers", "LIST",
                   "layer numbers and inclusive ranges, as transformer's --blocks, each "
                   "run alone",
                   [&r](std::string_view text) { r.layers = read_blocks("--layers", text); }));
    out.push_back(
        cli::choice("--model-generation",
                    "the generation whose Gemma it runs: 2.5 (the default), Gemma 4, or "
                    "2.3, Gemma 3",
                    {{"2.3", ltx2::ModelGeneration::ltx23}, {"2.5", ltx2::ModelGeneration::ltx25}},
                    r.generation));
    out.push_back(cli::count("--max-length", "N", "the most ids, the BOS among them (default 1024)",
                             r.max_length));
    out.push_back(hidden_states_option(
        "the hidden states' type: f32 (the default), or f16, Gemma 4's only: Gemma 3's residual "
        "stream leaves FP16's range",
        r.hidden_states));
    return out;
}

std::string help() {
    Arguments scratch;
    return cli::command_help("kinomtl-dev", "gemma", kArguments, kAbout, options(scratch));
}

int run(std::span<const std::string_view> arguments, Leftovers* leftovers) {
    GemmaRunRequest request = read_gemma(arguments);
    request.leftovers = leftovers;
    const GemmaRunReport report = run_gemma(request);
    kinomtl::text::print(stdout, "tokens: {:d}\n", static_cast<long long>(report.tokens));
    if (request.layers.empty()) {
        const auto& f = report.forward;
        kinomtl::text::print(stdout,
                             "forward_seconds: {:.3f}\nread_seconds: {:.3f}\nwait_seconds: "
                             "{:.3f}\nbind_seconds: {:.3f}\nstaged_bytes: {:d}\n",
                             f.seconds, f.read_seconds, f.wait_seconds, f.bind_seconds,
                             f.staged_bytes);
    } else {
        kinomtl::text::print(stdout, "layers_seconds: {:.3f}\n", report.layers_seconds);
    }
    kinomtl::text::print(stdout, "peak_footprint_bytes: {:d}\n",
                         static_cast<unsigned long long>(report.peak_footprint));
    return 0;
}

}  // namespace

GemmaRunRequest read_gemma(std::span<const std::string_view> arguments) {
    Arguments a;
    const std::vector<std::string_view> positionals = cli::parse("gemma", arguments, options(a));
    cli::expect_positionals("gemma", positionals, {"GEMMA", "OUTPUT"});
    GemmaRunRequest& request = a.request;
    if (a.prompt.given()) {
        request.prompt = config::resolve_prompt(a.prompt);
    }
    if (!request.prompt && request.input.empty()) {
        throw cli::UsageError("gemma needs a prompt option or --input");
    }
    request.gemma = std::string(positionals[0]);
    request.output = std::string(positionals[1]);
    return request;
}

extern const Command kGemma{
    .name = "gemma",
    .summary = "LTX's Gemma, the whole forward or chosen layers",
    .help = help,
    .run = run,
};

}  // namespace kinomtl::dev
