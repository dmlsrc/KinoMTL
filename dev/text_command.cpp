// `kinomtl-dev text`: the text conditioning of a transformer's generation, into a text station.
#include <cstdio>
#include <string>
#include <vector>

#include "cli/usage.hpp"
#include "config/ltx2/report.hpp"
#include "dev/commands.hpp"
#include "kinomtl/text/print.hpp"
#include "kinomtl/text/write.hpp"

namespace kinomtl::dev {

namespace {

constexpr std::string_view kArguments = "GEMMA TRANSFORMER OUTPUT";
constexpr std::string_view kAbout =
    "Runs the text conditioning of TRANSFORMER's generation and "
    "reports times and memory: with a prompt option, the whole path, the tokenizer and Gemma of "
    "GEMMA (LTX-2.5's Gemma 4 file, LTX-2.3's Gemma 3 folder), the feature projection (in "
    "LTX-2.5's GEMMA, in LTX-2.3's checkpoint) and the connectors of TRANSFORMER; otherwise from "
    "--input's Gemma states, states [49, tokens, 3840], through the projection and the "
    "connectors, or from its projections, video_projection [tokens, 4096] and audio_projection "
    "[tokens, 2048], through the connectors alone, F32, F16 or BF16. OUTPUT, a new safetensors "
    "file in the text station layout, which generate --text-conditioning reads, gets "
    "video_encoding [1, 1024, 4096] and audio_encoding [1, 1024, 2048], F16, and attention_mask "
    "[1, 1024], I32, every row valid; from states, the projections beside them, F32. "
    "TRANSFORMER is a native file that holds the text connectors (an LTX-2.3 checkpoint, "
    "LTX-2.5's transformer file), not a Diffusers transformer folder, which holds none.";

struct Arguments {
    config::PromptSource prompt;
    TextRunRequest request;
};

std::vector<cli::Option> options(Arguments& a) {
    TextRunRequest& r = a.request;
    std::vector<cli::Option> out = prompt_options(a.prompt);
    out.push_back(cli::path("--input", "INPUT", "Gemma's states, or the projections, to start from",
                            r.input));
    out.push_back(cli::count("--max-length", "N", "the most ids, the BOS among them (default 1024)",
                             r.max_length));
    out.push_back(hidden_states_option(
        "the residual streams', Gemma's and the connectors': f32 (the default) or f16",
        r.hidden_states));
    return out;
}

std::string help() {
    Arguments scratch;
    return cli::command_help("kinomtl-dev", "text", kArguments, kAbout, options(scratch));
}

int run(std::span<const std::string_view> arguments, Leftovers* leftovers) {
    TextRunRequest request = read_text(arguments);
    request.leftovers = leftovers;
    const TextRunReport report = run_text(request);
    kinomtl::text::print(stdout, "tokens: {:d}\n", static_cast<long long>(report.tokens));
    if (report.prompt) {
        kinomtl::text::print(
            stdout, "{}\n",
            text::dump_json(config::ltx2::prompt_report(*report.prompt), text::JsonLayout::indented)
                .c_str());
    } else {
        kinomtl::text::print(
            stdout,
            "encoder_bind_seconds: {:.3f}\nencoder_seconds: {:.3f}\nencoder_weight_bytes: {:d}\n",
            report.encoder.bind_seconds, report.encoder.encode_seconds,
            report.encoder.weight_bytes);
    }
    kinomtl::text::print(stdout, "peak_footprint_bytes: {:d}\n",
                         static_cast<unsigned long long>(report.peak_footprint));
    return 0;
}

}  // namespace

TextRunRequest read_text(std::span<const std::string_view> arguments) {
    Arguments a;
    const std::vector<std::string_view> positionals = cli::parse("text", arguments, options(a));
    cli::expect_positionals("text", positionals, {"GEMMA", "TRANSFORMER", "OUTPUT"});
    TextRunRequest& request = a.request;
    if (a.prompt.given()) {
        request.prompt = config::resolve_prompt(a.prompt);
    }
    if (request.prompt.has_value() == !request.input.empty()) {
        throw cli::UsageError("text needs a prompt option or --input, one of them");
    }
    request.gemma = std::string(positionals[0]);
    request.transformer = std::string(positionals[1]);
    request.output = std::string(positionals[2]);
    return request;
}

extern const Command kText{
    .name = "text",
    .summary = "the text conditioning of a transformer's generation, into a text station",
    .help = help,
    .run = run,
};

}  // namespace kinomtl::dev
