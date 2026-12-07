// `kinomtl-dev transformer`: LTX's transformer on saved inputs, chosen blocks, the whole forward or
// the output heads.
#include <cstdio>
#include <string>
#include <vector>

#include "cli/usage.hpp"
#include "dev/commands.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/text/print.hpp"

namespace kinomtl::dev {

namespace {

constexpr std::string_view kArguments = "CHECKPOINT INPUT OUTPUT";
constexpr std::string_view kAbout =
    "Runs LTX's transformer, whose weights are in CHECKPOINT (LTX-2.3 or LTX-2.5), a native "
    "checkpoint or transformer file or a Diffusers transformer folder (a transformer/ folder "
    "holding diffusion_pytorch_model.safetensors.index.json and its shards, or "
    "diffusion_pytorch_model.safetensors), and reports "
    "times and memory. INPUT is a safetensors file holding a "
    "step: video_positions F32 [3, video tokens, 2] and audio_positions F32 [1, audio tokens, 2], "
    "each token's start and end on each axis; video_context and audio_context [C, width] with an "
    "optional context_mask [C] whose nonzero rows are valid; and video_sigma and audio_sigma, one "
    "F32 each. A step saved without audio holds none of the audio's tensors, these or those the "
    "options read, and runs the video alone, as a run without audio does, writing only the "
    "video's; a step with some of them but not all is refused. OUTPUT is a new safetensors file. "
    "It runs what --blocks, --forward and --heads ask "
    "for, one of them at least. The heads' outputs are F16; the hidden states it reads and writes "
    "are in the transformer's type.";

std::vector<cli::Option> options(TransformerRunRequest& r) {
    return {
        cli::value("--blocks", "LIST",
                   "block numbers and inclusive ranges, such as 0,23,46-47: each runs from its "
                   "input block_NN_video and, with audio, block_NN_audio (NN two digits), with "
                   "outputs under the same names",
                   [&r](std::string_view text) { r.blocks = read_blocks("--blocks", text); }),
        cli::flag("--forward",
                  "the whole forward from video_latent and, with audio, audio_latent [tokens, "
                  "latent channels], writing the hidden states after its last block, chain_video "
                  "and chain_audio, and its outputs forward_video and forward_audio",
                  r.forward),
        cli::count("--rounds", "N",
                   "with --forward, N more forwards, each timed from the inputs to the outputs, "
                   "the last writing the results",
                   r.rounds),
        cli::flag("--profile",
                  "with --forward, the GPU time of the last forward's dispatches by pipeline, "
                  "which slows it",
                  r.profile),
        cli::flag("--streamed-bind",
                  "bind the blocks through the first forward, as generate does, instead of "
                  "before it; takes no --blocks",
                  r.streamed_bind),
        cli::flag("--stream-transformer",
                  "bind every block in every forward, just ahead of its compute, into one "
                  "block's storage, as generate --stream-transformer does; takes no --blocks or "
                  "--streamed-bind",
                  r.stream_transformer),
        cli::flag("--chain-states",
                  "write the last forward's hidden states after each block, block_chain_NN_video "
                  "and, with audio, block_chain_NN_audio, waiting for each block",
                  r.chain_states),
        cli::flag("--heads",
                  "run the output heads alone on head_video and, with audio, head_audio "
                  "[tokens, width], with outputs under the same names",
                  r.heads),
        cli::value("--adapter", "PATH",
                   "an adapter fused into the weights as they bind, at strength 1, as generate "
                   "fuses a stage's; repeatable, in order; a step without audio fuses none of its "
                   "audio targets, as a run without audio does",
                   [&r](std::string_view text) { r.adapters.emplace_back(text); }),
        rank26_option(r.rank26_feed_forward, r.rank26_projections),
        hidden_states_option("the hidden states between sub-layers: f32 (the default), or f16",
                             r.hidden_states),
    };
}

std::string help() {
    TransformerRunRequest scratch;
    return cli::command_help("kinomtl-dev", "transformer", kArguments, kAbout, options(scratch));
}

int run(std::span<const std::string_view> arguments, Leftovers* leftovers) {
    TransformerRunRequest request = read_transformer(arguments);
    request.leftovers = leftovers;
    const TransformerRunReport report = run_transformer(request);
    kinomtl::text::print(
        stdout,
        "video_tokens: {:d}\naudio_tokens: {:d}\nvideo_context_rows: {:d}\naudio_context_rows: "
        "{:d}\n",
        static_cast<long long>(report.video_tokens), static_cast<long long>(report.audio_tokens),
        static_cast<long long>(report.video_context), static_cast<long long>(report.audio_context));
    kinomtl::text::print(stdout,
                         "bind_seconds: {:.3f}\nweight_bytes: {:d}\nactivation_bytes: {:d}\n",
                         report.bind_seconds, report.weight_bytes, report.activation_bytes);
    if (request.streamed_bind || request.stream_transformer) {
        kinomtl::text::print(stdout, "streamed_bind: read {:.3f} wait {:.3f} bind {:.3f}\n",
                             report.block_read_seconds, report.block_wait_seconds,
                             report.block_bind_seconds);
    }
    kinomtl::text::print(
        stdout, "rank26: {}\n",
        std::string(
            ltx2::Rank26Products{report.rank26_feed_forward, report.rank26_projections}.name())
            .c_str());
    kinomtl::text::print(stdout, "step_gpu_seconds: {:.4f}\n", report.step_seconds);
    for (std::size_t i = 0; i < report.block_seconds.size(); ++i) {
        kinomtl::text::print(stdout, "block_gpu_seconds: {:d} {:.4f}\n", request.blocks[i],
                             report.block_seconds[i]);
    }
    if (request.forward) {
        for (std::size_t i = 0; i < report.forward_wall_seconds.size(); ++i) {
            kinomtl::text::print(stdout, "forward_seconds: {:d} wall {:.4f} gpu {:.4f}\n", i,
                                 report.forward_wall_seconds[i], report.forward_gpu_seconds[i]);
        }
        for (std::size_t i = 0; i < report.forward_read_seconds.size(); ++i) {
            kinomtl::text::print(stdout,
                                 "forward_host_seconds: {:d} read {:.4f} wait {:.4f} "
                                 "bind {:.4f}\n",
                                 i, report.forward_read_seconds[i], report.forward_wait_seconds[i],
                                 report.forward_bind_host_seconds[i]);
        }
        double forward_blocks = 0.0;
        for (std::size_t i = 0; i < report.forward_block_seconds.size(); ++i) {
            kinomtl::text::print(stdout, "forward_block_gpu_seconds: {:d} {:.4f}\n", i,
                                 report.forward_block_seconds[i]);
            forward_blocks += report.forward_block_seconds[i];
        }
        kinomtl::text::print(stdout,
                             "forward_step_gpu_seconds: {:.4f}\nforward_blocks_gpu_seconds: "
                             "{:.3f}\nforward_bind_gpu_seconds: {:.4f}\noutput_gpu_seconds: "
                             "{:.4f}\n",
                             report.forward_step_seconds, forward_blocks,
                             report.forward_bind_seconds, report.output_seconds);
    }
    if (request.heads) {
        kinomtl::text::print(stdout, "heads_gpu_seconds: {:.4f}\n", report.head_seconds);
    }
    for (const TransformerProfileEntry& entry : report.profile) {
        kinomtl::text::print(stdout, "kernel: {}: {:d} dispatches, {:.4f} s\n",
                             entry.pipeline.c_str(), entry.dispatches, entry.gpu_seconds);
    }
    for (const TransformerBlockProfileEntry& entry : report.block_profile) {
        kinomtl::text::print(stdout, "block dispatch {:d}: {}: {:d} dispatches, {:.4f} s\n",
                             entry.position, entry.pipeline.c_str(), entry.dispatches,
                             entry.gpu_seconds);
    }
    kinomtl::text::print(stdout, "run_seconds: {:.3f}\npeak_footprint_bytes: {:d}\n",
                         report.run_seconds,
                         static_cast<unsigned long long>(report.peak_footprint));
    return 0;
}

}  // namespace

TransformerRunRequest read_transformer(std::span<const std::string_view> arguments) {
    TransformerRunRequest request;
    const std::vector<std::string_view> positionals =
        cli::parse("transformer", arguments, options(request));
    cli::expect_positionals("transformer", positionals, {"CHECKPOINT", "INPUT", "OUTPUT"});
    if (request.blocks.empty() && !request.forward && !request.heads) {
        throw cli::UsageError("transformer needs --blocks, --forward or --heads");
    }
    request.checkpoint = std::string(positionals[0]);
    request.input = std::string(positionals[1]);
    request.output = std::string(positionals[2]);
    return request;
}

extern const Command kTransformer{
    .name = "transformer",
    .summary = "LTX's transformer on saved inputs: chosen blocks, the forward or the output heads",
    .help = help,
    .run = run,
};

}  // namespace kinomtl::dev
