// LTX's transformer run on its own from saved inputs: blocks, each fed its own input, and the whole
// forward from the latents. The command line reaches it through `kinomtl-dev transformer`.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "engine/runtime/tensor.hpp"
#include "kinomtl/leftovers.hpp"

namespace kinomtl::dev {

struct TransformerRunRequest {
    // An LTX-2.3 or LTX-2.5 checkpoint, or a Diffusers transformer folder of either
    // (ltx2::TransformerFiles).
    std::filesystem::path checkpoint;
    // A safetensors file holding the step. `video_positions` F32 [3, video tokens, 2] and
    // `audio_positions` F32 [1, audio tokens, 2]: each token's start and end on each axis, time in
    // seconds and space in pixels. `video_context` [C, video width] and `audio_context`
    // [C, audio width], F16, BF16 or F32, and optionally `context_mask` [C], whose nonzero rows
    // are the valid ones (all rows without it). `video_sigma` and `audio_sigma`, one F32 value
    // each. For each block NN run (two digits), `block_NN_video` [video tokens, video width] and
    // `block_NN_audio` [audio tokens, audio width]; for the forward, `video_latent` and
    // `audio_latent` [tokens, latent channels]; for the heads alone, the hidden states they take,
    // `head_video` and `head_audio` [tokens, width]. A step saved without audio holds none of the
    // audio's tensors, and its video runs alone on weights without the audio branch, as in a run
    // without audio; a step with some of them but not all is refused, naming one.
    std::filesystem::path input;
    // A new safetensors file, F16 but for the hidden states, which are in hidden_states' type:
    // `block_NN_video` and `block_NN_audio` after each block NN run; with chain_states, the hidden
    // states after each block NN of the forward, `block_chain_NN_video` and
    // `block_chain_NN_audio`; the forward's hidden states after its last block, `chain_video` and
    // `chain_audio`, and its outputs `forward_video` and `forward_audio` [tokens, latent
    // channels]; and the heads' outputs `head_video` and `head_audio`. A video-only run writes
    // only the video tensors.
    std::filesystem::path output;
    // The blocks to run, each from its own input, in increasing order; then the forward and the
    // heads alone, each if asked for.
    std::vector<int> blocks;
    bool forward = false;
    bool heads = false;
    // Forwards after the first, each timed from the inputs to the outputs; the last writes the
    // results.
    int rounds = 0;
    // Record the GPU time of each of the last forward's dispatches, which slows that forward.
    bool profile = false;
    // The video feed-forward and the video attention projections through rank-26 block
    // products where they pay (models/ltx2/transformer.hpp, TransformerOptions); dense products
    // without. Both on, as generate runs them.
    bool rank26_feed_forward = true;
    bool rank26_projections = true;
    // Bind the blocks through the first forward (models/ltx2/streamed_bind.hpp) instead of
    // before it: the forward, with no listed blocks.
    bool streamed_bind = false;
    // Bind every block in every forward, just ahead of its compute, into one block's storage
    // (the streamed transformer, BlockBind::every_forward): the forward, with no listed blocks.
    bool stream_transformer = false;
    // Write the last forward's hidden states after each of its blocks, for finding where two
    // forwards part. It waits for each block, which slows that forward.
    bool chain_states = false;
    // The hidden states' type, F32 or F16 (models/ltx2/transformer.hpp, TransformerOptions): the
    // blocks' and heads' inputs are read into it, and the blocks' outputs, the chain states and
    // the chain written in it.
    runtime::DType hidden_states = runtime::DType::f32;
    // Adapters fused into the weights as they bind, as generate fuses a stage's: each at strength
    // 1, in order. A step without audio binds no audio weights, and so fuses no adapter target
    // there, as a run without audio does.
    std::vector<std::filesystem::path> adapters;
    // The output's leftovers host (kinomtl/leftovers.hpp); with none, nothing is registered.
    Leftovers* leftovers = nullptr;
};

// The dispatches of one pipeline in a profiled forward.
struct TransformerProfileEntry {
    std::string pipeline;
    std::size_t dispatches = 0;
    double gpu_seconds = 0.0;
};

// The dispatches at one position of a block's command buffer, over every block of a profiled
// forward: a block encodes its work in one order, so a position is one role in each block.
struct TransformerBlockProfileEntry {
    std::size_t position = 0;
    std::string pipeline;
    std::size_t dispatches = 0;
    double gpu_seconds = 0.0;
};

struct TransformerRunReport {
    int blocks = 0;
    std::int64_t video_tokens = 0;
    std::int64_t audio_tokens = 0;
    std::int64_t video_context = 0;  // valid rows
    std::int64_t audio_context = 0;
    // Whether the video feed-forward, and some video attention projection, ran through rank-26
    // block products.
    bool rank26_feed_forward = false;
    bool rank26_projections = false;
    // Wall, until the forward could start: every block bound, or with the streamed bind the
    // global weights bound and block 0's tensors read.
    double bind_seconds = 0.0;
    std::size_t weight_bytes = 0;  // every block's included
    std::size_t activation_bytes = 0;
    // With the streamed bind or transformer, the CPU's time over every block bound: reading
    // tensors into the stages, waiting for the GPU to finish with a stage, and binding from it;
    // and the same for each forward, the first included.
    double block_read_seconds = 0.0;
    double block_wait_seconds = 0.0;
    double block_bind_seconds = 0.0;
    std::vector<double> forward_read_seconds;
    std::vector<double> forward_wait_seconds;
    std::vector<double> forward_bind_host_seconds;
    double step_seconds = 0.0;          // GPU: the step's AdaLN paths, for the listed blocks
    std::vector<double> block_seconds;  // GPU: each listed block, in order
    // Each forward, the first included: its wall time from the inputs to the outputs, and the
    // GPU time of its command buffers.
    std::vector<double> forward_wall_seconds;
    std::vector<double> forward_gpu_seconds;
    // GPU, the last forward's parts: its step and patchify, each block, the heads; and the
    // blocks' binds and adapter fusions, with a streamed bind or transformer.
    double forward_step_seconds = 0.0;
    std::vector<double> forward_block_seconds;
    double forward_bind_seconds = 0.0;
    double output_seconds = 0.0;
    double head_seconds = 0.0;  // GPU: the heads alone
    // With profile: the last forward's dispatches by pipeline, the most time first, and its
    // blocks' dispatches by position, in order.
    std::vector<TransformerProfileEntry> profile;
    std::vector<TransformerBlockProfileEntry> block_profile;
    double run_seconds = 0.0;  // wall, from the step to the output file
    std::uint64_t peak_footprint = 0;
};

// Throws kinomtl::Error for a missing or misshapen tensor, an existing output, a GPU error, or an
// output that is not finite, naming its first infinite or NaN value; a failed run leaves no output.
TransformerRunReport run_transformer(const TransformerRunRequest& request);

}  // namespace kinomtl::dev
