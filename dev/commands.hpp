// kinomtl-dev's commands, each in a file of its own: its options declared once (cli/options.hpp),
// read into its request, run, and its report written as "key: value" lines on stdout. Here: the
// table the program dispatches on, what each command reads from its arguments, for the tests,
// and the options several commands share.
#pragma once

#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "cli/options.hpp"
#include "config/prompt_source.hpp"
#include "dev/audio_runs.hpp"
#include "dev/image_runs.hpp"
#include "dev/sampling_runs.hpp"
#include "dev/text_runs.hpp"
#include "dev/transformer_run.hpp"
#include "engine/models/ltx2/duration_head.hpp"
#include "engine/models/ltx2/video_decode.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/frame_rate.hpp"
#include "kinomtl/leftovers.hpp"
#include "kinomtl/text/json.hpp"

namespace kinomtl::dev {

// A command: its name, a line on what it does for kinomtl-dev --help, its help, written from its
// options, and its run, which reads its arguments, registers what it writes with `leftovers`,
// and returns the exit status.
struct Command {
    std::string_view name;
    std::string_view summary;
    std::string (*help)();
    int (*run)(std::span<const std::string_view> arguments, Leftovers* leftovers);
};

// The commands, in the order kinomtl-dev --help lists them.
std::span<const Command* const> commands();

// What each command reads from its arguments. Each throws cli::HelpRequest for --help and
// cli::UsageError for arguments it refuses, and leaves the request's leftovers host to its run.
ltx2::VideoDecodeRequest read_decode(std::span<const std::string_view> arguments);
TransformerRunRequest read_transformer(std::span<const std::string_view> arguments);
DenoiseRunRequest read_denoise(std::span<const std::string_view> arguments);
UpscaleRunRequest read_upscale(std::span<const std::string_view> arguments);
AdainRunRequest read_adain(std::span<const std::string_view> arguments);
// gauge's: the latents it reads.
std::vector<std::filesystem::path> read_gauge(std::span<const std::string_view> arguments);

// coherence's: the run log it reads, and whether it lists each block's gain.
struct CoherenceArguments {
    std::filesystem::path run_log;
    bool blocks = false;
};
CoherenceArguments read_coherence(std::span<const std::string_view> arguments);
// What coherence prints of a run log's `payload`: a line for each stage's step that took temporal
// coherence, numbered in its stage's schedule, with its chunk and attempt where the stage's steps
// name several, its tau and its gains' spread, and with `blocks` a line for each block's CFI and
// gain; or a line saying no step took it. A step that names no chunk or attempt, an older run
// log's, is in the first. Throws kinomtl::Error for a run log without a report, a step's record
// without its numbers, or steps that do not part evenly among the chunks and attempts they name.
std::string coherence_listing(const text::JsonValue& payload, bool blocks);
ImageEncodeRequest read_encode_image(std::span<const std::string_view> arguments);
VideoEncodeRequest read_encode_video(std::span<const std::string_view> arguments);
AudioEncodeRequest read_encode_audio(std::span<const std::string_view> arguments);
NoiseRunRequest read_noise(std::span<const std::string_view> arguments);
GemmaRunRequest read_gemma(std::span<const std::string_view> arguments);
TextRunRequest read_text(std::span<const std::string_view> arguments);

// tokenize's: the prompt whose ids it prints, or else the files it encodes.
struct TokenizeArguments {
    std::optional<std::string> prompt;
    TokenizeRunRequest request;
};
TokenizeArguments read_tokenize(std::span<const std::string_view> arguments);

// kernel's: the kernel's name and its files.
struct KernelArguments {
    std::string name;
    std::filesystem::path input;
    std::filesystem::path output;
};
KernelArguments read_kernel(std::span<const std::string_view> arguments);

// duration's: the head's file, and the station it predicts for or the oracle streams, one of
// them; the frame rate and the bounds the seconds become frames at.
struct DurationArguments {
    std::filesystem::path head;
    std::filesystem::path input;
    bool oracle = false;
    FrameRate rate;
    ltx2::DurationBounds bounds;
};
DurationArguments read_duration(std::span<const std::string_view> arguments);

// What several commands share. A prompt: --prompt TEXT, --prompt-file PATH or
// --prompt-unconditional, read into `source`.
std::vector<cli::Option> prompt_options(config::PromptSource& source);
// --rank26: the products that run through rank-26 block products where they pay.
cli::Option rank26_option(bool& feed_forward, bool& projections);
// --hidden-states f16|f32: the hidden states' type.
cli::Option hidden_states_option(std::string_view help, runtime::DType& target);
// Block or layer numbers and inclusive ranges, such as 0,23,46-47, read for `option`, in
// increasing order without repeats.
std::vector<int> read_blocks(std::string_view option, std::string_view text);

}  // namespace kinomtl::dev
