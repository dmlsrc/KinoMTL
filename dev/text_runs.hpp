// Validation runs of the text path, each from saved inputs: prompts' token ids; LTX-2.5's Gemma 4
// or LTX-2.3's Gemma 3, whole or a layer at a time; and the text conditioning after it, from a
// prompt, Gemma's states or the projections. The command line reaches them through
// `kinomtl-dev tokenize`, `kinomtl-dev gemma` and `kinomtl-dev text`.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "engine/runtime/tensor.hpp"
#include "kinomtl/leftovers.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/ltx2/report.hpp"

namespace kinomtl::dev {

struct TokenizeRunRequest {
    // A tokenizer source, as text/tokenizer.hpp resolves it: LTX-2.5's Gemma 4 file, a Gemma
    // folder or a tokenizer.json.
    std::filesystem::path source;
    // A safetensors file of prompts: every U8 tensor prompt_NAME holds one prompt's UTF-8 bytes.
    std::filesystem::path input;
    // A new safetensors file: ids_NAME, I32 [ids], for each prompt_NAME of the input.
    std::filesystem::path output;
    std::size_t max_length = 1024;
    // The output's leftovers host (kinomtl/leftovers.hpp); with none, nothing is registered.
    Leftovers* leftovers = nullptr;
};

struct TokenizeRunReport {
    std::size_t prompts = 0;
    double derive_seconds = 0.0;  // reading and parsing the tokenizer.json, and the derivation
    double encode_seconds = 0.0;  // encoding every prompt
};

// Throws kinomtl::Error for a missing or malformed source or input, an input without prompts, or
// an existing output; a failed run leaves no output.
TokenizeRunReport run_tokenize(const TokenizeRunRequest& request);

// The ids of one prompt, for the command line's --prompt.
std::vector<int> tokenize_prompt(const std::filesystem::path& source, const std::string& prompt,
                                 std::size_t max_length);

struct GemmaRunRequest {
    // LTX-2.5's Gemma 4 file, which also holds its tokenizer, or LTX-2.3's Gemma 3 folder, which
    // holds its tokenizer.json, as `generation` says.
    std::filesystem::path gemma;
    ltx2::ModelGeneration generation = ltx2::ModelGeneration::ltx25;
    // The prompt, resolved (config/prompt_source.hpp; an unconditional run's is empty), encoded
    // with the file's tokenizer; or, without one, the input's ids.
    std::optional<std::string> prompt;
    // A safetensors file: `ids`, I32 [tokens], for a forward without a prompt; and for each layer
    // of `layers`, its input `state_NN` [tokens, hidden] (NN two digits), F32, F16 or BF16.
    std::filesystem::path input;
    // Layers to run alone, each from the input's state_NN; none runs the whole forward.
    std::vector<int> layers;
    // A new safetensors file. A forward writes `ids` and `states` [49, tokens, hidden], the
    // embedding, the outputs of layers 0 to 46 and the final norm; layers write `layer_NN`
    // [tokens, hidden], layer NN's output (the last layer's before the final norm). Both in the
    // hidden states' type.
    std::filesystem::path output;
    runtime::DType hidden_states = runtime::DType::f32;
    std::size_t max_length = 1024;
    // The output's leftovers host (kinomtl/leftovers.hpp); with none, nothing is registered.
    Leftovers* leftovers = nullptr;
};

struct GemmaRunReport {
    std::int64_t tokens = 0;
    ltx2::GemmaReport forward;    // a forward's
    double layers_seconds = 0.0;  // the layers run alone, binds included
    std::uint64_t peak_footprint = 0;
};

// Throws kinomtl::Error for missing or misshapen inputs, an existing output, a state that is not
// finite, or a GPU error; a failed run leaves no output.
GemmaRunReport run_gemma(const GemmaRunRequest& request);

struct TextRunRequest {
    // LTX-2.5's Gemma 4 file, which holds the tokenizer, Gemma and the feature projection, or
    // LTX-2.3's Gemma 3 folder, which holds the tokenizer.json and Gemma, as the transformer's
    // generation needs.
    std::filesystem::path gemma;
    // LTX-2.5's transformer file or LTX-2.3's checkpoint, which hold the connectors and their
    // settings; LTX-2.3's also holds the feature projection.
    std::filesystem::path transformer;
    // The prompt, resolved (config/prompt_source.hpp; an unconditional run's is empty), through
    // the whole path; or, without one, the input.
    std::optional<std::string> prompt;
    // A safetensors file: Gemma's `states` [49, tokens, 3840], through the projection and the
    // connectors; or `video_projection` [tokens, video width] and `audio_projection` [tokens,
    // audio width], through the connectors alone. F32, F16 or BF16, with a leading axis of 1 or
    // without.
    std::filesystem::path input;
    // A new safetensors file in the text station layout (stations.hpp, write_text_station),
    // recording the transformer's generation and `gemma` as its text encoder; from states, with
    // the projections beside it, `video_projection` and `audio_projection`, F32 [tokens, width].
    std::filesystem::path output;
    std::size_t max_length = 1024;
    // The residual streams of the models the run runs, Gemma's and the connectors'.
    runtime::DType hidden_states = runtime::DType::f32;
    // The output's leftovers host (kinomtl/leftovers.hpp); with none, nothing is registered.
    Leftovers* leftovers = nullptr;
};

struct TextRunReport {
    std::int64_t tokens = 0;
    std::optional<ltx2::PromptReport> prompt;  // a prompt's run
    ltx2::TextEncoderReport encoder;           // an input's run: its bind, and its projection and
                                               // connectors together
    std::uint64_t peak_footprint = 0;
};

// Throws kinomtl::Error for missing or misshapen inputs, an existing output, a value that is not
// finite, or a GPU error; a failed run leaves no output.
TextRunReport run_text(const TextRunRequest& request);

}  // namespace kinomtl::dev
