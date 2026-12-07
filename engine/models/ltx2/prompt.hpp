// A prompt's text context: the prompt tokenized with the Gemma's tokenizer (text/tokenizer.hpp);
// the Gemma's forward over the ids, its layers streamed from its files (models/ltx2/gemma.hpp); its
// states copied out and Gemma released; then the feature projection and the connectors
// (models/ltx2/text_encoder.hpp), released in turn. LTX-2.5's Gemma 4 file holds its tokenizer and
// feature projection; LTX-2.3's Gemma 3 folder holds its tokenizer.json, and the feature projection
// is in LTX-2.3's checkpoint.
//
// KinoMTL runs Gemma over the prompt's tokens alone. With RoPE relative, their states are the same
// function of the prompt as the real tokens' states of a forward over the prompt left-padded to
// 1,024 tokens, the padding masked.
//
// A run's prompt comes from three options, which configuration resolves (config/prompt_source.hpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/models/ltx2/text_encoder.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "engine/text/bpe.hpp"
#include "kinomtl/ltx2/prompt_weights.hpp"
#include "kinomtl/ltx2/report.hpp"

namespace kinomtl::ltx2 {

// Each context row's weight in each stream's text attention, [context rows] each.
struct RowWeights {
    std::vector<float> video;
    std::vector<float> audio;
};

struct EncodedPrompt {
    ltx2::TextContext context;
    // Its rows' weights, for a prompt with weighted phrases read; both empty otherwise.
    RowWeights weights;
    PromptReport report;
};

// The most ids encode_prompt takes by default, the BOS among them.
inline constexpr std::size_t kPromptTokens = 1024;

// The weights of `rows` context rows of `prompt`'s plain text, whose tokens are `tokens`, token
// i's row i, in each stream: each row the sum of the weights of that stream's phrases whose bytes
// its token's bytes overlap, so that a phrase takes every token it touches; every other row 0.
// Each phrase's rows go to `reports`, in order. Throws kinomtl::Error for more tokens than rows,
// or a row whose sum exceeds kMaxPromptWeight in magnitude.
RowWeights row_weights(std::span<const text::Token> tokens, const WeightedPrompt& prompt,
                       std::int64_t rows, std::vector<PromptWeightReport>& reports);

// Jobs that build every pipeline encode_prompt makes and runs with `kernels` for the generation of
// `connectors` with the Gemma `gemma`, Gemma's first, for a runtime::PipelineBatch a caller starts
// before encode_prompt to have them compiled sooner. Throws kinomtl::Error as encode_prompt does
// for the files.
std::vector<std::function<void()>> prompt_pipeline_builds(
    runtime::Gpu& gpu, const kernels::ProductKernels& kernels, const std::filesystem::path& gemma,
    const runtime::SafetensorsFile& connectors, runtime::DType hidden_states = runtime::DType::f32);

// The context of `prompt`, at most `max_length` tokens, for the generation of `connectors`, a
// native transformer file or checkpoint that holds the text connectors and their settings (the
// transformer's own, or another file of its generation's): from LTX-2.5's Gemma 4 file `gemma`,
// which holds the tokenizer, Gemma and the feature projection; or from LTX-2.3's Gemma 3 folder
// `gemma`, which holds tokenizer.json and Gemma's shards, with the feature projection of the
// LTX-2.3 checkpoint `connectors`. Gemma's and the connectors' residual streams are in
// `hidden_states`, F32 or FP16. Throws kinomtl::Error for a prompt without tokens, a Gemma that
// is not the generation's, a Gemma whose width is not the transformer's caption_channels,
// missing or misshapen weights, a value that is not finite, or a GPU error. It starts
// prompt_pipeline_builds before tokenizing, unless `pipelines_started` says its caller started
// them on `kernels`. With `weights`, the prompt's weights are read first (read_prompt_weights):
// its plain text is encoded, and each row's weight returned beside the context when it weights a
// phrase.
EncodedPrompt encode_prompt(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                            const std::filesystem::path& gemma,
                            const runtime::SafetensorsFile& connectors, const std::string& prompt,
                            std::size_t max_length = kPromptTokens,
                            runtime::DType hidden_states = runtime::DType::f32,
                            bool pipelines_started = false, bool weights = false);

}  // namespace kinomtl::ltx2
