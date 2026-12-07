#include "engine/models/ltx2/prompt.hpp"

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "engine/models/ltx2/gemma.hpp"
#include "engine/models/ltx2/model_files.hpp"
#include "engine/runtime/clock.hpp"
#include "engine/runtime/tensor.hpp"
#include "engine/text/tokenizer.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/numbers.hpp"

namespace kinomtl::ltx2 {

namespace {

using runtime::Clock;
using runtime::seconds_since;

constexpr Require require("prompt: ");

// The Gemma of a generation's prompts and the configurations of Gemma and the encoder.
struct PromptModels {
    ltx2::GemmaFiles files;
    ltx2::GemmaConfig gemma;
    ltx2::TextEncoderConfig encoder;
};

PromptModels prompt_models(const std::filesystem::path& gemma,
                           const runtime::SafetensorsFile& connectors) {
    const bool ltx23 = transformer_generation(connectors) == ModelGeneration::ltx23;
    std::error_code error;
    require(ltx23 ? std::filesystem::is_directory(gemma, error)
                  : std::filesystem::is_regular_file(gemma, error),
            ltx23 ? "LTX-2.3's prompts are encoded with its Gemma 3 folder, and " + gemma.string() +
                        " is not a folder"
                  : "LTX-2.5's prompts are encoded with its Gemma 4 file, and " + gemma.string() +
                        " is not a file");
    ltx2::GemmaFiles files(gemma);
    const ltx2::GemmaConfig gemma_config =
        ltx23 ? ltx2::GemmaConfig::ltx23(files) : ltx2::GemmaConfig::ltx25(files);
    ltx2::TextEncoderConfig config = ltx2::TextEncoderConfig::ltx(connectors);
    require(config.gemma_hidden == gemma_config.hidden,
            "the transformer's caption_channels, " + std::to_string(config.gemma_hidden) +
                ", are not Gemma's width, " + std::to_string(gemma_config.hidden));
    config.gemma_states = gemma_config.states();
    return {std::move(files), gemma_config, config};
}

std::vector<std::function<void()>> pipeline_builds(runtime::Gpu& gpu,
                                                   const kernels::ProductKernels& kernels,
                                                   const PromptModels& models,
                                                   runtime::DType hidden_states) {
    std::vector<std::function<void()>> builds =
        ltx2::Gemma::pipeline_builds(gpu, kernels, models.gemma, hidden_states);
    for (std::function<void()>& build :
         ltx2::TextEncoder::pipeline_builds(gpu, kernels, models.encoder, hidden_states)) {
        builds.push_back(std::move(build));
    }
    return builds;
}

}  // namespace

std::vector<std::function<void()>> prompt_pipeline_builds(
    runtime::Gpu& gpu, const kernels::ProductKernels& kernels, const std::filesystem::path& gemma,
    const runtime::SafetensorsFile& connectors, runtime::DType hidden_states) {
    return pipeline_builds(gpu, kernels, prompt_models(gemma, connectors), hidden_states);
}

EncodedPrompt encode_prompt(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                            const std::filesystem::path& gemma,
                            const runtime::SafetensorsFile& connectors, const std::string& prompt,
                            std::size_t max_length, runtime::DType hidden_states,
                            bool pipelines_started, bool weights) {
    const auto start = Clock::now();
    EncodedPrompt out;
    PromptReport& report = out.report;
    const bool ltx23 = transformer_generation(connectors) == ModelGeneration::ltx23;
    const PromptModels models = prompt_models(gemma, connectors);
    const ltx2::GemmaFiles& gemma_files = models.files;
    const ltx2::GemmaConfig& gemma_config = models.gemma;
    const ltx2::TextEncoderConfig& config = models.encoder;
    // Every pipeline the encoding runs, compiling while the tokenizer loads and Gemma reads; the
    // models' own lists then find them built or building.
    std::optional<runtime::PipelineBatch> builds;
    if (!pipelines_started) {
        builds.emplace(pipeline_builds(gpu, kernels, models, hidden_states));
    }
    const text::GemmaTokenizer tokenizer(text::derive_tokenizer(text::load_tokenizer_json(gemma)));
    const WeightedPrompt read = weights ? read_prompt_weights(prompt) : WeightedPrompt{prompt, {}};
    const std::vector<text::Token> tokens = tokenizer.encode_tokens(read.text, max_length);
    std::vector<int> ids;
    ids.reserve(tokens.size());
    for (const text::Token& token : tokens) {
        ids.push_back(token.id);
    }
    report.tokenize_seconds = seconds_since(start);
    report.tokens = static_cast<std::int64_t>(ids.size());
    require(!ids.empty(), "the prompt has no tokens");
    report.gemma_name = gemma_config.name;

    // The states leave Gemma with their buffer, so the rest of Gemma's memory is released before
    // the encoder binds, and nothing is copied.
    runtime::Buffer states;
    runtime::DType dtype = runtime::DType::f32;
    {
        ltx2::Gemma model(gpu, kernels, gemma_files, gemma_config, report.tokens,
                          {.hidden_states = hidden_states});
        report.gemma = model.forward(ids);
        dtype = model.hidden_dtype();
        states = model.release_states();
    }
    // LTX-2.5's feature projection is in its Gemma 4 file, LTX-2.3's in its checkpoint.
    const runtime::SafetensorsFile& projection = ltx23 ? connectors : gemma_files.shards().front();
    ltx2::TextEncoder encoder(gpu, kernels, projection, connectors, config, report.tokens,
                              {.stream = hidden_states});
    out.context = encoder.encode(
        runtime::view(states, dtype, {config.gemma_states, report.tokens, config.gemma_hidden}));
    report.encoder = encoder.report();
    if (!read.phrases.empty()) {
        out.weights = row_weights(tokens, read, out.context.rows, report.weights);
    }
    report.seconds = seconds_since(start);
    return out;
}

RowWeights row_weights(std::span<const text::Token> tokens, const WeightedPrompt& prompt,
                       std::int64_t rows, std::vector<PromptWeightReport>& reports) {
    require(static_cast<std::int64_t>(tokens.size()) <= rows,
            "the prompt's " + std::to_string(tokens.size()) + " tokens are more than its " +
                std::to_string(rows) + " context rows");
    std::vector<double> video(static_cast<std::size_t>(rows), 0.0);
    std::vector<double> audio(video.size(), 0.0);
    for (const WeightedPhrase& phrase : prompt.phrases) {
        PromptWeightReport& report = reports.emplace_back();
        report.phrase = prompt.text.substr(phrase.first, phrase.end - phrase.first);
        report.weight = phrase.weight;
        report.streams = phrase.streams;
        bool found = false;
        for (std::size_t row = 0; row < tokens.size(); ++row) {
            const text::Token& token = tokens[row];
            if (token.begin >= phrase.end || token.end <= phrase.first) {
                continue;
            }
            if (!found) {
                report.first_row = static_cast<std::int64_t>(row);
                found = true;
            }
            report.end_row = static_cast<std::int64_t>(row) + 1;
            if (phrase.streams != WeightedStreams::audio) {
                video[row] += phrase.weight;
            }
            if (phrase.streams != WeightedStreams::video) {
                audio[row] += phrase.weight;
            }
        }
    }
    const auto rounded = [](const std::vector<double>& sums, const char* stream) {
        std::vector<float> out(sums.size());
        for (std::size_t row = 0; row < sums.size(); ++row) {
            require(std::fabs(sums[row]) <= kMaxPromptWeight,
                    "row " + std::to_string(row) + "'s " + stream + " weights add up to " +
                        text::shortest(sums[row]) + ", beyond " + text::shortest(kMaxPromptWeight) +
                        " in magnitude");
            out[row] = static_cast<float>(sums[row]);
        }
        return out;
    };
    return {rounded(video, "video"), rounded(audio, "audio")};
}

}  // namespace kinomtl::ltx2
