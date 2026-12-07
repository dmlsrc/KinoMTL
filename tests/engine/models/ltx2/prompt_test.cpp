// A prompt's encoding (prompt.hpp) through each generation's small Gemma, its tokenizer and the
// text encoder.
//
// A prompt's encoding gives the bits of its own steps run in turn, for LTX-2.5 and LTX-2.3: the
// Gemma's tokenizer, from LTX-2.5's Gemma 4 file and LTX-2.3's Gemma 3 folder; the Gemma's
// forward over the ids; and the text encoder over its states, its feature projection from the
// Gemma 4 file and the LTX-2.3 checkpoint. The ids are cut to the length, the unconditional run's
// empty prompt is the BOS alone, and a Gemma whose width is not the transformer's
// caption_channels and a Gemma of the other generation are refused.
#include "engine/models/ltx2/prompt.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/models/ltx2/gemma.hpp"
#include "engine/models/ltx2/model_files.hpp"
#include "engine/models/ltx2/text_encoder.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "engine/text/tokenizer.hpp"
#include "tests/engine/models/ltx2/prompt_fixture.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

using test::expect_refused;

// The prompt's encoding against its steps run in turn, which must give the same bits.
void check_encoding(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                    const std::filesystem::path& gemma, const runtime::SafetensorsFile& transformer,
                    const std::string& prompt, std::size_t max_length, std::size_t tokens,
                    const std::string& what) {
    const ltx2::EncodedPrompt encoded =
        ltx2::encode_prompt(gpu, kernels, gemma, transformer, prompt, max_length);
    const text::GemmaTokenizer tokenizer(text::derive_tokenizer(text::load_tokenizer_json(gemma)));
    const std::vector<int> ids = tokenizer.encode(prompt, max_length);
    KINOMTL_EXPECT(
        ids.size() == tokens && encoded.report.tokens == static_cast<std::int64_t>(tokens),
        what + ": " + std::to_string(tokens) + " tokens, not " +
            std::to_string(encoded.report.tokens));
    const auto count = static_cast<std::int64_t>(ids.size());
    const bool ltx23 = ltx2::transformer_generation(transformer) == ltx2::ModelGeneration::ltx23;
    const ltx2::GemmaFiles gemma_files(gemma);
    const ltx2::GemmaConfig gemma_config =
        ltx23 ? ltx2::GemmaConfig::ltx23(gemma_files) : ltx2::GemmaConfig::ltx25(gemma_files);
    KINOMTL_EXPECT(encoded.report.gemma_name == gemma_config.name,
                   what + ": the report names " + gemma_config.name);
    ltx2::Gemma model(gpu, kernels, gemma_files, gemma_config, count);
    model.forward(ids);
    ltx2::TextEncoderConfig config = ltx2::TextEncoderConfig::ltx(transformer);
    config.gemma_states = gemma_config.states();
    ltx2::TextEncoder encoder(gpu, kernels, ltx23 ? transformer : gemma_files.shards().front(),
                              transformer, config, count);
    const ltx2::TextContext expected = encoder.encode(model.states(count));
    const ltx2::TextContext& context = encoded.context;
    KINOMTL_EXPECT(
        context.rows == expected.rows && context.video.size() == expected.video.size() &&
            std::ranges::equal(context.video.bytes().read().first(expected.video.size()),
                               expected.video.bytes().read().first(expected.video.size())) &&
            std::ranges::equal(context.audio.bytes().read().first(expected.audio.size()),
                               expected.audio.bytes().read().first(expected.audio.size())),
        what + ": the encoding gives the bits of its steps");
}

}  // namespace

int main() {
    return test::run("prompt", [] {
        test::TemporaryDirectory directory;
        // A small text model of each generation, and LTX-2.5 connectors for states of another
        // width.
        const auto [model, model23] = test::write_text_models(directory.path);
        const std::filesystem::path other_path = directory.path / "other.safetensors";
        const test::ConnectorSettings other = test::connector_settings(model.shape.hidden / 2);
        test::write_connectors(
            other_path, &other, 2028, test::kAudioConnector.blocks,
            {{"model.diffusion_model.keyframes_abs_pos_embedding", runtime::DType::bf16, {2, 4}}});

        runtime::Gpu gpu;
        const kernels::ProductKernels kernels(gpu);
        const runtime::SafetensorsFile transformer(model.transformer);
        const runtime::SafetensorsFile checkpoint23(model23.transformer);
        // "a  b" is 4 ids, as in the tokenizer test: the BOS, a, the space run and b.
        check_encoding(gpu, kernels, model.gemma, transformer, "a  b", 1024, 4, "a prompt");
        check_encoding(gpu, kernels, model.gemma, transformer, "a  b", 2, 2, "a prompt cut to 2");
        check_encoding(gpu, kernels, model.gemma, transformer, "", 1024, 1,
                       "the empty prompt, the BOS alone");
        check_encoding(gpu, kernels, model23.gemma, checkpoint23, "a  b", 1024, 4,
                       "an LTX-2.3 prompt");
        check_encoding(gpu, kernels, model23.gemma, checkpoint23, "", 1024, 1,
                       "LTX-2.3's empty prompt");
        const runtime::SafetensorsFile narrow(other_path);
        expect_refused([&] { ltx2::encode_prompt(gpu, kernels, model.gemma, narrow, "a"); },
                       "connectors for states of another width");
        expect_refused([&] { ltx2::encode_prompt(gpu, kernels, model.gemma, checkpoint23, "a"); },
                       "LTX-2.5's Gemma 4 with LTX-2.3's checkpoint");
        expect_refused([&] { ltx2::encode_prompt(gpu, kernels, model23.gemma, transformer, "a"); },
                       "LTX-2.3's Gemma 3 with LTX-2.5's transformer");
    });
}
