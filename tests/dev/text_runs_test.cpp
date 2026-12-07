// `kinomtl-dev text` (text_runs.hpp, run_text) on a small text model of each generation
// (prompt_fixture.hpp), LTX-2.5's Gemma 4 file and LTX-2.3's Gemma 3 folder with its checkpoint:
// from a prompt, the station of the prompt's encoding (prompt.hpp), the prompt in its metadata,
// the empty one of an unconditional run included, each station recording the transformer's
// generation and the Gemma as its text encoder; from Gemma's states, BF16 with a leading axis
// of 1, the projections and the station of the encoder run on the same values, its projection
// LTX-2.5's Gemma 4 file's or LTX-2.3's checkpoint's; from the projections, F16 without one, the
// station of the connectors run on them. A run with neither a prompt nor an input, an input with
// neither states nor projections, and an existing output are refused.
#include "dev/text_runs.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/models/ltx2/gemma.hpp"
#include "engine/models/ltx2/model_files.hpp"
#include "engine/models/ltx2/prompt.hpp"
#include "engine/models/ltx2/text_encoder.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/engine/models/ltx2/prompt_fixture.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace {

using namespace kinomtl;
using runtime::DType;

std::span<const std::byte> bytes_of(const runtime::Buffer& buffer, std::size_t size) {
    return buffer.bytes().subspan(0, size).read();
}

// Whether `file` holds `name` with exactly these bytes.
bool holds(const runtime::SafetensorsFile& file, const char* name,
           std::span<const std::byte> bytes) {
    const runtime::TensorInfo* info = file.find(name);
    return info != nullptr && std::ranges::equal(file.bytes(*info), bytes);
}

bool holds_context(const runtime::SafetensorsFile& file, const ltx2::TextContext& c) {
    return holds(file, "video_encoding", bytes_of(c.video, c.video.size())) &&
           holds(file, "audio_encoding", bytes_of(c.audio, c.audio.size()));
}

using test::expect_refused;

// One generation's runs: from prompts, from Gemma's states and from the projections, each
// output named after `name`.
void check_runs(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                const std::filesystem::path& directory, const test::TextModel& model,
                const std::string& name) {
    const runtime::SafetensorsFile transformer(model.transformer);
    const bool ltx23 = ltx2::transformer_generation(transformer) == ltx2::ModelGeneration::ltx23;
    // Whether a station records the transformer's generation and the Gemma as its text encoder.
    const auto recorded = [&](const runtime::SafetensorsFile& station) {
        const auto& metadata = station.metadata();
        const auto generation = metadata.find("generation");
        const auto encoder = metadata.find("text_encoder");
        return generation != metadata.end() &&
               generation->second == (ltx23 ? "LTX-2.3" : "LTX-2.5") && encoder != metadata.end() &&
               encoder->second == model.gemma.string();
    };
    const auto request = [&](const std::string& output) {
        dev::TextRunRequest r;
        r.gemma = model.gemma;
        r.transformer = model.transformer;
        r.output = directory / (name + "_" + output);
        return r;
    };

    // From prompts, the unconditional run's included.
    for (const std::string prompt : {"a  b", ""}) {
        dev::TextRunRequest r =
            request(prompt.empty() ? "empty.safetensors" : "prompt.safetensors");
        r.prompt = prompt;
        const dev::TextRunReport report = run_text(r);
        const ltx2::EncodedPrompt expected =
            ltx2::encode_prompt(gpu, kernels, model.gemma, transformer, prompt);
        const runtime::SafetensorsFile out(r.output);
        KINOMTL_EXPECT(report.tokens == expected.report.tokens && report.prompt.has_value() &&
                           holds_context(out, expected.context) &&
                           out.metadata().at("prompt") == prompt && recorded(out),
                       name + ": the station of the prompt \"" + prompt +
                           "\"'s encoding, with its generation and text encoder");
    }

    // From Gemma's states for the prompt, BF16 [1, 8, tokens, 128].
    const std::vector<int> ids = {2, 263, 278, 264};
    const auto tokens = static_cast<std::int64_t>(ids.size());
    const ltx2::GemmaFiles gemma_files(model.gemma);
    const ltx2::GemmaConfig gemma_config =
        ltx23 ? ltx2::GemmaConfig::ltx23(gemma_files) : ltx2::GemmaConfig::ltx25(gemma_files);
    ltx2::Gemma gemma_model(gpu, kernels, gemma_files, gemma_config, tokens);
    gemma_model.forward(ids);
    const std::vector<float> f32 = runtime::read_floats(gemma_model.states(tokens));
    std::vector<std::uint16_t> bf16(f32.size());
    runtime::Buffer rounded = gpu.new_buffer(f32.size() * 4, runtime::Storage::shared,
                                             runtime::Residency::activations, "states");
    for (std::size_t i = 0; i < f32.size(); ++i) {
        bf16[i] = test::to_bf16(f32[i]);
        rounded.bytes().store<float>(i, static_cast<float>(test::from_bf16(bf16[i])));
    }
    const std::int64_t states = gemma_config.states(), hidden = gemma_config.hidden;
    const std::filesystem::path states_input = directory / (name + "_states_input.safetensors");
    const runtime::TensorData states_tensor[] = {
        {"states", DType::bf16, {1, states, tokens, hidden}, test::as_bytes(bf16)}};
    runtime::write_safetensors(states_input, nullptr, states_tensor);
    dev::TextRunRequest from_states = request("from_states.safetensors");
    from_states.input = states_input;
    run_text(from_states);

    // LTX-2.5's feature projection is in its Gemma 4 file, LTX-2.3's in its checkpoint.
    ltx2::TextEncoderConfig config = ltx2::TextEncoderConfig::ltx(transformer);
    config.gemma_states = static_cast<int>(states);
    ltx2::TextEncoder encoder(gpu, kernels, ltx23 ? transformer : gemma_files.shards().front(),
                              transformer, config, tokens);
    const auto shared = [&](std::int64_t width) {
        return gpu.new_buffer(static_cast<std::size_t>(tokens * width) * 4,
                              runtime::Storage::shared, runtime::Residency::activations,
                              "projection");
    };
    const runtime::Buffer video = shared(config.video.dim), audio = shared(config.audio.dim);
    const runtime::TensorView video_view =
        runtime::view(video, DType::f32, {tokens, config.video.dim});
    const runtime::TensorView audio_view =
        runtime::view(audio, DType::f32, {tokens, config.audio.dim});
    encoder.project(runtime::view(rounded, DType::f32, {states, tokens, hidden}), video_view,
                    audio_view);
    const ltx2::TextContext from_projection = encoder.connect(video_view, audio_view);
    const runtime::SafetensorsFile states_out(from_states.output);
    KINOMTL_EXPECT(holds(states_out, "video_projection", bytes_of(video, video.size())) &&
                       holds(states_out, "audio_projection", bytes_of(audio, audio.size())) &&
                       holds_context(states_out, from_projection) &&
                       states_out.metadata().count("prompt") == 0 && recorded(states_out),
                   name + ": from states, the projections and the station of the encoder's run");

    // From the projections, F16 [tokens, width].
    const auto half = [](const runtime::Buffer& buffer, std::size_t count) {
        std::vector<_Float16> values(count);
        for (std::size_t i = 0; i < count; ++i) {
            values[i] = static_cast<_Float16>(buffer.bytes().load<float>(i));
        }
        return values;
    };
    const std::vector<_Float16> video16 = half(video, video.size() / 4);
    const std::vector<_Float16> audio16 = half(audio, audio.size() / 4);
    const std::filesystem::path projection_input = directory / (name + "_projections.safetensors");
    const runtime::TensorData projection_tensors[] = {
        {"video_projection", DType::f16, {tokens, config.video.dim}, test::as_bytes(video16)},
        {"audio_projection", DType::f16, {tokens, config.audio.dim}, test::as_bytes(audio16)}};
    runtime::write_safetensors(projection_input, nullptr, projection_tensors);
    dev::TextRunRequest from_projections = request("from_projections.safetensors");
    from_projections.input = projection_input;
    run_text(from_projections);
    const runtime::Buffer video16_buffer = test::upload(gpu, video16, "video projection");
    const runtime::Buffer audio16_buffer = test::upload(gpu, audio16, "audio projection");
    const ltx2::TextContext connected =
        encoder.connect(runtime::view(video16_buffer, DType::f16, {tokens, config.video.dim}),
                        runtime::view(audio16_buffer, DType::f16, {tokens, config.audio.dim}));
    const runtime::SafetensorsFile projections_out(from_projections.output);
    KINOMTL_EXPECT(holds_context(projections_out, connected) && recorded(projections_out),
                   name + ": from projections, the station of the connectors' run");
}

}  // namespace

int main() {
    return test::run("text_runs", [] {
        test::TemporaryDirectory directory;
        const auto [model, model23] = test::write_text_models(directory.path);
        runtime::Gpu gpu;
        const kernels::ProductKernels kernels(gpu);
        check_runs(gpu, kernels, directory.path, model, "ltx25");
        check_runs(gpu, kernels, directory.path, model23, "ltx23");

        const auto request = [&](const char* output) {
            dev::TextRunRequest r;
            r.gemma = model.gemma;
            r.transformer = model.transformer;
            r.output = directory.path / output;
            return r;
        };
        expect_refused([&] { run_text(request("nothing.safetensors")); },
                       "a run with neither a prompt nor an input");
        dev::TextRunRequest neither = request("neither.safetensors");
        neither.input = model.transformer;
        expect_refused([&] { run_text(neither); }, "an input with neither states nor projections");
        dev::TextRunRequest again = request("ltx25_prompt.safetensors");
        again.prompt = "a  b";
        expect_refused([&] { run_text(again); }, "an existing output");
    });
}
