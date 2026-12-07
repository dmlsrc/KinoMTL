// Small text models for the prompt and text run tests, one per LTX generation, each a Gemma
// (gemma_fixture.hpp) whose vocabulary covers the tokenizer's (tokenizer_fixture.hpp), a feature
// projection over its 8 states, and the connectors for its width (text_encoder_fixture.hpp).
// LTX-2.5's: a Gemma 4 file that also holds the tokenizer.json as the U8 tensor tokenizer_json
// and the projection, and a transformer file of the connectors with the keyframe embedding that
// marks LTX-2.5's. LTX-2.3's: a Gemma 3 folder of two shards, a layer split between them, beside
// its tokenizer.json, and a checkpoint of the connectors and the projection.
#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "tests/engine/models/ltx2/gemma_fixture.hpp"
#include "tests/engine/models/ltx2/text_encoder_fixture.hpp"
#include "tests/engine/text/tokenizer_fixture.hpp"
#include "tests/support/checkpoint_writer.hpp"

namespace kinomtl::test {

struct TextModel {
    GemmaShape shape;
    std::filesystem::path gemma;  // LTX-2.5's Gemma 4 file, LTX-2.3's Gemma 3 folder
    std::filesystem::path transformer;
};

inline TextModel write_text_model(const std::filesystem::path& directory,
                                  ltx2::ModelGeneration generation = ltx2::ModelGeneration::ltx25) {
    const bool ltx23 = generation == ltx2::ModelGeneration::ltx23;
    TextModel model;
    if (ltx23) {
        model.shape = gemma3_shape();
    }
    model.shape.vocab = static_cast<int>(tokenizer_vocabulary().size()) + 1;
    model.transformer = directory / (ltx23 ? "checkpoint.safetensors" : "transformer.safetensors");
    const std::vector<Entry> projection =
        projection_entries(model.shape.hidden, model.shape.layers + 1);
    const std::string json = tokenizer_json({});
    std::vector<Entry> extra;  // the transformer file's beyond the connectors
    if (ltx23) {
        model.gemma = directory / "gemma3";
        write_gemma3_folder(model.gemma, model.shape, 2027);
        std::ofstream(model.gemma / "tokenizer.json", std::ios::binary) << json;
        extra = projection;
    } else {
        model.gemma = directory / "gemma.safetensors";
        std::map<std::string, float> fill;
        std::vector<Entry> entries = gemma_entries(model.shape, fill);
        entries.insert(entries.end(), projection.begin(), projection.end());
        const runtime::TensorData tokenizer[] = {
            {"tokenizer_json",
             runtime::DType::u8,
             {static_cast<std::int64_t>(json.size())},
             std::as_bytes(std::span(json.data(), json.size()))}};
        write_checkpoint(model.gemma, std::move(entries), 2027, fill, {}, tokenizer);
        extra = {
            {"model.diffusion_model.keyframes_abs_pos_embedding", runtime::DType::bf16, {2, 4}}};
    }
    const ConnectorSettings settings = connector_settings(model.shape.hidden);
    write_connectors(model.transformer, &settings, 2028, kAudioConnector.blocks, extra);
    return model;
}

// Both generations' text models: LTX-2.5's in `directory`, LTX-2.3's in its ltx23 folder.
struct TextModels {
    TextModel ltx25;
    TextModel ltx23;
};

inline TextModels write_text_models(const std::filesystem::path& directory) {
    TextModel ltx25 = write_text_model(directory);
    const std::filesystem::path folder = directory / "ltx23";
    std::filesystem::create_directories(folder);
    return {std::move(ltx25), write_text_model(folder, ltx2::ModelGeneration::ltx23)};
}

}  // namespace kinomtl::test
