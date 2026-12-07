#include "config/ltx2/chunks.hpp"

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "config/generate_config.hpp"
#include "config/overrides.hpp"
#include "config/prompt_source.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::config::ltx2 {

namespace {

// The layout's options, any of which chunks a run.
constexpr std::string_view kLayout[] = {"chunk_frames"_option, "chunk_carry_frames"_option,
                                        "chunk_blend_frames"_option};

// Whether `values` give any of the layout's options.
bool gives_layout(const text::Value& values) {
    return std::ranges::any_of(
        kLayout, [&](std::string_view path) { return given(values, path) != nullptr; });
}

}  // namespace

bool chunks_run(const text::Value& values) {
    const text::Value* chunked = given(values, "chunked"_option);
    return (chunked != nullptr && chunked->as_bool()) || gives_layout(values);
}

void chunk_selection(text::Value& layer, const text::Value* below) {
    const text::Value* chunked = given(layer, "chunked"_option);
    if (chunked == nullptr || !chunked->is(VKind::boolean) || chunked->as_bool() ||
        gives_layout(layer)) {
        return;
    }
    for (const std::string_view path : kLayout) {
        if (value_at(layer, path) == nullptr &&
            (below == nullptr || given(*below, path) != nullptr)) {
            set_at(layer, path, text::Value::make_null());
        }
    }
}

void chunk_prompt_files_rule(const Admission& a, text::Value& layer) {
    const text::Value* files = given(layer, "chunk_prompt_files"_option);
    if (files == nullptr) {
        return;
    }
    if (!files->is(VKind::array)) {
        refuse_value(a, std::string("chunk_prompt_files"_option), "a list of paths", *files);
    }
    if (files->items().empty()) {
        erase_at(layer, "chunk_prompt_files"_option);
        return;
    }
    if (const text::Value* prompts = given(layer, "chunk_prompts"_option);
        prompts != nullptr && (!prompts->is(VKind::array) || !prompts->items().empty())) {
        fail(a, "chunk_prompts and chunk_prompt_files cannot both be set in the same layer");
    }
    std::vector<text::Value> prompts;
    const std::vector<text::Value>& items = files->items();
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (!items[i].is(VKind::string)) {
            refuse_value(a,
                         std::string("chunk_prompt_files"_option) + "[" + std::to_string(i) + "]",
                         "a path", items[i]);
        }
        try {
            prompts.push_back(text::Value::from_string(read_prompt_file(items[i].as_string())));
        } catch (const Error& refused) {
            fail(a, refused.what());
        }
    }
    erase_at(layer, "chunk_prompt_files"_option);
    set_at(layer, "chunk_prompts"_option, text::Value::make_array(std::move(prompts)));
}

std::optional<kinomtl::ltx2::GenerateRequest::Chunks> chunked_choice(const text::Value& values) {
    const text::Value* frames = given(values, "chunk_frames"_option);
    const text::Value* carry = given(values, "chunk_carry_frames"_option);
    const text::Value* blend = given(values, "chunk_blend_frames"_option);
    const text::Value* prompts = given(values, "chunk_prompts"_option);
    const bool any_prompt = prompts != nullptr && !prompts->items().empty();
    if (!chunks_run(values)) {
        if (any_prompt) {
            throw ConfigError(
                "chunk prompts are for a chunked run: give --chunked or a chunk layout option");
        }
        return std::nullopt;
    }
    kinomtl::ltx2::GenerateRequest::Chunks chunks;
    if (frames != nullptr) {
        chunks.frames = frames->as_integer();
    }
    if (carry != nullptr) {
        chunks.carry_frames = carry->as_integer();
    }
    chunks.blend_frames = blend != nullptr ? blend->as_integer() : chunks.carry_frames;
    if (const text::Value* decode = given(values, "chunk_decode"_option)) {
        chunks.decode = decode->as_string() == "whole" ? kinomtl::ltx2::ChunkDecode::whole
                                                       : kinomtl::ltx2::ChunkDecode::chunks;
    }
    chunks.exposure = chunk_exposure(values, nullptr);
    if (any_prompt) {
        for (const text::Value& prompt : prompts->items()) {
            chunks.prompts.push_back(resolve_prompt(PromptSource{.text = prompt.as_string()}));
        }
    }
    return chunks;
}

kinomtl::ltx2::ChunkExposure chunk_exposure(const text::Value& values, const RestartPlan* restart) {
    const text::Value* given_exposure = given(values, "chunk_exposure"_option);
    const std::string choice = given_exposure != nullptr ? given_exposure->as_string() : "auto";
    if (choice == "keep") {
        return kinomtl::ltx2::ChunkExposure::keep;
    }
    if (choice == "off") {
        return kinomtl::ltx2::ChunkExposure::off;
    }
    if (restart != nullptr && (restart->stage == "stage-2" || restart->stage == "decode")) {
        return restart->source_chunk_exposure == "keep" ? kinomtl::ltx2::ChunkExposure::keep
                                                        : kinomtl::ltx2::ChunkExposure::off;
    }
    return kinomtl::ltx2::ChunkExposure::keep;
}

}  // namespace kinomtl::config::ltx2
