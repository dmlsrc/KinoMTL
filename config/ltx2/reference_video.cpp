#include "config/ltx2/reference_video.hpp"

#include <string>

#include "config/generate_config.hpp"
#include "config/ltx2/binding.hpp"
#include "config/user_paths.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/ltx2/options.hpp"

namespace kinomtl::config::ltx2 {

std::optional<kinomtl::ltx2::GenerateRequest::ReferenceVideo> reference_video_choice(
    const text::Value& values) {
    const text::Value* file = given(values, "reference_video"_option);
    if (file == nullptr) {
        return std::nullopt;
    }
    kinomtl::ltx2::GenerateRequest::ReferenceVideo reference{
        .path = absolute_path(expand_user(file->as_string()))};
    if (const text::Value* strength = given(values, "reference_video_strength"_option)) {
        reference.strength = strength->as_real();
    }
    if (const text::Value* fit = given(values, "reference_video_fit"_option)) {
        reference.fit = fit->as_string() == "pad" ? kinomtl::ltx2::ReferenceFit::pad
                                                  : kinomtl::ltx2::ReferenceFit::crop;
    }
    if (const text::Value* filter = given(values, "reference_video_filter"_option)) {
        reference.filter = filter->as_string() == "lanczos"
                               ? kinomtl::ltx2::ReferenceFilter::lanczos
                               : kinomtl::ltx2::ReferenceFilter::bilinear;
    }
    if (const text::Value* stage = given(values, "reference_video_stage"_option);
        stage != nullptr && stage->is(VKind::integer)) {
        reference.stage = static_cast<int>(stage->as_integer());
    }
    return reference;
}

void check_reference_video(const text::Value& values) {
    if (given(values, "reference_video"_option) == nullptr) {
        for (const std::string_view path : kReferenceVideoModifiers) {
            if (given(values, path) != nullptr) {
                throw ConfigError(std::string(path) + " needs reference_video");
            }
        }
        return;
    }
    if (given(values, "hdr"_option) != nullptr ||
        given(values, "hdr_reference"_option) != nullptr) {
        throw ConfigError(
            "reference_video guides SDR generation. Use hdr_reference for SDR-to-HDR conversion");
    }
    if (given(values, "frozen_video"_option) != nullptr) {
        throw ConfigError(
            "reference_video guides generated video, and frozen_video holds the "
            "video fixed");
    }
    if (const text::Value* restart = given(values, "restart_from"_option);
        restart != nullptr && restart->as_string() == "audio") {
        throw ConfigError(
            "reference_video guides generated video, and an audio restart holds "
            "the video fixed");
    }
    if (const text::Value* stage = given(values, "reference_video_stage"_option);
        stage != nullptr && stage->is(VKind::integer) && stage->as_integer() == 2 &&
        resolved_stages(values) == 1) {
        throw ConfigError("reference_video_stage 2 requires a two-stage run");
    }
}

void reference_video_selection(text::Value& layer, const text::Value* below) {
    const text::Value* file = value_at(layer, "reference_video"_option);
    if (below == nullptr || file == nullptr || !file->is(VKind::null)) {
        return;
    }
    for (const std::string_view path : kReferenceVideoModifiers) {
        if (value_at(layer, path) == nullptr && given(*below, path) != nullptr) {
            set_at(layer, path, text::Value::make_null());
        }
    }
}

}  // namespace kinomtl::config::ltx2
