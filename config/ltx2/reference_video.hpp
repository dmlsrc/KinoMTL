#pragma once

#include <optional>
#include <string_view>

#include "config/value_paths.hpp"
#include "kinomtl/ltx2/generate.hpp"

namespace kinomtl::config::ltx2 {

inline constexpr std::string_view kReferenceVideoModifiers[] = {
    "reference_video_strength"_option, "reference_video_fit"_option,
    "reference_video_filter"_option, "reference_video_stage"_option};

std::optional<kinomtl::ltx2::GenerateRequest::ReferenceVideo> reference_video_choice(
    const text::Value& values);

void check_reference_video(const text::Value& values);

// An explicit clear of the clip also clears any modifiers inherited from below.
void reference_video_selection(text::Value& layer, const text::Value* below);

}  // namespace kinomtl::config::ltx2
