// The model families KinoMTL runs: the name --model and a configuration's `model` give each, the
// name a person reads, and the generations --model-generation names.
#pragma once

#include <span>
#include <string_view>

namespace kinomtl {

struct ModelEntry {
    std::string_view name;
    std::string_view display_name;
    std::span<const std::string_view> generations;
};

// Every family, in the order a front end lists them.
std::span<const ModelEntry> models() noexcept;

// The family `name` names, or nullptr when KinoMTL runs none of that name.
const ModelEntry* find_model(std::string_view name) noexcept;

}  // namespace kinomtl
