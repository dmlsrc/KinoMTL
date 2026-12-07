#include "kinomtl/catalog.hpp"

#include <algorithm>
#include <iterator>

namespace kinomtl {

namespace {

constexpr std::string_view kLtx2Generations[] = {"2.3", "2.5"};

constexpr ModelEntry kModels[] = {
    {"ltx2", "LTX-2", kLtx2Generations},
};

}  // namespace

std::span<const ModelEntry> models() noexcept { return kModels; }

const ModelEntry* find_model(std::string_view name) noexcept {
    const auto found = std::ranges::find(kModels, name, &ModelEntry::name);
    return found == std::end(kModels) ? nullptr : &*found;
}

}  // namespace kinomtl
