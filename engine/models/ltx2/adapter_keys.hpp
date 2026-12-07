// Community transformer target names normalized to logical modules and native checkpoint names.
#pragma once

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <string_view>

namespace kinomtl::ltx2 {

std::optional<std::string> adapter_logical_base(std::string_view source, bool include_audio = true);
std::string adapter_checkpoint_base(std::string_view logical);
std::set<std::string> adapter_key_categories(std::string_view logical);
// The transformer block a logical target sits in, or nothing for a target outside the blocks.
std::optional<std::int64_t> adapter_key_block(std::string_view logical);

}  // namespace kinomtl::ltx2
