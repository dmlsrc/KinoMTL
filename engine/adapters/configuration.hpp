// Data-only PEFT configuration and the intrinsic scales of ordinary LoRA pairs.
#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "engine/adapters/lora.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::adapters {

struct LoraConfiguration {
    text::Value values;
    std::string source;
    bool scale_unknown = false;
    std::size_t training_only_tensors = 0;
    // One scale per inventory entry. Unconfigured ordinary adapters use direct strength.
    std::vector<double> intrinsic_scales;
};

// The selected path is preserved while following links so an adjacent PEFT configuration is
// found beside adapter_model.safetensors, including a snapshot link into a blob store.
// Configurations are limited to 1 MiB and must describe a static ordinary LoRA merge.
struct LoraSource {
    LoraFile file;
    LoraConfiguration configuration;
};

LoraSource load_lora_source(const std::filesystem::path& path, bool check_finite = true);

// A configuration's module-path patterns, rank_pattern's and alpha_pattern's, each matched as a
// full suffix, \A(?:.*\.)?(?:PATTERN)\z. A pattern of letters, digits, '_', '-' and '.' is
// compared directly with an ASCII module name, '.' matching any character but a line terminator;
// any other is compiled once and matched with bounded work. Complex repeated groups and
// backreferences require literal per-target configuration keys. All the matching for one file
// shares `budget`: a direct comparison costs 1 and a compiled match 100, so the default is about
// a second's work; a file past it is refused.
class ModulePatterns {
   public:
    static constexpr std::size_t kDefaultBudget = 50'000'000;

    explicit ModulePatterns(std::size_t budget = kDefaultBudget);
    ~ModulePatterns();
    ModulePatterns(const ModulePatterns&) = delete;
    ModulePatterns& operator=(const ModulePatterns&) = delete;

    bool matches(std::string_view pattern, std::string_view module);

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// One pattern matched once, as ModulePatterns matches it.
bool module_pattern_matches(std::string_view pattern, std::string_view module);

}  // namespace kinomtl::adapters
