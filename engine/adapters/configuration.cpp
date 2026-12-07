#include "engine/adapters/configuration.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <span>
#include <utility>

#include "kinomtl/error.hpp"
#include "kinomtl/text/json.hpp"
#include "kinomtl/whole_file.hpp"

namespace kinomtl::adapters {
namespace {

constexpr Require require("adapter configuration: ");
constexpr std::size_t kConfigLimit = 1024 * 1024;
using text::Value;
using Kind = Value::Kind;

Value parse_config(std::string_view bytes, bool component_prefix = false) {
    require(bytes.size() <= kConfigLimit, "configuration exceeds the 1 MiB limit");
    Value config = text::from_json(text::parse_json(std::as_bytes(std::span(bytes))));
    require(config.is(Kind::table), "configuration must be an object");
    // Embedded exports may give every member the same component prefix.
    if (component_prefix && !config.find("peft_type") && !config.members().empty()) {
        Value stripped;
        std::optional<std::string> prefix;
        bool same = true;
        for (const auto& [key, value] : config.members()) {
            const auto dot = key.find('.');
            same = same && dot != std::string::npos && (!prefix || *prefix == key.substr(0, dot));
            prefix = key.substr(0, dot);
            if (dot != std::string::npos) {
                stripped.set(key.substr(dot + 1), value);
            }
        }
        if (same) {
            config = std::move(stripped);
        }
    }
    const Value* family = config.find("peft_type");
    require(family && family->is(Kind::string), "configuration must declare peft_type");
    return config;
}

Value read_config(const std::filesystem::path& path) {
    const std::expected<std::string, std::error_code> bytes = read_whole_file(path, kConfigLimit);
    if (!bytes) {
        require(bytes.error() != std::errc::file_too_large,
                "configuration exceeds the 1 MiB limit");
        require(false, "cannot read " + path.string() + ": " + bytes.error().message());
    }
    return parse_config(*bytes);
}

bool flag(const Value& config, std::string_view name) {
    const Value* value = config.find(name);
    if (!value) {
        return false;
    }
    require(value->is(Kind::boolean), std::string(name) + " must be a boolean");
    return value->as_bool();
}

bool equivalent(const Value& a, const Value& b) {
    if (a.is(Kind::integer) && b.is(Kind::integer)) {
        return a.as_integer() == b.as_integer();
    }
    if ((a.is(Kind::integer) || a.is(Kind::real)) && (b.is(Kind::integer) || b.is(Kind::real))) {
        if (a.kind() == b.kind()) {
            return a.as_real() == b.as_real();
        }
        const double real = a.is(Kind::real) ? a.as_real() : b.as_real();
        const __int128 integer = a.is(Kind::integer) ? a.as_integer() : b.as_integer();
        return real >= -std::ldexp(1.0, 127) && real < std::ldexp(1.0, 127) &&
               std::trunc(real) == real && static_cast<__int128>(real) == integer;
    }
    if (a.kind() != b.kind()) {
        return false;
    }
    if (a.is(Kind::table)) {
        return a.members().size() == b.members().size() &&
               std::ranges::all_of(a.members(), [&](const auto& member) {
                   const Value* other = b.find(member.first);
                   return other && equivalent(member.second, *other);
               });
    }
    if (a.is(Kind::array)) {
        return a.items().size() == b.items().size() &&
               std::ranges::equal(a.items(), b.items(), equivalent);
    }
    return a == b;
}

double number(const Value& value, std::string_view name) {
    require((value.is(Kind::integer) || value.is(Kind::real)) && std::isfinite(value.as_real()),
            std::string(name) + " must be a finite number");
    return value.as_real();
}

const Value* pattern_value(const Value& config, std::string_view field, std::string_view target,
                           const Value* fallback, ModulePatterns& matcher) {
    if (target.starts_with("base_model.model.")) {
        target.remove_prefix(17);
    }
    const Value* patterns = config.find(field);
    if (!patterns) {
        return fallback;
    }
    require(patterns->is(Kind::table), std::string(field) + " must be an object");
    for (const auto& [pattern, value] : patterns->members()) {
        if (matcher.matches(pattern, target)) {
            return &value;
        }
    }
    return fallback;
}

void validate(const Value& config, const LoraFile& file) {
    require(config.find("peft_type")->as_string() == "LORA",
            "this loader supports ordinary LoRA weights only");
    for (const auto name : {"fan_in_fan_out", "use_dora", "use_qalora"}) {
        require(!flag(config, name), std::string(name) + " is not an ordinary linear LoRA merge");
    }
    // PEFT writes its optional block-diagonal configuration as null for ordinary LoRA.
    if (const Value* bdlora = config.find("use_bdlora")) {
        require(bdlora->is(Kind::null) || (bdlora->is(Kind::boolean) && !bdlora->as_bool()),
                "use_bdlora must be null or false for an ordinary linear LoRA merge");
    }
    for (const auto name : {"alora_invocation_tokens", "arrow_config", "kasa_config"}) {
        const Value* value = config.find(name);
        require(!value || value->is(Kind::null),
                std::string(name) + " requires more than a static ordinary LoRA merge");
    }
    if (const Value* initial = config.find("init_lora_weights")) {
        require(initial->is(Kind::boolean) ||
                    (initial->is(Kind::string) &&
                     (initial->as_string() == "gaussian" || initial->as_string() == "eva" ||
                      initial->as_string() == "orthogonal" || initial->as_string() == "mica")),
                "initialization changes the base or is unknown; export against the original base");
    }
    std::vector<std::string> modules;
    if (const Value* saved = config.find("modules_to_save"); saved && !saved->is(Kind::null)) {
        require(saved->is(Kind::array), "modules_to_save must be an array");
        for (const Value& item : saved->items()) {
            require(item.is(Kind::string) && !item.as_string().empty(),
                    "modules_to_save requires nonempty module names");
            modules.push_back(item.as_string());
        }
    }
    std::string bias = "none";
    if (const Value* value = config.find("bias")) {
        require(value->is(Kind::string), "bias must be a string");
        bias = value->as_string();
        require(bias == "none" || bias == "all" || bias.ends_with("_only"),
                "bias must be none, all or a tuner-only selection");
    }
    for (const std::string& key : file.unrecognized_tensors()) {
        if (key.contains(".original_module.")) {
            continue;
        }
        const bool saved = std::ranges::any_of(modules, [&](const std::string& module) {
            return ("." + key + ".").contains("." + module + ".");
        });
        require(!saved && !(bias != "none" && key.ends_with(".bias")),
                "saved parameter " + key + " is not an ordinary LoRA operation");
    }
}

LoraConfiguration configuration_for(const runtime::SafetensorsFile& file) {
    LoraConfiguration result;
    auto path = std::filesystem::absolute(file.path());
    std::set<std::filesystem::path> visited;
    for (int hop = 0;; ++hop) {
        path = path.lexically_normal();
        require(hop <= 32 && visited.insert(path).second, "adapter symlink chain is too long");
        if (path.filename() == "adapter_model.safetensors") {
            result.scale_unknown = true;
            const auto companion = path.parent_path() / "adapter_config.json";
            if (result.source.empty() && std::filesystem::is_regular_file(companion)) {
                result.values = read_config(companion);
                result.source = companion.string();
            }
        }
        if (!std::filesystem::is_symlink(path)) {
            break;
        }
        const auto link = std::filesystem::read_symlink(path);
        path = link.is_absolute() ? link : path.parent_path() / link;
    }
    const auto& metadata = file.metadata();
    if (const auto item = metadata.find("lora_adapter_metadata"); item != metadata.end()) {
        Value embedded = parse_config(item->second, true);
        require(result.source.empty() || equivalent(result.values, embedded),
                "embedded and companion configurations disagree");
        result.values = std::move(embedded);
        if (result.source.empty()) {
            result.source = "lora_adapter_metadata";
        }
    }
    for (const auto& tensor : file.tensors()) {
        result.scale_unknown = result.scale_unknown || tensor.name.starts_with("base_model.model.");
    }
    if (!result.source.empty()) {
        result.scale_unknown = false;
    }
    return result;
}

// Declared buffers describe training, not an inference operation. Unknown or undeclared suffixes
// still reach ordinary source admission and cannot silently alter a recognized target.
std::vector<std::string> training_tensors(const runtime::SafetensorsFile& file,
                                          const LoraConfiguration& configuration,
                                          bool check_finite) {
    std::vector<std::string> names;
    const auto declared = [&](std::string_view name) {
        const Value* value = configuration.values.find(name);
        return value && !value->is(Kind::null);
    };
    for (const auto& tensor : file.tensors()) {
        const std::string_view key = tensor.name;
        bool training = false;
        constexpr std::string_view velora = ".lora_velora_embed";
        if (declared("velora_config")) {
            if (const auto at = key.rfind(velora); at != std::string_view::npos) {
                const auto rest = key.substr(at + velora.size());
                training = rest.empty() || (rest.starts_with('.') && rest.size() > 1 &&
                                            !rest.substr(1).contains('.'));
            }
        }
        constexpr std::string_view monte = ".lora_monteclora_sampler.";
        if (declared("monteclora_config")) {
            if (const auto at = key.rfind(monte); at != std::string_view::npos) {
                auto rest = key.substr(at + monte.size());
                if (const auto dot = rest.find('.'); dot != std::string_view::npos && dot > 0) {
                    rest.remove_prefix(dot + 1);
                }
                training = training || rest == "std_prior" || rest == "expert_weights_prior" ||
                           rest == "gaussian_var_prior" || rest == "expert_weights";
            }
        }
        if (training) {
            if (check_finite) {
                const auto bytes = file.bytes(tensor);
                const auto count = bytes.size() / runtime::dtype_size(tensor.dtype);
                for (std::size_t i = 0; i < count; ++i) {
                    if (!std::isfinite(runtime::read_element(bytes, tensor.dtype, i))) {
                        require(false, tensor.name + " contains nonfinite training state");
                    }
                }
            }
            names.push_back(tensor.name);
        }
    }
    return names;
}

void resolve_scales(LoraConfiguration& result, const LoraFile& file) {
    if (!result.source.empty()) {
        validate(result.values, file);
    }
    const bool rank_stabilized = !result.source.empty() && flag(result.values, "use_rslora");
    ModulePatterns matcher;  // one file's patterns, each compiled once, its matching bounded
    for (const LoraEntry& entry : file.entries()) {
        double scale = 1.0;
        if (!result.source.empty()) {
            const Value* rank = pattern_value(result.values, "rank_pattern", entry.target,
                                              result.values.find("r"), matcher);
            require(!rank || number(*rank, "rank") == static_cast<double>(entry.rank),
                    entry.target + " factors disagree with configured rank");
            const Value default_alpha = Value::from_integer(8);
            const Value* alpha = result.values.find("lora_alpha");
            if (!alpha) {
                alpha = result.values.find("alpha");
            }
            alpha = pattern_value(result.values, "alpha_pattern", entry.target,
                                  alpha ? alpha : &default_alpha, matcher);
            const std::optional<double> resolved =
                entry.alpha ? entry.alpha
                            : (alpha->is(Kind::null) ? std::nullopt
                                                     : std::optional(number(*alpha, "alpha")));
            // A zero alpha retains unit scale, matching the ordinary shared reconstruction.
            if (resolved && *resolved != 0.0) {
                scale = *resolved / static_cast<double>(entry.rank);
                if (rank_stabilized) {
                    scale *= std::sqrt(static_cast<double>(entry.rank));
                }
            }
            require(std::isfinite(scale), entry.target + " intrinsic scale must be finite");
        }
        result.intrinsic_scales.push_back(scale);
    }
}

}  // namespace

LoraSource load_lora_source(const std::filesystem::path& path, bool check_finite) {
    runtime::SafetensorsFile raw(path);
    auto configuration = configuration_for(raw);
    const auto training = training_tensors(raw, configuration, check_finite);
    configuration.training_only_tensors = training.size();
    LoraFile file(std::move(raw), training);
    resolve_scales(configuration, file);
    return {std::move(file), std::move(configuration)};
}

}  // namespace kinomtl::adapters
