#include "engine/adapters/lora.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "kinomtl/error.hpp"

namespace kinomtl::adapters {

namespace {

constexpr Require require("adapter: ");
using runtime::DType;
using runtime::TensorInfo;

enum class Role { down, up, alpha, scalar, up_bias, difference, bias_difference };
struct Suffix {
    std::string_view text;
    Role role;
};
// The differences' spellings are ComfyUI's and LyCORIS's: .diff and .diff_b, and LyCORIS's norm
// module .w_norm and .b_norm, which mean the same.
constexpr Suffix kSuffixes[] = {{".lora_A.weight", Role::down},
                                {".lora_down.weight", Role::down},
                                {".lora_B.weight", Role::up},
                                {".lora_up.weight", Role::up},
                                {".lora_A", Role::down},
                                {".lora_down", Role::down},
                                {".lora_B", Role::up},
                                {".lora_up", Role::up},
                                {".alpha", Role::alpha},
                                {".scalar", Role::scalar},
                                {".lora_B.bias", Role::up_bias},
                                {".lora_up.bias", Role::up_bias},
                                {".diff", Role::difference},
                                {".w_norm", Role::difference},
                                {".diff_b", Role::bias_difference},
                                {".b_norm", Role::bias_difference}};

struct Factors {
    const TensorInfo* down = nullptr;
    const TensorInfo* up = nullptr;
    const TensorInfo* alpha = nullptr;
    const TensorInfo* scalar = nullptr;
    const TensorInfo* up_bias = nullptr;
    const TensorInfo* difference = nullptr;
    const TensorInfo* bias_difference = nullptr;
};

struct FactorKey {
    std::string target;
    Role role;
    std::string variant;
};

std::optional<FactorKey> factor_key(std::string_view key) {
    for (const Suffix& suffix : kSuffixes) {
        if (key.ends_with(suffix.text)) {
            return FactorKey{
                std::string(key.substr(0, key.size() - suffix.text.size())), suffix.role, {}};
        }
    }
    for (const auto& [name, role] :
         {std::pair{".lora_A.", Role::down}, std::pair{".lora_B.", Role::up}}) {
        const auto marker = key.rfind(name);
        if (marker == std::string_view::npos) {
            continue;
        }
        std::string_view variant = key.substr(marker + std::string_view(name).size());
        Role selected = role;
        if (variant.ends_with(".weight")) {
            variant.remove_suffix(7);
        } else if (role == Role::up && variant.ends_with(".bias")) {
            variant.remove_suffix(5);
            selected = Role::up_bias;
        }
        if (!variant.empty() && variant.find('.') == std::string_view::npos) {
            return FactorKey{std::string(key.substr(0, marker)), selected, std::string(variant)};
        }
    }
    return std::nullopt;
}

void check_matrix(const runtime::SafetensorsFile& file, const TensorInfo& tensor) {
    require(tensor.dtype == DType::bf16 || tensor.dtype == DType::f16 || tensor.dtype == DType::f32,
            tensor.name + " must be BF16, F16 or F32");
    require(tensor.shape.size() == 2 && tensor.shape[0] > 0 && tensor.shape[1] > 0,
            tensor.name + " must be a nonempty matrix");
    const auto bytes = file.bytes(tensor);
    const auto count = bytes.size() / runtime::dtype_size(tensor.dtype);
    require(count <= std::numeric_limits<std::uint32_t>::max(),
            tensor.name + " exceeds 32-bit kernel indexing");
}

// A difference is a nonempty floating-point vector, or for its tensor part a matrix too, as the
// tensors it adds to are.
void check_difference(const runtime::SafetensorsFile& file, const TensorInfo& tensor,
                      DifferencePart part) {
    require(tensor.dtype == DType::bf16 || tensor.dtype == DType::f16 || tensor.dtype == DType::f32,
            tensor.name + " must be BF16, F16 or F32");
    const bool matrix = part == DifferencePart::tensor && tensor.shape.size() == 2;
    require((tensor.shape.size() == 1 || matrix) &&
                std::ranges::all_of(tensor.shape, [](std::int64_t d) { return d > 0; }),
            tensor.name + (part == DifferencePart::bias ? " must be a nonempty vector"
                                                        : " must be a nonempty vector or matrix"));
    const auto count = file.bytes(tensor).size() / runtime::dtype_size(tensor.dtype);
    require(count <= std::numeric_limits<std::uint32_t>::max(),
            tensor.name + " exceeds 32-bit kernel indexing");
}

runtime::Buffer upload(runtime::Gpu& gpu, const runtime::SafetensorsFile& file,
                       std::string_view key) {
    const TensorInfo& tensor = file.tensor(key);
    // A compact owned copy keeps file pages out of long-lived residency and handles odd file
    // offsets. It retains the source representation; the GPU widens factors while multiplying.
    return runtime::copy_to_buffer(gpu, file, tensor, runtime::Residency::weights);
}

double scalar_value(const runtime::SafetensorsFile& file, const TensorInfo& tensor) {
    const auto bytes = file.bytes(tensor);
    require(bytes.size() == runtime::dtype_size(tensor.dtype), tensor.name + " must be a scalar");
    const double value = runtime::read_element(bytes, tensor.dtype, 0);
    require(std::isfinite(value), tensor.name + " must be finite");
    return value;
}

}  // namespace

LoraFile::LoraFile(const std::filesystem::path& path) : LoraFile(runtime::SafetensorsFile(path)) {}

LoraFile::LoraFile(runtime::SafetensorsFile file, std::span<const std::string> training_only)
    : file_(std::move(file)) {
    std::map<std::string, Factors, std::less<>> targets;
    std::string variant;
    const std::unordered_set<std::string_view> skipped(training_only.begin(), training_only.end());
    for (const TensorInfo& tensor : file_.tensors()) {
        if (skipped.contains(tensor.name)) {
            continue;
        }
        const auto key = factor_key(tensor.name);
        if (!key) {
            unrecognized_.push_back(tensor.name);
            continue;
        }
        if (!key->variant.empty()) {
            require(variant.empty() || variant == key->variant,
                    "a file cannot contain multiple named adapters");
            variant = key->variant;
        }
        const std::string& target = key->target;
        require(!target.empty(), "a factor needs a target prefix: " + tensor.name);
        Factors& factors = targets[target];
        const TensorInfo** slot = nullptr;
        switch (key->role) {
            case Role::down:
                slot = &factors.down;
                break;
            case Role::up:
                slot = &factors.up;
                break;
            case Role::alpha:
                slot = &factors.alpha;
                break;
            case Role::scalar:
                slot = &factors.scalar;
                break;
            case Role::up_bias:
                slot = &factors.up_bias;
                break;
            case Role::difference:
                slot = &factors.difference;
                break;
            case Role::bias_difference:
                slot = &factors.bias_difference;
                break;
        }
        require(*slot == nullptr, "duplicate factor role for " + target + ": " + tensor.name);
        *slot = &tensor;
    }
    require(!targets.empty(), "the file contains no ordinary LoRA factors or differences");
    // An unrecognized tensor under a recognized target, TARGET.NAME, is part of an operation this
    // reader does not take. Sorted, the names under a target follow its lower bound, so each
    // target takes one search rather than every name a lookup at each of its dots.
    std::vector<std::string_view> unrecognized(unrecognized_.begin(), unrecognized_.end());
    std::ranges::sort(unrecognized);
    for (const auto& [target, factors] : targets) {
        const std::string under = target + ".";
        const auto found = std::ranges::lower_bound(unrecognized, std::string_view(under));
        if (found != unrecognized.end() && found->starts_with(under)) {
            require(false, "unsupported semantic tensor " + std::string(*found));
        }
    }
    for (const auto& [target, factors] : targets) {
        // A weight takes one operation and a bias one update.
        require(factors.up_bias == nullptr || factors.bias_difference == nullptr,
                target + " has both a LoRA B bias and a bias difference");
        if (factors.difference != nullptr) {
            check_difference(file_, *factors.difference, DifferencePart::tensor);
            differences_.push_back({target, factors.difference->name, DifferencePart::tensor,
                                    factors.difference->shape});
        }
        if (factors.bias_difference != nullptr) {
            check_difference(file_, *factors.bias_difference, DifferencePart::bias);
            differences_.push_back({target, factors.bias_difference->name, DifferencePart::bias,
                                    factors.bias_difference->shape});
        }
        if (factors.down == nullptr && factors.up == nullptr) {
            require(factors.up_bias == nullptr, target + " has a LoRA B bias without its factors");
            require(factors.alpha == nullptr && factors.scalar == nullptr,
                    target + ": alpha and scalar have no meaning for a difference");
            continue;
        }
        require(factors.difference == nullptr,
                target + " has both LoRA factors and a difference for its weight");
        require(factors.down != nullptr && factors.up != nullptr,
                target + " needs both down and up factors");
        const TensorInfo& down = *factors.down;
        const TensorInfo& up = *factors.up;
        check_matrix(file_, down);
        check_matrix(file_, up);
        require(down.shape[0] == up.shape[1], target + " has mismatched factor ranks");
        LoraEntry entry{target, down.name, up.name, down.shape[1], up.shape[0], down.shape[0],
                        {},     1.0,       {}};
        if (factors.up_bias != nullptr) {
            const TensorInfo& bias = *factors.up_bias;
            require((bias.dtype == DType::bf16 || bias.dtype == DType::f16 ||
                     bias.dtype == DType::f32) &&
                        bias.shape.size() == 1 && bias.shape[0] > 0,
                    bias.name + " must be a nonempty floating-point vector");
            require(bias.shape[0] == up.shape[0], bias.name + " must have the factors' " +
                                                      std::to_string(up.shape[0]) + " outputs");
            entry.up_bias_key = bias.name;
        }
        if (factors.alpha != nullptr) {
            entry.alpha = scalar_value(file_, *factors.alpha);
        }
        if (factors.scalar != nullptr) {
            entry.scalar = scalar_value(file_, *factors.scalar);
        }
        entries_.push_back(std::move(entry));
    }
}

LoraPair LoraFile::load(runtime::Gpu& gpu, std::string_view target) const {
    const auto entry = std::ranges::find(entries_, target, &LoraEntry::target);
    require(entry != entries_.end(), "no factors for " + std::string(target));
    return {*entry, upload(gpu, file_, entry->down_key), upload(gpu, file_, entry->up_key),
            file_.tensor(entry->down_key).dtype, file_.tensor(entry->up_key).dtype};
}

LoraTerm LoraPair::weighted(double strength, LoraScaling scaling) const {
    return weighted_lora(entry, runtime::view(down, down_dtype, {entry.rank, entry.inputs}),
                         runtime::view(up, up_dtype, {entry.outputs, entry.rank}), strength,
                         scaling);
}

LoraTerm weighted_lora(const LoraEntry& entry, const runtime::TensorView& down,
                       const runtime::TensorView& up, double strength, LoraScaling scaling) {
    require(std::isfinite(strength), "strength must be finite");
    require(entry.rank > 0, "rank must be positive");
    const double intrinsic =
        scaling == LoraScaling::export_scale
            ? entry.scalar * (entry.alpha && *entry.alpha != 0.0
                                  ? *entry.alpha / static_cast<double>(entry.rank)
                                  : 1.0)
            : 1.0;
    const double scale = strength == 0.0 ? 0.0 : strength * intrinsic;
    const float stored_scale = static_cast<float>(scale);
    require(std::isfinite(scale) && std::isfinite(stored_scale),
            entry.target + " effective scale must fit finite F32");
    return {down, up, stored_scale};
}

}  // namespace kinomtl::adapters
