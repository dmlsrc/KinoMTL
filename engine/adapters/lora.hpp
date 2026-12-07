// Ordinary low-rank adapter matrices and their scale, before model-specific target translation.
// Checkpoint conventions: Hugging Face PEFT, Apache-2.0,
// https://github.com/huggingface/peft at 004fd0369e770dc857b895050f65bb40f7bca89c.
// See THIRD_PARTY_LICENSES.md. No PEFT code is included or run.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/kernels/adapter_fusion.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::adapters {

enum class LoraScaling { direct, export_scale };

struct LoraEntry {
    std::string target;
    std::string down_key;
    std::string up_key;
    std::int64_t inputs = 0;
    std::int64_t outputs = 0;
    std::int64_t rank = 0;
    std::optional<double> alpha;
    double scalar = 1.0;
    // The optional B bias, [outputs]: it adds to the target's bias at the pair's own scale, as
    // PEFT's LoRA bias does.
    std::string up_bias_key;
};

// What a difference adds to: the weight its target names, or the tensor the target names when
// there is no such weight (a scale-shift table, say); or the bias beside that weight.
enum class DifferencePart { tensor, bias };

// A full difference, beside a target's LoRA pair or alone: TARGET.diff, or LyCORIS's TARGET.w_norm,
// for the tensor part; TARGET.diff_b, or LyCORIS's TARGET.b_norm, for the bias. It adds to its
// tensor times the strength alone: saved alpha and scalar have no meaning for it.
struct DifferenceEntry {
    std::string target;
    std::string key;
    DifferencePart part = DifferencePart::tensor;
    std::vector<std::int64_t> shape;  // a vector or a matrix
};

// Borrowed factors in their stored dtype. Owners outlive every command reading them.
using LoraTerm = kernels::LowRankTerm;

// Scale borrowed factors from a validated entry; their storage must outlive every consumer.
LoraTerm weighted_lora(const LoraEntry& entry, const runtime::TensorView& down,
                       const runtime::TensorView& up, double strength, LoraScaling scaling);

struct LoraPair {
    LoraEntry entry;
    runtime::Buffer down;
    runtime::Buffer up;
    runtime::DType down_dtype = runtime::DType::f32;
    runtime::DType up_dtype = runtime::DType::f32;

    // The model explicitly chooses direct strength or saved scalar * alpha/rank. In the latter
    // mode, missing or zero alpha means unit scale. The effective GPU scale must be finite in F32.
    LoraTerm weighted(double strength, LoraScaling scaling) const;
};

// A non-executable safetensors checkpoint of ordinary, two-dimensional LoRA pairs and full
// differences. Recognizes lora_A/lora_B and lora_down/lora_up, with or without .weight, plus
// target.alpha/target.scalar and the B bias, lora_B.bias or lora_up.bias; and the differences of
// DifferenceEntry. Duplicate roles, missing factors, bad shapes/dtypes and invalid alpha are
// errors, as is more than one operation on one target's weight, or on its bias. Other tensors
// under a recognized target cannot silently change its meaning. Unrelated tensors stay in the
// inventory for model admission to classify and report; this reader does not decide coverage.
// Factor values are checked with the selected fused weight, so unused targets need no value scan.
// Target prefixes stay as stored; PEFT configuration sidecars are resolved by the caller.
class LoraFile {
   public:
    explicit LoraFile(const std::filesystem::path& path);
    // The configuration reader may remove explicitly declared training-only tensor names.
    explicit LoraFile(runtime::SafetensorsFile file,
                      std::span<const std::string> training_only = {});

    std::span<const LoraEntry> entries() const noexcept [[clang::lifetimebound]] {
        return entries_;
    }
    std::span<const DifferenceEntry> differences() const noexcept [[clang::lifetimebound]] {
        return differences_;
    }
    std::span<const std::string> unrecognized_tensors() const noexcept [[clang::lifetimebound]] {
        return unrecognized_;
    }
    const std::filesystem::path& path() const noexcept { return file_.path(); }
    const runtime::SafetensorsFile& file() const noexcept { return file_; }
    // Only this pair is copied from the mapping, retaining its stored dtype. Widening belongs
    // to the GPU product, so preparation can overlap an earlier block's compute.
    LoraPair load(runtime::Gpu& gpu, std::string_view target) const;

   private:
    runtime::SafetensorsFile file_;
    std::vector<LoraEntry> entries_;
    std::vector<DifferenceEntry> differences_;
    std::vector<std::string> unrecognized_;
};

}  // namespace kinomtl::adapters
