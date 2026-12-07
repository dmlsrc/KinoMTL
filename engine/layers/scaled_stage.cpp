#include "engine/layers/scaled_stage.hpp"

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "kinomtl/error.hpp"

namespace kinomtl::layers {

namespace {

using runtime::DType;
using runtime::TensorInfo;
using runtime::TensorView;

constexpr Require require;
constexpr std::string_view kScale = "_scale";

bool is_f8(DType dtype) { return dtype == DType::f8_e4m3 || dtype == DType::f8_e5m2; }

// The tensor NAME_scale scales: NAME, when the file holds it.
const TensorInfo* scale_target(const runtime::SafetensorsFile& file, const TensorInfo& tensor) {
    if (!std::string_view(tensor.name).ends_with(kScale)) {
        return nullptr;
    }
    return file.find(std::string_view(tensor.name).substr(0, tensor.name.size() - kScale.size()));
}

}  // namespace

ScaledStage::ScaledStage(runtime::Gpu& gpu, const runtime::SafetensorsFile& file,
                         runtime::Residency residency)
    : file_(file), stage_(gpu, file, residency) {}

void ScaledStage::read(const std::function<bool(const TensorInfo&)>& select) {
    start(select);
    finish();
}

void ScaledStage::start(const std::function<bool(const TensorInfo&)>& select) {
    scaled_.clear();
    reading_.clear();
    // The file stage asks about the first tensor of each run twice; it is staged once.
    stage_.start([&](const TensorInfo& tensor) {
        const TensorInfo* target = scale_target(file_, tensor);
        if (select(tensor) || (target != nullptr && is_f8(target->dtype) && select(*target))) {
            if (reading_.empty() || reading_.back() != &tensor) {
                reading_.push_back(&tensor);
            }
            return true;
        }
        return false;
    });
}

void ScaledStage::finish() {
    stage_.finish();
    const std::vector<const TensorInfo*> staged = std::move(reading_);
    reading_.clear();
    for (const TensorInfo* tensor : staged) {
        if (const TensorInfo* target = scale_target(file_, *tensor); target != nullptr) {
            require(is_f8(target->dtype), tensor->name + ": a scale of " + target->name +
                                              ", which is " + runtime::dtype_name(target->dtype) +
                                              ", not F8");
            require(tensor->shape.empty() &&
                        (tensor->dtype == DType::f32 || tensor->dtype == DType::f16 ||
                         tensor->dtype == DType::bf16),
                    tensor->name +
                        ": an F8 tensor's scale must be one F32, F16 or BF16 value, not " +
                        stage_.view(*tensor).describe());
        }
    }
    for (const TensorInfo* tensor : staged) {
        if (is_f8(tensor->dtype)) {
            const TensorInfo* scale = file_.find(tensor->name + std::string(kScale));
            scaled_.emplace(
                tensor->name,
                runtime::ScaledTensor{
                    stage_.view(*tensor),
                    scale != nullptr ? runtime::read_floats(stage_.view(*scale)).front() : 1.0f});
        }
    }
}

TensorView ScaledStage::view(std::string_view name) const {
    require(!scaled_.contains(name),
            std::string(name) +
                " is F8, which this stage gives with its scale to the consumers "
                "that decode it");
    return stage_.view(name);
}

std::optional<runtime::ScaledTensor> ScaledStage::scaled(std::string_view name) const {
    const auto found = scaled_.find(name);
    if (found == scaled_.end()) {
        return std::nullopt;
    }
    return found->second;
}

}  // namespace kinomtl::layers
