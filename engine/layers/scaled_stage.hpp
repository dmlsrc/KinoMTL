// A checkpoint's stage that reads each F8 tensor (E4M3FN or E5M2) with its scale NAME_scale when
// the file has one, one F32, F16 or BF16 value, and gives it as staged with that scale (scaled())
// to the consumers that read F8 weights: the products' weight rearrangement and adapter fusion.
// Both read each byte the same way: decoded exactly, times the scale
// in FP32, rounded once to F16. Static input scales (a linear's input_scale) and ComfyUI tags
// (comfy_quant) describe quantized activations, which nothing here computes, and are read by
// nothing. Every other tensor views as staged.
#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::layers {

class ScaledStage final : public runtime::TensorSource {
   public:
    ScaledStage(runtime::Gpu& gpu, const runtime::SafetensorsFile& file,
                runtime::Residency residency);

    // Reads the tensors `select` accepts and the scales of the F8 ones among them. Like
    // FileStage's, a read replaces the one before, so the caller finishes its GPU consumers
    // first. Throws kinomtl::Error, before giving any F8 tensor, for a scale that is not one F32,
    // F16 or BF16 value or whose tensor is not F8.
    void read(const std::function<bool(const runtime::TensorInfo&)>& select);
    // read() in two halves: start() begins the reads and returns while they run, and finish()
    // waits for them and then checks the scales. Nothing is viewed between.
    void start(const std::function<bool(const runtime::TensorInfo&)>& select);
    void finish();
    // A dense view of a tensor the last read staged. Throws kinomtl::Error for a tensor it did not
    // stage, or an F8 one, which scaled() gives.
    runtime::TensorView view(std::string_view name) const [[clang::lifetimebound]] override;
    // An F8 tensor the last read staged, with its scale (1 without one); std::nullopt for any
    // other tensor.
    std::optional<runtime::ScaledTensor> scaled(std::string_view name) const override;
    // The bytes the last read staged.
    std::size_t staged_bytes() const noexcept { return stage_.staged_bytes(); }

   private:
    runtime::SafetensorsFile file_;
    runtime::FileStage stage_;
    std::map<std::string, runtime::ScaledTensor, std::less<>> scaled_;
    std::vector<const runtime::TensorInfo*> reading_;  // what start() staged, in file order
};

}  // namespace kinomtl::layers
