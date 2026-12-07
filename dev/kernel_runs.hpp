// One kernel run on its own: the inputs come from a safetensors file, and the output goes to a new
// one. Validation runs reach it through `kinomtl-dev kernel`.
#pragma once

#include <filesystem>
#include <span>
#include <string_view>

#include "kinomtl/leftovers.hpp"

namespace kinomtl::dev {

// The kernels run_kernel knows, by their names.
std::span<const std::string_view> kernel_run_names() noexcept;

// Runs kernel `name` on the tensors in `input` and writes its output, the tensor `out`, to
// `output`, which must not exist. rms_norm_weighted_fp32_opmath reads `x` (F16, any shape
// whose last axis is D), `weight` (F16 [D]), and `eps` and `weight_offset` (F32 scalars).
// winograd_conv3d, LTX's decoder convolution as WinogradConv3d runs it, reads `x` (F16
// [F, H, W, C]), `weight` (BF16 or F16 [O, C, 3, 3, 3]) and `bias` ([O]); with an F32 scalar
// `rms_eps` it applies PixelNorm with that epsilon and SiLU to x as it reads it, and with a nonzero
// F32 scalar `fp32_transform` it keeps the transformed input in FP32. `out` is F16 [F, H, W, O].
// `output` is registered with `leftovers` (kinomtl/leftovers.hpp). Throws kinomtl::Error for an
// unknown kernel, a missing or mistyped tensor, or a GPU error.
void run_kernel(std::string_view name, const std::filesystem::path& input,
                const std::filesystem::path& output, Leftovers* leftovers);

}  // namespace kinomtl::dev
