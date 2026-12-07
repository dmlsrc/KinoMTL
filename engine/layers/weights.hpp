// A checkpoint's tensors as a model's components load them into weights, by one path: from a
// stage holding the tensors read from the files, through a checked lookup, to a linear layer on
// the products or a small tensor copied into the type its kernel reads; and weights stacked into
// the one weight a single product of them takes.
#pragma once

#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>

#include "engine/kernels/product.hpp"
#include "engine/layers/linear.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::layers {

// The tensor `name` from `source`, checked to be BF16, F16 or F32 of `shape`. Throws
// kinomtl::Error naming the tensor otherwise.
runtime::TensorView float_tensor(const runtime::TensorSource& source, const std::string& name,
                                 std::initializer_list<std::int64_t> shape);

// The linear layer `name` from `source`: its weight NAME.weight [out, in] and, with `bias`, its
// bias NAME.bias [out], as a checkpoint stores them, an F8 weight as the source leaves it to be
// decoded with its scale (runtime::TensorSource::scaled). Throws kinomtl::Error for a missing or
// misshapen tensor.
Linear load_linear(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                   const runtime::TensorSource& source, const std::string& name, std::int64_t out,
                   std::int64_t in, bool bias, const Linear::Options& options = {});

// Points `linear` at the linear layer `name` from `source`, of its own shape and with a bias
// exactly when it has one, keeping its storage (Linear::rebind). Throws kinomtl::Error for a
// missing or misshapen tensor.
void reload_linear(Linear& linear, const runtime::TensorSource& source, const std::string& name);

// Copies the weights `parts`, each [out_i, in] BF16, F16 or F32 as a checkpoint stores it, in
// order into `destination`, dense F16 or F32 [sum of out_i, in] on the GPU, each value converted
// as kernels::encode_weight_copy converts it: weights stacked along their outputs, such as a
// SwiGLU's gate and up weights for the one product of both, whose Linear is then made from
// `destination` and reads it when it prepares. Throws kinomtl::Error, before encoding anything,
// for parts that do not fill the destination.
void encode_stacked_rows(const kernels::ProductKernels& kernels, runtime::CommandBuffer& commands,
                         std::span<const runtime::TensorView> parts,
                         const runtime::TensorView& destination);

}  // namespace kinomtl::layers
