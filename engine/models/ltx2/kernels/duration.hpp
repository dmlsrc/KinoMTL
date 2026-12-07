// The duration head kernels (duration.metal) on the host: a vector added to a run of a matrix's
// rows, the pooling attention of one learned query over every token, and the tail from the pooled
// vector to the seconds (engine/models/ltx2/duration_head.hpp). Every operand is a dense F32 view
// on the GPU.
//
// Every encode function puts a barrier before its dispatch, so a sequence of them runs in order
// and each sees the writes of the ones before.
#pragma once

#include <cstdint>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

class DurationKernels {
   public:
    explicit DurationKernels(runtime::Gpu& gpu);

    runtime::Pipeline add_rows;
    runtime::Pipeline pool;
    runtime::Pipeline tail;
};

// Adds `vector` [width] to rows [first, first + rows) of `matrix` [*, width], in place.
void encode_add_rows(const DurationKernels& kernels, runtime::CommandBuffer& commands,
                     const runtime::TensorView& matrix, const runtime::TensorView& vector,
                     std::int64_t first, std::int64_t rows);

// The attention of the learned `query` [width] over the tokens of `keys_values` [tokens,
// 2 width], each token's key and then its value, in `heads` heads: each head's query from its
// rows of `query_weight` [width, width] ([out][in]) and `query_bias` [width], its scores scaled
// by 1 / sqrt(width / heads), their softmax, and the values' weighted sum into the head's columns
// of `output` [width]. From 1 to duration::kMaxTokens tokens; the head width divides
// duration::kThreads.
void encode_pool(const DurationKernels& kernels, runtime::CommandBuffer& commands,
                 const runtime::TensorView& query, const runtime::TensorView& query_weight,
                 const runtime::TensorView& query_bias, const runtime::TensorView& keys_values,
                 const runtime::TensorView& output, std::int64_t heads);

// The tail's weights: the attention's output projection [width, width] and bias [width], the
// hidden layer's [hidden, width] and [hidden], and the output's [hidden] and [1].
struct DurationTail {
    runtime::TensorView out_weight;
    runtime::TensorView out_bias;
    runtime::TensorView hidden_weight;
    runtime::TensorView hidden_bias;
    runtime::TensorView last_weight;
    runtime::TensorView last_bias;
};

// From the attention's `pooled` [width]: projected = out_weight pooled + out_bias, then
// log seconds = last_weight . gelu(hidden_weight projected + hidden_bias) + last_bias with tanh
// GELU; `result` [2] holds the log, then its exponential. The width and the hidden width are 1 to
// duration::kThreads.
void encode_tail(const DurationKernels& kernels, runtime::CommandBuffer& commands,
                 const runtime::TensorView& pooled, const DurationTail& tail,
                 const runtime::TensorView& result);

}  // namespace kinomtl::ltx2
