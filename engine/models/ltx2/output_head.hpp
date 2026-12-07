// LTX's output head for one stream: proj_out(LayerNorm(x) * (1 + scale) + shift), the LayerNorm
// without affine parameters, where shift = table[0] + embedded and scale = table[1] + embedded
// for the embedded timestep row each token reads.
#pragma once

#include <cstdint>

#include "engine/kernels/product.hpp"
#include "engine/layers/linear.hpp"
#include "engine/models/ltx2/kernels/modulation.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

class OutputHead {
   public:
    // The pipelines and modulation rows for a stream of `width` features in `hidden` (F16, or
    // F32 for the transformer's F32 hidden states) over up to `max_rows` embedded timesteps.
    OutputHead(runtime::Gpu& gpu, int width, int max_rows,
               runtime::DType hidden = runtime::DType::f16);

    // Encodes the head over x [tokens, width] in the hidden type, normalized and modulated into
    // `modulated`, FP16 rows of x's shape, which may be x itself when x is FP16, then projected
    // into FP16 out [tokens, proj_out's out features]. `table` is the stream's F32 [2, width]
    // output table, `embedded` its AdaLn::embedded(), FP16 [rows, width], and `token_rows` the
    // GPU address of a uint per token naming its embedded row, or 0 when every token reads row 0.
    // Throws kinomtl::Error, before encoding anything, for inputs the head does not take.
    void encode(const kernels::ProductKernels& kernels, runtime::CommandBuffer& commands,
                const layers::Linear& proj_out, const runtime::TensorView& table,
                const runtime::TensorView& embedded, std::uint64_t token_rows,
                const runtime::Signal& x, const runtime::Signal& modulated,
                const runtime::Signal& out, float eps) const;

   private:
    int width_;
    int max_rows_;
    Modulate modulate_;
    ModulationTable table_rows_;
    runtime::Buffer rows_;  // F32 [max_rows, 2, width]: each embedded row's shift, then scale
};

}  // namespace kinomtl::ltx2
