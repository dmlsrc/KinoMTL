// The Winograd convolution family (winograd.metal) on the host: banded F(6x6, 3x3) Winograd for
// 3x3x3 convolutions and, with one temporal tap, 3x3 ones, their output channels placed as stored
// or rearranged into or out of space and time, their input's PixelNorm and SiLU, and a 3x3x3
// weight's temporal taps summed for a convolution of one frame.
//
// Activations are FHWC FP16, dense. Every encode function puts a barrier before each of its
// dispatches, so a sequence of them runs in order and each sees the writes of the ones before.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engine/kernels/product.h"
#include "engine/kernels/values.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::kernels {

// The family's pipelines, built once before any timed work, and the value kernels that the
// models running these convolutions check and convert their values with.
class WinogradKernels {
   public:
    // Without `convolutions`, only `values`: the convolution pipelines stay unbuilt, and a
    // dispatch of one is refused (runtime::CommandBuffer::dispatch), for an owner that runs no
    // convolution and need not compile them.
    explicit WinogradKernels(runtime::Gpu& gpu, bool convolutions = true);

    ValueKernels values;

    runtime::Pipeline pixel_norm_silu;
    runtime::Pipeline pixel_norm_silu_f32;
    runtime::Pipeline filter_bf16;
    runtime::Pipeline filter_f16;
    runtime::Pipeline filter_f32;
    runtime::Pipeline input_f16;
    runtime::Pipeline input_f32;
    // The tap sums of a 3x3x3 convolution's three temporal taps, and of a 3x3 one's single tap.
    runtime::Pipeline tap_sum;
    runtime::Pipeline tap_sum_f32;
    runtime::Pipeline tap_sum_single;
    runtime::Pipeline tap_sum_single_f32;
    runtime::Pipeline output_plain;
    runtime::Pipeline output_residual;
    runtime::Pipeline output_plain_f32;
    runtime::Pipeline output_residual_f32;
};

// Frames, rows, columns and channels of an FHWC activation.
struct VolumeShape {
    std::int64_t frames = 0;
    std::int64_t height = 0;
    std::int64_t width = 0;
    std::int64_t channels = 0;

    std::int64_t pixels() const;
    std::int64_t elements() const;
    // The extents a view of the activation takes: {frames, height, width, channels}.
    std::array<std::int64_t, 4> extents() const noexcept {
        return {frames, height, width, channels};
    }
    bool operator==(const VolumeShape&) const = default;
    std::string describe() const;

    // A rank-4 view's extents.
    static VolumeShape of(const runtime::TensorView& view);
};

// Whether `view` is dense F16 of rank `rank` on the GPU, at an address aligned to its elements.
bool is_f16_dense(const runtime::TensorView& view, int rank);
// Whether `view` is an activation of rank `rank` as the family reads and writes them: dense F16,
// or F32 for the encoder's residual stream past FP16's range, on the GPU and aligned to its
// elements.
bool is_activation(const runtime::TensorView& view, int rank);

// PixelNorm and SiLU of rows [first_row, first_row + rows) of every frame of an FHWC activation,
// FP16 or FP32, into `output`, dense FP16 [F, rows, W, C]: what one Winograd band reads, each
// value normalized once, for a convolution that then reads it plainly. Channels must be a
// multiple of 4.
void encode_pixel_norm_silu_rows(const WinogradKernels& kernels, runtime::CommandBuffer& commands,
                                 const runtime::TensorView& input, std::int64_t first_row,
                                 std::int64_t rows, const runtime::TensorView& output, float eps);

// Where a convolution's output channels land: in place, or rearranged into time and space as a
// depth-to-space upsampling or a final unpatchify does, or out of space into channels as a
// space-to-depth downsampling does, or only one phase of the rows and columns kept, as a strided
// convolution's outputs are. The convolution stores its output channels in an order of its own
// (the filters are permuted when transformed), so the rearrangement costs nothing on store.
struct ChannelPlacement {
    enum class Kind { plain, depth_to_space, unpatchify, space_to_depth, subsample };
    Kind kind = Kind::plain;
    int stride_t = 1;
    int stride_h = 1;
    int stride_w = 1;
    int drop_rows = 0;
    int row_phase = 0;  // subsample's kept phases
    int column_phase = 0;

    static ChannelPlacement plain() { return {}; }
    // The output channel c * (t h w) + (dt h + dh) w + dw goes to frame f t + dt, row y h + dh -
    // drop_rows, column x w + dw, channel c; with t = 2 the first output frame is dropped, and
    // the first drop_rows rows are, as the audio decoder's causal upsampler drops its first row.
    static ChannelPlacement depth_to_space(int t, int h, int w, int drop_rows = 0);
    // The output channel c p^2 + dw p + dh goes to row y p + dh, column x p + dw, channel c.
    static ChannelPlacement unpatchify(int patch);
    // A space-to-depth downsampling in (c p1 p2 p3) order: output channel c of frame f, row y,
    // column x goes to frame f / t, row y / h, column x / w, channel (c t + f % t) h w +
    // (y % h) w + x % w. One frame stands instead for the t frames a causal encoder pads it to,
    // its value stored for every slot below t. Both sides, and several frames, must divide by
    // their strides.
    static ChannelPlacement space_to_depth(int t, int h, int w);
    // The outputs of rows y = row (mod h) and columns x = column (mod w) alone, at row y / h,
    // column x / w: a convolution of stride (h, w) taken from the stride-1 one. ceil((H - row) / h)
    // rows and ceil((W - column) / w) columns come out.
    static ChannelPlacement subsample(int h, int w, int row, int column);

    int factor() const;
    bool drops_first_frame() const noexcept { return kind == Kind::depth_to_space && stride_t > 1; }
    // For each stored channel, the PyTorch output channel it holds.
    std::vector<std::uint32_t> permutation(int out_channels) const;
    VolumeShape output_shape(const VolumeShape& conv_output) const;
    // The same placement in a product's store (product.h): a linear layer's `out_channels`
    // outputs, its weight's rows in permutation()'s order, for rows that are the tokens of
    // `grid`'s frames, rows and columns, landing as this places a convolution's outputs on that
    // grid. Depth-to-space without dropped rows, and unpatchify. Throws kinomtl::Error otherwise.
    product::Placement product_placement(const VolumeShape& grid, int out_channels) const;
};

// Scratch the Winograd convolution reuses between bands and layers: the transformed input
// (F16), the three taps' FP32 product, the transformed filters of a transient slab (F16), and a
// band's normalized input rows (F16).
struct WinogradScratch {
    runtime::Buffer transformed;
    runtime::Buffer product;
    runtime::Buffer filters;     // invalid when no layer transforms its filters per call
    runtime::Buffer normalized;  // invalid when no layer normalizes its input by band
};

// A VAE's convolution, run as a banded F(6x6, 3x3) Winograd with the temporal taps summed in FP32
// by MPP matmul2d: a 3x3x3, stride 1, with zero spatial padding and the first and last frames
// repeated once in time (or zeros there, as a plain Conv3d pads, or causal in time, as LTX's
// video encoder pads, Options::causal_time); a 3x3 on each frame alone, with
// zero padding that is causal along height when Options::causal says so; or a 3x3x3 on one frame,
// its taps summed into a 3x3 filter (Options::sum_taps).
class WinogradConv3d {
   public:
    struct Options {
        ChannelPlacement placement;
        // 0 keeps every transformed filter, built once by prepare(). Otherwise encode() transforms
        // them into scratch in slabs of this many output channels on every call, to save memory on
        // the widest layers.
        int filter_slab = 0;
        // Keep the transformed input in FP32 rather than FP16, at twice its scratch: rounding it
        // to FP16 is the largest error F(6x6, 3x3) adds, and a layer whose output is the
        // decoder's own takes it unattenuated.
        bool fp32_transform = false;
        // Apply PixelNorm, with this epsilon, and SiLU to the input: encode() normalizes the rows
        // each band reads into scratch.normalized just before the band's transform, so a value
        // is normalized once for each band that reads it. The input's channels must then be a
        // multiple of 4.
        std::optional<float> pixel_norm;
        // Pad two rows above and none below, a convolution causal along height, instead of one
        // row on each side. Columns are always padded one on each side.
        bool causal = false;
        // A 3x3x3 convolution pads the frames before the first and after the last with zeros, as
        // a plain Conv3d with padding 1 does, instead of repeating the first and last frames.
        bool zero_time_edges = false;
        // A 3x3x3 weight whose input is one frame that every temporal window holds three times,
        // as a causal encoder's first frame is: the three taps summed, in FP32 before the filter
        // transform, and the convolution run as a 3x3 one.
        bool sum_taps = false;
        // A 3x3x3 convolution causal in time, as LTX's video encoder runs its own: two copies of
        // the first frame before it and none after the last, so output frame f reads frames
        // f - 2, f - 1 and f.
        bool causal_time = false;
        // With causal_time, the first frame taken once more before the convolution, as LTX's
        // encoder does before a downsampling that halves time: the output has one frame more than
        // the input, its frame g reading frames g - 3 to g - 1, the first repeated below 0.
        bool repeat_first_frame = false;
    };

    // `weight` is [COUT, CIN, 3, 3, 3], or [COUT, CIN, 3, 3] for a convolution of each frame
    // alone, in BF16, F16 or F32 on the GPU, PyTorch's layout as stored in the checkpoint;
    // `bias` is [COUT] in the same types on the GPU. Both stay where they are, and must outlive
    // the GPU's reads of them: the weight's on every transient call, the bias's by prepare().
    WinogradConv3d(runtime::Gpu& gpu, const WinogradKernels& kernels,
                   const runtime::TensorView& weight, const runtime::TensorView& bias,
                   const Options& options, std::string_view label);

    // Places the bias in the output channels' stored order and transforms resident filters.
    // Call once, and commit, before the first encode(), which refuses to run until then.
    void prepare(runtime::CommandBuffer& commands) const;

    int in_channels() const noexcept { return in_channels_; }
    int out_channels() const noexcept { return out_channels_; }
    // The temporal taps the convolution runs: 3, or 1 for a 3x3 weight or summed taps.
    int taps() const noexcept { return taps_count_; }
    const Options& options() const noexcept { return options_; }
    const std::string& label() const noexcept { return label_; }
    // Bytes of resident transformed filters, 0 for a transient layer.
    std::size_t resident_bytes() const noexcept { return taps_.size(); }

    // The destination's shape for an input of this shape.
    VolumeShape output_shape(const VolumeShape& input) const;

    // How encode() splits an input of this shape into bands of tile rows: as many rows as keep
    // both the transformed input and the product within `budget` bytes, and at least one.
    struct Bands {
        int rows = 0;
        std::size_t transformed_bytes = 0;
        std::size_t product_bytes = 0;
    };
    Bands bands(const VolumeShape& input, std::size_t budget) const;
    // Transient filter bytes one slab needs, 0 for a resident layer.
    std::size_t filter_scratch_bytes() const;
    // Bytes of a band's normalized input rows, 0 for a layer without Options::pixel_norm.
    std::size_t normalized_bytes(const VolumeShape& input, int band_rows) const;

    // Encodes the convolution of `input` (FHWC F16, or F32 with Options::pixel_norm, which
    // normalizes it into FP16 rows) into `output` (output_shape(input), F16 or F32), in bands of
    // `band_rows` tile rows. `residual`, if given, of the output's type, is added before rounding
    // and may be `output` itself. FP32 holds the encoder's residual stream where it passes FP16's
    // range.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& input,
                const runtime::TensorView& output, const runtime::TensorView* residual,
                const WinogradScratch& scratch, int band_rows) const;

   private:
    const runtime::Pipeline& filter_pipeline() const;
    // Frames the input transform covers: the input's, and with three taps its first and last
    // repeated, or for a causal convolution its first twice, three times with
    // repeat_first_frame.
    std::int64_t padded_frames(const VolumeShape& input) const;
    // The padding frames before the first: 1, 2 for a causal convolution, 3 with
    // repeat_first_frame, 0 with one tap.
    std::int64_t front_frames() const noexcept;
    // Frames the convolution outputs, before its placement: the input's, one more with
    // repeat_first_frame.
    std::int64_t output_frames(const VolumeShape& input) const;

    const WinogradKernels& kernels_;
    Options options_;
    std::string label_;
    int in_channels_ = 0;
    int out_channels_ = 0;
    int taps_count_ = 3;
    int weight_taps_ = 3;
    runtime::TensorView weight_;
    runtime::TensorView bias_source_;        // [COUT], as given
    std::vector<std::uint32_t> bias_order_;  // the given channel each stored channel takes
    runtime::Buffer permutation_;            // U32 [COUT], bias_order_ for the filter kernel
    runtime::Buffer bias_;                   // F32 [COUT], in stored order, written by prepare()
    runtime::Buffer taps_;                   // F16 [taps][64][CIN][COUT] when resident
    mutable bool prepared_ = false;
};

}  // namespace kinomtl::kernels
