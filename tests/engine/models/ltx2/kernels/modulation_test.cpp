// The LTX transformer's modulation kernels against exact results in double: AdaLN, RMSNorm
// without a weight then 1 + scale and shift, at the video and audio widths and a small one, with
// one modulation row for every token or a row per token through an index, in place or not, and
// with inputs small enough that eps must enter the root; the output head's LayerNorm without
// affine parameters, about means far from zero and with a variance near eps; both norms over F32
// rows, the transformer's F32 hidden states, so far from zero that rounding them to FP16 first
// would show; modulation without the norm; a block's modulation rows, the table plus the timestep
// embedding's rows from a given
// first, or every table row plus one embedding row; and the attention head gate, 2 * sigmoid of
// each head's logit, at the 128- and 64-wide heads, with logits that saturate the sigmoid. Each
// FP16 output lies within 1.125 half-spacings of the exact value plus what its FP32 arithmetic
// can add. The keyframe marker adds its F16 embedding to two runs of F32 or F16 rows, the sum in
// F32 stored in the rows' type, bit for bit, and leaves the other rows as they were; a run past
// the rows is refused.
//
// The diffusion decoder's AdaLN, the weighted RMSNorm rounded to FP16 and then modulated in FP16
// steps, at every width its blocks use and the widths around them, with rows a simdgroup takes
// and rows a threadgroup takes, partial threadgroups of rows, one modulation row or a row per
// token, in place or not: each output is the FP16 chain round(round(round(x * rsqrt(mean(x^2) +
// eps) * w) * round(1 + round(scale))) + round(shift)) from the exact norm, bit for bit, or from a
// neighbor of its first rounding, where the kernel's FP32 statistics fall on the other side of a
// rounding boundary; at most 1% of them do, and no other order of rounding passes. A weight given
// to another norm, or none given to this one, is refused.
#include "engine/models/ltx2/kernels/modulation.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <print>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/fp16_tolerance.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"
#include "tests/support/parallel.hpp"

namespace {

using namespace kinomtl;
using ltx2::Modulation;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Storage;
using test::upload;

std::vector<float> normal_f32(std::size_t count, float mean, float stddev, std::uint64_t seed) {
    std::mt19937_64 generator(seed);
    std::normal_distribution<float> normal(mean, stddev);
    std::vector<float> values(count);
    for (float& value : values) {
        value = normal(generator);
    }
    return values;
}

// Records the worst error of FP16 outputs against exact values, in units of each element's bound.
using test::BoundAgreement;
using test::expect_agreement;

using Norm = ltx2::Modulate::Norm;

struct ModulateCase {
    const char* name;
    std::int64_t rows;
    std::int64_t width;
    Norm norm;
    int distinct;  // modulation rows; with more than one, each token reads its own
    float x_mean;
    float x_stddev;
    bool in_place;
    std::uint64_t seed;
    DType input = DType::f16;
};

void check_modulate(runtime::Gpu& gpu, const ModulateCase& c) {
    const ltx2::Modulate modulate(gpu, static_cast<int>(c.width), c.norm, c.input);
    const auto count = static_cast<std::size_t>(c.rows * c.width);
    // The rows as the kernel reads them: FP16 values, or F32 values that FP16 cannot hold.
    std::vector<double> x(count);
    if (c.input == DType::f16) {
        const std::vector<_Float16> half = test::normal_f16(count, c.x_mean, c.x_stddev, c.seed);
        std::copy(half.begin(), half.end(), x.begin());
    } else {
        const std::vector<float> full = normal_f32(count, c.x_mean, c.x_stddev, c.seed);
        std::copy(full.begin(), full.end(), x.begin());
    }
    // Rows a little longer than the width, so a kernel that ignores the stride reads wrongly.
    const std::int64_t stride = c.distinct > 1 ? c.width + 8 : 0;
    const std::size_t mod_count =
        static_cast<std::size_t>(std::max<std::int64_t>(stride, c.width)) *
        static_cast<std::size_t>(c.distinct);
    const std::vector<float> scale = normal_f32(mod_count, 0.0f, 0.3f, c.seed + 1);
    const std::vector<float> shift = normal_f32(mod_count, 0.0f, 0.5f, c.seed + 2);
    std::vector<std::uint32_t> token_rows(static_cast<std::size_t>(c.rows), 0);
    std::mt19937_64 generator(c.seed + 3);
    for (std::uint32_t& row : token_rows) {
        row = static_cast<std::uint32_t>(generator() % static_cast<std::uint64_t>(c.distinct));
    }
    Buffer x_buffer = gpu.new_buffer(count * runtime::dtype_size(c.input), Storage::shared,
                                     Residency::activations, "modulate x");
    for (std::size_t i = 0; i < count; ++i) {
        if (c.input == DType::f16) {
            x_buffer.bytes().store<_Float16>(i, static_cast<_Float16>(x[i]));
        } else {
            x_buffer.bytes().store<float>(i, static_cast<float>(x[i]));
        }
    }
    Buffer scale_buffer = upload(gpu, scale, "modulate scale");
    Buffer shift_buffer = upload(gpu, shift, "modulate shift");
    Buffer rows_buffer = upload(gpu, token_rows, "modulate token rows");
    Buffer out_buffer =
        gpu.new_buffer(count * 2, Storage::shared, Residency::activations, "modulate out");
    for (std::size_t index = 0; index < count; ++index) {
        out_buffer.bytes().store<_Float16>(index, test::fp16_nan());
    }
    const Buffer& destination = c.in_place ? x_buffer : out_buffer;
    const Modulation scale_rows{scale_buffer.gpu_address(), stride,
                                c.distinct > 1 ? rows_buffer.gpu_address() : 0};
    const Modulation shift_rows{shift_buffer.gpu_address(), stride, scale_rows.token_rows};
    constexpr float kEps = 1e-6f;
    runtime::CommandBuffer commands = gpu.begin(std::string("modulate test: ") + c.name);
    modulate.encode(commands, runtime::view(x_buffer, c.input, {c.rows, c.width}),
                    runtime::view(destination, DType::f16, {c.rows, c.width}), scale_rows,
                    shift_rows, kEps);
    gpu.wait(gpu.commit(commands));

    const auto result = destination.bytes().values<_Float16>();
    BoundAgreement agreement;
    for (std::int64_t t = 0; t < c.rows; ++t) {
        double sum = 0.0, sum_squares = 0.0, magnitude = 0.0;
        for (std::int64_t n = 0; n < c.width; ++n) {
            const double value = x[static_cast<std::size_t>(t * c.width + n)];
            sum += value;
            sum_squares += value * value;
            magnitude += std::fabs(value);
        }
        const double width = static_cast<double>(c.width);
        const double center = c.norm == Norm::layer ? sum / width : 0.0;
        // The kernel's F32 tree sums move LayerNorm's mean by at most log2(width) roundings of
        // the magnitudes' sum.
        const double center_error =
            c.norm == Norm::layer
                ? std::log2(width) * std::numeric_limits<float>::epsilon() * magnitude / width
                : 0.0;
        double deviations = 0.0;
        for (std::int64_t n = 0; n < c.width; ++n) {
            const double d = x[static_cast<std::size_t>(t * c.width + n)] - center;
            deviations += d * d;
        }
        const double inverse = c.norm == Norm::rms     ? 1.0 / std::sqrt(sum_squares / width + kEps)
                               : c.norm == Norm::layer ? 1.0 / std::sqrt(deviations / width + kEps)
                                                       : 1.0;
        const std::int64_t at =
            static_cast<std::int64_t>(token_rows[static_cast<std::size_t>(t)]) * stride;
        for (std::int64_t n = 0; n < c.width; ++n) {
            const auto i = static_cast<std::size_t>(t * c.width + n);
            const double normalized = (x[i] - center) * inverse;
            const double s = static_cast<double>(scale[static_cast<std::size_t>(at + n)]);
            const double h = static_cast<double>(shift[static_cast<std::size_t>(at + n)]);
            const double exact = normalized * (1.0 + s) + h;
            const double bound = test::kFp16Tolerance * test::fp16_half_spacing(exact) +
                                 4e-6 * (std::fabs(normalized * (1.0 + s)) + std::fabs(h)) +
                                 center_error * inverse * std::fabs(1.0 + s);
            agreement.add(i, static_cast<double>(result[i]), exact, bound);
        }
    }
    expect_agreement(agreement, c.name);
}

struct WeightedCase {
    const char* name;
    std::int64_t rows;
    std::int64_t width;
    int distinct;  // modulation rows; with more than one, each token reads its own
    bool in_place;
    std::uint64_t seed;
};

// The FP16 values next to `value`, one step from it toward and away from zero.
std::array<double, 2> fp16_neighbors(double value) {
    const auto bits = std::bit_cast<std::uint16_t>(static_cast<_Float16>(value));
    const auto magnitude = static_cast<std::uint16_t>(bits & 0x7fffu);
    const auto sign = static_cast<std::uint16_t>(bits & 0x8000u);
    const auto toward = static_cast<std::uint16_t>(magnitude == 0 ? (0x8000u ^ sign) | 1u
                                                                  : sign | (magnitude - 1u));
    const auto away = static_cast<std::uint16_t>(sign | (magnitude + 1u));
    return {static_cast<double>(std::bit_cast<_Float16>(toward)),
            static_cast<double>(std::bit_cast<_Float16>(away))};
}

void check_weighted(runtime::Gpu& gpu, const WeightedCase& c) {
    const ltx2::Modulate modulate(gpu, static_cast<int>(c.width), Norm::rms_weighted);
    const auto count = static_cast<std::size_t>(c.rows * c.width);
    const std::vector<_Float16> x = test::normal_f16(count, 0.0f, 1.5f, c.seed);
    const std::vector<_Float16> weight =
        test::normal_f16(static_cast<std::size_t>(c.width), 1.0f, 0.2f, c.seed + 1);
    const std::int64_t stride = c.distinct > 1 ? c.width + 8 : 0;
    const std::size_t mod_count =
        static_cast<std::size_t>(std::max<std::int64_t>(stride, c.width)) *
        static_cast<std::size_t>(c.distinct);
    const std::vector<float> scale = normal_f32(mod_count, 0.0f, 0.3f, c.seed + 2);
    const std::vector<float> shift = normal_f32(mod_count, 0.0f, 0.5f, c.seed + 3);
    std::vector<std::uint32_t> token_rows(static_cast<std::size_t>(c.rows), 0);
    for (std::size_t t = 0; t < token_rows.size(); ++t) {
        token_rows[t] = static_cast<std::uint32_t>((t * 7) % static_cast<std::size_t>(c.distinct));
    }
    Buffer x_buffer = upload(gpu, x, "weighted modulate x");
    Buffer weight_buffer = upload(gpu, weight, "weighted modulate weight");
    Buffer scale_buffer = upload(gpu, scale, "weighted modulate scale");
    Buffer shift_buffer = upload(gpu, shift, "weighted modulate shift");
    Buffer rows_buffer = upload(gpu, token_rows, "weighted modulate token rows");
    Buffer out_buffer = test::nan_buffer(gpu, count, "weighted modulate out");
    const Buffer& destination = c.in_place ? x_buffer : out_buffer;
    const Modulation scale_rows{scale_buffer.gpu_address(), stride,
                                c.distinct > 1 ? rows_buffer.gpu_address() : 0};
    const Modulation shift_rows{shift_buffer.gpu_address(), stride, scale_rows.token_rows};
    const runtime::TensorView weight_view = runtime::view(weight_buffer, DType::f16, {c.width});
    constexpr float kEps = 1e-6f;
    runtime::CommandBuffer commands = gpu.begin(std::string("weighted modulate test: ") + c.name);
    modulate.encode(commands, runtime::view(x_buffer, DType::f16, {c.rows, c.width}),
                    runtime::view(destination, DType::f16, {c.rows, c.width}), scale_rows,
                    shift_rows, kEps, &weight_view);
    gpu.wait(gpu.commit(commands));
    const auto result = destination.bytes().values<_Float16>();

    // 0: the exact chain's bits; 1: a neighbor of its first rounding's; 2: neither.
    std::vector<std::uint8_t> verdicts(count, 2);
    test::parallel_for(static_cast<std::size_t>(c.rows), [&](std::size_t t) {
        const std::size_t row = t * static_cast<std::size_t>(c.width);
        double sum_squares = 0.0;
        for (std::int64_t n = 0; n < c.width; ++n) {
            const auto value = static_cast<double>(x[row + static_cast<std::size_t>(n)]);
            sum_squares += value * value;
        }
        const double inverse =
            1.0 / std::sqrt(sum_squares / static_cast<double>(c.width) + double{kEps});
        const std::size_t at = static_cast<std::size_t>(token_rows[t]) *
                               static_cast<std::size_t>(std::max<std::int64_t>(stride, 0));
        for (std::int64_t n = 0; n < c.width; ++n) {
            const std::size_t i = row + static_cast<std::size_t>(n);
            const auto j = at + static_cast<std::size_t>(n);
            const double scale1p = test::fp16(1.0 + test::fp16(scale[j]));
            const double shifted = test::fp16(shift[j]);
            const auto chain = [&](double normalized) {
                return test::fp16(test::fp16(normalized * scale1p) + shifted);
            };
            const double normalized =
                test::fp16(static_cast<double>(x[i]) * inverse * static_cast<double>(weight[n]));
            const auto got = static_cast<double>(result[i]);
            if (got == chain(normalized)) {
                verdicts[i] = 0;
            } else {
                for (const double neighbor : fp16_neighbors(normalized)) {
                    if (got == chain(neighbor)) {
                        verdicts[i] = 1;
                    }
                }
            }
        }
    });
    const auto neighbors = static_cast<std::size_t>(std::ranges::count(verdicts, 1));
    const auto unexplained = static_cast<std::size_t>(std::ranges::count(verdicts, 2));
    std::print("{}: {:d} of {:d} outputs the exact chain's, {:d} a neighbor's, {:d} neither\n",
               c.name, count - neighbors - unexplained, count, neighbors, unexplained);
    KINOMTL_EXPECT(unexplained == 0 && neighbors * 100 <= count,
                   std::string(c.name) +
                       ": every output is the FP16 chain from the norm or from a neighbor of its "
                       "first rounding, at most 1% the latter");
}

// The table's rows plus the embedding's from `first`, for every embedding row, exactly as F32
// adds them.
void check_table(runtime::Gpu& gpu, const ltx2::ModulationTable& table_kernel, DType dtype,
                 int first, ltx2::ModulationTable::Rows rows, const std::string& name) {
    constexpr std::int64_t kWidth = 96, kCount = 3, kRows = 2, kEmbeddingCount = 9;
    const std::vector<float> table = normal_f32(kCount * kWidth, 0.0f, 0.2f, 11);
    const std::vector<float> embedding_values =
        normal_f32(kRows * kEmbeddingCount * kWidth, 0.0f, 1.0f, 12);
    std::vector<_Float16> embedding_half(embedding_values.size());
    std::vector<double> embedding(embedding_values.size());
    for (std::size_t i = 0; i < embedding_values.size(); ++i) {
        embedding_half[i] = static_cast<_Float16>(embedding_values[i]);
        embedding[i] = dtype == DType::f16 ? static_cast<double>(embedding_half[i])
                                           : static_cast<double>(embedding_values[i]);
    }
    Buffer table_buffer = upload(gpu, table, "table");
    Buffer embedding_buffer = dtype == DType::f16 ? upload(gpu, embedding_half, "embedding")
                                                  : upload(gpu, embedding_values, "embedding");
    Buffer out_buffer = gpu.new_buffer(kRows * kCount * kWidth * 4, Storage::shared,
                                       Residency::activations, "modulation rows");
    std::ranges::fill(out_buffer.bytes().write().first(kRows * kCount * kWidth * 4),
                      std::byte{0xff});
    runtime::CommandBuffer commands = gpu.begin("modulation table test: " + name);
    table_kernel.encode(commands, runtime::view(table_buffer, DType::f32, {kCount, kWidth}),
                        runtime::view(embedding_buffer, dtype, {kRows, kEmbeddingCount, kWidth}),
                        first, runtime::view(out_buffer, DType::f32, {kRows, kCount, kWidth}),
                        rows);
    gpu.wait(gpu.commit(commands));
    const auto out = out_buffer.bytes().values<float>();
    std::size_t wrong = 0, first_wrong = 0;
    for (std::int64_t r = 0; r < kRows; ++r) {
        for (std::int64_t k = 0; k < kCount; ++k) {
            for (std::int64_t n = 0; n < kWidth; ++n) {
                const auto o = static_cast<std::size_t>((r * kCount + k) * kWidth + n);
                const std::int64_t added =
                    first + (rows == ltx2::ModulationTable::Rows::each ? k : 0);
                const float expected = table[static_cast<std::size_t>(k * kWidth + n)] +
                                       static_cast<float>(embedding[static_cast<std::size_t>(
                                           (r * kEmbeddingCount + added) * kWidth + n)]);
                if (out[o] != expected && wrong++ == 0) {
                    first_wrong = o;
                }
            }
        }
    }
    std::print("{}: {:d} of {:d} values wrong\n", name.c_str(), wrong,
               static_cast<long long>(kRows * kCount * kWidth));
    KINOMTL_EXPECT(wrong == 0, name + ": value " + std::to_string(first_wrong) +
                                   " is not the table row plus the embedding row");
}

struct GateCase {
    const char* name;
    std::int64_t tokens;
    int heads;
    int head_dim;
    float logit_stddev;
    bool in_place;
    std::uint64_t seed;
};

void check_gate(runtime::Gpu& gpu, const ltx2::HeadGate& gate, const GateCase& c) {
    const std::int64_t width = std::int64_t{c.heads} * c.head_dim;
    const auto count = static_cast<std::size_t>(c.tokens * width);
    const std::vector<_Float16> x = test::normal_f16(count, 0.0f, 1.0f, c.seed);
    const std::vector<_Float16> logits = test::normal_f16(
        static_cast<std::size_t>(c.tokens * c.heads), 0.0f, c.logit_stddev, c.seed + 1);
    Buffer x_buffer = upload(gpu, x, "gate x");
    Buffer logits_buffer = upload(gpu, logits, "gate logits");
    Buffer out_buffer =
        gpu.new_buffer(count * 2, Storage::shared, Residency::activations, "gate out");
    for (std::size_t index = 0; index < count; ++index) {
        out_buffer.bytes().store<_Float16>(index, test::fp16_nan());
    }
    const Buffer& destination = c.in_place ? x_buffer : out_buffer;
    runtime::CommandBuffer commands = gpu.begin(std::string("head gate test: ") + c.name);
    gate.encode(commands, runtime::view(x_buffer, DType::f16, {c.tokens, width}),
                runtime::view(logits_buffer, DType::f16, {c.tokens, c.heads}),
                runtime::view(destination, DType::f16, {c.tokens, width}), c.heads, c.head_dim);
    gpu.wait(gpu.commit(commands));
    const auto result = destination.bytes().values<_Float16>();
    BoundAgreement agreement;
    for (std::int64_t t = 0; t < c.tokens; ++t) {
        for (std::int64_t i = 0; i < width; ++i) {
            const auto index = static_cast<std::size_t>(t * width + i);
            const double logit =
                static_cast<double>(logits[static_cast<std::size_t>(t * c.heads + i / c.head_dim)]);
            const double exact = static_cast<double>(x[index]) * 2.0 / (1.0 + std::exp(-logit));
            const double bound =
                test::kFp16Tolerance * test::fp16_half_spacing(exact) + 1e-6 * std::fabs(exact);
            agreement.add(index, static_cast<double>(result[index]), exact, bound);
        }
    }
    expect_agreement(agreement, c.name);
}

void check_marker(runtime::Gpu& gpu, const ltx2::KeyframeMarker& marker, DType dtype) {
    constexpr std::int64_t kRows = 23, kWidth = 256;
    const std::string name =
        std::string("keyframe marker over ") + (dtype == DType::f32 ? "F32" : "F16") + " rows";
    // An embedding as small as LTX-2.5's (RMS 8e-4) on rows of unit scale.
    const std::vector<_Float16> embedding = test::normal_f16(kWidth, 0.0f, 1e-3f, 61);
    const std::vector<float> values =
        normal_f32(static_cast<std::size_t>(kRows * kWidth), 0.0f, 1.0f, 62);
    Buffer rows;
    if (dtype == DType::f32) {
        rows = upload(gpu, values, "marker rows");
    } else {
        std::vector<_Float16> half(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) {
            half[i] = static_cast<_Float16>(values[i]);
        }
        rows = upload(gpu, half, "marker rows");
    }
    const auto value = [&](std::size_t i) {
        return dtype == DType::f32 ? rows.bytes().load<float>(i)
                                   : static_cast<float>(rows.bytes().load<_Float16>(i));
    };
    std::vector<float> before(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        before[i] = value(i);
    }
    const Buffer embedding_buffer = upload(gpu, embedding, "marker embedding");
    const runtime::TensorView view = runtime::view(rows, dtype, {kRows, kWidth});
    const runtime::TensorView embedding_view =
        runtime::view(embedding_buffer, DType::f16, {kWidth});
    runtime::CommandBuffer commands = gpu.begin("keyframe marker test");
    marker.encode(commands, view, embedding_view, 0, 4, 15, 8);
    gpu.wait(gpu.commit(commands));
    bool exact = true;
    for (std::int64_t r = 0; r < kRows; ++r) {
        const bool marked = r < 4 || r >= 15;
        for (std::int64_t n = 0; n < kWidth; ++n) {
            const auto i = static_cast<std::size_t>(r * kWidth + n);
            float expected = before[i];
            if (marked) {
                const float sum =
                    before[i] + static_cast<float>(embedding[static_cast<std::size_t>(n)]);
                expected =
                    dtype == DType::f32 ? sum : static_cast<float>(static_cast<_Float16>(sum));
            }
            exact = exact && value(i) == expected;
        }
    }
    KINOMTL_EXPECT(exact, name +
                              ": the marked rows gain the embedding, the sum in F32, the "
                              "others unchanged, bit for bit");
    bool refused = false;
    try {
        runtime::CommandBuffer past = gpu.begin("keyframe marker test: refused");
        marker.encode(past, view, embedding_view, 0, 4, 20, 4);
    } catch (const Error&) {
        refused = true;
    }
    KINOMTL_EXPECT(refused, name + ": a run past the rows is refused");
}

void check_contract_refusals(runtime::Gpu& gpu, const ltx2::ModulationTable& table_kernel,
                             const ltx2::HeadGate& gate, const ltx2::KeyframeMarker& marker) {
    // All addresses belong to this small allocation. Even an unexpectedly accepted encode is
    // abandoned without submission; large counts below change metadata, never allocation size.
    const Buffer storage =
        gpu.new_buffer(4096, Storage::gpu_only, Residency::activations, "modulation contracts");
    const auto refused = [&](auto&& encode, std::string_view reason = {}) {
        auto commands = gpu.begin("modulation contract refusal");
        try {
            encode(commands);
        } catch (const Error& error) {
            return std::string_view(error.what()).find(reason) != std::string_view::npos;
        }
        return false;
    };

    using Rows = ltx2::ModulationTable::Rows;
    const auto table = runtime::view(storage, DType::f32, {2, 4}, 4);
    const auto table_output = runtime::view(storage, DType::f32, {1, 2, 4}, 260);
    for (const DType dtype : {DType::f16, DType::f32}) {
        const std::size_t alignment = dtype == DType::f16 ? 2 : 4;
        const auto embedding = runtime::view(storage, dtype, {1, 3, 4}, 128 + alignment);
        KINOMTL_EXPECT(!refused([&](auto& commands) {
            table_kernel.encode(commands, table, embedding, 1, table_output);
        }),
                       "table rows ending at the embedding boundary need only scalar alignment");
        KINOMTL_EXPECT(!refused([&](auto& commands) {
            table_kernel.encode(commands, table, embedding, 2, table_output, Rows::shared);
        }),
                       "shared table rows can use the final embedding row");
        const auto bad_table = runtime::view(storage, DType::f32, {2, 4}, 6);
        const auto bad_output = runtime::view(storage, DType::f32, {1, 2, 4}, 262);
        const auto bad_embedding =
            runtime::view(storage, dtype, {1, 3, 4}, 128 + alignment + alignment / 2);
        KINOMTL_EXPECT(refused([&](auto& commands) {
                           table_kernel.encode(commands, bad_table, embedding, 1, table_output);
                       }),
                       "a table address between float boundaries is refused");
        KINOMTL_EXPECT(refused([&](auto& commands) {
                           table_kernel.encode(commands, table, embedding, 1, bad_output);
                       }),
                       "a table output address between float boundaries is refused");
        KINOMTL_EXPECT(refused([&](auto& commands) {
                           table_kernel.encode(commands, table, bad_embedding, 1, table_output);
                       }),
                       "an embedding address between scalar boundaries is refused");
        for (const Rows rows : {Rows::each, Rows::shared}) {
            for (const int first :
                 {-1, rows == Rows::each ? 2 : 3, std::numeric_limits<int>::max()}) {
                KINOMTL_EXPECT(refused([&](auto& commands) {
                                   table_kernel.encode(commands, table, embedding, first,
                                                       table_output, rows);
                               }),
                               "table first/count ranges outside the embedding are refused");
            }
        }
    }

    const auto input = runtime::view(storage, DType::f16, {2, 8}, 8);
    const auto output = runtime::view(storage, DType::f16, {2, 8}, 264);
    auto logits = runtime::view(storage, DType::f16, {2, 4}, 514);
    logits.shape[1] = 2;  // Two heads in rows padded to four halves, aligned to two bytes.
    KINOMTL_EXPECT(
        !refused([&](auto& commands) { gate.encode(commands, input, logits, output, 2, 4); }),
        "half-aligned padded logits remain valid");
    auto bad_logits = runtime::view(storage, DType::f16, {2, 4}, 515);
    bad_logits.shape[1] = 2;
    KINOMTL_EXPECT(
        refused([&](auto& commands) { gate.encode(commands, input, bad_logits, output, 2, 4); }),
        "logits between half boundaries are refused");
    bad_logits = logits;
    bad_logits.strides[1] = 2;
    KINOMTL_EXPECT(
        refused([&](auto& commands) { gate.encode(commands, input, bad_logits, output, 2, 4); }),
        "padded logit rows still require unit column stride");
    bad_logits = logits;
    bad_logits.strides[0] = 1;
    KINOMTL_EXPECT(
        refused([&](auto& commands) { gate.encode(commands, input, bad_logits, output, 2, 4); }),
        "logit rows cannot overlap their heads");

    constexpr int kHeads = 65536, kHeadDim = 262144;
    constexpr std::int64_t kWide = std::int64_t{kHeads} * kHeadDim;
    auto wide_input = input;
    auto wide_output = output;
    for (auto* rows : {&wide_input, &wide_output}) {
        rows->shape = {1, kWide};
        rows->strides = {kWide, 1};
    }
    auto wide_logits = logits;
    wide_logits.shape = {1, kHeads};
    wide_logits.strides = {kHeads, 1};
    KINOMTL_EXPECT(refused(
                       [&](auto& commands) {
                           gate.encode(commands, wide_input, wide_logits, wide_output, kHeads,
                                       kHeadDim);
                       },
                       "the head vectors"),
                   "a head-vector count of 2^32 is refused before narrowing or grid division");

    const auto marker_embedding = runtime::view(storage, DType::f16, {4}, 520);
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr std::array<std::array<std::int64_t, 2>, 7> kBadRanges = {
        {{-1, 1}, {0, -1}, {4, 1}, {5, 0}, {1, kMax}, {kMax, 1}, {kMax, kMax}}};
    for (const DType dtype : {DType::f16, DType::f32}) {
        const auto rows = runtime::view(storage, dtype, {4, 4}, dtype == DType::f16 ? 8 : 16);
        KINOMTL_EXPECT(!refused([&](auto& commands) {
            marker.encode(commands, rows, marker_embedding, 0, 1, 3, 1);
        }),
                       "both marker ranges may touch the activation boundaries");
        KINOMTL_EXPECT(!refused([&](auto& commands) {
            marker.encode(commands, rows, marker_embedding, 4, 0, 4, 0);
        }),
                       "empty marker ranges can begin at the end of the activation");
        for (const auto& range : kBadRanges) {
            KINOMTL_EXPECT(refused([&](auto& commands) {
                               marker.encode(commands, rows, marker_embedding, range[0], range[1],
                                             0, 0);
                           }),
                           "the first marker range is checked without signed addition");
            KINOMTL_EXPECT(refused([&](auto& commands) {
                               marker.encode(commands, rows, marker_embedding, 0, 0, range[0],
                                             range[1]);
                           }),
                           "the second marker range is checked without signed addition");
        }
        auto many_rows = rows;
        constexpr std::int64_t kHalf = std::int64_t{1} << 31;
        many_rows.shape[0] = 2 * kHalf;
        KINOMTL_EXPECT(refused(
                           [&](auto& commands) {
                               marker.encode(commands, many_rows, marker_embedding, 0, kHalf, kHalf,
                                             kHalf);
                           },
                           "the combined marker rows"),
                       "two individually admitted ranges cannot wrap their combined row count");
    }
}

}  // namespace

int main() {
    return kinomtl::test::run("modulation", [] {
        runtime::Gpu gpu;
        // AdaLN at the video width, one modulation row; then per-token rows at the audio width.
        check_modulate(
            gpu, {"AdaLN, video width, one row", 37, 4096, Norm::rms, 1, 0.0f, 3.0f, false, 41});
        check_modulate(gpu, {"AdaLN, audio width, a row per token, in place", 37, 2048, Norm::rms,
                             3, 0.0f, 3.0f, true, 42});
        // Inputs whose mean square is about eps, so eps must enter the root.
        check_modulate(gpu, {"AdaLN, eps comparable to the mean square", 5, 64, Norm::rms, 1, 0.0f,
                             1e-3f, false, 43});
        // The text context: modulation without the norm, per-token rows.
        check_modulate(
            gpu, {"modulation without the norm", 21, 4096, Norm::none, 2, 0.0f, 2.0f, false, 44});
        // The output head: LayerNorm about a mean far from zero, at both widths.
        check_modulate(gpu, {"LayerNorm, video width, mean far from zero", 37, 4096, Norm::layer, 1,
                             40.0f, 2.0f, false, 45});
        check_modulate(gpu, {"LayerNorm, audio width, a row per token, in place", 37, 2048,
                             Norm::layer, 3, -3.0f, 1.0f, true, 46});
        // A variance about eps, so eps must enter the root.
        check_modulate(gpu, {"LayerNorm, eps comparable to the variance", 5, 64, Norm::layer, 1,
                             0.5f, 1e-3f, false, 47});
        // F32 rows, the transformer's F32 hidden states, where FP16's spacing is 0.25.
        check_modulate(gpu, {"AdaLN over F32 rows, video width", 37, 4096, Norm::rms, 1, 300.0f,
                             30.0f, false, 48, DType::f32});
        check_modulate(gpu, {"LayerNorm over F32 rows, audio width, a row per token", 37, 2048,
                             Norm::layer, 3, -300.0f, 30.0f, false, 49, DType::f32});

        // Rows of up to 1,024 features take a simdgroup each: modulation at the widest of them.
        check_modulate(gpu, {"LayerNorm, 1,024 features, a row per token", 19, 1024, Norm::layer, 2,
                             1.0f, 2.0f, false, 50});

        // The diffusion decoder's AdaLN: its stage-5 width, one modulation row, then the
        // widths a simdgroup takes and one a threadgroup takes.
        check_weighted(gpu, {"weighted AdaLN, 256 features", 75, 256, 1, false, 71});
        check_weighted(gpu, {"weighted AdaLN, 256 features, in place", 9, 256, 1, true, 72});
        check_weighted(gpu,
                       {"weighted AdaLN, 128 features, a row per token", 17, 128, 3, false, 73});
        check_weighted(gpu, {"weighted AdaLN, 96 features", 13, 96, 1, false, 74});
        check_weighted(gpu, {"weighted AdaLN, 512 features", 23, 512, 1, false, 75});
        check_weighted(gpu, {"weighted AdaLN, 1,024 features", 11, 1024, 1, false, 76});
        check_weighted(
            gpu, {"weighted AdaLN, 2,048 features, a threadgroup a row", 7, 2048, 1, false, 77});
        const ltx2::Modulate weighted(gpu, 256, Norm::rms_weighted);
        const ltx2::Modulate plain(gpu, 256, Norm::rms);
        const Buffer storage = gpu.new_buffer(4096, Storage::gpu_only, Residency::activations,
                                              "weighted modulate refusals");
        const auto rows = runtime::view(storage, DType::f16, {2, 256}, 0);
        const auto weight_view = runtime::view(storage, DType::f16, {256}, 1024);
        const Modulation row{storage.gpu_address() + 2048, 0, 0};
        KINOMTL_EXPECT(test::refused([&] {
                           auto commands = gpu.begin("weighted modulate refusal");
                           weighted.encode(commands, rows, rows, row, row, 1e-6f);
                       }) &&
                           test::refused([&] {
                               auto commands = gpu.begin("weighted modulate refusal");
                               plain.encode(commands, rows, rows, row, row, 1e-6f, &weight_view);
                           }),
                       "the weighted norm needs its weight, and no other norm takes one");

        const ltx2::ModulationTable table(gpu);
        using Rows = ltx2::ModulationTable::Rows;
        check_table(gpu, table, DType::f32, 0, Rows::each,
                    "modulation rows from F32 embedding rows");
        check_table(gpu, table, DType::f16, 3, Rows::each,
                    "modulation rows from F16 embedding rows 3 to 5");
        // The output head: both table rows plus the one embedded timestep row.
        check_table(gpu, table, DType::f16, 4, Rows::shared,
                    "modulation rows all from F16 embedding row 4");

        const ltx2::HeadGate gate(gpu);
        check_gate(gpu, gate, {"head gate, 32 heads of 128", 19, 32, 128, 2.0f, false, 51});
        check_gate(gpu, gate,
                   {"head gate, 32 heads of 64, saturating logits, in place", 19, 32, 64, 12.0f,
                    true, 52});

        const ltx2::KeyframeMarker marker(gpu);
        check_marker(gpu, marker, DType::f32);
        check_marker(gpu, marker, DType::f16);
        check_contract_refusals(gpu, table, gate, marker);
    });
}
