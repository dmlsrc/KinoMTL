// The product kernels (product.hpp) on the GPU against CPU loops in double: raw products as the
// bandwidth extension's spectrum and mel projection run them, with overlapping windows, groups and
// a log epilogue; and a linear layer's products as the transformer runs them, FP16 with the
// checkpoint's transposed weights or [K][N] ones, tanh GELU, gates and a residual in place. Every
// shape leaves partial tiles in rows, columns and depth. Nothing writes an output's guard rows.
// Weight copies, straight and transposed, from BF16, F16 and F32 into F16 and F32, each element
// the source's as a float rounded once, bit for bit. F8 weights, E4M3 and E5M2, rearranged into F16
// both ways from every byte, and copied into F16 and F32 both ways: each decoded exactly, times its
// scale in FP32, rounded once to F16 (and so widened into F32), bit for bit, NaN as NaN, past
// FP16's range as infinity, at an FP8 file's smallest, median and largest weight scales and
// others; and kept in F32, refused.
#include "engine/kernels/product.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "engine/kernels/product.h"
#include "engine/kernels/values.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/engine/kernels/product_signals.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace {

using namespace kinomtl;
using namespace kinomtl::test;
using kernels::ProductKernels;
using kernels::ValueKernels;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Signal;
using runtime::Storage;
using runtime::TensorView;

// The bandwidth extension's spectrum and mel projection as raw products: a one-channel signal per
// group read in overlapping windows (rows `hop` samples apart, `window` long, starting `lead`
// samples early into zeros), and a projection of two groups' rows into column blocks of one
// output, through log(max(x, 1e-5)).
void check_framed_products(runtime::Gpu& gpu, const ProductKernels& kernels) {
    constexpr std::int64_t kSamples = 400, kHop = 8, kWindow = 40, kLead = kWindow - kHop;
    constexpr std::int64_t kBins = 34, kFrames = kSamples / kHop, kChannels = 2;
    constexpr std::int64_t kStride = kSamples + kLead + 8;  // a channel's row, its zeros included
    std::mt19937_64 generator(41);
    std::normal_distribution<float> normal(0.0f, 0.5f);
    Buffer samples =
        gpu.new_buffer(kChannels * kStride * 4, Storage::shared, Residency::activations, "samples");
    std::vector<double> x(kChannels * kSamples);
    for (std::int64_t index = 0; index < kChannels * kStride; ++index) {
        samples.bytes().store<float>(index, 0.0f);
    }
    for (std::int64_t c = 0; c < kChannels; ++c) {
        for (std::int64_t s = 0; s < kSamples; ++s) {
            const float value = normal(generator);
            samples.bytes().store<float>(c * kStride + kLead + s, value);
            x[static_cast<std::size_t>(c * kSamples + s)] = value;
        }
    }
    // The basis, [bins][window] as the checkpoint stores it, read transposed by a weight layout.
    const Weight basis = make_weight(gpu, kBins * kWindow, 0.2f, DType::f32, 42);
    kernels::WeightLayout layout;
    layout.depth = kWindow;
    layout.columns = kBins;
    layout.stride_n = kWindow;
    layout.stride_k = 1;
    layout.stride_j = 0;
    layout.slot_taps = {0};
    const kernels::ProductWeights basis_weights(
        gpu, kernels, runtime::view(basis.buffer, DType::bf16, {kBins, kWindow}), layout,
        DType::f32, nullptr, "basis");
    const std::uint64_t spectrum_bytes = kChannels * kFrames * kBins * 4;
    Buffer spectrum =
        gpu.new_buffer(spectrum_bytes, Storage::shared, Residency::activations, "spectrum");
    for (std::int64_t index = 0; index < kChannels * kFrames * kBins; ++index) {
        spectrum.bytes().store<std::uint32_t>(index, kFloatNan);
    }
    runtime::CommandBuffer prep = gpu.begin("prepare basis");
    basis_weights.prepare(prep);
    gpu.commit(prep);
    const kernels::product::Group groups[] = {{0, 1, 0, 0}, {1, 1, kFrames * kBins, 0}};
    const kernels::product::Tap taps[] = {{0, 0}, {static_cast<int>(kStride), 0}};
    kernels::ProductCall call;
    call.a = samples.gpu_address();
    call.b = basis_weights.address();
    call.c = spectrum.gpu_address();
    call.rows = kFrames;
    call.columns = kBins;
    call.depth = kWindow;
    call.a_row_stride = kHop;
    call.c_row_stride = kBins;
    call.groups = groups;
    call.taps = taps;
    runtime::CommandBuffer commands = gpu.begin("framed product");
    kernels::encode_product(kernels, commands, call);

    // The projection of each group's [frames][bins] rows into columns [g * 6, g * 6 + 6) of one
    // [frames][12] output, through the log.
    constexpr std::int64_t kMel = 6;
    const Weight mel = make_weight(gpu, kMel * kBins, 0.3f, DType::f32, 43);
    kernels::WeightLayout mel_layout;
    mel_layout.depth = kBins;
    mel_layout.columns = kMel;
    mel_layout.stride_n = kBins;
    mel_layout.stride_k = 1;
    mel_layout.slot_taps = {0};
    const kernels::ProductWeights mel_weights(gpu, kernels,
                                              runtime::view(mel.buffer, DType::bf16, {kMel, kBins}),
                                              mel_layout, DType::f32, nullptr, "mel basis");
    HostSignal projected =
        make_signal(gpu, DType::f32, kFrames, kChannels * kMel, 1, 1.0f, 0, true);
    mel_weights.prepare(commands);
    const kernels::product::Group mel_groups[] = {{0, 1, 0, 0}, {1, 1, kMel, 0}};
    const kernels::product::Tap mel_taps[] = {{0, 0}, {static_cast<int>(kFrames * kBins), 0}};
    kernels::ProductCall project;
    project.a = spectrum.gpu_address();
    project.b = mel_weights.address();
    project.c = projected.signal.address;
    project.rows = kFrames;
    project.columns = kMel;
    project.depth = kBins;
    project.a_row_stride = kBins;
    project.c_row_stride = kChannels * kMel;
    project.groups = mel_groups;
    project.taps = mel_taps;
    project.epilogue.log = true;
    kernels::encode_product(kernels, commands, project);
    gpu.wait(gpu.commit(commands));

    std::vector<double> exact_spectrum(static_cast<std::size_t>(kChannels * kFrames * kBins));
    std::vector<double> spectrum_magnitude(exact_spectrum.size());
    for (std::int64_t c = 0; c < kChannels; ++c) {
        for (std::int64_t f = 0; f < kFrames; ++f) {
            for (std::int64_t n = 0; n < kBins; ++n) {
                double sum = 0.0, magnitude = 0.0;
                for (std::int64_t k = 0; k < kWindow; ++k) {
                    const std::int64_t s = f * kHop - kLead + k;
                    const double sample =
                        s < 0 ? 0.0 : x[static_cast<std::size_t>(c * kSamples + s)];
                    const double term =
                        sample * basis.read[static_cast<std::size_t>(n * kWindow + k)];
                    sum += term;
                    magnitude += std::fabs(term);
                }
                const auto index = static_cast<std::size_t>((c * kFrames + f) * kBins + n);
                exact_spectrum[index] = sum;
                spectrum_magnitude[index] = magnitude;
            }
        }
    }
    Signal spectrum_rows;
    spectrum_rows.dtype = DType::f32;
    spectrum_rows.length = kChannels * kFrames;
    spectrum_rows.channels = kBins;
    spectrum_rows.host = spectrum.bytes();
    expect_close("framed product, overlapping windows, two groups", spectrum_rows, spectrum,
                 exact_spectrum, spectrum_magnitude);

    // The projection of the GPU's spectrum, so only its own error counts.
    std::vector<double> exact_log(static_cast<std::size_t>(kFrames * kChannels * kMel));
    std::vector<double> log_bound(exact_log.size());
    const auto gpu_spectrum = spectrum.bytes().values<float>();
    for (std::int64_t c = 0; c < kChannels; ++c) {
        for (std::int64_t f = 0; f < kFrames; ++f) {
            for (std::int64_t m = 0; m < kMel; ++m) {
                double sum = 0.0, magnitude = 0.0;
                for (std::int64_t k = 0; k < kBins; ++k) {
                    const double term =
                        static_cast<double>(gpu_spectrum[(c * kFrames + f) * kBins + k]) *
                        mel.read[static_cast<std::size_t>(m * kBins + k)];
                    sum += term;
                    magnitude += std::fabs(term);
                }
                const double clamped = std::max(sum, 1e-5);
                const auto index = static_cast<std::size_t>(f * kChannels * kMel + c * kMel + m);
                exact_log[index] = std::log(clamped);
                // A sum's error d moves its log by about d / max(sum, floor); expect_close adds
                // the rounding of the log itself.
                log_bound[index] = magnitude / clamped + 4.0;
            }
        }
    }
    expect_close("projection into column blocks through the log", projected.signal,
                 projected.buffer, exact_log, log_bound);
}

// A linear layer's product as the transformer runs it: FP16 rows by an FP16 weight, B as [K][N]
// or as the checkpoint's [N][K], into FP16 with a bias, then optionally tanh GELU, a gate (one row
// of factors for every output row, or one row per output row) and the output itself as a residual.
struct LinearCase {
    const char* name;
    std::int64_t rows;
    std::int64_t depth;
    std::int64_t columns;
    bool transposed;
    bool gelu;
    int gate;       // 0: none; 1: one row of factors for all output rows; 2: one row per output row
    bool residual;  // the output in place
    std::uint64_t seed;
};

void check_linear(runtime::Gpu& gpu, const ProductKernels& kernels, const LinearCase& c) {
    const HostSignal input = make_signal(gpu, DType::f16, c.rows, c.depth, 0, 1.0f, c.seed);
    const auto weight_count = static_cast<std::size_t>(c.depth * c.columns);
    Buffer weight = gpu.new_buffer(weight_count * 2, Storage::shared, Residency::weights, "weight");
    std::vector<double> w(weight_count);  // w[n * K + k], whatever the layout
    std::mt19937_64 generator(c.seed + 100);
    std::normal_distribution<float> normal(0.0f, 1.0f / std::sqrt(static_cast<float>(c.depth)));
    for (std::int64_t n = 0; n < c.columns; ++n) {
        for (std::int64_t k = 0; k < c.depth; ++k) {
            const auto half = static_cast<_Float16>(normal(generator));
            w[static_cast<std::size_t>(n * c.depth + k)] = static_cast<double>(half);
            weight.bytes().store<_Float16>(c.transposed ? n * c.depth + k : k * c.columns + n,
                                           half);
        }
    }
    Buffer bias = gpu.new_buffer(static_cast<std::size_t>(c.columns) * 4, Storage::shared,
                                 Residency::weights, "bias");
    std::normal_distribution<float> small(0.0f, 0.3f);
    for (std::int64_t n = 0; n < c.columns; ++n) {
        bias.bytes().store<float>(n, small(generator));
    }
    const std::int64_t gate_rows = c.gate == 2 ? c.rows : 1;
    Buffer gate = gpu.new_buffer(static_cast<std::size_t>(gate_rows * c.columns) * 4,
                                 Storage::shared, Residency::activations, "gate");
    for (std::int64_t i = 0; i < gate_rows * c.columns; ++i) {
        gate.bytes().store<float>(i, small(generator));
    }
    HostSignal output = make_signal(gpu, DType::f16, c.rows, c.columns, 0, 1.0f, 0, true);
    if (c.residual) {
        fill_rows(output, 1.0f, c.seed + 200);
    }
    const std::vector<double> residual = output.values;

    const kernels::product::Group group{0, 1, 0, 0};
    const kernels::product::Tap tap{0, 0};
    kernels::ProductCall call;
    call.a_dtype = DType::f16;
    call.b_dtype = DType::f16;
    call.c_dtype = DType::f16;
    call.a = input.signal.address;
    call.b = weight.gpu_address();
    call.c = output.signal.address;
    call.bias = bias.gpu_address();
    call.residual = c.residual ? output.signal.address : 0;
    call.gate = c.gate != 0 ? gate.gpu_address() : 0;
    call.rows = c.rows;
    call.columns = c.columns;
    call.depth = c.depth;
    call.a_row_stride = c.depth;
    call.c_row_stride = c.columns;
    call.gate_row_stride = c.gate == 2 ? c.columns : 0;
    call.transposed_b = c.transposed;
    call.groups = std::span(&group, 1);
    call.taps = std::span(&tap, 1);
    call.epilogue = {
        .bias = true, .gelu = c.gelu, .gate = c.gate != 0, .residuals = c.residual ? 1 : 0};
    runtime::CommandBuffer commands = gpu.begin("linear");
    kernels::encode_product(kernels, commands, call);
    gpu.wait(gpu.commit(commands));

    // The exact result, and a bound in units of the sum's tolerance: GELU's slope (at most 1.2)
    // carries the sum's error through, its fast tanh adds at most 1e-5 of |x| / 2, and a gate
    // scales the error with its factor.
    std::vector<double> exact(static_cast<std::size_t>(c.rows * c.columns));
    std::vector<double> magnitude(exact.size());
    const auto gates = gate.bytes().values<float>();
    for (std::int64_t u = 0; u < c.rows; ++u) {
        for (std::int64_t n = 0; n < c.columns; ++n) {
            double sum = 0.0, terms = 0.0;
            for (std::int64_t k = 0; k < c.depth; ++k) {
                const double term = input.values[static_cast<std::size_t>(u * c.depth + k)] *
                                    w[static_cast<std::size_t>(n * c.depth + k)];
                sum += term;
                terms += std::fabs(term);
            }
            double value = sum + static_cast<double>(bias.bytes().load<float>(n));
            double error = terms;
            if (c.gelu) {
                error = 1.2 * terms + 0.5e-5 * std::fabs(value) / kSumTolerance;
                value = gelu_tanh(value);
            }
            if (c.gate != 0) {
                const double factor =
                    static_cast<double>(gates[(c.gate == 2 ? u * c.columns : 0) + n]);
                value *= factor;
                error *= std::fabs(factor);
            }
            const auto index = static_cast<std::size_t>(u * c.columns + n);
            if (c.residual) {
                value += residual[index];
            }
            exact[index] = value;
            magnitude[index] = error;
        }
    }
    expect_close(c.name, output.signal, output.buffer, exact, magnitude);
}

using test::thrown;

void check_product_refusals(runtime::Gpu& gpu, const ProductKernels& kernels) {
    using kernels::ProductCall;
    const Buffer storage =
        gpu.new_buffer(512, Storage::gpu_only, Residency::activations, "product refusal storage");
    const std::array groups{kernels::product::Group{0, 1, 0, 0}};
    const std::array taps{kernels::product::Tap{0, 0}};
    ProductCall valid;
    valid.rows = 2;
    valid.columns = 2;
    valid.depth = 2;
    valid.a_row_stride = 2;
    valid.c_row_stride = 2;
    valid.groups = groups;
    valid.taps = taps;
    valid.bias = storage.gpu_address() + 196;
    valid.gate = storage.gpu_address() + 388;
    valid.epilogue = {.bias = true, .gate = true, .residuals = 2};
    const auto encode = [&](const ProductCall& call) {
        return thrown([&] {
            // These commands are never submitted, even if a malformed call is accepted.
            runtime::CommandBuffer commands = gpu.begin("product refusal");
            kernels::encode_product(kernels, commands, call);
        });
    };
    struct Operand {
        const char* name;
        std::uint64_t ProductCall::* address;
    };
    constexpr std::array operands{Operand{"A", &ProductCall::a},
                                  Operand{"B", &ProductCall::b},
                                  Operand{"C", &ProductCall::c},
                                  Operand{"bias", &ProductCall::bias},
                                  Operand{"gate", &ProductCall::gate},
                                  Operand{"residual", &ProductCall::residual},
                                  Operand{"second residual", &ProductCall::residual2}};
    for (const DType dtype : {DType::f16, DType::f32}) {
        valid.a_dtype = valid.b_dtype = valid.c_dtype = dtype;
        const auto alignment = runtime::dtype_size(dtype);
        valid.a = storage.gpu_address() + alignment;
        valid.b = storage.gpu_address() + 64 + alignment;
        valid.c = storage.gpu_address() + 128 + alignment;
        valid.residual = storage.gpu_address() + 256 + alignment;
        valid.residual2 = storage.gpu_address() + 320 + alignment;
        KINOMTL_EXPECT(encode(valid) == "none",
                       "product operands are admitted at their scalar alignment");
        for (const auto& operand : operands) {
            auto bad = valid;
            ++(bad.*operand.address);
            KINOMTL_EXPECT(encode(bad).contains("alignment"),
                           std::string(operand.name) + " must retain its scalar alignment");
        }
    }
    for (const kernels::product::Group bad_group :
         {kernels::product::Group{1, 1, 0, 0},
          kernels::product::Group{std::numeric_limits<std::uint32_t>::max(), 2, 0, 0}}) {
        auto bad = valid;
        const std::array bad_groups{bad_group};
        bad.groups = bad_groups;
        KINOMTL_EXPECT(encode(bad).contains("taps"),
                       "a past-end or wrapping tap span cannot address the tap table");
    }
    for (auto extent : {&ProductCall::rows, &ProductCall::columns, &ProductCall::depth}) {
        auto bad = valid;
        bad.*extent = std::numeric_limits<std::int64_t>::max();
        KINOMTL_EXPECT(encode(bad).contains("32-bit range"),
                       "a huge matrix extent is refused before adding a tile width");
    }
    auto bad = valid;
    bad.rows = bad.columns = bad.c_row_stride = std::int64_t{1} << 21;
    KINOMTL_EXPECT(encode(bad).contains("tile grid"),
                   "a tile grid that overflows its signed linear index is refused");
    bad = valid;
    bad.a_row_stride = -1;
    KINOMTL_EXPECT(encode(bad) != "none", "a negative A row stride is refused");
}

void check_guard_refusals(runtime::Gpu& gpu, const ValueKernels& values) {
    const Buffer storage =
        gpu.new_buffer(20, Storage::gpu_only, Residency::activations, "guard refusal storage");
    const Signal valid = Signal::in(storage, DType::f16, 3, 2, 1);
    const auto encode = [&](const Signal& signal) {
        return thrown([&] {
            // No submission: invalid addresses remain integer metadata in an unexecuted command.
            runtime::CommandBuffer commands = gpu.begin("guard refusal");
            kernels::encode_clear_guards(values, commands, signal);
        });
    };
    KINOMTL_EXPECT(encode(valid) == "none" && encode(Signal{}) == "none",
                   "whole-word guards and a no-guard empty signal are admitted");
    auto bad = valid;
    bad.address += 2;
    KINOMTL_EXPECT(encode(bad).contains("32-bit words"),
                   "half-aligned guards still require word-aligned addresses");
    bad = Signal::in(storage, DType::f16, 3, 1, 2);
    KINOMTL_EXPECT(encode(bad).contains("32-bit words"),
                   "the trailing guard must begin at a whole-word boundary");
    bad = valid;
    bad.channels = 1;
    bad.length = 2;
    KINOMTL_EXPECT(encode(bad).contains("32-bit words"),
                   "each guard must occupy a whole number of words");
    bad = valid;
    bad.guard = std::numeric_limits<std::int64_t>::max();
    KINOMTL_EXPECT(encode(bad).contains("signal guard bytes"),
                   "guard byte multiplication is checked before computing an address");
    bad = valid;
    bad.length = std::numeric_limits<std::int64_t>::max();
    KINOMTL_EXPECT(encode(bad).contains("signal row bytes"),
                   "row byte multiplication is checked before computing a trailing guard");
    bad = valid;
    bad.guard = -1;
    KINOMTL_EXPECT(encode(bad) != "none", "negative guard rows are refused");
    bad = valid;
    bad.guard = 2;
    bad.address = 4;
    KINOMTL_EXPECT(encode(bad).contains("wrap"), "the leading guard cannot underflow its address");
    for (const auto address : {std::numeric_limits<std::uint64_t>::max() - 3,
                               std::numeric_limits<std::uint64_t>::max() - 15}) {
        bad = valid;
        bad.address = address;
        KINOMTL_EXPECT(encode(bad).contains("wrap"),
                       "neither the trailing guard start nor its end can wrap around");
    }
    const Buffer short_storage =
        gpu.new_buffer(19, Storage::gpu_only, Residency::activations, "short guard storage");
    KINOMTL_EXPECT(thrown([&] { Signal::in(short_storage, DType::f16, 3, 2, 1); }) != "none",
                   "the Signal factory includes both guards in its GPU-only buffer bound");
    KINOMTL_EXPECT(thrown([&] {
                       Signal::in(storage, DType::f32, std::numeric_limits<std::int64_t>::max(), 1,
                                  1);
                   }).contains("overflows"),
                   "a signal extent is checked before any allocation or span is made");
}

void check_weight_refusals(runtime::Gpu& gpu, const ProductKernels& kernels) {
    const Buffer storage =
        gpu.new_buffer(32, Storage::gpu_only, Residency::weights, "weight refusal storage");
    kernels::WeightLayout layout;
    layout.depth = 2;
    layout.columns = 2;
    layout.stride_n = 2;
    layout.stride_k = 1;
    layout.slot_taps = {-1, 0};
    const auto gather = [&](const TensorView& source, const kernels::WeightLayout& candidate) {
        return thrown([&] {
            const kernels::ProductWeights weights(gpu, kernels, source, candidate, DType::f16,
                                                  nullptr, "weight admission");
        });
    };
    for (const DType dtype : {DType::f16, DType::f32}) {
        const auto source = runtime::view(storage, dtype, {2, 2}, runtime::dtype_size(dtype));
        const kernels::ProductWeights weights(gpu, kernels, source, layout, DType::f16, nullptr,
                                              "exact gathered weight");
        KINOMTL_EXPECT(
            weights.bytes() == 16 && weights.slot_offset(0) == 0 && weights.slot_offset(1) == 4,
            "a gather ending at the source's last element has two complete slots");
        KINOMTL_EXPECT(thrown([&] { weights.slot_offset(2); }) != "none",
                       "a slot beyond the prepared matrices is refused");
        auto unaligned = source;
        ++unaligned.address;
        KINOMTL_EXPECT(gather(unaligned, layout).contains("alignment"),
                       "a gathered weight's source keeps its scalar alignment");
    }
    const auto source = runtime::view(storage, DType::f16, {2, 2});
    auto bad = layout;
    bad.stride_n = 3;
    KINOMTL_EXPECT(gather(source, bad).contains("past the weight"),
                   "one gathered element past the source is refused");
    bad = layout;
    bad.stride_n = -1;
    KINOMTL_EXPECT(gather(source, bad) != "none", "a negative weight stride is refused");
    bad = layout;
    bad.columns = 3;
    bad.stride_n = std::numeric_limits<std::int64_t>::max();
    KINOMTL_EXPECT(gather(source, bad).contains("weight column offset"),
                   "a gathered column offset is checked before multiplication");
    bad = layout;
    bad.stride_n = std::numeric_limits<std::int64_t>::max() - 1;
    bad.stride_k = 2;
    KINOMTL_EXPECT(gather(source, bad).contains("last gathered weight"),
                   "gathered source offsets cannot wrap when added");
    bad = layout;
    bad.input_order = {0, std::numeric_limits<std::uint32_t>::max()};
    KINOMTL_EXPECT(gather(source, bad).contains("past the weight"),
                   "every gathered input channel must remain inside the source");
    bad = layout;
    bad.slot_taps = {std::numeric_limits<int>::max()};
    bad.stride_j = std::numeric_limits<std::int64_t>::max();
    KINOMTL_EXPECT(gather(source, bad).contains("weight tap offset"),
                   "a gathered tap offset is checked before multiplication");
    bad = layout;
    bad.depth = bad.columns = 1;
    bad.stride_n = std::int64_t{std::numeric_limits<std::uint32_t>::max()} + 1;
    KINOMTL_EXPECT(gather(source, bad).contains("weight column stride"),
                   "even an unused gather stride must fit the kernel's parameter");
}

// encode_weight_copy from each source type into each weight type, straight and transposed: every
// element the source's as a float, rounded once into the destination's type, bit for bit, the
// FP16 overflow to infinity included. 72 x 100 leaves partial 32 x 32 tiles both ways.
void check_weight_copies(runtime::Gpu& gpu, const ProductKernels& kernels) {
    constexpr std::int64_t kRows = 72, kColumns = 100;
    constexpr auto kCount = static_cast<std::size_t>(kRows * kColumns);
    std::mt19937_64 generator(71);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> drawn(kCount);
    for (std::size_t i = 0; i < kCount; ++i) {
        const float value = normal(generator);
        // Clear of FP16's subnormals; every 97th past its largest finite value.
        drawn[i] = (std::fabs(value) < 1e-3f ? 0.5f : value) * (i % 97 == 0 ? 1e5f : 1.0f);
    }
    for (const DType from : {DType::bf16, DType::f16, DType::f32}) {
        Buffer source = gpu.new_buffer(kCount * runtime::dtype_size(from), Storage::shared,
                                       Residency::activations, "weight copy source");
        std::vector<float> values(kCount);
        for (std::size_t i = 0; i < kCount; ++i) {
            if (from == DType::bf16) {
                const std::uint16_t bits = to_bf16(drawn[i]);
                source.bytes().store<std::uint16_t>(i, bits);
                values[i] = static_cast<float>(from_bf16(bits));
            } else if (from == DType::f16) {
                const auto half = static_cast<_Float16>(std::clamp(drawn[i], -6e4f, 6e4f));
                source.bytes().store<_Float16>(i, half);
                values[i] = static_cast<float>(half);
            } else {
                source.bytes().store<float>(i, drawn[i]);
                values[i] = drawn[i];
            }
        }
        for (const DType to : {DType::f16, DType::f32}) {
            for (const bool transpose : {false, true}) {
                Buffer copy = gpu.new_buffer(kCount * runtime::dtype_size(to), Storage::shared,
                                             Residency::activations, "weight copy");
                const TensorView from_view = runtime::view(source, from, {kRows, kColumns});
                const TensorView to_view = transpose ? runtime::view(copy, to, {kColumns, kRows})
                                                     : runtime::view(copy, to, {kRows, kColumns});
                runtime::CommandBuffer commands = gpu.begin("weight copy");
                kernels::encode_weight_copy(kernels, commands, from_view, to_view, transpose);
                gpu.wait(gpu.commit(commands));
                std::size_t wrong = 0;
                for (std::int64_t r = 0; r < kRows; ++r) {
                    for (std::int64_t c = 0; c < kColumns; ++c) {
                        const auto at =
                            static_cast<std::size_t>(transpose ? c * kRows + r : r * kColumns + c);
                        const float value = values[static_cast<std::size_t>(r * kColumns + c)];
                        const bool same =
                            to == DType::f16
                                ? copy.bytes().load<std::uint16_t>(at) ==
                                      std::bit_cast<std::uint16_t>(static_cast<_Float16>(value))
                                : copy.bytes().load<std::uint32_t>(at) ==
                                      std::bit_cast<std::uint32_t>(value);
                        wrong += same ? 0 : 1;
                    }
                }
                KINOMTL_EXPECT(wrong == 0,
                               std::string(transpose ? "a transposed" : "a straight") +
                                   " weight copy from " + runtime::dtype_name(from) + " to " +
                                   runtime::dtype_name(to) +
                                   " rounds every element once: " + std::to_string(wrong) + " of " +
                                   std::to_string(kCount) + " differ");
            }
        }
    }
}

// The `count` F16 values at `address`, which may be GPU-only, through a flat F16 gather.
std::vector<std::uint16_t> read_f16(runtime::Gpu& gpu, const ProductKernels& kernels,
                                    std::uint64_t address, std::uint32_t count) {
    namespace p = kernels::product;
    Buffer copy = gpu.new_buffer(std::size_t{count} * 2, Storage::shared, Residency::activations,
                                 "weights read back");
    const p::WeightParams params{1, count, 1, 1, 0, 0, 1.0f};
    const std::array<int, 1> taps{0};
    const std::array<std::uint32_t, 1> order{0};
    runtime::CommandBuffer commands = gpu.begin("weights read back");
    commands.barrier();
    commands.bind(p::kWeightSource, address);
    commands.bind_array(p::kWeightTaps, std::span<const int>(taps));
    commands.bind_array(p::kWeightPermutation, std::span<const std::uint32_t>(order));
    commands.bind(p::kWeightOutput, copy.gpu_address());
    commands.bind_constant(p::kWeightParams, params);
    commands.dispatch(kernels.weights(DType::f16, DType::f16), {(count + 63) / 64, 1, 1},
                      {64, 1, 1});
    gpu.wait(gpu.commit(commands));
    std::vector<std::uint16_t> values(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        values[i] = copy.bytes().load<std::uint16_t>(i);
    }
    return values;
}

// F8 weights [48, 96] holding every byte value 18 times, rearranged into F16 as [K][N] (the tiled
// transpose) and as [N][K] (the gather), and copied into F16 and F32 straight and transposed, at
// six scales: 1; an FP8 file's smallest, median and largest weight scales, the smallest taking
// many values among F16's subnormals; 3.7, which rounds in FP32; and 1024, which overflows F16.
// Each value is the byte decoded exactly, times the scale in FP32, rounded once to F16, against
// the CPU, NaN as NaN.
void check_f8_weights(runtime::Gpu& gpu, const ProductKernels& kernels) {
    constexpr std::int64_t kOut = 48, kIn = 96;
    constexpr auto kCount = static_cast<std::size_t>(kOut * kIn);
    Buffer source = gpu.new_buffer(kCount, Storage::shared, Residency::activations, "F8 weight");
    std::vector<std::uint8_t> bytes(kCount);
    for (std::size_t i = 0; i < kCount; ++i) {
        bytes[i] = static_cast<std::uint8_t>((i * 7) % 256);
        source.bytes().store<std::uint8_t>(i, bytes[i]);
    }
    for (const DType format : {DType::f8_e4m3, DType::f8_e5m2}) {
        const TensorView view = runtime::view(source, format, {kOut, kIn});
        for (const float scale :
             {1.0f, 5.602836608886719e-05f, 0.00136566162109375f, 0.021484375f, 3.7f, 1024.0f}) {
            for (const bool transposed : {false, true}) {
                // [K][N] as the kn layout gathers it, or [N][K] as nk does.
                const kernels::WeightLayout layout =
                    transposed ? kernels::WeightLayout{.depth = kOut,
                                                       .columns = kIn,
                                                       .stride_n = 1,
                                                       .stride_k = kIn,
                                                       .stride_j = 0,
                                                       .slot_taps = {0},
                                                       .input_order = {},
                                                       .transposed = true}
                               : kernels::WeightLayout{.depth = kIn,
                                                       .columns = kOut,
                                                       .stride_n = kIn,
                                                       .stride_k = 1,
                                                       .stride_j = 0,
                                                       .slot_taps = {0},
                                                       .input_order = {},
                                                       .transposed = false};
                const kernels::ProductWeights weights(gpu, kernels, view, layout, DType::f16,
                                                      nullptr, "f8 weight", scale);
                {
                    runtime::CommandBuffer commands = gpu.begin("f8 weight");
                    weights.prepare(commands);
                    gpu.wait(gpu.commit(commands));
                }
                const std::vector<std::uint16_t> got =
                    read_f16(gpu, kernels, weights.address(), static_cast<std::uint32_t>(kCount));
                std::size_t wrong = 0;
                for (std::int64_t n = 0; n < kOut; ++n) {
                    for (std::int64_t k = 0; k < kIn; ++k) {
                        const float value =
                            f8_value(format, bytes[static_cast<std::size_t>(n * kIn + k)]) * scale;
                        const auto at =
                            static_cast<std::size_t>(transposed ? n * kIn + k : k * kOut + n);
                        const auto half = std::bit_cast<_Float16>(got[at]);
                        const bool same = std::isnan(value)
                                              ? std::isnan(static_cast<float>(half))
                                              : got[at] == std::bit_cast<std::uint16_t>(
                                                               static_cast<_Float16>(value));
                        wrong += same ? 0 : 1;
                    }
                }
                KINOMTL_EXPECT(wrong == 0, std::string(runtime::dtype_name(format)) +
                                               (transposed ? " as [N][K]" : " as [K][N]") +
                                               " at scale " + std::to_string(scale) + ": " +
                                               std::to_string(wrong) + " of " +
                                               std::to_string(kCount) + " values differ");
            }
            // The copies adapter fusion reads an F8 base through: F16, and F32 holding the F16.
            for (const DType to : {DType::f16, DType::f32}) {
                for (const bool transpose : {false, true}) {
                    Buffer copy = gpu.new_buffer(kCount * runtime::dtype_size(to), Storage::shared,
                                                 Residency::activations, "F8 weight copy");
                    const TensorView to_view = transpose ? runtime::view(copy, to, {kIn, kOut})
                                                         : runtime::view(copy, to, {kOut, kIn});
                    runtime::CommandBuffer commands = gpu.begin("F8 weight copy");
                    kernels::encode_weight_copy(kernels, commands, view, to_view, transpose, scale);
                    gpu.wait(gpu.commit(commands));
                    std::size_t wrong = 0;
                    for (std::int64_t n = 0; n < kOut; ++n) {
                        for (std::int64_t k = 0; k < kIn; ++k) {
                            const auto weight = static_cast<_Float16>(
                                f8_value(format, bytes[static_cast<std::size_t>(n * kIn + k)]) *
                                scale);
                            const auto at =
                                static_cast<std::size_t>(transpose ? k * kOut + n : n * kIn + k);
                            const bool same =
                                std::isnan(static_cast<float>(weight))
                                    ? std::isnan(to == DType::f16
                                                     ? static_cast<float>(std::bit_cast<_Float16>(
                                                           copy.bytes().load<std::uint16_t>(at)))
                                                     : copy.bytes().load<float>(at))
                                : to == DType::f16
                                    ? copy.bytes().load<std::uint16_t>(at) ==
                                          std::bit_cast<std::uint16_t>(weight)
                                    : copy.bytes().load<std::uint32_t>(at) ==
                                          std::bit_cast<std::uint32_t>(static_cast<float>(weight));
                            wrong += same ? 0 : 1;
                        }
                    }
                    KINOMTL_EXPECT(wrong == 0, std::string(runtime::dtype_name(format)) +
                                                   " copied " +
                                                   (transpose ? "transposed" : "straight") +
                                                   " into " + runtime::dtype_name(to) +
                                                   " at scale " + std::to_string(scale) + ": " +
                                                   std::to_string(wrong) + " values differ");
                }
            }
        }
    }
    const kernels::WeightLayout layout{.depth = kIn,
                                       .columns = kOut,
                                       .stride_n = kIn,
                                       .stride_k = 1,
                                       .stride_j = 0,
                                       .slot_taps = {0},
                                       .input_order = {},
                                       .transposed = false};
    const std::string kept = thrown([&] {
        const kernels::ProductWeights weights(gpu, kernels,
                                              runtime::view(source, DType::f8_e4m3, {kOut, kIn}),
                                              layout, DType::f32, nullptr, "f8 in f32", 0.5f);
    });
    KINOMTL_EXPECT(kept.contains("f8 in f32: F8 weights are kept in F16"),
                   "F8 weights kept in F32 are refused: " + kept);
}

}  // namespace

int main() {
    return kinomtl::test::run("product", [] {
        runtime::Gpu gpu;
        const ProductKernels kernels(gpu);
        const ValueKernels values(gpu);
        check_product_refusals(gpu, kernels);
        check_guard_refusals(gpu, values);
        check_weight_refusals(gpu, kernels);
        check_weight_copies(gpu, kernels);
        check_f8_weights(gpu, kernels);
        check_framed_products(gpu, kernels);
        // 300 rows: ten row tiles, so a transposed product walks a full band of eight row stripes
        // and a partial one; 100 columns and depth 72: partial column tiles and depth.
        check_linear(gpu, kernels,
                     {"linear, transposed weight, bias", 300, 72, 100, true, false, 0, false, 11});
        check_linear(
            gpu, kernels,
            {"linear, transposed weight, bias, GELU", 300, 72, 100, true, true, 0, false, 12});
        check_linear(gpu, kernels,
                     {"linear, transposed weight, bias, a gate row per output row, residual in "
                      "place",
                      300, 72, 100, true, false, 2, true, 13});
        check_linear(gpu, kernels,
                     {"linear, [K][N] weight, bias, GELU, one gate row, residual in place", 70, 72,
                      100, false, true, 1, true, 14});
    });
}
