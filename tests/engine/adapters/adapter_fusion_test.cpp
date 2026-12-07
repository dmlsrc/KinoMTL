// GPU fusion against independent CPU matrix sums in double: ordered scales, storage transpose,
// native factor storage, one final F16 rounding and batched GPU finite checks. An F8 base, E4M3
// and E5M2 with their scales, fuses through both routes to the bits of fusing the F16 weights its
// bytes decode to.
#include "engine/kernels/adapter_fusion.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "engine/adapters/fusion.hpp"
#include "engine/adapters/lora.hpp"
#include "engine/kernels/product.h"
#include "engine/kernels/product.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace {

using namespace kinomtl;
using adapters::LoraScaling;
using runtime::DType;

void matrix_cases(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                  const kernels::AdapterFusion& fusion, const std::filesystem::path& directory) {
    // Odd dimensions exercise partial output tiles and ranks without padding to a kernel block.
    constexpr std::int64_t out = 35, in = 37, rank = 3;
    const auto path = directory / "terms.safetensors";
    const auto fixture = test::write_checkpoint(
        path,
        {{"one.lora_A.weight", DType::bf16, {rank, in}},
         {"one.lora_B.weight", DType::f32, {out, rank}},
         {"one.alpha", DType::f32, {}},
         {"two.lora_down", DType::f32, {5, in}},
         {"two.lora_up", DType::bf16, {out, 5}},
         {"two.alpha", DType::f32, {1}},
         {"three.lora_A", DType::f32, {1, in}},
         {"three.lora_B", DType::f32, {out, 1}},
         {"three.alpha", DType::f32, {}},
         {"three.scalar", DType::f32, {}}},
        1729,
        {{"one.alpha", 2.0f}, {"two.alpha", 0.0f}, {"three.alpha", -3.0f}, {"three.scalar", 2.0f}});
    const adapters::LoraFile file(path);
    const adapters::LoraPair one = file.load(gpu, "one");
    const adapters::LoraPair two = file.load(gpu, "two");
    const adapters::LoraPair three = file.load(gpu, "three");
    const std::array<adapters::LoraTerm, 5> terms{one.weighted(0.75, LoraScaling::export_scale),
                                                  two.weighted(-0.3, LoraScaling::export_scale),
                                                  three.weighted(0.125, LoraScaling::export_scale),
                                                  two.weighted(0.1, LoraScaling::export_scale),
                                                  one.weighted(0.0, LoraScaling::export_scale)};
    KINOMTL_EXPECT(terms[0].scale == 0.5f && terms[1].scale == -0.3f && terms[2].scale == -0.75f &&
                       terms[3].scale == 0.1f,
                   "alpha/rank and zero-alpha normalization combine with user strength");
    KINOMTL_EXPECT(terms[0].down.dtype == DType::bf16 && terms[0].up.dtype == DType::f32 &&
                       terms[1].down.dtype == DType::f32 && terms[1].up.dtype == DType::bf16,
                   "loaded factors retain their native dtype through weighted views");
    const auto down_bytes = file.file().bytes(file.file().tensor(one.entry.down_key));
    const auto up_bytes = file.file().bytes(file.file().tensor(one.entry.up_key));
    KINOMTL_EXPECT(
        std::ranges::equal(one.down.bytes().read().first(down_bytes.size()), down_bytes) &&
            std::ranges::equal(one.up.bytes().read().first(up_bytes.size()), up_bytes),
        "loading copies factor storage without widening or changing its bits");
    const std::array<adapters::LoraTerm, 1> direct{three.weighted(0.125, LoraScaling::direct)};
    const auto zero_base = test::upload(gpu, std::vector<float>(out * in, 0.0f), "direct base");
    const auto direct_result = adapters::fuse_lora(
        gpu, kernels, fusion, runtime::view(zero_base, DType::f32, {out, in}), direct, DType::f32);
    const auto direct_values =
        runtime::read_floats(runtime::view(direct_result, DType::f32, {out, in}));
    bool direct_agrees = true;
    for (std::int64_t y = 0; y < out; ++y) {
        for (std::int64_t x = 0; x < in; ++x) {
            const double expected = 0.125 * fixture.values.at("three.lora_B").at(y) *
                                    fixture.values.at("three.lora_A").at(x);
            direct_agrees &= std::abs(direct_values.at(y * in + x) - expected) < 1e-6;
        }
    }
    KINOMTL_EXPECT(direct_agrees,
                   "direct strength ignores saved alpha and scalar in the actual fused weight");
    const std::vector<_Float16> logical = test::normal_f16(out * in, 0.0f, 0.3f, 1730);
    std::vector<double> exact(logical.begin(), logical.end());
    const auto add = [&](const std::string& down_key, const std::string& up_key, std::int64_t r,
                         double scale) {
        const auto& a = fixture.values.at(down_key);
        const auto& b = fixture.values.at(up_key);
        for (std::int64_t y = 0; y < out; ++y) {
            for (std::int64_t x = 0; x < in; ++x) {
                double product = 0.0;
                for (std::int64_t k = 0; k < r; ++k) {
                    product += b.at(y * r + k) * a.at(k * in + x);
                }
                exact.at(y * in + x) += scale * product;
            }
        }
    };
    // These coefficients come from the fixture's rank/alpha/strength, not the native scale helper.
    add("one.lora_A.weight", "one.lora_B.weight", rank, 0.5);
    add("two.lora_down", "two.lora_up", 5, -0.3f);
    add("three.lora_A", "three.lora_B", 1, -0.75);
    // The repeated highest-rank pair follows a distinct smaller pair and keeps both strengths.
    add("two.lora_down", "two.lora_up", 5, 0.1f);
    for (bool transpose : {false, true}) {
        std::vector<_Float16> physical(logical.size());
        for (std::int64_t y = 0; y < out; ++y) {
            for (std::int64_t x = 0; x < in; ++x) {
                physical.at(transpose ? x * out + y : y * in + x) = logical.at(y * in + x);
            }
        }
        const auto base = test::upload(gpu, physical, "base");
        const auto view =
            runtime::view(base, DType::f16, {transpose ? in : out, transpose ? out : in});
        for (DType dtype : {DType::f32, DType::f16}) {
            const auto result = adapters::fuse_lora(gpu, kernels, fusion, view, terms, dtype,
                                                    {.transposed = transpose});
            const auto values =
                runtime::read_floats(runtime::view(result, dtype, {view.dim(0), view.dim(1)}));
            bool agrees = true;
            for (std::int64_t y = 0; y < out; ++y) {
                for (std::int64_t x = 0; x < in; ++x) {
                    const double reference = exact.at(y * in + x);
                    const double observed = values.at(transpose ? x * out + y : y * in + x);
                    const double bound = dtype == DType::f16
                                             ? 0.0005 * std::abs(reference) + 2e-6
                                             : 2e-6 * std::max(1.0, std::abs(reference));
                    agrees &= std::abs(observed - reference) <= bound;
                }
            }
            KINOMTL_EXPECT(agrees, "ordered matrix fusion agrees with double CPU sums");
            KINOMTL_EXPECT(result.gpu_address() != base.gpu_address() &&
                               std::ranges::equal(
                                   base.bytes().read().first(physical.size() * 2),
                                   std::as_bytes(std::span(physical)).first(physical.size() * 2)),
                           "fusion returns a fresh weight and preserves its base");
        }
    }
    for (double strength :
         {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN(),
          std::numeric_limits<double>::max()}) {
        bool refused = false;
        try {
            one.weighted(strength, LoraScaling::export_scale);
        } catch (const Error&) {
            refused = true;
        }
        KINOMTL_EXPECT(refused, "non-finite or F32-overflowing effective scale is refused");
    }
}

void narrowing_and_refusals(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                            const kernels::AdapterFusion& fusion,
                            const std::filesystem::path& directory) {
    const std::vector<_Float16> down{100.0f, 100.0f, 100.0f};
    const std::vector<_Float16> up{1000.0f, 1000.0f};
    const std::array<runtime::TensorData, 2> tensors{{
        {"p.lora_A", DType::f16, {1, 3}, std::as_bytes(std::span(down))},
        {"p.lora_B", DType::f16, {2, 1}, std::as_bytes(std::span(up))},
    }};
    const auto path = directory / "half.safetensors";
    runtime::write_safetensors(path, nullptr, tensors);
    const adapters::LoraFile file(path);
    const adapters::LoraPair pair = file.load(gpu, "p");
    KINOMTL_EXPECT(pair.down_dtype == DType::f16 && pair.up_dtype == DType::f16,
                   "F16 factors keep half storage");
    const std::vector<float> ones(6, 1.0f);
    const auto base = test::upload(gpu, ones, "base");
    const auto view = runtime::view(base, DType::f32, {2, 3});
    const std::array<adapters::LoraTerm, 2> cancel{pair.weighted(1.0, LoraScaling::export_scale),
                                                   pair.weighted(-1.0, LoraScaling::export_scale)};
    const auto result = adapters::fuse_lora(gpu, kernels, fusion, view, cancel, DType::f16);
    const auto values = runtime::read_floats(runtime::view(result, DType::f16, {2, 3}));
    KINOMTL_EXPECT(values == ones, "large canceling terms stay F32 until the final F16 cast");
    const auto f32_path = directory / "wide.safetensors";
    test::write_checkpoint(f32_path,
                           {{"p.lora_A", DType::f32, {1, 3}}, {"p.lora_B", DType::f32, {2, 1}}},
                           1731, {{"p.lora_A", 70000.25f}, {"p.lora_B", 1.0f / 65536.0f}});
    const adapters::LoraPair wide = adapters::LoraFile(f32_path).load(gpu, "p");
    const auto wide_term = wide.weighted(1.0, LoraScaling::export_scale);
    const auto wide_result =
        adapters::fuse_lora(gpu, kernels, fusion, view, std::span(&wide_term, 1), DType::f32);
    KINOMTL_EXPECT(runtime::read_floats(runtime::view(wide_result, DType::f32, {2, 3})) ==
                       std::vector<float>(6, 1.0f + 70000.25f / 65536.0f),
                   "F32 factors outside F16's range keep their stored precision");
    const std::array<adapters::LoraTerm, 1> disabled{pair.weighted(0.0, LoraScaling::export_scale)};
    const auto unchanged = adapters::fuse_lora(gpu, kernels, fusion, view, disabled, DType::f32);
    KINOMTL_EXPECT(runtime::read_floats(runtime::view(unchanged, DType::f32, {2, 3})) == ones,
                   "zero strength leaves the finite base value unchanged");
    auto overflowing = pair.weighted(1.0, LoraScaling::export_scale);
    bool refused = false;
    try {
        adapters::fuse_lora(gpu, kernels, fusion, view, std::span(&overflowing, 1), DType::f16);
    } catch (const Error& error) {
        refused = std::string(error.what()).find("not finite") != std::string::npos;
    }
    KINOMTL_EXPECT(refused, "a final weight outside F16's range is refused");
    const auto unchecked =
        adapters::fuse_lora(gpu, kernels, fusion, view, std::span(&overflowing, 1), DType::f16,
                            {.check_finite = false});
    const auto unchecked_values =
        runtime::read_floats(runtime::view(unchecked, DType::f16, {2, 3}));
    KINOMTL_EXPECT(
        std::ranges::all_of(unchecked_values, [](float value) { return std::isinf(value); }),
        "disabling the destination check preserves the requested arithmetic");
    const auto expect_bad = [&](adapters::LoraTerm term, const std::string& message) {
        bool caught = false;
        try {
            adapters::fuse_lora(gpu, kernels, fusion, view, std::span(&term, 1), DType::f32);
        } catch (const Error& error) {
            caught = std::string(error.what()).find(message) != std::string::npos;
        }
        KINOMTL_EXPECT(caught, "invalid fusion input must report: " + message);
    };
    auto bad = pair.weighted(1.0, LoraScaling::export_scale);
    bad.scale = std::numeric_limits<float>::infinity();
    expect_bad(bad, "effective scale");
    bad = pair.weighted(1.0, LoraScaling::export_scale);
    bad.up = runtime::view(pair.up, pair.up_dtype, {1, 2});
    expect_bad(bad, "factor shapes");
    bad = pair.weighted(1.0, LoraScaling::export_scale);
    bad.down.dtype = DType::i32;
    expect_bad(bad, "factors must be");
    KINOMTL_EXPECT(
        std::ranges::equal(base.bytes().read().first(ones.size() * sizeof(float)),
                           std::as_bytes(std::span(ones)).first(ones.size() * sizeof(float))),
        "failed fusion never changes the base weight");
    const std::vector<std::uint16_t> bf16(6, test::to_bf16(0.25f));
    const auto bf16_base = test::upload(gpu, bf16, "BF16 base");
    const auto copied = adapters::fuse_lora(
        gpu, kernels, fusion, runtime::view(bf16_base, DType::bf16, {2, 3}), {}, DType::f32);
    KINOMTL_EXPECT(runtime::read_floats(runtime::view(copied, DType::f32, {2, 3})) ==
                       std::vector<float>(6, 0.25f),
                   "BF16 bases widen exactly even with an empty profile");
    const auto unused_path = directory / "unused.safetensors";
    test::write_checkpoint(unused_path,
                           {{"p.lora_A", DType::f32, {1, 3}},
                            {"p.lora_B", DType::f32, {2, 1}},
                            {"unused.lora_A", DType::f32, {1, 3}},
                            {"unused.lora_B", DType::f32, {2, 1}}},
                           1732,
                           {{"p.lora_A", 1.0f},
                            {"p.lora_B", 1.0f},
                            {"unused.lora_A", std::numeric_limits<float>::infinity()}});
    const adapters::LoraFile unused_file(unused_path);
    const auto good_pair = unused_file.load(gpu, "p");
    const auto good_term = good_pair.weighted(1.0, LoraScaling::direct);
    const auto good_result =
        adapters::fuse_lora(gpu, kernels, fusion, view, std::span(&good_term, 1), DType::f32);
    KINOMTL_EXPECT(runtime::read_floats(runtime::view(good_result, DType::f32, {2, 3})) ==
                       std::vector<float>(6, 2.0f),
                   "unused non-finite factors do not prevent a valid target from being fused");
    const auto strong_term = good_pair.weighted(1024.0, LoraScaling::direct);
    const auto strong_result =
        adapters::fuse_lora(gpu, kernels, fusion, view, std::span(&strong_term, 1), DType::f32);
    KINOMTL_EXPECT(runtime::read_floats(runtime::view(strong_result, DType::f32, {2, 3})) ==
                       std::vector<float>(6, 1025.0f),
                   "large finite user strengths have no arbitrary cap");
    const auto unused_pair = unused_file.load(gpu, "unused");
    const auto nonfinite_term = unused_pair.weighted(1.0, LoraScaling::direct);
    expect_bad(nonfinite_term, "not finite");
    const adapters::LoraTerm off{.scale = 0.0f};
    const auto disabled_result =
        adapters::fuse_lora(gpu, kernels, fusion, view, std::span(&off, 1), DType::f32);
    KINOMTL_EXPECT(runtime::read_floats(runtime::view(disabled_result, DType::f32, {2, 3})) == ones,
                   "disabled terms need no factor buffers and leave the base unchanged");
}

void separate_scale_and_add(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                            const kernels::AdapterFusion& fusion) {
    const auto down = test::upload(gpu, std::vector<float>{1.0f}, "rounding down");
    const auto up = test::upload(gpu, std::vector<float>{1.0f + 0x1p-23f}, "rounding up");
    std::array terms{adapters::LoraTerm{runtime::view(down, DType::f32, {1, 1}),
                                        runtime::view(up, DType::f32, {1, 1}), 0.75f}};
    const auto bf16_base =
        test::upload(gpu, std::vector<std::uint16_t>{test::to_bf16(-0.75f)}, "rounding BF16 base");
    const auto f32_result = adapters::fuse_lora(
        gpu, kernels, fusion, runtime::view(bf16_base, DType::bf16, {1, 1}), terms, DType::f32);
    // The multiply's halfway value rounds up to 0.75 + 2^-23, then subtracting 0.75 gives 2^-23.
    // Contracting multiply/add instead gives 3 * 2^-25, whose bits are 0x33c00000.
    KINOMTL_EXPECT(f32_result.bytes().load<std::uint32_t>(0) == 0x34000000,
                   "scaling rounds in F32 before the base addition");
    const auto f32_base =
        test::upload(gpu, std::vector<float>{-24576.0f - 0x1p-9f}, "rounding F32 base");
    terms[0].scale = 24576.0f;
    const auto f16_result = adapters::fuse_lora(
        gpu, kernels, fusion, runtime::view(f32_base, DType::f32, {1, 1}), terms, DType::f16);
    // Scaling the cancellation case keeps both possible outputs normal in F16: separately
    // rounded arithmetic gives 2^-9; a contracted operation gives 2^-10 (bits 0x1400).
    KINOMTL_EXPECT(f16_result.bytes().load<std::uint16_t>(0) == 0x1800,
                   "the F16 destination preserves the preceding separate F32 multiply and add");
}

struct RandomFactor {
    runtime::Buffer buffer;
    std::vector<double> values;
};

RandomFactor random_factor(runtime::Gpu& gpu, std::size_t count, DType dtype, std::uint64_t seed) {
    RandomFactor factor{runtime::shared_buffer(gpu, count * runtime::dtype_size(dtype),
                                               runtime::Residency::weights, "random factor"),
                        std::vector<double>(count)};
    std::mt19937_64 generator(seed);
    std::normal_distribution<float> normal(0.0f, 0.3f);
    for (std::size_t i = 0; i < count; ++i) {
        const float value = normal(generator);
        if (dtype == DType::bf16) {
            const auto bits = test::to_bf16(value);
            factor.buffer.bytes().store<std::uint16_t>(i, bits);
            factor.values[i] = test::from_bf16(bits);
        } else if (dtype == DType::f16) {
            const auto half = static_cast<_Float16>(value);
            factor.buffer.bytes().store<_Float16>(i, half);
            factor.values[i] = static_cast<double>(half);
        } else {
            factor.buffer.bytes().store<float>(i, value);
            factor.values[i] = static_cast<double>(value);
        }
    }
    return factor;
}

void rank_boundaries(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                     const kernels::AdapterFusion& fusion) {
    for (const auto [out, in] :
         {std::array<std::int64_t, 2>{5, 7}, std::array<std::int64_t, 2>{64, 64}}) {
        for (const std::int64_t rank : {16, 64, 65, 450, 512, 513}) {
            const auto down_type = rank == 64 ? DType::f16 : rank == 512 ? DType::f32 : DType::bf16;
            const auto up_type = rank == 16                                 ? DType::f16
                                 : rank == 65 || rank == 450 || rank == 512 ? DType::bf16
                                                                            : DType::f32;
            const auto down = random_factor(gpu, rank * in, down_type, 1800 + rank);
            const auto up = random_factor(gpu, out * rank, up_type, 1900 + rank);
            const std::array terms{
                adapters::LoraTerm{runtime::view(down.buffer, down_type, {rank, in}),
                                   runtime::view(up.buffer, up_type, {out, rank}), -0.375f}};
            const auto base =
                test::upload(gpu, std::vector<float>(out * in, 0.125f), "rank boundary base");
            for (const bool transposed : {false, true}) {
                const auto shape = std::array{transposed ? in : out, transposed ? out : in};
                const auto result = adapters::fuse_lora(
                    gpu, kernels, fusion, runtime::view(base, DType::f32, shape), terms, DType::f32,
                    {.transposed = transposed});
                const auto actual = runtime::read_floats(runtime::view(result, DType::f32, shape));
                bool agrees = true;
                for (std::int64_t y = 0; y < out; ++y) {
                    for (std::int64_t x = 0; x < in; ++x) {
                        double product = 0.0;
                        for (std::int64_t k = 0; k < rank; ++k) {
                            product += up.values.at(y * rank + k) * down.values.at(k * in + x);
                        }
                        const double expected = 0.125 - 0.375 * product;
                        const auto index = transposed ? x * out + y : y * in + x;
                        agrees &= std::abs(actual.at(index) - expected) <=
                                  1e-5 * std::max(1.0, std::abs(expected));
                    }
                }
                KINOMTL_EXPECT(agrees, "rank " + std::to_string(rank) + " at " +
                                           std::to_string(out) + "x" + std::to_string(in) +
                                           " agrees with independent double products");
            }
        }
    }
}

void distinct_large_ranks(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                          const kernels::AdapterFusion& fusion) {
    constexpr std::int64_t out = 9, in = 11;
    const auto down1 = random_factor(gpu, 65 * in, DType::bf16, 2001);
    const auto up1 = random_factor(gpu, out * 65, DType::f16, 2002);
    const auto down2 = random_factor(gpu, 66 * in, DType::f32, 2003);
    const auto up2 = random_factor(gpu, out * 66, DType::bf16, 2004);
    const std::array terms{
        adapters::LoraTerm{runtime::view(down1.buffer, DType::bf16, {65, in}),
                           runtime::view(up1.buffer, DType::f16, {out, 65}), 0.375f},
        adapters::LoraTerm{runtime::view(down2.buffer, DType::f32, {66, in}),
                           runtime::view(up2.buffer, DType::bf16, {out, 66}), -0.625f}};
    const auto base = test::upload(gpu, std::vector<float>(out * in, 0.125f), "large rank stack");
    std::vector<double> exact(out * in, 0.125);
    for (std::int64_t y = 0; y < out; ++y) {
        for (std::int64_t x = 0; x < in; ++x) {
            double first = 0.0, second = 0.0;
            for (std::int64_t k = 0; k < 65; ++k) {
                first += up1.values.at(y * 65 + k) * down1.values.at(k * in + x);
            }
            for (std::int64_t k = 0; k < 66; ++k) {
                second += up2.values.at(y * 66 + k) * down2.values.at(k * in + x);
            }
            exact.at(y * in + x) += 0.375 * first - 0.625 * second;
        }
    }
    for (const bool transposed : {false, true}) {
        const auto shape = std::array{transposed ? in : out, transposed ? out : in};
        for (const auto dtype : {DType::f16, DType::f32}) {
            const auto result =
                adapters::fuse_lora(gpu, kernels, fusion, runtime::view(base, DType::f32, shape),
                                    terms, dtype, {.transposed = transposed});
            const auto actual = runtime::read_floats(runtime::view(result, dtype, shape));
            bool agrees = true;
            for (std::int64_t y = 0; y < out; ++y) {
                for (std::int64_t x = 0; x < in; ++x) {
                    const double expected = exact.at(y * in + x);
                    const double bound = dtype == DType::f16
                                             ? 0.0005 * std::abs(expected) + 2e-6
                                             : 1e-5 * std::max(1.0, std::abs(expected));
                    agrees &= std::abs(actual.at(transposed ? x * out + y : y * in + x) -
                                       expected) <= bound;
                }
            }
            KINOMTL_EXPECT(agrees, "distinct ranks above 64 retain the independent CPU matrix sum");
        }
    }
}

// An F8 base [40, 72] of every finite byte, E4M3 at an FP8 file's median weight scale and E5M2 at
// 2^-7, fused through the single pass (one rank-24 term) and through the general route (nine
// rank-2 terms, past the single pass's eight), into F16 and F32, straight and transposed: the
// bits of the same fusion over the F16 weights the CPU decodes the bytes to, each byte exactly,
// times the scale in FP32, rounded once.
void f8_bases(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
              const kernels::AdapterFusion& fusion) {
    constexpr std::int64_t out = 40, in = 72;
    constexpr auto count = static_cast<std::size_t>(out * in);
    const auto single_down = random_factor(gpu, 24 * in, DType::bf16, 2401);
    const auto single_up = random_factor(gpu, out * 24, DType::bf16, 2402);
    const auto small_down = random_factor(gpu, 2 * in, DType::f32, 2403);
    const auto small_up = random_factor(gpu, out * 2, DType::f32, 2404);
    for (const auto& [format, scale] :
         {std::pair{DType::f8_e4m3, 0.00136566162109375f}, std::pair{DType::f8_e5m2, 0.0078125f}}) {
        std::vector<std::uint8_t> finite;
        for (int code = 0; code < 256; ++code) {
            if (std::isfinite(test::f8_value(format, static_cast<std::uint8_t>(code)))) {
                finite.push_back(static_cast<std::uint8_t>(code));
            }
        }
        std::vector<std::uint8_t> bytes(count);
        std::vector<_Float16> weights(count);
        for (std::size_t i = 0; i < count; ++i) {
            bytes[i] = finite[(i * 7) % finite.size()];
            weights[i] = static_cast<_Float16>(test::f8_value(format, bytes[i]) * scale);
        }
        const auto f8 = test::upload(gpu, bytes, "F8 base");
        const auto f16 = test::upload(gpu, weights, "its F16 weights");
        for (const bool transposed : {false, true}) {
            const auto shape = std::array{transposed ? in : out, transposed ? out : in};
            const std::array single{adapters::LoraTerm{
                runtime::view(single_down.buffer, DType::bf16, {24, in}),
                runtime::view(single_up.buffer, DType::bf16, {out, 24}), 0.375f}};
            std::vector<adapters::LoraTerm> general;
            for (int t = 0; t < 9; ++t) {
                general.push_back({runtime::view(small_down.buffer, DType::f32, {2, in}),
                                   runtime::view(small_up.buffer, DType::f32, {out, 2}),
                                   0.0625f * static_cast<float>(t + 1)});
            }
            for (const auto& [terms, route] :
                 {std::pair{std::span<const adapters::LoraTerm>(single), "the single pass"},
                  std::pair{std::span<const adapters::LoraTerm>(general), "the general route"}}) {
                for (const DType dtype : {DType::f16, DType::f32}) {
                    const auto from_f8 =
                        adapters::fuse_lora(gpu, kernels, fusion, runtime::view(f8, format, shape),
                                            terms, dtype, {.transposed = transposed}, scale);
                    const auto from_f16 = adapters::fuse_lora(
                        gpu, kernels, fusion, runtime::view(f16, DType::f16, shape), terms, dtype,
                        {.transposed = transposed});
                    const std::size_t size = count * runtime::dtype_size(dtype);
                    KINOMTL_EXPECT(std::ranges::equal(from_f8.bytes().read().first(size),
                                                      from_f16.bytes().read().first(size)),
                                   std::string(runtime::dtype_name(format)) + " base through " +
                                       route + (transposed ? ", transposed," : "") + " into " +
                                       runtime::dtype_name(dtype) +
                                       ": the bits of fusing its F16 weights");
                }
            }
        }
    }
}

void high_rank_small_stacks(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                            const kernels::AdapterFusion& fusion) {
    constexpr std::int64_t out = 64, in = 64;
    for (const auto [high_rank, small_rank] :
         {std::array<std::int64_t, 2>{384, 16}, std::array<std::int64_t, 2>{450, 32}}) {
        const auto high_down = random_factor(gpu, high_rank * in, DType::bf16, 2100 + high_rank);
        const auto high_up = random_factor(gpu, out * high_rank, DType::bf16, 2200 + high_rank);
        const auto small_down = random_factor(gpu, small_rank * in, DType::bf16, 2100 + small_rank);
        const auto small_up = random_factor(gpu, out * small_rank, DType::bf16, 2200 + small_rank);
        const auto base = random_factor(gpu, out * in, DType::bf16, 2300 + high_rank);
        std::vector<double> exact = base.values;
        for (std::int64_t y = 0; y < out; ++y) {
            for (std::int64_t x = 0; x < in; ++x) {
                double high_product = 0.0, small_product = 0.0;
                for (std::int64_t k = 0; k < high_rank; ++k) {
                    high_product +=
                        high_up.values.at(y * high_rank + k) * high_down.values.at(k * in + x);
                }
                for (std::int64_t k = 0; k < small_rank; ++k) {
                    small_product +=
                        small_up.values.at(y * small_rank + k) * small_down.values.at(k * in + x);
                }
                exact.at(y * in + x) += 0.375 * high_product - 0.625 * small_product;
            }
        }
        for (const bool reversed : {false, true}) {
            std::array terms{
                adapters::LoraTerm{runtime::view(high_down.buffer, DType::bf16, {high_rank, in}),
                                   runtime::view(high_up.buffer, DType::bf16, {out, high_rank}),
                                   0.375f},
                adapters::LoraTerm{runtime::view(small_down.buffer, DType::bf16, {small_rank, in}),
                                   runtime::view(small_up.buffer, DType::bf16, {out, small_rank}),
                                   -0.625f}};
            if (reversed) std::swap(terms[0], terms[1]);
            for (const auto dtype : {DType::f16, DType::f32}) {
                const auto result = adapters::fuse_lora(
                    gpu, kernels, fusion, runtime::view(base.buffer, DType::bf16, {out, in}), terms,
                    dtype);
                const auto actual = runtime::read_floats(runtime::view(result, dtype, {out, in}));
                bool agrees = true;
                for (std::size_t i = 0; i < exact.size(); ++i) {
                    const double expected = exact.at(i);
                    const double bound = dtype == DType::f16
                                             ? 0.0005 * std::abs(expected) + 2e-6
                                             : 1e-5 * std::max(1.0, std::abs(expected));
                    agrees &= std::abs(actual.at(i) - expected) <= bound;
                }
                KINOMTL_EXPECT(agrees, "ranks " + std::to_string(high_rank) + "+" +
                                           std::to_string(small_rank) +
                                           (reversed ? " reversed" : " forward") +
                                           " agree with independent double products");
            }
        }
    }
}

void ordered_profiles(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                      const kernels::AdapterFusion& fusion) {
    const auto down = test::upload(gpu, std::vector<_Float16>(3, 1.0f), "ordered down");
    const auto up = test::upload(gpu, std::vector<float>(2, 1.0f), "ordered up");
    const auto base = test::upload(gpu, std::vector<float>(6, 0.0f), "ordered base");
    const auto base_view = runtime::view(base, DType::f32, {2, 3});
    const adapters::LoraTerm term{runtime::view(down, DType::f16, {1, 3}),
                                  runtime::view(up, DType::f32, {2, 1}), 1.0f};
    // The unit after 1e8 rounds away in F32. Keeping order gives 0.125 after eight terms and
    // 0.25 after nine; summing scales first or regrouping the cancellation gives 1.125 / 1.25.
    const std::array scales{1e8f, 1.0f, -1e8f, 0.5f, 0.25f, 0.125f, -0.5f, -0.25f, 0.125f};
    std::vector<adapters::LoraTerm> terms;
    for (const float scale : scales) {
        terms.push_back(term);
        terms.back().scale = scale;
    }
    for (const std::size_t count : {8u, 9u}) {
        const auto result = adapters::fuse_lora(gpu, kernels, fusion, base_view,
                                                std::span(terms).first(count), DType::f16);
        const auto actual = runtime::read_floats(runtime::view(result, DType::f16, {2, 3}));
        KINOMTL_EXPECT(actual == std::vector<float>(6, count == 8 ? 0.125f : 0.25f),
                       "specialized and general profiles preserve ordered F32 accumulation");
    }
    // A disabled term is never included in arithmetic, even when its factor view is invalid.
    terms.insert(terms.begin() + 3, {.scale = 0.0f});
    const auto unchanged = adapters::fuse_lora(gpu, kernels, fusion, base_view, terms, DType::f32);
    KINOMTL_EXPECT(runtime::read_floats(runtime::view(unchanged, DType::f32, {2, 3})) ==
                       std::vector<float>(6, 0.25f),
                   "disabled terms do not change fallback accumulation or require factors");
}

void batched_fusion(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                    const kernels::AdapterFusion& fusion) {
    const auto down = test::upload(gpu, std::vector<_Float16>{2.0f, -1.0f, 0.5f}, "batch down");
    const auto up = test::upload(gpu, std::vector<float>{1.0f, 3.0f}, "batch up");
    const auto invalid_up = test::upload(
        gpu, std::vector<float>{1.0f, std::numeric_limits<float>::quiet_NaN()}, "batch invalid up");
    const auto base = test::upload(gpu, std::vector<float>(6, 1.0f), "batch base");
    const auto base_view = runtime::view(base, DType::f32, {2, 3});
    const std::array first_terms{adapters::LoraTerm{runtime::view(down, DType::f16, {1, 3}),
                                                    runtime::view(up, DType::f32, {2, 1}), 0.25f}};
    auto second_terms = first_terms;
    second_terms[0].scale = -0.5f;
    auto invalid_terms = first_terms;
    invalid_terms[0].up = runtime::view(invalid_up, DType::f32, {2, 1});
    // Nine terms also exercise the general path's GPU finite check in this shared submission.
    std::vector<adapters::LoraTerm> fallback_terms(9, first_terms[0]);
    fallback_terms.back().up = invalid_terms[0].up;
    gpu.set_timing(true);
    gpu.take_timings();
    adapters::LoraFusion first(gpu, kernels, fusion, base_view, first_terms, DType::f16);
    adapters::LoraFusion second(gpu, kernels, fusion, first.view(), second_terms, DType::f32);
    adapters::LoraFusion invalid(gpu, kernels, fusion, base_view, invalid_terms, DType::f16);
    adapters::LoraFusion fallback(gpu, kernels, fusion, base_view, fallback_terms, DType::f32);
    gpu.finish();
    KINOMTL_EXPECT(gpu.take_timings().empty(), "preparing weights submits no GPU work");
    auto commands = gpu.begin("adapter fusion batch");
    first.encode(commands);
    commands.barrier();
    second.encode(commands);
    invalid.encode(commands);
    fallback.encode(commands);
    gpu.wait(gpu.commit(commands));
    KINOMTL_EXPECT(gpu.take_timings().size() == 1,
                   "multiple prepared weights share exactly one GPU submission");
    gpu.set_timing(false);
    first.check();
    second.check();
    KINOMTL_EXPECT(runtime::read_floats(first.view()) ==
                       std::vector<float>({1.5f, 0.75f, 1.125f, 2.5f, 0.25f, 1.375f}),
                   "the first batch result keeps its final F16 values");
    KINOMTL_EXPECT(runtime::read_floats(second.view()) ==
                       std::vector<float>({0.5f, 1.25f, 0.875f, -0.5f, 1.75f, 0.625f}),
                   "a dependent fusion observes the preceding result after the caller barrier");
    for (const auto* failed : {&invalid, &fallback}) {
        bool refused = false;
        try {
            failed->check();
        } catch (const Error& error) {
            refused = std::string(error.what()).find("not finite") != std::string::npos;
        }
        KINOMTL_EXPECT(refused,
                       "each nonfinite result reports its own GPU failure after completion");
    }
    const auto owned = first.take_result();
    KINOMTL_EXPECT(owned.gpu_address() != base.gpu_address() &&
                       runtime::read_floats(base_view) == std::vector<float>(6, 1.0f),
                   "taking the prepared result preserves the independent base allocation");
}

void recycled_outputs(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                      const kernels::AdapterFusion& fusion) {
    const std::vector<_Float16> down_values{2.0f, -1.0f, 0.5f};
    const std::vector<float> up_values{1.0f, 3.0f};
    const auto down = test::upload(gpu, down_values, "recycled down");
    const auto up = test::upload(gpu, up_values, "recycled up");
    const auto base = test::upload(gpu, std::vector<float>(6, 1.0f), "recycled base");
    const auto base_view = runtime::view(base, DType::f32, {2, 3});
    const std::array terms{adapters::LoraTerm{runtime::view(down, DType::f16, {1, 3}),
                                              runtime::view(up, DType::f32, {2, 1}), 0.25f}};
    const auto complete = [&](const adapters::LoraFusion& weight, double scale) {
        auto commands = gpu.begin("recycled adapter output");
        weight.encode(commands);
        gpu.wait(gpu.commit(commands));
        weight.check();
        const auto actual = runtime::read_floats(weight.view());
        bool agrees = true;
        for (std::size_t y = 0; y < up_values.size(); ++y) {
            for (std::size_t x = 0; x < down_values.size(); ++x) {
                const double expected = 1.0 + scale * up_values[y] * down_values[x];
                agrees &= actual[y * down_values.size() + x] == expected;
            }
        }
        KINOMTL_EXPECT(agrees, "recycled storage contains the new independent matrix sum");
    };
    for (const DType dtype : {DType::f16, DType::f32}) {
        for (const std::size_t count : {1u, 9u}) {
            adapters::LoraFusion first(gpu, kernels, fusion, base_view, terms, dtype);
            complete(first, 0.25);
            const auto address = first.view().address;
            auto output = first.take_result();
            // The six-value F16 destination also covers the allocator's 16-byte minimum buffer.
            for (std::size_t i = 0; i < 6; ++i) {
                if (dtype == DType::f16) {
                    output.bytes().store<_Float16>(i, std::numeric_limits<float>::quiet_NaN());
                } else {
                    output.bytes().store<float>(i, std::numeric_limits<float>::quiet_NaN());
                }
            }
            std::vector<adapters::LoraTerm> next_terms(count, terms[0]);
            for (auto& term : next_terms) term.scale = -0.5f;
            adapters::LoraFusion next(gpu, kernels, fusion, base_view, next_terms, dtype, {},
                                      std::move(output));
            KINOMTL_EXPECT(next.view().address == address,
                           "the next weight owns the exact completed output allocation");
            complete(next, -0.5 * static_cast<double>(count));
        }
    }
    const auto expect_bad = [&](runtime::TensorView input,
                                std::span<const adapters::LoraTerm> selected,
                                runtime::Buffer output, const std::string& message) {
        bool refused = false;
        try {
            adapters::LoraFusion weight(gpu, kernels, fusion, input, selected, DType::f32, {},
                                        std::move(output));
        } catch (const Error& error) {
            refused = std::string(error.what()).find(message) != std::string::npos;
        }
        KINOMTL_EXPECT(refused, "invalid recycled output reports: " + message);
    };
    for (const std::size_t bytes : {16u, 28u}) {
        auto wrong_size =
            runtime::shared_buffer(gpu, bytes, runtime::Residency::weights, "wrong recycled size");
        expect_bad(base_view, terms, std::move(wrong_size), "allocation size");
    }
    auto same_base = test::upload(gpu, std::vector<float>(6, 1.0f), "aliased recycled base");
    const auto same_base_view = runtime::view(same_base, DType::f32, {2, 3});
    expect_bad(same_base_view, terms, std::move(same_base), "overlap its base");
    for (const bool use_down : {false, true}) {
        auto factor = test::upload(gpu, std::vector<float>(6, 1.0f), "aliased recycled factor");
        auto aliased = terms;
        if (use_down) {
            aliased[0].down = runtime::view(factor, DType::f32, {1, 3}, sizeof(float));
        } else {
            aliased[0].up = runtime::view(factor, DType::f32, {2, 1}, 3 * sizeof(float));
        }
        expect_bad(base_view, aliased, std::move(factor), "overlap its factors");
    }
    KINOMTL_EXPECT(runtime::read_floats(base_view) == std::vector<float>(6, 1.0f),
                   "successful and rejected reuse leave the independent base untouched");
}

// A flat, same-dtype gather exposes private storage without a floating-point product.
void readback_weight(const kernels::ProductKernels& kernels, runtime::CommandBuffer& commands,
                     std::uint64_t address, DType dtype, std::uint32_t count,
                     const runtime::Buffer& destination) {
    namespace p = kernels::product;
    const p::WeightParams params{1, count, 1, 1, 0, 0, 1.0f};
    const std::array<int, 1> taps{0};
    const std::array<std::uint32_t, 1> order{0};
    commands.barrier();
    commands.bind(p::kWeightSource, address);
    commands.bind_array(p::kWeightTaps, std::span<const int>(taps));
    commands.bind_array(p::kWeightPermutation, std::span<const std::uint32_t>(order));
    commands.bind(p::kWeightOutput, destination.gpu_address());
    commands.bind_constant(p::kWeightParams, params);
    commands.dispatch(kernels.weights(dtype, dtype), {(count + 63) / 64, 1, 1}, {64, 1, 1});
}

void final_layouts(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                   const kernels::AdapterFusion& fusion) {
    constexpr std::int64_t out = 65, in = 66, rank = 16;
    constexpr std::uint32_t count = out * in;
    std::vector<std::uint16_t> base_values(count), down_values(rank * in);
    std::vector<_Float16> up_values(out * rank);
    for (std::size_t i = 0; i < base_values.size(); ++i)
        base_values[i] = test::to_bf16(static_cast<float>(int(i * 7 % 31) - 15) / 64);
    for (std::size_t i = 0; i < down_values.size(); ++i)
        down_values[i] = test::to_bf16(static_cast<float>(int(i * 3 % 17) - 8) / 64);
    for (std::size_t i = 0; i < up_values.size(); ++i)
        up_values[i] = static_cast<_Float16>(static_cast<float>(int(i * 7 % 13) - 6) / 32);
    const auto base = test::upload(gpu, base_values, "layout base");
    const auto down = test::upload(gpu, down_values, "layout down");
    const auto up = test::upload(gpu, up_values, "layout up");
    const auto base_view = runtime::view(base, DType::bf16, {out, in});
    constexpr std::array scales{0.5f,      -0.25f,      0.125f,      0.0625f,     -0.03125f,
                                0.015625f, -0.0078125f, 0.00390625f, 0.001953125f};
    for (const std::size_t term_count : {2u, 9u}) {
        std::vector<adapters::LoraTerm> terms;
        for (std::size_t i = 0; i < term_count; ++i)
            terms.push_back({runtime::view(down, DType::bf16, {rank, in}),
                             runtime::view(up, DType::f16, {out, rank}), scales[i]});
        KINOMTL_EXPECT(kernels::AdapterFusion::supports(terms) == (term_count == 2),
                       "layout cases cover both single-pass and general fusion");
        // Every product and ordered sum is exactly representable in F32 in this fixture.
        std::vector<double> logical(count);
        for (std::int64_t y = 0; y < out; ++y) {
            for (std::int64_t x = 0; x < in; ++x) {
                double product = 0;
                for (std::int64_t r = 0; r < rank; ++r)
                    product += static_cast<double>(up_values[y * rank + r]) *
                               test::from_bf16(down_values[r * in + x]);
                double value = test::from_bf16(base_values[y * in + x]);
                for (std::size_t i = 0; i < term_count; ++i) value += scales[i] * product;
                logical[y * in + x] = value;
            }
        }
        for (const DType dtype : {DType::f16, DType::f32}) {
            const auto old_fused =
                adapters::fuse_lora(gpu, kernels, fusion, base_view, terms, dtype);
            for (const auto mode : {kernels::LinearLayout::kn, kernels::LinearLayout::nk,
                                    kernels::LinearLayout::nk_blocked}) {
                const bool kn = mode == kernels::LinearLayout::kn;
                const std::int64_t blocks = mode == kernels::LinearLayout::nk_blocked ? 2 : 1;
                kernels::WeightLayout layout;
                layout.depth = kn ? in : out;
                layout.columns = kn ? out : in / blocks;
                layout.stride_n = kn ? in : 1;
                layout.stride_k = kn ? 1 : in;
                layout.stride_j = kn ? 0 : in / blocks;
                layout.transposed = !kn;
                for (int block = 0; block < blocks; ++block) layout.slot_taps.push_back(block);
                const kernels::ProductWeights old_weights(
                    gpu, kernels, runtime::view(old_fused, dtype, {out, in}), layout, dtype,
                    nullptr, "old layout");
                const auto bytes = count * runtime::dtype_size(dtype);
                auto destination = gpu.new_buffer(bytes, runtime::Storage::gpu_only,
                                                  runtime::Residency::weights, "direct layout");
                const auto external =
                    runtime::view(destination, dtype, {blocks * layout.depth, layout.columns});
                KINOMTL_EXPECT(!destination.cpu_visible(),
                               "direct fusion accepts a borrowed GPU-only destination");
                auto old_readback = runtime::shared_buffer(
                    gpu, bytes, runtime::Residency::activations, "old layout readback");
                auto new_readback = runtime::shared_buffer(
                    gpu, bytes, runtime::Residency::activations, "direct layout readback");
                {
                    const adapters::LoraFusion direct(gpu, kernels, fusion, base_view, terms,
                                                      external, layout);
                    KINOMTL_EXPECT(direct.view().address == destination.gpu_address(),
                                   "the prepared fusion uses the supplied storage");
                    auto commands = gpu.begin("direct and old layout");
                    old_weights.prepare(commands);
                    direct.encode(commands);
                    readback_weight(kernels, commands, old_weights.address(), dtype, count,
                                    old_readback);
                    gpu.wait(gpu.commit(commands));
                    direct.check();
                }
                // The recipe has ended; the caller still owns a complete, usable destination.
                auto commands = gpu.begin("retained external layout");
                readback_weight(kernels, commands, destination.gpu_address(), dtype, count,
                                new_readback);
                gpu.wait(gpu.commit(commands));
                KINOMTL_EXPECT(std::ranges::equal(old_readback.bytes().read().first(bytes),
                                                  new_readback.bytes().read().first(bytes)),
                               "direct layout bytes equal fusion followed by the old gather");
                bool agrees = true;
                for (std::int64_t y = 0; y < out; ++y) {
                    for (std::int64_t x = 0; x < in; ++x) {
                        const auto physical =
                            kn ? x * out + y
                               : (x / (in / blocks) * out + y) * (in / blocks) + x % (in / blocks);
                        const auto expected = logical[y * in + x];
                        agrees &=
                            runtime::read_element(new_readback.bytes().read(), dtype, physical) ==
                            (dtype == DType::f16
                                 ? static_cast<double>(static_cast<_Float16>(expected))
                                 : expected);
                    }
                }
                KINOMTL_EXPECT(agrees, "all final layouts match independent CPU sums and indices");
            }
        }
    }
}

void final_layout_refusals(runtime::Gpu& gpu, const kernels::AdapterFusion& fusion) {
    const auto base = test::upload(gpu, std::vector<float>(35 * 66, 1.0f), "layout refusal base");
    const auto destination = test::nan_buffer(gpu, 35 * 66, "layout refusal destination");
    const auto refuses = [&](kernels::AdapterOutputLayout layout, std::array<std::int64_t, 2> shape,
                             bool transposed = false) {
        bool refused = false;
        try {
            auto commands = gpu.begin("invalid final layout");
            fusion.encode(commands, runtime::view(base, DType::f32, {35, 66}), {},
                          runtime::view(destination, DType::f16, shape), transposed, 0, layout);
        } catch (const Error&) {
            refused = true;
        }
        KINOMTL_EXPECT(refused, "an unsupported final mapping is refused before submission");
    };
    refuses({false, 0}, {35, 66});
    refuses({false, 4}, {35, 66});
    refuses({true, 2}, {66, 35});
    refuses({true, 1}, {35, 66});
    refuses({false, 2}, {35, 66});
    refuses({true, 1}, {66, 35}, true);
    refuses({false, 2}, {70, 33}, true);
    refuses({}, {35, 65});
}

void finite_check_boundaries(runtime::Gpu& gpu, const kernels::AdapterFusion& fusion) {
    constexpr std::size_t count = 17 * 257;
    constexpr std::uint32_t guard = 0x5eedcafe;
    std::array<runtime::Buffer, 4> values;
    std::array<runtime::Buffer, 4> status;
    std::array<runtime::TensorView, 4> views;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i < 2) {
            std::vector<float> data(count, 1.0f);
            if (i == 1) data.back() = std::numeric_limits<float>::quiet_NaN();
            values[i] = test::upload(gpu, data, "F32 finite check");
            views[i] = runtime::view(values[i], DType::f32, {17, 257});
        } else {
            std::vector<_Float16> data(count, 1.0f);
            if (i == 3) data.back() = std::numeric_limits<float>::infinity();
            values[i] = test::upload(gpu, data, "F16 finite check");
            views[i] = runtime::view(values[i], DType::f16, {17, 257});
        }
        status[i] = test::upload(gpu, std::vector<std::uint32_t>{0, guard}, "finite status");
    }
    auto commands = gpu.begin("adapter finite checks");
    for (std::size_t i = 0; i < values.size(); ++i) {
        fusion.encode_check(commands, views[i], status[i].gpu_address());
    }
    gpu.wait(gpu.commit(commands));
    for (std::size_t i = 0; i < values.size(); ++i) {
        KINOMTL_EXPECT(status[i].bytes().load<std::uint32_t>(0) == i % 2 &&
                           status[i].bytes().load<std::uint32_t>(1) == guard,
                       "GPU finite checks include the final partial chunk and preserve the guard");
    }
}

}  // namespace

int main() {
    return kinomtl::test::run("adapter_fusion", [] {
        runtime::Gpu gpu;
        kernels::ProductKernels kernels(gpu);
        kernels::AdapterFusion fusion(gpu);
        test::TemporaryDirectory directory;
        matrix_cases(gpu, kernels, fusion, directory.path);
        narrowing_and_refusals(gpu, kernels, fusion, directory.path);
        separate_scale_and_add(gpu, kernels, fusion);
        rank_boundaries(gpu, kernels, fusion);
        distinct_large_ranks(gpu, kernels, fusion);
        high_rank_small_stacks(gpu, kernels, fusion);
        f8_bases(gpu, kernels, fusion);
        ordered_profiles(gpu, kernels, fusion);
        batched_fusion(gpu, kernels, fusion);
        recycled_outputs(gpu, kernels, fusion);
        final_layouts(gpu, kernels, fusion);
        final_layout_refusals(gpu, fusion);
        finite_check_boundaries(gpu, fusion);
    });
}
