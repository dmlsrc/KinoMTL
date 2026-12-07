// The value kernels (values.metal) against the CPU. A zero fill writes its words and no others. A
// scan finds the first F16 or F32 value that is not finite wherever it lies among the values the
// threads share, each slot cleared before its scan. A map copies and gathers every value bit for
// bit, subnormals and infinities included, rounds to F16 as the CPU does, adds in FP32 as the CPU
// does, and takes exp within Metal's 4 ulp. SiLU times up, at every hidden width the diffusion
// decoder's SwiGLUs use and one that leaves a threadgroup part empty, is round(round(silu(g)) * u)
// bit for bit, from the exact SiLU or from an FP16 neighbor of its rounding where FP32 falls on the
// other side of a rounding boundary, at most 1% of them. Every encode refuses what it cannot run
// before it dispatches anything.
#include "engine/kernels/values.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using kernels::ValueKernels;
using kernels::ValueMap;
using runtime::DType;

constexpr float kInfinity = std::numeric_limits<float>::infinity();

template <class Encode>
void run_on_gpu(runtime::Gpu& gpu, std::string_view label, Encode encode) {
    runtime::CommandBuffer commands = gpu.begin(label);
    encode(commands);
    gpu.wait(gpu.commit(commands));
}

// `encode` must refuse with a message holding `reason`; nothing it recorded is committed.
template <class Encode>
void refused(runtime::Gpu& gpu, Encode encode, std::string_view reason) {
    std::string problem;
    runtime::CommandBuffer commands = gpu.begin("values admission");
    try {
        encode(commands);
    } catch (const Error& error) {
        problem = error.what();
    }
    KINOMTL_EXPECT(problem.find(reason) != std::string::npos,
                   "a refusal naming \"" + std::string(reason) + "\", not \"" + problem + "\"");
}

void check_fill(runtime::Gpu& gpu, const ValueKernels& kernels) {
    runtime::Buffer words =
        test::upload(gpu, std::vector<std::uint32_t>(64, 0xFFFFFFFFu), "fill words");
    run_on_gpu(gpu, "fill", [&](runtime::CommandBuffer& commands) {
        kernels::encode_fill_zero(kernels, commands, words.gpu_address() + 3 * 4, 40);
    });
    const auto filled = words.bytes().values<std::uint32_t>();
    bool exact = true;
    for (std::size_t i = 0; i < 64; ++i) {
        exact = exact && filled[i] == (i >= 3 && i < 43 ? 0u : 0xFFFFFFFFu);
    }
    KINOMTL_EXPECT(exact, "a zero fill writes zeros to its words and nothing else");
    refused(
        gpu,
        [&](runtime::CommandBuffer& commands) {
            kernels::encode_fill_zero(kernels, commands, words.gpu_address() + 2, 1);
        },
        "4-byte aligned");
}

// `count` finite values of type T, with the given ones placed at their indices.
template <class T>
std::vector<T> scan_values(std::size_t count, std::span<const std::pair<std::size_t, float>> put) {
    std::vector<T> values(count);
    for (std::size_t i = 0; i < count; ++i) {
        values[i] = static_cast<T>(static_cast<float>(i % 97) - 48.0f);
    }
    for (const auto& [index, value] : put) {
        values[index] = static_cast<T>(value);
    }
    return values;
}

template <class T>
void check_scan(runtime::Gpu& gpu, const ValueKernels& kernels, DType dtype, const char* name) {
    // 100,003 values: 12,501 threads of 8, the last one short.
    constexpr std::size_t kCount = 100'003;
    constexpr std::size_t kThreads = (kCount + 7) / 8;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    struct Case {
        const char* what;
        std::vector<std::pair<std::size_t, float>> put;
        std::optional<std::int64_t> first;
    };
    const std::vector<Case> cases = {
        {"all finite", {}, std::nullopt},
        {"an infinity before a NaN", {{777, kInfinity}, {99'000, nan}}, 777},
        {"the last value", {{kCount - 1, -kInfinity}}, kCount - 1},
        {"the first value", {{0, nan}, {5, kInfinity}}, 0},
        // Thread 2's and thread 3's last values, then a later thread's earlier value.
        {"two threads' last values",
         {{7 * kThreads + 3, nan}, {7 * kThreads + 2, kInfinity}},
         7 * kThreads + 2},
        {"a lower index in a later thread",
         {{5 * kThreads, nan}, {kThreads + 9, kInfinity}},
         kThreads + 9},
    };
    const kernels::FiniteCheck check(gpu, kernels, 2);
    const runtime::Buffer clean =
        test::upload(gpu, scan_values<T>(kCount, {}), std::string(name) + " clean values");
    for (const Case& c : cases) {
        const runtime::Buffer values =
            test::upload(gpu, scan_values<T>(kCount, c.put), std::string(name) + " values");
        // Slot 0 scans the case, slot 1 the clean values in the same command buffer.
        run_on_gpu(gpu, "scan", [&](runtime::CommandBuffer& commands) {
            check.encode(commands, runtime::view(values, dtype, {kCount}), 0);
            check.encode(commands, runtime::view(clean, dtype, {kCount}), 1);
        });
        KINOMTL_EXPECT(check.first(0) == c.first && !check.first(1),
                       std::string(name) + ", " + c.what + ": found " +
                           (check.first(0) ? std::to_string(*check.first(0)) : "none"));
    }
    // The slot is cleared before each scan, so a scan after one that found a value finds none.
    run_on_gpu(gpu, "scan again", [&](runtime::CommandBuffer& commands) {
        check.encode(commands, runtime::view(clean, dtype, {kCount}), 0);
    });
    KINOMTL_EXPECT(!check.first(0), std::string(name) + ": a slot keeps an earlier verdict");
}

void check_scan_admission(runtime::Gpu& gpu, const ValueKernels& kernels) {
    const kernels::FiniteCheck check(gpu, kernels, 2);
    const runtime::Buffer values = test::upload(gpu, std::vector<float>(8), "admission values");
    refused(
        gpu,
        [&](runtime::CommandBuffer& commands) {
            check.encode(commands, runtime::view(values, DType::bf16, {8}));
        },
        "dense F16 or F32");
    refused(
        gpu,
        [&](runtime::CommandBuffer& commands) {
            runtime::TensorView strided = runtime::view(values, DType::f32, {4});
            strided.strides[0] = 2;
            check.encode(commands, strided);
        },
        "dense F16 or F32");
    refused(
        gpu,
        [&](runtime::CommandBuffer& commands) {
            check.encode(commands, runtime::view(values, DType::f32, {8}), 2);
        },
        "no slot 2");
}

// A value's bits as T: BF16 and F16 as 16-bit words, F32 as a 32-bit one.
float as_float(DType dtype, std::uint32_t bits) {
    switch (dtype) {
        case DType::bf16:
            return std::bit_cast<float>(bits << 16);
        case DType::f16:
            return static_cast<float>(std::bit_cast<_Float16>(static_cast<std::uint16_t>(bits)));
        default:
            return std::bit_cast<float>(bits);
    }
}

std::uint32_t bits_of(DType dtype, float value) {
    return dtype == DType::f16 ? std::bit_cast<std::uint16_t>(static_cast<_Float16>(value))
                               : std::bit_cast<std::uint32_t>(value);
}

// Random words of `dtype` that are not NaN, with zeros of both signs, the smallest subnormals and
// infinities among them.
std::vector<std::uint32_t> random_words(DType dtype, std::size_t count, std::uint64_t seed) {
    std::mt19937_64 random(seed);
    std::vector<std::uint32_t> words;
    const bool wide = dtype == DType::f32;
    const std::uint32_t sign = wide ? 0x80000000u : 0x8000u;
    const std::uint32_t infinity = dtype == DType::f32    ? 0x7F800000u
                                   : dtype == DType::bf16 ? 0x7F80u
                                                          : 0x7C00u;
    for (const std::uint32_t special : {0u, sign, 1u, sign | 1u, infinity, sign | infinity}) {
        words.push_back(special);
    }
    while (words.size() < count) {
        const auto word = static_cast<std::uint32_t>(random() & (wide ? 0xFFFFFFFFu : 0xFFFFu));
        if (!std::isnan(as_float(dtype, word))) {
            words.push_back(word);
        }
    }
    return words;
}

runtime::Buffer upload_words(runtime::Gpu& gpu, DType dtype, std::span<const std::uint32_t> words,
                             std::string_view label) {
    runtime::Buffer buffer = runtime::shared_buffer(gpu, words.size() * runtime::dtype_size(dtype),
                                                    runtime::Residency::activations, label);
    for (std::size_t i = 0; i < words.size(); ++i) {
        if (dtype == DType::f32) {
            buffer.bytes().store<std::uint32_t>(i, words[i]);
        } else {
            buffer.bytes().store<std::uint16_t>(i, static_cast<std::uint16_t>(words[i]));
        }
    }
    return buffer;
}

std::uint32_t word_at(const runtime::Buffer& buffer, DType dtype, std::size_t index) {
    return dtype == DType::f32 ? buffer.bytes().values<std::uint32_t>()[index]
                               : buffer.bytes().values<std::uint16_t>()[index];
}

// Copies and adds of every pair of types against the CPU, bit for bit: [rows, columns] of random
// words, each value to the destination's type through FP32.
void check_map_exact(runtime::Gpu& gpu, const ValueKernels& kernels) {
    constexpr std::int64_t kRows = 37;
    constexpr std::int64_t kColumns = 129;
    std::uint64_t seed = 20261101;
    for (const DType source : {DType::bf16, DType::f16, DType::f32}) {
        for (const DType destination : {DType::f16, DType::f32}) {
            const std::vector<std::uint32_t> words =
                random_words(source, static_cast<std::size_t>(kRows * kColumns), seed++);
            const runtime::Buffer in = upload_words(gpu, source, words, "map source");
            const runtime::Buffer out =
                runtime::shared_buffer(gpu, words.size() * runtime::dtype_size(destination),
                                       runtime::Residency::activations, "map destination");
            const std::string pair = std::string(source == DType::bf16  ? "BF16"
                                                 : source == DType::f16 ? "F16"
                                                                        : "F32") +
                                     (destination == DType::f16 ? " to F16" : " to F32");
            // An addend of zero still adds, so a negative zero ends positive, as Gemma's norm
            // weights take their offset.
            for (const ValueMap map : {ValueMap{}, ValueMap{ValueMap::Operation::add, 1.0f},
                                       ValueMap{ValueMap::Operation::add, 0.0f}}) {
                run_on_gpu(gpu, "map", [&](runtime::CommandBuffer& commands) {
                    kernels::encode_map(kernels, commands,
                                        runtime::view(in, source, {kRows, kColumns}),
                                        runtime::view(out, destination, {kRows, kColumns}), map);
                });
                const bool add = map.operation == ValueMap::Operation::add;
                std::size_t wrong = 0;
                std::size_t first_wrong = 0;
                for (std::size_t i = 0; i < words.size(); ++i) {
                    const float value = as_float(source, words[i]);
                    // Metal may flush a subnormal that arithmetic reads; a copy is no arithmetic.
                    if (add && std::fpclassify(value) == FP_SUBNORMAL) {
                        continue;
                    }
                    const std::uint32_t expected =
                        bits_of(destination, add ? value + map.addend : value);
                    if (word_at(out, destination, i) != expected && wrong++ == 0) {
                        first_wrong = i;
                    }
                }
                KINOMTL_EXPECT(wrong == 0,
                               pair + (add ? " plus " + std::to_string(map.addend) : " copy") +
                                   ": " + std::to_string(wrong) +
                                   " values differ from the CPU's, the first at " +
                                   std::to_string(first_wrong));
            }
        }
    }
}

// exp within Metal's bound, 4 ulp, against exp in double, over the range of a SnakeBeta's
// log-scale parameters and well past it; and the addend added to it after, rounded once in FP32.
void check_map_exp(runtime::Gpu& gpu, const ValueKernels& kernels) {
    std::vector<float> values;
    for (int i = -4000; i <= 4000; ++i) {
        values.push_back(static_cast<float>(i) / 200.0f);
    }
    const runtime::Buffer in = test::upload(gpu, values, "exp source");
    const auto count = static_cast<std::int64_t>(values.size());
    const auto exp_plus = [&](float addend) {
        const runtime::Buffer out = runtime::shared_buffer(
            gpu, values.size() * 4, runtime::Residency::activations, "exp output");
        run_on_gpu(gpu, "exp", [&](runtime::CommandBuffer& commands) {
            kernels::encode_map(kernels, commands, runtime::view(in, DType::f32, {count}),
                                runtime::view(out, DType::f32, {count}),
                                {ValueMap::Operation::exp_add, addend});
        });
        const auto got = out.bytes().values<float>();
        return std::vector<float>(got.begin(), got.begin() + count);
    };
    const std::vector<float> plain = exp_plus(0.0f);
    const std::vector<float> shifted = exp_plus(1e-9f);
    double worst = 0.0;
    std::size_t equal_to_cpu = 0;
    bool added = true;
    for (std::size_t i = 0; i < values.size(); ++i) {
        const double exact = std::exp(static_cast<double>(values[i]));
        const auto nearest = static_cast<float>(exact);
        const double ulp = std::nextafter(nearest, kInfinity) - nearest;
        worst = std::max(worst, std::fabs(static_cast<double>(plain[i]) - exact) / ulp);
        equal_to_cpu += plain[i] == std::exp(values[i]) ? 1 : 0;
        added = added && shifted[i] == plain[i] + 1e-9f;
    }
    std::print("exp: worst {:.3f} ulp from exact; {} of {} equal to the CPU's\n", worst,
               equal_to_cpu, values.size());
    KINOMTL_EXPECT(worst <= 4.0,
                   "exp is " + std::to_string(worst) + " ulp from exact, past Metal's 4 ulp");
    KINOMTL_EXPECT(added, "an addend is added to the exp in FP32, rounded once");
}

// Rows gathered by a table, rows repeated and reordered, of F16 as a model's registers are.
void check_map_gather(runtime::Gpu& gpu, const ValueKernels& kernels) {
    constexpr std::int64_t kSourceRows = 5;
    constexpr std::int64_t kColumns = 70;
    std::vector<_Float16> source(static_cast<std::size_t>(kSourceRows * kColumns));
    for (std::size_t i = 0; i < source.size(); ++i) {
        source[i] = static_cast<_Float16>(static_cast<float>(i) * 0.25f - 30.0f);
    }
    const std::vector<std::uint32_t> table = {4, 0, 0, 2, 4, 1, 3};
    const auto rows = static_cast<std::int64_t>(table.size());
    const runtime::Buffer in = test::upload(gpu, source, "gather source");
    const runtime::Buffer out =
        test::nan_buffer(gpu, static_cast<std::size_t>(rows * kColumns), "gather destination");
    run_on_gpu(gpu, "gather", [&](runtime::CommandBuffer& commands) {
        kernels::encode_map(kernels, commands,
                            runtime::view(in, DType::f16, {kSourceRows, kColumns}),
                            runtime::view(out, DType::f16, {rows, kColumns}), {}, table);
    });
    const auto got = out.bytes().values<std::uint16_t>();
    bool exact = true;
    for (std::int64_t k = 0; k < rows; ++k) {
        for (std::int64_t n = 0; n < kColumns; ++n) {
            exact = exact && got[static_cast<std::size_t>(k * kColumns + n)] ==
                                 std::bit_cast<std::uint16_t>(source[static_cast<std::size_t>(
                                     table[static_cast<std::size_t>(k)] * kColumns + n)]);
        }
    }
    KINOMTL_EXPECT(exact, "a gather writes each row from the source row its table names");

    const auto view = [&](const runtime::Buffer& buffer, DType dtype,
                          std::initializer_list<std::int64_t> shape) {
        return runtime::view(buffer, dtype, shape);
    };
    refused(
        gpu,
        [&](runtime::CommandBuffer& commands) {
            const std::vector<std::uint32_t> outside = {0, 5, 1, 1, 1, 1, 1};
            kernels::encode_map(kernels, commands, view(in, DType::f16, {kSourceRows, kColumns}),
                                view(out, DType::f16, {rows, kColumns}), {}, outside);
        },
        "names a row outside");
    refused(
        gpu,
        [&](runtime::CommandBuffer& commands) {
            kernels::encode_map(kernels, commands, view(in, DType::f16, {kSourceRows, kColumns}),
                                view(out, DType::f16, {rows - 1, kColumns}), {}, table);
        },
        "one table entry each");
    refused(
        gpu,
        [&](runtime::CommandBuffer& commands) {
            kernels::encode_map(kernels, commands, view(in, DType::f16, {kSourceRows, kColumns}),
                                view(out, DType::f16, {kSourceRows, kColumns - 1}));
        },
        "must have the shape of");
    refused(
        gpu,
        [&](runtime::CommandBuffer& commands) {
            kernels::encode_map(kernels, commands, view(in, DType::f16, {4}),
                                view(out, DType::bf16, {4}));
        },
        "a map writes F16 or F32, not BF16");
    refused(
        gpu,
        [&](runtime::CommandBuffer& commands) {
            runtime::TensorView unaligned = view(in, DType::f16, {4});
            ++unaligned.address;
            kernels::encode_map(kernels, commands, unaligned, view(out, DType::f16, {4}));
        },
        "aligned to its type");
}

void check_silu_mul(runtime::Gpu& gpu, const ValueKernels& kernels, std::int64_t rows,
                    std::int64_t hidden) {
    const auto count = static_cast<std::size_t>(rows * hidden);
    // Gates past where exp(-g) overflows FP32 and underflows to 0, as the scale of the products
    // allows; up values of either sign.
    const std::vector<_Float16> gate_up = test::normal_f16(2 * count, 0.0f, 4.0f, 20261109);
    const runtime::Buffer input = test::upload(gpu, gate_up, "SiLU gate/up");
    const runtime::Buffer output = test::nan_buffer(gpu, count, "SiLU out");
    run_on_gpu(gpu, "SiLU times up", [&](runtime::CommandBuffer& commands) {
        kernels::encode_silu_mul(kernels, commands,
                                 runtime::view(input, DType::f16, {rows, 2 * hidden}),
                                 runtime::view(output, DType::f16, {rows, hidden}));
    });
    std::size_t exact = 0, neighbor = 0, wrong = 0;
    for (std::int64_t r = 0; r < rows; ++r) {
        for (std::int64_t n = 0; n < hidden; ++n) {
            const auto at = static_cast<std::size_t>(r * 2 * hidden + n);
            const auto g = static_cast<double>(gate_up[at]);
            const auto u = static_cast<double>(gate_up[at + static_cast<std::size_t>(hidden)]);
            const auto activated = static_cast<_Float16>(g / (1.0 + std::exp(-g)));
            const auto got = std::bit_cast<std::uint16_t>(
                output.bytes().load<_Float16>(static_cast<std::size_t>(r * hidden + n)));
            const auto chain = [&](_Float16 a) {
                return std::bit_cast<std::uint16_t>(
                    static_cast<_Float16>(static_cast<double>(a) * u));
            };
            if (got == chain(activated)) {
                ++exact;
                continue;
            }
            const auto bits = std::bit_cast<std::uint16_t>(activated);
            bool near = false;
            for (const std::uint16_t step : {std::uint16_t(bits + 1), std::uint16_t(bits - 1)}) {
                near = near || got == chain(std::bit_cast<_Float16>(step));
            }
            ++(near ? neighbor : wrong);
        }
    }
    const std::string name =
        "SiLU times up, " + std::to_string(rows) + " x " + std::to_string(hidden);
    std::print("{}: {:d} exact, {:d} from a neighbor, {:d} neither\n", name.c_str(), exact,
               neighbor, wrong);
    KINOMTL_EXPECT(
        wrong == 0 && neighbor * 100 <= count,
        name + ": every output is round(round(silu(g)) * u), at most 1% from a neighbor");
}

void check_silu_mul_admission(runtime::Gpu& gpu, const ValueKernels& kernels) {
    const runtime::Buffer storage = test::upload(gpu, std::vector<_Float16>(64), "SiLU admission");
    refused(
        gpu,
        [&](runtime::CommandBuffer& commands) {
            kernels::encode_silu_mul(kernels, commands, runtime::view(storage, DType::f16, {2, 12}),
                                     runtime::view(storage, DType::f16, {2, 6}, 64));
        },
        "hidden a multiple of 4");
    refused(
        gpu,
        [&](runtime::CommandBuffer& commands) {
            kernels::encode_silu_mul(kernels, commands, runtime::view(storage, DType::f16, {2, 8}),
                                     runtime::view(storage, DType::f16, {3, 4}, 64));
        },
        "[rows, 2 * hidden] into [rows, hidden]");
    refused(
        gpu,
        [&](runtime::CommandBuffer& commands) {
            kernels::encode_silu_mul(kernels, commands,
                                     runtime::view(storage, DType::f16, {2, 8}, 2),
                                     runtime::view(storage, DType::f16, {2, 4}, 64));
        },
        "8-byte aligned F16 rows");
}

}  // namespace

int main() {
    return kinomtl::test::run("values", [] {
        runtime::Gpu gpu;
        const ValueKernels kernels(gpu);
        check_fill(gpu, kernels);
        check_scan<_Float16>(gpu, kernels, DType::f16, "F16");
        check_scan<float>(gpu, kernels, DType::f32, "F32");
        check_scan_admission(gpu, kernels);
        check_map_exact(gpu, kernels);
        check_map_exp(gpu, kernels);
        check_map_gather(gpu, kernels);
        // The decoder's hidden widths: stage 1's 8192, stage 2's 4096, stages 3 and 4's 2048 and
        // stage 5's 1024; then 36, which leaves most of a threadgroup's threads idle.
        for (const auto [rows, hidden] : {std::pair<std::int64_t, std::int64_t>{3, 8192},
                                          {5, 4096},
                                          {7, 2048},
                                          {13, 1024},
                                          {9, 36}}) {
            check_silu_mul(gpu, kernels, rows, hidden);
        }
        check_silu_mul_admission(gpu, kernels);
    });
}
