// Temporal coherence's kernels against the same sums in double: per head and grid position, the
// sum over the grid's frames of (1 - A_ii) / (n - 1), A_i the softmax over i's window of its query
// against the keys at that position, every window n = min(W, F) frames that slides inside the clip
// at its ends; then the cross-frame intensity (CFI), the gain max(1, (tau + n) x CFI) and the gate
// rows times the gain. Windows of 3, 9 and 41 frames sliding at both ends of longer clips, the
// last wider than a SIMD group's 32 lanes; a 9-frame window over clips of 5, 7 and 9 frames, which
// holds the whole clip, the last two with the same bits as the whole clip's; and the whole clip,
// over clips of up to 200 latent frames, past the 112 frames a kernel holding every frame's keys
// in threadgroup memory could take. Queries that favor their own frame so strongly that 1 - A_ii
// is near e^-20, which the kernel keeps to its digits; keys of zeros, whose even attention gives
// the CFI 1 / n and the gain 1 + tau / n at every clip length; grid tokens followed by others the
// kernel must not read. Each position's and head's partial sum lies within 1e-4 of its own size
// of the double sum, the CFI and the gain within 1e-5; the gate rows are the gain times the gate
// rows, bit for bit, and the gate rows themselves where the gain is 1. Two runs give the same
// bits. Grids, windows, taus and buffers the kernels cannot take are refused.
#include "engine/models/ltx2/kernels/coherence.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <print>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/engine/models/ltx2/coherence_reference.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using ltx2::CoherenceGrid;
using ltx2::CoherenceKernels;
using runtime::Buffer;
using runtime::DType;
using test::upload;

constexpr std::int64_t kHeadDim = 128;

struct Case {
    const char* name;
    std::int64_t frames;
    std::int64_t positions;
    int heads;
    std::int64_t window;  // 0: the whole clip
    double tau;
    // Each key is `self` times its token's query plus `noise` times unit noise: the larger `self`,
    // the more each frame favors itself; both 0, keys of zeros and even attention.
    float self;
    std::uint64_t seed;
    float noise = 1.0f;
};

double relative(double a, double b) { return std::abs(a - b) / std::max(std::abs(b), 1e-300); }

// One run of both kernels on a case's rows: the partials, the record and the scaled gate rows.
struct Run {
    std::vector<float> partials;
    float cfi = 0.0f;
    float gain = 0.0f;
    std::vector<float> scaled;
};

bool same_bits(const Run& a, const Run& b) {
    return std::ranges::equal(std::as_bytes(std::span(a.partials)),
                              std::as_bytes(std::span(b.partials))) &&
           std::bit_cast<std::uint32_t>(a.cfi) == std::bit_cast<std::uint32_t>(b.cfi) &&
           std::bit_cast<std::uint32_t>(a.gain) == std::bit_cast<std::uint32_t>(b.gain) &&
           std::ranges::equal(std::as_bytes(std::span(a.scaled)),
                              std::as_bytes(std::span(b.scaled)));
}

// Checks a case against the double reference and returns its first run.
Run check(runtime::Gpu& gpu, const CoherenceKernels& kernels, const Case& c) {
    const std::int64_t row = c.heads * kHeadDim;
    // Seven tokens after the grid, as a stage's appended conditions, which the kernels skip.
    const std::int64_t tokens = c.frames * c.positions + 7;
    const auto count = static_cast<std::size_t>(tokens * row);
    const std::vector<_Float16> q = test::normal_f16(count, 0.0f, 1.0f, c.seed);
    std::vector<_Float16> k = test::normal_f16(count, 0.0f, 1.0f, c.seed + 1);
    for (std::size_t i = 0; i < count; ++i) {
        k[i] = static_cast<_Float16>(c.self * static_cast<float>(q[i]) +
                                     c.noise * static_cast<float>(k[i]));
    }
    const Buffer q_buffer = upload(gpu, q, "coherence test queries");
    const Buffer k_buffer = upload(gpu, k, "coherence test keys");
    // Two timesteps' gate rows of 72 values, 80 apart, as a block's rows hold them.
    constexpr std::int64_t kTimesteps = 2, kWidth = 72, kStride = 80;
    std::vector<float> gate(static_cast<std::size_t>(kTimesteps * kStride));
    std::mt19937_64 generator(c.seed + 2);
    std::normal_distribution<float> normal(0.0f, 0.4f);
    for (float& value : gate) {
        value = normal(generator);
    }
    const Buffer gate_buffer = upload(gpu, gate, "coherence test gate rows");
    const CoherenceGrid grid{c.frames, c.positions};
    const auto run = [&] {
        const std::vector<float> nans(static_cast<std::size_t>(c.positions * c.heads),
                                      std::numeric_limits<float>::quiet_NaN());
        const Buffer partials = upload(gpu, nans, "coherence test partials");
        const Buffer scaled =
            upload(gpu, std::vector<float>(static_cast<std::size_t>(kTimesteps * kWidth), -1.0f),
                   "coherence test scaled gate");
        const Buffer record = upload(gpu, std::vector<float>(4, -1.0f), "coherence test record");
        runtime::TensorView gate_view =
            runtime::view(gate_buffer, DType::f32, {kTimesteps, kWidth});
        gate_view.strides[0] = kStride;
        runtime::CommandBuffer commands = gpu.begin(std::string("coherence test: ") + c.name);
        ltx2::encode_coherence_partials(
            kernels, commands, runtime::view(q_buffer, DType::f16, {tokens, row}),
            runtime::view(k_buffer, DType::f16, {tokens, row}), grid, c.window,
            runtime::view(partials, DType::f32, {c.positions, c.heads}));
        ltx2::encode_coherence_finalize(
            kernels, commands, runtime::view(partials, DType::f32, {c.positions, c.heads}), grid,
            c.window, c.tau, gate_view, runtime::view(scaled, DType::f32, {kTimesteps, kWidth}),
            runtime::view(record, DType::f32, {2}));
        gpu.wait(gpu.commit(commands));
        Run out;
        out.partials = test::snapshot<float>(partials);
        out.partials.resize(static_cast<std::size_t>(c.positions * c.heads));
        out.cfi = record.bytes().load<float>(0);
        out.gain = record.bytes().load<float>(1);
        out.scaled = test::snapshot<float>(scaled);
        out.scaled.resize(static_cast<std::size_t>(kTimesteps * kWidth));
        return out;
    };
    const Run first = run();
    const Run again = run();

    const std::vector<double> expected = test::coherence_partials(
        std::span<const _Float16>(q), std::span<const _Float16>(k), c.heads,
        static_cast<int>(kHeadDim), c.frames, c.positions, c.window);
    double worst = 0.0, gpu_total = 0.0;
    bool finite = true;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        finite = finite && std::isfinite(first.partials[i]);
        worst = std::max(worst, relative(first.partials[i], expected[i]));
        gpu_total += first.partials[i];
    }
    const double frames = static_cast<double>(ltx2::coherence_window_frames(c.window, c.frames));
    const double cfi = test::coherence_cfi(expected, c.frames);
    const double gain = test::coherence_gain(c.tau, c.window, c.frames, cfi);
    std::println(
        "{}: partials within {:.2e}, CFI {:.6g} (double {:.6g}), gain {:.6g} (double {:.6g})",
        c.name, worst, first.cfi, cfi, first.gain, gain);
    KINOMTL_EXPECT(finite && worst <= 1e-4,
                   std::string(c.name) + ": every partial sum within 1e-4 of the double sum, not " +
                       std::to_string(worst));
    KINOMTL_EXPECT(relative(first.cfi, cfi) <= 1e-5 &&
                       relative(first.cfi, gpu_total / static_cast<double>(c.positions * c.heads *
                                                                           c.frames)) <= 1e-6,
                   std::string(c.name) +
                       ": the CFI within 1e-5 of the double one, and 1e-6 of its "
                       "partials' sum");
    KINOMTL_EXPECT(
        relative(first.gain, gain) <= 1e-5 &&
            first.gain == std::max(1.0f, (static_cast<float>(c.tau) + static_cast<float>(frames)) *
                                             first.cfi),
        std::string(c.name) +
            ": the gain within 1e-5 of the double one, and "
            "max(1, (tau + W) x CFI) of its own CFI");
    bool scaled = true, unchanged = true;
    for (std::int64_t t = 0; t < kTimesteps; ++t) {
        for (std::int64_t n = 0; n < kWidth; ++n) {
            const float value = gate[static_cast<std::size_t>(t * kStride + n)];
            const float out = first.scaled[static_cast<std::size_t>(t * kWidth + n)];
            scaled = scaled && out == first.gain * value;
            unchanged = unchanged &&
                        std::bit_cast<std::uint32_t>(out) == std::bit_cast<std::uint32_t>(value);
        }
    }
    KINOMTL_EXPECT(scaled, std::string(c.name) + ": each gate row times the gain, bit for bit");
    KINOMTL_EXPECT(first.gain != 1.0f || unchanged,
                   std::string(c.name) + ": at gain 1, the gate rows as they were");
    KINOMTL_EXPECT(same_bits(first, again), std::string(c.name) + ": two runs give the same bits");
    return first;
}

void check_refusals(runtime::Gpu& gpu, const CoherenceKernels& kernels) {
    const std::int64_t row = 2 * kHeadDim;
    const Buffer rows = upload(gpu, test::normal_f16(static_cast<std::size_t>(40 * row), 0, 1, 9),
                               "coherence refusal rows");
    const Buffer partials = upload(gpu, std::vector<float>(64), "coherence refusal partials");
    const Buffer gate = upload(gpu, std::vector<float>(64), "coherence refusal gate");
    const Buffer scaled = upload(gpu, std::vector<float>(64), "coherence refusal scaled");
    const Buffer record = upload(gpu, std::vector<float>(4), "coherence refusal record");
    const runtime::TensorView q = runtime::view(rows, DType::f16, {40, row});
    const auto partials_of = [&](std::int64_t positions) {
        return runtime::view(partials, DType::f32, {positions, 2});
    };
    const auto partials_call = [&](CoherenceGrid grid, std::int64_t window,
                                   const runtime::TensorView& keys) {
        runtime::CommandBuffer commands = gpu.begin("coherence test: refused partials");
        ltx2::encode_coherence_partials(kernels, commands, q, keys, grid, window,
                                        partials_of(grid.positions));
    };
    const auto finalize_call = [&](double tau, const runtime::TensorView& gate_view) {
        runtime::CommandBuffer commands = gpu.begin("coherence test: refused finalize");
        ltx2::encode_coherence_finalize(kernels, commands, partials_of(4), {10, 4}, 9, tau,
                                        gate_view, runtime::view(scaled, DType::f32, {2, 8}),
                                        runtime::view(record, DType::f32, {2}));
    };
    test::expect_refused([&] { partials_call({1, 4}, 9, q); }, "a grid of one frame",
                         "2 to 65536 frames");
    test::expect_refused([&] { partials_call({10, 4}, 8, q); }, "an even window", "an odd number");
    test::expect_refused([&] { partials_call({10, 4}, 1, q); }, "a window of one frame",
                         "an odd number");
    test::expect_refused([&] { partials_call({10, 5}, 9, q); }, "a grid past the rows' tokens",
                         "do not hold a grid");
    test::expect_refused(
        [&] { partials_call({10, 4}, 9, runtime::view(rows, DType::f16, {20, 2 * row})); },
        "keys of another shape", "the keys must be the queries' shape");
    test::expect_refused(
        [&] {
            runtime::CommandBuffer commands = gpu.begin("coherence test: refused heads");
            ltx2::encode_coherence_partials(
                kernels, commands, runtime::view(rows, DType::f16, {80, 64}),
                runtime::view(rows, DType::f16, {80, 64}), {10, 4}, 9, partials_of(4));
        },
        "heads that are not 128 wide", "heads x 128");
    const runtime::TensorView gate_rows = runtime::view(gate, DType::f32, {2, 8});
    test::expect_refused([&] { finalize_call(0.0, gate_rows); }, "tau 0, which is off", "above 0");
    test::expect_refused(
        [&] { finalize_call(std::numeric_limits<double>::quiet_NaN(), gate_rows); },
        "a tau that is not finite", "finite");
    runtime::TensorView close = gate_rows;
    close.strides[0] = 4;
    test::expect_refused([&] { finalize_call(4.0, close); }, "gate rows closer than a row",
                         "at least a row apart");
}

}  // namespace

int main() {
    return kinomtl::test::run("coherence", [] {
        runtime::Gpu gpu;
        const CoherenceKernels kernels(gpu);
        const Case cases[] = {
            {"a 9-frame window sliding over 16 frames", 16, 12, 2, 9, 4.0, 0.05f, 101},
            {"3-frame windows sliding over 16 frames", 16, 12, 2, 3, 2.0, 0.05f, 102},
            {"the whole clip of 16 frames", 16, 12, 2, 0, 4.0, 0.05f, 103},
            {"a 9-frame window over a 5-frame clip", 5, 12, 3, 9, 4.0, 0.05f, 104},
            {"the whole clip of 120 frames", 120, 3, 2, 0, 4.0, 0.05f, 105},
            {"a 9-frame window sliding over 150 frames", 150, 3, 2, 9, 4.0, 0.05f, 106},
            {"a 41-frame window sliding over 60 frames", 60, 2, 2, 41, 4.0, 0.05f, 107},
            {"the whole clip of 200 frames", 200, 2, 2, 0, 7.0, 0.05f, 108},
            {"frames that favor themselves, gain 1", 16, 12, 2, 9, 4.0, 3.0f, 109},
            {"spread attention, a large gain", 16, 12, 2, 9, 10.0, 0.0f, 110},
        };
        for (const Case& c : cases) {
            (void)check(gpu, kernels, c);
        }
        // A 9-frame window over a clip of 9 frames or fewer holds the whole clip, so it gives the
        // whole clip's bits: the same windows and the same n in the gain.
        const Case pairs[][2] = {
            {{"a 9-frame window over a 9-frame clip", 9, 12, 2, 9, 4.0, 0.05f, 111},
             {"the whole clip of 9 frames", 9, 12, 2, 0, 4.0, 0.05f, 111}},
            {{"a 9-frame window over a 7-frame clip", 7, 12, 2, 9, 4.0, 0.05f, 112},
             {"the whole clip of 7 frames", 7, 12, 2, 0, 4.0, 0.05f, 112}},
        };
        for (const auto& [nine, whole] : pairs) {
            const Run windowed = check(gpu, kernels, nine);
            const Run all = check(gpu, kernels, whole);
            KINOMTL_EXPECT(same_bits(windowed, all),
                           std::string(nine.name) + ": the bits of " + whole.name);
        }
        // Keys of zeros: every frame spreads its attention evenly over its window's n frames, so
        // the CFI is 1 / n and the gain 1 + tau / n, n = min(W, F), wherever a frame sits.
        struct Even {
            Case c;
            std::int64_t n;
        };
        for (const Even& e : {
                 Even{{"even attention, 9-frame windows over 16 frames", 16, 6, 2, 9, 4.0, 0.0f,
                       113, 0.0f},
                      9},
                 Even{{"even attention, 3-frame windows over 4 frames", 4, 6, 2, 3, 4.0, 0.0f, 114,
                       0.0f},
                      3},
                 Even{{"even attention, a 9-frame window over a 5-frame clip", 5, 6, 2, 9, 4.0,
                       0.0f, 115, 0.0f},
                      5},
                 Even{{"even attention, the whole clip of 12 frames", 12, 6, 2, 0, 4.0, 0.0f, 116,
                       0.0f},
                      12},
             }) {
            const Run run = check(gpu, kernels, e.c);
            const double n = static_cast<double>(e.n);
            KINOMTL_EXPECT(
                relative(run.cfi, 1.0 / n) <= 1e-6 && relative(run.gain, 1.0 + e.c.tau / n) <= 1e-6,
                std::string(e.c.name) + ": the CFI 1 / " + std::to_string(e.n) +
                    " and the gain 1 + tau / " + std::to_string(e.n) + ", not " +
                    std::to_string(run.cfi) + " and " + std::to_string(run.gain));
        }
        check_refusals(gpu, kernels);
    });
}
