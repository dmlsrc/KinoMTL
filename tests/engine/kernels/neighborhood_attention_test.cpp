// Exact 3-D neighborhood attention against each query's window in double, on heads of 64: the
// windows LTX's diffusion decoder uses and others, both kernels, query blocks cut by every edge of
// the grid, grids equal to their window and narrower than a key run, every head count from 1 to
// 32, rows at strides of their own as columns of wider buffers, and the output written over the
// queries, which gives the same bits as a separate output. Each output lies within its bound of
// the exact value (attention_bound). A large key and value outside a query's window leave its
// output's bits unchanged. Which kernel a grid takes, and calls the kernels cannot run, each
// refused for its reason.
#include "engine/kernels/neighborhood_attention.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <print>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/engine/kernels/neighborhood_attention_reference.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/fp16_tolerance.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/parallel.hpp"

namespace {

using namespace kinomtl;
using kernels::Extents3;
using kernels::NeighborhoodAttention;
using runtime::Buffer;
using runtime::DType;
using runtime::TensorView;

constexpr std::int64_t kDim = test::kNeighborhoodHeadDim;

std::size_t at(std::int64_t index) { return static_cast<std::size_t>(index); }

std::string text(Extents3 extents) {
    return std::to_string(extents.frames) + "x" + std::to_string(extents.height) + "x" +
           std::to_string(extents.width);
}

// A call's inputs, dense [tokens, heads * 64]: queries scaled as the decoder scales them, by 1/8,
// so `spread` 1 gives scores of unit variance and larger spreads move rows' maxima.
struct Inputs {
    Extents3 grid;
    int heads = 0;
    std::vector<_Float16> q, k, v;

    std::int64_t width() const { return std::int64_t{heads} * kDim; }
};

Inputs make_inputs(Extents3 grid, int heads, float spread, std::uint64_t seed) {
    const auto count = at(grid.count() * heads * kDim);
    return {grid, heads, test::normal_f16(count, 0.0f, 0.125f * spread, seed),
            test::normal_f16(count, 0.0f, spread, seed + 1),
            test::normal_f16(count, 0.0f, 1.0f, seed + 2)};
}

struct Expected {
    std::vector<double> exact;
    std::vector<double> bound;
};

// Each query's softmax over its window in double, and each output's bound; every (token, head)
// on a core of its own.
Expected reference(const Inputs& in, Extents3 window) {
    const std::int64_t width = in.width();
    const std::int64_t tokens = in.grid.count();
    const std::vector<double> q(in.q.begin(), in.q.end());
    const std::vector<double> k(in.k.begin(), in.k.end());
    const std::vector<double> v(in.v.begin(), in.v.end());
    const auto channel = [width](const std::vector<double>& rows) {
        return [&rows, width](std::int64_t token, std::int64_t c) {
            return rows[at(token * width + c)];
        };
    };
    Expected expected{std::vector<double>(at(tokens * width)),
                      std::vector<double>(at(tokens * width))};
    test::parallel_for(at(tokens * in.heads), [&](std::size_t item) {
        const auto token = static_cast<std::int64_t>(item) / in.heads;
        const std::int64_t head = static_cast<std::int64_t>(item) % in.heads;
        const std::size_t first = at(token * width + head * kDim);
        test::window_attention(in.grid, window, token, head, channel(q), channel(k), channel(v),
                               std::span(expected.exact).subspan(first, at(kDim)),
                               std::span(expected.bound).subspan(first, at(kDim)));
    });
    return expected;
}

// Where a call's tensors lie. Unused memory around them holds NaNs, so a read outside a tensor,
// such as a key run read past a narrow grid's last row, or an output left unwritten shows.
enum class Layout {
    dense,         // each tensor dense, Q, K and V one after another in one buffer, each followed
                   // by 16 rows of NaNs
    columns,       // Q, K and V as padded column ranges of one buffer's rows, the output at a
                   // stride and column of its own
    over_queries,  // the same, the output written over the queries
};

// A view of rows of `width` FP16 values, `stride` elements apart, from element `first`.
TensorView rows_view(const Buffer& buffer, std::int64_t tokens, std::int64_t width,
                     std::int64_t stride, std::int64_t first) {
    TensorView view = TensorView::dense(DType::f16, std::array{tokens, width},
                                        buffer.gpu_address() + 2 * at(first), {});
    view.strides[0] = stride;
    return view;
}

// `rows` [tokens, width] placed `stride` apart from element `first` of `image`.
void place(std::vector<_Float16>& image, const std::vector<_Float16>& rows, std::int64_t tokens,
           std::int64_t width, std::int64_t stride, std::int64_t first) {
    for (std::int64_t t = 0; t < tokens; ++t) {
        std::copy_n(rows.begin() + t * width, width, image.begin() + first + t * stride);
    }
}

// Runs one call in `layout` and returns its output, dense [tokens, heads * 64].
std::vector<_Float16> run(runtime::Gpu& gpu, const NeighborhoodAttention& attention,
                          const Inputs& in, Layout layout, const std::string& label) {
    const std::int64_t tokens = in.grid.count();
    const std::int64_t width = in.width();
    // Strides and columns that are multiples of 4 elements, with 4 to 12 elements between them,
    // and 16 rows past each tensor's last.
    const bool dense = layout == Layout::dense;
    const std::int64_t stride = dense ? width : 3 * width + 12;
    const std::int64_t region = (tokens + 16) * width;
    const std::array<std::int64_t, 3> first =
        dense ? std::array{std::int64_t{0}, region, 2 * region}
              : std::array{std::int64_t{4}, width + 8, 2 * width + 12};
    std::vector<_Float16> image(at(dense ? 3 * region : (tokens + 16) * stride), test::fp16_nan());
    place(image, in.q, tokens, width, stride, first[0]);
    place(image, in.k, tokens, width, stride, first[1]);
    place(image, in.v, tokens, width, stride, first[2]);
    const Buffer inputs = test::upload(gpu, image, "neighborhood attention inputs");
    const std::int64_t out_stride = dense ? width : width + 8;
    const std::int64_t out_first = dense ? 0 : 4;
    const Buffer outputs =
        test::nan_buffer(gpu, at(tokens * out_stride), "neighborhood attention output");
    const TensorView q = rows_view(inputs, tokens, width, stride, first[0]);
    const TensorView out = layout == Layout::over_queries
                               ? q
                               : rows_view(outputs, tokens, width, out_stride, out_first);
    runtime::CommandBuffer commands = gpu.begin("neighborhood attention test: " + label);
    attention.encode(commands, q, rows_view(inputs, tokens, width, stride, first[1]),
                     rows_view(inputs, tokens, width, stride, first[2]), out, in.grid);
    gpu.wait(gpu.commit(commands));

    const std::vector<_Float16> written =
        test::snapshot<_Float16>(layout == Layout::over_queries ? inputs : outputs);
    const std::int64_t read_stride = layout == Layout::over_queries ? stride : out_stride;
    const std::int64_t read_first = layout == Layout::over_queries ? first[0] : out_first;
    std::vector<_Float16> result(at(tokens * width));
    for (std::int64_t t = 0; t < tokens; ++t) {
        std::copy_n(written.begin() + read_first + t * read_stride, width,
                    result.begin() + t * width);
    }
    return result;
}

void expect_close(const std::vector<_Float16>& output, const Expected& expected,
                  const std::string& name) {
    test::BoundAgreement agreement;
    double error_squares = 0.0, exact_squares = 0.0;
    for (std::size_t i = 0; i < output.size(); ++i) {
        const auto value = static_cast<double>(output[i]);
        agreement.add(i, value, expected.exact[i], expected.bound[i]);
        error_squares += (value - expected.exact[i]) * (value - expected.exact[i]);
        exact_squares += expected.exact[i] * expected.exact[i];
    }
    std::print("{}: relative L2 {:.2e}\n", name, std::sqrt(error_squares / exact_squares));
    test::expect_agreement(agreement, name);
}

struct Case {
    Extents3 window;
    Extents3 grid;
    int heads;
    float spread;
    std::uint64_t seed;
    Layout layout = Layout::dense;
};

void check(runtime::Gpu& gpu, const Case& c) {
    const NeighborhoodAttention attention(gpu, c.heads, c.window);
    const Inputs in = make_inputs(c.grid, c.heads, c.spread, c.seed);
    const bool patches = attention.kernel_for(c.grid) == NeighborhoodAttention::Kernel::patches;
    const std::string name = text(c.window) + " on " + text(c.grid) + ", " +
                             std::to_string(c.heads) + " heads, " + (patches ? "patches" : "runs") +
                             (c.layout == Layout::dense     ? ""
                              : c.layout == Layout::columns ? ", columns of one buffer"
                                                            : ", over the queries");
    expect_close(run(gpu, attention, in, c.layout, name), reference(in, c.window), name);
}

// The output written over the queries is the output a separate buffer takes, bit for bit.
void check_over_queries(runtime::Gpu& gpu, Extents3 window, Extents3 grid, int heads) {
    const NeighborhoodAttention attention(gpu, heads, window);
    const Inputs in = make_inputs(grid, heads, 1.5f, 91);
    const std::string name = text(window) + " on " + text(grid) + " over the queries";
    const std::vector<_Float16> apart = run(gpu, attention, in, Layout::columns, name);
    const std::vector<_Float16> over = run(gpu, attention, in, Layout::over_queries, name);
    std::size_t differing = 0;
    for (std::size_t i = 0; i < apart.size(); ++i) {
        differing +=
            std::bit_cast<std::uint16_t>(apart[i]) != std::bit_cast<std::uint16_t>(over[i]);
    }
    std::print("{}: {:d} of {:d} outputs differ from a separate output's\n", name, differing,
               apart.size());
    KINOMTL_EXPECT(differing == 0, name +
                                       ": the output over the queries differs from the "
                                       "output in a separate buffer");
}

// A key and value far larger than the rest at one token: every query whose window leaves that
// token out keeps the bits it has without it, and the rest still match the exact attention.
void check_spike(runtime::Gpu& gpu, Extents3 window, Extents3 grid, Extents3 spike) {
    const int heads = 2;
    const NeighborhoodAttention attention(gpu, heads, window);
    const Inputs plain = make_inputs(grid, heads, 1.0f, 81);
    Inputs spiked = plain;
    const std::int64_t width = plain.width();
    const std::int64_t spike_token =
        (spike.frames * grid.height + spike.height) * grid.width + spike.width;
    for (std::int64_t c = 0; c < width; ++c) {
        spiked.k[at(spike_token * width + c)] = static_cast<_Float16>(30.0f);
        spiked.v[at(spike_token * width + c)] = static_cast<_Float16>(60000.0f);
    }
    const std::string name = text(window) + " on " + text(grid) + " with a spike at " + text(spike);
    const std::vector<_Float16> before = run(gpu, attention, plain, Layout::dense, name);
    const std::vector<_Float16> after = run(gpu, attention, spiked, Layout::dense, name);
    expect_close(after, reference(spiked, window), name);
    std::int64_t outside = 0, inside = 0, changed = 0;
    std::size_t moved = 0;
    for (std::int64_t token = 0; token < grid.count(); ++token) {
        const std::int64_t t = token / (grid.height * grid.width);
        const std::int64_t h = token / grid.width % grid.height;
        const std::int64_t w = token % grid.width;
        const auto sees = [](std::int64_t i, std::int64_t size, std::int64_t length,
                             std::int64_t s) {
            const std::int64_t start = test::window_start(i, size, length);
            return s >= start && s < start + size;
        };
        const bool seen = sees(t, window.frames, grid.frames, spike.frames) &&
                          sees(h, window.height, grid.height, spike.height) &&
                          sees(w, window.width, grid.width, spike.width);
        bool same = true;
        for (std::int64_t c = 0; c < width; ++c) {
            same = same && std::bit_cast<std::uint16_t>(before[at(token * width + c)]) ==
                               std::bit_cast<std::uint16_t>(after[at(token * width + c)]);
        }
        if (seen) {
            ++inside;
            changed += same ? 0 : 1;
        } else {
            ++outside;
            moved += same ? 0 : 1;
        }
    }
    std::print("{}: {:d} queries see it ({:d} changed), {:d} do not ({:d} changed)\n", name, inside,
               changed, outside, moved);
    KINOMTL_EXPECT(moved == 0, name + ": a query whose window leaves the spike out changed");
    KINOMTL_EXPECT(inside > 0 && changed > 0 && outside > 0,
                   name + ": the spike must change the queries that see it, and some must not");
}

void check_kernel_choice(runtime::Gpu& gpu) {
    using Kernel = NeighborhoodAttention::Kernel;
    const NeighborhoodAttention large(gpu, 1, {11, 11, 11});
    KINOMTL_EXPECT(large.kernel_for({18, 12, 12}) == Kernel::patches,
                   "the 11x11x11 window takes the patches kernel from 18x12x12");
    KINOMTL_EXPECT(large.kernel_for({121, 112, 192}) == Kernel::patches,
                   "the 11x11x11 window takes the patches kernel at the decoder's last stage");
    for (const Extents3 grid : {Extents3{17, 12, 12}, Extents3{18, 11, 12}, Extents3{18, 12, 11}}) {
        KINOMTL_EXPECT(large.kernel_for(grid) == Kernel::runs,
                       "the 11x11x11 window takes the runs kernel on " + text(grid));
    }
    const NeighborhoodAttention small(gpu, 1, {3, 7, 7});
    KINOMTL_EXPECT(small.kernel_for({121, 112, 192}) == Kernel::runs,
                   "a 3x7x7 window takes the runs kernel");
    for (const auto& [window, block] : {std::pair{Extents3{3, 7, 7}, Extents3{2, 2, 8}},
                                        std::pair{Extents3{3, 5, 5}, Extents3{1, 4, 8}},
                                        std::pair{Extents3{11, 11, 11}, Extents3{4, 2, 4}},
                                        std::pair{Extents3{5, 9, 9}, Extents3{4, 1, 8}},
                                        std::pair{Extents3{7, 3, 11}, Extents3{4, 2, 4}}}) {
        KINOMTL_EXPECT(NeighborhoodAttention(gpu, 1, window).run_block() == block,
                       "the runs kernel takes " + text(window) + " in blocks of " + text(block));
    }
}

void check_refusals(runtime::Gpu& gpu) {
    for (const Extents3 window :
         {Extents3{2, 7, 7}, Extents3{3, 13, 5}, Extents3{3, 5, 0}, Extents3{-1, 5, 5}}) {
        test::expect_refused([&] { NeighborhoodAttention(gpu, 1, window); },
                             "a " + text(window) + " window",
                             "the window must be odd from 1 to 11");
    }
    test::expect_refused([&] { NeighborhoodAttention(gpu, 0, {3, 5, 5}); }, "no heads",
                         "heads must be from 1 to 2097152, not 0");

    const NeighborhoodAttention attention(gpu, 2, {3, 5, 5});
    const Extents3 grid{3, 5, 6};
    const std::int64_t tokens = grid.count(), width = 128;
    Buffer storage =
        test::shared(gpu, at(2 * 8 * tokens * width), "neighborhood attention refusals");
    const auto rows = [&](std::int64_t first, std::int64_t count = 90, std::int64_t columns = 128,
                          std::int64_t stride = 128, DType dtype = DType::f16) {
        TensorView view = TensorView::dense(dtype, std::array{count, columns},
                                            storage.gpu_address() + 2 * at(first), {});
        view.strides[0] = stride;
        return view;
    };
    const std::array<TensorView, 4> valid{rows(0), rows(tokens * width), rows(2 * tokens * width),
                                          rows(3 * tokens * width)};
    const auto encode = [&](std::array<TensorView, 4> views, Extents3 call_grid) {
        runtime::CommandBuffer commands = gpu.begin("neighborhood attention refusal");
        attention.encode(commands, views[0], views[1], views[2], views[3], call_grid);
    };
    const auto with = [&](std::size_t index, const TensorView& view) {
        auto views = valid;
        views[index] = view;
        return views;
    };
    encode(valid, grid);
    encode(with(3, valid[0]), grid);  // the output over the queries
    const std::array names{"the queries", "the keys", "the values", "the output"};
    for (std::size_t i = 0; i < valid.size(); ++i) {
        const std::int64_t first = static_cast<std::int64_t>(i) * tokens * width;
        test::expect_refused([&] { encode(with(i, rows(first + 1)), grid); },
                             std::string(names[i]) + " off 8-byte alignment", "8-byte aligned");
        test::expect_refused([&] { encode(with(i, rows(first, 90, 128, 130)), grid); },
                             std::string(names[i]) + " at a stride off a multiple of 4",
                             "a multiple of 4");
        test::expect_refused([&] { encode(with(i, rows(first, 90, 128, 120)), grid); },
                             std::string(names[i]) + " at a stride below their width",
                             "F16 [90, 128]");
        test::expect_refused([&] { encode(with(i, rows(first, 90, 64, 128)), grid); },
                             std::string(names[i]) + " one head wide", "F16 [90, 128]");
        test::expect_refused([&] { encode(with(i, rows(first, 89)), grid); },
                             std::string(names[i]) + " short of the grid's tokens",
                             "F16 [90, 128]");
        test::expect_refused([&] { encode(with(i, rows(first, 90, 128, 128, DType::bf16)), grid); },
                             std::string(names[i]) + " in BF16", "F16 [90, 128]");
    }
    test::expect_refused([&] { encode(valid, {3, 5, 4}); }, "a grid narrower than the window",
                         "every axis of the grid must hold the window's 3x5x5");
    test::expect_refused([&] { encode(valid, {2, 9, 5}); }, "a grid shorter than the window",
                         "every axis of the grid must hold the window's 3x5x5");
    test::expect_refused([&] { encode(with(3, valid[1]), grid); }, "an output over the keys",
                         "must not share memory with the keys or values");
    test::expect_refused([&] { encode(with(3, rows(2 * tokens * width + 64)), grid); },
                         "an output overlapping the values",
                         "must not share memory with the keys or values");
    // The queries' address at another stride is not the queries.
    TensorView wide_queries = rows(0, 90, 128, 256);
    TensorView wide_output = rows(0, 90, 128, 128);
    test::expect_refused(
        [&] {
            runtime::CommandBuffer commands = gpu.begin("neighborhood attention refusal");
            attention.encode(commands, wide_queries, valid[1], valid[2], wide_output, grid);
        },
        "an output at the queries' address and another stride", "the output must be the queries");
    // Column ranges of one buffer's rows share no memory: the output beside the keys is admitted.
    const TensorView keys = rows(4 * tokens * width, 90, 128, 256);
    const TensorView beside = rows(4 * tokens * width + 128, 90, 128, 256);
    {
        runtime::CommandBuffer commands = gpu.begin("neighborhood attention columns");
        attention.encode(commands, valid[0], keys, valid[2], beside, grid);
    }
    // More tokens than 32-bit indices reach: only metadata is large.
    const Extents3 huge{1 << 11, 1 << 10, 1 << 10};
    const auto huge_rows = [&](std::int64_t first) { return rows(first, huge.count(), 128, 128); };
    test::expect_refused(
        [&] { encode({huge_rows(0), huge_rows(0), huge_rows(0), huge_rows(0)}, huge); },
        "a grid past 32-bit token indices", "a grid holds at most 2147483647 tokens");
}

}  // namespace

int main() {
    return kinomtl::test::run("neighborhood_attention", [] {
        runtime::Gpu gpu;
        // The decoder's windows on grids that cut query blocks at every edge, even and odd sides.
        check(gpu, {{3, 7, 7}, {5, 9, 18}, 2, 1.0f, 11});
        check(gpu, {{3, 5, 5}, {4, 9, 17}, 3, 2.0f, 12});
        check(gpu, {{11, 11, 11}, {13, 12, 16}, 1, 1.0f, 13});  // the runs kernel
        check(gpu, {{11, 11, 11}, {19, 13, 13}, 1, 2.0f, 14});  // the patches kernel
        check(gpu, {{11, 11, 11}, {18, 12, 12}, 2, 1.0f, 15});  // its smallest grid
        // Grids equal to their window, and narrower than a run of 16 keys.
        check(gpu, {{3, 7, 7}, {3, 7, 7}, 4, 1.0f, 21});
        check(gpu, {{3, 5, 5}, {3, 5, 5}, 8, 1.0f, 22});
        check(gpu, {{11, 11, 11}, {11, 11, 11}, 1, 1.0f, 23});
        check(gpu, {{3, 7, 7}, {4, 8, 7}, 16, 1.0f, 24});
        check(gpu, {{3, 5, 5}, {3, 6, 9}, 32, 1.0f, 25});
        check(gpu, {{11, 11, 11}, {11, 12, 13}, 1, 1.0f, 26});
        // Other windows: a run filled exactly, one wider than tall, and one key.
        check(gpu, {{5, 9, 9}, {9, 11, 21}, 2, 1.0f, 31});
        check(gpu, {{7, 3, 11}, {8, 6, 20}, 1, 1.0f, 32});
        check(gpu, {{1, 1, 1}, {2, 3, 17}, 2, 1.0f, 33});
        // Every head count, on the smallest grid.
        for (int heads = 1; heads <= 32; ++heads) {
            check(gpu,
                  {{3, 5, 5}, {3, 5, 5}, heads, 1.0f, 100 + static_cast<std::uint64_t>(heads)});
        }
        // Rows at strides of their own: columns of one buffer, and the output over the queries.
        check(gpu, {{3, 7, 7}, {4, 9, 17}, 2, 1.0f, 41, Layout::columns});
        check(gpu, {{11, 11, 11}, {19, 12, 14}, 1, 1.0f, 42, Layout::columns});
        check(gpu, {{3, 5, 5}, {3, 6, 9}, 3, 1.0f, 43, Layout::over_queries});
        check_over_queries(gpu, {3, 7, 7}, {5, 9, 18}, 2);
        check_over_queries(gpu, {3, 5, 5}, {3, 6, 9}, 4);
        check_over_queries(gpu, {11, 11, 11}, {19, 13, 13}, 1);
        // A spike outside a window reaches no query of it.
        check_spike(gpu, {3, 5, 5}, {7, 12, 20}, {3, 6, 10});
        check_spike(gpu, {3, 7, 7}, {4, 8, 7}, {0, 7, 6});
        check_spike(gpu, {11, 11, 11}, {19, 13, 14}, {2, 1, 12});
        check_kernel_choice(gpu);
        check_refusals(gpu);
    });
}
