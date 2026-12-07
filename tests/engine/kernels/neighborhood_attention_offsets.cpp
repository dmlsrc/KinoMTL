// Neighborhood attention past 2^32 elements, a check outside the core suite: its buffer takes
// 8.9 GB. One buffer holds the queries, keys and values of one head as column ranges of FP16 rows
// of 192, on a 352 x 256 x 256 grid of 23,068,672 tokens, so the last frames' rows start past
// 2^32 elements (2^31 elements, the first int wrap, falls at frame 170). The first and last 16
// frames' first and last 16 rows hold random values, the rest zeros. Both kernels run with the
// output written over the queries: the patches kernel with the 11 x 11 x 11 window, then the runs
// kernel with 3 x 5 x 5, the queries refilled between. The queries of the first two frames' first
// two rows and of the last two frames' last two rows are checked against their windows in double.
#include <array>
#include <cstddef>
#include <cstdint>
#include <print>
#include <span>
#include <string>
#include <vector>

#include "engine/kernels/neighborhood_attention.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/engine/kernels/neighborhood_attention_reference.hpp"
#include "tests/support/fp16_tolerance.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/parallel.hpp"

namespace {

using namespace kinomtl;
using kernels::Extents3;
using kernels::NeighborhoodAttention;
using runtime::DType;
using runtime::TensorView;

constexpr Extents3 kGrid{352, 256, 256};
constexpr std::int64_t kDim = test::kNeighborhoodHeadDim;
constexpr std::int64_t kStride = 3 * kDim;  // a token's query, key and value
constexpr std::int64_t kSlice = 16;         // frames and rows of random values at each end

std::size_t at(std::int64_t index) { return static_cast<std::size_t>(index); }

std::int64_t token_of(std::int64_t t, std::int64_t h, std::int64_t w) {
    return (t * kGrid.height + h) * kGrid.width + w;
}

// The tokens of frames [t0, t0 + frames) and rows [h0, h0 + rows), every column.
std::vector<std::int64_t> tokens_of(std::int64_t t0, std::int64_t frames, std::int64_t h0,
                                    std::int64_t rows) {
    std::vector<std::int64_t> tokens;
    for (std::int64_t t = t0; t < t0 + frames; ++t) {
        for (std::int64_t h = h0; h < h0 + rows; ++h) {
            for (std::int64_t w = 0; w < kGrid.width; ++w) {
                tokens.push_back(token_of(t, h, w));
            }
        }
    }
    return tokens;
}

// Writes `columns` [tokens, 64] of `seed`'s values, scaled, into columns `first` of the tokens'
// rows.
void fill(const runtime::HostBytes& rows, const std::vector<std::int64_t>& tokens,
          std::int64_t first, float stddev, std::uint64_t seed) {
    const std::vector<_Float16> values =
        test::normal_f16(tokens.size() * at(kDim), 0.0f, stddev, seed);
    const std::span<const std::byte> bytes = std::as_bytes(std::span(values));
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        rows.subspan(at((tokens[i] * kStride + first) * 2), at(kDim * 2))
            .copy_from(bytes.subspan(i * at(kDim * 2), at(kDim * 2)));
    }
}

void check(runtime::Gpu& gpu, const runtime::Buffer& buffer, Extents3 window) {
    const runtime::HostBytes rows = buffer.bytes();
    const std::vector<std::int64_t> first_slice = tokens_of(0, kSlice, 0, kSlice);
    const std::vector<std::int64_t> last_slice =
        tokens_of(kGrid.frames - kSlice, kSlice, kGrid.height - kSlice, kSlice);
    // The queries, refilled before each call, which writes over them.
    fill(rows, first_slice, 0, 0.125f, 1);
    fill(rows, last_slice, 0, 0.125f, 2);
    const std::vector<std::int64_t> checked_first = tokens_of(0, 2, 0, 2);
    const std::vector<std::int64_t> checked_last =
        tokens_of(kGrid.frames - 2, 2, kGrid.height - 2, 2);
    std::vector<std::int64_t> checked = checked_first;
    checked.insert(checked.end(), checked_last.begin(), checked_last.end());
    std::vector<double> queries(checked.size() * at(kDim));
    for (std::size_t i = 0; i < checked.size(); ++i) {
        for (std::int64_t d = 0; d < kDim; ++d) {
            queries[i * at(kDim) + at(d)] =
                static_cast<double>(rows.load<_Float16>(at(checked[i] * kStride + d)));
        }
    }

    const NeighborhoodAttention attention(gpu, 1, window);
    const auto view = [&](std::int64_t column) {
        TensorView result = TensorView::dense(DType::f16, std::array{kGrid.count(), kDim},
                                              buffer.gpu_address() + at(column * 2), {});
        result.strides[0] = kStride;
        return result;
    };
    const TensorView q = view(0);
    runtime::CommandBuffer commands = gpu.begin("neighborhood attention offsets");
    attention.encode(commands, q, view(kDim), view(2 * kDim), q, kGrid);
    gpu.wait(gpu.commit(commands));

    // The checked queries' windows lie inside the random slices: keys and values from the buffer,
    // which the call leaves as they were, and the queries as they were before it.
    std::vector<double> exact(checked.size() * at(kDim));
    std::vector<double> bound(checked.size() * at(kDim));
    test::parallel_for(checked.size(), [&](std::size_t i) {
        const auto query = [&](std::int64_t, std::int64_t c) {
            return queries[i * at(kDim) + at(c)];
        };
        const auto element = [&](std::int64_t column) {
            return [&rows, column](std::int64_t token, std::int64_t c) {
                return static_cast<double>(rows.load<_Float16>(at(token * kStride + column + c)));
            };
        };
        test::window_attention(kGrid, window, checked[i], 0, query, element(kDim),
                               element(2 * kDim), std::span(exact).subspan(i * at(kDim), at(kDim)),
                               std::span(bound).subspan(i * at(kDim), at(kDim)));
    });
    test::BoundAgreement start, end;
    for (std::size_t i = 0; i < checked.size(); ++i) {
        test::BoundAgreement& agreement = i < checked_first.size() ? start : end;
        for (std::int64_t d = 0; d < kDim; ++d) {
            const std::size_t index = i * at(kDim) + at(d);
            agreement.add(index,
                          static_cast<double>(rows.load<_Float16>(at(checked[i] * kStride + d))),
                          exact[index], bound[index]);
        }
    }
    const std::string name = std::to_string(window.frames) + "x" + std::to_string(window.height) +
                             "x" + std::to_string(window.width) + " over the queries";
    std::print("{}: last checked row starts at element {:d}\n", name, checked.back() * kStride);
    test::expect_agreement(start, name + ", the first frames");
    test::expect_agreement(end, name + ", the last frames, past 2^32 elements");
}

}  // namespace

int main() {
    return kinomtl::test::run("neighborhood_attention_offsets", [] {
        runtime::Gpu gpu;
        const runtime::Buffer buffer =
            gpu.new_buffer(at(kGrid.count() * kStride * 2), runtime::Storage::shared,
                           runtime::Residency::activations, "neighborhood attention offsets");
        std::print("{:d} tokens, {:d} elements ({:d} bytes); 2^32 elements is row {:d}\n",
                   kGrid.count(), kGrid.count() * kStride, kGrid.count() * kStride * 2,
                   (std::int64_t{1} << 32) / kStride);
        const runtime::HostBytes rows = buffer.bytes();
        const std::vector<std::int64_t> first_slice = tokens_of(0, kSlice, 0, kSlice);
        const std::vector<std::int64_t> last_slice =
            tokens_of(kGrid.frames - kSlice, kSlice, kGrid.height - kSlice, kSlice);
        fill(rows, first_slice, kDim, 1.0f, 3);
        fill(rows, last_slice, kDim, 1.0f, 4);
        fill(rows, first_slice, 2 * kDim, 1.0f, 5);
        fill(rows, last_slice, 2 * kDim, 1.0f, 6);
        check(gpu, buffer, {11, 11, 11});
        check(gpu, buffer, {3, 5, 5});
    });
}
