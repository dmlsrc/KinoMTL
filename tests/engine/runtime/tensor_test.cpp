// Tensor views as messages and as numbers (tensor.hpp): a shape is written "[3, 3840]", from its
// extents or a view's, and a view is described by its dtype and shape; an element of a float,
// integer or boolean tensor reads as a double, and a tensor of another dtype is refused, named. A
// view or signal of a GPU buffer fits it to the byte or is refused, and an extent that overflows is
// refused before anything is allocated or read.
#include "engine/runtime/tensor.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using runtime::DType;

using test::thrown;

// `values` as the bytes a tensor of their type holds.
template <class T>
std::vector<std::byte> bytes_of(const std::vector<T>& values) {
    std::vector<std::byte> bytes(values.size() * sizeof(T));
    std::ranges::copy(std::as_bytes(std::span(values)), bytes.begin());
    return bytes;
}

void check_shapes() {
    const std::vector<std::int64_t> extents = {3, 3840};
    KINOMTL_EXPECT(runtime::shape_text(extents) == "[3, 3840]", "a shape from its extents");
    KINOMTL_EXPECT(runtime::shape_text(std::vector<std::int64_t>{}) == "[]", "a scalar's shape");
    const std::int64_t shape[] = {2, 1, 5};
    const runtime::TensorView view = runtime::TensorView::dense(DType::bf16, shape, 0, nullptr);
    KINOMTL_EXPECT(runtime::shape_text(view) == "[2, 1, 5]", "a view's shape, its rank's extents");
    KINOMTL_EXPECT(view.describe() == "BF16 [2, 1, 5]", "a view described by dtype and shape");
}

void check_elements() {
    const auto f32 = bytes_of<float>({1.5f, -0.25f});
    const auto f16 =
        bytes_of<_Float16>({static_cast<_Float16>(0.5f), static_cast<_Float16>(-3.0f)});
    const auto bf16 = bytes_of<std::uint16_t>(
        {static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(2.5f) >> 16),
         static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(-1.0f) >> 16)});
    const auto i64 = bytes_of<std::int64_t>({-7, std::int64_t{1} << 40});
    const auto i32 = bytes_of<std::int32_t>({-9, 12});
    const auto u8 = bytes_of<std::uint8_t>({0, 255});
    KINOMTL_EXPECT(runtime::read_element(f32, DType::f32, 1) == -0.25,
                   "an F32 element, by its index");
    KINOMTL_EXPECT(runtime::read_element(f16, DType::f16, 1) == -3.0, "an F16 element");
    KINOMTL_EXPECT(runtime::read_element(bf16, DType::bf16, 0) == 2.5 &&
                       runtime::read_element(bf16, DType::bf16, 1) == -1.0,
                   "a BF16 element, the high half of an F32");
    KINOMTL_EXPECT(runtime::read_element(i64, DType::i64, 0) == -7.0 &&
                       runtime::read_element(i64, DType::i64, 1) == 1099511627776.0,
                   "an I64 element");
    KINOMTL_EXPECT(runtime::read_element(i32, DType::i32, 0) == -9.0 &&
                       runtime::read_element(i32, DType::i32, 1) == 12.0,
                   "an I32 element");
    KINOMTL_EXPECT(runtime::read_element(u8, DType::u8, 1) == 255.0 &&
                       runtime::read_element(u8, DType::boolean, 0) == 0.0,
                   "a U8 or BOOL element, unsigned");
    KINOMTL_EXPECT(thrown([&] { runtime::read_element(f32, DType::f64, 0); }) ==
                       "a F64 tensor cannot be read as numbers",
                   "another dtype is refused, named");

    const std::array cases{
        std::pair{std::span(f32), DType::f32},   std::pair{std::span(f16), DType::f16},
        std::pair{std::span(bf16), DType::bf16}, std::pair{std::span(i64), DType::i64},
        std::pair{std::span(i32), DType::i32},   std::pair{std::span(u8), DType::u8},
        std::pair{std::span(u8), DType::boolean}};
    for (const auto& [data, dtype] : cases) {
        const auto width = runtime::dtype_size(dtype);
        const auto rejected = [&](std::span<const std::byte> bytes, std::size_t index) {
            return thrown([&] { runtime::read_element(bytes, dtype, index); })
                .contains("does not fit");
        };
        KINOMTL_EXPECT(rejected(data, data.size() / width), "one-past-end element is rejected");
        KINOMTL_EXPECT(rejected({}, 0), "an empty input has no element");
        KINOMTL_EXPECT(rejected(data.first(width - 1), 0), "a short element is rejected");
        KINOMTL_EXPECT(rejected(data, std::numeric_limits<std::size_t>::max()),
                       "an overflowing index is rejected before forming an address");
        if (width > 1) {
            KINOMTL_EXPECT(rejected(data.first(width + 1), 1),
                           "a partial trailing element is rejected");
        }
    }
    std::vector<std::byte> unaligned(f32.size() + 1);
    const auto unaligned_data = std::span(unaligned).subspan(1);
    std::ranges::copy(f32, unaligned_data.begin());
    KINOMTL_EXPECT(runtime::read_element(unaligned_data, DType::f32, 1) == -0.25,
                   "an unaligned element is read by representation");
}

void check_host_storage() {
    std::array<std::byte, 9> storage{};
    const runtime::HostBytes writable{std::span(storage)};
    const runtime::HostBytes readonly{std::as_bytes(std::span(storage))};
    const auto unaligned = writable.subspan(1, 8);
    unaligned.store<float>(0, 1.5f);
    unaligned.store<float>(1, -0.25f);
    KINOMTL_EXPECT(readonly.subspan(1, 8).load<float>(1) == -0.25f,
                   "a read-only view reads an unaligned complete representation");
    KINOMTL_EXPECT(!readonly.writable() && !readonly.subspan(1).writable(),
                   "slicing does not grant write permission");
    KINOMTL_EXPECT(thrown([&] { readonly.write(); }).contains("read-only"),
                   "read-only storage cannot become a mutable byte span");
    KINOMTL_EXPECT(
        thrown([&] { readonly.store<std::byte>(0, std::byte{1}); }).contains("read-only"),
        "read-only storage cannot be changed through a scalar store");
    KINOMTL_EXPECT(thrown([&] { writable.subspan(10); }).contains("does not fit"),
                   "a slice cannot start past the storage end");
    KINOMTL_EXPECT(thrown([&] {
                       writable.subspan(1, std::numeric_limits<std::size_t>::max() - 1);
                   }).contains("does not fit"),
                   "a slice cannot overflow its end");
    KINOMTL_EXPECT(writable.subspan(storage.size()).size() == 0,
                   "an exact-end empty slice is valid");
    KINOMTL_EXPECT(thrown([&] { unaligned.store<float>(2, 0.0f); }).contains("does not fit"),
                   "a store cannot pass the last complete element");
    KINOMTL_EXPECT(thrown([&] {
                       writable.subspan(0, 4).copy_from(std::span(storage));
                   }).contains("do not fit"),
                   "an oversized copy is rejected before writing");
    const std::array<std::int64_t, 1> shape{2};
    const auto view = runtime::TensorView::dense(DType::f32, shape, 0, readonly.subspan(1));
    KINOMTL_EXPECT(runtime::read_floats(view) == std::vector<float>({1.5f, -0.25f}),
                   "a dense CPU view reads unaligned, read-only storage without a typed cast");
    KINOMTL_EXPECT(thrown([&] {
                       runtime::TensorView::dense(DType::f32, shape, 0, readonly.subspan(1, 7));
                   }).contains("does not fit"),
                   "a dense view cannot claim more bytes than its host storage");

    std::array overlap{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}, std::byte{5}};
    const runtime::HostBytes overlapping{std::span(overlap)};
    overlapping.subspan(1).copy_from(overlapping.read().first(4));
    KINOMTL_EXPECT((overlap == std::array{std::byte{1}, std::byte{1}, std::byte{2}, std::byte{3},
                                          std::byte{4}}),
                   "an overlapping copy toward the end preserves source bytes");
    overlapping.copy_from(overlapping.read().subspan(1));
    overlapping.copy_from(overlapping.read());
    KINOMTL_EXPECT(
        (overlap ==
         std::array{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}, std::byte{4}}),
        "an overlapping copy toward the beginning and a self-copy preserve source bytes");
}

void check_signal_sizes() {
    KINOMTL_EXPECT(runtime::Signal::bytes(DType::f32, 3, 2, 1) == 40,
                   "a signal size includes both guards");
    constexpr auto largest = std::numeric_limits<std::int64_t>::max();
    for (const auto& extents : std::array{std::array<std::int64_t, 3>{0, 1, largest},
                                          std::array<std::int64_t, 3>{largest, 1, 1},
                                          std::array<std::int64_t, 3>{largest / 8, 16, 0},
                                          std::array<std::int64_t, 3>{largest / 2, 1, 0}}) {
        KINOMTL_EXPECT(thrown([&] {
                           runtime::Signal::bytes(DType::f32, extents[0], extents[1], extents[2]);
                       }).contains("overflows"),
                       "signal arithmetic rejects overflow before allocating");
    }
}

// Views and signals of GPU buffers: one that ends at its buffer fits, with CPU bytes only in shared
// storage, and one a byte past the end, or starting past it, is refused.
void check_buffer_views(runtime::Gpu& gpu) {
    const runtime::Buffer gpu_only =
        gpu.new_buffer(256, runtime::Storage::gpu_only, runtime::Residency::activations, "views");
    const runtime::Buffer shared =
        runtime::shared_buffer(gpu, 256, runtime::Residency::activations, "shared views");
    const runtime::TensorView exact = runtime::view(gpu_only, DType::f16, {4, 2, 2, 3}, 160);
    KINOMTL_EXPECT(exact.address == gpu_only.gpu_address() + 160 && !exact.host &&
                       runtime::view(shared, DType::f16, {4, 2, 2, 3}, 160).host,
                   "a view ending at its buffer fits, with CPU bytes only in shared storage");
    for (const std::size_t offset : {std::size_t{161}, std::size_t{257}}) {
        KINOMTL_EXPECT(thrown([&] {
                           (void)runtime::view(gpu_only, DType::f16, {4, 2, 2, 3}, offset);
                       }).contains("does not fit in a buffer"),
                       "a view one byte past its buffer, or starting past it, is refused");
    }
    constexpr std::int64_t huge = std::int64_t{1} << 32;
    KINOMTL_EXPECT(thrown([&] {
                       (void)runtime::view(gpu_only, DType::f16, {huge, huge, 3}, 2);
                   }).contains("element count overflows"),
                   "a view whose element count overflows is refused without an allocation");
    constexpr std::int64_t rows = 2, width = 32;
    const runtime::Buffer signal = gpu.new_buffer(rows * width * 2, runtime::Storage::gpu_only,
                                                  runtime::Residency::activations, "signal");
    const runtime::Buffer short_signal =
        gpu.new_buffer(rows * width * 2 - 1, runtime::Storage::gpu_only,
                       runtime::Residency::activations, "short signal");
    const runtime::Signal fits = runtime::Signal::in(signal, DType::f16, rows, width);
    KINOMTL_EXPECT(fits.address == signal.gpu_address() && !fits.host,
                   "a signal filling its GPU-only buffer fits, without CPU bytes");
    KINOMTL_EXPECT(thrown([&] {
                       (void)runtime::Signal::in(short_signal, DType::f16, rows, width);
                   }).contains("cannot hold a signal"),
                   "a buffer one byte short of a signal is refused");
    KINOMTL_EXPECT(thrown([&] {
                       (void)runtime::Signal::in(signal, DType::f16,
                                                 std::numeric_limits<std::int64_t>::max(), width);
                   }).contains("overflows"),
                   "a signal whose byte count overflows is refused without an allocation");
}

}  // namespace

int main() {
    return test::run("tensor", [] {
        check_shapes();
        check_elements();
        check_host_storage();
        check_signal_sizes();
        runtime::Gpu gpu;
        check_buffer_views(gpu);
    });
}
