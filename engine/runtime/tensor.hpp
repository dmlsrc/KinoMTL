// Element types and tensor views: a dtype, a shape, element strides and the address of the first
// element, on the GPU and, when the memory is mapped there, on the CPU. A view owns nothing; the
// buffer or file it points into must outlive it.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/runtime/host_bytes.hpp"

namespace kinomtl::runtime {

class Buffer;

// The element types of safetensors files, named as the format names them.
enum class DType : std::uint8_t {
    f64,
    f32,
    f16,
    bf16,
    f8_e4m3,
    f8_e5m2,
    i64,
    i32,
    i16,
    i8,
    u64,
    u32,
    u16,
    u8,
    boolean,
};

std::size_t dtype_size(DType dtype) noexcept;
// The safetensors name, such as "F16" or "BF16".
std::string_view dtype_name(DType dtype) noexcept;
// The name in lowercase, as kernel function names spell it: "f16", "bf16".
std::string_view dtype_symbol(DType dtype) noexcept;
std::optional<DType> dtype_from_name(std::string_view name) noexcept;

// The highest rank a view holds, one more than a video latent's five, [1, C, F, H, W].
inline constexpr int kMaxRank = 6;

struct TensorView {
    DType dtype = DType::f16;
    int rank = 0;
    std::array<std::int64_t, kMaxRank> shape{};
    std::array<std::int64_t, kMaxRank> strides{};  // in elements
    std::uint64_t address = 0;                     // GPU address of the first element
    HostBytes host;                                // borrowed CPU bytes, absent when not mapped

    // A dense row-major view. Throws kinomtl::Error for a rank above kMaxRank or a negative or
    // overflowing extent.
    static TensorView dense(DType dtype, std::span<const std::int64_t> shape, std::uint64_t address,
                            HostBytes host);

    // Extent of dimension `axis`; negative axes count from the end.
    std::int64_t dim(int axis) const;
    std::int64_t numel() const noexcept;
    // The bytes a dense view spans.
    std::size_t nbytes() const noexcept;
    bool is_dense() const noexcept;
    bool same_shape(const TensorView& other) const noexcept;
    // For messages, such as "F16 [3, 3840]".
    std::string describe() const;
};

// A time-major signal in a buffer: rows [0, length) of `channels` values at `address`, contiguous
// by channel, with `guard` rows of zeros before the first row and after the last, so a convolution
// reads its zero padding from memory instead of checking bounds. Nothing writes the guard rows:
// a kernel writing a signal writes its rows only, and the guards stay as the signal's buffer was
// cleared.
struct Signal {
    DType dtype = DType::f32;
    std::int64_t length = 0;
    std::int64_t channels = 0;
    std::int64_t guard = 0;
    std::uint64_t address = 0;  // GPU address of row 0
    HostBytes host;             // borrowed CPU bytes of the rows, excluding guards

    // Bytes a signal's buffer needs, guards included.
    static std::size_t bytes(DType dtype, std::int64_t length, std::int64_t channels,
                             std::int64_t guard);
    // The signal held by `buffer`, which must have bytes() bytes, guards included; with no guard,
    // the buffer's rows from its start.
    static Signal in(const Buffer& buffer, DType dtype, std::int64_t length, std::int64_t channels,
                     std::int64_t guard = 0);

    // The view of its rows, [length, channels].
    TensorView rows() const [[clang::lifetimebound]];
    std::string describe() const;
};

// A dense view of `buffer`, starting `offset` bytes in.
TensorView view(const Buffer& buffer [[clang::lifetimebound]], DType dtype,
                std::initializer_list<std::int64_t> shape, std::size_t offset = 0);
TensorView view(const Buffer& buffer [[clang::lifetimebound]], DType dtype,
                std::span<const std::int64_t> shape, std::size_t offset = 0);

// A dense F32, F16 or BF16 view's elements as floats, read through its CPU address. Throws
// kinomtl::Error for any other view.
std::vector<float> read_floats(const TensorView& view);

// Element `index` of a dense float, integer or boolean tensor at `data` (F32, F16, BF16, I64, I32,
// U8 or BOOL), as a double. Throws kinomtl::Error for any other dtype or an element whose full
// representation does not fit in data. The input need not be aligned for its dtype.
double read_element(std::span<const std::byte> data, DType dtype, std::size_t index);

// A shape for messages, such as "[3, 3840]": the extents given, or a view's.
std::string shape_text(std::span<const std::int64_t> extents);
std::string shape_text(const TensorView& view);

}  // namespace kinomtl::runtime
