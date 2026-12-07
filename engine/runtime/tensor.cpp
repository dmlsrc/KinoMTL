#include "engine/runtime/tensor.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <string>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::runtime {

namespace {

constexpr Require require;

struct DTypeInfo {
    DType dtype;
    std::string_view name;
    std::string_view symbol;
    std::size_t size;
};

constexpr DTypeInfo kDTypes[] = {
    {DType::f64, "F64", "f64", 8},
    {DType::f32, "F32", "f32", 4},
    {DType::f16, "F16", "f16", 2},
    {DType::bf16, "BF16", "bf16", 2},
    {DType::f8_e4m3, "F8_E4M3", "f8_e4m3", 1},
    {DType::f8_e5m2, "F8_E5M2", "f8_e5m2", 1},
    {DType::i64, "I64", "i64", 8},
    {DType::i32, "I32", "i32", 4},
    {DType::i16, "I16", "i16", 2},
    {DType::i8, "I8", "i8", 1},
    {DType::u64, "U64", "u64", 8},
    {DType::u32, "U32", "u32", 4},
    {DType::u16, "U16", "u16", 2},
    {DType::u8, "U8", "u8", 1},
    {DType::boolean, "BOOL", "bool", 1},
};

const DTypeInfo& info(DType dtype) noexcept {
    for (const DTypeInfo& entry : kDTypes) {
        if (entry.dtype == dtype) {
            return entry;
        }
    }
    return kDTypes[0];  // unreachable: every enumerator is listed
}

template <class T>
T read_scalar(std::span<const std::byte> data, std::size_t index) {
    // Division proves the complete element fits before multiplication or an address is formed.
    if (index >= data.size() / sizeof(T)) {
        throw Error("a tensor element at index " + std::to_string(index) + " does not fit in " +
                    std::to_string(data.size()) + " bytes");
    }
    std::array<std::byte, sizeof(T)> representation{};
    std::ranges::copy(data.subspan(index * sizeof(T), sizeof(T)), representation.begin());
    return std::bit_cast<T>(representation);
}

}  // namespace

std::size_t dtype_size(DType dtype) noexcept { return info(dtype).size; }

std::string_view dtype_name(DType dtype) noexcept { return info(dtype).name; }

std::string_view dtype_symbol(DType dtype) noexcept { return info(dtype).symbol; }

std::optional<DType> dtype_from_name(std::string_view name) noexcept {
    for (const DTypeInfo& entry : kDTypes) {
        if (entry.name == name) {
            return entry.dtype;
        }
    }
    return std::nullopt;
}

TensorView TensorView::dense(DType dtype, std::span<const std::int64_t> shape,
                             std::uint64_t address, HostBytes host) {
    if (shape.size() > static_cast<std::size_t>(kMaxRank)) {
        throw Error("a tensor of rank " + std::to_string(shape.size()) +
                    " exceeds the maximum of " + std::to_string(kMaxRank));
    }
    TensorView view;
    view.dtype = dtype;
    view.rank = static_cast<int>(shape.size());
    view.address = address;
    std::int64_t stride = 1;
    for (int axis = view.rank - 1; axis >= 0; --axis) {
        const std::int64_t extent = shape[static_cast<std::size_t>(axis)];
        if (extent < 0) {
            throw Error("a tensor extent is negative: " + std::to_string(extent));
        }
        view.shape[static_cast<std::size_t>(axis)] = extent;
        view.strides[static_cast<std::size_t>(axis)] = stride;
        if (extent > 0 && __builtin_mul_overflow(stride, extent, &stride)) {
            throw Error("a tensor's element count overflows 64 bits");
        }
    }
    std::int64_t bytes = 0;
    if (__builtin_mul_overflow(stride, static_cast<std::int64_t>(dtype_size(dtype)), &bytes)) {
        throw Error("a tensor's byte count overflows 64 bits");
    }
    if (host) {
        view.host = host.subspan(0, view.nbytes());
    }
    return view;
}

std::int64_t TensorView::dim(int axis) const {
    const int resolved = axis < 0 ? axis + rank : axis;
    if (resolved < 0 || resolved >= rank) {
        throw Error("axis " + std::to_string(axis) + " is out of range for rank " +
                    std::to_string(rank));
    }
    return shape[static_cast<std::size_t>(resolved)];
}

std::int64_t TensorView::numel() const noexcept {
    std::int64_t count = 1;
    for (int axis = 0; axis < rank; ++axis) {
        count *= shape[static_cast<std::size_t>(axis)];
    }
    return count;
}

std::size_t TensorView::nbytes() const noexcept {
    return static_cast<std::size_t>(numel()) * dtype_size(dtype);
}

bool TensorView::is_dense() const noexcept {
    if (numel() == 0) {
        return true;  // no elements, so no layout to violate
    }
    std::int64_t expected = 1;
    for (int axis = rank - 1; axis >= 0; --axis) {
        const auto index = static_cast<std::size_t>(axis);
        if (shape[index] != 1 && strides[index] != expected) {
            return false;
        }
        expected *= shape[index];
    }
    return true;
}

bool TensorView::same_shape(const TensorView& other) const noexcept {
    if (rank != other.rank) {
        return false;
    }
    for (int axis = 0; axis < rank; ++axis) {
        if (shape[static_cast<std::size_t>(axis)] != other.shape[static_cast<std::size_t>(axis)]) {
            return false;
        }
    }
    return true;
}

std::string TensorView::describe() const {
    return std::string(dtype_name(dtype)) + " " + shape_text(*this);
}

TensorView view(const Buffer& buffer, DType dtype, std::initializer_list<std::int64_t> shape,
                std::size_t offset) {
    const std::vector<std::int64_t> extents(shape);
    return view(buffer, dtype, std::span<const std::int64_t>(extents), offset);
}

TensorView view(const Buffer& buffer, DType dtype, std::span<const std::int64_t> shape,
                std::size_t offset) {
    TensorView result = TensorView::dense(dtype, shape, 0, {});
    if (offset > buffer.size() || result.nbytes() > buffer.size() - offset) {
        throw Error("a " + result.describe() + " view at byte " + std::to_string(offset) +
                    " does not fit in a buffer of " + std::to_string(buffer.size()) + " bytes");
    }
    result.address = buffer.gpu_address() + offset;
    if (buffer.cpu_visible()) {
        result.host = buffer.bytes().subspan(offset, result.nbytes());
    }
    return result;
}

std::vector<float> read_floats(const TensorView& view) {
    if (!view.host || !view.is_dense()) {
        throw Error("a " + view.describe() + " tensor is not dense in CPU-visible memory");
    }
    const auto count = static_cast<std::size_t>(view.numel());
    std::vector<float> values(count);
    switch (view.dtype) {
        case DType::f32:
            for (std::size_t index = 0; index < count; ++index) {
                values[index] = view.host.load<float>(index);
            }
            break;
        case DType::f16: {
            for (std::size_t index = 0; index < count; ++index) {
                values[index] = static_cast<float>(view.host.load<_Float16>(index));
            }
            break;
        }
        case DType::bf16: {
            for (std::size_t index = 0; index < count; ++index) {
                values[index] = std::bit_cast<float>(
                    static_cast<std::uint32_t>(view.host.load<std::uint16_t>(index)) << 16);
            }
            break;
        }
        default:
            throw Error("a " + view.describe() + " tensor cannot be read as floats");
    }
    return values;
}

double read_element(std::span<const std::byte> data, DType dtype, std::size_t index) {
    switch (dtype) {
        case DType::f32:
            return read_scalar<float>(data, index);
        case DType::f16:
            return static_cast<double>(read_scalar<_Float16>(data, index));
        case DType::bf16: {
            const auto bits = read_scalar<std::uint16_t>(data, index);
            return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
        }
        case DType::i64:
            return static_cast<double>(read_scalar<std::int64_t>(data, index));
        case DType::i32:
            return read_scalar<std::int32_t>(data, index);
        case DType::u8:
        case DType::boolean:
            return read_scalar<std::uint8_t>(data, index);
        default:
            throw Error("a " + std::string(dtype_name(dtype)) +
                        " tensor cannot be read as numbers");
    }
}

std::string shape_text(std::span<const std::int64_t> extents) {
    std::string text = "[";
    for (std::size_t axis = 0; axis < extents.size(); ++axis) {
        text += (axis == 0 ? "" : ", ") + std::to_string(extents[axis]);
    }
    return text + "]";
}

std::string shape_text(const TensorView& view) {
    return shape_text(
        std::span<const std::int64_t>(view.shape).first(static_cast<std::size_t>(view.rank)));
}

std::size_t Signal::bytes(DType dtype, std::int64_t length, std::int64_t channels,
                          std::int64_t guard) {
    require(length >= 0 && channels > 0 && guard >= 0, "a signal's extents must not be negative");
    std::int64_t count = 0;
    if (__builtin_mul_overflow(guard, std::int64_t{2}, &count) ||
        __builtin_add_overflow(count, length, &count) ||
        __builtin_mul_overflow(count, channels, &count) ||
        __builtin_mul_overflow(count, static_cast<std::int64_t>(dtype_size(dtype)), &count)) {
        throw Error("a signal's byte count overflows 64 bits");
    }
    return static_cast<std::size_t>(count);
}

Signal Signal::in(const Buffer& buffer, DType dtype, std::int64_t length, std::int64_t channels,
                  std::int64_t guard) {
    const std::size_t need = bytes(dtype, length, channels, guard);
    require(buffer.valid() && buffer.size() >= need,
            "a buffer of " + std::to_string(buffer.size()) + " bytes cannot hold a signal of " +
                std::to_string(length) + " rows of " + std::to_string(channels) +
                " channels with " + std::to_string(guard) + " guard rows");
    const std::size_t offset = static_cast<std::size_t>(guard * channels) * dtype_size(dtype);
    Signal signal;
    signal.dtype = dtype;
    signal.length = length;
    signal.channels = channels;
    signal.guard = guard;
    signal.address = buffer.gpu_address() + offset;
    if (buffer.cpu_visible()) {
        signal.host = buffer.bytes().subspan(offset, need - 2 * offset);
    }
    return signal;
}

TensorView Signal::rows() const {
    const std::array<std::int64_t, 2> shape{length, channels};
    return TensorView::dense(dtype, shape, address, host);
}

std::string Signal::describe() const {
    return std::string(dtype_name(dtype)) + " [" + std::to_string(length) + ", " +
           std::to_string(channels) + "] with " + std::to_string(guard) + " guard rows";
}

}  // namespace kinomtl::runtime
