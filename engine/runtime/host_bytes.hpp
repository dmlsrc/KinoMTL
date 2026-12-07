// Borrowed CPU storage with its extent and write permission. Its owner must outlive every view;
// the caller must finish GPU writes before reading, and finish GPU reads before writing.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <functional>
#include <ranges>
#include <span>
#include <type_traits>

#include "kinomtl/error.hpp"

namespace kinomtl::runtime {

class HostBytes {
   public:
    HostBytes() = default;
    HostBytes(std::nullptr_t) {}
    template <std::size_t Extent>
    HostBytes(std::span<const std::byte, Extent> bytes) : bytes_(bytes) {}
    template <std::size_t Extent>
    HostBytes(std::span<std::byte, Extent> bytes)
        : bytes_(bytes), writable_bytes_(bytes), writable_(true) {}

    explicit operator bool() const noexcept { return bytes_.data() != nullptr; }
    std::size_t size() const noexcept { return bytes_.size(); }
    bool writable() const noexcept { return writable_; }
    std::span<const std::byte> read() const noexcept { return bytes_; }
    std::span<std::byte> write() const {
        if (!writable_) {
            throw Error("CPU storage is absent or read-only");
        }
        return writable_bytes_;
    }

    HostBytes subspan(std::size_t offset, std::size_t count = std::dynamic_extent) const {
        if (offset > size() || (count != std::dynamic_extent && count > size() - offset)) {
            throw Error("a CPU byte range does not fit in its storage");
        }
        HostBytes result = *this;
        result.bytes_ = bytes_.subspan(offset, count);
        if (writable_) {
            result.writable_bytes_ = writable_bytes_.subspan(offset, count);
        }
        return result;
    }

    // Read representations, including unaligned file bytes, without inventing a typed array.
    template <class T>
    T load(std::size_t index) const {
        static_assert(kScalar<T>);
        std::array<std::byte, sizeof(T)> representation{};
        std::ranges::copy(bytes_.subspan(element_offset<T>(index), sizeof(T)),
                          representation.begin());
        return std::bit_cast<T>(representation);
    }

    template <class T>
    auto values() const {
        return std::views::iota(std::size_t{0}, size() / sizeof(T)) |
               std::views::transform(
                   [storage = *this](std::size_t index) { return storage.load<T>(index); });
    }

    template <class T>
    void store(std::size_t index, T value) const {
        static_assert(kScalar<T>);
        const auto representation = std::bit_cast<std::array<std::byte, sizeof(T)>>(value);
        std::ranges::copy(representation,
                          write().subspan(element_offset<T>(index), sizeof(T)).begin());
    }

    void copy_from(std::span<const std::byte> source) const {
        if (source.size() > size()) {
            throw Error("CPU source bytes do not fit in their destination");
        }
        const auto destination = write().first(source.size());
        if (source.empty() || source.data() == destination.data()) {
            return;
        }
        // Both directions permit overlap. std::less supplies a total pointer order even for
        // disjoint allocations; either direction is valid when the allocations differ.
        if (std::less<>{}(source.data(), destination.data())) {
            std::ranges::copy_backward(source, destination.end());
        } else {
            std::ranges::copy(source, destination.begin());
        }
    }

   private:
    // The types a CPU element is read or stored as: arithmetic, FP16 or a byte, but not bool.
    template <class T>
    static constexpr bool kScalar =
        (std::is_arithmetic_v<T> || std::is_same_v<T, _Float16> || std::is_same_v<T, std::byte>) &&
        !std::is_same_v<T, bool>;

    // Element `index`'s first byte, checked to fit with the whole element in the storage.
    template <class T>
    std::size_t element_offset(std::size_t index) const {
        if (index >= size() / sizeof(T)) {
            throw Error("a CPU element does not fit in its storage");
        }
        return index * sizeof(T);
    }

    std::span<const std::byte> bytes_;
    std::span<std::byte> writable_bytes_;  // the same bytes, when a mutable span granted writes
    bool writable_ = false;
};

}  // namespace kinomtl::runtime
