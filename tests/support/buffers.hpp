// Test data on the GPU: a new shared buffer, values in one, an FP16 output buffer of NaNs, so that
// an element a kernel leaves unwritten shows, and a copy of a buffer's contents.
#pragma once

#include <cstddef>
#include <span>
#include <string_view>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "tests/support/harness.hpp"

namespace kinomtl::test {

// A new shared buffer of `bytes` for activations, at least 16 bytes (runtime::shared_buffer).
inline runtime::Buffer shared(runtime::Gpu& gpu, std::size_t bytes, std::string_view label) {
    return runtime::shared_buffer(gpu, bytes, runtime::Residency::activations, label);
}

// `values` in a new shared buffer of `residency`, at least 16 bytes (runtime::shared_buffer), so
// that no values still make one.
template <class T>
runtime::Buffer upload(runtime::Gpu& gpu, const std::vector<T>& values, std::string_view label,
                       runtime::Residency residency = runtime::Residency::activations) {
    runtime::Buffer buffer =
        runtime::shared_buffer(gpu, values.size() * sizeof(T), residency, label);
    buffer.bytes().copy_from(std::as_bytes(std::span(values)));
    return buffer;
}

// A shared buffer of `count` FP16 NaNs.
inline runtime::Buffer nan_buffer(runtime::Gpu& gpu, std::size_t count, std::string_view label) {
    runtime::Buffer buffer = runtime::shared_buffer(gpu, count * sizeof(_Float16),
                                                    runtime::Residency::activations, label);
    for (std::size_t index = 0; index < count; ++index) {
        buffer.bytes().store<_Float16>(index, fp16_nan());
    }
    return buffer;
}

// A copy of a CPU-visible buffer's contents, as T words.
template <class T>
std::vector<T> snapshot(const runtime::Buffer& buffer) {
    const auto data = buffer.bytes().values<T>();
    return {data.begin(), data.end()};
}

}  // namespace kinomtl::test
