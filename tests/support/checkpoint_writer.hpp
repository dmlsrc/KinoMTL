// Small checkpoints for the model tests: tensors written to a safetensors file with random values,
// BF16 matrices of N(0, 1 / in) like trained weights and everything else N(0, 0.3), together with
// every value exactly as stored.
#pragma once

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/support/numeric.hpp"

namespace kinomtl::test {

struct Entry {
    std::string name;
    runtime::DType dtype;  // BF16, F32, F8_E4M3 or F8_E5M2
    std::vector<std::int64_t> shape;
};

inline std::int64_t numel(const std::vector<std::int64_t>& shape) {
    std::int64_t count = 1;
    for (const std::int64_t extent : shape) {
        count *= extent;
    }
    return count;
}

// A small checkpoint's tensors and every tensor's exact values.
struct Checkpoint {
    std::vector<Entry> entries;
    std::map<std::string, std::vector<double>> values;
};

// Whether an F8 byte is a finite value: neither of E4M3FN's NaN patterns nor E5M2's top exponent.
inline bool finite_f8(runtime::DType format, std::uint8_t bits) {
    return format == runtime::DType::f8_e5m2 ? ((bits >> 2) & 0x1F) != 0x1F : (bits & 0x7F) != 0x7F;
}

// Every tensor random, except those `fill` names, whose every value is the one it gives, and the
// `raw` tensors beside them as they are; the file's header carries `metadata`. An F8 tensor is
// written as an FP8 checkpoint stores a linear's weight: random finite codes, a scalar F32 scale
// NAME_scale reaching four times the deviation, and a static input scale beside a weight. Its
// values are its decodes times the scale, rounded once to F16, as KinoMTL keeps them; `fill`
// does not apply to it.
inline Checkpoint write_checkpoint(
    const std::filesystem::path& path, std::vector<Entry> entries, std::uint64_t seed,
    const std::map<std::string, float>& fill = {},
    const std::map<std::string, std::string, std::less<>>& metadata = {},
    std::span<const runtime::TensorData> raw = {}) {
    Checkpoint checkpoint;
    std::vector<std::vector<std::uint16_t>> bf16;
    std::vector<std::vector<float>> f32;
    std::vector<std::vector<std::uint8_t>> f8;
    std::vector<std::vector<float>> scales;
    bf16.reserve(entries.size());
    f32.reserve(entries.size());
    f8.reserve(entries.size());
    scales.reserve(2 * entries.size());
    std::vector<runtime::TensorData> data;
    std::mt19937_64 generator(seed);
    for (const Entry& entry : entries) {
        const auto count = static_cast<std::size_t>(numel(entry.shape));
        const bool f8_entry =
            entry.dtype == runtime::DType::f8_e4m3 || entry.dtype == runtime::DType::f8_e5m2;
        const bool weight =
            entry.shape.size() == 2 && (entry.dtype == runtime::DType::bf16 || f8_entry);
        const float stddev = weight ? 1.0f / std::sqrt(static_cast<float>(entry.shape[1])) : 0.3f;
        std::normal_distribution<float> normal(0.0f, stddev);
        std::vector<double>& values = checkpoint.values[entry.name];
        values.resize(count);
        const auto filled = fill.find(entry.name);
        const auto draw = [&]() {
            const float value = normal(generator);
            return filled == fill.end() ? value : filled->second;
        };
        if (f8_entry) {
            const float largest = entry.dtype == runtime::DType::f8_e4m3 ? 448.0f : 57344.0f;
            const float scale = 4.0f * stddev / largest;
            std::uniform_int_distribution<int> code(0, 255);
            f8.emplace_back(count);
            for (std::size_t i = 0; i < count; ++i) {
                std::uint8_t bits = 0;
                do {
                    bits = static_cast<std::uint8_t>(code(generator));
                } while (!finite_f8(entry.dtype, bits));
                f8.back()[i] = bits;
                values[i] = fp16(static_cast<double>(f8_value(entry.dtype, bits) * scale));
            }
            data.push_back(
                {entry.name, entry.dtype, entry.shape, std::as_bytes(std::span(f8.back()))});
            scales.push_back({scale});
            data.push_back({entry.name + "_scale",
                            runtime::DType::f32,
                            {},
                            std::as_bytes(std::span(scales.back()))});
            if (entry.name.ends_with(".weight")) {
                scales.push_back({0.5f});
                data.push_back({entry.name.substr(0, entry.name.size() - 7) + ".input_scale",
                                runtime::DType::f32,
                                {},
                                std::as_bytes(std::span(scales.back()))});
            }
        } else if (entry.dtype == runtime::DType::bf16) {
            bf16.emplace_back(count);
            for (std::size_t i = 0; i < count; ++i) {
                bf16.back()[i] = to_bf16(draw());
                values[i] = from_bf16(bf16.back()[i]);
            }
            data.push_back(
                {entry.name, entry.dtype, entry.shape, std::as_bytes(std::span(bf16.back()))});
        } else {
            f32.emplace_back(count);
            for (std::size_t i = 0; i < count; ++i) {
                f32.back()[i] = draw();
                values[i] = static_cast<double>(f32.back()[i]);
            }
            data.push_back(
                {entry.name, entry.dtype, entry.shape, std::as_bytes(std::span(f32.back()))});
        }
    }
    data.insert(data.end(), raw.begin(), raw.end());
    runtime::write_safetensors(path, nullptr, data, metadata);
    checkpoint.entries = std::move(entries);
    return checkpoint;
}

}  // namespace kinomtl::test
