#include "dev/adapter_bench_run.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "engine/adapters/fusion.hpp"
#include "engine/adapters/lora.hpp"
#include "engine/kernels/product.hpp"
#include "engine/models/ltx2/adapter_placement.hpp"
#include "engine/models/ltx2/transformer_files.hpp"
#include "engine/runtime/clock.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/write.hpp"

namespace kinomtl::dev {

namespace {
using runtime::Clock;
using runtime::DType;
using runtime::seconds_since;
constexpr Require require("adapter benchmark: ");
}  // namespace

void run_adapter_bench(const std::filesystem::path& path, const std::filesystem::path& output,
                       bool reuse, bool distinct, int iterations, int warmup, double strength,
                       double second_strength, const std::filesystem::path& checkpoint_path) {
    require(!std::filesystem::exists(output), "output directory must be new");
    std::filesystem::create_directories(output);
    runtime::Gpu gpu;
    gpu.set_timing(true);
    const kernels::ProductKernels kernels(gpu);
    const kernels::AdapterFusion fusion(gpu);
    const adapters::LoraFile file(path);
    // A native checkpoint or a Diffusers transformer folder, by native names.
    std::optional<ltx2::TransformerFiles> checkpoint;
    std::map<std::string, std::string, std::less<>> checkpoint_keys;
    if (!checkpoint_path.empty()) {
        checkpoint.emplace(checkpoint_path);
        std::vector<ltx2::AdapterTarget> targets;
        for (const auto& tensor : checkpoint->tensors()) {
            targets.push_back({tensor.name, tensor.shape});
        }
        const auto placement = ltx2::plan_adapter_placement(file.entries(), targets);
        for (const auto& [key, entry] : placement.fusion_entries) {
            checkpoint_keys.emplace(file.entries()[entry].target, key);
        }
    }
    // One real target for each common large shape, with its file's actual factor dtype/rank.
    std::map<std::pair<std::int64_t, std::int64_t>, const adapters::LoraEntry*> selected;
    for (const auto& entry : file.entries()) {
        if (entry.outputs >= 1024 && entry.inputs >= 1024 && entry.outputs <= 16384 &&
            entry.inputs <= 16384 && entry.rank <= 512 &&
            (!checkpoint || checkpoint_keys.contains(entry.target))) {
            selected.try_emplace({entry.outputs, entry.inputs}, &entry);
        }
    }
    require(!selected.empty(), "no bounded representative targets");
    int shape = 0;
    for (const auto& [dimensions, entry] : selected) {
        const auto [rows, columns] = dimensions;
        const auto count = static_cast<std::size_t>(rows * columns);
        const auto factor_start = Clock::now();
        const auto pair = file.load(gpu, entry->target);
        std::optional<adapters::LoraPair> second;
        if (distinct) second.emplace(file.load(gpu, entry->target));
        const double factor_seconds = seconds_since(factor_start);
        runtime::Buffer base;
        // A checkpoint's target as a run stages it: an F8 weight comes with its scale, which the
        // fusion decodes it with.
        std::optional<ltx2::TransformerStage> staged;
        runtime::TensorView input;
        float base_scale = 1.0f;
        if (checkpoint) {
            const std::string& key = checkpoint_keys.at(entry->target);
            staged.emplace(gpu, *checkpoint, runtime::Residency::weights);
            staged->read([&](const runtime::TensorInfo& tensor) { return tensor.name == key; });
            if (const std::optional<runtime::ScaledTensor> f8 = staged->scaled(key)) {
                input = f8->values;
                base_scale = f8->scale;
            } else {
                input = staged->view(key);
            }
        } else {
            base = runtime::shared_buffer(gpu, count * sizeof(_Float16),
                                          runtime::Residency::weights, "benchmark base");
            // A repeated small nonzero pattern makes narrowing and cancellation observable.
            std::vector<_Float16> pattern(count);
            for (std::size_t i = 0; i < count; ++i) {
                pattern[i] = static_cast<_Float16>((static_cast<int>(i % 127) - 63) / 512.0f);
            }
            base.bytes().copy_from(std::as_bytes(std::span(pattern)));
            input = runtime::view(base, DType::f16, {rows, columns});
        }
        const std::array terms{
            pair.weighted(strength, adapters::LoraScaling::direct),
            (second ? *second : pair).weighted(second_strength, adapters::LoraScaling::direct)};
        for (std::size_t term_count : {std::size_t{1}, std::size_t{2}}) {
            for (bool check : {false, true}) {
                std::optional<adapters::LoraFusion> reusable;
                if (reuse)
                    reusable.emplace(gpu, kernels, fusion, input,
                                     std::span(terms).first(term_count), DType::f16,
                                     adapters::LoraFusionOptions{.check_finite = check},
                                     runtime::Buffer{}, base_scale);
                for (int iteration = -warmup; iteration < iterations; ++iteration) {
                    gpu.take_timings();
                    const auto start = Clock::now();
                    std::optional<adapters::LoraFusion> fresh;
                    if (!reuse)
                        fresh.emplace(gpu, kernels, fusion, input,
                                      std::span(terms).first(term_count), DType::f16,
                                      adapters::LoraFusionOptions{.check_finite = check},
                                      runtime::Buffer{}, base_scale);
                    auto& prepared = *(reuse ? reusable : fresh);
                    const double prepare_seconds = seconds_since(start);
                    const auto encode_start = Clock::now();
                    auto commands = gpu.begin("adapter fusion");
                    prepared.encode(commands);
                    const double encode_seconds = seconds_since(encode_start);
                    const auto submit_start = Clock::now();
                    gpu.wait(gpu.commit(commands));
                    const double submit_seconds = seconds_since(submit_start);
                    const auto check_start = Clock::now();
                    prepared.check();
                    const double check_seconds = seconds_since(check_start);
                    const double wall = seconds_since(start);
                    double gpu_seconds = 0;
                    const auto timings = gpu.take_timings();
                    for (const auto& timing : timings) {
                        gpu_seconds += timing.gpu_end - timing.gpu_start;
                    }
                    std::cout << "{\"shape\":" << shape << ",\"rows\":" << rows
                              << ",\"columns\":" << columns << ",\"rank\":" << entry->rank
                              << ",\"terms\":" << term_count
                              << ",\"check\":" << (check ? "true" : "false")
                              << ",\"iteration\":" << iteration
                              << ",\"warmup\":" << (iteration < 0 ? "true" : "false")
                              << ",\"warmup_iterations\":" << warmup
                              << ",\"reused\":" << (reuse ? "true" : "false")
                              << ",\"shared_factors\":" << (distinct ? "false" : "true")
                              << ",\"strength\":" << text::shortest(strength)
                              << ",\"second_strength\":" << text::shortest(second_strength)
                              << ",\"checkpoint\":" << text::quoted(checkpoint_path.string())
                              << ",\"factor_seconds\":" << factor_seconds
                              << ",\"prepare_seconds\":" << prepare_seconds
                              << ",\"encode_seconds\":" << encode_seconds
                              << ",\"submit_wait_seconds\":" << submit_seconds
                              << ",\"check_seconds\":" << check_seconds
                              << ",\"wall_seconds\":" << wall << ",\"gpu_seconds\":" << gpu_seconds
                              << ",\"commits\":" << timings.size()
                              << ",\"target\":" << text::quoted(entry->target) << "}\n"
                              << std::flush;
                    if (check && iteration == iterations - 1) {
                        const std::array tensors{runtime::TensorData{
                            "weight",
                            DType::f16,
                            {rows, columns},
                            prepared.view().host.read().first(count * sizeof(_Float16))}};
                        runtime::write_safetensors(
                            output / ("shape-" + std::to_string(shape) + "-terms-" +
                                      std::to_string(term_count) + ".safetensors"),
                            nullptr, tensors);
                    }
                }
            }
        }
        ++shape;
    }
}

}  // namespace kinomtl::dev
