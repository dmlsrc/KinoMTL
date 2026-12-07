// kinomtl-adapter-bench's measurement, which dev/adapter_bench.cpp runs with its arguments and the
// tests reach as a run of the developer library: real adapter factors fused into deterministic
// bases, or into a checkpoint's weights as a run stages them, FP8 ones with their scales; cold and
// warm fusion, factor preparation, validation, GPU execution and allocation. Saved results permit
// independent comparisons.
#pragma once

#include <filesystem>

namespace kinomtl::dev {

// Fuses one target of each large shape of the adapter at `path`, both dimensions from 1024 through
// 16384 and rank at most 512, into its base: a deterministic F16 pattern, or with
// `checkpoint_path` the checkpoint's own weight, an FP8 one with its scale. Each shape runs one and
// two terms at `strength` and `second_strength` with direct scaling, finite checking off and on,
// for `warmup` and then `iterations` iterations, one prepared fusion reused when `reuse`, the
// second term's factors loaded apart when `distinct`. Writes a JSON line for each iteration to
// standard output, and the last checked iteration's fused F16 `weight` of each case to
// shape-N-terms-M.safetensors in `output`, a directory it makes, which must not exist. Throws
// kinomtl::Error.
void run_adapter_bench(const std::filesystem::path& path, const std::filesystem::path& output,
                       bool reuse, bool distinct, int iterations, int warmup, double strength,
                       double second_strength, const std::filesystem::path& checkpoint_path);

}  // namespace kinomtl::dev
