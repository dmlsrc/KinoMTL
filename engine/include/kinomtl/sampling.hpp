// How a diffusion run samples: each stage's sampler, and the noise stream it draws from, with the
// backend and profile names a run log records for that stream.
#pragma once

namespace kinomtl {

// A stage's sampler: deterministic Euler, or rectified-flow Euler ancestral with eta 1 and unit
// noise, each landing on x0 at its last step.
enum class Sampler { euler, ancestral };

// The noise stream (--noise-stream): torch-mps, which reproduces PyTorch 2.13.0's MPS `normal`
// stream, or MLX's keyed stream.
enum class NoiseBackend { torch_mps, mlx };

// The stream's backend and profile names, as a run log and a station record them.
inline constexpr const char* kTorchMpsBackend = "torch-mps";
inline constexpr const char* kTorchMpsProfile = "pytorch-2.13.0-mps";
inline constexpr const char* kMlxBackend = "mlx";
inline constexpr const char* kMlxProfile = "mlx-native";

}  // namespace kinomtl
