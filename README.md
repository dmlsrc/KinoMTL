# KinoMTL

KinoMTL generates LTX-2.3 and LTX-2.5 video with optional stereo audio on Apple silicon. It is a
native rewrite of [KinoMLX](https://github.com/dmlsrc/KinoMLX), using a C++/Objective-C++ host,
Metal 4.1 kernels, and Apple frameworks for media input and output. No MLX or Python runtime is
required.

Give it a prompt and optional image or SDR reference-video guidance. The default distilled
two-stage recipe produces an SDR HEVC MP4 with an optional Apple Lossless track. Save tensor
sidecars to decode again or restart from a completed stage.

## Status

LTX2 is the implemented model family, with LTX-2.5 as the default generation. Text, image, and SDR
reference-video conditioning, ordinary LoRA adapters, known adapters by keyword, drafts and
refines in fewer steps or with NVIDIA's SoL refiners, generated audio, temporal decode tiling,
LTX-2.5's diffusion video decoder for either generation, saved-stage restarts, and HDR, from an EXR
still or by converting an SDR video, are available. See the [LTX2 overview](docs/ltx2/README.md)
for current limits and differences between generations. Output upscaling and frame-rate
conversion are not implemented.

## Requirements

- macOS 27 or later, on Apple silicon.
- Xcode 27 with its C++26 language mode and its Metal Toolchain component, which
  `xcodebuild -downloadComponent MetalToolchain` installs. Check it with
  `xcrun -sdk macosx metal --version`: a bare `xcrun metal` can report the toolchain missing even
  when it is installed.
- CMake 4.0 or later; Ninja is optional.
- Local [model files](docs/ltx2/downloads/README.md). KinoMTL does not download weights.

## Build

From the repository root:

```bash
cmake -S . -B build -G Ninja
cmake --build build
export PATH="$PWD/build:$PATH"
```

Omit `-G Ninja` to use the default generator if Ninja is unavailable. The default build is
optimized with debug information (`RelWithDebInfo`). It produces `build/kinomtl` for generation
and `build/kinomtl-dev` for component runs, with the kernel libraries embedded.
FAST libc++ hardening is enabled for all host targets, including tests.

## Quick start

Check which locally cached model files will be used:

```bash
kinomtl --model ltx2 --dry-run
```

Then generate a video, saving the records and tensors needed for restarts:

```bash
kinomtl --model ltx2 \
  --prompt "A quiet coastal sunrise, cinematic light" \
  --width 768 --height 448 --frames 121 --save-all-sidecars
```

Output goes under `outputs/` by default. Add `--no-generate-audio` to generate the video alone,
without audio, or `--model-generation 2.3` to select LTX-2.3. Use
`kinomtl --model ltx2 --help` for working options and `kinomtl config inspect` for all accepted
settings and their current support.

## Documentation

The [documentation index](docs/README.md) lists every guide. Start with:

| Guide | Covers |
| --- | --- |
| [Running a model](docs/USAGE.md) | Prompts, seeds, paths, output names, logs, stopping, and GPU coordination. |
| [Configuration](docs/CONFIG.md) | Flat TOML, environment variables, precedence, inspection, and shared arguments. |
| [LTX2 overview](docs/ltx2/README.md) | Generation choices, capabilities, and the model's guides. |
| [LTX2 arguments](docs/ltx2/arguments.md) | Every accepted model flag, defaults, restrictions, and inactive settings. |
| [Development](docs/development/README.md) | Building, debugging, tests, code structure, developer commands, and documentation checks. |

The [C++ API](docs/ltx2/api.md) introduces engine embedding.

## License

MIT; see [LICENSE](LICENSE). Third-party notices are in
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Model weights are distributed separately under
their publishers' licenses; this repository contains none.
