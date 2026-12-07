# Project structure

[KinoMTL](../../README.md) | [Development](README.md) | [Code conventions](code.md)

KinoMTL separates the engine, configuration, CLI helpers, and the two executable front ends. The
engine owns computation and native media I/O; it does not depend on configuration or a CLI.

## Directories

| Path | Responsibility |
| --- | --- |
| [`engine/`](../../engine/) | Host computation, native runtime, model components, kernels, and media I/O. |
| [`engine/include/kinomtl/`](../../engine/include/kinomtl/) | Public engine headers: errors, versions, model catalog, frame rates, sampling, output lifetimes, text utilities, and model APIs. |
| [`engine/runtime/`](../../engine/runtime/) | Metal 4 device and queue, command allocators, argument tables, constants, residency, libraries, pipelines, feedback, tensor views, safetensors, and clocks. |
| [`engine/kernels/`](../../engine/kernels/) | Model-independent MSL families and shared host/kernel declarations, including product schemes and checked kernel counts. |
| [`engine/layers/`](../../engine/layers/) | Shared linear and convolution layers and checkpoint weight loading, built on the kernel families. |
| [`engine/media/`](../../engine/media/) | HEVC/Apple Lossless output, WAV writing, PNG sequences, and video and sound file input through Apple frameworks. |
| [`engine/text/`](../../engine/text/) | UTF-8, Unicode properties, numbers, strings, JSON/TOML values and writers, console formatting, and tokenization. |
| [`engine/audio/`](../../engine/audio/) | CPU audio onset repair. |
| [`engine/models/ltx2/`](../../engine/models/ltx2/) | LTX generation recipe, model loading, text/image conditioning, transformer, sampling, latent upscaler, video/audio decoders, audio encoder, and vocoder. |
| [`engine/models/ltx2/kernels/`](../../engine/models/ltx2/kernels/) | LTX-owned kernel families, built as `ltx2_FAMILY` libraries. |
| [`config/`](../../config/) | Shared declarations, environment/TOML/CLI composition, validation, paths, configuration printing, inspection, starters, restarts, and run records. |
| [`config/ltx2/`](../../config/ltx2/) | LTX option declarations, field and layer rules, image records, stage locks, restart policy, and binding to a run request. |
| [`cli/`](../../cli/) | Argument reading, generated help, progress, console logs, GPU lock handling, and signal cleanup. |
| [`runner/`](../../runner/) | `kinomtl`: model dispatch and configuration utilities. |
| [`runner/ltx2/`](../../runner/ltx2/) | Compose and execute an LTX request, show its plan and progress, and write its records. |
| [`dev/`](../../dev/) | `kinomtl-dev`: saved-input component and kernel commands. |
| [`tests/`](../../tests/) | Tests mirroring those parts; common harness and small deterministic data in `tests/support/`. |
| [`cmake/`](../../cmake/) | Kernel compilation and embedding, source gates, suite guard, option-name checks, documentation checks, and include-cleaner tooling. |
| [`docs/`](../) | User guides, argument catalogs, API orientation, and contributor documentation. |

## Dependency direction

- Configuration uses the engine's public headers.
- CLI helpers use configuration and those public headers.
- The runner and developer tool use the lower layers, but do not include each other.
- Developer commands may reach internal engine components to run them in isolation.
- Shared code includes no model-specific headers. Each model owns its components, public API,
  configuration, and command.
- Kernel families do not include the layers built on top of them.

The [source gates](code.md#source-gates) enforce these boundaries.

## Where to change a feature

| Change | Starting point |
| --- | --- |
| A shared setting | [`config/options.json`](../../config/options.json) and its shared consumer. |
| An LTX setting | [`config/ltx2/options.json`](../../config/ltx2/options.json), its binding/rules, and the [argument catalog](../ltx2/arguments.md). |
| A generation stage | [`engine/models/ltx2/generate.cpp`](../../engine/models/ltx2/generate.cpp) and its public [request](../ltx2/api.md). |
| A developer command | Its `NAME_command.cpp` in `dev/`, where the options and help are declared together. |
| An output format | `engine/media/` for media, `config/` and the model runner for configuration and run records. |

## Kernel libraries

Each kernel family becomes an embedded `.metallib`. The runtime loads a family by name from the
engine library, so an executable does not need a separate kernel directory at runtime.
