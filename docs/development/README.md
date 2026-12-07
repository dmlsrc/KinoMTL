# Development

[KinoMTL](../../README.md) | [C++ API](../ltx2/api.md)

How to build, test and change KinoMTL: where the code lives, the conventions a change follows, and
the `kinomtl-dev` commands and benchmarks that run components alone.

| Page | Read it to |
| --- | --- |
| [Project structure](structure.md) | Find where code lives, which way dependencies point, and where to start a change. |
| [Build and debug](build.md) | Build and test with CMake, and debug in Xcode through a generated project. |
| [Tests](tests.md) | Choose what to run, select and write tests, know the suite's GPU lock and time budget, and keep the Metal contracts current. |
| [Code conventions](code.md) | Follow the language, formatting, naming and include rules, sweep unused includes, and pass the source gates. |
| [Pipeline builds](pipelines.md) | Build every Metal pipeline before timed work, and assert it in tests. |
| [Memory safety and diagnostics](safety.md) | Know the hardening profile, mark views lifetimebound, and run sanitizer builds and Metal Shader Validation. |
| [Documentation conventions](documentation.md) | Place, lay out and check user and contributor docs. |
| [Developer commands](commands.md) | Find each `kinomtl-dev` command, its help and its argument rules. |
| [Decode and encode media](media.md) | Decode saved video and audio latents, or encode an image, a reference video or a waveform. |
| [Transformer and sampling](transformer.md) | Run transformer blocks, denoising steps, the upscaler and AdaIN, read the overdrive gauge and coherence gains, and write noise draws. |
| [Text encoding](text-encoding.md) | Tokenize a prompt, run Gemma, create a text-conditioning station, and predict a duration. |
| [Kernels and benchmarks](benchmarks.md) | Run one kernel on saved tensors, and time adapter fusion, attention and diffusion decoder passes. |

## Build and test

From the repository root, using already installed build tools (see the
[requirements](../../README.md#requirements)):

```bash
cmake -S . -B build -G Ninja

cmake --build build

ctest --test-dir build -j 4 --output-on-failure
```

Omit `-G Ninja` to use the default generator if Ninja is unavailable.

## Before you commit

- Run targeted tests while working and the core suite before committing code changes.
- For documentation changes, run the [documentation checks](documentation.md#documentation-checks)
  and Markdown lint; a complete GPU suite is not required solely for prose.
- Keep generated projects and build directories out of commits.

## Rules for every code change

- Every GPU commit's feedback must be checked.
- Invalid inputs and failures must stop with their cause named.
- Numerical changes need output agreement as well as timings; a component benchmark alone is not
  evidence for a full-run improvement.
- A component never builds a pipeline inside its timed work; see [Pipeline builds](pipelines.md).

## Quick reference

| To | Run |
| --- | --- |
| Run the LTX2 subset | `ctest --test-dir build -L ltx2 --output-on-failure` |
| Run one test directly | `build/tests/kinomtl_tests attention` |
| Format a changed file | `xcrun clang-format -i path/to/changed_file.cpp` |
| Check includes in the changed files | `cmake/include_cleaner.zsh build` |
| Check the documented arguments | `ctest --test-dir build -R '^documentation_arguments$' --output-on-failure` |
| Lint Markdown | `rumdl check .` |
| List the developer commands | `kinomtl-dev --help` |
