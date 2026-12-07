# Code conventions

[KinoMTL](../../README.md) | [Development](README.md) | [Project structure](structure.md)

The languages, formatting, names and includes that host code and kernels use, the architecture
rules the source gates check, and how failures and numerical changes are handled.

## Languages

| Code | Language |
| --- | --- |
| Host C++ and Objective-C++ | C++26 |
| Kernels | MSL 4.1 and the Metal 4 command model |

- Use `.mm` with ARC only for code that calls an Objective-C API, such as Metal, AVFoundation or a
  Foundation class.
- Use `.cpp` for the rest, calls to Apple's C frameworks included: CoreFoundation, CoreGraphics,
  ImageIO and CoreVideo.
- In C++, `runtime::Released` releases what a Create or Copy function returned, and a
  `runtime::AutoreleasePool` held around framework calls stands in for `@autoreleasepool`.
- Headers consumed from C++ expose C++ types.

## Formatting

`.clang-format` uses Google's base style, four-space indentation, and 100 columns. Format a changed
file in place:

```bash
xcrun clang-format -i path/to/changed_file.cpp
```

Set the revisions to skip in Git blame:

```bash
git config blame.ignoreRevsFile .git-blame-ignore-revs
```

## Names and spelling

| Name | Style |
| --- | --- |
| Types | `PascalCase` |
| Functions and variables | `snake_case` |
| Constants | `kPascalCase` |
| Namespaces | Follow their directories |

- Use US English and plain ASCII except where Unicode is part of an input contract or test case.
- Shared model infrastructure uses the term adapter; LoRA names that particular format.

## Includes

- Includes name paths from the repository root and never climb with `..`.
- Public engine headers are included as `kinomtl/...`.
- Shared code includes no model-specific code; one model never includes another.

The [structure map](structure.md#dependency-direction) describes the dependency direction.

## Unused includes

Unused-include checks are an occasional sweep.

- The sweep uses an installed LLVM clang-tidy and a build configured with
  `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`. Xcode does not supply clang-tidy.
- clang-tidy's check skips Objective-C++, so `.mm` files and the headers that import a framework go
  to LLVM's `clang-include-cleaner` from the same installation.
- `clang-include-cleaner` never reports a framework import such as `<Foundation/Foundation.h>`,
  since it cannot tie Objective-C uses to the framework headers.

### Check the changed files

The check takes a few seconds and includes untracked files.

```bash
cmake/include_cleaner.zsh build
```

### Apply fixes to the changed files

Review any fixes before keeping them.

```bash
cmake/include_cleaner.zsh --fix build
```

### Check every file

The full sweep takes about 35 seconds and also catches stale includes in unmodified files after
declarations move.

```bash
cmake/include_cleaner.zsh --all build
```

## Source gates

`cmake/source_gates.cmake` checks the code's architecture rules:

- No classic Metal queues, command buffers, or encoders outside its explicit allowlist.
- No MLX or metal-cpp dependency.
- No embedded Python, Python source or script, or Python build step.
- One-way dependencies between engine, configuration, CLI, and programs; public engine headers at
  front-end boundaries; no cross-model includes or kernel-to-layer includes.

## Failures and evidence

- Every GPU commit's feedback must be checked.
- Invalid inputs and failures must stop with their cause named.
- Numerical changes need output agreement as well as timings; a component benchmark alone is not
  evidence for a full-run improvement.

Two more engine rules are covered elsewhere: [pipeline builds](pipelines.md) before timed work,
and [lifetimebound views](safety.md#dangling-views).
