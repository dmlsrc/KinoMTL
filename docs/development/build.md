# Build and debug

[KinoMTL](../../README.md) | [Development](README.md) | [Tests](tests.md)

CMake builds the libraries, programs, embedded kernel libraries, and tests, and remains the build
definition when debugging in Xcode.

## Build and test

From the repository root, using already installed build tools:

```bash
cmake -S . -B build -G Ninja

cmake --build build

ctest --test-dir build -j 4 --output-on-failure
```

- Omit `-G Ninja` to use the default generator if Ninja is unavailable.
- A single-configuration build defaults to `RelWithDebInfo` (`-O2 -g`) for libraries, tools, and
  tests.
- Kernel families compile to `build/metallib/` and are embedded into the engine library; no
  external `.metallib` lookup is needed at runtime.

### Why four test jobs

The suite runs four tests at a time (`-j 4`). More jobs gain little:

- The tests share one GPU.
- Every concurrent process keeps its own shard of Metal's shader cache, which compiles each kernel
  again after the kernel changes.

## Debug in Xcode

Generate an Xcode project from the same CMake definition and open it:

```bash
cmake -S . -B build-xcode -G Xcode

open build-xcode/KinoMTL.xcodeproj
```

- The `kinomtl` and `kinomtl-dev` schemes start with `--version`.
- Use the generated project's Debug configuration for debugging.
- Keep generated projects and build directories out of commits.

### Project layout

- The navigator groups programs, libraries, Metal builds, and tests separately.
- Within a target, source groups follow the repository directories and include headers; generated
  sources have their own group.
- CMake refreshes this layout through the normal build, including newly added headers.
- Keep layout changes in CMake, since regeneration replaces manual edits to the generated project.

## Other builds and targets

| Build or target | See |
| --- | --- |
| Sanitizer profiles, each in its own build directory | [Sanitizer builds](safety.md#sanitizer-builds) |
| Benchmark programs, built explicitly | [Kernels and benchmarks](benchmarks.md#benchmark-programs) |
| Checks that cannot fit the core suite | [Checks outside the suite](tests.md#checks-outside-the-suite) |
| Metal Shader Validation's detection control | [Metal Shader Validation](safety.md#metal-shader-validation) |
