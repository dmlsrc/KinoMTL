# Memory safety and diagnostics

[KinoMTL](../../README.md) | [Development](README.md) | [Tests](tests.md)

The `standard` safety profile enables FAST libc++ hardening in every build configuration.
Sanitizer builds and Metal Shader Validation are diagnostics; none of these checks proves memory
safety.

## The standard profile

- The `standard` safety profile enables FAST libc++ hardening across the libraries, programs,
  tests, and generated host sources.
- It applies to both C++ and Objective-C++, in every build configuration.
- `cmake/kinomtl_safety.cmake` owns the policy; do not override it per file or target.

| Check | What it verifies |
| --- | --- |
| `safety_flags` CTest check | Every `compile_commands.json` entry's hardening definition, C++26 mode, and Objective-C++ ARC. Ninja and Makefile builds export `compile_commands.json` automatically. |
| Xcode builds | Xcode uses its native hardening setting; validation inspects its actual build commands. |
| `libcxx_hardening` test | Valid accesses and expected traps for vector and span bounds violations in optimized child processes with `NDEBUG` defined. |

FAST checks selected standard-library contracts. Raw-pointer bounds, borrowed-view lifetimes, and
shader accesses need their own checks; enabling this profile does not prove memory safety.

## Dangling views

- An accessor that hands out a view of memory its object owns, as a span, `HostBytes`,
  `TensorView` or reference, marks its object `[[clang::lifetimebound]]` after its qualifiers.
- A function that returns a view into an owner it takes marks that parameter.
- Clang then refuses a view kept past the statement that made its owner, such as
  `media::read_image(path).pixels()` held in a variable.
- View types such as `HostBytes` and `TensorView` leave their own accessors unmarked, since those
  point into another owner's memory.
- The `dangling_views` test compiles `tests/safety/dangling_probe.cpp` with an engine source's
  command and requires that refusal for each owner type.
- The check sees one statement: a view stored where it outlives its owner needs the owner kept
  beside it, as `Gpu::wrap_memory` takes one.

## Sanitizer builds

For diagnostics, build each sanitizer profile in its own directory and run a bounded selection.

| Profile | `KINOMTL_SAFETY_PROFILE` | Checks |
| --- | --- | --- |
| ASan/UBSan | `asan-ubsan` | Address errors and undefined behavior |
| TSan | `tsan` | CPU data races, in a separate build |

### ASan and UBSan

```bash
cmake -S . -B build-asan -G Ninja -DKINOMTL_SAFETY_PROFILE=asan-ubsan

cmake --build build-asan

ctest --test-dir build-asan -R '^(sanitizer_controls|tensor)$' --output-on-failure
```

### TSan

```bash
cmake -S . -B build-tsan -G Ninja -DKINOMTL_SAFETY_PROFILE=tsan

cmake --build build-tsan

ctest --test-dir build-tsan -R '^(sanitizer_controls|tensor)$' --output-on-failure
```

### What both profiles do

- Both profiles retain FAST and instrument all C++ and Objective-C++ compilation and executable
  links.
- They use `-O1 -g`, frame pointers, and nonrecovering diagnostics.
- The profile-specific `sanitizer_controls` test requires a clean valid case and the intended error
  diagnostics from invalid child processes.
- The ordinary build remains `standard`.
- CPU sanitizers do not instrument MSL or the internals of prebuilt Apple frameworks; use the
  separate Metal checks for shader contracts and diagnostics: the
  [Metal contracts](tests.md#metal-contracts) inventory and
  [Metal Shader Validation](#metal-shader-validation).

### TSan and Metal feedback

- Metal's feedback-block handoff is outside TSan's instrumentation.
- The runtime annotates the publication and lifetime of each immutable feedback capture; the
  callback and its shared state remain instrumented.
- These annotations describe Metal's ownership contract and must not be used to conceal
  unsynchronized application accesses.

### Fit instrumented runs to the budget

- Instrumented runs can exceed the core suite's aggregate budget.
- Cover a complete diagnostic inventory with bounded test-name selections or labels that fit the
  budget, retaining every test and accounting for the fixture checks.
- The complete TSan inventory is not expected to fit one 30-second window.
- Do not raise the budget or treat an unexecuted test as covered.

## Metal Shader Validation

Set Metal diagnostic variables before starting the test process.

- With `MTL_SHADER_VALIDATION=1`, pipeline creation reads the actual compute pipeline's
  `shaderValidation` state and refuses a pipeline that is not enabled.
- A run that selects pipelines, with `MTL_SHADER_VALIDATION_ENABLE_PIPELINES`,
  `MTL_SHADER_VALIDATION_DISABLE_PIPELINES` or a `MTL_SHADER_VALIDATION_DEFAULT_STATE` other than
  `all`, leaves the rest out on purpose: it warns once for each pipeline Metal did not
  instrument, naming it, and goes on.
- `Pipeline::shader_validation()` exposes that state to tests.
- An enabled state alone does not establish that the detector catches the access under
  investigation.

### Run validation

1. Holding the shared GPU lock, so that no other GPU work runs beside it, first run the bounded
   detection control:

   ```bash
   cmake --build build --target check_shader_validation
   ```

2. Then run the affected tests under validation, for example:

   ```bash
   MTL_DEBUG_LAYER=1 \
   MTL_SHADER_VALIDATION=1 \
   MTL_SHADER_VALIDATION_DEFAULT_STATE=all \
   MTL_SHADER_VALIDATION_ENABLE_PIPELINES= \
   MTL_SHADER_VALIDATION_DISABLE_PIPELINES= \
   MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1 \
   MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
   MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1 \
   MTL_SHADER_VALIDATION_GLOBAL_MEMORY=1 \
   ctest --test-dir build -R '^(library|rms_norm)$' --output-on-failure
   ```

### The detection control

- The target uses `tests/engine/runtime/shader_validation.cmake` and checks the existing shared
  GPU-lock guard.
- It runs its probe twice, each in a child process of its own, on a 16-byte buffer: a clean
  last-element read, and a one-past-end read that must give the intended bounds diagnostic. It
  does not write out of bounds.
- Both child processes must report an instrumented pipeline; an unsupported or missing diagnostic
  fails the control and must be recorded as a detection limit.

### Validation runs

- Retain the core fixture and each test's 30-second timeout.
- Cover larger diagnostic inventories with separate bounded selections, including the relevant
  model and residency tests.
- The `transformer` fixture runs ordinary and full barriers as an ordering check.
- Shader Validation and full barriers are diagnostics, not normal generation defaults. Neither
  these checks nor CPU sanitizers provide a general memory-safety guarantee; measure their cost
  separately from normal generation.
