# Tests

[KinoMTL](../../README.md) | [Development](README.md) | [Build and debug](build.md)

The core CTest suite uses small in-repository inputs and CPU references; it requires no downloaded
weights. Run targeted tests while working and the core suite before committing code changes.

## What to run

| Change | Run |
| --- | --- |
| While working | Targeted tests, such as one [label](#select-tests) or [one test](#run-one-test-directly) |
| Code, before committing | The core suite: `ctest --test-dir build -j 4 --output-on-failure` |
| Documentation | The [documentation checks](documentation.md#documentation-checks) and Markdown lint; a complete GPU suite is not required solely for prose |
| Neighborhood attention addressing | Its [separate check](#checks-outside-the-suite) |

## Write a test

Each test names the behavior it protects, uses deterministic inputs, and must fail when that
behavior is broken.

## What the suite covers

Tests mirror the code's parts and model directories:

| Area | Coverage |
| --- | --- |
| Runtime and kernels | Residency, commit errors, embedded libraries, tensor/file validation, and numerical kernel results. |
| LTX2 components | Transformer and sampler math, text and image conditioning, VAEs, vocoder, stations, and cancellation. |
| Text and configuration | UTF-8, JSON/TOML, options, precedence, images, restarts, paths, and run records. |
| CLI and runner | Command shape, help, progress, output bundles, GPU locks, and signal cleanup. |
| Developer commands | Saved-input component runs and their argument validation. |
| Source and documentation | Architecture rules and coverage of runner argument spellings in the user catalogs. |
| Host safety | Optimized vector/span trap controls, compile-policy coverage for every host source, and dangling-view refusals. |

## Select tests

- List tests with `ctest --test-dir build -N`.
- Labels include `engine`, `config`, `cli`, `runner`, `dev`, and `ltx2`.
- The LTX2 subset uses the model's label:

```bash
ctest --test-dir build -L ltx2 --output-on-failure
```

## Run one test directly

Every test is compiled into one program, `build/tests/kinomtl_tests`, which CTest starts once per
test with the test's name. Run one test directly, for a debugger for example:

```bash
build/tests/kinomtl_tests attention
```

- Without an argument the program lists the tests.
- macOS scans each newly linked program when it first starts, so after a library change one
  program costs one scan instead of one per test.

## GPU lock and time budget

The core-suite fixture checks the shared GPU lock before tests start and the elapsed-time budget
after they finish.

- With `SHARED_TEMP_DIR` set, another job's `gpu.lock` blocks the suite.
- A lock owned by an ancestor process is allowed.
- The core budget is 30 seconds in High Power mode; each test also has a 30-second timeout.
- First runs after kernel changes can take longer while Metal recompiles cached pipelines.

## Checks outside the suite

A check that cannot fit the suite's budget or memory runs on its own target, under the same lock
check.

```bash
cmake --build build --target check_neighborhood_attention_offsets
```

This runs neighborhood attention on rows past 2^32 elements, in one 8.9 GB buffer; run it after
changing that family's addressing.

## Metal contracts

Keep `tests/metal_contracts.json` current when adding or removing an embedded library, exported
kernel or mapped test.

- Configure validates its libraries against the actual embedded libraries and requires every
  listed entry point to name registered tests.
- The `library` test then compares the map against every library's actual compiled exports,
  rejecting unmapped or stale entries.
- The mapping enforces an inventory: a mapped test does not establish coverage of every shape,
  dtype, tail or ordering variant. Keep launch-contract assertions and numerical reference checks
  in the relevant tests.

For sanitizer builds and Metal Shader Validation, see
[Memory safety and diagnostics](safety.md).
