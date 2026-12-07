# Pipeline builds

[KinoMTL](../../README.md) | [Development](README.md) | [Code conventions](code.md)

A component never builds a Metal pipeline inside its timed work: it builds every pipeline its run
will use first, in one concurrent batch. Tests, not review, enforce the rule.

## Why

Metal compiles a pipeline it has not cached in:

| Pipeline | Time |
| --- | --- |
| A small kernel | Tens of milliseconds |
| A product or a convolution tap sum | 0.2 to 0.6 s |

The first run after a kernel changes, or after a system update, pays that for every pipeline it
builds.

## Kernel families

- A kernel family keeps the pipelines it builds on demand in a `runtime::PipelineCache`, which any
  thread may ask.
- It gives a `build_for` that builds the pipeline an encode would run, through the same code that
  encode uses to choose it.
- A family with a small fixed set builds all of it when it is made, through `Library::build`.

## Components

- A component gives the jobs that build every pipeline its run will use, `pipeline_builds()`, and
  runs them in one concurrent batch before its timed work:
  - `runtime::run_concurrently`, or
  - a `runtime::PipelineBatch` when the builds can overlap reads or another component's work.
- A component whose layers bind as it runs describes its products from its configuration, before
  its weights exist.
- A part whose calls are known only once it is assembled, such as a bound part's adapter fusions,
  builds all their pipelines at once before it encodes the first.

## Threads

- Only pipeline builds, and the library lookups they need, run on other threads; one thread still
  drives the Gpu.
- A batch runs at utility QoS, below the work beside it. Destroying a batch waits for its jobs to
  finish, so a batch must be destroyed before anything its jobs read.

## Generation

- `generate` starts the prompt's builds, then the denoising's and the decoders' and those of the
  optional parts it runs (sparse attention, the diffusion decoder), before it encodes the prompt.
- It builds nothing for the parts a run does not use.
- An automatic duration starts the prompt's and the duration head's while the prompt encodes.

## How tests enforce it

- `runtime::pipeline_builds()` counts every build in the process, and
  `runtime::pipeline_builds(library)` one kernel library's.
- Each component's test lets its batch finish, then holds its first run to no build, on a product
  family of its own so that earlier checks cannot satisfy it.
- A build list that misses a call fails that test.
- A new kernel family or component follows the same pattern and adds the same assertion.
