# C++ engine API

[LTX2 overview](README.md) | [Project structure](../development/structure.md)

The public generation entry point is `kinomtl::ltx2::run_generate(const GenerateRequest&)`,
declared in [`kinomtl/ltx2/generate.hpp`](../../engine/include/kinomtl/ltx2/generate.hpp). It
returns a `GenerateReport` and runs on the calling thread.

## Prepare a request

`GenerateRequest` holds explicit model paths, a prompt or text-conditioning station, geometry,
seed and sampler choices, image conditions, decode settings, and output paths. Give each selected
output a distinct new path; at least one output is required.

The engine request is already resolved. Configuration-file parsing, environment variables,
automatic output names, console formatting, and run-log writing belong to the front end. The
[`config/`](../../config/) and [`runner/ltx2/`](../../runner/ltx2/) code show that composition.

## Progress and cancellation

Set `events` to receive `GenerateEvent` values in order on the thread running generation. The
event declarations are in [`events.hpp`](../../engine/include/kinomtl/ltx2/events.hpp).

Give the request a `std::stop_token` to request cancellation from another thread. The engine
checks before GPU work and phases, after sampling steps, and after each decoded tile's frames.
Cancellation unwinds the run and throws `kinomtl::Canceled`; it does not preempt an in-flight GPU
kernel.

`leftovers` optionally registers outputs with a host that handles signals. The CLI supplies its
own host; an embedding application owns that policy.

## Results and errors

`GenerateReport` records the completed generation; see
[`report.hpp`](../../engine/include/kinomtl/ltx2/report.hpp). Final output paths become visible
only after their contents are complete.

Missing or misshapen inputs, existing outputs, nonfinite latents, and GPU failures throw
`kinomtl::Error`. Handle `kinomtl::Canceled` separately when reporting an intentional stop.
The engine writes no terminal progress by itself; the caller chooses how to present its events.
