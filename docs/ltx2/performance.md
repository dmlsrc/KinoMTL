# Performance and memory

[LTX2 overview](README.md) | [Arguments](arguments.md#model-files)

How KinoMTL loads and holds the models, how to use less memory, and measured times for the decoders
and refiners.

- [Reduce memory use](#reduce-memory-use)
- [Loading](#loading)
- [Stream the transformer](#stream-the-transformer)
- [Adapter preparation](#adapter-preparation)
- [Precision and rank-26 products](#precision-and-rank-26-products)
- [The diffusion video decoder](#the-diffusion-video-decoder)
- [The SoL refiners](#the-sol-refiners)
- [Read measurements](#read-measurements)

[Sparse video attention](sparse-attention.md) has a page of its own.

Use an optimized build for generation and timing. CMake defaults to `RelWithDebInfo` (`-O2 -g`)
when no build type is given. A Debug build is useful for debugging, but its timings are not a
generation baseline.

## Reduce memory use

| Change | Saves |
| --- | --- |
| Reduce width, height, or frame count | Latent and activation sizes |
| Keep [automatic temporal tiling](decode.md#temporal-tiling), or choose shorter decode tiles | The decoder's memory; decode tiling changes nothing else |
| Save latents and the run log | Lets an expensive generation be decoded again separately |
| [Stream the transformer](#stream-the-transformer) | About 34 GB, for a read of its file every step |
| Run [without audio](generation/audio.md) when the video needs none | About 12 GB: the transformer reads and keeps none of its audio weights, and runs a little faster |

## Loading

- **Text:** Gemma layers are read as they run, and so are the text encoder's weights after them:
  the feature projection's video half and then its audio half, each released once applied, then
  each connector's blocks, read while the GPU runs the block before. The prompt's encoding so holds
  a few GB at most, and it is released before transformer generation.
- **Transformer:** blocks load and convert through the first sampling step, overlapping reads with
  the preceding block's GPU work. Later steps reuse the bound weights. A first sampling step
  includes loading work, and should be measured separately from later steps.
- **FP8:** an [FP8 checkpoint](downloads/optional.md#fp8-transformer-files) has about 16 GiB less to read
  than its BF16 counterpart. The GPU decodes each block's FP8 weights into the same FP16 weights as
  the block is read, so once loaded the transformer takes the same memory.
- **Release order:** the transformer is released before audio and video decoding. Audio models are
  released before the video decoder runs.

## Stream the transformer

By default the transformer keeps all 48 blocks once the first step has bound them: about 38 GB of
FP16 weights through both stages, or about 26 GB in a run without audio, which reads none of the
audio weights.

`--stream-transformer` binds every block in every step instead, as the first step binds them, into
the storage of one block:

- Each block is read from the transformer file while the GPU runs the block before, converted on
  the GPU and run, and the next block takes its place.
- The transformer then holds its global weights, one block and two blocks' tensors as read, a few
  GB in all.
- The output is the same, bit for bit.

### The cost

| Transformer file | Read every step |
| --- | --- |
| BF16 | About 38 GB, or about 26 GB without audio |
| [FP8](downloads/optional.md#fp8-transformer-files) | About 21 GB |

- The reads go around the file cache. A step shorter than its read waits for the drive, as stage
  1's short steps at small sizes do; stage 2's steps and larger videos hide the read behind the
  GPU's work. FP8 halves the read.
- Adapters are fused into each block again every step, after their factors are read with the
  block, so a large adapter adds its whole fusion to every step. Lightricks' rank-384 distilled
  adapter (`--adapter-distilled true`) takes about 2 s a step to fuse on an M1 Max: at
  768x448x121, nearly half again on each stage-1 step and an eighth on each stage-2 step.
- A distilled checkpoint needs no adapter, which makes it the cheaper way to stream a distilled
  run.

## Adapter preparation

- Block adapter preparation follows the first-forward loading schedule. Plain and adapted runs
  share the same per-block weight preparation path.
- Blocks with active adapter targets add a queued fusion into the final weight layouts before that
  block's compute. Host reads and factor preparation can overlap the preceding block's GPU work;
  later steps reuse the bound weights.
- Identical effective adapter profiles reuse the transformer across stages. When the profile
  changes, KinoMTL releases the previous transformer and binds the new profile from the original
  checkpoint, so the first step of that stage includes block loading and preparation again.
- A sigma window or a list of strengths that changes the profile within a stage binds again at
  each change, in every chunk of a chunked run. The plan's `Transformer binds` line counts each
  stage's binds before the run starts.

Stage strengths and selection rules are described in
[adapters](adapters/README.md#entries-and-strengths).

## Precision and rank-26 products

- The transformer uses FP16 weights with an FP32 residual stream.
- The video decoder chooses its own precision, FP16 for both decoders, and generation uses the
  audio path's native precision policy.
- The configuration catalog's dtype settings are fixed controls, not alternative implemented
  precision modes.

| `--rank26` | Products selected where supported by the shape |
| --- | --- |
| `all` | Default. Video feed-forward and attention projections. |
| `feed-forward` | Video feed-forward only. |
| `projections` | Video attention projections only. |
| `off` | Dense products. |

Changing the product route can change floating-point rounding. For a comparison, hold the model
files, prompt, geometry, seed, sampling, and output settings fixed, and keep the run records.

## The diffusion video decoder

The [diffusion decoder](decode.md#the-diffusion-decoder) (`--video-vae diffusion`) runs in FP16 and
holds its weights, 0.83 GB, while it decodes. Its buffers are made once per decode, for its largest
tile, and reused by every block, stage and tile; most are made while its first stages already run
on the GPU.

Decodes of saved latents with `kinomtl-dev decode`, warm, on a 64 GB M1 Max in High Power mode,
torch-mps noise at seed 42, without audio:

| Decode | Plan | Time | Peak process footprint |
| --- | --- | ---: | ---: |
| Diffusion, 768x448x121 | One pass | 12.1 s | 9.2 GB |
| Diffusion, 768x448x121, `--vae-sharpen 1` | One pass | 12.1 s | 9.2 GB |
| Conv, 768x448x121 | One tile | 3.0 s | 3.8 GB |
| Diffusion, 1024x576x721 | Automatic: two 384-frame tiles | 124.8 s | 47.9 GB |
| Diffusion, 1024x576x721 | `--vae-temporal-tile-frames 264` (overlap 24): three tiles | 128.1 s | 34.4 GB |

- **Memory:** the decoder's buffers take 8.37 GB of the 768x448x121 decode's footprint, and its
  weights 0.83 GB.
- **Time:** almost all of it is the final stage, which denoises 4x4-patchified pixel noise at full
  resolution: 10.1 s of the 768x448x121 decode's 12.0 s of GPU time, against 1.1 s for stages 1 to
  3 and 0.8 s for stage 4. The time follows the frame count and the output size.
- **Tiles:** when the whole decode does not fit the [decode budget](decode.md#temporal-tiling), the
  decoder [tiles](decode.md#tiles) it, temporal tiles first. Each overlap is computed twice, so
  fewer, longer tiles cost less time: at 1024x576x721 the 49.3 GB budget held two 384-frame tiles,
  3.3 s faster than three of 264 frames, at 13.5 GB more memory.

## The SoL refiners

- The [refiner's stage](generation/sol-refiners.md) binds its transformer only after the run's is
  released, so the two are never in memory together.
- With the run's audio [frozen](generation/audio.md#stage-2s-audio) beside the video, the default,
  it binds the refiner's audio branch too and runs the audio tokens in its step; isolated, it binds
  and runs neither.
- Its prompt encoding, its generation's stock text on a run of the other generation, runs before
  stage 1, beside the run's own.

### A two-step draft refined by sol23

LTX-2.5 two-step draft refined by sol23 with the video isolated, at 1152x640x121, 24 fps, torch-mps
noise at seed 42, warm, on a 64 GB M1 Max in High Power mode:

| Run | Refiner prompt | Upscale | AdaIN | Refiner bind | Refiner step | Decode and encode | Total | Peak process footprint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage-2 restart of the draft, `--refiner sol23 --refiner-audio isolated` | 5.1 s | 0.32 s | 0.007 s | 0.20 s | 35.4 s | 6.8 s | 48.9 s | 29.9 GB |
| Whole run, a two-step draft with `--refiner sol23 --refiner-audio isolated` (stage 1 17.6 s, its adapter's sound side included) | 5.1 s | 0.62 s | 0.008 s | 0.20 s | 35.6 s | 6.9 s | 72.4 s | 41.7 GB |
| LTX-2.3 whole run, `--refiner sol23 --refiner-audio isolated` (eight-step stage 1 68.6 s) | run's own | 0.60 s | 0.009 s | 0.20 s | 35.4 s | 6.9 s | 118.0 s | 41.6 GB |
| Stock stage-2 restart of the draft, three steps with audio | | | | | 120.2 s (stage) | | 129.5 s | 42.2 GB |

Isolated, the refiner's step is one forward of the video alone at 11,520 tokens; its blocks bind
through it, reading the refiner's video branch in BF16. With the video isolated, a whole run's peak
is stage 1's.

### Frozen audio against the video isolated

Stage-2 restarts of another LTX-2.5 two-step draft (seed 1, mlx noise) at 1152x640x121 with the
run's own text, one after another on the same machine:

| Refiner and audio | Refiner weights | Refiner bind | Refiner step | Total | Peak process footprint |
| --- | ---: | ---: | ---: | ---: | ---: |
| `sol25`, frozen | 38.0 GB | 0.31 s | 39.4 s | 48.3 s | 42.2 GB |
| `sol25`, isolated | 26.2 GB | 0.19 s | 35.3 s | 43.5 s | 29.9 GB |
| `sol23`, frozen | 38.0 GB | 0.31 s | 39.4 s | 48.4 s | 42.2 GB |
| `sol23`, isolated | 26.2 GB | 0.20 s | 35.4 s | 43.6 s | 29.9 GB |

Frozen audio binds the refiner's audio branch, 11.7 GB more, and runs its 127 audio tokens and the
audio-video attention in the step: 4.1 s more, about 12%, and 12.2 GB more at peak, which puts the
refiner's stage above the two-step stage 1's 41.7 GB.

## Read measurements

- `--save-run-log` records timings and native process-footprint samples with phase peaks.
- `--save-console-log` keeps the detailed report, and `--verbose` displays it on stderr.
- Compare complete runs under the same power mode and without competing GPU work.

The generation report separates streamed block adapter work from the existing block read, wait,
and bind timings. Run-level fields accumulate across any stage that binds a transformer; step
fields appear in the `stage1_steps` and `stage2_steps` entries:

| Field | Scope | Meaning |
| --- | --- | --- |
| `adapter_prepare_seconds` | Run | Host time copying factors and preparing per-block adapter plans. |
| `adapter_encode_seconds` | Run | Host time encoding and submitting queued fusion, including pipeline setup. |
| `adapter_gpu_seconds` | Step | GPU time in queued adapter fusion commands; a subset of `gpu_seconds`. |
| `bind_host_seconds` | Step | Host block reads, binding, and adapter preparation/encoding during the step; excludes staging-slot waits. |
| `bind_overlap_lower_bound_seconds` | Step | Lower bound on overlap between host binding and GPU busy time during the step. |

- The overlap bound uses host and GPU durations without assuming matching clock epochs. A zero
  bound does not establish that no overlap occurred.
- These fields describe components of the run; do not add them to `wall_seconds` or
  `total_seconds`.
- The run-level adapter fields cover streamed blocks, not every source-admission or global-weight
  operation.

The [developer commands](../development/commands.md) isolate components and offer profiling. Profiling adds
synchronization and timestamp work, so report profiled and ordinary timings separately. Component
timings alone do not establish a full-generation speedup.
