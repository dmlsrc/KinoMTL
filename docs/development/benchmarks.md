# Kernels and benchmarks

[KinoMTL](../../README.md) | [Development](README.md) | [Developer commands](commands.md)

Run one kernel on saved tensors with `kinomtl-dev kernel`, or time adapter fusion, attention and
the diffusion decoder's passes with standalone benchmark programs.

## Run one kernel

`kinomtl-dev kernel NAME INPUT OUTPUT` reads safetensors inputs and writes a new file containing
`out`.

| Kernel | Required tensors |
| --- | --- |
| `rms_norm_weighted_fp32_opmath` | `x`, F16 with last dimension D; `weight`, F16 `[D]`; `eps` and `weight_offset`, F32 scalars. |
| `winograd_conv3d` | `x`, F16 `[F, H, W, C]`; `weight`, BF16/F16 `[O, C, 3, 3, 3]`; `bias`, `[O]`. |

For Winograd:

- An F32 scalar `rms_eps` applies PixelNorm and SiLU while reading input.
- A nonzero F32 scalar `fp32_transform` retains the transformed input in FP32.

## Benchmark programs

| Program | Times |
| --- | --- |
| [`kinomtl-adapter-bench`](#adapter-fusion) | Fusion with real adapter factors. |
| [`kinomtl-attention-bench`](#attention) | One attention call on a safetensors capture. |
| [`kinomtl-diffusion-passes-bench`](#diffusion-decoder-passes) | One of the diffusion video decoder's passes on seeded synthetic inputs. |

Each is a standalone target: `EXCLUDE_FROM_ALL`, outside the core test inventory, and built
explicitly.

## Adapter fusion

`kinomtl-adapter-bench` measures fusion with real adapter factors. Its measurement is a run of the
developer library, which the `adapter_bench_run` test runs on a small FP8 checkpoint to check the
saved weights.

1. Build it explicitly in an [optimized build tree](build.md#build-and-test):

   ```bash
   cmake --build build --target kinomtl-adapter-bench
   ```

2. Run it, replacing the adapter path with a local file:

   ```bash
   ./build/kinomtl-adapter-bench adapters/style.safetensors adapter-bench-output \
     --warmup 2 --iterations 4
   ```

- The output directory must not already exist.
- The two positional arguments come first; option values use separate arguments, as in
  `--warmup 2`.

### Adapter fusion options

| Option | Default | Meaning |
| --- | --- | --- |
| `--iterations N` | `4` | Measured iterations per case, from 1 through 100. |
| `--warmup N` | `0` | Warmup iterations per case, from 0 through 100; their records have `warmup: true` and negative iteration numbers. |
| `--reuse` | Off | Reuse the prepared fusion and its buffers across iterations; otherwise prepare a fresh fusion each time. |
| `--distinct` | Off | Load a separate copy of the same factor pair for the second term; otherwise both terms share the pair. |
| `--strength S` | `0.5` | First term's finite direct strength. |
| `--second-strength S` | `-0.125` | Second term's finite direct strength. |
| `--checkpoint PATH` | Unset | Use compatible checkpoint tensors as base weights instead of the deterministic F16 pattern. |

### What it measures

- The benchmark selects one target per matrix shape, with both dimensions from 1024 through 16384
  and rank at most 512, retaining the factors' dtype and rank.
- With `--checkpoint`, it selects only targets placed into that checkpoint and reads each as a run
  does: an FP8 weight with its scale, which the fusion decodes it with.
- Each shape runs one- and two-term fusion, with finite checking both off and on.
- Strengths use direct scaling.

### Adapter fusion output

Stdout emits JSON lines with the target, shape, rank, term count, sharing/reuse mode, and timing
fields: `factor_seconds`, `prepare_seconds`, `encode_seconds`, `submit_wait_seconds`,
`check_seconds`, `wall_seconds`, and `gpu_seconds`, plus the commit count.

- Factor loading and base construction happen before iteration timing; `factor_seconds` is the
  same per-shape measurement repeated in each record.
- With `--reuse`, initial fusion preparation also happens before iteration timing.
- Compare cases with those scopes held fixed.

The last measured iteration with finite checking enabled saves each case's F16 `weight` tensor in
`shape-N-terms-M.safetensors` under the new output directory. These files support independent
numerical comparisons.

Component timings do not establish a full-generation speedup; see
[performance measurements](../ltx2/performance.md#read-measurements).

## Attention and diffusion decoder passes

Two more standalone targets time kernels outside generation. Build both explicitly, like the
adapter benchmark:

```bash
cmake --build build --target kinomtl-attention-bench kinomtl-diffusion-passes-bench
```

### Attention

`kinomtl-attention-bench CAPTURE` times one attention call on a safetensors capture's F16 `query`,
`key` and `value`, on the GPU and by the wall clock, with each kernel's GPU time from extra
profiled calls:

```bash
./build/kinomtl-attention-bench captures/stage2_block12.safetensors --tau 1.25 --rounds 5
./build/kinomtl-attention-bench captures/decoder_stage5.safetensors --attention neighborhood
```

| Option | Meaning |
| --- | --- |
| `--attention sparse\|dense\|neighborhood` | Routed sparse attention (the default), along the Morton order of the grid the capture's metadata names (`"grid": "F,H,W"`); dense attention, which needs no grid and lets keys and values hold their own token count, so a capture can be cross-attention; or the diffusion decoder's neighborhood attention, heads of 64 over the window the metadata names (`"window": "F,H,W"`). |
| `--head-dim 128\|64` | The dense attention's head width (default 128). |
| `--over-queries` | Neighborhood attention writes its output over the queries, restored before each call outside the timings. |
| `--tau T`, `--refinement R` | The sparse call's tau and refinement, as in [sparse attention](../ltx2/sparse-attention.md). |
| `--rounds N`, `--profile-rounds N` | Timed calls and profiled calls, 1 to 100 (defaults 5 and 1). |
| `--output NEW_FILE` | Write the call's output as `out` for comparisons. |

### Diffusion decoder passes

`kinomtl-diffusion-passes-bench PASS` times one of the diffusion video decoder's passes on seeded
synthetic inputs of a stage's shape, reading no weights.

- Each result is a JSON line with the median, least and most GPU time of a round and its wall time.
- `--grid T,H,W` and `--width C` set the shape, by default the final stage's at 768x448x121
  (121x112x192 by 256).
- `--rounds` and `--warmup` set the rounds.
- The header of its source file,
  [`dev/diffusion_passes_bench.cpp`](../../dev/diffusion_passes_bench.cpp), lists every option.

| Pass | Times |
| --- | --- |
| `norm`, `norm-modulated` | The weighted RMSNorm, alone or with the AdaLN modulation. |
| `silu-mul`, `silu-check` | SiLU times up of one SwiGLU chunk, or its error against an FP64 reference rounded once to FP16. |
| `swiglu` | The whole SwiGLU, chunk by chunk (`--chunk`, `--hidden`, `--route stacked\|gate`). |
| `qk` | The fused query and key product with its norms and rotary embedding. |
| `sharpen` | The context sharpening at `--radius` pixels. |
| `shuffle` | A pixel shuffle written by its product's store (`--placement placed`) or by a separate gather (`separate`). |
| `noise` | The final stage's FP16 pixel noise, drawn patchified, on `--route mlx` or `torch-mps`. |

Component timings do not establish a full-decode speedup; time a whole decode with
[`kinomtl-dev decode`](media.md#decode-latents).
