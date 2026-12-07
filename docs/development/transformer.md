# Transformer and sampling

[KinoMTL](../../README.md) | [Development](README.md) | [Developer commands](commands.md)

Run the transformer, denoising steps, the spatial upscaler and AdaIN from saved tensors, read
latents on the overdrive gauge, print a run's coherence gains, and write noise draws.

## Transformer files

`transformer` and `denoise` take the transformer as `CHECKPOINT`:

- a native LTX-2.3 or LTX-2.5 checkpoint or transformer file; or
- a Diffusers transformer folder: the `transformer/` folder of a Hugging Face release, holding
  either `diffusion_pytorch_model.safetensors.index.json` and the shards it names, or a single
  `diffusion_pytorch_model.safetensors`.

A folder binds from its shards as the native transformer it is, under its tensors' native names,
without a converted copy. It holds no text connectors:

- `text` takes a native file that holds them; see
  [text conditioning](text-encoding.md#create-a-text-conditioning-station).
- `kinomtl --transformer-path` takes a folder and finds the connectors with the run's other files.

## Run the transformer

`transformer CHECKPOINT INPUT OUTPUT` reads saved positions, contexts, noise levels, and latent or
hidden-state tensors. Use its `--help` for the complete input names and shapes.

- Supply all audio tensors for the requested modes, or omit them all for a video-only run.
- In a video-only run the video runs alone, as a run without audio does, on weights without the
  audio branch, so an adapter's audio targets are not fused, and the output holds only video
  tensors.
- A step with some of its audio tensors but not all is refused.

| Mode | Work |
| --- | --- |
| `--blocks LIST` | Run blocks independently from `block_NN_video` and, with audio, `block_NN_audio`. Accepts numbers and ranges. |
| `--forward` | Run the whole forward from `video_latent` and, with audio, `audio_latent`. Writes hidden states and outputs. |
| `--heads` | Run output heads alone from `head_video` and, with audio, `head_audio`. |

| Option | Work |
| --- | --- |
| `--rounds` | Time additional forwards; the last writes the result. |
| `--profile` | Time the last forward's dispatches. |
| `--streamed-bind` | Bind blocks through the first forward; cannot combine with `--blocks`. |
| `--chain-states` | Save hidden states after every block, waiting for each block. |
| `--hidden-states` | Residual-stream type: `f32` (default) or `f16`. |
| `--rank26` | `off`, `feed-forward`, `projections`, or `all` (default). |
| `--adapter PATH` | Fuse an adapter into the weights as they bind, at strength 1; repeatable, in order. |

## Run denoising steps

```bash
kinomtl-dev denoise --text-conditioning STATION CHECKPOINT INPUT OUTPUT
```

`denoise` runs each saved step from its own latents.

- Input metadata supplies seed, sampler, frame rate, stage, transition, and noise levels.
- An ancestral step resumes its stage's stream at the saved transition.
- Output contains each step's resulting latents and noise positions.
- Steps saved without audio latents denoise the video alone, as a run without audio does. Steps
  without audio skip audio weights and any adapter targets for them.
- Use `--adapter PATH` to fuse an adapter at strength 1 as weights bind, as with `transformer`.
  Repeat the option to fuse adapters in the order listed.
- `--media-conditioning` supplies saved image conditioning; `--generated-keyframes` and
  `--first-frame-marker` select LTX-2.5 keyframe behavior.

## Upscale a latent

`upscale UPSCALER VAE INPUT OUTPUT` runs the spatial upscaler on a station's `video_latent`.

## Restyle with AdaIN

`adain REFERENCE LATENT OUTPUT` restyles `LATENT`'s `video_latent`, such as `upscale`'s output, to
the per-channel mean and unbiased standard deviation of `REFERENCE`'s, such as the stage-1 station
it was upscaled from.

- This is adaptive instance normalization as the SoL refiner applies it before its refine step.
- It runs on the GPU in FP32 and is rounded once to F16.

### Factor, spread and region

| Option | Effect |
| --- | --- |
| `--factor F` | From 0 to 4 (default 1). Blends the result with the latent as `torch.lerp` does, past 1 an overshoot. |
| `--spread F` | Gives the spread a factor of its own, the level keeping `--factor`'s. |
| `--region S` | Adds the region levels at that strength in windows of `--region-window K` tokens (odd, 3 to 15, default 5), `REFERENCE` on half `LATENT`'s grid each side, as generation's [AdaIN](../ltx2/generation/adain/README.md#how-the-restyle-works) runs them. |

### Anchored

`--anchored` restyles as [`generate --adain anchored`](../ltx2/generation/adain/anchored.md) does,
through the same AdaIN stage with the latent as one chunk:

- `--adain-detail`, `--adain-background` and `--adain-fallback` act as there.
- It runs on the calibration of the refine that `--refiner` and `--refiner-steps` name
  (sol25-adapter in one step by default).
- `REFERENCE` is on half `LATENT`'s grid each side, in as many frames.
- It takes no `--factor` or `--spread`.

### What it reports

- Both sides' tokens.
- The largest and mean change of the channels' means.
- The range of the standard deviations' ratios.
- The overdrive gauge's readings of the reference and of the latent before and after.
- Anchored, also its decision, the texture's factor, the gate's mean and shares, the map's GPU time
  and its notices, and its start's gauge reading with the final it forecasts
  (`anchored start: R, forecasting F`). The start is read as generation reads it: a map's from the
  restyled latent, a uniform start's from the statistics.

## Read the overdrive gauge

`gauge LATENT [LATENT ...]` prints each latent's reading on the same
[overdrive gauge](../ltx2/generation/adain/auto.md#the-overdrive-gauge) `adain` reports: its channel
means, measured on the GPU, projected on the direction from a natural full-size picture's encoding
(0) to the same picture's half-size encoding (1).

## Print temporal coherence

`coherence RUN_LOG` prints a run's [temporal coherence](../ltx2/generation/coherence.md) from its
run log, for each stage and step that took it:

- The step, numbered in its stage's schedule and named by its chunk and attempt where the stage ran
  several (chunks, or the AdaIN guard's retry).
- Its tau and the least, median and largest gain over the blocks.
- With `--blocks`, each block's cross-frame intensity and gain.

## Write noise draws

```bash
kinomtl-dev noise --seed S --counts N[,N...] OUTPUT
```

Each count of `--counts` is one draw from the stream of `--seed`, written as `draw_0`, `draw_1`,
and so on into `OUTPUT`, a new safetensors file, with the stream's position after them in its
metadata.

| `--backend` | Draws | Values |
| --- | --- | --- |
| `torch-mps` (the default) | From Philox block `--offset BLOCKS` (default 0) | F32; with `--f16`, rounded once to F16 |
| `mlx` | MLX's keyed stream, its key split once for each of the `--draws D` draws before them (default 0) | Drawn in BF16 as MLX draws them, written as F32; with `--f16`, drawn in F16 as `mx.random.normal(shape, float16)` draws them |

- `--patches C,F,H,W,P` writes each draw of a `[C, F, H, W]` tensor patchified by `P` in LTX's
  space-to-depth order, as rows of `C * P * P` values.
