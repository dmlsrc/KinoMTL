# Video decoding

[LTX2 overview](README.md) | [Arguments](arguments.md)

KinoMTL decodes video with one of two decoders, chosen by `--video-vae`:

| `--video-vae` | Decoder |
| --- | --- |
| `conv` | Default. The generation's convolutional video VAE, tiling the latent in time only. |
| `diffusion` | LTX-2.5's [diffusion decoder](#the-diffusion-decoder), for either generation's latents. |

Each decoder chooses its own precision. Both emit the same frames for the writers, so SDR and
[HDR](hdr.md) outputs work with either.

## Temporal tiling

`--vae-tiling` and its two geometry options serve both decoders.

| `--vae-tiling` | Behavior |
| --- | --- |
| `auto` | Default. The conv decoder uses the longest temporal tiles that fit the memory budget, with 8-frame overlap, and one tile if the whole latent fits. The diffusion decoder [plans its own tiles](#tiles). |
| `single` | Decode the entire latent as one tile. |
| `custom` | Use `--vae-temporal-tile-frames` and `--vae-temporal-overlap-frames`. |

- **Budget:** the automatic budget is the memory the system can still provide without swapping,
  less 4 GiB.
- **Custom defaults:** 256-frame tiles with 24-frame overlap. Giving either temporal geometry
  option alone selects custom tiling; do not combine an explicit tile size with `auto` or `single`
  in the same configuration layer.
- **Custom sizes:** a tile size is 0 for a single tile, or a multiple of 8 of at least 16 frames.
  Overlap must be a nonnegative multiple of 8, and smaller than a nonzero tile size.
- **Short conv tiles:** the conv decoder blends each frame from at most two tiles, so a tile no
  longer than twice its overlap, such as 32 frames overlapping by 16, decodes only a latent that
  fits in two tiles: the clip's, or each chunk's when a [chunked run](generation/chunks.md) decodes
  as chunks. A conv run whose latent would take three is refused once its frame count is known,
  before it denoises: as it starts, or, for an
  [automatic duration](generation/basics.md#automatic-duration), once the duration head has chosen
  its frames.

```bash
kinomtl --prompt-file prompts/scene.txt --frames 721 \
  --vae-tiling custom --vae-temporal-tile-frames 256 --vae-temporal-overlap-frames 24 \
  --save-latents --save-run-log
```

Tiling reduces decode memory. It does not reduce the transformer weights or denoising memory.
See [performance and memory](performance.md).

## The diffusion decoder

LTX-2.5 ships a second video decoder beside its convolutional VAE: a diffusion model that turns
pixel noise into the frames in one step, conditioned on the latent. Four stages of 3-D
neighborhood-attention blocks expand the latent into a context; a final stage of eight blocks
denoises 4x4-patchified pixel noise against that context. The fine texture so comes from noise
the decoder draws, guided by the latent, where the convolutional VAE computes every pixel from the
latent alone. It is opt-in; the convolutional VAE stays the default.

Both generations share one latent space, so the decoder decodes LTX-2.3's latents as well as
LTX-2.5's. Select it with `--video-vae diffusion`:

```bash
kinomtl --model ltx2 --video-vae diffusion \
  --prompt "A quiet coastal sunrise, cinematic light" \
  --width 768 --height 448 --frames 121
kinomtl --model ltx2 --model-generation 2.3 --video-vae diffusion \
  --prompt "A quiet coastal sunrise, cinematic light"
```

- **File:** LTX-2.5's `vae/ltx-2.5-video-vae-bf16.safetensors`, which serves every video VAE role
  of the run: image and reference encoding as well as the decode. An LTX-2.3 run finds it beside
  the named model files, then in LTX-2.5's cached repository; see
  [model files](downloads/optional.md#the-diffusion-video-decoder).
- **Checked first:** a file named with `--video-vae-path` is checked for the selected decoder
  before the run starts, for either decoder. So a conv VAE given to `--video-vae diffusion`, or the
  diffusion file given to the conv decoder, is refused before anything is denoised.
- **Plan and console:** the run's plan names the decoder under `Video VAE`, with its
  `VAE sharpening` and its `VAE noise`, the seed and stream. The decode phase's name starts
  `LTX-2: diffusion VAE decode`, and its line counts the tiles.
- **Run log:** the [`video_decoder` block](output.md#the-video-decoder) records the decoder, its
  noise and sharpening, its tile plan and where its noise stream stopped.

### Tiles

Stages 1 to 3 run once over the whole latent. Stage 4 and the final stage run per tile, and tiles
are blended linearly over their overlaps and written as they finish. Under `--vae-tiling auto`
the decoder picks, from the memory budget above:

1. One pass, when the whole decode fits.
2. Otherwise temporal tiles overlapping by 24 frames, at least 64 frames long when such a plan
   fits, shorter ones when none does. Tiles are equal in length; among the plans that fit, the
   one that computes the fewest final-stage tokens, overlaps included, wins.
3. Spatial tiles, from 1024 down to 64 pixels a side and overlapping by 64 pixels, alone or with
   temporal tiles, only when no temporal plan fits.

On a 64 GB M1 Max with a 49.3 GB budget, a 1024x576x721 decode takes two 384-frame tiles: 47.0 GB
of buffers, 124.8 s. Three tiles of 264 frames, `--vae-temporal-tile-frames 264`, take 33.5 GB and
128.1 s; see [performance](performance.md#the-diffusion-video-decoder).

There are no spatial tiling options. `single` and `custom` set the temporal tiles as for the
conv decoder. A plan past what the device or the kernels can address is refused before the
decode, naming the plan; give shorter tiles.

### Noise

- The decoder's noise is a fresh stream at `--seed` on `--noise-stream`, independent of the
  denoising noise. Each tile takes one FP16 draw of it, in order of time, rows and columns.
- The same latent, seed, stream and plan decode to the same frames.
- Under `--vae-tiling auto`, a [decode restart](restart/outputs.md#reproduce-a-run) reuses the
  recorded diffusion plan when both runs decode the same latents as one clip. When the plan no
  longer fits after the output writers open, the decoder warns and chooses a new plan.
- Change `--seed` to redraw the decoder's texture using the same latents and, when the recorded
  plan fits, the same tiles:

```bash
kinomtl --restart renders/scene_run.json --video-vae diffusion --seed 7 --output-dir texture-7
```

A tiled decode draws each tile's noise separately, so its frames differ from a one-pass decode
of the same latent.

### Sharpening

`--vae-sharpen` sharpens the context the final stage reads with an unsharp mask,
`c + A (c - blur(c))`, before the noise is denoised against it. The amount runs from 0, off and
the default, to 10. `--vae-sharpen-radius` sets the blur's radius in output pixels, above 0 and at
most 8, default 2; the Gaussian's sigma is a quarter of it in context cells.

```bash
kinomtl --restart renders/scene_run.json --video-vae diffusion --vae-sharpen 0.5
```

The conv decoder has no context to sharpen, so a nonzero `--vae-sharpen` with it is refused. A
radius alone sharpens nothing and is accepted.

### Precision and overflow

The decoder runs in FP16 throughout, its BF16 weights converted as they load. Each tile's frames
are checked; a tile that is not finite stops the decode with an error that names the tile:

```text
LTX diffusion video decoder: tile 2 of 3 decoded to frames that are not finite; the FP16 decoder
overflowed. A decode restart with --video-vae conv re-decodes with the conv decoder
```

The saved latents are intact. A [decode restart](restart/README.md) with `--video-vae conv` decodes them
with the convolutional VAE.

### Memory and speed

On an M1 Max, a 768x448x121 latent decodes in one pass in 12.3 s, with a peak process footprint
of 9.2 GB. The decoder's FP16 weights take 0.83 GB of it and its buffers 8.37 GB, made once for
the largest tile and reused by every block, stage and tile. Nearly all of the time is the final
stage; in an earlier measurement of a 12.4 s decode, the parts took:

| Part | GPU time (s) |
| --- | ---: |
| Stages 1 to 3 | 1.11 |
| Stage 4 | 0.82 |
| Final stage | 10.21 |

Longer and larger videos [tile](#tiles) within the budget; the time grows with the final stage's
tokens, overlaps included.

## Decode a saved run again

Save the latent stations and run log, then use a [decode restart](restart/README.md):

```bash
kinomtl --restart renders/scene_run.json --restart-from decode \
  --vae-tiling custom --vae-temporal-tile-frames 128 --output-dir redecode
```

A stage-1 decode uses half the final width and height. Decode restarts do not denoise again. Either
decoder may decode a run's latents, whichever decoded them first.

## Decode a latent file directly

The developer tool can decode a normalized `video_latent` from a safetensors file without a run
log. For LTX-2.3, `CHECKPOINT` is the monolithic checkpoint; for LTX-2.5, it is the conv VAE file.
With `--video-vae diffusion`, it is LTX-2.5's diffusion VAE file, for either generation's latents.

```bash
kinomtl-dev decode --output decoded.mp4 --no-generate-audio \
  models/ltx-2.5-video-vae-conv-bf16.safetensors renders/scene.safetensors
kinomtl-dev decode --video-vae diffusion --seed 7 --noise-stream torch-mps \
  --output decoded-diffusion.mp4 --no-generate-audio \
  models/ltx-2.5-video-vae-bf16.safetensors renders/scene.safetensors
```

The diffusion decode takes `--seed`, `--noise-stream`, `--vae-sharpen` and `--vae-sharpen-radius`
as generation does, and the same tiling options. To include an LTX-2.5 station's audio, omit
`--no-generate-audio` and supply `--audio-vae-path`. `--save-vae-frames` adds PNGs beside the MP4.
`--save-frames PATH` writes FP16 frames in a new safetensors file for comparisons; its metadata
names the decoder that made them.

The developer-only `--memory-gib` overrides the decode budget. Profiling, audio precision,
saved-mel input, and transform controls are described in
[developer commands](../development/media.md#decode-latents); they are not generation flags.
