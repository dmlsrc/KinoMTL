# Text to audio

[LTX2 overview](../README.md) | [Generating video](README.md) | [Arguments](../arguments.md)

`--no-generate-video` generates sound from a prompt alone: the joint model's audio half on its own,
as Lightricks' text-to-audio pipeline runs it, on the distilled recipe. It works on LTX-2.3 and
LTX-2.5 and writes `STEM.m4a`.

```bash
kinomtl --model ltx2 --model-generation 2.5 \
  --prompt "Rain on a tin roof, then distant thunder" \
  --frames 121 --seed 7 --no-generate-video --output renders/rain.m4a
```

## How it runs

| Part | Text to audio |
| --- | --- |
| Stages | One audio-only stage, on stage 1's schedule: the distilled eight steps from 1, `--draft-steps`', or `--stage1-sigmas`; `--draft-steps 2` adds no adapter, its two-step adapter being a video adapter |
| Sampler | Stage 1's: ancestral for LTX-2.5, deterministic for LTX-2.3, or `--stage1-sampler`; no guidance |
| Transformer | The audio half alone: the blocks' audio self-attention, text attention and feed-forward with their tables, and the audio's patchify, AdaLN paths and output head; no video or audio-video attention tensor is read |
| Noise | The audio's initial noise is the noise stream's first draw; an ancestral stage renoises from stage 1's stream, the seed plus 10000 |
| Length | `--frames` or `--duration` at `--fps`, covered as a run with video covers them; `--auto-duration` on LTX-2.5 predicts it from the prompt's audio stream alone |
| Text | The prompt encoded as for any run, or any text station; the transformer attends to its audio stream alone |
| Adapters | Fused into the audio tensors alone; their video targets are left unfused |
| Output | `STEM.m4a`, Apple Lossless at 48 kHz stereo, the MP4's own audio track; see [output](../output.md) |

- The audio is decoded as a run with video decodes it.
- The latents, the run's final ones, hold the audio alone. A
  [decode restart](../restart/README.md#drafts-one-stage-runs-and-text-to-audio) decodes them
  into a new `STEM_stage1_decode.m4a`.
- To give the soundtrack a picture, use a [video restart](../restart/audio-and-video.md#video-restart).

## Refused

Wherever it asks for something:

- `--no-generate-audio`, which leaves nothing to generate;
- images, `--first-frame-mode guide` and `--first-frame-marker always`;
- generated keyframes;
- `--hdr` and `--hdr-reference`;
- a named refiner, `--refiner-steps 1`, and a draft adapter selected by recipe or keyword;
- stage 2's settings: `--stage2-sigmas`, a `--stage2-sampler` or a
  [`--refiner-audio`](audio.md#stage-2s-audio) other than `auto`, and sparse steps of
  `--stage2-sparse-attention`;
- [`--adain`](adain/README.md) at any factor, 0 included, and any of its sub-options at any value,
  since there is no upscaled latent to restyle;
- `--stages 2`;
- sparse steps of `--stage1-sparse-attention`;
- a draft, `--stop-after stage-1`, since the run is its one stage, decoded;
- the frame sidecars, `--save-vae-frames` and `--save-frames`.

Each of the others at its default does nothing and is accepted, so the run's own records read
back.

## Accepted without effect

Kept in the run's records, without a warning:

- the options that only shape the video: its size (`--width`, `--height`), its decoder
  (`--video-vae` and its tiling and sharpening), `--encode-quality` and `--rank26`;
- the refiner's options, `--refiner-path`, `--refiner-text`, `--refiner-text-conditioning` and
  `--refiner-noise`, which a text-to-audio run's refiner, always distilled, takes none of, as with
  any run whose refiner is distilled.
