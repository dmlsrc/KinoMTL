# Reference video

[LTX2 overview](../README.md) | [Generating video](README.md) | [Arguments](../arguments.md)

`--reference-video PATH` guides SDR generation with an SDR Rec.709 clip. The convolutional video
encoder reads the decoded SDR values and encodes the clip at each selected stage's size, and the
model attends to the resulting guide tokens while it generates the new video.

## Options

| Option | Default | What it does |
| --- | --- | --- |
| `--reference-video PATH` | Unset | The SDR Rec.709 clip to guide with |
| `--reference-video-stage` | `both` | `1` for the draft, `2` for the refine, or `both`. Use `1` or `both` with `--stages 1` to guide a single stage at the output size. |
| `--reference-video-strength` | 1 | The guide's strength, from 0 (off, skipping the clip read) to 1 |
| `--reference-video-fit` | `crop` | `crop` resizes to fill and center-crops; `pad` fits the whole frame without upscaling, and pads the bottom and right by reflection or edge extension |
| `--reference-video-filter` | bilinear | `lanczos` selects native Lanczos-3, which widens the filter when shrinking the guide to reduce aliasing |

- **Frames:** KinoMTL takes the requested number of frames from the start of the clip, in order.
  For frame-aligned guidance, choose an `8*k+1` count the clip covers and set `--fps` to its frame
  rate.
- **Resizing:** Lanczos keeps both passes in FP32 and clamps the result to the SDR range before the
  encoder, so sharp edges can differ from a resizer that rounds each pass to 8-bit pixels. Both
  filters read the decoded pixels directly when the fit only crops or pads.
- **Chunks:** in [chunked runs](chunks.md), each chunk gets the corresponding portion of the full
  clip's encoding.
- **Drafts:** a [saved draft](stages.md#drafts) can record a stage-2 guide to use when it is
  finished.
- **Picture only:** the guide supplies no sound. Choose [generated audio](audio.md) separately, or
  supply an existing soundtrack with [`--frozen-audio`](frozen-media.md#video-for-an-audio).
- **HDR:** use [`--hdr-reference`](../hdr.md#sdr-to-hdr-conversions) for SDR-to-HDR conversion.

## Adapters

- Select an in-context LoRA (IC-LoRA) file with `--adapter`, and adjust its stage strengths
  independently of the guide. Repeat `--adapter` to combine compatible entries.
- Adapters that declare a `reference_downscale_factor` need a value of 1, meaning the guide is the
  same size as the stage.

## Add a still of a detail

Add `--image sign.png@-1` to guide a reference-video run with a clear still of the sign in the
clip. The image is positioned one frame before the clip starts. For repeated still guidance on a
chunked clip, add `--image-each-chunk` after the image. See
[image positioning](../images.md#position-and-strength).

## Refine details in one stage

Use Lightricks' Refine Details IC-LoRA with the LTX-2.5 distilled transformer:

- a 1024x576 full-frame pass at the adapter's training tile size;
- the eight-step distilled schedule and deterministic Euler;
- a local copy of the adapter file, and a source with at least 97 frames at 24 fps.

Lightricks documents a spatially tiled denoising workflow for larger sizes; see the
[Refine Details model card](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Refine-Details).

### On the CLI

```bash
kinomtl --model ltx2 --model-generation 2.5 \
  --prompt "Sharp photographic detail, natural texture, and clean edges" \
  --width 1024 --height 576 --frames 97 --fps 24 --stages 1 \
  --stage1-sampler deterministic --no-generate-audio \
  --reference-video source.mp4 --reference-video-stage 1 \
  --adapter "adapters/ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors:1:0" \
  --output renders/detail.mp4
```

### In TOML

Save the equivalent settings as `refine.toml` and run `kinomtl --config refine.toml`.

```toml
model = "ltx2"
model_generation = "2.5"
prompt = "Sharp photographic detail, natural texture, and clean edges"
width = 1024
height = 576
frames = 97
fps = 24
stages = 1
stage1_sampler = "deterministic"
generate_audio = false
reference_video = "source.mp4"
reference_video_stage = 1
reference_video_strength = 1.0
reference_video_fit = "crop"
adapters = [
  { path = "adapters/ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors",
    stage1_strength = 1, stage2_strength = 0 },
]
output = "renders/detail.mp4"
```

### In stage 2 only

Set `--reference-video-stage 2` and use `--adapter PATH:0:1` in a two-stage run, or
[add the guide when finishing a saved draft](../restart/settings.md#guide-stage-2-from-a-saved-draft).
