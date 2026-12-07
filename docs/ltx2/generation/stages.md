# Stages: drafts, one stage, and what lies between

[LTX2 overview](../README.md) | [Generating video](README.md) | [Arguments](../arguments.md)

A run has two stages by default: a draft at half size, the spatial upscaler, and a refine at full
size. Stop after the draft, run one stage alone, or keep and preview what lies between.

| To | Use |
| --- | --- |
| Preview a prompt or seed quickly, and finish it later | [`--stop-after stage-1`](#drafts) |
| Generate at the given size with no upscale or refine | [`--stages 1`](#one-stage) |
| Keep stage 2's inputs to edit them | [`--save-stage2-start`](#save-the-inputs-to-stage-2) |
| Watch the draft and the refiner's inputs | [`--decode-intermediates`](#decode-intermediate-stages) |

For each stage's recipe, steps and adapters, see [draft and refine](draft-and-refine.md).

## Drafts

`--stop-after stage-1` makes a draft: stage 1 alone, its latents decoded at half the width and
height, for a quick look at a prompt or seed. Run both commands to save and finish the same draft:

```bash
kinomtl --prompt-file prompts/scene.txt --width 768 --height 448 --seed 7 \
  --output drafts/scene.mp4 --stop-after stage-1

kinomtl --restart drafts/scene_run.json --restart-from stage-2 --output renders/scene.mp4
```

- A draft skips the spatial upscaler and stage 2, and turns on what finishes it later: the
  stage-1 latents, the text station and the run log.
- Finishing a draft gives the latents and frames the whole run would have made.
- The draft's own audio is stage 1's.
- `--no-save-latents`, `--no-save-text-conditioning` or `--no-save-run-log` leaves that file out,
  and a draft without all three cannot be finished.
- To decode a draft again, see [restarts](../restart/README.md#choose-a-stage).

## One stage

`--stages 1` runs stage 1 alone at the requested size, with no spatial upscaler and no stage 2.
Its latents are the run's final latents. Run both commands to generate at the given size and
refine at twice that size:

```bash
kinomtl --prompt-file prompts/scene.txt --width 384 --height 256 --seed 7 \
  --output renders/scene.mp4 --stages 1 --save-all-sidecars

kinomtl --restart renders/scene_run.json --restart-from stage-2 --output renders/scene-2x.mp4
```

- A stage-2 restart of it upscales its latents and runs stage 2 at twice its size, here 768x512,
  which gives the run of that size from the same seed.
- A decode restart decodes it again at its own size.
- It saves no sidecars of its own accord, so add `--save-all-sidecars` to keep what its restarts
  read.
- It is the default for an LTX-2.5 [HDR conversion](../hdr.md#sdr-to-hdr-conversions), the
  layout its IC-LoRA was published with.
- A run is one stage or a draft, not both.

## Save the inputs to stage 2

`--save-stage2-start` saves the spatial upscaler's output and the start that stage 2 refines after
AdaIN.

- Both include the generated keyframe slots when present. The stage-1 station holds the audio.
- `--save-all-sidecars` saves these files together with the draft, text and run log needed to
  refine an edited start; see [refine an edited start](../restart/edited-start.md).

## Decode intermediate stages

`--decode-intermediates both` shows the draft and the inputs to the refiner during a two-stage run
or a stage-2 restart. With `--output renders/scene.mp4`, the run writes them under
`renders/scene_intermediates/`:

| Stage | Silent HEVC video | Frame directory | Size |
| --- | --- | --- | --- |
| Completed draft | `stage1.mp4` | `stage1_frames/` | Half width and height |
| Spatial upscale before AdaIN | `stage2_upscaled.mp4` | `stage2_upscaled_frames/` | Full |
| Start used by the refiner | `stage2_start.mp4` | `stage2_start_frames/` | Full |

- `video` or `frames` writes just that format; `both` writes each stage's video and frames from
  the same decode. The default is `off`, independent of `--save-all-sidecars`.
- SDR frames are PNGs and HDR frames are EXRs in the run's chosen authoring space.
- All previews use the run's decoder, frame count, frame rate and chunk decode setting.
- A supplied start gives the draft and the supplied start. A guard retry shows the start used by
  the final attempt.
- Draft-only, single-stage and decode-only runs already produce their stage as the main output.
