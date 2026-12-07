# Refine an edited start

[LTX2 overview](../README.md) | [Restart](README.md) | [Arguments](../arguments.md)

Edit the latent stage 2 starts from, then refine the edited version.

## Steps

1. Generate with `--save-all-sidecars`. It keeps the stage-1 latents, the text, the run log and
   both inputs to stage 2.

2. Edit a copy of `scene_stage2_start.safetensors`; see [the file](#the-file).

3. Refine it:

   ```bash
   kinomtl --restart renders/scene_run.json --restart-from stage-2 \
     --stage2-start edited.safetensors --output renders/edited.mp4
   ```

## What stage 2 does with it

- It takes the supplied video and any generated keyframe slots before image conditioning and
  noise.
- It skips the spatial upscale and AdaIN, including its guard.
- It still reads the draft's audio and noise position, applies conditioning and chunk carry, and
  runs the selected refiner.
- Refine adapter timing applies to the restart's denoising schedule.

## The file

| Run | Tensors to edit |
| --- | --- |
| A single pass | `video_latent`, shape `[1,128,F,H,W]`. Keep `generated_keyframes` when the run has slots. |
| Several chunks | `chunk_1.video_latent`, `chunk_2.video_latent` and so on, in the same file. Each includes its own carried rows. |

- With chunks, the metadata lists each chunk's first latent frame, length and carry count, in
  order. A stitched clip loses those overlaps, so edit the chunks.
- The reader checks tensor names, shapes, and finite FP16-representable values. It accepts FP16,
  FP32 or BF16.
- Generation, chunk layout and slot metadata must match the run's when present.

## Records and later restarts

- The run log records the supplied file's path and SHA-256.
- Saving the start on that run copies the supplied file byte for byte.
- A later stage-2 restart of that run uses the bundled copy when it was saved, or the recorded
  input path otherwise.
- `--stage2-start auto` computes the start again. A restart of a run that computed its own start
  computes it again by default.
