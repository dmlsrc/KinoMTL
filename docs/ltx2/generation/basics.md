# Size, length and sampling

[LTX2 overview](../README.md) | [Generating video](README.md) | [Arguments](../arguments.md)

Set a clip's size, length and frame rate, how its stages sample, and how many seeds it runs.

## Size, length, and frame rate

| Option | Default | Meaning |
| --- | --- | --- |
| `--width`, `--height` | 1024, 576 | Final pixel dimensions, each a positive multiple of 32 for one stage or 64 for two. A two-stage draft also takes multiples of 64. |
| `--frames` | 121 | A frame count of `8*k+1`. |
| `--duration` | Unset | Seconds; choose the compatible frame count that covers the requested duration. |
| `--fps` | 24 | Positive frame rate, including a fraction such as `24000/1001`. |

- Choose either frames or duration in a layer. A higher-layer duration replaces lower-layer
  frames, and vice versa.
- Decimal rates and fractions keep their exact values: `23.976` is 2997/125, while `24000/1001`
  selects that broadcast cadence.
- Stage 1 uses half the final width and height; the latent upscaler doubles them for stage 2. Both
  stages keep the requested video length.
- LTX-2.5 can also choose the length itself: see [automatic duration](#automatic-duration).

## Automatic duration

`--auto-duration` lets LTX-2.5's duration head choose the frames, instead of `--frames` or
`--duration`.

```bash
kinomtl --model ltx2 --prompt "A paper boat drifts down a gutter after the rain" \
  --width 768 --height 448 --auto-duration
```

- **What it predicts:** the head reads the prompt's encoding, the text conditioning the
  transformer attends to, and predicts the seconds of the shot the prompt implies.
- **Limits:** KinoMTL clamps the seconds to `--auto-duration-min` and `--auto-duration-max`, 1 and
  30 by default, and takes the 8k + 1 frames at or below them at the frame rate, as the reference
  does: at 24 fps, 30 seconds give 713 frames.
- **When it runs:** the predictor encodes a prompt or loads a saved text station once, before
  generation. It warns when the station records a different model generation.
- **What follows the prediction:** the clip length, where named image positions such as `last`
  land, and the check of generated keyframe slots against that length.
- **Records:** the run log's `duration_head` records the prediction, and a restart takes the
  frames its run recorded.
- **Model file:** the head's file is found with the other LTX-2.5 files, or named with
  `--duration-head-path`; see [downloads](../downloads/README.md#ltx-25). LTX-2.3 has no duration head.

`--no-auto-duration`, or `auto_duration = false` in a higher layer, turns off an automatic
duration that a lower layer, such as a reused configuration, chose. The frames go back to their
default, 121, unless the same layer gives `--frames` or `--duration`.

## Sampling and noise

By default the stages use the distilled schedules:

- Stage 1 runs eight steps from pure noise at 1.
- Stage 2 runs three, starting by renoising the upscaled video latent and stage-1 audio to
  0.909375.

See [draft and refine](draft-and-refine.md) for other recipes, step counts and adapter schedules.

### Schedules

`--stage1-sigmas` and `--stage2-sigmas` replace a stage's schedule. This runs four steps in stage
1 and two in stage 2:

```bash
kinomtl --model ltx2 --prompt "Clouds drift over a mountain lake" \
  --stage1-sigmas 1,0.975,0.725,0.421875,0 --stage2-sigmas 0.725,0.421875,0
```

- A schedule lists noise levels from 0 to 1, each below the one before.
- A stage runs one step for each level after the first, starting from the first, so stage 2's
  first level is the noise its renoising adds back.
- Each level runs at FP32. A final level above 0 stops that stage early.
- The distilled model was trained for its own schedules; others change the output and may lower
  its quality.
- A stage-2 restart may change stage 2's schedule; stage 1's is locked.

### Samplers

Set `--stage1-sampler` and `--stage2-sampler` independently:

| Sampler | Behavior |
| --- | --- |
| `auto` | Deterministic in a one-step refine and ancestral when `lv-2step` drafts. Otherwise deterministic for LTX-2.3 and ancestral for LTX-2.5. |
| `deterministic` | Euler steps without ancestral renoising. |
| `ancestral` | Rectified-flow Euler ancestral steps with additional noise. |

### Noise streams

| `--noise-stream` | Stream |
| --- | --- |
| `mlx` (default) | MLX's keyed stream, drawn in BF16 |
| `torch-mps` | PyTorch 2.13.0's MPS stream |

- Both streams are implemented natively. They produce different noise for the same seed.
- An ancestral stage has its own noise stream, seeded with the run seed plus 10000 for stage 1 or
  20000 for stage 2.
- Save the run log and latents to keep the stream positions for a
  [restart](../restart/README.md).

## Several seeds

`--seeds 7,8,9` runs each seed in turn as a run of its own, with its own outputs and run log.

- [Output naming](../../USAGE.md#choose-output-names) puts each seed in its run's name.
- The runs share the prompt's encoding, so only the first loads the text encoder.
- With [drafts](stages.md#drafts), several seeds can be previewed before one is finished:

```bash
kinomtl --prompt-file prompts/scene.txt --seeds 7,8,9 --output-dir drafts --stop-after stage-1
```

## Generated keyframes

`--generated-keyframes N` adds N evenly spaced interior keyframe slots to an LTX-2.5 run.

- The slots are generated with the video in both stages, carried from stage 1 through the
  upscale, and removed before decoding. Latent sidecars keep them as `generated_keyframes`.
- `--first-frame-marker with-slots`, the default, marks latent frame 0 only when generated slots
  exist. `--first-frame-marker always` marks it in every LTX-2.5 run without adding a token.
- LTX-2.3 has no keyframe embedding and refuses generated slots.

These slots differ from [conditioning on supplied images](../images.md).
