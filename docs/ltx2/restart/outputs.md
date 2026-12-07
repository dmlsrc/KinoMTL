# Restart outputs and records

[LTX2 overview](../README.md) | [Restart](README.md) | [Arguments](../arguments.md)

What a restart writes, what its run log records, and how to reproduce a saved run exactly.

## Names and sidecars

- Without an output override, a restart derives a new name beside the source video. The same
  [fresh-output rules](../../USAGE.md#choose-output-names) apply as for generation.
- Input stations selected for saving are written again under the new output stem, so the
  restart's own bundle can be restarted in turn.
- The saved run's sidecar choices carry over. A restart of a run that saved frames writes its own
  `STEM_frames.safetensors` beside the new video, unless given `--no-save-frames`.

## The run log

- It records the source run and the stations read.
- `generation.source_latent_stage` names the stage that produced the selected latents.
- `restart.latent_stage` keeps the selected slot. For a single-stage source, selecting `stage-2`
  to read the final station therefore records `stage-1` as the source stage.

## Reproduce a run

Keeping the same inputs and settings reproduces:

| Output | Reproduced when |
| --- | --- |
| Latents and audio | Always |
| Decoded frames | The decode plan matches too |
| Encoded MP4 bytes | Not guaranteed; they can still differ |

The [diffusion decoder](../decode.md#noise) draws each tile's noise separately, so its frames
follow its tiles:

- Under `--vae-tiling auto`, a restart that decodes the same latents as one clip reuses the
  recorded plan when the saved run also decoded them as one clip, with a new `--seed` as well.
- The decoder checks the plan against available memory after the output writers open. When the
  saved plan no longer fits, it warns and chooses a new one, which can change the frames.
- To pin a temporal-only plan, use `--vae-tiling custom` with both recorded values,
  `--vae-temporal-tile-frames` and `--vae-temporal-overlap-frames`. Spatial tiles are available
  through automatic planning.
