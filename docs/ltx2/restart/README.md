# Restart from saved stages

[LTX2 overview](../README.md) | [Arguments](../arguments.md)

A restart reruns part of a saved generation from its run log: decode it again, refine stage 2
again, finish a draft, or generate the audio or the video again while holding the other.

| Page | Read it to |
| --- | --- |
| This page | Save what a restart needs, choose a stage, and use other stations. |
| [Audio and video restarts](audio-and-video.md) | Give the same frames a new soundtrack, or the same sound a new picture. |
| [Refine an edited start](edited-start.md) | Edit the latent stage 2 starts from and refine it. |
| [Change settings](settings.md) | See what each restart may change, and how it treats the decoder, adapters, images, chunks, coherence and sparse attention. |
| [AdaIN on a restart](adain.md) | Replay, retarget or measure stage 2's AdaIN. |
| [Outputs and records](outputs.md) | Find the restart's files and run log, and reproduce a run exactly. |

## Quick reference

Every restart starts from `kinomtl --restart RUN_LOG`, such as `renders/scene_run.json`. Add:

| To | Add |
| --- | --- |
| Decode the final latents again | Nothing, or `--output-dir DIR` |
| Preview stage 1 | `--restart-from decode --latent-stage stage-1` |
| Refine stage 2 again, or finish a draft | `--restart-from stage-2` |
| Give the same frames a new soundtrack | `--restart-from audio`, with a new `--seed` or prompt |
| Give the same sound a new picture | `--restart-from video`, with a new prompt or size |
| Refine an edited stage-2 start | `--restart-from stage-2 --stage2-start FILE` |
| Redraw the diffusion decoder's texture | `--video-vae diffusion --seed N` |

## Before you restart

Save the run's stations during the original generation:

```bash
kinomtl --prompt-file prompts/scene.txt --output renders/scene.mp4 --save-all-sidecars
```

- A restart reads a `kinomtl.run.v4` run log and its saved tensor stations. Older run-log
  formats are refused; use the build that wrote them.
- Unknown saved options are always refused, even with `--unknown-keys warn`.
- A run log records its outputs with the paths given to the run. A relative path is looked up
  by name beside the run log first, then as recorded from the current folder, so a run log kept
  apart from its files still finds them.

## Choose a stage

| Restart | Required stations | Work performed |
| --- | --- | --- |
| `--restart-from decode` | Final latents, normally `STEM.safetensors` | Decode stage 2's video and optional audio; no denoising. This is the default. |
| `--restart-from decode --latent-stage stage-1` | `STEM_stage1.safetensors` | Decode stage 1 at half the final width and height. |
| `--restart-from stage-2` | Stage-1 latents and text conditioning | Upscale stage 1's latents, restore the noise-stream position, and run stage 2 before decoding. |
| `--restart-from audio` | Final latents | Hold their video as it is and generate its audio again in one stage; decode both. See [audio restarts](audio-and-video.md#audio-restart). |
| `--restart-from video` | Final latents | Hold their audio as it is in both stages and generate a video to it; decode both. See [video restarts](audio-and-video.md#video-restart). |

```bash
kinomtl --restart renders/scene_run.json --output-dir redecode
kinomtl --restart renders/scene_run.json --restart-from decode --latent-stage stage-1 \
  --output-dir preview
kinomtl --restart renders/scene_run.json --restart-from stage-2 --output-dir refine
```

No restart takes `--stop-after stage-1`.

### Drafts, one-stage runs and text to audio

Some runs save fewer stations, which changes what each restart reads:

| Saved run | Its stations | On a restart |
| --- | --- | --- |
| [Draft](../generation/stages.md#drafts) | Stage-1 latents, no final latents | `--restart-from stage-2` finishes it. `--latent-stage stage-1` decodes its stage 1 again. `--restart-from video` holds its stage-1 audio. |
| [One stage](../generation/stages.md#one-stage) | One station, `STEM.safetensors`, its stage-1 and final latents at once | A decode restart, with either `--latent-stage`, decodes it again at the run's size, named `STEM_stage1_decode`. `--restart-from stage-2` reads it as stage 1 and runs stage 2 at twice the size, with two stages. Neither changes `--stages`. |
| [Text to audio](../generation/text-to-audio.md) | `STEM.safetensors`, the audio latent alone | A decode restart decodes it again into a new `STEM_stage1_decode.m4a`. `--restart-from stage-2` is refused: there is no stage 2. `--generate-video` cannot change on a decode restart, which decodes the streams the run generated. `--restart-from video` generates a video to its audio. |

## Use other stations

- `--restart-latents PATH` supplies a different latent station.
- A stage-2 restart can take its required prompt tensors from `--text-conditioning PATH`. An
  [HDR conversion's](../hdr.md#sdr-to-hdr-conversions) restart takes its scene embedding again
  without one.
- Each station must meet the selected stage's shape and metadata requirements.
- A decode or stage-2 restart reads a station's audio at the length it holds when the station
  records the run's frame rate, as every station a run saves does. A station that records
  another rate, or none, must hold the audio of a clip of the run's frames: audio made for
  another frame rate is refused rather than decoded short or long.
