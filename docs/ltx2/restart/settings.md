# Change settings on a restart

[LTX2 overview](../README.md) | [Restart](README.md) | [Arguments](../arguments.md)

A restart composes its configuration like a run. The saved configuration sits above environment
variables and below a new TOML file, flags and `--set`. Saved video dimensions and frame count
describe the station being resumed.

## What each restart may change

| Restart | May change |
| --- | --- |
| Decode | Output settings, temporal tiling, and the [video decoder](#video-decoder) with its sharpening; with the diffusion decoder, `--seed`. |
| Stage 2 | What a decode restart may change, plus stage-2 sampling, the [refine recipe and adapters](#refine-recipe-and-adapters), [images' stage-2 strengths](#images), an [SDR reference video](#guide-stage-2-from-a-saved-draft), [AdaIN and the refiner's options](adain.md), [chunk exposure](#chunk-exposure) and [refine coherence](#temporal-coherence). |
| Audio or video | See [audio and video restarts](audio-and-video.md). |

For a new prompt or geometry, start a new generation.

## Refused on every restart

- An option whose work already happened cannot change. Prompt, size and completed-stage sampler
  changes are refused with a reason, except where an
  [audio or video restart](audio-and-video.md) generates that stream again.
- Sidecars that the selected stage cannot produce are refused.
- `--seeds` is refused: a restart runs one seed.
- A chunked run's latents follow its chunk layout, so its stage-2 and decode restarts refuse
  `--no-chunked`, like any other change to the layout.
- A run log names every runtime choice the run made, such as generation, audio, noise stream and
  rank-26. A log that lacks one is refused, never filled with today's default.
- A run without audio saved no audio latent. A restart of it that asks for audio is refused, and
  a restart without audio leaves a station's audio unread.

## Video decoder

The [video decoder](../decode.md) stays open at both restart stages:

- `--video-vae`, `--vae-sharpen` and `--vae-sharpen-radius` may change.
- With the diffusion decoder, `--seed` may change too, which draws its texture again.
- A restart decodes with the decoder the saved run selected, unless it names another. A run log
  written before the diffusion decoder existed restarts with the conv decoder it decoded with.
- Naming `--video-vae` drops the saved run's `--video-vae-path`.
- A saved sharpening is refused on a restart that selects the conv decoder, until it is given
  `--vae-sharpen 0`.

```bash
kinomtl --restart renders/scene_run.json --video-vae diffusion --seed 7 --output-dir texture-7
kinomtl --restart renders/scene_diffusion_run.json --video-vae conv --vae-sharpen 0 \
  --output-dir conv
```

## Refine recipe and adapters

- A stage-2 restart can change the refine recipe, adapter selection, strengths and timing.
- Replacing an adapter drops its inherited file choice, strength and timing.
- For a saved bare one-step LV refine, `--refiner sol25-adapter` replaces LV with SoL and keeps
  the one-step schedule by default. The corresponding change to a completed draft is refused.
- Restating a bare LV refine as `--refiner lv-1step` is no change when the selected file,
  schedule, strength and timing still match.
- A decode restart locks the refine's adapter settings and opens no adapter files.
- A stage-2 restart warns, and goes on, when an adapter file the saved run's stage 1 read has
  changed since, by its size or modification time: the stage-1 latents hold its earlier version.

For selection and layer rules, see [draft and refine](../adapters/draft-and-refine.md). To
replace the whole stage-2 transformer with a SoL refiner:

```bash
kinomtl --restart drafts/scene_run.json --restart-from stage-2 --refiner sol25 \
  --output renders/scene-sol25.mp4
```

## Images

- On a stage-2 restart, edit an image's `stage2_strength` to change how strongly it conditions
  the refine.
- The completed draft locks each image's path, effective position, scope, draft strength and
  attention bias.
- A decode restart locks both stages' image settings.

See [image records](../images.md#configuration-records).

### Guide stage 2 from a saved draft

A stage-2 restart can add or change an [SDR reference video](../generation/reference-video.md):

- To reuse a stage-1-only guide in the refine, set `--reference-video-stage 2`.
- The saved draft provides the latents to refine. `--reference-video` adds conditioning tokens,
  and [`--stage2-start`](edited-start.md) replaces the starting latent.
- A decode restart reads the saved latents directly and needs no guide clip.

These commands save a draft with a local style adapter, then refine with the style adapter and
Lightricks' Refine Details IC-LoRA. Give the reference clip the draft's frame count and frame
rate. Repeat the style adapter entry on the restart to keep it in the adapter list, with the same
stage-1 strength. The video guide and the detail adapter both run in stage 2 only.

```bash
kinomtl --model ltx2 --model-generation 2.5 \
  --prompt "Sharp photographic detail, natural texture, and clean edges" \
  --width 1024 --height 576 --frames 97 --fps 24 --no-generate-audio \
  --adapter "adapters/style.safetensors:0.6:0.8" \
  --stop-after stage-1 --output drafts/scene.mp4

kinomtl --restart drafts/scene_run.json --restart-from stage-2 \
  --reference-video source.mp4 --reference-video-stage 2 --stage2-sampler deterministic \
  --adapter "adapters/style.safetensors:0.6:0.8" \
  --adapter "adapters/ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors:0:1" \
  --output renders/scene-detail.mp4
```

## Chunk exposure

- A chunked run's stage-2 restart may change [`--chunk-exposure`](../generation/chunks.md).
  Otherwise it replays what the saved run's stage 2 did with each later chunk's exposure: kept,
  or left to the refine.
- The run log's `configuration` records the exposure as the run resolved it when it started, so
  a run interrupted or failed in stage 2 resumes with it as well.
- A draft records the exposure as it resolved it, so its stage-2 restart keeps it unless the
  draft turned it off.
- A decode restart keeps the exposure as the saved latents hold it, so `auto` and the saved value
  are no change, and records it as the saved run did.

Older run logs record less:

| Run log | Records the exposure | `auto` on a restart |
| --- | --- | --- |
| Current | In its `configuration`, from the start | Replays it |
| Written before that | Only in a completed run's report | Replays a completed run's; leaves an interrupted run's to the refine |
| From before the option | Nowhere; its run kept none | Leaves it to the refine, so an unchanged restart gives the run's output |

To resume an older chunked run that was interrupted, give `--chunk-exposure` as it ran: `keep`,
unless it was turned off.

## Temporal coherence

[Temporal coherence](../generation/coherence.md) follows its stages:

- A stage-2 restart keeps `--draft-coherence` and its window as the saved run drafted with them,
  and `--coherence-frames` and `--coherence-conditions` too when the saved draft took the gain.
- It may set or change `--refiner-coherence` and its window, and the frames and conditions when
  the draft took none.
- A decode restart keeps them all.
- Both compare a stage's strength and window by the tau they give each step of its schedule.
  Written another way that gives each step the same tau, such as `0.9` for `1:0.9`, or `0.98:0`
  for `0.99:0` on a four-step draft, they are no change. A window that gives every step a tau of
  0 is a stage without the gain, as a strength of 0 is.
- An audio restart leaves them out and refuses them, since it holds its video as it is. A video
  restart keeps them, as it keeps the saved run's other options.

## Sparse attention

[Sparse attention](../sparse-attention.md) is compared by what a completed stage
computed, not by how it is written:

- A stage-2 restart keeps stage 1's taus, and its dense layers and refinement if stage 1 ran
  sparse.
- A decode restart keeps both stages'.
- Writing the same taus another way, or changing the dense layers or the refinement of a stage
  that ran dense, is accepted.
