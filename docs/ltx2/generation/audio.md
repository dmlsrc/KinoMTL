# Audio

[LTX2 overview](../README.md) | [Generating video](README.md) | [Arguments](../arguments.md)

Audio is generated with the video by default. Turn it off, trim a starting click, or choose what
stage 2 does with it.

| To | See |
| --- | --- |
| Generate the video alone | [Audio on or off](#audio-on-or-off) |
| Remove a click at the start | [Onset trim](#onset-trim) |
| Hold, refine or skip the audio in stage 2 | [Stage 2's audio](#stage-2s-audio) |
| Generate sound from a prompt alone | [Text to audio](text-to-audio.md) |
| Give a video file a soundtrack, or a sound a video | [Audio for a video, video for an audio](frozen-media.md) |

## Audio on or off

Audio generation is on by default, except in an [HDR conversion](../hdr.md#sdr-to-hdr-conversions),
which is video-only.

`--no-generate-audio` denoises the video alone:

- No audio tokens or audio noise. The transformer runs without its audio layers and its audio-video
  attention, so the video differs from the same run with audio.
- No audio, no MP4 audio track and no audio latents are written.
- None of the transformer's audio weights, nearly a third of it, are read.

With audio, it is decoded and vocoded before video decoding, after the transformer is released.
The output is 48 kHz stereo, sized to reach the video's end. See [output](../output.md) for the
audio sidecar.

## Onset trim

| `--audio-onset-trim` | Effect |
| --- | --- |
| `auto` | Detects a click followed by silence at the beginning, and zeroes the first 120 ms when detected |
| `off` | Disables it |
| A duration in milliseconds | Always zeroes that interval |

The trim keeps the sample count.

## Stage 2's audio

`--refiner-audio` sets what stage 2 does with the run's audio, whatever runs the stage:

| `--refiner-audio` | Stage 2's audio | Soundtrack | Distilled stage 2 | `sol23`, `sol25` |
| --- | --- | --- | --- | --- |
| `frozen` | stage 1's, held fixed beside the video | stage 1's | allowed | the default |
| `refined` | noised to the stage's first level and denoised with the video | stage 2's | the default | with a warning: NVIDIA's recipe refines the video alone |
| `isolated` | none: the video alone | stage 1's | with a warning: the video is refined without the audio it plays with | NVIDIA's standalone recipe |

- `auto` uses `frozen` in a one-step refine and `refined` in the distilled three-step refine,
  including the three-step SoL adapter recipe.
- In the one-step SoL and LV recipes, `refined` warns because the adapter was designed for video
  refinement. `isolated` is supported in both.

### How each mode runs

- **Frozen:** the stage's transformer gets stage 1's audio tokens at sigma 0, for their
  timesteps, their prompt modulation and the video's audio-video gate, with the stage's own text's
  audio context, the run's or a refiner's own. The audio is never noised, drawn for or stepped, and
  the video attends to the audio it plays with. It is how LTX holds a modality fixed; Lightricks'
  two-stage pipeline for the dev model holds stage 1's audio in stage 2 this way by default.
- **Refined:** stage 2 draws the audio's noise after the video's, as the distilled stage 2 always
  has. Frozen and isolated draw the video's alone.
- **Isolated:** stage 2 binds and runs none of the audio branch. The distilled stage 2 takes a
  transformer of its own, made without audio tokens, over the weights stage 1 bound.
- The soundtrack and the final latents' audio are stage 1's bit for bit when the audio is frozen
  or isolated.

### Runs and records

- A run without audio has nothing to freeze or refine, and its stage 2 runs the video alone.
- A draft keeps `--refiner-audio` for the stage-2 restart that finishes it, and a run of one stage
  keeps it for its own stage-2 restart, as it keeps `--stage2-sampler` and `--stage2-sigmas`.
- The run log records the audio as stage 2 ran it: `stage2_audio` in its report and
  `stage_2_audio` in its generation receipt. The plan shows it.
