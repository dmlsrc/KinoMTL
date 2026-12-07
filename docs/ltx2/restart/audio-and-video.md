# Audio and video restarts

[LTX2 overview](../README.md) | [Restart](README.md) | [Arguments](../arguments.md)

Both restarts read a saved run's final latents and hold one stream as it is while they generate
the other again.

| Restart | Holds | Generates | Writes |
| --- | --- | --- | --- |
| [`--restart-from audio`](#audio-restart) | The video | A new soundtrack, in one stage | `STEM_audio.mp4` |
| [`--restart-from video`](#video-restart) | The audio, in both stages | A new video, from noise | `STEM_video.mp4` |

## Audio restart

A new soundtrack for the same frames; see [audio for a video](../generation/frozen-media.md#audio-for-a-video).

```bash
kinomtl --restart renders/scene_run.json --restart-from audio --seed 7
```

- **What it holds:** the final latents' video, read at sigma 0 and never changed, while one stage
  at the video's size generates the audio again.
- **Prompt and seed:** it encodes the saved run's prompt again, or a prompt given with the
  restart, at the saved seed or one given. A new seed, or a prompt that names the sounds, gives a
  new soundtrack for the same frames.
- **Decoding:** it writes `STEM_audio.mp4`, decoding the held latents again, so `--encode-quality`
  and the decoder options given with the restart apply. A chunked run's latents are decoded
  whole, as `--chunk-decode whole` decodes them.
- **What carries over:** the saved size, frames and frame rate. The images, the chunks, stage 2
  and the refiner do not run again, and the AdaIN and temporal coherence options are left out;
  coherence is refused, since the video is held as it is.
- **Not available:** for a text-to-audio run or an HDR run. A run of a
  [frozen video file](../generation/frozen-media.md#audio-for-a-video) is not restarted at all; run the file
  again.

## Video restart

A new picture for the same sound; see [video for an audio](../generation/frozen-media.md#video-for-an-audio).

```bash
kinomtl --restart renders/voice_run.json --restart-from video --width 768 --height 448 \
  --prompt "A man talks to the camera in a kitchen as a kettle starts to whistle behind him."
```

- **What it holds:** the final latents' audio, the same way, in both stages, while the run
  generates a video to it from noise. Stage 2 holds the audio too (`--refiner-audio frozen`).
- **Which audio:** `--latent-stage stage-1` holds stage 1's audio instead, before stage 2 refined
  it. A [draft](../generation/stages.md#drafts), which has only its stage-1 latents, holds theirs without
  it.
- **Prompt, seed and size:** it encodes the saved run's prompt again, or a prompt given with the
  restart, at the saved seed and size or ones given. A text-to-audio run's soundtrack, or any run
  whose sound is right, can get another picture.
- **Decoding:** it writes `STEM_video.mp4`, with the held latents' audio decoded again.
- **What carries over:** the frames, frame rate and generation are the saved run's, and the
  audio's length follows them. The stages, images, first-frame marker, refiner, AdaIN and
  temporal coherence carry over as any saved option does. A text-to-audio run's soundtrack takes
  the stages a video takes.
- **Chunks:** they are left out. The video is generated whole, beside the whole of a chunked
  run's stitched audio.
- **Not available:** for a run without audio or an HDR run.

### A chunked run's stitched audio

Where a seam's advance is not a whole number of audio latent frames (see
[chunked runs](../generation/chunks.md)), the stitched audio can be shorter or longer than
a clip of its frames takes. The last chunk's rounding can also make it the same length:

| Frames, in 113/25 chunks at 24 fps | Stitched audio |
| --- | --- |
| 721 | 5 latent frames (0.2 s) shorter than the clip's |
| 137 | The clip's 143 latent frames |

The restart saves the audio at the length it holds, and the restarts of its bundle read it so.

## Prompts and text stations

Audio and video restarts encode a prompt:

- They encode the saved prompt, or a replacement prompt when one is set.
- When the saved run has both a prompt and a text station, the station gives way to the prompt.
- To read the saved station instead, clear the prompt with `--set 'prompt=""'` or
  `--set 'prompt={"$clear"=true}'`.
- A run made from a text station alone reads it again, unless the restart supplies a prompt.
- Supplying both a prompt and a text station with the restart is refused.
