# Audio for a video, video for an audio

[LTX2 overview](../README.md) | [Generating video](README.md) | [Arguments](../arguments.md)

LTX-2 makes video and audio together, each attending to the other in every block. KinoMTL can hold
one of them as it is, read at sigma 0 and never noised or changed, while the run generates the
other beside it.

| Input | Holds | Generates | Stages |
| --- | --- | --- | --- |
| [`--frozen-video FILE`](#audio-for-a-video) | A video file's frames | Its soundtrack | One, at the video's size |
| [`--frozen-audio FILE`](#video-for-an-audio) | An audio file's sound, or a video file's sound track | A video to it | A video's, both holding the audio |

To do the same from a saved run's latents, use an
[audio or video restart](../restart/audio-and-video.md).

## Audio for a video

The prompt describes the scene and what it sounds like:

```bash
kinomtl --model ltx2 --model-generation 2.5 --frozen-video input/clip.mp4 \
  --prompt "A busy street at dusk: traffic hums, a bus brakes, people talk as they pass." \
  --width 768 --height 448 --output-dir renders
```

- **The video:** its frames from the start, as many as make 8k + 1 unless `--frames` or
  `--duration` takes fewer, are encoded by the video VAE at the run's size, fitted as
  `--frozen-video-fit` says.
- **The audio:** one stage at the video's size denoises it from noise beside the held video, on
  stage 1's schedule and sampler, as stage 2 holds stage 1's audio for a refiner.
- **The size:** it only sets what the model sees of the video. A smaller one is faster, and the
  MP4 keeps the file's own.
- **The MP4:** the file's own video track, passed through untouched, with the new audio over the
  frames the run held. Any frames after them play silent: at most 7 when the run takes all it can.
- **No frame is decoded,** so `--save-frames` and `--save-vae-frames` are refused.
- **No restart:** run the file again, with a new seed or prompt, for another soundtrack.

### Frame rate

The MP4 keeps the file's frame times, so the run takes the file's exact frame rate: for a
duration's frames, for the new audio and in its records.

- An `fps` given in any layer, a reused `STEM_config.toml`'s included, must be the file's within
  0.1%, such as 29.97 for 30000/1001, and then gives way to it.
- Any other is refused before the run starts, naming the layer that gave it.

### Not available with a frozen video

Images, generated keyframes, the first-frame marker, a reference image, chunks, HDR and a refiner.
[Prompt weights](prompt-weights.md) weight the audio's phrases with `(TEXT:WEIGHT:a)`.

## Video for an audio

The prompt describes the scene the sound belongs to: who speaks, sings or plays, and what makes
each sound.

```bash
kinomtl --model ltx2 --model-generation 2.5 --frozen-audio input/voice.wav \
  --prompt "A woman sits at a kitchen table and talks to the camera, smiling now and then." \
  --duration 8 --width 768 --height 448 --output-dir renders
```

- **The audio:** held in both stages, while the video denoises from noise beside it, attending to
  it in every block.
- **Encoding:** its sound from the start, as long as the run's frames last at the run's frame rate
  (24 unless `--fps` is given), is resampled to the audio VAE's 16 kHz and encoded by the audio
  VAE's encoder, the way LTX's audio-to-video pipeline encodes it.
- **Length:** without `--frames` or `--duration`, the run takes as many frames as the sound
  covers, at most the default 121. Frames or a duration given must be covered.
- **Channels:** stereo is held as it is, and mono on both channels; more channels are mixed down
  to two.
- **The MP4's sound:** the file's own samples as read, from its start to the clip's end, written
  as Apple Lossless at the file's rate and channels; nothing of the audio is decoded.
  `--save-audio-sidecar` writes the same samples as a WAV.
- **No restart:** run the file again, with a new seed or prompt, for another video.

### What works with a frozen audio

- The run has a video's stages, and stage 2 holds the audio too (`--refiner-audio frozen`).
- Images, the first-frame marker, a refiner and AdaIN work as in any run.
- Chunks, HDR and an automatic duration do not.
- [Prompt weights](prompt-weights.md) weight the video's phrases with `(TEXT:WEIGHT:v)`.
