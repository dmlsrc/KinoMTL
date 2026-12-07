# Chunked runs

[LTX2 overview](../README.md) | [Generating video](README.md) | [Arguments](../arguments.md)

`--chunked` generates a long clip as overlapping chunks, as the Lightricks reference generates long
clips: chunks of 97 frames, each passing its last 25 to the next.

```bash
kinomtl --prompt-file prompts/walk.txt --frames 361 --chunked --output renders/walk.mp4
```

- [Layout](#layout)
- [Decoding and audio](#decoding-and-audio)
- [Exposure](#exposure)
- [Chunk prompts](#chunk-prompts)

## Layout

- The next chunk's window starts 25 frames before the earlier one ends. Its first latent frames,
  video and audio, are the earlier chunk's last, held fixed while the rest of the chunk denoises
  around them.
- The last chunk takes what remains of the clip. A clip that fits in one chunk runs as one.

| Option | Default | What it sets |
| --- | --- | --- |
| `--chunk-frames` | 97 | Frames per chunk, 8k + 1 |
| `--chunk-carry-frames` | 25 | Frames each chunk passes to the next, 8k + 1, at least 17 (three latent frames) and fewer than a chunk's |
| `--chunk-blend-frames` | All carried frames | How many carried frames are crossfaded when chunks are decoded on their own |

- Any of these chunks the run without `--chunked`.
- `--no-chunked`, or `chunked = false` in a higher layer, turns off a lower layer's layout, such as
  a reused configuration's. A layout given in the same layer still chunks the run.
- A chunked run's `STEM_config.toml` and run log record `chunked = true`.

### How the stages run

- Each stage runs every chunk in order, stage 1's all before stage 2's.
- Chunks bind the transformer as often as a whole clip: stage 1 once, and stage 2 once more only
  when it takes other weights, a refiner or another adapter profile, and not at all when it keeps
  stage 1's.
- An adapter whose [strength changes within a stage](../adapters/timing.md#strength-by-noise-level) binds
  again at each change in every chunk, and where a chunk starts otherwise than the chunk before it
  ended. The plan's `Transformer binds` line counts each stage's binds.
- A chunk's ancestral noise is its stage's seed plus the chunk's index, as the reference's is.
  The initial noise continues one stream from chunk to chunk.
- A chunked run has no generated keyframe slots and no HDR conversion, and text to audio runs
  whole.

## Decoding and audio

The chunks' latents join into one latent of the whole clip, which the latent stations hold, so a
restart reads it as it reads any run's.

| `--chunk-decode` | Video |
| --- | --- |
| `chunks` (default) | Decodes each chunk on its own and joins them as the reference does: of the frames a chunk carries in, the last `--chunk-blend-frames` are crossfaded into the earlier chunk's, and the rest dropped |
| `whole` | Decodes the joined latent as one clip |

- Either way, the audio is decoded chunk by chunk, each chunk's on its own time, and joined
  halfway through each carried region with a 40 ms equal-power crossfade.
- A decode restart may change the decode and the blend; the layout is fixed by the saved latents.

### Audio at the seams

Each chunk's audio is a whole number of audio latent frames, 25 a second. A seam keeps the audio on
the video's time only when the chunk's advance, its frames less the carried ones, is a whole number
of them at the run's frame rate:

| Layout at 24 fps | Advance | Audio latent frames | At the seam |
| --- | ---: | ---: | --- |
| 97 / 25 | 72 frames | 75 | On time |
| 113 / 25 | 88 frames | 91.67, so 91 | The later chunk plays the sound it carries in 26.7 ms after the earlier chunk did, and those 26.7 ms play twice; at 721 frames the stitched audio latent ends 0.2 s early |

- 97/25 at 48 fps and at the NTSC rates slip too.
- A run whose seams slip warns before it denoises, naming the slip and, at a rate where one is
  practical, the advance that keeps the audio on time.

## Exposure

A chunk's new frames, generated or refined beside the frames it carries in, held clean, drift
brighter than the same frames made in one pass, more the further they lie from the carried frames.
A refine of the whole clip keeps the exposure its start gives.

| `--chunk-exposure` | Stage 2's later chunks |
| --- | --- |
| `keep` | Held to their start's exposure (below) |
| `off` | Leaves the refine's exposure |
| `auto` (default) | Keeps it; at a restart, replays the saved run's |

- **How `keep` works:** after the chunk's refine, each of its new latent frames is shifted,
  channel by channel, until its mean is its start's plus what the refine moved the carried frames
  by: the earlier chunk's output there against this chunk's start. The shift moves whole frames,
  so the texture the refine made, and what the carried frames hand on of it, stays. The run log
  records each frame's shift, its mean over channels, under the chunk.
- **At a restart:** a draft records the exposure as it resolved it, so a draft's stage-2 restart
  keeps it too. A run from before the option kept none, so an unchanged restart of one gives its
  output. See [chunk exposure on a restart](../restart/settings.md#chunk-exposure).
- **Stage 1** has no start to hold its chunks to, so a chunked draft's later chunks can still
  drift.

## Chunk prompts

`--chunk-prompts` gives the chunks after the first their own prompts, in order, one flag each,
each prompt whole, commas included. `--chunk-prompt-files` reads them from files instead. In a
configuration file either is a list:

```toml
prompt_file = "opening.txt"
chunk_prompt_files = ["event.txt", "return.txt"]
chunk_frames = 113
chunk_carry_frames = 25
```

- The first chunk takes the run's prompt, and a chunk past the list takes the last prompt.
- A clip of N chunks uses at most the first N - 1 chunk prompts. For a short preview from a longer
  configuration, the plan identifies unused prompts by number, and the run skips their weights and
  encodings.
- The run plan shows the used chunk prompts, and their weighted phrases when `--prompt-weights` is
  on.
- A refiner with text of its own refuses chunk prompts.

### Text stations

- With `--text-conditioning`, the run can use a saved encoding when the prompt text, its position
  in the list and the `--prompt-weights` setting match.
- Before stage 1, the run encodes any missing prompts that the clip uses. If the station supplies
  all of them, the run can proceed without a text encoder.
- When the run writes a text station, it stores the chunk encodings beside the main prompt's
  encoding for a stage-2 restart.
