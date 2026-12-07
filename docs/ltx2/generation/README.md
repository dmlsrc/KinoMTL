# Generating video

[LTX2 overview](../README.md) | [Arguments](../arguments.md)

Generate a clip from a prompt and locally available [model files](../downloads/README.md), then use the
page for what you want to change.

```bash
kinomtl --model ltx2 --model-generation 2.5 \
  --prompt "Clouds drift over a mountain lake" \
  --width 768 --height 448 --frames 121 --seed 42 \
  --output-dir renders --save-all-sidecars
```

Use a prompt file or saved text conditioning as described in [Running a model](../../USAGE.md).
[Images](../images.md) can condition particular frames, and a
[reference video](reference-video.md) can guide the whole clip.

## Pages

| Page | Read it to |
| --- | --- |
| [Size, length and sampling](basics.md) | Set the size, frames, duration and frame rate; let LTX-2.5 choose the length; change schedules, samplers and noise; run several seeds; add generated keyframe slots. |
| [Stages](stages.md) | Make a draft, run one stage, save stage 2's inputs, and preview the stages in between. |
| [Draft and refine](draft-and-refine.md) | Choose each stage's recipe, step count and adapter timing, including lvladikov's short counts. |
| [SoL refiners](sol-refiners.md) | Replace stage 2 with one of NVIDIA's one-step refiners. |
| [AdaIN](adain/README.md) | Restyle the upscaled latent before stage 2: auto, the guard and anchored AdaIN. |
| [Temporal coherence](coherence.md) | Steady the video with Enhance-A-Video's attention gain. |
| [Audio](audio.md) | Turn audio off, trim a starting click, and choose what stage 2 does with the audio. |
| [Text to audio](text-to-audio.md) | Generate sound from a prompt alone. |
| [Audio for a video, video for an audio](frozen-media.md) | Hold a video file and generate its sound, or hold a sound and generate its video. |
| [Chunked runs](chunks.md) | Generate a long clip in overlapping chunks, each with its own prompt. |
| [Reference video](reference-video.md) | Guide the clip with an SDR video, as Lightricks' Refine Details does. |
| [Prompt weights](prompt-weights.md) | Raise or lower a phrase's attention with `(TEXT:WEIGHT)`. |

Adapters, still images and restarts have guides of their own: [adapters](../adapters/README.md),
[image conditioning](../images.md) and [restarts](../restart/README.md).
