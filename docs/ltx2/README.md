# LTX2: video generation

Generate video with optional stereo audio using LTX-2.3 or LTX-2.5. Condition the generation
with text, images, or an [SDR reference video](generation/reference-video.md). The output is an
SDR HEVC MP4 with an optional Apple Lossless audio track, or BT.2100 HLG with EXR frames from an
HDR still on LTX-2.5 or by converting an SDR video on either generation.

```bash
kinomtl --model ltx2 \
  --prompt "A quiet coastal sunrise, cinematic light" \
  --width 1024 --height 576 --frames 121 --save-all-sidecars
```

KinoMTL runs the distilled two-stage recipe: by default eight steps at half resolution, a 2x
latent upscale, then three steps at full resolution; `--stages 1` runs the first stage alone at
full resolution. [Model files](downloads/README.md) must already be on disk.

## Choose a generation

The default is LTX-2.5. Select LTX-2.3 with `--model-generation 2.3`; an explicitly named
transformer can also determine the generation.

| Feature | LTX-2.3 | LTX-2.5 |
| --- | --- | --- |
| Text encoder | Gemma 3 | Gemma 4 |
| Default sampler in both stages | Deterministic Euler | Rectified-flow Euler ancestral, but deterministic Euler for an HDR conversion |
| Text and image conditioning | Yes | Yes |
| SDR reference video conditioning | Yes | Yes |
| Ordinary LoRA adapters | Yes | Yes |
| Optional generated audio | Yes | Yes |
| Restart from saved stages | Yes | Yes |
| Drafts: stage 1 alone, finished later | Yes | Yes |
| One stage at the output size, refined later at twice it | Yes | Yes |
| Several seeds in one run, the prompt encoded once | Yes | Yes |
| Temporal coherence, Enhance-A-Video's gain on the video self-attention | Yes | Yes |
| Generated keyframe slots | No | Yes |
| Native HDR from an EXR still | No | Yes |
| SDR-to-HDR conversion of a video, with Lightricks' IC-LoRA | Yes | Yes |
| Video decoder | Convolutional VAE, or LTX-2.5's diffusion decoder | Convolutional VAE, or the diffusion decoder |

## Guides

Folders hold a topic with several pages; each opens with an index of its pages.

| Guide | Read it to |
| --- | --- |
| [Model files](downloads/README.md) | Download the weights, optional files, and name your own folders or files. |
| [Generating video](generation/README.md) | Set size, length and sampling; make drafts and refines; use the SoL refiners, AdaIN, temporal coherence, audio, text to audio, frozen media, chunked runs, a reference video, and prompt weights. |
| [Image conditioning](images.md) | Place still guides in clip or chunk time, anchor the first frame, use the reference image, and set image strengths and attention. |
| [Adapters](adapters/README.md) | Add adapters and their strengths, name known ones by keyword, select targets, time them by noise level or step, use the distilled adapter, and choose the draft's and the refine's. |
| [HDR](hdr.md) | Generate HDR video from an EXR still or convert an SDR video, and read the HLG, EXR and PQ HEIC outputs. |
| [Video decoding](decode.md) | Choose the video decoder, set temporal tiling, or decode saved latents. |
| [Output](output.md) | Choose encoding settings, and understand sidecars and the run record. |
| [Restart](restart/README.md) | Decode again, rerun stage 2, finish a draft, or generate the audio or video again. |
| [Performance and memory](performance.md) | Understand precision, loading, memory controls, and measured times. |
| [Sparse video attention](sparse-attention.md) | Replace chosen steps' video self-attention with Sol-Attn. |
| [C++ API](api.md) | Call the engine and receive progress or cancellation. |
| [Arguments](arguments.md) | Look up flags, defaults, and support restrictions, grouped by task. |

Shared behavior is in [Running a model](../USAGE.md) and [Configuration](../CONFIG.md).

## Current limits

- Width and height must be multiples of 32 for one stage or 64 for two. A two-stage run
  starts at half size, including when stopped after stage 1. Frames must be `8*k+1`. A duration
  rounds up to a compatible frame count.
- Adapters support ordinary two-dimensional LoRA; see [adapters](adapters/README.md)
  for configuration and unsupported modes.
- No temporal latent upscaling, output super-resolution, or frame-rate conversion.

Model weights have their own licenses; KinoMTL does not redistribute them. Code licensing and
notices are in [LICENSE](../../LICENSE) and [THIRD_PARTY_LICENSES.md](../../THIRD_PARTY_LICENSES.md).
