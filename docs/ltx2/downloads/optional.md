# Optional model files

[LTX2 overview](../README.md) | [Model files](README.md) | [Arguments](../arguments.md#model-files)

Files a run needs only for particular options: known adapters, the SoL refiners, the diffusion
video decoder, and FP8 transformers.

| Files | Needed for |
| --- | --- |
| [Known adapters](#known-adapters) | `--adapter sol25`, `lv-2step`, `lv-1step`, `evoworld`, `omninft`, and the stage recipes that load them |
| [The SoL refiners](#the-sol-refiners) | `--refiner sol23`, `--refiner sol25` |
| [The diffusion video decoder](#the-diffusion-video-decoder) | `--video-vae diffusion` |
| [FP8 transformer files](#fp8-transformer-files) | Smaller LTX-2.3 checkpoints |

## Known adapters

KinoMTL finds the [known adapters](../adapters/known-adapters.md) by their keywords in the cache,
or beside the named model files. Download each one you use once:

| Keyword | Download |
| --- | --- |
| `sol25` | `hf download dmlsrc/LTX-2.5-Distilled-SoL-Refiner-LoRA sol-h3-ltx25-distilled-4gb-video-only-fp16.safetensors` |
| `lv-2step` | `hf download lvladikov/LTX-2.5-Stage1-Distill-2step-LoRA ltx25_stage1_distill_2step_rank_64_lora.safetensors` |
| `lv-1step` | `hf download lvladikov/LTX-2.5-Stage1-Distill-2step-LoRA ltx25_stage2_distill_1step_rank_128_lora.safetensors` |
| `evoworld` | `hf download Tommy-Bie/EvoWorld weights/evoworld_lora.safetensors` |
| `omninft` | `hf download zghhui/OmniNFT LTX-2.3-RL-Lora/adapter_model.safetensors LTX-2.3-RL-Lora/adapter_config.json` |

- OmniNFT's is a PEFT export: download its `adapter_config.json` with it, whose declared scale is
  2 at strength 1. Without it the adapter runs at direct strength, half its scale, with a warning.
- Read each repository's page and license before using it.

### lvladikov's adapters

lvladikov's `lv-2step` draft adapter and `lv-1step` refine adapter were trained for LTX-2.5.
KinoMTL can load them for either generation. Both files are in
[lvladikov/LTX-2.5-Stage1-Distill-2step-LoRA](https://huggingface.co/lvladikov/LTX-2.5-Stage1-Distill-2step-LoRA),
under the LTX-2.x Community License Agreement, its `LICENSE-2_x` file. See the
[draft and refine selection rules](../adapters/draft-and-refine.md). Download them once:

```bash
hf download lvladikov/LTX-2.5-Stage1-Distill-2step-LoRA \
  ltx25_stage1_distill_2step_rank_64_lora.safetensors \
  ltx25_stage2_distill_1step_rank_128_lora.safetensors
```

- Each file's ComfyUI copy, with `_comfyui` before `.safetensors`, holds the same tensors and is
  found when the first file is not.
- The author has replaced the files in place before; a new download changes what a run gives.

### The SoL refiner adapter

The SoL refiner adapter (`--draft sol25-adapter`, `--refiner sol25-adapter`, or keyword `sol25`) is
the video side of NVIDIA's SoL refiner for LTX-2.5, as an adapter for LTX-2.5's distilled
transformer, in
[dmlsrc/LTX-2.5-Distilled-SoL-Refiner-LoRA](https://huggingface.co/dmlsrc/LTX-2.5-Distilled-SoL-Refiner-LoRA),
under the LTX-2.x Community License Agreement.

```bash
hf download dmlsrc/LTX-2.5-Distilled-SoL-Refiner-LoRA \
  sol-h3-ltx25-distilled-4gb-video-only-fp16.safetensors
```

- It comes in three sizes, 4, 2 and 1 GB; the larger keeps more of the refiner's change.
- A run takes the largest it finds, unless `--draft-adapter` or `--refiner-adapter` names one.
- The 2 and 1 GB files are `sol-h3-ltx25-distilled-2gb-video-only-fp16.safetensors` and
  `sol-h3-ltx25-distilled-1gb-video-only-fp16.safetensors`.

## The SoL refiners

NVIDIA's one-step refiners are
[Efficient-Large-Model/SoL-Refiner-LTX-2.3-One-Step](https://huggingface.co/Efficient-Large-Model/SoL-Refiner-LTX-2.3-One-Step)
(`--refiner sol23`) and
[Efficient-Large-Model/SoL-Refiner-LTX-2.5-for-MiniMax-H3](https://huggingface.co/Efficient-Large-Model/SoL-Refiner-LTX-2.5-for-MiniMax-H3)
(`--refiner sol25`). KinoMTL reads each one's `transformer/` folder, a Diffusers transformer of
about 38 GB in eight shards, and needs nothing else from either repository. Download that folder
alone:

```bash
hf download Efficient-Large-Model/SoL-Refiner-LTX-2.3-One-Step --include "transformer/*"
hf download Efficient-Large-Model/SoL-Refiner-LTX-2.5-for-MiniMax-H3 --include "transformer/*"
```

- As of 2026-11-10 the LTX-2.3 refiner's repository states no license and has no model card; read
  each page before using it.
- On a run of the other generation than the refiner's, the refiner's text also needs its
  generation's text files, unless `--refiner-text run` or `--refiner-text-conditioning` is given:
  - sol23 on an LTX-2.5 run: LTX-2.3's Gemma 3 folder and an LTX-2.3 checkpoint, as in
    [LTX-2.3](README.md#ltx-23);
  - sol25 on an LTX-2.3 run: LTX-2.5's Gemma 4 file and its distilled transformer file.

## The diffusion video decoder

The [diffusion decoder](../decode.md#the-diffusion-decoder) (`--video-vae diffusion`) reads
LTX-2.5's diffusion VAE file, for either generation; LTX-2.3's repository has none. Download it once
from LTX-2.5's repository:

```bash
hf download Lightricks/LTX-2.5 vae/ltx-2.5-video-vae-bf16.safetensors
```

| Generation | Where a run finds `vae/ltx-2.5-video-vae-bf16.safetensors` |
| --- | --- |
| LTX-2.5 | `--video-vae-path`; else the `--weights-path` pack; else the named transformer's pack; else LTX-2.5's cached main snapshot. |
| LTX-2.3 | `--video-vae-path`; else beside the named checkpoint or transformer, at its place in the repository or by its own name; else LTX-2.5's cached main snapshot. |

- The file holds the encoder too, so a run that selects the diffusion decoder encodes its images
  and reference video with it as well; its encoder and latent statistics are the conv VAE's.
- An LTX-2.3 run's plan shows the LTX-2.5 revision the file came from beside its own, and its
  missing-file error gives the download command above.

## FP8 transformer files

[Lightricks/LTX-2.3-fp8](https://huggingface.co/Lightricks/LTX-2.3-fp8) holds LTX-2.3's dev and
distilled checkpoints with most transformer blocks' linear weights in 8-bit floating point, each
with a scale: about 27 GiB a file against 43 GiB in BF16. KinoMTL reads them like the BF16 files.

- As each block is read, the GPU decodes its FP8 weights, times their scales, into the FP16
  weights a BF16 checkpoint would give. So FP8 saves disk space and reading time, not memory.
- Both FP8 formats, E4M3 and E5M2, are read, with or without a scale.
- The dev file is `ltx-2.3-22b-dev.safetensors` in FP8. The distilled file's transformer is not
  `ltx-2.3-22b-distilled-1.1.safetensors`'s, so it gives other videos than the 1.1 checkpoint.
- The spatial upscaler and Gemma 3 still come from the [LTX-2.3 downloads](README.md#ltx-23).
- The distilled adapter refuses the distilled FP8 transformer, as it refuses the BF16 one.

```bash
hf download Lightricks/LTX-2.3-fp8 --local-dir models/ltx23-fp8 \
  ltx-2.3-22b-dev-fp8.safetensors ltx-2.3-22b-distilled-fp8.safetensors

# The distilled FP8 checkpoint, its VAEs included
kinomtl --model ltx2 --weights-path models/ltx23-fp8/ltx-2.3-22b-distilled-fp8.safetensors \
  --prompt "Clouds drift over a mountain lake" --width 768 --height 448 --frames 121

# The dev FP8 transformer with Lightricks' distilled adapter, which comes from the cache with
# the VAEs
kinomtl --model ltx2 --transformer-path models/ltx23-fp8/ltx-2.3-22b-dev-fp8.safetensors \
  --adapter-distilled true \
  --prompt "Clouds drift over a mountain lake" --width 768 --height 448 --frames 121
```
