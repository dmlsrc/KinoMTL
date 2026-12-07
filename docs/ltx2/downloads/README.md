# Model files

[LTX2 overview](../README.md) | [Arguments](../arguments.md#model-files)

KinoMTL reads local safetensors checkpoints. Download the files for one generation before running
it; LTX-2.5 is the default. The commands below use the Hugging Face cache, where KinoMTL finds the
files automatically.

| Page | Read it to |
| --- | --- |
| This page | Install the download tool, get access, download LTX-2.5 or LTX-2.3, and check a run's files. |
| [Optional files](optional.md) | Download known adapters, the SoL refiners, the diffusion decoder or FP8 transformers. |
| [Where files are found](locations.md) | Download into your own folders, name files explicitly, use Diffusers folders, and understand cache lookup. |

## Install the download tool

Install Hugging Face's `hf` CLI with [Homebrew](https://formulae.brew.sh/formula/hf):

```bash
brew install hf
hf --help
```

Homebrew manages the download tool and its dependencies separately from KinoMTL's native build and
runtime. The [Hugging Face CLI guide](https://huggingface.co/docs/huggingface_hub/guides/cli)
documents its login, download, and cache commands.

## Get access

Open the model pages you need, read their licenses, and complete any access form before
downloading. LTX-2.5 and Google's plain Gemma 3 require accepting access conditions on their model
pages. Logging in to the CLI does not grant access by itself.

| Repository | Needed for |
| --- | --- |
| [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) | All five components for the default LTX-2.5 route. |
| [Lightricks/LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) | LTX-2.3's distilled checkpoint and spatial upscaler. |
| [Lightricks/gemma-3-12b-it-qat-q4_0-unquantized](https://huggingface.co/Lightricks/gemma-3-12b-it-qat-q4_0-unquantized) | LTX-2.3's default text encoder. |
| [google/gemma-3-12b-it](https://huggingface.co/google/gemma-3-12b-it) | Optional LTX-2.3 text encoder for `--gemma-variant plain`. |
| [Efficient-Large-Model/SoL-Refiner-LTX-2.3-One-Step](https://huggingface.co/Efficient-Large-Model/SoL-Refiner-LTX-2.3-One-Step) | Optional SoL refiner for `--refiner sol23`, its `transformer/` folder. |
| [Efficient-Large-Model/SoL-Refiner-LTX-2.5-for-MiniMax-H3](https://huggingface.co/Efficient-Large-Model/SoL-Refiner-LTX-2.5-for-MiniMax-H3) | Optional SoL refiner for `--refiner sol25`, its `transformer/` folder. |
| [lvladikov/LTX-2.5-Stage1-Distill-2step-LoRA](https://huggingface.co/lvladikov/LTX-2.5-Stage1-Distill-2step-LoRA) | Optional `lv-2step` and `lv-1step` adapters for the named recipes or the bare two-step draft and one-step refine. |
| [dmlsrc/LTX-2.5-Distilled-SoL-Refiner-LoRA](https://huggingface.co/dmlsrc/LTX-2.5-Distilled-SoL-Refiner-LoRA) | Optional SoL adapter for the `sol25-adapter` draft or refine recipes, also available by the keyword `sol25`. |
| [Tommy-Bie/EvoWorld](https://huggingface.co/Tommy-Bie/EvoWorld) | Optional adapter for `--adapter evoworld`. |
| [zghhui/OmniNFT](https://huggingface.co/zghhui/OmniNFT) | Optional LTX-2.3 adapter for `--adapter omninft`. |

Create a read token in your [Hugging Face token settings](https://huggingface.co/settings/tokens),
then log in with the account that has access:

```bash
hf auth login
```

## LTX-2.5

Download the five files used for default generation with audio:

```bash
hf download Lightricks/LTX-2.5 \
  diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors \
  text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors \
  vae/ltx-2.5-video-vae-conv-bf16.safetensors \
  vae/ltx-2.5-audio-vae-bf16.safetensors \
  latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors
```

Add `--dry-run` to this `hf download` command to preview the files and download size first. It
contacts Hugging Face for metadata but does not download the weights.

| Component | Path within the pack |
| --- | --- |
| Transformer | `diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors` |
| Gemma 4, tokenizer, and feature projection | `text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` |
| Convolutional video VAE | `vae/ltx-2.5-video-vae-conv-bf16.safetensors` |
| Audio VAE and vocoder | `vae/ltx-2.5-audio-vae-bf16.safetensors` |
| Spatial latent upscaler | `latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` |

- `--weights-path models/ltx25` accepts a pack with those subdirectories, or with the same
  filenames directly in its root.
- The Gemma 4 file contains the tokenizer; no separate tokenizer is needed.

After the cache download, check the paths and run:

```bash
kinomtl --model ltx2 --model-generation 2.5 --dry-run
kinomtl --model ltx2 --model-generation 2.5 \
  --prompt "Clouds drift over a mountain lake" --width 768 --height 448 --frames 121
```

### Dev transformer and duration head

To run the dev transformer with Lightricks' distilled adapter (`--adapter-distilled true`), also
download both:

```bash
hf download Lightricks/LTX-2.5 \
  diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors \
  loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors
```

For an [automatic duration](../generation/basics.md#automatic-duration) (`--auto-duration`), also
download the duration head:

```bash
hf download Lightricks/LTX-2.5 model_patches/ltx-2.5-duration-head-bf16.safetensors
```

## LTX-2.3

Download the distilled checkpoint, the spatial upscaler, and the complete paired Gemma 3
repository:

```bash
hf download Lightricks/LTX-2.3 \
  ltx-2.3-22b-distilled-1.1.safetensors \
  ltx-2.3-spatial-upscaler-x2-1.1.safetensors
hf download Lightricks/gemma-3-12b-it-qat-q4_0-unquantized
```

| Component | Local source |
| --- | --- |
| Transformer and both VAEs | `ltx-2.3-22b-distilled-1.1.safetensors` from `Lightricks/LTX-2.3`; the 1.0 checkpoint is also recognized. |
| Spatial latent upscaler | `ltx-2.3-spatial-upscaler-x2-1.1.safetensors`; 1.0 is also recognized. |
| Gemma 3, default `qat` variant | A snapshot of `Lightricks/gemma-3-12b-it-qat-q4_0-unquantized`, including `config.json`, `tokenizer.json`, and weight shards. |
| Gemma 3, optional `plain` variant | A snapshot of `google/gemma-3-12b-it`; select with `--gemma-variant plain`. |

- `--weights-path` names the monolithic LTX-2.3 checkpoint. The upscaler can sit beside it or in
  the cached model snapshot.
- `--text-encoder-path` names the Gemma 3 directory.

After the cache downloads, select 2.3 explicitly:

```bash
kinomtl --model ltx2 --model-generation 2.3 --dry-run
kinomtl --model ltx2 --model-generation 2.3 \
  --prompt "Clouds drift over a mountain lake" --width 768 --height 448 --frames 121
```

### Plain Gemma 3 and the dev checkpoint

For the optional plain Gemma 3 variant, download its repository and select it in the run:

```bash
hf download google/gemma-3-12b-it
kinomtl --model ltx2 --model-generation 2.3 --gemma-variant plain --dry-run
```

To run the dev checkpoint with Lightricks' distilled adapter (`--adapter-distilled true`), also
download both; the VAEs still come from the distilled checkpoint:

```bash
hf download Lightricks/LTX-2.3 \
  ltx-2.3-22b-dev.safetensors \
  ltx-2.3-22b-distilled-lora-384-1.1.safetensors
```

## Check what a run needs

```bash
kinomtl --model ltx2 --model-generation 2.5 --dry-run
kinomtl --model ltx2 --model-generation 2.3 --dry-run
```

- KinoMTL's dry run resolves the selected paths, lists the files it finds, and reports missing
  components. It takes no prompt or restart and loads no model tensors.
- This is a local-path check; `hf download --dry-run` previews a download from the Hub.
- If KinoMTL reports a missing component after a download, check the generation, cache location,
  and filenames above. Missing-file errors also include a suggested `hf download` command.
