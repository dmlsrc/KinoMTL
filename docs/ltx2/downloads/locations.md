# Where model files are found

[LTX2 overview](../README.md) | [Model files](README.md) | [Arguments](../arguments.md#model-files)

How KinoMTL finds model files in the Hugging Face cache, in your own folders, or at paths you name.

## Cache lookup

- `--hf-home` selects the Hugging Face home directory; the default is `HF_HOME`, then
  `~/.cache/huggingface`.
- Repository snapshots are found under its `hub/` directory, using each repository's `refs/main`.
- KinoMTL makes no network request during lookup.
- Set `HF_HOME` before both downloading and running if you want a shared cache elsewhere. KinoMTL
  expects its `hub/` subdirectory. Separate `HF_HUB_CACHE`, `XDG_CACHE_HOME`, or
  `hf download --cache-dir` overrides are not read by KinoMTL; for those layouts, pass the
  downloaded paths explicitly.

### Revisions

Cache downloads use the repository's `main` revision.

- If a later download moves `refs/main` to a newer snapshot, repeat the commands for all the files
  you need.
- For a pinned revision, use `hf download --revision COMMIT` with `--local-dir`, then name that
  folder or its files explicitly.

## Explicit paths

| Argument | Overrides |
| --- | --- |
| `--transformer-path` | Transformer checkpoint or file, or a Diffusers transformer folder. |
| `--text-encoder-path` | Gemma 4 file or Gemma 3 directory. |
| `--video-vae-path` | Video VAE: the convolutional one, or with `--video-vae diffusion` LTX-2.5's diffusion VAE. |
| `--audio-vae-path` | Audio VAE and vocoder. |
| `--spatial-upscaler-path` | Spatial x2 upscaler. |
| `--duration-head-path` | LTX-2.5's duration head. |

- An explicitly named component is the component used.
- Unspecified files come from the selected pack or checkpoint, then the cache. An LTX-2.5
  transformer's own pack is preferred for its companion files.
- Use `--model-generation` to select a generation explicitly; otherwise the named transformer
  determines it, with 2.5 as the fallback.

## Download into your own folders

Use `--local-dir` with `hf download` to choose a destination. Paths here are relative to the
directory where you run the commands; choose your own destination if preferred. Replace
`--dry-run` with `--prompt "Your prompt"` to generate.

For LTX-2.5, preserve the pack's subdirectories and pass the pack folder to KinoMTL:

```bash
hf download Lightricks/LTX-2.5 --local-dir models/ltx25 \
  diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors \
  text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors \
  vae/ltx-2.5-video-vae-conv-bf16.safetensors \
  vae/ltx-2.5-audio-vae-bf16.safetensors \
  latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors

kinomtl --model ltx2 --model-generation 2.5 --weights-path models/ltx25 --dry-run
```

For LTX-2.3, keep the checkpoint and upscaler together and give the text encoder its own folder:

```bash
hf download Lightricks/LTX-2.3 --local-dir models/ltx23 \
  ltx-2.3-22b-distilled-1.1.safetensors \
  ltx-2.3-spatial-upscaler-x2-1.1.safetensors
hf download Lightricks/gemma-3-12b-it-qat-q4_0-unquantized --local-dir models/gemma3

kinomtl --model ltx2 --model-generation 2.3 \
  --weights-path models/ltx23/ltx-2.3-22b-distilled-1.1.safetensors \
  --text-encoder-path models/gemma3 --dry-run
```

For a browser download, open a repository's **Files** tab and download the files listed in
[model files](README.md). Keep their original filenames. Gemma 3 needs the complete folder,
including `config.json`, tokenizer files, the weights index, and every safetensors shard.

## Diffusers transformer folders

`--transformer-path` also takes a Diffusers transformer folder of LTX-2.3 or LTX-2.5: the
`transformer/` folder of a Hugging Face release in Diffusers' layout, a stock export or a
fine-tune.

- It holds `diffusion_pytorch_model.safetensors.index.json` and the shards it names, or the single
  `diffusion_pytorch_model.safetensors`. A directory that holds neither is refused.
- The run reads it in place, under the tensors' native names, without a converted copy, and finds
  its generation from its tensors.

### Text connectors

Such a folder holds only the transformer. The run's other files come as for a named transformer
file, and its prompts' text connectors (with LTX-2.3's feature projection) from the generation's
stock file:

| Generation | Connectors from |
| --- | --- |
| LTX-2.3 | The checkpoint `--weights-path` names; else the distilled checkpoint in LTX-2.3's cached snapshot, 1.1 before 1.0; then the dev checkpoint `ltx-2.3-22b-dev.safetensors` |
| LTX-2.5 | Its distilled transformer file, then the dev one, beside `--weights-path` and the folder, then in LTX-2.5's cached snapshot |

- A transformer file that holds no connectors takes them the same way.
- The plan names that file under `connectors`. A run that encodes a prompt without one is refused,
  naming what to download.
- A Diffusers pipeline keeps its own text connectors in a `connectors/` folder beside
  `transformer/`. KinoMTL does not read that layout: the run warns that it is not read, and names
  the file whose connectors it uses instead.
