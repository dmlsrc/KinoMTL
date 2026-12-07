# Known adapters

[LTX2 overview](../README.md) | [Adapters](README.md) | [Arguments](../arguments.md#adapters)

KinoMTL knows some adapters by a keyword, which `--adapter` takes in place of a path. It finds the
file as it finds the model files, so no path needs typing.

| Keyword | What it is | Repository and file | Made for | Notes |
| --- | --- | --- | --- | --- |
| `sol25` | The video side of NVIDIA's SoL refiner for LTX-2.5, as an adapter | [dmlsrc/LTX-2.5-Distilled-SoL-Refiner-LoRA](https://huggingface.co/dmlsrc/LTX-2.5-Distilled-SoL-Refiner-LoRA): `sol-h3-ltx25-distilled-4gb-video-only-fp16.safetensors`, and the 2gb and 1gb files | LTX-2.5 distilled | Uses the largest file found. `sol25-4gb`, `sol25-2gb`, and `sol25-1gb` name specific sizes. [`--draft sol25-adapter` and `--refiner sol25-adapter`](draft-and-refine.md) also load it. |
| `lv-2step` | lvladikov's two-step stage-1 adapter | [lvladikov/LTX-2.5-Stage1-Distill-2step-LoRA](https://huggingface.co/lvladikov/LTX-2.5-Stage1-Distill-2step-LoRA): `ltx25_stage1_distill_2step_rank_64_lora.safetensors`, else its `_comfyui` copy | LTX-2.5 distilled | Defaults to its video side in stage 1. A bare `--draft-steps 2` or `--draft lv-2step` also loads it. |
| `lv-1step` | lvladikov's one-step stage-2 adapter | The same repository: `ltx25_stage2_distill_1step_rank_128_lora.safetensors`, else its `_comfyui` copy | LTX-2.5 distilled | Defaults to its video side in stage 2. A bare `--refiner-steps 1` or `--refiner lv-1step` also loads it. |
| `evoworld` | EvoWorld's adapter | [Tommy-Bie/EvoWorld](https://huggingface.co/Tommy-Bie/EvoWorld): `weights/evoworld_lora.safetensors` | LTX-2.5 dev with the distilled adapter | Its authors run it with `--adapter-distilled true` |
| `omninft` | OmniNFT's LTX-2.3 adapter | [zghhui/OmniNFT](https://huggingface.co/zghhui/OmniNFT): `LTX-2.3-RL-Lora/adapter_model.safetensors` | LTX-2.3 dev | A PEFT export: its `adapter_config.json` gives it scale 2 at strength 1 |

- A token is a keyword when it is a known one and holds no `/` and no `.`. Any other is a path, so
  `./omninft` loads a file called `omninft` in the current folder.
- A keyword takes strengths the same way a path does.

## Examples

### Use EvoWorld at strength 0.8

```bash
kinomtl --model ltx2 --adapter-distilled true --adapter evoworld:0.8 \
  --prompt "A knight walks through a ruined courtyard"
```

### Use OmniNFT on LTX-2.3

```bash
kinomtl --model ltx2 --model-generation 2.3 --adapter-distilled true --adapter omninft \
  --prompt "Clouds drift over a mountain lake"
```

### Name a known adapter in TOML

An entry names a known adapter with `name`, in place of `path`. The two are not given together, and
such an entry is not the distilled adapter:

```toml
adapters = [{ distilled = true }, { name = "evoworld", strength = 0.8 }]
```

## Where KinoMTL looks

1. Beside `--weights-path` and a named `--transformer-path`: at its path in the repository or by
   its own name, directly or in a `loras` folder there, a ComfyUI copy after the file.
2. Then in the repository's cached main snapshot.

- A PEFT export, which every exporter names `adapter_model.safetensors`, is looked for at its path
  in the repository alone, so that its `adapter_config.json` sits beside it.
- A file in the cache is read through the snapshot's link, not its blob, for the same reason: from
  its blob alone OmniNFT's would run at half its scale.
- A file that is not found is refused with its `hf download` command, a PEFT export's with its
  `adapter_config.json`; [downloads](../downloads/optional.md#known-adapters) lists them.
- A restart finds a keyword's file again.

## The adapter's own settings

An entry that names a known adapter takes the adapter's own target terms and stage strengths for
the members it does not give:

| Keyword | Its own settings |
| --- | --- |
| `lv-2step` | Excludes `audio` and `video_to_audio_attn`; runs at 0 in stage 2 |
| `lv-1step` | Excludes the same; runs at 0 in stage 1 |

A member the entry gives replaces its own: `--adapter lv-2step --adapter-exclude audio_ff` runs its
sound side but its audio feed-forward, and `{ name = "lv-2step", exclude = [] }` in a configuration
file runs it whole.

## Off-recipe warnings

Used off what it was made for, a known adapter loads with a warning, once however many entries name
it: on a run of another generation, or on a transformer that is not the one it was made for, as far
as the transformer's file says.

| Keyword | Warns on |
| --- | --- |
| `sol25`, `lv-2step`, `lv-1step` | The dev transformer without the distilled adapter |
| `evoworld` | The distilled transformer, and dev without the distilled adapter |
| `omninft` | LTX-2.3's distilled transformer |

A Diffusers transformer folder, or a transformer file under another name, is not checked.

## Records

- The plan, `--dry-run` and `--print-config` show each keyword with the file it found, and the run
  log's `adapter_sources` records it.
- The list is a data file in KinoMTL's source, `config/ltx2/adapters.json`, so a new adapter is an
  entry there.
