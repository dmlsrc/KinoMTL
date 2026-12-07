# Adapters

[LTX2 overview](../README.md) | [Arguments](../arguments.md#adapters)

KinoMTL applies ordinary two-dimensional LoRA adapters to compatible transformer weights. An
adapter is a file, or a [known adapter](known-adapters.md) named by its keyword, which KinoMTL can
find in the Hugging Face cache.

| Page | Read it to |
| --- | --- |
| This page | Add an adapter to a run, and write its entry and strengths. |
| [Known adapters](known-adapters.md) | Name SoL, lvladikov's, EvoWorld's or OmniNFT's adapter by keyword. |
| [Selecting targets](targets.md) | Apply only some of an adapter's weights, by category and block. |
| [Strength by noise level or step](timing.md) | Time an entry with a sigma window or a list of strengths. |
| [The distilled adapter](distilled.md) | Run a dev transformer with Lightricks' distilled adapter. |
| [Draft and refine adapters](draft-and-refine.md) | Choose each stage's adapter, its timing and its steps. |
| [lvladikov's and the SoL adapters](lv-and-sol.md) | Use the short-step and SoL refiner adapters, alone or combined. |
| [Files, placement and records](files-and-records.md) | See what an adapter file may hold, where its targets land, and what restarts check. |
| [Layer tapes](layer-tapes.md) | Record what the video projections read, for fitting an adapter offline. |

The flags are listed in [arguments](../arguments.md#adapters). To use an in-context LoRA
(IC-LoRA) that takes an SDR clip, select its file with `--adapter` and supply the
[reference video](../generation/reference-video.md).

## Use an adapter

Use an ordinary two-dimensional LoRA in safetensors format for the selected model generation.
Replace `adapters/style.safetensors` with your local file:

```bash
kinomtl --model ltx2 --model-generation 2.5 \
  --prompt "Clouds drift over a mountain lake" \
  --width 768 --height 448 --frames 121 --seed 42 \
  --adapter "adapters/style.safetensors:0.6:0.9" --adapter-exclude audio \
  --output-dir renders --save-run-log
```

| Goal | Setting |
| --- | --- |
| Set different strengths in the draft and refine | Append `:0.6:0.9` to the path for absolute strengths of 0.6 in stage 1 and 0.9 in stage 2. |
| Set the same strength in both stages | Append `:0.6` to the path. |
| Skip audio targets | Add `--adapter-exclude audio` after the adapter entry. |
| Disable the adapter in a stage | Set its strength for that stage to `0`. |
| Add another contribution | Repeat `--adapter`. Entries apply in order. To split a file's targets across entries, give each entry its own target terms. |

- Check the run log for selected and skipped targets and placement warnings. Incompatible targets
  are skipped, and generation can finish with a warning when an adapter has no effective targets.
- For a PEFT export, keep its `adapter_config.json` beside `adapter_model.safetensors` so KinoMTL
  can read the declared scale.
- To run the dev transformer instead of the distilled one, add
  [the distilled adapter](distilled.md).
- To choose what runs in the draft and the refine, use a stage recipe, a known keyword or an
  explicit entry; see [draft and refine adapters](draft-and-refine.md).

## Scale

| File | Scale |
| --- | --- |
| A community file | The requested strength directly, ignoring saved alpha and scalar tensors |
| A PEFT export | Its declared scale from `adapter_config.json` beside `adapter_model.safetensors`, or embedded `lora_adapter_metadata`: alpha/rank, or alpha/sqrt(rank) for rank-stabilized LoRA |

- A missing PEFT configuration produces a warning and uses direct strength.
- Conflicting configurations and unsupported adapter operations are errors.

## Entries and strengths

| Form | Strengths |
| --- | --- |
| `--adapter PATH.safetensors:S` | A common strength `S` for both stages |
| `--adapter PATH.safetensors:S1:S2` | Absolute strengths for stage 1 and stage 2 |
| `--adapter evoworld:0.5` | The same suffixes after a [known adapter's](known-adapters.md) keyword |

- A stage value replaces the common strength; an omitted stage value uses it. The common strength
  defaults to 1.
- Zero disables that entry for the selected stage, and negative strengths are allowed. A
  zero-strength entry does not open its file in that stage.

### How suffixes read

- Suffixes use KinoMTL's native decimal-number grammar, with optional minus and exponent. A
  leading plus or underscore is not a number.
- A nonnumeric suffix, such as `style.safetensors:latest`, stays part of the literal filename.
- Numeric overflow, NaN and infinity are invalid strengths.
- The reader does not inspect the filesystem to decide how to read a path.

### Records

- The strength, stage-strength, target, sigma-window and step modifiers apply to the most recently
  supplied `--adapter`, including across unrelated options in between.
- Every new `--adapter` starts a separate record, even for a repeated path. Repeating a path adds
  another independent contribution, in the written order.
- A member may be assigned once per record, including assignments made by shorthand.

For example, the reader interprets these fragments as two records:

```text
--adapter style.safetensors:0.3:0.8 --adapter-exclude audio
--adapter detail.safetensors:0.5 --adapter-stage2-strength 0.9
```

The first record uses 0.3 in stage 1 and 0.8 in stage 2, excluding audio targets. The second uses
0.5 in stage 1 and 0.9 in stage 2.
