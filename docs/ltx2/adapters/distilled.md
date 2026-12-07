# The distilled adapter

[LTX2 overview](../README.md) | [Adapters](README.md) | [Arguments](../arguments.md#adapters)

`--adapter-distilled true` runs the generation's dev transformer with Lightricks' distilled
adapter, which adds back the distillation the distilled schedules need. KinoMTL finds the adapter
with the dev transformer once they are [downloaded](../downloads/README.md):

```bash
kinomtl --model ltx2 --model-generation 2.5 \
  --prompt "Clouds drift over a mountain lake" \
  --width 768 --height 448 --frames 121 --seed 42 \
  --adapter-distilled true --adapter "adapters/style.safetensors:0.6"
```

| Generation | Adapter | Dev transformer | Strength |
| --- | --- | --- | --- |
| LTX-2.3 | `ltx-2.3-22b-distilled-lora-384-1.1.safetensors` | `ltx-2.3-22b-dev.safetensors` | 0.5 |
| LTX-2.5 | `loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors` | `diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors` | 1 |

## The entry

- With no `--adapter` before it, `--adapter-distilled true` starts an entry of its own, without a
  path, and KinoMTL finds the adapter.
- After an `--adapter PATH`, it makes that file the distilled adapter instead. So give it before
  the other adapters, to keep a style adapter separate, as below.
- In a configuration file the entry is `adapters = [{distilled = true}]`. Modifiers after it set
  its members.
- Only one entry can be distilled, and no other entry may name its file.

```text
--adapter-distilled true --adapter style.safetensors:0.6
```

## Strength

- The strength in the table holds in each stage the entry sets no strength for. LTX-2.3's file
  holds twice the distillation, so Lightricks runs it at 0.5; LTX-2.5's holds the distillation
  itself.
- A stage strength replaces it in that stage, and a common strength in both.

## Files

- Each file is found beside `--weights-path`, the adapter then beside a named
  `--transformer-path`, at its place in the repository or by its own name, and then in the
  generation's cached main snapshot.
- `--transformer-path` replaces the dev transformer. Naming the generation's distilled transformer
  is refused, since the adapter would distill it again.
- The generation is chosen as for any run, so name `--model-generation 2.3` for LTX-2.3 when no
  LTX-2.3 file is named.

## With a configuration file

A command line's adapters replace a configuration file's, as any list does, unless it gives no
`--adapter`. Then `--adapter-distilled` edits the file's adapters and keeps the others:

- `--adapter-distilled true` adds the distilled entry first. When the file has one, it sets the
  modifiers that follow it over that entry's members, in its place.
- `--adapter-distilled false`, or `--no-adapter-distilled`, drops the file's distilled entry. The
  run then takes the generation's distilled transformer, unless `--transformer-path` names
  another.
- Dropping and keeping the distilled adapter in one command line is refused.

```text
kinomtl --config video.toml --no-adapter-distilled
```

## Records and restarts

- The run log's `distilled_adapter` records the entry, its file and its strengths.
- A restart finds the adapter again. At a stage-2 restart, a file other than the saved run's is a
  warning.
