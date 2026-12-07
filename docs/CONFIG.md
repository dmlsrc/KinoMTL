# Configuration

KinoMTL uses the same option names in flags, TOML, and environment variables. Flags use dashes;
TOML keys use underscores. Keys are at the top level: `width = 768`, not a `[generate]` table.

Later sources override earlier sources:

```text
built-in defaults < environment < saved restart configuration < TOML file < flags < --set
```

The saved layer exists only for a restart. Each input layer is checked before composition, so an
invalid environment value still fails even if a flag would replace it. Restarted stages also
[restrict what can change](ltx2/restart/settings.md).

## Start from a template

```bash
kinomtl config init --model ltx2 --output video.toml
kinomtl --config video.toml
```

`config init` writes a new file and refuses to replace one. Without `--output`, it writes
`kino-config.toml` in the current directory. The template sets a model and an example prompt;
edit the prompt before running. The other working options are commented with their defaults,
accepted values, and environment names.

A small configuration looks like this:

```toml
model = "ltx2"
model_generation = "2.5"
prompt = "A quiet coastal sunrise, cinematic light"
width = 768
height = 448
frames = 121
seed = 42
output_dir = "renders"
save_all_sidecars = true
```

TOML 1.1 is supported.

## How layers combine

- **Lists:** a list in a higher layer replaces the earlier list, except LTX's adapters under
  `--adapter-distilled` without an `--adapter`, which edits them
  ([the distilled adapter](ltx2/adapters/distilled.md)).
- **Sidecars:** `save_all_sidecars` applies its defaults in its own layer, so a higher layer can
  turn an individual sidecar off.
- **Same-layer conflicts** are refused.

Related options clear conflicting lower-layer choices:

| A higher layer gives | It clears |
| --- | --- |
| A duration | A frame count |
| An inline prompt | A prompt file |
| A new output directory, prefix or suffix | An exact output path |
| LTX's automatic duration turned off | A lower layer's automatic frame count, back at the default |
| LTX's chunking turned off | A lower layer's chunk layout; a layout in the same layer still chunks the run |
| A new LTX stage adapter | Its inherited file choice, strength and timing, for the new adapter's defaults or the values supplied with it |

Restating `--refiner distilled` over a distilled refine with `refiner_adapter = "sol25"` keeps that
adapter and its compatible timing. See
[draft and refine settings](ltx2/adapters/draft-and-refine.md#settings-from-several-layers).

### Output naming

KinoMTL checks output naming for conflicts in the highest layer that selects a name:

- An exact `output` alongside `output_dir`, `output_prefix`, or `output_suffix` in that layer is
  refused.
- To reuse an older saved configuration that contains both naming styles, give a new `--output`,
  `--output-dir`, `--output-prefix`, or `--output-suffix` on the command line.

## Inspect or save the configuration

```bash
kinomtl --config video.toml --seed 7 --print-config
kinomtl --config video.toml --save-config selected.toml
kinomtl --config video.toml --save-config selected-minimal.toml --only-non-defaults
```

These commands compose the settings and exit without generation.

- `--save-config` requires a new file.
- Built-in defaults are printed as comments unless `--only-non-defaults` is set.
- Inactive settings, such as a tile size under automatic tiling, are omitted so the file can be
  read back.
- An exact output path is saved on its own. Generated names retain their directory, prefix, and
  suffix settings.
- LTX's `--print-config` ends with comments that show each stage's resolved schedule and its
  source. For each denoised stage it shows the selected adapter files, strengths applied at each
  step, and any authored sigma windows. A missing known adapter is marked with its download
  command.

`--save-effective-config` is different: it writes a sidecar during generation with the values the
run used.

- A generated name keeps its directory, prefix, and suffix in the sidecar. When the prefix uses
  the built-in default, KinoMTL derives it again from the run's settings.
- An exact output keeps the reserved path. Give a new exact path or generated naming options when
  reusing an exact-path sidecar.

A generated option can contain `{ "$clear" = true }` to keep a lower-layer value from returning
when you reload the file. Saving that file again keeps the marker even in a shell without the
lower-layer value. A cleared option uses its built-in default or stays unset. Replace the marker
with an ordinary value to set the option explicitly.

## Override one value

`--set NAME=VALUE` takes a TOML value and applies after ordinary flags. Repeat it to make several
changes; indexed edits apply in order:

```bash
kinomtl --config video.toml --set seed=7
kinomtl --config video.toml --set 'images=[{path="start.png"}]'
kinomtl --config video.toml --image start.png --set 'images[0].strength=0.5'
kinomtl --config video.toml --set 'images=[]'
```

An indexed edit needs the referenced image record to exist. `images[0]=VALUE` replaces that
record; `images[0].MEMBER=VALUE` changes one member. See [image conditioning](ltx2/images.md)
for the record's fields.

## Adapter records

In LTX, each `adapters` record corresponds to one `--adapter` and the modifiers that
follow it. Use top-level timing keys for an adapter selected through a stage option. See
[draft and refine examples](ltx2/generation/draft-and-refine.md).

```toml
draft_steps = 4
adapters = [
  { path = "adapters/refine.safetensors", stage2_strength = 0.0, stage1_sigma_window = "0.909375:0" },
  { path = "adapters/style.safetensors", stage1_steps = [0, 0, 1, 1], stage2_steps = [1, 0.5, 0] },
]
```

| Member | Flag | Value |
| --- | --- | --- |
| `path`, `name` | `--adapter` | A file, or a [known adapter's](ltx2/adapters/known-adapters.md) keyword |
| `strength`, `stage1_strength`, `stage2_strength` | `--adapter-strength`, `--adapter-stage1-strength`, `--adapter-stage2-strength` | A number |
| `exclude`, `include` | `--adapter-exclude`, `--adapter-include` | An array of target terms |
| `sigma_window`, `stage1_sigma_window`, `stage2_sigma_window` | `--adapter-sigma-window`, `--adapter-stage1-sigma-window`, `--adapter-stage2-sigma-window` | Bands of noise levels, such as `"0.909375:0"`, written back high to low |
| `stage1_steps`, `stage2_steps` | `--adapter-stage1-steps`, `--adapter-stage2-steps` | An array of strengths, one a step of the stage, such as `[0, 0, 1, 1]` |
| `distilled` | `--adapter-distilled` | `true` for Lightricks' distilled adapter |

`--set 'adapters[1].stage1_steps=[0, 0.5, 1, 1]'` changes the stage-1 list on the second record.

## Environment variables

| Option | Environment variable |
| --- | --- |
| `output_dir` | `KINOMTL_OUTPUT_DIR` |
| `verbose` | `KINOMTL_VERBOSE` |
| `width` | `KINOMTL_LTX2_WIDTH` |
| `model_generation` | `KINOMTL_LTX2_MODEL_GENERATION` |
| `hf_home` | `HF_HOME` |

Shared options use `KINOMTL_NAME`, and LTX2's own options use `KINOMTL_LTX2_NAME`. `model` has
no environment variable. `config inspect` gives each exact name.

An empty variable counts as unset. Boolean variables take `true`, `false`, `1`, or `0`; other
values follow the corresponding flag's syntax. Image records take a TOML array of tables:

```bash
KINOMTL_LTX2_IMAGES='[{path="start.png", strength=0.8}]' kinomtl --config video.toml
```

## Unknown names and unsupported settings

Unknown keys and `KINOMTL_` variables fail by default. `--unknown-keys warn` skips unknown file
keys and environment variables with a warning. Unknown flags, `--set` targets, record members,
and saved restart options still fail. A variable with another model's prefix is left alone.

The inspection catalog distinguishes three kinds of setting:

| `takes` | Meaning |
| --- | --- |
| `runs` | Implemented; its value changes the run. |
| `one value` | Only the stated value is supported when that setting applies. Other values are refused. |
| `planned` | Validated and accepted, but currently has no effect. |

The last two categories are listed separately in the catalogs. They do not enable any unfinished
feature.

## Look up an option

```bash
kinomtl config inspect --model ltx2
kinomtl config inspect --model ltx2 --option rank26
```

The JSON lists flags, environment names, types, limits, defaults, and current support. Model help
shows the working options; inspection includes every accepted setting. The [LTX2 argument
catalog](ltx2/arguments.md) covers model-specific options.

## Command controls

These control configuration and inspection rather than becoming saved model settings.

| Argument | Value | Purpose |
| --- | --- | --- |
| `--config` | TOML file | Read settings below command-line flags. |
| `--set` | `NAME=VALUE` | Set a TOML value above flags; repeatable. |
| `--print-config` | Switch | Print the composed TOML and stop. |
| `--save-config` | New path | Save the composed TOML and stop. |
| `--only-non-defaults` | Switch | Omit default comments when printing or saving. |
| `--help`, `-h` | Switch | Show root help or the explicitly selected model's help. |
| `--version` | Switch | Show the program version. |
| `config inspect --option` | Option name | Inspect one option; omit to inspect them all. |
| `config inspect --model` | `ltx2` | Select the model to inspect; defaults to `ltx2`. |
| `config init --model` | `ltx2` | Select the model for a starter file; defaults to `ltx2`. |
| `config init --output` | New path | Write the starter here; defaults to `kino-config.toml`. |

## Shared arguments

The tables below cover settings shared by model commands. A boolean lists both spellings;
`unset` is distinct from `false`. Optional sidecar switches follow `--save-all-sidecars` when
unset, and otherwise default off.

| Argument | Default | Value | What it does |
| --- | --- | --- | --- |
| `--model` | `"ltx2"` | Text | Model family; currently only LTX2. |
| `--output` | Unset | New `.mp4` path, `.m4a` for text to audio | The MP4, or a text-to-audio run's M4A, a new file, never renamed. |
| `--output-dir` | `"outputs"` | Path | A generated name's directory (default outputs). |
| `--output-prefix` | Unset | Text | Prefix for a generated output name; otherwise derived from the run. |
| `--output-suffix` | Unset | Text | _S after the prefix, before the time. |
| `--save-run-log`, `--no-save-run-log` | Unset | On / off | STEM_run.json: the run's log, its configuration, phases, memory and outputs, rewritten as aborted when a signal ends the run. |
| `--save-console-log`, `--no-save-console-log` | Unset | On / off | STEM_console.log: the command, the lines shown on stderr and the report's DEBUG lines. |
| `--save-effective-config`, `--no-save-effective-config` | Unset | On / off | STEM_config.toml: the run's effective configuration. |
| `--check-adapter-weights`, `--no-check-adapter-weights` | `true` | On / off | Check active fused adapter weights for finite values. |
| `--hf-home` | `"~/.cache/huggingface"` | Path | The Hugging Face home (default HF_HOME, else ~/.cache/huggingface). |
| `--verbose`, `--no-verbose` | `false` | On / off | Also show the DEBUG lines, the report among them. |
| `--quiet`, `--no-quiet` | `false` | On / off | Show nothing on stderr (wins over --verbose). |
| `--unknown-keys` | `"error"` | `error`, `warn` | Refuse unknown file keys and environment names, or skip them with a warning. |
| `--dry-run`, `--no-dry-run` | `false` | On / off | List the model files a run would take, a missing one marked, and stop; as a resource-only run, it takes no prompt. |
| `--restart` | Unset | Path | Read a saved run log and its stations; see [restart](ltx2/restart/README.md). |

### Restricted shared options

| Argument | Default | Supported value | Reason |
| --- | --- | --- | --- |
| `--json`, `--no-json` | `false` | `false` | Generation has no JSON stdout mode. |

### Inactive shared options

These are accepted and validated but currently have no effect.

| Argument | Default | Parsed value |
| --- | --- | --- |
| `--profile-signposts`, `--no-profile-signposts` | `false` | On / off |
| `--profile-signpost-log` | Unset | Path |
