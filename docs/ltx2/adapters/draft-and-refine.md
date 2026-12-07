# Draft and refine adapters

[LTX2 overview](../README.md) | [Adapters](README.md) | [Arguments](../arguments.md#adapters)

A run makes its video in two stages. Stage 1, the draft, denoises a half-size video from pure noise.
The spatial upscaler doubles it, and stage 2, the refine, noises the upscaled draft back to a lower
level and denoises it again at the output size. Each stage selects its adapters independently.

- [Select adapters for each stage](#select-adapters-for-each-stage)
- [Choose adapter timing](#choose-adapter-timing)
- [Noise levels](#noise-levels)
- [Steps](#steps)
- [Refusals](#refusals)
- [Settings from several layers](#settings-from-several-layers)
- [Restarts](#restarts)
- [What a run shows](#what-a-run-shows)

For lvladikov's adapters, the SoL adapter and combined recipes, see
[lvladikov's and the SoL adapters](lv-and-sol.md). For matched CLI and TOML examples, see
[draft and refine](../generation/draft-and-refine.md).

## Select adapters for each stage

- A bare `--draft-steps 2` on the distilled draft selects `lv-2step`.
- A bare `--refiner-steps 1` on the distilled refine selects `lv-1step`.
- Each shortcut applies only when its stage has no explicit adapter choice.
- A custom sigma schedule sets the steps. The schedule's length alone never selects an adapter.

| With `--draft-steps 2 --refiner-steps 1` | Draft adapter | Refine adapter |
| --- | --- | --- |
| No other adapter options | `lv-2step` | `lv-1step` |
| `--draft sol25-adapter` | SoL | `lv-1step` |
| `--refiner sol25-adapter` | `lv-2step` | SoL |
| `--draft sol25-adapter --refiner sol25-adapter` | SoL | SoL |
| `--draft-adapter sol25 --refiner-adapter sol25` | SoL | SoL |
| `--adapter sol25:1:0` | SoL | `lv-1step` |
| `--adapter sol25:0:1` | `lv-2step` | SoL |
| `--adapter sol25:1:1` | SoL | SoL |

### Explicit records and the shortcuts

- For explicit records, the stage strength before timing determines which stages the entry
  targets.
- A zero stage strength leaves that stage eligible for the LV shortcut.
- A nonzero stage strength with an all-zero timing list selects the entry for the stage and turns
  it off for every step.
- A stage adapter chosen by recipe or keyword also keeps its selection when its strength is zero.
- The model's distilled entry is part of the base recipe and leaves the LV shortcuts available.

### Stack adapters

To stack adapters, name each one. For example, `--draft sol25-adapter --adapter lv-2step:1:0`
selects SoL and LV for the draft.

- Use a stage control to time the SoL entry, and use `--adapter-stage1-steps` or
  `--adapter-stage1-sigma-window` after `--adapter lv-2step:1:0` to time the LV entry.
- When a stage-selected adapter and an explicit record use the same file, assign their
  contributions to separate steps.

## Choose adapter timing

| How you choose the adapter | Where you set its strength or timing |
| --- | --- |
| Named recipe, direct keyword, or bare LV shortcut | Use `--draft-strength`, `--draft-adapter-step-strengths`, or `--draft-adapter-sigma-window` for the draft. Use the corresponding `--refiner-*` controls for the refine. |
| Explicit `--adapter` or TOML `adapters` entry | Use that entry's own [strength](README.md#entries-and-strengths), [step list](timing.md#strength-by-step), or [sigma window](timing.md#strength-by-noise-level). |
| An additional adapter on a full-model SoL refiner | Put its stage-2 settings in an explicit entry compatible with the full transformer. |

- A step list has one finite number per executed step. The last sigma in the schedule is the
  endpoint.
- Windows use the starting sigma of each step, and a band's `@S` or a list value sets an absolute
  strength.
- Strength zero for the stage disables the adapter for every step.
- In one configuration layer, choose one draft timing form from `--draft-noise`, a step list, or a
  sigma window. For the refine adapter, choose a list or a window.
- `--refiner-noise` sets the starting sigma of a one-step refine and can be combined with adapter
  timing.

See [matched CLI and TOML examples](../generation/draft-and-refine.md#match-step-lists-and-sigma-windows).

## Noise levels

A level names a noise level a step starts from, one ladder for both stages:

| Name | Level |
| --- | --- |
| `high` | 0.909375, the distilled stage 2's first level |
| `upper` | 0.825 |
| `mid` | 0.725 |
| `low` | 0.5 |

A number greater than 0 and at most 1 is a level too, such as `0.8`; 1 is pure noise.

## Steps

### Draft steps

| `--draft-steps` | Schedule | Distilled recipe with no explicit adapter choice | Sampler at auto |
| --- | --- | --- | --- |
| 8 | The distilled one: 1, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0 | None | The generation's |
| 4 | 1, 0.975, 0.909375, 0.725, 0 | None | The generation's |
| 2 | 1, 0.909375, 0 | `lv-2step` at 1, its picture side | Ancestral |

- `--stage1-sigmas` replaces the denoising schedule.
- A draft that uses `lv-2step` is sampled ancestral at auto, as its adapter was distilled. Use
  `--stage1-sampler` to choose a sampler explicitly.
- Text to audio loads no video adapter and keeps the generation's sampler.

### Refine steps

| `--refiner-steps` | `distilled` | `sol25-adapter` | `lv-1step`, `sol23`, `sol25` |
| --- | --- | --- | --- |
| `auto` | 3 | 1 | 1 |
| 3 | `0.909375,0.725,0.421875,0` | The same schedule, with SoL | Refused |
| 1 | From `--refiner-noise`, with `lv-1step` when no adapter is assigned | From `--refiner-noise`, with SoL | From `--refiner-noise` |

- A one-step refine uses deterministic sampling and frozen draft audio at auto.
- When `--refiner-noise` is auto, the starting sigma is `high` for one-step refinements on the
  run's transformer, and `mid` for the full `sol23` and `sol25` transformers.
- Use `--stage2-sigmas` to supply your own schedule. Set either an explicit `--refiner-noise` or an
  explicit sigma schedule for a one-step recipe.
- For the three-step recipe, use `--stage2-sigmas` to change the starting noise.

## Refusals

| Setting | Requirement |
| --- | --- |
| A stage adapter's file, strength, or timing | A named recipe, a direct keyword, or the bare step-count shortcut selects a stage adapter. If the only adapter is an explicit entry, use its own fields. |
| Stage timing | Choose one form per configuration layer. `--draft-noise` counts as a draft timing form. |
| A step list or sigma window for an enabled entry | The list contains one strength per executed step, or the window covers at least one step's starting sigma. |
| `--draft-noise` | It brings the draft adapter into a step. |
| `--refiner-steps 3` | The refiner is `distilled` or `sol25-adapter`. |
| `--refiner-noise` with a one-step recipe | Set either the starting noise or `--stage2-sigmas`. |
| `--refiner` other than `distilled` or `lv-1step` | The run has two stages. Full-model `sol23` and `sol25` require SDR and generated keyframes disabled. |
| A stage-selected adapter and a second entry using its file | Their nonzero strengths apply on separate steps or stages. |
| Two explicit records using the same file and target filters | Their nonzero strengths apply on separate steps or stages. |

- `--draft sol25-adapter --adapter sol25:1:0` overlaps by default.
- The explicit records in `--adapter sol25:0:1 --adapter sol25-4gb:0:1` also overlap when both
  keywords resolve to the 4 GB file.
- Use one entry, or give each entry separate steps. Two explicit records can share a file with
  different target filters.

### HDR conversions and text to audio

- An HDR conversion takes `--refiner sol25-adapter` and the draft's adapters with a warning, since
  none was tested with one. LTX-2.5's conversion runs one stage, so it has no refine for
  `sol25-adapter`.
- It takes `--refiner lv-1step` as `--refiner-steps 1`: with the same warning on LTX-2.3's
  two-stage conversion, and unused by LTX-2.5's one stage.
- Text to audio accepts `--draft-steps` for its schedule. It refuses a named or directly selected
  draft video adapter and `--refiner-steps 1`.

## Settings from several layers

- File choices, strengths and timing belong to the stage adapter they were set for. Replacing that
  adapter drops its inherited settings.
- Repeating the same selection keeps compatible settings.
- An explicit timing form in a higher layer replaces the previous form for that adapter.
- The refine's starting noise belongs to its schedule. Changing from a full SoL refiner to a
  distilled or adapter-backed recipe uses the new recipe's noise default, unless you set a level.

For example, a preset with a two-step LV draft and a draft list can be overridden with
`--draft sol25-adapter`. The draft still takes two steps, and uses the SoL recipe's cutoff until you
supply a new timing setting. Changing the bare draft count to four drops the LV adapter and its
inherited list. A new list at four steps requires an adapter selected for the stage.

These rules apply to [configuration layers](../../CONFIG.md), including a saved run used as the
basis of a restart.

## Restarts

- Restarts lock the adapter selection and timing of completed stages. A stage-2 restart locks the
  draft, and a decode restart locks both stages.
- Cutoff aliases such as `--draft-noise high` and `--draft-noise 0.909375` match. A step list and
  a window are distinct settings, even when they produce the same strengths.
- A stage-2 restart can change the refine adapter, timing and denoising schedule. It uses the saved
  draft latents and resolves new refine adapter files as needed. See
  [restart settings](../restart/settings.md) for AdaIN behavior.
- A restart looks for no file that no stage it denoises takes, so a decode restart needs none of
  them.
- When a keyword finds another file than the saved run took, such as the 4 GB `sol25` file
  downloaded after a draft that took the 2 GB one, a stage-2 restart warns.

### Save drafts with two steps

```bash
kinomtl --prompt-file prompts/scene.txt --draft-steps 2 --stop-after stage-1 --seeds 1,2,3 \
  --output-dir drafts
```

### Refine the selected draft with SoL

```bash
kinomtl --restart drafts/ltx25_1024x576x121_s2_20261123_120000_run.json \
  --restart-from stage-2 --refiner sol25-adapter --refiner-noise upper \
  --refiner-adapter-step-strengths 0.8
```

## What a run shows

- The plan and `--print-config` show each stage's schedule and where it came from. They identify
  each adapter's selected file, keyword and source, such as `draft_steps 2` or `adapters[0]`.
- For timed entries, they show the configured timing and the strengths evaluated over the
  schedule. Check these before generating to see which steps the adapter covers.
- The run log's `adapter_sources` records the entries, file revisions, target terms and timing.
  Stage adapter receipts record applied per-step strengths.
- The stage options add the draft's adapter, followed by the refine's, after the distilled entry if
  present. Explicit records keep their order.
- A run resolves files for the stages it denoises. A saved draft can be generated without the
  refine adapter's file.
