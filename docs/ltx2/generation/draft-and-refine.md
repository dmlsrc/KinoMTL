# Draft and refine

[LTX2 overview](../README.md) | [Generating video](README.md) | [Arguments](../arguments.md)

The draft denoises at half resolution in stage 1. The refine denoises the upscaled draft at output
resolution in stage 2. Each stage has its own recipe, step count and adapter timing.

- [Controls](#controls)
- [Match step lists and sigma windows](#match-step-lists-and-sigma-windows)
- [Fewer steps](#fewer-steps)

For the selection rules and defaults behind these controls, see
[draft and refine options](../adapters/draft-and-refine.md). For NVIDIA's full refiners, see
[SoL refiners](sol-refiners.md).

## Controls

| Control | Draft (stage 1) | Refine (stage 2) |
| --- | --- | --- |
| Select a built-in recipe | `--draft` / `draft` | `--refiner` / `refiner` |
| Choose the step count | `--draft-steps` / `draft_steps` | `--refiner-steps` / `refiner_steps` |
| Choose a known adapter or a recipe's adapter file | `--draft-adapter` / `draft_adapter` | `--refiner-adapter` / `refiner_adapter` |
| Set the stage adapter's strength | `--draft-strength` / `draft_strength` | `--refiner-strength` / `refiner_strength` |
| Set the stage adapter's strength by step | `--draft-adapter-step-strengths` / `draft_adapter_step_strengths` | `--refiner-adapter-step-strengths` / `refiner_adapter_step_strengths` |
| Set the stage adapter's strength by starting sigma | `--draft-adapter-sigma-window` / `draft_adapter_sigma_window` | `--refiner-adapter-sigma-window` / `refiner_adapter_sigma_window` |
| Set a noise level | `--draft-noise` / `draft_noise` applies the draft adapter when the step starts at or below the cutoff. | `--refiner-noise` / `refiner_noise` sets the starting noise of a one-step refine. |

- Stage timing applies to the adapter selected by a named recipe, a direct adapter keyword, or a
  short step count that selects an LV adapter.
- To time an explicit `--adapter` entry, put its timing modifiers after that entry on the CLI or
  in its record in TOML.
- Save a TOML example to a file and run it with `kinomtl --config FILE`. Add `--print-config` to
  inspect the selected files, schedules and per-step strengths before generating.

## Match step lists and sigma windows

These examples select the SoL adapter on both distilled stages. The draft takes four steps and the
refine takes three. A step list and its equivalent sigma window give the same strengths. Sigma is
the noise level at the start of a step.

| Stage | Step-start sigmas | Adapter strengths | Equivalent window |
| --- | --- | --- | --- |
| Draft | `1,0.975,0.909375,0.725` | `0,1,1,0` | `0.975:0.909375` |
| Refine | `0.909375,0.725,0.421875` | `1,0.5,0` | `0.909375:0.825,0.725:0.5@0.5` |

- Use one timing form per stage adapter.
- A list gives one absolute strength per executed step, in schedule order.
- A sigma window covers both ends of each band and uses the first matching band. Steps outside the
  bands use zero.
- Here the first refine band uses the stage strength of `1`, and the second sets a strength of
  `0.5` through `@0.5`.

### Step lists on the CLI

```bash
kinomtl --model ltx2 --model-generation 2.5 \
  --prompt "Clouds drift over a mountain lake" \
  --draft-steps 4 --draft-adapter sol25 --draft-adapter-step-strengths 0,1,1,0 \
  --refiner-steps 3 --refiner-adapter sol25 --refiner-adapter-step-strengths 1,0.5,0
```

### Step lists in TOML

```toml
model = "ltx2"
model_generation = "2.5"
prompt = "Clouds drift over a mountain lake"

draft_steps = 4
draft_adapter = "sol25"
draft_adapter_step_strengths = [0, 1, 1, 0]

refiner_steps = 3
refiner_adapter = "sol25"
refiner_adapter_step_strengths = [1, 0.5, 0]
```

### Sigma windows on the CLI

```bash
kinomtl --model ltx2 --model-generation 2.5 \
  --prompt "Clouds drift over a mountain lake" \
  --draft-steps 4 --draft-adapter sol25 --draft-adapter-sigma-window 0.975:0.909375 \
  --refiner-steps 3 --refiner-adapter sol25 \
  --refiner-adapter-sigma-window 0.909375:0.825,0.725:0.5@0.5
```

### Sigma windows in TOML

```toml
model = "ltx2"
model_generation = "2.5"
prompt = "Clouds drift over a mountain lake"

draft_steps = 4
draft_adapter = "sol25"
draft_adapter_sigma_window = "0.975:0.909375"

refiner_steps = 3
refiner_adapter = "sol25"
refiner_adapter_sigma_window = "0.909375:0.825,0.725:0.5@0.5"
```

### The same timing on an explicit entry

Keep the same step counts. To use one explicit SoL entry for both stages, replace the stage
adapter selections and timing with `--adapter sol25:1:1` followed by that entry's modifiers. In
TOML, use an entry with `name = "sol25"` and put the matching fields inside it.

| Timing | CLI modifier | TOML field in the adapter record |
| --- | --- | --- |
| Draft step list | `--adapter-stage1-steps 0,1,1,0` | `stage1_steps = [0, 1, 1, 0]` |
| Refine step list | `--adapter-stage2-steps 1,0.5,0` | `stage2_steps = [1, 0.5, 0]` |
| Draft window | `--adapter-stage1-sigma-window 0.975:0.909375` | `stage1_sigma_window = "0.975:0.909375"` |
| Refine window | `--adapter-stage2-sigma-window 0.909375:0.825,0.725:0.5@0.5` | `stage2_sigma_window = "0.909375:0.825,0.725:0.5@0.5"` |

### Last four of eight draft steps

With `--draft sol25-adapter --draft-steps 8` (`draft = "sol25-adapter"` and `draft_steps = 8`),
each row gives `0,0,0,0,1,1,1,1` at the default stage strength of `1`. Step 5 starts at `0.975`.

| Method | CLI | TOML |
| --- | --- | --- |
| Cutoff | `--draft-noise 0.975` | `draft_noise = 0.975` |
| Step list | `--draft-adapter-step-strengths 0,0,0,0,1,1,1,1` | `draft_adapter_step_strengths = [0, 0, 0, 0, 1, 1, 1, 1]` |
| Sigma window | `--draft-adapter-sigma-window 0.975:0` | `draft_adapter_sigma_window = "0.975:0"` |

## Fewer steps

On distilled stages, a bare two-step draft selects lvladikov's `lv-2step`, and a bare one-step
refine selects `lv-1step`. A stage with an explicit adapter choice uses the requested adapter set,
even at the same short count. See [downloads](../downloads/optional.md#lvladikovs-adapters).

| Flags | Effect |
| --- | --- |
| `--draft-steps 4` | Run a four-step distilled draft. An adapter is optional. |
| `--draft-steps 2` | Run lvladikov's video-only two-step draft. The `auto` sampler is ancestral. |
| `--draft-steps 4 --draft lv-2step` | Apply lvladikov's video adapter to the last two of four draft steps at the default `--draft-noise high`. |
| `--refiner-steps 1` or `--refiner lv-1step` | Run lvladikov's video-only one-step refine when this is the only selected adapter. |
| `--draft-steps 4 --draft lv-2step --refiner sol25-adapter` | Apply the two-step adapter in the draft, then use the one-step SoL refiner. |

- The one-step recipe starts at `--refiner-noise high` by default and keeps the draft's audio
  frozen beside the video.
- lvladikov's adapters were trained for distilled LTX-2.5 at 576x320 and 320x576 in stage 1
  (1152x640 and 640x1152 after stage 2). KinoMTL warns when using them on LTX-2.3, or on a dev
  transformer without the distilled adapter.

### Save a two-step draft

```bash
kinomtl --model ltx2 --prompt "Clouds drift over a mountain lake" \
  --width 1152 --height 640 --frames 121 --seed 42 \
  --draft-steps 2 --stop-after stage-1
```

### Use LV for two draft steps and one refine step

```bash
kinomtl --model ltx2 --prompt "Clouds drift over a mountain lake" \
  --width 1152 --height 640 --frames 121 --seed 42 \
  --draft-steps 2 --refiner-steps 1
```

### Set the one-step refiner's strength

```bash
kinomtl --model ltx2 --prompt "Clouds drift over a mountain lake" \
  --width 1152 --height 640 --frames 121 --seed 42 \
  --draft-steps 2 --refiner-steps 1 --refiner-strength 0.8
```

### Use SoL alone at the same counts on the CLI

Set the draft list to `0,1` so SoL runs only on its second step, at `0.909375`. The refine starts
at `high` (`0.909375`) and uses SoL at `0.8` for its single step.

```bash
kinomtl --model ltx2 --model-generation 2.5 --prompt "Clouds drift over a mountain lake" \
  --draft sol25-adapter --draft-steps 2 --draft-adapter-step-strengths 0,1 \
  --refiner sol25-adapter --refiner-steps 1 --refiner-adapter-step-strengths 0.8
```

### Use SoL alone at the same counts in TOML

```toml
model = "ltx2"
model_generation = "2.5"
prompt = "Clouds drift over a mountain lake"

draft = "sol25-adapter"
draft_steps = 2
draft_adapter_step_strengths = [0, 1]

refiner = "sol25-adapter"
refiner_steps = 1
refiner_adapter_step_strengths = [0.8]
```

### Stack SoL and LV on the CLI

Name LV in each stage where you want it alongside SoL. The named SoL draft here runs at `high` and
below, which covers the second draft step. Each LV entry uses its video targets at strength `1`
across its assigned stage. The refine uses both adapters at strength `1`.

```bash
kinomtl --model ltx2 --model-generation 2.5 --prompt "Clouds drift over a mountain lake" \
  --draft sol25-adapter --draft-steps 2 --adapter lv-2step:1:0 \
  --refiner sol25-adapter --refiner-steps 1 --adapter lv-1step:0:1
```

### Stack SoL and LV in TOML

```toml
model = "ltx2"
model_generation = "2.5"
prompt = "Clouds drift over a mountain lake"

draft = "sol25-adapter"
draft_steps = 2
refiner = "sol25-adapter"
refiner_steps = 1

adapters = [
  { name = "lv-2step", stage1_strength = 1, stage2_strength = 0 },
  { name = "lv-1step", stage1_strength = 0, stage2_strength = 1 },
]
```
