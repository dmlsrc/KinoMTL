# Strength by noise level or step

[LTX2 overview](../README.md) | [Adapters](README.md) | [Arguments](../arguments.md#adapters)

Time an adapter entry within its stages: by the noise level each step starts from, or with one
strength per step.

| Form | Options | Follows a changed schedule |
| --- | --- | --- |
| [Sigma window](#strength-by-noise-level) | `--adapter-sigma-window`, `--adapter-stage1-sigma-window`, `--adapter-stage2-sigma-window` | Yes, without counting steps |
| [Step list](#strength-by-step) | `--adapter-stage1-steps`, `--adapter-stage2-steps` | No: one strength per step of the schedule as the run takes it |

For a stage adapter chosen by recipe or keyword, use the stage controls instead; see
[choose adapter timing](draft-and-refine.md#choose-adapter-timing).

## Strength by noise level

`--adapter-sigma-window BANDS` limits the latest entry to the noise levels its bands hold, step by
step, in both stages:

```text
--adapter refine.safetensors:1:1 --adapter-sigma-window 0.909375:0
--adapter style.safetensors --adapter-sigma-window "1:0.93@1,0.93:0.6@0.4,0.6:0@0.1"
```

### Bands

- A band is `HIGH:LOW` or `LOW`, either followed by `@S`: the levels from `HIGH` down to `LOW`,
  both included, or from 1 down to `LOW`.
- Levels are numbers from 0 to 1, written high to low as a schedule prints them. Bands are joined
  by commas.
- A band's two ends may come in either order, since a schedule's levels only fall: `0:0.909375` is
  the band `0.909375:0`, its larger end its top.
- KinoMTL writes every window high to low, in the plan, the console, the run log and the
  configurations it prints and saves, and a band of one level `LOW` as `1:LOW`.

### Which strength a step takes

- Each step takes the first band that holds the level it starts from, so overlapping bands are
  predictable and a broad band can come last as a fallback.
- The window says when, the strength how much: a band without `@S` runs the entry at its strength
  for the stage, and a band's `@S` replaces that strength within the band, so a taper is one
  window.
- A step whose level no band holds runs without the entry.
- A stage strength of 0 turns the entry off in that stage whatever its window says, so `@S`
  applies only in a stage where the entry is on.
- Levels compare at FP32, as the schedules run, so a band edge written as one of a schedule's
  levels holds that level.

[Temporal coherence](../generation/coherence.md)'s sigma windows take the same bands, with a tau in
place of the strength.

### A window per stage

`--adapter-stage1-sigma-window` and `--adapter-stage2-sigma-window` give the latest entry a window
of its own in that stage, which replaces the common window there, as a stage strength replaces the
common strength. A stage with neither runs the entry at every level:

```text
--adapter refine.safetensors --adapter-stage1-sigma-window 0.909375:0 \
  --adapter-stage2-sigma-window 1:0.5
```

### Refused

- A window, the common one or a stage's own, that holds no level a step it would select starts
  from, in the stages this run denoises with the entry on, is refused, as it was written for other
  schedules. A band that holds levels at `@0` is a deliberate gap and stands.
- The HDR adapter takes no window.

### Example: keep a refiner out of the first steps

The first example above keeps a refiner, whose own recipe starts at 0.909375, out of the first
steps of the four-step stage 1 `1,0.975,0.909375,0.725,0` until the latents have their structure,
and applies it through stage 2:

| Stage | Steps start at | Its strength |
| --- | --- | --- |
| 1 | 1, 0.975, 0.909375, 0.725 | 0, 0, 1, 1 |
| 2 | 0.825 | 1 |

### Binds

- A stage runs its steps in segments that share one set of applied entries and strengths, and
  binds the transformer again where the set changes. So each segment runs exactly as a stage with
  that set runs, for one more bind.
- A chunked run binds its segments again in every chunk.
- The plan's Compute section counts each stage's binds as `Transformer binds`, with those a retry
  of stage 2 by the AdaIN guard would add.

In a configuration file, the adapter record takes the windows as `sigma_window = "0.909375:0"`,
`stage1_sigma_window` and `stage2_sigma_window`.

## Strength by step

`--adapter-stage1-steps` and `--adapter-stage2-steps` give the latest entry its strength at each
step of a stage: one number a step, joined by commas, in the schedule's order, the first for the
step that starts at the highest level.

```text
--adapter refine.safetensors:1:1 --draft-steps 4 --adapter-stage1-steps 0,0,1,1 \
  --adapter-stage2-steps 1,0.5,0
```

| Stage | Steps start at | Its strength |
| --- | --- | --- |
| 1 | 1, 0.975, 0.909375, 0.725 | 0, 0, 1, 1 |
| 2 | 0.909375, 0.725, 0.421875 | 1, 0.5, 0 |

The console prints an entry's strengths by step in the same order, so a list copied from its line
runs those strengths again:

```text
Stage 1 adapter refine.safetensors: 1152 selected targets, step strengths 0.0, 0.0, 1.0, 1.0
```

### Rules

- A list's numbers are the steps' strengths themselves, as a band's `@S` is within its band.
- The entry's strength for the stage says only whether it runs there: at 0 it is off in that
  stage whatever its list says, and a list there is a warning.
- A list must give one strength for each step of its stage's schedule as the run takes it, after
  `--draft-steps`, `--refiner-steps`, `--refiner`, `--stage1-sigmas` and `--stage2-sigmas`.
  Another count is refused before anything loads, with the stage's steps and schedule.
- Stage 2's list counts the refine's steps in a draft too, whose stage-2 restart takes it. A run of
  one stage leaves a stage-2 list unused.
- A stage's list replaces the common window in that stage, as a stage window does. A stage takes a
  list or a window of its own, not both.
- The HDR adapter takes no list.

### Lists and windows

A list runs exactly as the window that gives each step the same strength: stage 1's list above as
`--adapter-stage1-sigma-window 0.909375:0`, in the same segments, binds and latents.

- A restart locks stage 1's list with stage 1, as a list, so a window in its place is a change
  even where it gives the steps the same strengths.
- A stage-2 restart may change stage 2's.

The plan shows a list as `stage 1 steps 0, 0, 1, 1`. In a configuration file, the adapter record
takes the lists as `stage1_steps = [0, 0, 1, 1]` and `stage2_steps`.
