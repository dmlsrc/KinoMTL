# AdaIN auto and the guard

[LTX2 overview](../../README.md) | [AdaIN](README.md) | [Arguments](../../arguments.md)

`--adain auto` picks the shared push per run from the overdrive gauge, and `--adain-guard` checks
the final after stage 2.

- [The overdrive gauge](#the-overdrive-gauge)
- [Auto](#auto)
- [Calibration](#calibration)
- [At a stage-2 restart](#at-a-stage-2-restart)
- [The guard](#the-guard)

## The overdrive gauge

The gauge reads how much detail per token a latent claims.

- **The reading:** a latent's channel means projected on the direction from a natural full-size
  picture's encoding to the same picture's encoding at half size, so that the full-size picture
  reads 0 and the half-size one 1. `kinomtl-dev gauge` reads saved latents on it.
- **The start:** the shared push moves the channel means linearly, so the start, the upscaled
  latent after the push, reads the upscaled latent's reading plus the factor times the gap between
  the stage-1 latent's reading and the upscaled one's.
- **The final:** a refine maps the start's reading to the final's along a line,
  final = offset + slope x start.
- A fixed factor carries across neither clips, seeds nor prompts; the final's reading does.

## Auto

`--adain auto` picks the factor per run that lands the final at `--adain-target`:

- `--adain-target auto`, the default, is the refine's calibrated level; or give a level from 0 to
  1.5.
- Auto never picks below 1, the default factor, so a take that already reads above its target at
  1 keeps 1. It stops at 4. The run warns when either holds it.
- A first run predicts the final from the refine's own offset, which varies with the clip's
  length and prompt: it lands within about 0.25 of the target.
- `--adain-target` and `--adain-offset measured` beside a factor are refused, since only auto
  reads them.

## Calibration

| Refine | Auto's target | Warning level | Calibration |
| --- | ---: | ---: | --- |
| SoL adapter alone at strength 1, one step | 0.6 | 0.85 | Measured on LTX-2.5 runs from `high`: a grid at 3x from about 0.9; at 5x a faint mesh on smooth skin from about 0.7, below 0.6 on a close, side-lit cheek; final = offset + 0.68 x start, the first-run offset 0.10 |
| Distilled, one step, including LV at strength 1 | 0.25 | 0.35 | Levels measured; its slope and offset sol25-adapter's, provisional |
| Distilled, three steps | 0.8 | none | Target measured; no warning level; its slope and offset provisional |
| `--refiner sol23`, `sol25` | 0.6 | 0.85 | Provisional, sol25-adapter's |

Every number, with what it rests on, and the gauge's direction are in `config/ltx2/adain.json`.
The region levels' share of the reading, 0.11 per unit of strength, is provisional for every
refine.

### Which refine a run is

A refine is the one the run runs:

- Its steps are those of its stage-2 schedule, so `--stage2-sigmas 0.909375,0` is the distilled
  one step, whatever `--refiner-steps` says.
- Its refiner follows the strength each adapter runs at on each stage-2 step, as the engine
  resolves its strength and window over the schedule, the distilled adapter aside.
- With none running, it is the refiner `--refiner` names. So a refiner adapter at
  `--refiner-strength 0`, which stage 2 leaves out, is the distilled stage 2 it runs on.
- With one known refiner adapter alone, on the run's own transformer and its own targets at
  strength 1 on every step, it is that adapter's refine. `--refiner sol25-adapter`,
  `--refiner-adapter sol25 --refiner-steps 1` and `--adapter sol25:0:1 --refiner-steps 1` select
  the same one-step SoL calibration. The one-step LV adapter uses the distilled one-step
  calibration.

Runs outside the measured refines borrow numbers, as provisional, and the warnings name them:

| The run | Borrows |
| --- | --- |
| One known adapter alone at one strength between 0 and 1 on every step | The nearer refine the calibration measured: the adapter's own above 0.5, the refiner without it below, the one with the lower target at 0.5; the warnings name the strength |
| Other adapters in stage 2, such as the SoL refiner adapter on other targets, strengths that vary from step to step, another stage-2 adapter beside it, or an adapter on a SoL refiner | The refiner `--refiner` names |
| Steps the calibration lists none for, such as a two-step schedule | The same refiner's refine with the lowest target, the gentlest push |

### When auto warns

Auto warns that its factor is provisional when the run is out of its calibration:

- a borrowed refine: an adapter strength between the refines it measured, adapters it does not
  cover, or steps it lists none for;
- a refine whose prediction or target is unmeasured;
- a run of another generation than the calibration measured;
- a refine that starts below `high`: a lower start passes more of the start latent into the
  final, so auto would overshoot;
- the diffusion decoder: the levels are the conv decoder's, whose grid the diffusion decoder does
  not draw;
- a stage-2 restart whose refiner, steps or refine adapters differ from the saved run's, where
  auto takes the new refine's offset, not the saved run's;
- a refine step that takes [temporal coherence](../coherence.md), since the gauge was calibrated
  without it.

## At a stage-2 restart

A stage-2 restart that keeps its refine replays the saved run's calibration whole, so an unchanged
restart gives the saved run's output; one that changes the refine takes the new refine's
calibration. `--adain-offset measured` aims auto again from the saved run's measured final. The
rules, and what keeps the saved offset, are in [AdaIN on a restart](../../restart/adain.md).

## The guard

`--adain-guard` reads the final latent on the gauge after stage 2, before the decode, and acts
when it reads past the refine's warning level, raised by the region levels' share:

| `--adain-guard` | When the final reads past the warning level |
| --- | --- |
| `warn` (default) | A warning |
| `retry` | Stage 2 once more, from the same upscaled latent, conditions, audio and noise, at the shared push the measured final asks for to land at the target (auto's, or the refine's for a factor), the region levels unchanged |
| `off` | Nothing |

- A retry runs only when that push is lower than the one that ran, and its latents equal a run at
  that push.
- A guard acting at a provisional level says why in its warning: a borrowed refine's level, an
  untested level (sol23, sol25), the region levels' share, another generation or the diffusion
  decoder. `--adain-guard retry` warns of it before the run too.
- A refine without a warning level, the distilled three steps, reads the final and does nothing,
  and `--adain-guard retry` there warns before the run.
