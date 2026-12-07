# AdaIN after the upscaler

[LTX2 overview](../../README.md) | [Generating video](../README.md) |
[Arguments](../../arguments.md)

After the spatial upscaler, stage 2's upscaled latent is restyled toward the stage-1 latent it was
upscaled from (AdaIN), before anything conditions or noises it.

| Page | Read it to |
| --- | --- |
| This page | Learn the three parts of the restyle, their defaults, and how runs and restarts take them. |
| [Auto and the guard](auto.md) | Let auto pick the factor from the overdrive gauge, see its calibration, and guard the final. |
| [Anchored AdaIN](anchored.md) | Push only the stage-1 latent's persistent texture, token by token. |
| [AdaIN on a restart](../../restart/adain.md) | Replay, retarget or measure stage 2's AdaIN on a restart. |

## The three parts

| Part | Options | Default | What it does |
| --- | --- | --- | --- |
| Shared push | `--adain auto\|anchored\|F` | 1 | Moves each channel's level by the factor times the gap between the two latents' channel means, 0 to 4. Past 1 it overshoots on purpose: a one-step refine renders the extra level as fine texture, crisper, and past a level its draft sets as a fine grid on smooth surfaces such as skin, plain fabric and leather. `anchored` gives each token a factor of its own ([anchored AdaIN](anchored.md)). |
| Spread | `--adain-spread match\|F` | `match` | Scales each channel's deviation toward the stage-1 latent's, 0 to 4; `match` takes the shared push's factor, as AdaIN blends both. |
| Region levels | `--adain-region S`, `--adain-region-window K` | 0, 5 | Moves each window's level toward the stage-1 latent's there, less that correction's mean over the clip, 0 to 4: regional contrast (edges, local contrast) with little fine texture, which desaturates in proportion, about 6% at 1 and 11% at 2. |

## Defaults by refine

The shared push brings each refiner more contrast and richer color and texture, the run's own
distilled stage 2 included, so it is on unless `--adain 0`:

| Stage 2 | Unset | Note |
| --- | --- | --- |
| Distilled | 1 | Off Lightricks' recipe, which has none |
| `sol23` | 1 | The LTX-2.3 refiner's recipe |
| `sol25` | 1 | Off the LTX-2.5 refiner's recipe, which has none |

`--adain-region 2` is the strength suggested with `--refiner sol25-adapter`: crisper than the
shared push alone, at about 11% less color.

## How the restyle works

- **Statistics:** each channel's statistics over the whole latent, so it needs no VAE statistics.
  A restyle measures each channel's mean and deviation over both latents, so it needs two tokens
  or more on each side and a channel that varies.
- **At `--adain 0`:** with nothing else to restyle, the gauge and the guard still read the
  latents, from their channel means alone, which any clip gives, one frame at 64 by 64 among them.
- **Keyframe slots:** generated keyframe slots stay as the upscaler made them.
- **Region window:** square, within each latent frame, its coordinates held to the frame's edges,
  and fixed in tokens, so it covers the same pixels at every size: 5 tokens are about 160 pixels.
  A smaller window gives more edge and less color, a larger one the reverse.
- **Region levels:** the stage-1 latent is copied 2 x 2 onto the upscaled latent's grid for them.
  They run at any shared push, 0 included, and never move the latent's channel means.
- **HDR:** HDR runs take AdaIN as SDR ones do.
- **Planned:** `--adain-region-saturation`, which would restore the region levels' color after
  decoding, takes only `off`.

## Runs and restarts

| Run | The AdaIN options |
| --- | --- |
| A whole two-stage run | All apply |
| A draft (`--stop-after stage-1`) | Kept for the stage-2 restart that finishes it, which restyles from the station's stage-1 latent; auto and the guard resolve then |
| A stage-2 restart | All apply, and any may change; the saved ones carry over unless given again, but `--adain-offset`, which counts only when the restart gives it; auto replays the saved run's calibration, or with `--adain-offset measured` re-measures its offset |
| A decode restart | Kept as the saved run resolved them: a changed value is refused, as for every option of a completed stage |
| One stage, text to audio, an LTX-2.5 HDR conversion | Refused, since a run of one stage has no upscale |
| A chunked run | One shared push for the clip, auto's from the chunks' statistics pooled by their tokens, so chunks do not jump in look; each chunk restyled toward its own stage-1 latent, its region levels within the chunk; anchored's gate the clip's on every frame |
| Generated keyframe slots | Untouched |

Switching between layers: a layer that gives `--adain` a factor drops a lower layer's
`--adain-target`; one that gives it a factor or auto drops a lower layer's `--adain-detail`,
`--adain-background` and `--adain-fallback`; and one that gives `--adain-region 0` drops a lower
layer's window. So a restart or a command line can switch from a saved or configured auto,
anchored or region levels without refusing what only those read.

## Where it shows

- **Plan:** the Sampling section shows the AdaIN line, such as `auto (target 0.6), to the stage-1
  latent's statistics; guard warn past 0.85`. `--print-config` shows the same as a comment, since
  auto's factor is known only once the upscaled latent exists.
- **Console:** after the restyle, the factor and the gauge's readings of the upscaled latent, the
  stage-1 latent and the start, with the final it predicts. After stage 2, the final's reading
  with the guard's verdict.
- **Run log:** `adain` records the options as they resolved and the calibration the run took;
  `report.adain` records the factor, the gap, the readings and the guard's outcome, with a retry's
  first attempt.
