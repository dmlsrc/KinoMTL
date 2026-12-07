# Anchored AdaIN

[LTX2 overview](../../README.md) | [AdaIN](README.md) | [Arguments](../../arguments.md)

`--adain anchored` gives each token of the upscaled latent a factor of its own instead of one
shared push: persistent texture is pushed above the stage-1 latent's level, and every other token
takes the background's factor.

## Options

| Option | Default | What it does |
| --- | --- | --- |
| `--adain-detail D` | 0.75 | How far above the stage-1 latent's own level its persistent texture is pushed, in gauge units, 0 to 2. In testing, 0.75 gave textured scenes 8 to 30% more edge contrast than auto; 1.25 passed all four checks on a tidal-inlet prompt at two refine starts (with the fallback off, on a birch meadow from mid too, where a default run is ordinary auto; from high the birch lost faithfulness, and a ski run gained nothing); people, fabric or water near the camera showed motion costs from about 1 |
| `--adain-background draft\|auto\|F` | `draft` | The factor of every token outside persistent texture: `draft`, 1, which in testing cut auto's fine motion by 43.1% on sunlit snow, 61.5% on lit ice and 64.7% in a streetcar's night sky, and its 8-pixel pattern by 94.8%, 74.0% and 85.2%; `auto`, auto's factor capped at 2, sharper on sparse frames and keeping part of auto's artifacts, which its large pushes of 2.5 to 3.8 caused; or a factor, 0 to 4 |
| `--adain-fallback auto\|off` | `auto` | Where auto is the safer start, auto's restyle, as below; `off`, anchored's own start always |

- `--adain-target` sets the level auto's factor aims at, for the fallback and an `auto`
  background.
- `--adain-offset measured` aims it again at a stage-2 restart, as for
  [auto](../../restart/adain.md#measure-the-offset-again).

## How tokens get their factor

1. **Texture estimate:** a frozen estimate reads each stage-1 token's decoded fine detail from the
   stage-1 latent alone: per channel its value, half its square capped at 16, and its distance
   from the 3 x 3 token mean around it, against 384 coefficients that `config/ltx2/adain.json`
   holds with their provenance.
2. **Gate:** upsampled to the upscaled latent's grid, a ramp from 4 to 8 in 8-bit luma units and
   a 3 x 3 support keep texture with spatial extent, and the gate keeps it only where it persists
   into each neighboring latent frame within one token.
3. **Texture factor:** gated texture is pushed `--adain-detail` above the stage-1 latent's own
   level on the gauge. Its factor is 1 + detail / (the stage-1 latent's reading - the upscaled
   latent's), at most 4: the factor whose uniform push would start the clip that far above the
   stage-1 latent's level.
4. **Background:** every other token takes `--adain-background`, by default the stage-1 latent's
   own levels, factor 1.
5. **Each token's factor** is the background's plus its gate times the texture's less it, so
   texture never sits below the background.
6. **Restyle:** each token is restyled with AdaIN's own arithmetic at its factor, the lerp's switch
   at 0.5 taken per token, so a token at the background's factor is restyled as a uniform push at
   that factor restyles it. The region levels add on top as usual.

## When nothing is pushed

- A stage-1 latent that reads no higher than the upscaled one gets no texture push.
- A texture factor no higher than the background's leaves every token at the background's.
- A notice says which.

## The fallback

Where ordinary auto is the safer start, `--adain-fallback auto`, the default, restyles exactly as
`--adain auto` would, bit for bit:

- where auto holds its floor: a stage-1 latent that already reads past auto's target at factor 1.
  In testing, the texture push repainted takes dense with texture, reeds and an orchard.
- where the start anchored would apply, its map's or its one factor's, read on the gauge from that
  start restyled apart, forecasts a final past the refine's warning level on auto's line,
  final = offset + slope x start.

Examples from testing:

| Case | Start read | Forecast | Warning level | Note |
| --- | ---: | ---: | ---: | --- |
| A canal lock's map | 1.20 | 0.92 | 0.85 | Unguarded, its final read 1.03 against auto's 0.67 |
| Its background 3, above the texture's factor 2.67 | | 1.06 | 0.85 | |

- A refine without a warning level, the distilled three steps, runs no forecast check.
- `--adain-fallback off` applies anchored's own start always, with a notice where it forecasts
  past the level.

## Refused and untested

- **Refused:** beside a `--adain-spread` factor, since its map scales each token's whole
  correction; and beside `--adain-guard retry`, since a retry picks one shared push again. `warn`
  and `off` act on the final's reading as usual.
- `--adain-detail`, `--adain-background` and `--adain-fallback` shape anchored alone, and are
  refused beside a factor or auto.
- **Untested, with a warning:** with region levels, and with a refine other than sol25-adapter's
  or sol23's own in one step.
- **Out of calibration:** since its fallback reads auto's factor and the refine's warning level,
  it names whatever puts those out of their calibration, as auto's warning does: temporal
  coherence at a refine step, a start below `high`, a borrowed or untested refine, another
  generation or the diffusion decoder.
- With `--adain-fallback off`, it names the forecast as deciding nothing, and auto's factor and
  target only for an `auto` background.

## Chunked runs and records

- A chunked run plans once for the clip from the pooled readings, and builds each chunk's map from
  its own stage-1 latent, its persistence reading the clip's latent frame on either side of the
  chunk. So every frame's gate is the one an unchunked run gives the same stage-1 latent.
- A map's start is measured from the restyled latent, since it can read above or below what its
  mean factor would give. A uniform start's, one factor for every token, follows from the
  statistics as auto's does, with no map built.
- The run log records the decision and, for a map: the texture's factor, the gate's mean and the
  shares of tokens it opens at all and at full weight, the start anchored applies and its
  forecast, the mean factor and the map's GPU time.

## Where the numbers come from

The texture's numbers are the 2026-11-26 research's: 18 scene-and-recipe cases over 10 distinct
prompts, refined in one step from mid, upper and high, 95 runs in all. Five cases on three prompts
(a walking take, a tidal inlet and a streetcar, the walking take a development scene) passed all
four of its checks.
