# Temporal coherence

[LTX2 overview](../README.md) | [Generating video](README.md) | [Arguments](../arguments.md)

Temporal coherence turns up each block's video self-attention by a gain that grows with how much
the latent frames attend to one another. It is Enhance-A-Video's method (Luo et al.,
"Enhance-A-Video: Better Generated Video for Free", 2025, arXiv 2502.07508), which leaves the
attention weights alone. Expect steadier frames that look a little softer.

```bash
kinomtl --prompt-file prompts/scene.txt --draft-coherence 4 --draft-coherence-sigma-window 0.995:0
```

## Options

| Option | Default | What it does |
| --- | --- | --- |
| `--draft-coherence TAU` | 0, off | The strength, tau, in the draft's steps, stage 1 |
| `--refiner-coherence TAU` | 0, off | The strength in the refine's steps, three in the distilled stage 2, one in the one-step refines |
| `--draft-coherence-sigma-window BANDS` | every step | The draft steps it applies at, by the noise level each starts from |
| `--refiner-coherence-sigma-window BANDS` | every step | The same for the refine's steps |
| `--coherence-frames N\|all` | 9 | The window in latent frames, odd from 3; `all`, the whole clip, the paper's form |
| `--coherence-conditions scale\|keep` | `scale` | Whether the conditioning tokens' attention output takes the gain too |

tau 4 at a window of 9 is the tested setting, tau 2 a gentler one. The cost is within the noise of
a step's time.

## How the gain is computed

In every block of a step that takes it:

1. At each latent grid position and head, the softmax over latent frames of each frame's query
   against the keys at that position, after their norm and RoPE, gives the weight each frame puts
   on each other frame.
2. The cross-frame intensity (CFI) is the mean weight a frame puts on another, over positions,
   heads and frames: 1/n when every frame spreads its attention evenly over the n frames it
   measures over, lower when frames favor themselves.
3. The gain is `max(1, (tau + n) x CFI)`. The block's self-attention output is multiplied by it
   before it joins the residual stream. The floor at 1 keeps it from weakening anything; tau, the
   temperature, sets how strongly cross-frame attention becomes gain.

### The window

On long clips frames attend mostly near themselves: over a 30 s clip's 91 latent frames the CFI
reads about 0.01, so the paper's whole-clip form, n the clip's frames, leaves the gain at 1.
KinoMTL measures each frame within a window of W latent frames centered on it instead:

- A frame near an end of the clip measures over the W frames on its inner side, so every frame
  measures over W frames, or over the whole clip when it has fewer. That count is the n in the
  gain.
- At W 9 (about 3 s), the default, the gain runs from 1 to (tau + 9) / 8, and even attention gives
  1 + tau / 9: 1.44 at tau 4, 1.22 at tau 2.
- On a clip of 9 latent frames or fewer, `--frames 65` or fewer, 9 and `all` measure the same.

## Choose steps by starting noise

The sigma windows take the bands of [adapters' windows](../adapters/timing.md#strength-by-noise-level):
comma-separated `HIGH:LOW` or `LOW`, from 1 down to it, each with an optional `@TAU`, the tau
within that band in place of the stage's strength.

- Each step takes the first band that holds the level it starts from, compared at FP32 as the
  steps run, and runs without the gain where none does.
- KinoMTL refuses a window that covers no step in its stage.

| Stage | Steps start from |
| --- | --- |
| Draft, 8 steps (the distilled schedule) | 1, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875 |
| Draft, 4 steps (`--draft-steps 4`) | 1, 0.975, 0.909375, 0.725 |
| Draft, 2 steps (`--draft-steps 2`) | 1, 0.909375 |
| Refine, distilled, three steps | 0.909375, 0.725, 0.421875 |
| Refine, one step (`sol23`, `sol25`, `sol25-adapter`, `lv-1step`, `--refiner-steps 1`) | Its `--refiner-noise` level |

### Examples

| Want | Options |
| --- | --- |
| Every draft step but the first, on four or two steps | `--draft-coherence 4 --draft-coherence-sigma-window 0.99:0` |
| The same on the distilled eight steps, whose second starts at 0.99375 | `--draft-coherence 4 --draft-coherence-sigma-window 0.995:0` |
| Gentle early, full later | `--draft-coherence 4 --draft-coherence-sigma-window "1:0.95@2,0.95:0"` |
| The three-step refine's first step alone | `--refiner-coherence 4 --refiner-coherence-sigma-window 1:0.9` |

## Effect on the output

- Expect steadier frames that look a little softer. The frame-to-frame noise a steadier video
  loses can count as detail in sharpness measures.
- Coherence steadies what the draft draws. At a draft's first step, from pure noise, the model's
  first estimate sets the layout, and the gain raises self-attention's share against the text
  attention and the feed-forward. Including that step can change the take, for better or worse;
  leaving it out keeps the layout.

### Conditioning tokens

An anchored first frame, appended image blocks, an HDR conversion's reference, a reference image
and a chunk's carried frames are clean tokens the sampler holds, whose updates the generated frames
read in attention.

| `--coherence-conditions` | Conditioning tokens' attention output |
| --- | --- |
| `scale` (default) | Takes the gain too, as every generated token takes it |
| `keep` | Stays as it is; in a test, this let anchor mode's late frames move further from the image |

- Generated keyframe slots are generated content and always take the gain.
- Both measure the CFI the same way, over the stage's latent grid, an anchored frame and carried
  frames among it, and not over the tokens appended after it. So they agree wherever a block's
  inputs are the same: at the first step's first block, which both runs enter with the same
  latent.
- After it, the conditioning tokens' rows evolve differently under each, and so does the latent
  each step leaves, so any later block's reading can differ, the next step's first block among
  them. In one anchored test both read 0.11571 at step 1's first block, and 0.113344 against
  0.113345 at step 2's.

## Runs and restarts

| Run | The coherence options |
| --- | --- |
| A whole two-stage run | All apply |
| A draft (`--stop-after stage-1`) | The draft's apply; the refine's are kept for the stage-2 restart that finishes it |
| A stage-2 restart | The refine's apply and may change; the draft's are the saved run's, as are `--coherence-frames` and `--coherence-conditions` when its draft took the gain |
| A decode restart | Kept as the saved run ran them: a changed value is refused, as for every option of a completed stage |
| One stage | The draft's apply to the one stage; the refine's are refused, but for a strength of 0, which asks for nothing |
| A chunked run | Each chunk is measured and gained on its own, over its own grid; the window keeps that local |
| Text to audio, a frozen video, an audio restart | A strength above 0, a window, the frames or the conditions are refused: there is no video the run generates |

### Refused

- A window, `--coherence-frames` or `--coherence-conditions` beside strengths of 0, as it would do
  nothing.
- A strength above 0 on a clip of one latent frame (`--frames 1`), which has no other frame to
  attend to.
- A step's tau, a strength's or a band's `@TAU`, past FP32's range, about 3.4e38, in which the GPU
  computes the gain.

A layer that gives a stage's strength 0 drops a lower layer's window for that stage, and with both
at 0 its frames and conditions, so a command line can turn off what a configuration file or saved
run turned on.

### Beside other features

- The gain runs beside sparse attention, the reference image's attention bias and AdaIN,
  independently.
- AdaIN's overdrive gauge was calibrated without it, which moves the final's reading a little, so
  `--adain auto` or `anchored` beside a refine step that takes the gain, a tau above 0, warns that
  its calibration is provisional.
- The draft's gain is in the stage-1 latent, which the gauge reads as it is.

## Where it shows

- **Plan:** the Sampling section shows each coherent stage's line, as in the example below.
  `--print-config` shows each stage's as comments when either stage takes it.
- **Console:** each coherent step's gains, least to largest with their median over the blocks, on
  its step line.
- **Run log:** the start records `coherence`: each stage's strength, window and tau by step, for
  the stages the run denoises. Each step's record in `report.stage1_steps` and
  `report.stage2_steps` holds `coherence`, its `chunk` and `attempt` (the AdaIN guard's retry runs
  stage 2 again), its tau, `gain_min`, `gain_median`, `gain_max` and each block's `cfi` and
  `gains`.
- `kinomtl-dev coherence RUN_LOG` prints them, each step numbered in its stage's schedule and
  named by its chunk and attempt where there are several.

A plan's coherence line:

```text
Stage 1 coherence: tau 4 on steps 2 to 4 of 4 (sigma window 0.99:0), 9-frame windows, conditions scaled
```
