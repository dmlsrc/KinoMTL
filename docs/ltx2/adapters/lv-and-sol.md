# lvladikov's and the SoL adapters

[LTX2 overview](../README.md) | [Adapters](README.md) | [Arguments](../arguments.md#adapters)

Two families of stage adapters for LTX-2.5's distilled model: lvladikov's short-step distillations,
and the video side of NVIDIA's SoL refiner. Both run in the [draft and refine](draft-and-refine.md)
stages.

- [lvladikov's adapters](#lvladikovs-adapters)
- [The SoL adapter](#the-sol-adapter)
- [Combinations](#combinations)

## lvladikov's adapters

lvladikov's
[LTX-2.5-Stage1-Distill-2step-LoRA](https://huggingface.co/lvladikov/LTX-2.5-Stage1-Distill-2step-LoRA)
holds two step distillations of LTX-2.5's distilled model. Their author calls them release
candidates for quick previews.

- The LV shortcuts apply only the video side of each adapter, at strength 1 across its stage. They
  exclude audio targets and video-to-audio attention.
- Why: the repository's current two-step file garbles speech, while its picture side is fine, and
  the plain distilled model already speaks at two steps. The one-step file's author says it causes
  speech issues and is for silent clips or with stage 1's sound.
- So the sound comes from the distilled model in both stages, and at `--refiner-steps 1` stage 2
  holds stage 1's audio frozen.

| Option | What it selects |
| --- | --- |
| `--draft lv-2step` | The two-step adapter, for a two-, four- or eight-step draft. The named recipe's default cutoff is `high`, so it runs on the second of two steps, the last two of four, or the last three of eight. Use `--draft-noise 1` to cover both steps of the short draft, as the bare `--draft-steps 2` shortcut does. Ancestral sampling is the default for LV drafts. |
| `--refiner lv-1step` | The same adapter as the bare `--refiner-steps 1` shortcut. Both default to one deterministic step from `high`, with stage 1's audio frozen and the one-step AdaIN calibration, and both take stage strength and timing controls. Naming `lv-1step` and setting `--refiner-steps 1` selects one entry. |

- On a one-stage video run the refine has no work.
- LTX-2.3's two-stage HDR conversion warns, and text to audio refuses the one-step refine.

### Save a two-step draft

```bash
kinomtl --model ltx2 --prompt "Clouds drift over a mountain lake" --draft-steps 2 \
  --stop-after stage-1
```

### Generate with two draft steps and one refine step

```bash
kinomtl --model ltx2 --prompt "Clouds drift over a mountain lake" --draft-steps 2 \
  --refiner-steps 1
```

### Set the one-step refiner's strength

```bash
kinomtl --model ltx2 --prompt "Clouds drift over a mountain lake" --draft-steps 2 \
  --refiner lv-1step --refiner-strength 0.8
```

### Combine the two-step adapter with the SoL refiner adapter

```bash
kinomtl --model ltx2 --prompt "Clouds drift over a mountain lake" --draft-steps 4 \
  --draft lv-2step --refiner sol25-adapter
```

### Run another file of them

To run another file of them, such as an archived checkpoint:

- give it with `--draft-adapter PATH` beside `--draft lv-2step`, or `--refiner-adapter PATH`
  beside `--refiner lv-1step`, which keep their picture-only terms; or
- give it as an ordinary adapter with the schedule written out, as
  `--adapter PATH:1:0 --stage1-sigmas 1,0.909375,0 --stage1-sampler ancestral` does for a two-step
  draft. An ordinary entry takes its sound side too, unless
  `--adapter-exclude audio,video_to_audio_attn` leaves it out.

## The SoL adapter

`--draft sol25-adapter` and `--refiner sol25-adapter` select [`sol25`](known-adapters.md), the
video side of NVIDIA's LTX-2.5 SoL refiner as a 1, 2 or 4 GB adapter.

| Recipe | Default |
| --- | --- |
| `--draft sol25-adapter` | Applies it from `high` down. SoL was trained to refine a picture with existing content, and applying it from pure noise can distort faces. |
| `--refiner sol25-adapter` | One deterministic step from `high` with the draft's audio frozen; also accepts `--refiner-steps 3` |
| `--draft-adapter sol25`, `--refiner-adapter sol25` on a distilled recipe | SoL at strength 1 throughout that stage. These keep the distilled recipe's step count, sampler and audio defaults. Use `--draft-noise` to give a directly selected draft adapter a cutoff, or a list or window to time it. |

- A SoL draft can precede any refiner. `--refiner sol23` and `--refiner sol25` load the full SoL
  transformers for stage 2; see [full-model refiners](../generation/sol-refiners.md).
- To run a compatible adapter on a full refiner, give it its own explicit entry.
- The files hold the 584 video-side weights alone, so they need no exclusions. They were made for
  LTX-2.5's distilled model; an LTX-2.3 run, or LTX-2.5's dev transformer without the distilled
  adapter, loads them with one warning that the run is off their recipe.

### Draft noise cutoff

The cutoff selects the steps that use the draft adapter. It defaults to `high` for named draft
adapter recipes. Direct keywords and the bare LV shortcut default to full coverage.

| `--draft-noise` | Of 8 steps | Of 4 steps | Of 2 steps |
| --- | --- | --- | --- |
| `high` | The last 3 | The last 2 | The last 1 |
| `upper` | The last 2 | The last 1 | Refused |
| `mid` | The last 2 | The last 1 | Refused |
| `low` | The last 1 | Refused | Refused |
| 1 | All 8 | All 4 | Both |

KinoMTL refuses a cutoff that activates the adapter on zero draft steps.

### Adapter file selection

With a named recipe or an LV shortcut, `--draft-adapter` and `--refiner-adapter` choose the file for
that adapter, each stage independently. On a distilled stage you can also select a known keyword
directly, such as `sol25-2gb` for the 2 GB SoL file.

| Value | File |
| --- | --- |
| `auto` (default) | The largest found: for `sol25-adapter` 4 GB, else 2 GB, else 1 GB |
| `4gb`, `2gb`, `1gb` | That size of `sol25-adapter`, which must be found; `lv-2step` and `lv-1step` come in one size and refuse them |
| A path, which holds a `/` or a `.` | That file, used as given, with the adapter's own terms: `lv-2step`'s and `lv-1step`'s picture side |

- A path whose file name is a file of another known adapter, such as `lv-1step`'s file given to
  `--refiner sol25-adapter`, loads with a warning. It runs with the option's adapter's terms and
  calibration, not as itself: there its sound side too, since `sol25` excludes nothing, and the
  SoL adapter's AdaIN numbers. The warning names the option that runs it as itself, there
  `--refiner lv-1step`.
- The files are found as [known adapters](known-adapters.md) are. With none found, the run is
  refused with the largest file's download command:

```bash
hf download dmlsrc/LTX-2.5-Distilled-SoL-Refiner-LoRA \
  sol-h3-ltx25-distilled-4gb-video-only-fp16.safetensors
```

## Combinations

| What it does | Options |
| --- | --- |
| The stock recipe: eight draft steps, three refine steps | None |
| A four-step draft, refined by the SoL adapter from `high`: the SoL adapter's Recipe 1 | `--draft-steps 4 --refiner sol25-adapter` |
| The SoL adapter on the four-step draft's last two steps, and refining from `upper`: its Recipe 2 | `--draft-steps 4 --draft sol25-adapter --refiner sol25-adapter --refiner-noise upper` |
| `lv-2step` on the four-step draft's last two steps, refined by the SoL adapter from `high` | `--draft-steps 4 --draft lv-2step --refiner sol25-adapter` |
| The stock draft, refined by the SoL adapter from `high` | `--refiner sol25-adapter` |
| Recipe 2's draft, refined from `high` or from `mid` | Recipe 2 with `--refiner-noise high` or `mid` |
| Recipe 2 at half strength in the draft | Recipe 2 with `--draft-strength 0.5` |
| Half strength in both stages | Recipe 2 with `--draft-strength 0.5 --refiner-strength 0.5` |
| A quarter of the adapter on every draft step | Recipe 2 with `--draft-strength 0.25 --draft-noise 1` |
| lvladikov's recipe: his two-step draft, refined by SoL 2.3 | `--draft-steps 2 --refiner sol23` |
| LV adapters, two steps and one | `--draft-steps 2 --refiner-steps 1` |
| SoL alone, two steps and one | `--draft-steps 2 --refiner-steps 1 --draft sol25-adapter --refiner sol25-adapter` |
| LV in both stages, the refine at 0.8 | `--draft-steps 2 --refiner lv-1step --refiner-strength 0.8` |
| The whole SoL 2.5 refiner from its recipe's level | `--refiner sol25 --refiner-noise high` |

### Recipe 2 by hand

Recipe 2 adds two entries of the same file, the draft's and the refiner's, each in its own stage.
Written out by hand as a single entry in both stages, its window keeping it off the draft's first
two steps, it gives the same latents bit for bit:

```bash
kinomtl --model ltx2 --prompt "Clouds drift over a mountain lake" \
  --stage1-sigmas 1,0.975,0.909375,0.725,0 --stage2-sigmas 0.825,0 \
  --adapter adapters/sol-h3-ltx25-distilled-4gb-video-only-fp16.safetensors:1:1 \
  --adapter-sigma-window 0.909375:0 --refiner-audio frozen
```

### In a configuration file

```toml
# Recipe 2 at half strength in the draft
draft = "sol25-adapter"
draft_steps = 4
draft_noise = "high"
draft_strength = 0.5
refiner = "sol25-adapter"
refiner_noise = "upper"
```

```toml
# lv-2step on the four-step draft's last two steps, refined by the SoL adapter
draft = "lv-2step"
draft_steps = 4
refiner = "sol25-adapter"
```

```toml
# Stack LV with a style adapter at the short counts
draft_steps = 2
refiner_steps = 1
adapters = [
  { name = "lv-2step", stage1_strength = 1, stage2_strength = 0 },
  { name = "lv-1step", stage1_strength = 0, stage2_strength = 1 },
  { path = "adapters/style.safetensors", strength = 0.6 },
]
```

```toml
# lvladikov's adapters alone, the one-step adapter at 0.8
draft_steps = 2
refiner = "lv-1step"
refiner_strength = 0.8
```
