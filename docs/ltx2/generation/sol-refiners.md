# SoL refiners

[LTX2 overview](../README.md) | [Generating video](README.md) | [Arguments](../arguments.md)

`--refiner sol23` or `--refiner sol25` replaces stage 2 with one of NVIDIA's one-step refiners, a
full SoL transformer, on an LTX-2.3 or an LTX-2.5 run. KinoMTL finds each once it is
[downloaded](../downloads/optional.md#the-sol-refiners).

| Refiner | Repository | A fine-tune of | Its recipe's text |
| --- | --- | --- | --- |
| `sol23` | [Efficient-Large-Model/SoL-Refiner-LTX-2.3-One-Step](https://huggingface.co/Efficient-Large-Model/SoL-Refiner-LTX-2.3-One-Step) | LTX-2.3's distilled transformer | Gemma 3 with LTX-2.3's feature projection and connectors |
| `sol25` | [Efficient-Large-Model/SoL-Refiner-LTX-2.5-for-MiniMax-H3](https://huggingface.co/Efficient-Large-Model/SoL-Refiner-LTX-2.5-for-MiniMax-H3) | LTX-2.5's distilled transformer | LTX-2.5's Gemma 4 with its connectors |

`--refiner sol25-adapter` is different: it keeps the run's transformer and adds the SoL adapter, one
step by default; see [the adapter refiner](#the-adapter-refiner). `--refiner-adapter sol25`
selects the same adapter on the distilled recipe, which defaults to three steps.

- [What changes in stage 2](#what-changes-in-stage-2)
- [Files](#files)
- [Text](#text)
- [Starting noise](#starting-noise)
- [Refiner audio](#refiner-audio)
- [Adapters and supported runs](#adapters-and-supported-runs)
- [Records](#records)
- [Examples](#examples)

## What changes in stage 2

| Stage 2 | With a refiner | Changed with |
| --- | --- | --- |
| Transformer | the refiner's, in place of the run's after stage 1 | `--refiner-path` |
| After the upscaler | [AdaIN](adain/README.md) at factor 1 to the stage-1 latent's statistics | `--adain` |
| Schedule | one step from 0.725, `mid`, to 0 | `--refiner-noise` another level, `--stage2-sigmas` |
| Sampler at auto | deterministic | `--stage2-sampler` |
| Streams | the video, stage 1's audio [frozen](audio.md#stage-2s-audio) beside it; the soundtrack is stage 1's audio | `--refiner-audio isolated` or `refined` |
| Time positions | the run's frame rate, in FP32 as for every stage | nothing |
| Text | its generation's stock text: the run's own on a run of that generation, else the prompt encoded again | `--refiner-text run`, `--refiner-text-conditioning` |
| Adapters | compatible explicit entries, with a warning | the entries' stage-2 strengths and timing |
| Image conditions | as any stage 2 conditions them | the images' stage-2 strengths |

What happens between the stages:

1. After the upscaler, the upscaled latent is restyled to the stage-1 latent's per-channel mean
   and standard deviation (AdaIN, at `--adain`'s factor), before anything conditions or noises
   it.
2. The run's transformer is released and the refiner's bound in its place, so the two are never
   in memory together.
3. The refiner's stage builds its stream for its own transformer. Neither SoL refiner has the
   keyframe embedding, so LTX-2.5's first-frame marker stays in stage 1.
4. Its stage draws its noise on from where stage 1 left the stream, video only, so a whole run
   and its draft finished by a stage-2 restart give the same latents bit for bit.

### Time positions

They count time at the run's frame rate and are computed in FP32, as for every stage. NVIDIA's
pipeline instead rounds its coordinates through BF16, and says its checkpoints were trained that
way. The two renders differ about as much as a change of frame rate does, by 0.27 in relative L2
at 1152x640x121, frames 25.2 dB apart, so a render of NVIDIA's pipeline will not match KinoMTL's.

## Files

- The refiner's transformer is `--refiner-path`: a native checkpoint or a Diffusers transformer
  folder of the refiner's generation. Unset, it is `transformer/` in the cached main snapshot of
  its repository.
- It is opened before the run starts, so a wrong one stops it there.
- Its generation is read from its tensors. A transformer of the other generation than the
  refiner's is refused, naming the refiner made for it.
- Only the `transformer/` folder is read. The LTX-2.5 refiner's repository also holds text
  connectors of its own, which KinoMTL does not read.

## Text

Each refiner's recipe encodes its text with its own generation's stock text encoder and
connectors: Gemma 3 with LTX-2.3's for sol23, Gemma 4 with LTX-2.5's for sol25. Its text is, in
order:

1. the station `--refiner-text-conditioning` names;
2. at `--refiner-text auto`, the text its recipe encodes, its generation's stock text. On a run of
   the refiner's generation, that is the run's own text conditioning; a run of the other generation
   encodes it from its prompt a second time, before stage 1;
3. at `--refiner-text run`, the run's own text conditioning.

### Encoding the refiner's text

- **Files:** a run that encodes it finds that generation's stock files as a run of it does:
  - sol23: Gemma 3 (the `--gemma-variant` folder in the cache) and the connectors in LTX-2.3's
    cached distilled checkpoint, 1.1 before 1.0, then its dev checkpoint;
  - sol25: LTX-2.5's Gemma 4 file and the connectors in its distilled transformer file, then its
    dev one, in LTX-2.5's cached main snapshot.
- **Prompt:** it encodes the run's prompt, or at a stage-2 restart the saved run's, or the prompt
  the run's text station records.
- **Refused:** a run with no prompt to encode, and a missing file, each naming
  `--refiner-text run` and `--refiner-text-conditioning` as the ways around it.
- **Off the recipe, with a warning:** the run's own text at `--refiner-text run` on a run of the
  other generation, and a `--refiner-text-conditioning` station that records another generation
  than the refiner's. LTX-2.5 follows LTX-2.3's text poorly.

## Starting noise

With a refiner, stage 2 is one step, from the level `--refiner-noise` names to 0, and its sampler at
auto is deterministic:

| `--refiner-noise` | Starting sigma | Schedule | Notes |
| --- | ---: | --- | --- |
| `auto` | `0.725` | `0.725,0` | The default for both refiners, `mid`; `sol25-adapter`'s and `lv-1step`'s is `high` |
| `high` | `0.909375` | `0.909375,0` | The LTX-2.5 refiner's recipe, and the distilled stage 2's first level |
| `upper` | `0.825` | `0.825,0` | Between the two recipes |
| `mid` | `0.725` | `0.725,0` | The LTX-2.3 refiner's recipe |
| `low` | `0.5` | `0.5,0` | The draft changes least |
| A number in (0, 1] | The number | The number, then 0 | |

- Each gives plausible results on either refiner, different ones. A higher starting sigma redraws
  more of the draft.
- sol25 at the default runs off its recipe, without a warning.
- `--stage2-sigmas` gives a schedule of its own instead. It is refused beside a `--refiner-noise`
  other than `auto`, since both name the same schedule. `--stage2-sampler` sets the sampler.
- A refiner refines in one step, and refuses `--refiner-steps 3`.

## Refiner audio

| `--refiner-audio` | Behavior |
| --- | --- |
| `auto` or `frozen` | Hold the draft's audio fixed beside the video, to preserve lip sync at higher noise levels. |
| `isolated` | Denoise the video alone, as in NVIDIA's standalone recipe. |
| `refined` | Denoise the audio alongside the video. KinoMTL warns that this changes NVIDIA's recipe. |

Frozen, the refiner's stage feeds stage 1's audio latent to the refiner's audio branch, with its own
text's audio context, at sigma 0, and never noises or steps it, so the refined video attends to the
audio it plays with. Isolated binds none of the refiner's audio branch. See
[stage 2's audio](audio.md#stage-2s-audio) for every refine.

## The adapter refiner

`--refiner sol25-adapter` uses the run's transformer and the SoL adapter.

- It defaults to one step from `high`, and also accepts a three-step refine.
- `--refiner-noise` chooses the one-step schedule's starting sigma.
- A refine adapter window uses the resulting schedule, so
  `--refiner-noise high --refiner-adapter-sigma-window 0.909375:0@0.8` applies the adapter at
  strength `0.8` on that step.

See [draft and refine adapters](../adapters/draft-and-refine.md).

## Adapters and supported runs

- **Adapters on a full refiner:** put an additional compatible adapter's strength and timing in an
  explicit [adapter entry](../adapters/README.md). The run warns when applying one, because
  NVIDIA's recipe uses the full transformer by itself.
- The full transformer supplies its own distillation, and requires a stage-2 strength of 0 on the
  distilled entry. Stage-specific refine adapter controls require an adapter-backed or distilled
  stage with a selected adapter.
- A draft's adapter is stage 1's, as always.
- **Refused with a refiner:** `--stages 1`, which has no stage 2; `--generated-keyframes`, which
  neither refiner has a keyframe embedding for; and an HDR run, which they are not built for. The
  full refiner requires a two-stage SDR run with generated keyframes disabled.

### When no refiner runs

- `--refiner-path`, `--refiner-text` and `--refiner-text-conditioning` have no effect while no
  SoL refiner runs stage 2, so a configuration file may keep them.
- Neither does `--refiner-noise` in the distilled three steps, where it is then not refused beside
  `--stage2-sigmas`.
- `--refiner-audio` applies to every stage 2.
- A draft runs no stage 2 and looks nothing of the refiner up. A stage-2 restart may set, change
  or drop the refiner, and a decode restart keeps the saved run's.

## Records

- **Plan:** a Refiner section; the resources view shows the refiner's files and cached revisions.
- **Run log `refiner`:** the refiner, its transformer, generation and revision; its schedule and
  `noise`, the ladder's name for its level (null for a number) and the level (null for a given
  `--stage2-sigmas`); its `audio`, `frozen`, `refined` or `isolated` as its stage runs it; and its
  text source.
- **`report.refiner`:** what the refiner's stage measured: its text source, its audio and, for its
  own prompt, the encoding's report, its bind time and weight bytes.
- **`report.adain`,** for any run that restyles or reads the gauge: the AdaIN's factor, given or
  picked, its parts, statistics and time; the gauge's readings of the upscaled latent, the
  stage-1 latent, the start and the final; the guard's warning level, outcome and a retry's first
  attempt; and an anchored run's decision, map and forecast. The start's `adain` holds the AdaIN
  options as they resolved and the calibration the run took.
- **Final latents station:** `refiner_transformer` and `refiner_generation`, which a decode
  restart does not read.
- **Generation receipt:** each stage's `stage_1_sigma_source` and `stage_2_sigma_source`
  (`explicit`, `draft-steps`, `refiner-noise` or `distilled-literal`), with `sigma_source` the
  two's shared value or `per-stage`; and `refiner_noise`, the level that set stage 2's one-step
  schedule: `given`, the option as given or `auto`; `preset`, the ladder's name for it or null; and
  `level`. Null when none did.
- **Run log `warnings`:** the warnings the run raised before it started. Its `adapter_sources`
  lists each adapter a draft or refine added or an entry named by keyword, with how the run names
  it and its file; see [draft and refine adapters](../adapters/draft-and-refine.md).

## Examples

### Save three drafts

```bash
kinomtl --prompt-file prompts/scene.txt --draft-steps 2 --stop-after stage-1 \
  --seeds 1,2,3 --output-dir drafts
```

### Refine the selected draft

```bash
kinomtl --restart drafts/ltx25_1024x576x121_s2_20261111_120000_run.json \
  --restart-from stage-2 --refiner sol25
```

A [two-step draft](draft-and-refine.md#fewer-steps) and a refiner combine in one run as well:
`--draft-steps 2 --refiner sol25`.
