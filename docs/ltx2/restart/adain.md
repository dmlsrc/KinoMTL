# AdaIN and the refiner on a restart

[LTX2 overview](../README.md) | [Restart](README.md) | [Arguments](../arguments.md)

How a restart treats [stage 2's AdaIN](../generation/adain/README.md),
[stage 2's audio](../generation/audio.md#stage-2s-audio) and the refiner's options. This page is
the single description of AdaIN on a restart; the AdaIN guide links here.

| Restart | AdaIN and refiner options |
| --- | --- |
| Stage 2 | May change, and an unchanged restart replays the saved run's AdaIN. |
| Decode | Keeps them all as the saved run resolved them. |
| Audio | Leaves the AdaIN options out, with stage 2's other options. |

## What a stage-2 restart may change

`--adain` and its sub-options, `--refiner-audio`, `--refiner-noise`, `--refiner-steps`,
`--refiner-strength`, `--refiner-text` and the refiner's other options.

- A saved `--refiner-audio`, a draft's among them, carries into the restart as any saved option
  does, unless the restart names another.
- On a decode restart, an `--adain` or `--refiner-audio` that names what the saved run used, such
  as an AdaIN of 1 or frozen audio with a refiner, is no change.

## Replay of the saved AdaIN

A stage-2 restart with a computed stage-2 start that keeps its refine replays the calibration its
saved run used whole, as its run log records it: the target, warning level, slope, offset, region
share, floor and cap. Keeping the refine means keeping:

- the refiner, its adapter and strength, and the stage-2 schedule;
- the authored adapter settings, including `--refiner-adapter-step-strengths` and
  `--refiner-adapter-sigma-window`;
- the same active adapters as the saved stage-2 receipts: in order, by file identity (size and
  modification time), by applied strength and by target filters.

A warning names any difference between the replayed calibration and the current calibration
rules.

| The restart | AdaIN takes |
| --- | --- |
| Changes nothing | The saved run's factor, and gives its output, even where this build's rules would calibrate the refine otherwise |
| Changes other options, such as refine coherence | The saved calibration; the restart changes only what those options change |
| Gives `--adain-target` | That target, beside the saved offset and slope |
| Inherits a saved `--adain-target` | The saved target, replayed |
| Gives `--adain-target auto` | The calibrated target of the replayed refine, in place of a saved given one |
| Changes the refine | The new refine's calibration, as a first run takes it |
| Changes the adapter set, or replaces an adapter file | The current calibration's offset |

### The offset after a change

When the refine changes, the saved offset still carries over if the restart has a computed
stage-2 start and keeps the refiner, the step count, and the refine's adapter selections and timing
(the authored adapter settings and the applied adapter profile). Otherwise auto takes the new
refine's calibrated offset, with a warning that says why: the applied adapters changed, the adapter
profile changed, or the refiner or steps differ from the saved run's.

### Older run logs

- A run log whose AdaIN record lacks the calibration's numbers replays only its offset, under the
  same conditions.
- A run log without the record replays nothing.

## Measure the offset again

`--adain-offset measured`, given by the restart itself, takes the offset from the saved run's
measured final instead, the region levels' share left out, and lands within about 0.02 of its
target. It requires a restart that refines the saved run's own inputs as the saved run did:

- the saved run's own stage-1 latents and text station, by the SHA-256 its log records for them;
- every stage-2 option but the AdaIN options as the saved run resolved it, compared as a decode
  restart's locks compare them: the refiner and the files given for it, strength, schedule,
  sampler, noise level and audio, refine coherence, stage-2 adapters and sparse attention among
  the rest, and `--generate-audio`, whether stage 2 runs the audio beside the video;
- the saved run's seed and noise stream, which draw stage 2's noise, and the applied adapter
  receipts;
- each adapter keyword its stage 2 takes finding the file the saved run took;
- the files its stage 2 runs on being the ones the saved run's log records: the transformer, the
  refiner's and its text files, the upscaler and the video VAE, whose latent statistics the
  upscaler normalizes by, by their fingerprints, and each stage-2 adapter by its size and
  modification time.

When measuring is unavailable, a warning names the reason, among them a file or saved input
replaced in place or one the log records no identity for. Auto then takes the saved offset if it
still qualifies for replay, or the current calibrated offset.

- A restart never inherits its saved run's `--adain-offset`. A restart of a run made with
  `measured` replays the offset that run measured, and measures again only when it gives
  `--adain-offset measured` itself.
- A decode restart and a first run refuse `--adain-offset measured`, and so does a run beside an
  `--adain` factor, which reads no offset.

### Changed model files

- A stage-2 restart warns when a file its stage 2 reads from a Hugging Face cache snapshot, such
  as the SoL refiners `sol23` and `sol25` and their text encoders, now comes from another snapshot
  of the same repository than the saved run read. The warning names both revisions, and
  `measured` counts it as another file.
- A model loaded as a folder, as `sol23` and `sol25` are, is identified by its `config.json`
  alone: its resolved path, size and modification time. New weights written in place at the same
  path under an unchanged `config.json`, such as in a locally named folder, are not detected, and
  `measured` then reuses the offset the earlier weights measured, as if the refine were the same.
