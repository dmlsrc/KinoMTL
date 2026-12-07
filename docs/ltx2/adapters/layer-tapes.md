# Layer tapes

[LTX2 overview](../README.md) | [Adapters](README.md) | [Arguments](../arguments.md#adapters)

`--layer-tap DIR` records what the video projections of the run's first step that denoises the
video read, block by block, for fitting an adapter to another transformer's outputs offline.

- DIR must exist and hold no tape.
- Each tap holds the same `--layer-tap-rows` sampled video tokens (default 2048), one from each of
  as many equal spans of the tokens. `a2_ctx` holds every context row instead.

## Taps

| Tap | Rows | What reads it |
| --- | --- | --- |
| `a1_in` | Sampled tokens | The self-attention's queries, keys, values and gate logits |
| `a1_out` | Sampled tokens | The self-attention's output projection: the head-gated attention |
| `a2_q` | Sampled tokens | The text attention's queries and gate logits |
| `a2_ctx` | Every context row | The text attention's keys and values: the modulated context |
| `a2_out` | Sampled tokens | The text attention's output projection |
| `ff_in` | Sampled tokens | The feed-forward's up projection |
| `ff_h` | Sampled tokens | The feed-forward's down projection: the GELU of the up projection |
| `out_in` | Sampled tokens | The output head's projection; listed after the blocks, under block 48 |

## Files

| File | Holds |
| --- | --- |
| `rows.tsv` | Each sampled token by its slot |
| `taps.tsv` | Each tap's block, name, rows, width, dtype (`f2`, FP16) and byte offset, block by block in the taps table's order |
| `taps.bin` | The rows themselves, row-major in that order |
| `taps.done` | Its bytes, once the step has completed |

A stage-2 restart tapes its refine step, the run's only video step.

## Requirements and limits

- The tap reads the feed-forward's hidden rows, which only its dense products hold for every token,
  so it needs `--rank26 off` or `--rank26 projections`. The rank-26 attention projections are
  unaffected.
- It needs one timestep for every video token, so a step with image conditions is refused, as are
  text to audio, a frozen video and a decode restart, which denoise no video.
- A tape is one run's, so several seeds are refused before the first runs; tape each seed in a run
  of its own.
- A restart does not inherit the tape.
- Taping waits for each block before the next, and does not change the run's results.
