# Adapter files, placement and records

[LTX2 overview](../README.md) | [Adapters](README.md) | [Arguments](../arguments.md#adapters)

What an adapter file may hold, how its targets are placed and reported, and what a restart checks.

## Adapter file contents

Besides LoRA pairs, an adapter file may carry the updates ComfyUI and LyCORIS write beside or
instead of them, in their standard spellings:

| Tensor | Adds to | At |
| --- | --- | --- |
| A pair's B bias: `TARGET.lora_B.bias` or `TARGET.lora_up.bias` | TARGET's bias | The pair's own scale, as PEFT applies it |
| A full difference: `TARGET.diff` or `TARGET.w_norm` | TARGET's weight, a linear layer's or a norm's; where TARGET has none, the tensor TARGET names, a scale-shift table or a bias | The entry's strength alone, with no alpha |
| A bias difference: `TARGET.diff_b` or `TARGET.b_norm` | TARGET's bias | The entry's strength alone, with no alpha |

- A difference has its tensor's shape.
- One file gives a target one operation on its weight and one update to its bias.
- A file of differences alone is an adapter, such as one that carries what a LoRA cannot, for
  loading on top of it.

### Biases the checkpoint lacks

A B bias or bias difference may also target a transformer block's feed-forward layer whose
checkpoint has no bias, as LTX-2.5's have none:

- The update adds to zeros, as diffusers applies a B bias with the LoRA's own.
- Every feed-forward layer of that stream, video or audio, then runs with a bias for the stage,
  zeros where no update lands. The other stream, and the stages whose adapters add none, run as
  before.
- ComfyUI builds LTX-2.5's feed-forward layers without biases, so it skips such updates.

## Placement and the run log

- Missing, unmapped and incompatible targets are skipped and reported.
- Generation mismatch, low coverage and no effective placement produce warnings; they do not veto
  the file.
- DoRA, LoHa, LoKr, replacements (`set_weight` and saved base parameters) and convolutional
  adapters are not supported by this ordinary path.

The run log records, for each stage:

- the source identity, scale, exclusions, selected targets and skipped reasons;
- among the selected targets, the placed B biases and differences, `bias_targets` and
  `difference_targets`, and of those the ones on biases the transformer lacks, `added_biases`,
  which the console also shows, including receipts already emitted when a later phase fails;
- for an entry with a sigma window or a list of strengths, its strength at each of the stage's
  steps, `step_strengths`, which the console shows in place of its strength.

## Restarts and weight checks

- A changed stage-2 profile is applied to the original checkpoint. Identical stage profiles reuse
  the already fused transformer.
- A stage-2 restart keeps stage 1's effective profile locked, its entries' sigma windows and lists
  of strengths among it, while allowing stage-2 strengths, windows, lists and stage-2-only entries
  to change. It opens only stage-2 sources.
- Stage 1's window, its own or the common one, is compared by its bands' values, so `0.93`,
  `1:0.93` and `0.93:1` are one window, and a run log that wrote a window low to high restarts as
  the same window. Stage 1's list is locked too.
- A decode restart opens no adapter files.
- `--check-adapter-weights` is on by default and checks active fused weights for finite values;
  `--no-check-adapter-weights` disables that value check.
