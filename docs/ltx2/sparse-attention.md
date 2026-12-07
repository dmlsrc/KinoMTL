# Sparse video attention

[LTX2 overview](README.md) | [Arguments](arguments.md#sparse-attention)

Video self-attention grows with the square of the video's token count; on long or large clips it
takes most of each step. `--stage1-sparse-attention` and `--stage2-sparse-attention` replace it on
chosen steps with Sol-Attn, the training-free approximation from NVIDIA's Sana Sol-Engine. It
changes the output, so both stages are dense by default.

```bash
# Sol-Engine's published stage-2 schedule
kinomtl --model ltx2 --prompt "A quiet coastal sunrise, cinematic light" \
  --stage2-sparse-attention auto

# The last four stage-1 steps too, with the first and last blocks kept dense
kinomtl --model ltx2 --prompt "A quiet coastal sunrise, cinematic light" \
  --stage1-sparse-attention 5-8=1.5 --stage2-sparse-attention 1.25 \
  --stage1-dense-layers 0,47 --stage2-dense-layers 0,47
```

## How a sparse step works

- It takes the video's tokens in 64-token blocks along a three-dimensional Morton curve over the
  stage's latent grid, with appended conditioning tokens after the grid.
- Each query block scores every key block by its mean query against the key block's mean key, and
  computes exactly the blocks scoring above the row's mean plus tau standard deviations, along with
  itself and its two neighbors.
- Every other key block enters the same softmax through its mean key, weighted by its token count,
  and its mean value.
- A larger tau computes fewer blocks exactly: faster, and further from dense attention.
- Text, audio, and audio-video attention stay dense.

## Schedules

| Schedule | Meaning |
| --- | --- |
| `dense` | Every step dense (the default) |
| `auto` | Stage 2 only: taus 1, 1.25 and 1.5 on its three steps |
| `1.5` | Every step at tau 1.5 |
| `1,1.25,1.5` | One tau a step; the count must match the stage's steps |
| `dense,1,1.5` | The first step dense, then taus 1 and 1.5 |
| `5-8=1.5` | Steps 5 to 8, counted from 1, at tau 1.5; the others dense |
| `2=1,4-5=0.75` | Several ranges, which must not overlap |

- The stages run 8 and 3 steps unless `--stage1-sigmas` or `--stage2-sigmas` gives another
  schedule. A schedule that does not fit its stage is refused before anything loads.
- `auto` needs the three-step stage 2.

## Dense layers

`--stage1-dense-layers` and `--stage2-dense-layers` keep transformer blocks dense on the stage's
sparse steps, as numbers and ranges from 0 to 47, such as `0,46-47`, or `none`. Both default to
block 0, which the approximation moves the most.

## Refinement

`--sparse-attention-refinement` changes what every sparse step of both stages computes:

| Value | Effect |
| --- | --- |
| `routing` | The default: as many exactly computed key blocks, chosen by estimated error |
| `off` | Sol-Attn as published |
| `first-order` | A first-order correction for the blocks left to their mean key and value |
| `all` | Both |

- **`routing`** keeps the number of key blocks each query block computes exactly and chooses them
  differently: for every fourth query of the block it estimates the weight error each key block's
  mean key would leave, from the block's mean key and per-dimension key variance (OpenAttention,
  arXiv 2610.30951), and computes the blocks with the largest error summed over those queries.
- **`first-order`** adds PISA's first-order term (arXiv 2602.01077) for each block left to its mean
  key and value, with one shared matrix per head.

## Restarts and records

- A stage-2 restart can change stage 2's schedule and dense layers but not stage 1's, and the
  refinement only when stage 1 ran dense. A decode restart changes neither stage's. See
  [sparse attention on a restart](restart/settings.md#sparse-attention).
- The run log records each sparse stage's taus, dense layers, and refinement in its generation
  receipt.
