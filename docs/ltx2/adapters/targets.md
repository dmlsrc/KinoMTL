# Selecting targets

[LTX2 overview](../README.md) | [Adapters](README.md) | [Arguments](../arguments.md#adapters)

A target is one weight an adapter changes. `--adapter-include` and `--adapter-exclude` choose which
of an entry's targets it applies to, in every stage the entry runs in.

```text
--adapter sol.safetensors:1:0 --adapter-exclude attn1.gate
--adapter sol.safetensors:1:0 --adapter-include attn1@0-15
--adapter style.safetensors --adapter-include attn1,ff --adapter-exclude to_v@40-47
```

The first applies everything but the self-attention gates, the second only the self-attention of
blocks 0 to 15, and the third the self-attention and feed-forward layers, less the value
projections of blocks 40 to 47.

## Rules

- An entry applies the targets an include term matches, or all of them when it has none, less the
  targets an exclude term matches.
- An exclude term wins over an include term on the same target.
- Each takes terms separated by commas, once per entry. In a configuration file they are `include`
  and `exclude`, arrays of the same terms.
- A term with blocks never matches a target outside the blocks.
- Refused where given: an unknown category, an empty name, a block above 47, or a range that runs
  backwards. A term that matches no target of the file is a warning.
- A restart locks stage 1's terms in one spelling each, its names in order and its blocks merged,
  so `attn1.gate@0-7` and `gate.attn1@4-7+0-3` are the same term.

## Terms

| Term | Matches | Example |
| --- | --- | --- |
| `NAME` | Every target that carries the category | `gate` |
| `NAME.NAME` | The targets that carry every named category at once | `attn1.gate`, `attn2.to_v` |
| `TERM@BLOCKS` | The term, only in those blocks: numbers or ranges from 0 to 47, joined by `+` | `attn1@0-15`, `attn1.gate@0-7+40-47` |
| `@BLOCKS` | Every target of those blocks | `@0-23` |

## Categories

Every target carries several categories at once: its branch, its kind, where it sits, the block
module and projection it belongs to, and any modulation and group names below.

| Category | Targets | What they do |
| --- | --- | --- |
| `video` | The video branch | Every video-side weight: attention, feed-forward and modulation |
| `audio` | The audio branch | The same for the audio stream |
| `cross` | `audio_to_video_attn` and `video_to_audio_attn` | The two streams reading each other |
| `attn` | `to_q`, `to_k`, `to_v` and `to_out` of every attention | The attention projections, without the gates |
| `gate` | `to_gate_logits` of every attention: a linear layer of its own, one output per head | Per-head output gates: 2 x sigmoid of the gate scales each head's output, token by token, before `to_out` |
| `ff` | Every feed-forward layer, video and audio | Per-token processing after attention |
| `attn1` | Video self-attention in each block | Video tokens attending to one another across space and time: layout, motion and consistency from frame to frame |
| `attn2` | Video text attention in each block | Video tokens reading the prompt |
| `audio_attn1` | Audio self-attention in each block | Audio tokens attending to one another |
| `audio_attn2` | Audio text attention in each block | Audio tokens reading the prompt |
| `audio_to_video_attn` | Queries from video, keys and values from audio | The picture following the sound |
| `video_to_audio_attn` | Queries from audio, keys and values from video | The sound following the picture |
| `audio_ff` | The audio feed-forward layers | Per-token processing on the audio side |
| `blocks` | Every target inside the 48 transformer blocks | Everything but `global` |
| `global` | Every target outside the blocks | The modulation networks and the input and output projections |
| `to_q`, `to_k` | Query and key projections of every attention | Where each token looks |
| `to_v`, `to_out` | Value and output projections of every attention | What attention carries back |
| `to_gate_logits` | Gate projections of every attention | The same targets as `gate` |
| `project_in`, `project_out` | The two linear layers of every feed-forward | Its expansion and its contraction |
| `patchify_proj`, `proj_out` | The input and output projections, video and audio | From latent channels into the model and back out |
| `adaln` | Every adaptive-norm modulation network | Turning the noise level into each block's scale, shift and gate, and into the prompt and audio-video modulation |
| `prompt_adaln` | The prompt modulation networks, video and audio | Turning the noise level into a scale and shift for the prompt as the text attention reads it |
| `scale_shift` | Weights with `scale_shift` in their names | The learned scale and shift tables added to the modulation, and the audio-video scale-shift networks |
| `prompt_scale_shift` | The prompt modulation networks and their tables | As `prompt_adaln`, plus the prompt scale and shift tables |
| `gate_adaln` | The audio-video gate modulation | How much of each stream's attention to the other is let through |
| `av_ca` | The audio-video attention modulation | Its scale, shift and gate networks |
| `cross_control` | `adaln`, `attn2`, `audio_attn2` and `cross` | Everything that brings in a condition: the prompt, the noise level and the other stream |
| `distill_control` | `cross`, `gate` and every modulation category | All but the self-attention, text-attention and feed-forward projections |

`ff` is both a kind and the video feed-forward's module name, so `ff` matches the audio
feed-forward as well. `audio_ff` names the audio side alone, and `video.ff` the video side.

## Records

The run log's adapter records give:

- each entry's terms as given, `include` and `exclude`;
- the targets the terms keep, per category in `target_categories` and per block in
  `target_blocks`;
- the ones they leave out, under `skipped_reasons`, as `excluded` and `not_included`.

Structural coverage counts the targets left out, but the low-coverage warning considers only the
ones the terms keep.
