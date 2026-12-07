# Text encoding

[KinoMTL](../../README.md) | [Development](README.md) | [Developer commands](commands.md)

`tokenize`, `gemma` and `text` run a prompt's encoding in parts: its token IDs, Gemma's hidden
states, and the text-conditioning station that `kinomtl --text-conditioning` reads. `duration`
runs LTX-2.5's duration head on such a station. Prompt-taking commands use the
[shared prompt rules](../USAGE.md#give-a-prompt).

## Tokenize a prompt

```bash
kinomtl-dev tokenize SOURCE --prompt TEXT
```

- It prints IDs.
- `SOURCE` may be a Gemma 4 file, a Gemma directory, or a `tokenizer.json`.
- It derives a SentencePiece BPE model in memory, prepends BOS, and truncates to `--max-length` IDs
  (default 1024).
- With `tokenize SOURCE INPUT OUTPUT`, each U8 `prompt_NAME` tensor supplies UTF-8 bytes and gets an
  I32 `ids_NAME` output tensor.

## Run Gemma

`gemma GEMMA OUTPUT` runs Gemma 4 from its file; `--model-generation 2.3` selects Gemma 3 from a
directory.

- Give a prompt or `--input` containing I32 `ids`.
- Full-forward output includes `ids` and `states`, `[49, tokens, 3840]`: scaled embedding, layers 0
  through 46, and final norm.
- `--layers LIST` instead runs selected layers from input `state_NN` into `layer_NN`.
- Gemma hidden states default to FP32. Gemma 4 supports `--hidden-states f16` for diagnostics;
  Gemma 3's residual stream exceeds FP16 range.

## Create a text-conditioning station

`text GEMMA TRANSFORMER OUTPUT` encodes a prompt through the generation's Gemma, feature
projection, and connectors. It writes a text station usable by `kinomtl --text-conditioning`.

- `TRANSFORMER` is a native file that holds the connectors, an LTX-2.3 checkpoint or LTX-2.5's
  transformer file; a Diffusers transformer folder, which holds none, is refused.
- `--hidden-states f16` selects FP16 residual streams instead of the default FP32.

### Inputs

With `--input`, it can start from Gemma `states` or saved projections:

| Start from | Tensors |
| --- | --- |
| Gemma states | `states`, `[49, tokens, 3840]` |
| Saved projections | `video_projection`, `[tokens, 4096]`, and `audio_projection`, `[tokens, 2048]` |

Projection inputs may be F32, F16, or BF16, with an optional leading axis of 1.

### Output

| Tensor | Type and shape |
| --- | --- |
| `video_encoding` | F16 `[1, 1024, 4096]` |
| `audio_encoding` | F16 `[1, 1024, 2048]` |
| `attention_mask` | I32 `[1, 1024]`, with every row valid |

- Starting from states also saves F32 projections.
- Metadata identifies the artifact, prompt, and producer, the generation of `TRANSFORMER`'s
  connectors as `generation`, and `GEMMA` as `text_encoder`.

## Predict a duration

`duration HEAD` runs the duration head in `HEAD`, such as LTX-2.5's
`model_patches/ltx-2.5-duration-head-bf16.safetensors`, on a text station's encodings, as an
[automatic duration](../ltx2/generation/basics.md#automatic-duration) does:

```bash
kinomtl-dev duration --input STATION HEAD
```

| Option | What it does |
| --- | --- |
| `--input STATION` | The text station to predict for: its `video_encoding` `[1, rows, video width]` and `audio_encoding` `[1, rows, audio width]`, of any generation, as `generate`'s text conditioning or `text` writes it |
| `--oracle` | The oracle streams instead of a station: 7 rows of sin(0.007 i) and 5 of cos(0.011 i) over their elements in order, each rounded to BF16, on which PyTorch's BF16 head gives 3.078125 s |
| `--fps RATE` | The frame rate, such as 24 (the default) or 24000/1001 |
| `--auto-duration-min SECONDS` | The lower bound (default 1) |
| `--auto-duration-max SECONDS` | The upper bound (default 30) |

- Give `--input` or `--oracle`, one of them.
- It prints the rows it read, video and audio; the head's log of the seconds; the seconds; and the
  frames at `--fps` within the bounds, with their `clamped` and `outside_bounds` flags.
