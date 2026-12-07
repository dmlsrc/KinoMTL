# Prompt weights

[LTX2 overview](../README.md) | [Generating video](README.md) | [Arguments](../arguments.md)

`--prompt-weights` reads a phrase written `(TEXT:WEIGHT)` in a prompt as TEXT, weighted by WEIGHT.
Off, the default, a prompt is encoded as it is written, parentheses and all.

```bash
kinomtl --model ltx2 --model-generation 2.5 --prompt-weights \
  --prompt "A man reads a newspaper on a park bench. A (small yellow bird:3) is perched on the back of the bench." \
  --width 768 --height 448 --frames 97 --seed 11 --output-dir renders
```

## What a weight does

In every block and step, both streams' text attention adds WEIGHT to the logits of the context rows
that TEXT's tokens fill, for every token.

- A weight is in natural-log units, as the reference image's bias is: `(small yellow bird:3)`
  multiplies the phrase's share of the attention by e^3 before the softmax shares it out again.
- A negative weight lowers it.

## Syntax

| Form | Weights |
| --- | --- |
| `(TEXT:WEIGHT)` | Both streams' text attention |
| `(TEXT:WEIGHT:v)` | The video's text attention alone |
| `(TEXT:WEIGHT:a)` | The audio's text attention alone |

A phrase weights what it looks like and what it sounds like, which can differ: "crow" is a bird
and a rooster's call, and `(black crow:3:v)` weights the bird alone.

- A weight is a decimal number with an optional sign, as 3, -4, +1.5 or .5, at most 128 either
  way.
- White space around the phrase, the weight and the stream is dropped.
- Parentheses whose text does not end in a colon and a weight stay text, and weighted phrases do
  not nest.
- A phrase weights every token it touches, so one that starts or ends inside a word weights the
  whole word.

## Where weights apply

- The chunk prompts and a refiner's own prompt are read the same way.
- A text station keeps each prompt's weights, each stream's, beside its encodings. A run applies
  them only with `--prompt-weights`; a run without it leaves them out, with a warning.
- The console lists each phrase's context rows once the prompt is encoded, and the run log records
  them.

## What to expect

- A weight reaches every token of the clip. A strong one spreads its phrase to whatever resembles
  it: at +4, "small yellow bird" also turned the pigeons on a path into yellow birds.
- The text encoder reads left to right, so the words after a phrase still carry it: -4 on "small
  yellow bird" took the bird's color but left the bird, and -4 on its whole sentence removed it.
- A weight holds for the whole clip, and like any change to the prompt, it changes other details at
  the same seed.
