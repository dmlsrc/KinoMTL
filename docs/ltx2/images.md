# Image conditioning

[LTX2 overview](README.md) | [Arguments](arguments.md)

Add `--image` to anchor or guide the video with a still. Repeat it to supply multiple images.

```bash
kinomtl --prompt "The camera moves slowly through the scene" \
  --image start.png@first --image end.png@last \
  --frames 121 --save-all-sidecars
```

KinoMTL reads the first image in each file with its EXIF orientation, resizes it to cover the
target, and crops it to each stage's dimensions. Each stage encodes its own images.

## Position and strength

| Form | Meaning |
| --- | --- |
| `--image PATH` | Condition the first frame at strength 1. |
| `--image PATH@POS` | Place an image at `first`, `last`, or a signed frame number. |
| `--image PATH@POS:S` | Use strength S in both stages. |
| `--image PATH@POS:S1:S2` | Use separate stage-1 and stage-2 strengths. |

Strengths range from 0 to 1. Positions count from the start of the clip by default. Add
`--image-each-chunk` after an image to count from the start of each chunk instead.

| Position | Clip time | With `--image-each-chunk` |
| --- | --- | --- |
| `first` or `0` | First frame of the clip. | First frame of every chunk. |
| `last` | Last frame of the clip. For 121 frames, this is frame 120. | Last actual frame of each chunk, including a shorter final chunk. |
| Positive integer | Zero-based output frame. In an overlap, the guide goes to the chunk that first generates the frame. | Zero-based local frame, which must fit in every chunk. |
| Negative integer | Guide before the clip starts, seen by the first chunk. | Guide before the start of every chunk. |

`--image sign.png@-1` gives the first chunk a guide one frame before the clip starts. Two images
can share a position before the clip starts. An output frame allows one clip-time image, and
each-chunk guides can share any position with other records.

The member flags `--image-frame-index`, `--image-strength`, `--image-stage1-strength`,
`--image-stage2-strength`, `--image-each-chunk`, `--no-image-each-chunk`, and
`--image-attention-bias` edit the latest `--image` record. Set each member once, before the next
`--image`.

```bash
kinomtl --prompt-file prompts/scene.txt \
  --image start.png --image-stage1-strength 0.8 --image-stage2-strength 0.5
```

## First-frame behavior

| `--first-frame-mode` | Effect |
| --- | --- |
| `anchor` | Default for a clip-time image at frame 0. Its encoded image becomes the starting latent for that frame, held at the selected strength. |
| `guide` | Append the clip-time frame-0 image as conditioning tokens that guide generation. |

Other clip-time positions and each-chunk images always use appended guide tokens. For example,
`--image sign.png@0 --image-each-chunk` places a guide at every chunk's start, including when
`--first-frame-mode` is `anchor`. The [`--reference-image` shorthand](#the-reference-image) has
the same placement. The separate [`--first-frame-marker`](generation/basics.md#generated-keyframes)
controls LTX-2.5's learned marker.

## The reference image

`--reference-image sign.png` is shorthand for `--image sign.png@0 --image-each-chunk`: the still
guides every chunk at its start, including a run of one chunk. It is encoded at each stage's size
as a one-frame reference latent (`VideoConditionByReferenceLatent`).

| Flag | TOML key | Sets the shorthand record's |
| --- | --- | --- |
| `--reference-image PATH` | `reference_image` | Path |
| `--reference-image-strength` | `reference_image_strength` | Strength |
| `--reference-attention-bias` | `reference_attention_bias` | Chunk bias list: `0,0,3` applies bias 3 in the third and later chunks |

For example, `--image opening.png@0 --image pose.png@17 --reference-image sign.png` anchors the
opening frame by default, guides frame 17 toward the pose, and gives every chunk the sign for its
appearance. For separate placements, stage strengths and biases for several stills, use `--image`
records with [per-image attention bias](#per-image-attention-bias).

## Per-image attention bias

Add `--image-attention-bias 1,2` to the image whose attention you want to change. A bias adds
to the attention score from the generated video tokens to that image. On a frame-0 anchor it
targets the anchored frame's latent tokens. Positive values increase attention, negative values
reduce it, and zero applies no bias. Values range from -128 to 128. A stage that uses nonzero
bias requires dense video self-attention.

The list follows chunk order and repeats its last value for later chunks. A clip-time image
uses the value for the chunk containing it. For a run of one chunk, the first entry applies.
Set the draft and refine's image strengths separately from the bias.

### Guide each chunk with two stills on the CLI

The opening image anchors the first frame. The sign and logo guide every chunk just before
its first frame. The sign uses bias 1 in the first chunk and 2 from the second on. The logo
uses 0.5 in the first chunk and zero thereafter.

```bash
kinomtl --model ltx2 --prompt "A slow camera move past a storefront" --frames 217 --chunked \
  --image opening.png@0 \
  --image sign.png@-1:0.8:1 --image-each-chunk --image-attention-bias 1,2 \
  --image logo.png@-1 --image-each-chunk --image-attention-bias 0.5,0
```

## Configuration records

The top-level `images` key is an ordered array of tables. Set `each_chunk = true` for a
chunk-relative position and use an array of numbers for `attention_bias`. These settings give
the same image placements, strengths, and biases as the CLI example above.

```toml
model = "ltx2"
prompt = "A slow camera move past a storefront"
frames = 217
chunked = true
images = [
  { path = "opening.png", frame_index = 0 },
  { path = "sign.png", frame_index = -1, stage1_strength = 0.8, stage2_strength = 1,
    each_chunk = true, attention_bias = [1, 2] },
  { path = "logo.png", frame_index = -1, each_chunk = true, attention_bias = [0.5, 0] },
]
```

Each record requires `path`. `frame_index` defaults to `"first"`, `strength` to 1,
`each_chunk` to `false`, and `attention_bias` to an empty list. Each stage strength falls back
to `strength`. An image list in a later layer replaces the earlier list. To change an existing
record, use [indexed `--set` edits](../CONFIG.md#override-one-value).

## Save image encodings

`--save-media-conditioning` saves each stage's image encodings beside the video as
`STEM_stage1_conditioning.safetensors` and `STEM_stage2_conditioning.safetensors`.
`--save-all-sidecars` includes them for an image-conditioned run. The
[`encode-image` developer command](../development/media.md#encode-an-image) encodes one image alone.
