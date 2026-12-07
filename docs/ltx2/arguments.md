# LTX2 arguments

[LTX2 overview](README.md) | [Shared arguments](../CONFIG.md#shared-arguments)

This catalog lists every LTX2-specific option accepted by configuration, grouped by task, each
group linking to its guide. Shared output paths, logging, dry-run, and restart selection are in
[Configuration](../CONFIG.md). Every option listed here runs, but `--adain-region-saturation`,
which takes only `off` until its restore is built.

- Each row lists every flag spelling. Boolean switches have positive and negative forms.
- TOML uses the option's name with underscores, and environment variables use
  `KINOMTL_LTX2_NAME`. The image collection uses `images` and `KINOMTL_LTX2_IMAGES`, with the
  member flags listed below.
- `Unset` means no explicit value; runtime selection or sidecar policy may supply one.
- For a machine-readable description, run `kinomtl config inspect --model ltx2 --option NAME`.
  These tables describe the declarations and current support.

| Group | Options for |
| --- | --- |
| [Generation](#generation) | Prompts, images, guides, size, stages, draft and refine, AdaIN, coherence, audio and chunks |
| [VAE tiling](#vae-tiling) | The video decode's temporal tiles |
| [Output](#output) | Encoding and sidecars |
| [Model files](#model-files) | Generation, weights, decoders and performance switches |
| [Sparse attention](#sparse-attention) | Sol-Attn steps and dense layers |
| [The refiners](#the-refiners) | NVIDIA's full SoL refiners |
| [Restart](#restart) | Stages, latents and drafts |
| [Adapters](#adapters) | Adapter entries, targets and timing |
| [Layer tapes](#layer-tapes) | Recording projections for fitting adapters |

## Generation

### Prompt and text

See [running a model](../USAGE.md) and [prompt weights](generation/prompt-weights.md).

| Argument | Default | Value | What it does |
| --- | --- | --- | --- |
| `--prompt` | `""` | Text | The prompt, whitespace stripped from both ends. |
| `--prompt-file` | Unset | Path | One complete prompt from a UTF-8 file, a BOM dropped, its ends stripped. |
| `--prompt-unconditional`, `--no-prompt-unconditional` | `false` | On / off | The empty prompt, through the same encoding. |
| `--prompt-weights`, `--no-prompt-weights` | `false` | On / off | Read `(TEXT:WEIGHT)` in the prompt, the chunk prompts and a refiner's prompt as weights on their phrases' attention, `(TEXT:WEIGHT:v)` and `(TEXT:WEIGHT:a)` on one stream's. Off, parentheses are text. |
| `--text-conditioning` | Unset | Path | Use saved prompt tensors instead of encoding a prompt. |

### Images and the reference image

See [image conditioning](images.md).

| Argument | Default | Value | What it does |
| --- | --- | --- | --- |
| `--image`, `--image-frame-index`, `--image-strength`, `--image-stage1-strength`, `--image-stage2-strength` | `[]` | `PATH[@POS][:S]` or `PATH[@POS]:S1:S2` | Add an image record or edit the most recent record's position or strength. Position takes `first`, `last`, or a signed frame index. |
| `--image-each-chunk`, `--no-image-each-chunk` | Off | On / off | Set whether the latest image's position is relative to every chunk or to the whole clip. |
| `--image-attention-bias` | `[]` | Comma list of numbers from -128 to 128 | Set the latest image's bias by chunk, repeating the last value. A nonzero bias used by the run requires dense attention. |
| `--first-frame-mode` | `"anchor"` | `anchor`, `guide` | Anchor a clip-time image at frame 0 in the latent, or guide it through appended tokens. |
| `--first-frame-marker` | `"with-slots"` | `with-slots`, `always` | Mark latent frame 0 with generated slots, or in every LTX-2.5 run. |
| `--reference-image` | Unset | Path | Shorthand for an each-chunk image guide at local frame 0. See [the reference image](images.md#the-reference-image). |
| `--reference-image-strength` | `1.0` | Number from 0 to 1 | Set the shorthand image's strength. A strength of S gives its tokens a denoising mask of 1 - S. |
| `--reference-attention-bias` | `[]` | Comma list of numbers from -128 to 128 | Set the shorthand image's bias by chunk, repeating the last value. Requires `--reference-image`. A nonzero bias used by the run requires dense attention. |

### Reference video

See [reference video](generation/reference-video.md).

| Argument | Default | Value | What it does |
| --- | --- | --- | --- |
| `--reference-video` | Unset | Path | Guide SDR generation with a clip encoded at each selected stage's size. |
| `--reference-video-strength` | `1.0` | Number from 0 to 1 | Set the clip's conditioning strength. Zero disables the guide. |
| `--reference-video-fit` | `"crop"` | `crop`, `pad` | Resize to fill and center crop, or fit without upscaling and pad the bottom and right. |
| `--reference-video-filter` | `"bilinear"` | `bilinear`, `lanczos` | Select the resize filter for the SDR guide. Lanczos-3 antialiases downscales. |
| `--reference-video-stage` | `"both"` | `both`, `1`, `2` | Guide every stage that denoises video, the draft only, or the refine only. A TOML preset uses `"both"` or the integer `1` or `2`. |

### HDR

See [HDR](hdr.md).

| Argument | Default | Value | What it does |
| --- | --- | --- | --- |
| `--hdr` | Unset | `SRGB_LINEAR`, `ACESCG`, `ACESCCT` | An HDR run, and what its EXR images and EXR frames hold. Unset, SDR. |
| `--hdr-reference` | Unset | Path | With `--hdr`, convert this SDR video to HDR with the generation's SDR-to-HDR IC-LoRA, found or given with `--adapter`; see [conversions](hdr.md#sdr-to-hdr-conversions). |
| `--hdr-reference-strength` | `1.0` | Number from 0 to 1 | How strongly the reference conditions each stage: its tokens' mask is 1 - S. |
| `--hdr-reference-fit` | `"pad"` | `pad`, `crop` | KinoMTL's own: fit the reference inside the run's size without upscaling and reflect the bottom and right, or crop it to the run's aspect and resize it. |

### Frozen video and audio

See [audio for a video, video for an audio](generation/frozen-media.md).

| Argument | Default | Value | What it does |
| --- | --- | --- | --- |
| `--frozen-video` | Unset | Path | A video file to generate the audio for: its frames held as they are while one stage denoises the audio. Its frame rate is the run's, which a given `--fps` must match within 0.1%. The MP4 is its own video track with the new audio. |
| `--frozen-video-fit` | `"pad"` | `pad`, `crop` | How the frozen video fills the run's size for its encoding: fit inside it and reflect the bottom and right, or crop it to the run's aspect and resize it. The MP4 keeps the file's frames either way. |
| `--frozen-audio` | Unset | Path | An audio file to generate a video to: its sound held as it is in both stages while the video denoises, as many frames as it covers up to the frames' default unless given. The MP4 carries its own sound. |

### Size, length and seeds

See [size, length and sampling](generation/basics.md).

| Argument | Default | Value | What it does |
| --- | --- | --- | --- |
| `--width` | `1024` | Positive multiple of 32 for one stage or 64 for two | Output width in pixels. |
| `--height` | `576` | Positive multiple of 32 for one stage or 64 for two | Output height in pixels. |
| `--frames` | `121` | `8*k+1` | The frames, 8k + 1 (default 121). |
| `--duration` | Unset | Seconds greater than 0 | The length instead of the frames: the 8k + 1 frames that cover it at the frame rate. |
| `--auto-duration`, `--no-auto-duration` | `false` | On / off | LTX-2.5's duration head chooses the frames, instead of `--frames` or `--duration`. Off over a lower layer's, the frames go back to their default; see [automatic duration](generation/basics.md#automatic-duration). |
| `--auto-duration-min` | `1.0` | Seconds greater than 0 | The shortest an automatic duration takes (default 1). |
| `--auto-duration-max` | `30.0` | Seconds, at least the minimum | The longest an automatic duration takes (default 30). |
| `--fps` | `24.0` | Positive number or fraction | The frame rate, a number greater than 0 such as 24 or 23.976, or a fraction such as 24000/1001 (default 24). `STEM_config.toml` writes a rate that is not whole as its exact fraction. |
| `--seed` | `42` | Unsigned 64-bit integer | The seed, an unsigned 64-bit integer (default 42). |
| `--seeds` | Unset | Comma list of unsigned 64-bit integers | Several seeds, each its own run in turn with its seed in its outputs' names, sharing the text conditioning; one seed is `--seed`, and a restart takes one. |
| `--noise-stream` | `"mlx"` | `mlx`, `torch-mps` | Mlx (the default), MLX's keyed stream, drawn in BF16, or torch-mps, PyTorch 2.13.0's MPS stream. |
| `--generated-keyframes` | `0` | Nonnegative integer | Add LTX-2.5 keyframe slots; see [generated keyframes](generation/basics.md#generated-keyframes). |

### Stages, schedules and samplers

See [stages](generation/stages.md) and [sampling](generation/basics.md#sampling-and-noise).

| Argument | Default | Value | What it does |
| --- | --- | --- | --- |
| `--stages` | Unset | `1`, `2` | Two (the default, but for an LTX-2.5 HDR conversion's one): stage 1 at half size, the latent upscaler and stage 2 at the output size; or [one](generation/stages.md#one-stage), stage 1 alone at the output size, which `--restart-from stage-2` refines at twice that size. |
| `--stage1-sampler` | `"auto"` | `auto`, `deterministic`, `ancestral` | Auto selects ancestral when `lv-2step` drafts. Otherwise it selects deterministic for LTX-2.3 and ancestral for LTX-2.5. |
| `--stage2-sampler` | `"auto"` | `auto`, `deterministic`, `ancestral` | Stage 2's sampler, as stage 1's; at auto in a one-step refine, deterministic. |
| `--stage1-sigmas` | `[]`, the distilled schedule, or [`--draft-steps`'](adapters/draft-and-refine.md#steps) | Comma-separated levels, such as `1,0.725,0` | Stage 1's schedule: noise levels from 0 to 1, each below the one before, one more than its steps. |
| `--stage2-sigmas` | `[]`, the distilled schedule, or a [one-step refine's](generation/sol-refiners.md#starting-noise) | Comma-separated levels | Stage 2's schedule, as stage 1's; the upscaled latent is renoised to its first level. |

### Draft and refine

See [draft and refine](generation/draft-and-refine.md), [draft and refine adapters](adapters/draft-and-refine.md)
and [the refiners](#the-refiners).

| Argument | Default | Value | What it does |
| --- | --- | --- | --- |
| `--draft` | `"distilled"` | `distilled`, `sol25-adapter`, `lv-2step` | Choose the draft recipe on the run's transformer. `sol25-adapter` selects SoL and `lv-2step` selects lvladikov's video-side adapter. |
| `--draft-adapter` | `"auto"` | Known keyword, `auto`, supported size, or path | Name a [known adapter](adapters/known-adapters.md) on the distilled draft, such as `sol25` or `sol25-2gb`. For an adapter recipe or LV shortcut, choose its file with `auto`, a supported size, or a path. |
| `--draft-steps` | `8` | `8`, `4`, `2` | Choose the draft schedule. Two steps on the distilled recipe select `lv-2step` when no adapter is assigned to the draft. Use `--stage1-sigmas` to supply your own schedule. |
| `--draft-noise` | `"high"` | `high`, `upper`, `mid`, `low`, or a number in (0, 1] | Apply the selected draft adapter at or below this starting sigma. The cutoff defaults to `high` for named adapter recipes. Choose a cutoff, window, or step list. |
| `--draft-strength` | `1.0` | Finite number | Set the selected draft adapter's strength. Zero disables it for the stage. |
| `--draft-adapter-step-strengths` | Unset | Comma-separated finite numbers | Set one absolute strength per draft step for the stage's selected adapter. A TOML preset uses an array of numbers. See [adapter timing](generation/draft-and-refine.md#match-step-lists-and-sigma-windows). |
| `--draft-adapter-sigma-window` | Unset | Bands `HIGH:LOW[@S],...` | Set the selected draft adapter's strength by step-start sigma. A TOML preset uses a string. See [strength by noise level](adapters/timing.md#strength-by-noise-level). |
| `--refiner` | `"distilled"` | `distilled`, `sol23`, `sol25`, `sol25-adapter`, `lv-1step` | Choose the refine recipe. `sol23` and `sol25` load full SoL transformers. `sol25-adapter` and `lv-1step` use the run's transformer with the named adapter. |
| `--refiner-adapter` | `"auto"` | Known keyword, `auto`, supported size, or path | Name a [known adapter](adapters/known-adapters.md) on the distilled refine, such as `sol25` or `sol25-2gb`. For an adapter recipe or LV shortcut, choose its file with `auto`, a supported size, or a path. |
| `--refiner-steps` | `"auto"` | `auto`, `3`, `1` | Auto uses 3 steps for `distilled` and 1 for the other recipes. One step on `distilled` selects `lv-1step` when no adapter is assigned to the refine. An explicit 3 is also available for `sol25-adapter`. |
| `--refiner-strength` | `1.0` | Finite number | Set the selected refine adapter's strength. Zero disables it for the stage. |
| `--refiner-adapter-step-strengths` | Unset | Comma-separated finite numbers | Set one absolute strength per refine step for the stage's selected adapter. A TOML preset uses an array of numbers. See [adapter timing](generation/draft-and-refine.md#match-step-lists-and-sigma-windows). |
| `--refiner-adapter-sigma-window` | Unset | Bands `HIGH:LOW[@S],...` | Set the selected refine adapter's strength by step-start sigma. The window follows the schedule set by the recipe, `--refiner-noise`, or `--stage2-sigmas`. A TOML preset uses a string. |
| `--refiner-text` | `"auto"` | `auto`, `run` | With a refiner, its text: auto (the default), as its recipe encodes it, its generation's stock text; or run, the run's own text conditioning. See [text](generation/sol-refiners.md#text). |
| `--refiner-text-conditioning` | Unset | Path | With a refiner, a text station for the refiner's stage, in place of the text `--refiner-text` selects. |
| `--refiner-noise` | `"auto"` | `auto`, `high`, `upper`, `mid`, `low`, or a number in (0, 1] | In a one-step refine, the level its step starts from. Auto is high for sol25-adapter, lv-1step and distilled in one step, and mid for sol23 and sol25. See [starting noise](generation/sol-refiners.md#starting-noise). |
| `--refiner-audio` | `"auto"` | `auto`, `frozen`, `refined`, `isolated` | The run's audio in stage 2: frozen, stage 1's held beside the video; refined, denoised with it; or isolated, the video alone. Auto is frozen in a one-step refine and refined in the distilled three steps. See [stage 2's audio](generation/audio.md#stage-2s-audio). |

### AdaIN

See [AdaIN after the upscaler](generation/adain/README.md), [auto and the guard](generation/adain/auto.md)
and [anchored AdaIN](generation/adain/anchored.md).

| Argument | Default | Value | What it does |
| --- | --- | --- | --- |
| `--adain` | Unset: 1 | `auto`, `anchored`, or a number from 0 to 4 | Stage 2's shared push: the upscaled latent's channel levels moved toward the stage-1 latent's by this factor, past 1 an overshoot. Auto picks the factor per run that lands the final at `--adain-target`, never below 1; anchored pushes only where the stage-1 latent has persistent texture. Refused for a run of one stage. |
| `--adain-target` | `"auto"` | `auto`, or a number from 0 to 1.5 | The gauge's reading auto lands the final at, and that anchored's auto factor aims at. Auto, the refine's calibrated level, 0.6 for sol25-adapter. Refused beside a factor. |
| `--adain-offset` | `"saved"` | `saved`, `measured` | At a stage-2 restart with auto or anchored: saved, the saved run's offset and calibration, so that an unchanged restart gives its output; or measured, the offset its measured final gives, when the restart refines as the saved run did, else saved with a warning. Counts only when the restart gives it; measured is refused beside a factor and outside a stage-2 restart. See [AdaIN on a restart](restart/adain.md). |
| `--adain-spread` | `"match"` | `match`, or a number from 0 to 4 | AdaIN's spread gain, each channel's deviation scaled toward the stage-1 latent's: match, the shared push's factor, or a factor of its own, at `--adain 0` too. |
| `--adain-guard` | `"warn"` | `warn`, `retry`, `off` | When the final latent reads past the refine's warning level on the gauge: a warning; stage 2 once more at the shared push the measured final asks for; or nothing; see [the guard](generation/adain/auto.md#the-guard). |
| `--adain-region` | `0.0` | Number from 0 to 4 | AdaIN's region levels: each window's level moved toward the stage-1 latent's there, less that correction's mean over the clip; regional contrast that desaturates in proportion; 0, off. |
| `--adain-region-window` | `5` | Odd integer from 3 to 15 | With `--adain-region` above 0, the region window in tokens, square within each latent frame, about 160 pixels at 5. |
| `--adain-region-saturation` | `"off"` | `off` only | With `--adain-region` above 0, the region levels' desaturation restored after decoding: planned, and refused at `auto` or a gain until a test confirms it. |
| `--adain-detail` | `0.75` | Number from 0 to 2 | With `--adain anchored`, how far above the stage-1 latent's own level on the gauge its persistent texture is pushed. See [the options](generation/adain/anchored.md#options) for what testing showed. |
| `--adain-background` | `"draft"` | `draft`, `auto`, or a number from 0 to 4 | With `--adain anchored`, the factor of every token outside persistent texture: draft, 1, the stage-1 latent's own levels; auto, auto's factor capped at 2; or the number. Texture never sits below it. |
| `--adain-fallback` | `"auto"` | `auto`, `off` | With `--adain anchored`: auto restyles exactly as `--adain auto` does where auto is the safer start ([the fallback](generation/adain/anchored.md#the-fallback)); off applies anchored's own start always. |

### Temporal coherence

See [temporal coherence](generation/coherence.md).

| Argument | Default | Value | What it does |
| --- | --- | --- | --- |
| `--draft-coherence` | `0.0` | Number from 0 | Temporal coherence in the draft's steps, Enhance-A-Video's gain on the video self-attention: its temperature tau, 0 for off; 4 tested. |
| `--refiner-coherence` | `0.0` | Number from 0 | Temporal coherence in the refine's steps, one or three; above 0, refused for a run of one stage. |
| `--draft-coherence-sigma-window` | Unset | Bands `HIGH:LOW[@TAU],...` | With `--draft-coherence` above 0, the draft steps it applies at, by the level each starts from, in `--adapter-sigma-window`'s bands, `@TAU` a tau of the band's own; unset, every step. |
| `--refiner-coherence-sigma-window` | Unset | Bands `HIGH:LOW[@TAU],...` | With `--refiner-coherence` above 0, the refine steps it applies at, as the draft's. |
| `--coherence-frames` | `9` | `all`, or an odd integer from 3 | With temporal coherence on, the window of latent frames it measures within, about 3 s at 9; all, the whole clip. |
| `--coherence-conditions` | `"scale"` | `scale`, `keep` | With temporal coherence on, the gain on the conditioning tokens' attention output: scaled as the generated tokens', or kept as it is. |

### Audio and video streams

See [audio](generation/audio.md) and [text to audio](generation/text-to-audio.md).

| Argument | Default | Value | What it does |
| --- | --- | --- | --- |
| `--generate-audio`, `--no-generate-audio` | Unset | On / off | The audio, denoised with the video and decoded into the MP4 (default on, but off for an HDR conversion, which is video-only); off, the video is denoised alone. |
| `--generate-video`, `--no-generate-video` | Unset | On / off | KinoMTL's own: the video, denoised with the audio and decoded into the MP4 (default on); off, text to audio: the audio alone, from the prompt, in one stage on stage 1's schedule and sampler, decoded into `STEM.m4a`. |

### Chunked runs

See [chunked runs](generation/chunks.md).

| Argument | Default | Value | What it does |
| --- | --- | --- | --- |
| `--chunked`, `--no-chunked` | `false` | On / off | Generate the clip as overlapping chunks, the Lightricks reference's long-clip mode: chunks of 97 frames, each passing its last 25 to the next. Off over a lower layer's chunk layout turns it off. |
| `--chunk-frames` | Unset: 97 | `8*k+1` | A chunk's frames, the frames it carries in included; the last chunk takes what remains. Chunks the run too. |
| `--chunk-carry-frames` | Unset: 25 | `8*k+1`, at least 17, fewer than a chunk's | The frames each chunk passes to the next, whose first latent frames, video and audio, they are, held fixed. Chunks the run too. |
| `--chunk-blend-frames` | Unset: the carried frames | 0 to the carried frames | The decoded frames crossfaded where two chunks meet; 0 a cut. Chunks the run too. |
| `--chunk-decode` | `"chunks"` | `chunks`, `whole` | Decode each chunk's latents on their own, joined with the crossfade, or the chunks' joined latents as one clip. A decode restart may change it. |
| `--chunk-exposure` | `"auto"` | `auto`, `keep`, `off` | Stage 2's exposure for each later chunk's new frames: keep holds them to their start's exposure; off leaves the refine's; auto keeps, and at a restart replays the saved run's. See [exposure](generation/chunks.md#exposure). |
| `--chunk-prompts` | `[]` | Text, one prompt each time | The prompts of the chunks after the first, in order, each given whole, commas included; a chunk past them takes the last. |
| `--chunk-prompt-files` | `[]` | Path, one file each time | The same from UTF-8 files, each read as `--prompt-file` reads one; not with `--chunk-prompts`. |

### Decoder sharpening

See [video decoding](decode.md#sharpening).

| Argument | Default | Value | What it does |
| --- | --- | --- | --- |
| `--vae-sharpen` | `0.0` | 0 to 10 | The diffusion decoder's sharpening of its final stage's context, an unsharp mask's amount (default 0, off); a nonzero amount is refused with the conv decoder. Both restart stages may change it. |
| `--vae-sharpen-radius` | `2.0` | Above 0, at most 8 | The sharpening's blur radius in output pixels (default 2); alone, it sharpens nothing. |

## VAE tiling

These options set the temporal tiles of either video decoder. The diffusion decoder adds spatial
tiles itself when no temporal plan fits; see [video decoding](decode.md#tiles).

| Argument | Default | Value | What it does |
| --- | --- | --- | --- |
| `--vae-tiling` | `"auto"` | `auto`, `single`, `custom` | The video decode's temporal tiles: auto (the default: the longest that fits the memory budget), single or custom. |
| `--vae-temporal-tile-frames` | Unset | 0, or a multiple of 8 of at least 16; custom default 256 | Custom tiles' frames; selects custom. |
| `--vae-temporal-overlap-frames` | `24` | Nonnegative multiple of 8, smaller than a nonzero tile | Custom tiles' overlap; selects custom. The conv decoder takes a tile of at most twice the overlap only for a latent that fits in two tiles; see [video decoding](decode.md#temporal-tiling). |

## Output

See [output](output.md).

| Argument | Default | Value | What it does |
| --- | --- | --- | --- |
| `--encode-quality` | `0.65` | 0 to 1 | The HEVC encoder's quality. |
| `--audio-onset-trim` | `"auto"` | `auto`, `off`, or milliseconds | Auto (the default: zero the first 120 ms if it clicks), off, or a duration in milliseconds to always zero. |
| `--save-audio-sidecar`, `--no-save-audio-sidecar` | Unset | On / off | STEM.wav, the audio as a float32 WAV. |
| `--save-vae-frames`, `--no-save-vae-frames` | Unset | On / off | STEM_vae_frames/, the frames as 8-bit sRGB PNGs, which save-all leaves off. |
| `--save-hdr-heic-frames`, `--no-save-hdr-heic-frames` | Unset | On / off | STEM_heic/, an HDR run's frames as 10-bit BT.2100 PQ HEIC stills, which save-all leaves off. |
| `--save-latents`, `--no-save-latents` | Unset | On / off | STEM_stage1.safetensors and STEM.safetensors, the latents after each stage in FP16, which kinomtl-dev decode reads. |
| `--save-stage2-start`, `--no-save-stage2-start` | Unset | On / off | Save `STEM_stage2_upscaled.safetensors` before AdaIN and `STEM_stage2_start.safetensors` before conditioning and noise. Follows `--save-all-sidecars`. A supplied start writes only the start file. |
| `--decode-intermediates` | `off` | `off`, `video`, `frames`, `both` | Decode the draft, the spatial upscale when computed, and the start actually passed to stage 2 into `STEM_intermediates/`. Write silent HEVC MP4s, frame directories (PNG for SDR, EXR for HDR), or both. |
| `--save-media-conditioning`, `--no-save-media-conditioning` | Unset | On / off | Save `STEM_stage1_conditioning.safetensors` and `STEM_stage2_conditioning.safetensors` for stages that encode images or reference clips. |
| `--save-text-conditioning`, `--no-save-text-conditioning` | Unset | On / off | STEM_text.safetensors, the prompt's encoding, a text station; for a run from a prompt. |
| `--save-frames`, `--no-save-frames` | Unset | On / off | STEM_frames.safetensors, the decoded frames as F16 [F, H, W, 3] on the decoder's [-1, 1] scale, unclamped, which save-all leaves off. |
| `--save-all-sidecars`, `--no-save-all-sidecars` | `false` | On / off | Enable applicable named sidecars. Frame exports and intermediate previews have separate switches. |

## Model files

See [model files](downloads/README.md) and [performance and memory](performance.md).

| Argument | Default | Value | What it does |
| --- | --- | --- | --- |
| `--model-generation` | `"2.5"` | `2.3`, `2.5` | 2.3 or 2.5 (default: the named transformer's, otherwise 2.5). |
| `--weights-path` | Unset | Path | An LTX-2.5 pack directory or an LTX-2.3 checkpoint, BF16 or [FP8](downloads/optional.md#fp8-transformer-files). LTX-2.5's transformer file is refused here: name it with `--transformer-path`. |
| `--gemma-variant` | `"qat"` | `qat`, `plain` | LTX-2.3's Gemma 3 when no folder is named: qat (the default), the QAT-unquantized release LTX-2.3 pairs, or plain, google/gemma-3-12b-it. |
| `--spatial-upscaler-path` | Unset | Path | The spatial x2 upscaler file. |
| `--transformer-path` | Unset | Path | The transformer: a native file, BF16 or [FP8](downloads/optional.md#fp8-transformer-files), or a [Diffusers transformer folder](downloads/locations.md#diffusers-transformer-folders) of either generation. |
| `--text-encoder-path` | Unset | Path | The text encoder: LTX-2.5's Gemma 4 file, or LTX-2.3's Gemma 3 folder, with tokenizer.json and the model's safetensors. |
| `--video-vae` | `"conv"` | `conv`, `diffusion` | The video decoder: conv (the default), the generation's convolutional VAE, or diffusion, [LTX-2.5's one-step diffusion decoder](decode.md#the-diffusion-decoder), which decodes either generation from LTX-2.5's `vae/ltx-2.5-video-vae-bf16.safetensors`. Both restart stages may change it; setting it drops a `--video-vae-path` from an earlier layer, such as a saved run's. |
| `--video-vae-path` | Unset | Path | The video VAE file, which must hold the decoder `--video-vae` selects; it is checked before the run. Unset, the conv decoder's file comes from the generation's pack or checkpoint and the diffusion decoder's from [LTX-2.5's files](downloads/optional.md#the-diffusion-video-decoder). |
| `--audio-vae-path` | Unset | Path | The audio VAE file. |
| `--duration-head-path` | Unset | Path | LTX-2.5's duration head file, which an automatic duration runs. |
| `--refiner-path` | Unset | Path | With a refiner, its transformer, a native checkpoint or a Diffusers transformer folder of the refiner's generation; unset, `transformer/` in the cached main snapshot of [its repository](downloads/optional.md#the-sol-refiners). |
| `--rank26` | `"all"` | `off`, `feed-forward`, `projections`, `all` | Select video feed-forward and attention products; see [performance](performance.md). |
| `--stream-transformer`, `--no-stream-transformer` | `false` | On / off | Bind every transformer block in every step instead of keeping all 48, for about 34 GB less memory and a read of the transformer file each step; see [performance](performance.md#stream-the-transformer). |

## Sparse attention

Sol-Attn in place of chosen steps' video self-attention; see
[sparse video attention](sparse-attention.md).

| Argument | Default | Value | What it does |
| --- | --- | --- | --- |
| `--stage1-sparse-attention` | `"dense"` | `dense`; one tau; a tau or `dense` a step; `STEPS=TAU` items | Stage 1's schedule: each step's tau, or dense. |
| `--stage2-sparse-attention` | `"dense"` | As stage 1's, or `auto` | Stage 2's schedule; `auto` is taus 1, 1.25 and 1.5 on the distilled three steps. |
| `--stage1-dense-layers` | `"0"` | Blocks 0 to 47 and ranges, such as `0,46-47`, or `none` | The blocks that stay dense on stage 1's sparse steps. |
| `--stage2-dense-layers` | `"0"` | As stage 1's | The blocks that stay dense on stage 2's sparse steps. |
| `--sparse-attention-refinement` | `"routing"` | `off`, `routing`, `first-order`, `all` | What every sparse step of both stages refines. |

## The refiners

`--refiner sol23` and `--refiner sol25` run stage 2 with a full NVIDIA SoL transformer, on an
LTX-2.3 or an LTX-2.5 run. Their files, text, schedule, audio, supported runs and records are in
[SoL refiners](generation/sol-refiners.md).

| Refiner | Generation | Options that shape it |
| --- | --- | --- |
| `sol23` | LTX-2.3 | `--refiner-path`, `--refiner-text`, `--refiner-text-conditioning`, `--refiner-noise`, `--refiner-audio` |
| `sol25` | LTX-2.5 | The same |

`--refiner sol25-adapter` uses the run's transformer with the SoL adapter, and defaults to one
step. `--refiner-adapter sol25` selects the same adapter on the distilled recipe, which defaults
to three steps. See [draft and refine adapters](adapters/draft-and-refine.md).

## Restart

See [restarts](restart/README.md).

| Argument | Default | Value | What it does |
| --- | --- | --- | --- |
| `--restart-from` | `"decode"` | `decode`, `stage-2`, `audio`, `video` | Decode (the default), from the final latents; stage-2, from the stage-1 latents and the text station; audio or video, one stream of the final latents held while the run generates the other again; see [choose a stage](restart/README.md#choose-a-stage). |
| `--latent-stage` | Unset | `stage-1`, `stage-2` | The latents a decode restart reads: stage-2's, the default, or stage-1's, decoded at half size. |
| `--stage2-start` | `auto` | `auto` / path | With `--restart-from stage-2`, supply the video latent to refine. A restart inherits a previously supplied start. Explicit `auto` computes it again. |
| `--restart-latents` | Unset | Path | A latent station to read in place of the run's own. |
| `--stop-after` | `"decode"` | `decode`, `stage-1` | Decode (the default), the whole run, or stage-1: a [draft](generation/stages.md#drafts), stage 1 alone with its video at half size, saving the stage-1 latents, the text station and the run log that `--restart-from stage-2` finishes it from. |

## Adapters

KinoMTL applies ordinary two-dimensional LoRA adapters to compatible transformer weights, each
entry at its own strength in each stage. See [adapters](adapters/README.md) for a complete
generation command, strengths, targets, known adapters, the distilled adapter, the draft's and the
refine's adapters, file contents, placement reports and restarts.

| Argument | Default | Meaning |
| --- | --- | --- |
| `--adapter` | No adapters | Append a path, or a [known adapter's](adapters/known-adapters.md) keyword such as `sol25` or `lv-2step`, optionally with strength shorthand; a token with a `/` or a `.` is a path. |
| `--adapter-strength` | `1.0` | The latest entry's common strength. |
| `--adapter-stage1-strength`, `--adapter-stage2-strength` | Common strength | Replace the latest entry's strength in that stage. |
| `--adapter-exclude` | No exclusions | Comma-separated target terms the latest entry leaves out, such as `attn1.gate` or `to_v@40-47`; see [selecting targets](adapters/targets.md). |
| `--adapter-include` | Every target | Comma-separated target terms the latest entry applies to alone, less its exclusions, such as `attn1@0-15`; see [selecting targets](adapters/targets.md). |
| `--adapter-sigma-window` | Every level | The noise levels the latest entry applies at, step by step: comma-separated bands `HIGH:LOW`, their ends in either order, or `LOW` for 1 down to it, either followed by `@S`, such as `0.909375:0`; see [strength by noise level](adapters/timing.md#strength-by-noise-level). |
| `--adapter-stage1-sigma-window`, `--adapter-stage2-sigma-window` | Common window | Replace the latest entry's window in that stage. |
| `--adapter-stage1-steps`, `--adapter-stage2-steps` | The stage's window | The latest entry's strength at each of that stage's steps, comma-separated in the schedule's order, such as `0,0,1,1` for the four-step draft's last two. Replaces the common window there; refused beside the stage's own window. See [strength by step](adapters/timing.md#strength-by-step). |
| `--adapter-distilled` | `false` | `true` makes the latest entry Lightricks' distilled adapter, or, with no `--adapter` before it, starts one whose file KinoMTL finds. Without an `--adapter`, it edits a configuration file's adapters; see [the distilled adapter](adapters/distilled.md). |
| `--no-adapter-distilled` | | `--adapter-distilled false`. |

`--adapter PATH.safetensors:S` sets an entry's common strength and `--adapter PATH.safetensors:S1:S2`
its stage-1 and stage-2 strengths; the other modifiers apply to the latest `--adapter`.

## Layer tapes

A record of what one step's video projections read, for fitting adapters offline; see
[layer tapes](adapters/layer-tapes.md).

| Argument | Default | Value | What it does |
| --- | --- | --- | --- |
| `--layer-tap` | Unset | Existing directory | Tape the run's first step that denoises the video into it; needs `--rank26 off` or `projections` and one seed. A restart does not inherit it. |
| `--layer-tap-rows` | `2048` | Integer from 1 | The video tokens the tape samples, one from each of as many equal spans. |
