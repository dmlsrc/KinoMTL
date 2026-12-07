# Output files

[LTX2 overview](README.md) | [Arguments](arguments.md#output)

What a run writes: the video or audio file, its sidecars, and the run record.

| Run | Writes |
| --- | --- |
| SDR | An HEVC Main 10 MP4: BT.709, 10-bit video-range 4:2:0, with left-sited chroma |
| [HDR](hdr.md) | BT.2100 HLG in BT.2020, with its frames as EXRs in `STEM_exr/` and, on request, as PQ HEIC stills in `STEM_heic/` |
| [Text to audio](generation/text-to-audio.md) | `STEM.m4a` in place of the MP4 |

- `--encode-quality` ranges from 0 to 1 and defaults to 0.65.
- Audio is optional 48 kHz stereo, encoded as Apple Lossless with a 24-bit hint.
- AAC, output super-resolution, and frame-rate conversion are not implemented.

## Text-to-audio files

- `STEM.m4a` holds the same Apple Lossless track alone, in an MPEG-4 audio file whose movie counts
  in the sample rate, so it lasts exactly as long as its samples.
- An exact `--output` names the file the run writes: it ends in `.m4a` for a text-to-audio run and
  in `.mp4` for any other, and each is refused for the other kind of run.
- A generated name's default prefix is `ltxGG_audio_F_sSEED`, such as `ltx25_audio_121_s7`, with no
  size.

## Names and partial files

- [Output naming](../USAGE.md#choose-output-names) determines `STEM` below.
- The video and each sidecar appear at their final paths only after that output is complete.
- The temporary name is `NAME.partial-HEX`, or `NAME.partial-HEX.mp4` when replacing the soundtrack
  of a frozen video.
- The PNG sequence uses a temporary directory. A run that fails or stops while writing PNGs keeps
  that directory with the frames already written.

## Sidecars

| Option | Output | Use |
| --- | --- | --- |
| `--save-latents` | `STEM_stage1.safetensors`, `STEM.safetensors` | FP16 latent stations after each stage, including metadata and noise positions; restart or decode again. A text-to-audio run's `STEM.safetensors` holds the audio latent alone. |
| `--save-text-conditioning` | `STEM_text.safetensors` | Prompt tensors for a run that encodes a prompt; reuse without encoding it again. |
| `--save-media-conditioning` | `STEM_stage1_conditioning.safetensors`, `STEM_stage2_conditioning.safetensors` | Image and reference clip latents for stages that encode them. For a chunked run with a clip guide, the sidecar holds the full guide encoding for the stage. |
| `--save-audio-sidecar` | `STEM.wav` | Float32 audio from the same PCM used for the MP4 track, or for a text-to-audio run's M4A. |
| `--save-run-log` | `STEM_run.json` | Configuration, measurements, model fingerprints, station hashes, and output records; the entry point for a restart. |
| `--save-console-log` | `STEM_console.log` | The command, console output, and detailed DEBUG report. |
| `--save-effective-config` | `STEM_config.toml` | Settings the run actually used; read back with `--config` and new output choices. |
| `--save-vae-frames` | `STEM_vae_frames/` | Decoded frames as 8-bit sRGB PNGs with `manifest.json`; not in an HDR run. |
| `--save-hdr-heic-frames` | `STEM_heic/` | An HDR run's frames as 10-bit BT.2100 PQ HEIC stills with `manifest.json`. |
| `--save-frames` | `STEM_frames.safetensors` | `frames`, FP16 `[F, H, W, 3]` on the decoder's `[-1, 1]` scale, unclamped, for numerical comparisons; its metadata names the decoder that made them. |

- Optional sidecar switches default off.
- `--save-all-sidecars` enables the named sidecars except the PNG sequence and the frames file. Use
  a negative switch to opt out, such as `--no-save-audio-sidecar`.
- A sidecar is written only when its stage produces that data.

```bash
kinomtl --prompt-file prompts/scene.txt --output renders/scene.mp4 \
  --save-all-sidecars --save-vae-frames
```

## Run record

`STEM_run.json` uses `kinomtl.run.v4`, in standard JSON, readable UTF-8 and finite numbers. Byte
strings that are not UTF-8 use the [reserved byte representation](../USAGE.md#paths-and-text).
Restart older log formats with the build that wrote them.

### What it holds

| Part | Holds |
| --- | --- |
| `configuration` | The prepared restart settings, flat, a chunked run's `chunk_exposure` among them as the run resolved it. Every record of the run holds it, an interrupted or failed one's too. |
| Effective configuration and outputs | The effective configuration, and the planned and written outputs |
| Identities | Model fingerprints and station SHA-256 hashes |
| Generation receipt | Seeds, noise streams, samplers, noise levels and where they came from, a refiner's noise preset, each stage's sparse attention, the stages and the stage whose latents the video decodes, and shapes |
| `timings`, `memory`, `report` | Phase measurements, and the same structured report the console shows |

### The video decoder

Its `video_decoder` block records the decoder: its `kind`, `conv` or `diffusion`, and for the
[diffusion decoder](decode.md#the-diffusion-decoder):

- `noise_seed`, `noise_backend` and `noise_compatibility_profile`;
- `sharpen` and `sharpen_radius_pixels`;
- the `tile_plan` it decoded with: tile and overlap frames and pixels, and the tiles along time,
  rows and columns;
- `noise_end_state`, where its noise stream stopped.

The last two are null when no video was decoded. A text-to-audio run records its M4A as the output
`audio`, and its `video_decoder` and `video_shape` are null.

### Conditioning

- **HDR:** an HDR run's receipt adds an `hdr` block: what its EXRs hold, its working signal and its
  recipe, with an HDR conversion's IC-LoRA, strengths, scene embedding and position-rate cap. A
  conversion's `hdr_reference_conditioning` lists each stage's reference tokens.
- **[Images](images.md):** `generation.image_conditioning` records each image's position, scope,
  stage strengths, and bias list. Each record's `placements` show the stage, local frame,
  zero-based chunk in a chunked run, whether it anchored the frame, and the strength and bias
  selected for that placement.
- **[SDR clip guide](generation/reference-video.md):**
  `generation.reference_video_conditioning` records the file, strength, fit, latent shape, and
  token counts for each guided stage and, in a chunked run, each guided chunk.
  `generation.components.reference_video` records the path and fingerprint of the clip used, and
  `generation.components.reference_video_encoder` identifies the encoder checkpoint.
  `report.reference_seconds` records the time spent encoding the guide.

### AdaIN

- `report.adain` holds stage 2's AdaIN restyle, for a run that restyles or reads the gauge: its
  factor and statistics, the overdrive gauge's readings and the guard's outcome. The start's
  `adain` holds the options and calibration it took.
- An anchored run's `report.adain.anchored` holds:
  - its options as they resolved;
  - its `decision`: `pushed`, `fallback` with its `fallback_reason` (`floor` or `forecast`),
    `flat` or `background`;
  - auto's factor and limit;
  - for a texture map, the texture's factor, the gate's mean, and the shares of tokens it opens at
    all and at full weight (`gate_share`, `gate_full_share`);
  - for a start of anchored's own, its reading (`anchored_start`) and `forecast`;
  - the mean factor and the maps' GPU time.
- Its start's `adain.anchored` holds the options and the SHA-256 of the texture estimate's source.
- A run that only reads the gauge measures the channel means alone, so it reads a stage-1 latent of
  one token or a flat channel, and its `smallest_scale` and `largest_scale` are null.

### Temporal coherence

A run with temporal coherence records each coherent step's `coherence` in `report.stage1_steps`
and `report.stage2_steps`:

- its `chunk`, the index of its chunk in `report.chunks`, 0 in a run of one pass;
- its `attempt`: 0, or 1 for the AdaIN guard's retry of stage 2, each of which runs the stage's
  whole schedule;
- its tau, its gains' `gain_min`, `gain_median` and `gain_max`, and each block's `cfi` and `gains`.

The start's `coherence` records each stage's strength, window and tau by step.

### Memory, failures and interruptions

- `footprint_bytes` measures native process footprint. Phase peaks and sampling errors are
  recorded alongside samples.
- The log is updated at completion or failure. An interruption records the completed outputs and
  aborted state.
- A failed or interrupted run's log lists a kept partial PNG directory under
  `incomplete_outputs`; after an interruption, only once a decoded tile's frames were written
  before it.

## Reproducibility

- Keep the run log, latent stations, and text station to
  [restart from a completed stage](restart/README.md). An MP4 alone is insufficient.
- HEVC encodes can differ between runs. Compare saved frames or decoded pixels when checking
  numerical output, instead of comparing MP4 file bytes.
