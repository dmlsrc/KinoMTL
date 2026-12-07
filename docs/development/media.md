# Decode and encode media

[KinoMTL](../../README.md) | [Development](README.md) | [Developer commands](commands.md)

`decode` turns saved video and audio latents into media. `encode-image`, `encode-video` and
`encode-audio` turn an image, an SDR reference video or a waveform into latents.

## Decode latents

```bash
kinomtl-dev decode --output decoded.mp4 --no-generate-audio CHECKPOINT LATENT
```

| Argument | Holds |
| --- | --- |
| `CHECKPOINT` | An LTX-2.3 checkpoint or LTX-2.5's conv VAE file; with `--video-vae diffusion`, LTX-2.5's diffusion VAE file, which decodes either generation's latents. |
| `LATENT` | Normalized `video_latent` with shape `[1, C, F, H, W]` (or `[C, F, H, W]`). `--latent-tensor` selects a different tensor name. |

- Only the conv decoder's weight pages are mapped; the diffusion decoder reads its tensors once
  into FP16.
- PixelNorm and SiLU run by band into scratch before the Winograd transform.
- Encoding converts frames directly into the writer's IOSurface pool buffers.
- Presentation times use 24000ths of a second, rounded once from each frame's exact position.

### Output options

| Option | Purpose |
| --- | --- |
| `--output` | New HEVC Main 10 MP4; [encoding format](../ltx2/output.md). |
| `--fps` | Output cadence, default 24. |
| `--save-frames` | New safetensors file: `frames`, F16 `[F, H, W, 3]` on the decoder's `[-1, 1]` scale, unclamped. |
| `--save-vae-frames` | PNG frames beside the MP4. |

### Decoder options

| Option | Purpose |
| --- | --- |
| `--video-vae` | `conv` (default) or `diffusion`, LTX-2.5's one-step diffusion decoder. |
| `--seed`, `--noise-stream` | The diffusion decoder's noise: a fresh stream at the seed (default 42), `torch-mps` (default) or `mlx`, one FP16 draw per tile. |
| `--vae-sharpen`, `--vae-sharpen-radius` | The diffusion decoder's context sharpening: amount 0 (default, off) to 10, radius above 0 and at most 8 output pixels (default 2). |

### Tiling, memory and profiling options

| Option | Purpose |
| --- | --- |
| `--vae-tiling`, `--vae-temporal-tile-frames`, `--vae-temporal-overlap-frames` | The same [temporal tiling controls](../ltx2/decode.md#temporal-tiling) as generation. The diffusion decoder's automatic plan is one pass when it fits, then temporal tiles overlapping by 24 frames, then spatial tiles overlapping by 64 pixels. |
| `--memory-gib` | Override automatic decode memory budget. |
| `--band-mib` | The conv decoder's Winograd band-buffer budget in MiB, default 128. |
| `--resident-filters` | The conv decoder retains each layer's transformed filters. |
| `--fp32-transforms` | `none` (default), `output`, or `all`: conv layers retaining transformed inputs in FP32. |
| `--profile` | Layer GPU times from commit feedback and per-dispatch timestamps; adds overhead. |

### Audio

- When the station contains `audio_latent` and an output takes audio, audio is decoded first and
  its models released before video decode.
- LTX-2.3 uses `CHECKPOINT` for audio weights; LTX-2.5 needs its audio VAE file through
  `--audio-vae-path`.

| Audio option | Purpose |
| --- | --- |
| `--audio-tensor` | Audio latent name, default `audio_latent`. |
| `--generate-audio`, `--no-generate-audio` | Enable or disable audio decoding; enabled by default when an output takes it. |
| `--audio-only` | Skip video; requires waveform or WAV output. |
| `--save-audio-sidecar` | Float32 `STEM.wav` beside the MP4. |
| `--waveform` | New safetensors file: `waveform`, F32 `[samples, 2]`. |
| `--audio-onset-trim` | `auto`, `off`, or milliseconds to zero, as in [generation](../ltx2/generation/audio.md#onset-trim). |
| `--audio-precision` | Vocoder `fp32` (default), `mixed` (FP16 operands, FP32 sums/residuals), or `fp16`. |
| `--mel` | Save decoder output: `mel`, F32 `[T, 64, 2]`. |
| `--mel-input FILE[:TENSOR]` | Vocode a saved F32/F16 mel instead of the decoder's; tensor defaults to `mel`. |

## Encode an image

```bash
kinomtl-dev encode-image --width 384 --height 224 --pixels VAE IMAGE OUTPUT
```

- It reads the first image with EXIF orientation, cover-resizes and crops it, and writes `latent`,
  F32 `[1, 128, 1, H/32, W/32]`.
- Width and height describe this stage and must be multiples of 32.
- `--pixels` also writes the encoder input, F16 `[1, 3, 1, H, W]` in `[-1, 1]`.

## Encode a reference video

```bash
kinomtl-dev encode-video --width 448 --height 768 --frames 49 --model-generation 2.3 VAE VIDEO OUTPUT
```

- It decodes the first `--frames` frames of an SDR video through AVFoundation, oriented as the
  track declares, and writes `latent`, F32 `[1, 128, 1 + (F - 1) / 8, H/32, W/32]`.
- `--frames` must be 1 + 8k.
- A video tagged BT.2020, HLG or PQ is refused.
- The decoded codes go to the encoder as the generation's HDR adapter takes them: as they are for
  LTX-2.3, or re-encoded as ACEScct for LTX-2.5 (the default).

| Option | Effect |
| --- | --- |
| `--fit pad` | The default. Fits the frames inside the stage without upscaling and pads below and to the right. |
| `--fit crop` | Cover-resizes and center-crops them as an image. |
| `--pixels` | Also writes the encoder input, F16 `[1, 3, F, H, W]` in `[-1, 1]`. |
| `--fp32-transforms none\|output\|all` | The layers that keep their Winograd-transformed inputs in FP32: none (the default), the output convolution, or all; as `decode`'s does, for measurements. |

## Encode audio

Encode a waveform, then decode the latent back with `decode`:

```bash
kinomtl-dev encode-audio --mel mel.safetensors CHECKPOINT INPUT OUTPUT
kinomtl-dev decode --audio-only --waveform round_trip.safetensors CHECKPOINT OUTPUT
```

| Argument | Holds |
| --- | --- |
| `CHECKPOINT` | An LTX-2.3 checkpoint or LTX-2.5's audio VAE file. |
| `INPUT` | `waveform`, F32 `[frames, channels]` with one or two channels interleaved, or `[frames]`, and its rate as `sample_rate` in its metadata, as `decode --waveform` writes it. |
| `OUTPUT` | `audio_latent`, F16 `[1, 8, T, 16]`, the normalized means as a station holds them, which `decode` reads back. |

The audio must be longer than 512 samples at 16 kHz.

### The front end

- Audio at another rate than 16 kHz is resampled first, by a Hann-windowed sinc reaching 6 zero
  crossings with a rolloff of 0.99.
- The stereo log-mel spectrogram takes 1024-point frames 160 samples apart, reflected at the ends,
  through 64 slaney bands up to 8 kHz, and floors the log at 1e-5; mono feeds both channels.
- The front end runs in FP32, the encoder in FP16.

### Audio encoding options

| Option | Purpose |
| --- | --- |
| `--input-tensor` | The input's tensor, default `waveform`, or `mel` with `--from-mel`. |
| `--sample-rate` | The waveform's rate, over its metadata's. |
| `--from-mel` | Encode `INPUT`'s log-mel, F32, F16 or BF16 `[T, 64, 2]`, without the front end. |
| `--mel` | New safetensors file: `mel`, F32 `[T, 64, 2]`, the log-mel before the encoder's FP16 rounding. |
| `--resampled` | New safetensors file: `waveform`, F32 `[frames, channels]`, the audio at 16 kHz. |
| `--repeat` | Encode N times, each timed. |
| `--profile` | The GPU time of each layer of the last encode. |
| `--resident-filters` | Keep every convolution's transformed filters from the bind. |
| `--fp32-transforms` | `none` (default), `output`, or `all`: convolutions keeping transformed inputs in FP32. |
| `--band-mib` | The Winograd band-buffer budget in MiB, default 128. |
