# HDR

[LTX2 overview](README.md) | [Arguments](arguments.md) | [Output files](output.md)

LTX-2.5 generates HDR video natively from an HDR still. An OpenEXR image on frame 0 sets the
ACEScct working signal the model works in, and the run writes HDR outputs in place of SDR ones.
Both generations also [convert SDR video to HDR](#sdr-to-hdr-conversions).

```bash
kinomtl --model ltx2 --hdr SRGB_LINEAR \
  --image plate.exr \
  --prompt "A cat in a sunlit room, a lamp glowing behind her" \
  --width 768 --height 448 --frames 121
```

## What `--hdr` says

`--hdr` turns the run into an HDR run and says what its EXR images and its EXR frames hold.
KinoMTL reads an EXR's samples exactly as stored, whatever primaries its header names.

| Value | An EXR image holds | The EXR frames hold |
| --- | --- | --- |
| `SRGB_LINEAR` | Linear light in Rec.709 (sRGB) primaries | Linear Rec.709 light |
| `ACESCG` | Linear ACEScg light | Linear ACEScg light |
| `ACESCCT` | ACEScct codes, from 0 to 1 | ACEScct codes |

Linear 1.0 is SDR reference white. The run keeps the still's exposure, so a still with nothing
above 1.0 gives HDR outputs with SDR content; KinoMTL warns about such a still. Expand an SDR
still into an HDR one before using it.

## SDR-to-HDR conversions

Both generations convert an SDR video to HDR with an IC-LoRA from Lightricks: LTX-2.3's HDR
IC-LoRA, which works in ARRI LogC3, and LTX-2.5's SDR-to-HDR IC-LoRA, which works in ACEScct.
`--hdr-reference` names the video and `--hdr` what the EXR frames hold.

```bash
kinomtl --model ltx2 --model-generation 2.5 --hdr ACESCCT --hdr-reference clip.mp4 \
  --width 1024 --height 576 --frames 121
```

### Which IC-LoRA a conversion takes

- The IC-LoRA is the adapter among `--adapter`'s that declares it: LTX-2.3's declares
  `hdr_transform` `logc3`, and LTX-2.5's a `reference_downscale_factor`.
- Lightricks' other LTX-2.5 IC-LoRAs, such as Deblur, declare that factor too, so one named in a
  conversion is taken as its HDR IC-LoRA. When the run also finds the SDR-to-HDR adapter, it warns
  if the selected adapter is a different file with a different filename. It treats another copy
  under the release filename as the same adapter, even if that copy's contents have changed.
- Without a supplied IC-LoRA, the run finds Lightricks' file and adds it at the prescribed
  strength of 1:

| Generation | File | Repository |
| --- | --- | --- |
| LTX-2.3 | `ltx-2.3-22b-ic-lora-hdr-0.9.safetensors` | `Lightricks/LTX-2.3-22b-IC-LoRA-HDR` |
| LTX-2.5 | `ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors` | `Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR` |

- **Lookup:** beside the named model files (`--weights-path` and `--transformer-path`), by the
  file's own name or in a `loras` folder there, then in the repository's cached main snapshot.
- **Dry run:** `--dry-run` lists the file it found and refuses what the recipe refuses: a missing
  IC-LoRA with the command that downloads it and its scene embedding.
- **Text:** Lightricks trained each IC-LoRA with one fixed caption, which it ships as a
  `*scene-emb.safetensors` file beside the adapter. A run that names no text takes that file.
  `--text-conditioning` names another, and a prompt replaces it with a warning.

| | LTX-2.3 | LTX-2.5 |
| --- | --- | --- |
| Working signal | LogC3 (ARRI EI 800), Rec.709 primaries | ACEScct, ACEScg primaries |
| The video into the VAE | Its codes as decoded | sRGB decoded, then Rec.709 to ACEScg, then ACEScct |
| Stages, unless `--stages` | 2 | 1, at the output size |
| Samplers under `auto` | Deterministic | Deterministic |
| Time in the positions | The frame rate | The frame rate, at most 30 fps |

The video:

- is read frame for frame from its start, so it needs at least the run's frames; its own frame
  rate is not read, so give `--fps` its rate;
- is SDR Rec.709: a track tagged with BT.2020, HLG or PQ is refused;
- fills the run's size as `--hdr-reference-fit` says. `pad`, the default, fits it inside without
  upscaling and reflects the bottom and right edges. `crop` crops it to the run's aspect and
  resizes it, so every pixel is the video's;
- conditions each stage at `--hdr-reference-strength`, 1 by default;
- is encoded at the size of each stage the run executes, before any transformer loads, so the
  encoder, which holds the whole clip, never runs beside the transformer's weights. An LTX-2.5
  conversion of one stage, its default, encodes it once.

A conversion is video-only: its audio is off, and asking for it is refused. It takes no
images and no generated keyframes. It refuses an IC-LoRA with target exclusions, with strength 0
in a stage it runs, or declaring a `reference_downscale_factor` other than 1. Each stage checks
that the IC-LoRA places every target it has before it denoises.

## Outputs

| Output | What it holds |
| --- | --- |
| `STEM.mp4` | HEVC Main 10, ITU-R BT.2100 HLG with BT.2020 primaries and Y'CbCr matrix, 10-bit 4:2:0, chroma sited left. |
| `STEM_exr/` | Half-float OpenEXR frames, `frame_000000.exr` onward, with `manifest.json`. |
| `STEM_heic/` | With `--save-hdr-heic-frames`: 10-bit BT.2100 PQ HEIC stills, with `manifest.json`. |

The video and the HEIC stills read linear 1.0 as BT.2408's HDR reference white, 203 cd/m2. In
HLG, that white lands at 75%. The HLG reference display's 1000 cd/m2 peak, linear 4.926 on a
neutral, lands at 100%, and brighter light clips there. KinoMTL encodes HLG from the BT.2100
equations, scaling each pixel by its BT.2020 luminance. The HEIC stills use PQ's absolute scale up
to 10000 cd/m2, at lossy quality 0.95.

KinoMTL writes the EXR frames itself, so they hold exactly the values decoded. Each frame stores
half-float B, G and R, ZIP-compressed. Its header names the chromaticities of its primaries and a
`colorSpace` of `Linear sRGB`, `ACEScg` or `ACEScct`. The manifest says the same.

The HDR outputs appear together once all are complete, or none of them. While writing, each is a
partial beside its final path, as other outputs are.

## Rules

- Native HDR is LTX-2.5's. LTX-2.3's HDR is the conversion of an SDR video.
- Every image of a native HDR run is an EXR, and one is on frame 0. A run from a prompt alone
  stays SDR.
- An EXR image needs `--hdr`. Its samples must be finite; ACEScct codes must lie from 0 to 1.
- An HDR run writes no PNG frames (`--save-vae-frames`): they would show its codes as SDR.
- Native HDR keeps LTX-2.5's own samplers.
- Either video decoder decodes an HDR run: `--video-vae diffusion` selects LTX-2.5's
  [diffusion decoder](decode.md#the-diffusion-decoder), for a native run or a conversion of either
  generation. Both emit the same `[-1, 1]` signal that the HDR outputs are made from.

### Restarts

- A decode restart of an HDR run decodes its latents into HDR outputs again, with the saved run's
  `--hdr` unless the restart names another. It reads no video.
- A conversion's restarts resolve its recipe again from the saved run's adapters.
- A stage-2 restart encodes the video again at stage 2's size and takes the same text. A stage-2
  restart of an LTX-2.5 conversion's one stage refines it at twice its size, in two stages.
- A stage-2 restart whose saved adapters hold another IC-LoRA in place of the SDR-to-HDR file it
  finds warns as a run does.
