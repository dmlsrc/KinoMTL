# Developer commands

[KinoMTL](../../README.md) | [Development](README.md) | [Running a model](../USAGE.md)

`kinomtl-dev` runs individual components from saved inputs. Use it for numerical comparisons and
profiling; ordinary generation and saved-run restart use [`kinomtl`](../USAGE.md).

## Help and arguments

```bash
kinomtl-dev --help
kinomtl-dev --version
kinomtl-dev decode --help
```

- Each command declares its options and generates its own help.
- Values take `--name VALUE` or `--name=VALUE`, the second for a value that starts with `--`.
- Output files must be new.
- The examples in these pages use placeholder local inputs.

## Commands

| Command | Inputs and purpose |
| --- | --- |
| [`decode CHECKPOINT LATENT`](media.md#decode-latents) | Decode saved video/audio latents. |
| [`encode-image VAE IMAGE OUTPUT`](media.md#encode-an-image) | Encode one conditioning image at a stage's size. |
| [`encode-video VAE VIDEO OUTPUT`](media.md#encode-a-reference-video) | Encode an HDR conversion's SDR reference video at a stage's size. |
| [`encode-audio CHECKPOINT INPUT OUTPUT`](media.md#encode-audio) | Encode a saved waveform into an audio latent. |
| [`transformer CHECKPOINT INPUT OUTPUT`](transformer.md#run-the-transformer) | Run selected transformer blocks, a forward, or output heads. |
| [`denoise CHECKPOINT INPUT OUTPUT`](transformer.md#run-denoising-steps) | Run saved denoising steps with text conditioning and optional adapters. |
| [`upscale UPSCALER VAE INPUT OUTPUT`](transformer.md#upscale-a-latent) | Upscale a station's video latent. |
| [`adain REFERENCE LATENT OUTPUT`](transformer.md#restyle-with-adain) | Restyle a video latent to a reference latent's per-channel statistics, at a factor or anchored. |
| [`gauge LATENT [LATENT ...]`](transformer.md#read-the-overdrive-gauge) | Read saved video latents on AdaIN's overdrive gauge. |
| [`coherence RUN_LOG`](transformer.md#print-temporal-coherence) | Print a run's temporal coherence gains from its run log. |
| [`noise OUTPUT`](transformer.md#write-noise-draws) | Write draws from a noise stream, torch-mps's or MLX's. |
| [`tokenize SOURCE`](text-encoding.md#tokenize-a-prompt) | Tokenize a prompt, or use `SOURCE INPUT OUTPUT` for saved prompt tensors. |
| [`gemma GEMMA OUTPUT`](text-encoding.md#run-gemma) | Run Gemma or selected layers. |
| [`text GEMMA TRANSFORMER OUTPUT`](text-encoding.md#create-a-text-conditioning-station) | Create a text-conditioning station. |
| [`duration HEAD`](text-encoding.md#predict-a-duration) | Run LTX-2.5's duration head on a text station's encodings. |
| [`kernel NAME INPUT OUTPUT`](benchmarks.md#run-one-kernel) | Run one supported kernel on saved tensors. |

Four pages describe them: [Decode and encode media](media.md),
[Transformer and sampling](transformer.md), [Text encoding](text-encoding.md), and
[Kernels and benchmarks](benchmarks.md).

## Benchmark programs

Three standalone programs time components outside generation. They are separate targets, not
`kinomtl-dev` commands; see [Kernels and benchmarks](benchmarks.md#benchmark-programs).

| Program | Times |
| --- | --- |
| `kinomtl-adapter-bench` | Adapter fusion with real adapter factors. |
| `kinomtl-attention-bench CAPTURE` | One attention call on a safetensors capture's `query`, `key` and `value`. |
| `kinomtl-diffusion-passes-bench PASS` | One of the diffusion video decoder's passes on seeded synthetic inputs. |
