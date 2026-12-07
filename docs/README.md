# KinoMTL documentation

[KinoMTL](../README.md)

Every guide, by what you want to do. A topic with several pages is a folder whose README indexes
its pages.

## Use KinoMTL

| Guide | Read it to |
| --- | --- |
| [Running a model](USAGE.md) | Write prompts, choose seeds, paths and output names, read logs, stop a run, and share the GPU. |
| [Configuration](CONFIG.md) | Use flat TOML and environment variables, see how layers combine, and inspect or save settings. |

## LTX2 video generation

Start with the [LTX2 overview](ltx2/README.md): generations, capabilities and current limits.

| Guide | Read it to |
| --- | --- |
| [Model files](ltx2/downloads/README.md) | Download the weights, optional files, and name your own folders or files. |
| [Generating video](ltx2/generation/README.md) | Size, length and sampling; drafts and refines; SoL refiners; AdaIN; temporal coherence; audio; text to audio; frozen media; chunked runs; reference video; prompt weights. |
| [Image conditioning](ltx2/images.md) | Place still guides, anchor the first frame, and use the reference image. |
| [Adapters](ltx2/adapters/README.md) | Add adapters, known adapters, targets, timing, the distilled adapter, and stage adapters. |
| [HDR](ltx2/hdr.md) | Generate HDR from an EXR still, or convert SDR video. |
| [Video decoding](ltx2/decode.md) | Choose the decoder, set tiling, and decode saved latents. |
| [Output](ltx2/output.md) | Encoding, sidecars and the run record. |
| [Restart](ltx2/restart/README.md) | Decode again, rerun stage 2, finish a draft, or regenerate audio or video. |
| [Performance and memory](ltx2/performance.md) | Precision, loading, memory controls and measured times. |
| [Sparse video attention](ltx2/sparse-attention.md) | Sol-Attn on chosen steps. |
| [C++ API](ltx2/api.md) | Embed the engine. |

## Reference

| Reference | Lists |
| --- | --- |
| [Shared arguments](CONFIG.md#shared-arguments) | Options every model takes: output paths, logging, dry-run, and restart selection. |
| [LTX2 arguments](ltx2/arguments.md) | Every LTX2 flag, its default, values and effect, grouped by task. |

## Contribute

The [development guide](development/README.md) covers building, the code's structure and
conventions, tests, developer commands, benchmarks and documentation checks.
