# Running a model

KinoMTL generates from a prompt, optionally conditioned on images, and writes a new output bundle.
For the video recipe and its limits, start with [LTX2](ltx2/README.md). The commands here assume
`build/` is on your `PATH`; otherwise use `./build/kinomtl`.

## Choose a command

| Command | Purpose |
| --- | --- |
| `kinomtl --help` | List models and utilities. |
| `kinomtl --model ltx2 --help` | Show the generation options that currently run. |
| `kinomtl --prompt "A quiet coastal sunrise"` | Generate with the default model, LTX2. |
| `kinomtl config init --output video.toml` | Write a new, annotated configuration file. |
| `kinomtl config inspect --option width` | Inspect an option's flags, default, limits, and support. |
| `kinomtl --version` | Print the build's version. |

Generation takes options directly after `kinomtl`; there is no `generate` subcommand. Options
take `--name VALUE` or `--name=VALUE`; a value that starts with `--` takes the `=` form, since a
flag after an option is never its value. Repeating a scalar option replaces its earlier value.
Boolean options have an explicit negative form, such as `--no-generate-audio`. Positional
arguments and `--` are refused by the generation command.

## Give a prompt

Choose one source:

```bash
kinomtl --prompt "A quiet coastal sunrise, cinematic light"
kinomtl --prompt-file prompts/scene.txt
kinomtl --prompt-unconditional
```

A prompt file is one complete UTF-8 prompt, including its internal line breaks. A leading byte
order mark is removed, CRLF and CR line endings become LF, and surrounding whitespace is stripped.
Malformed UTF-8, NUL, and an empty file are refused. Inline prompts also lose surrounding
whitespace. Use `--prompt-unconditional` for an intentional empty prompt.

`--text-conditioning saved_text.safetensors` uses saved prompt tensors instead of encoding a
prompt. With `--prompt-unconditional`, that station must contain the empty prompt's tensors.
See [saved stages](ltx2/restart/README.md) and [developer commands](development/text-encoding.md#create-a-text-conditioning-station).

A station records the model generation whose text connectors encoded it and the text encoder
named for it. A station of the other generation still conditions the run, with a warning: LTX-2.5
follows LTX-2.3's text poorly. A station that records no generation, as stations saved by earlier
builds and other tools do, is not checked.

## Choose a seed

`--seed` accepts one unsigned 64-bit integer, from 0 through 18446744073709551615; the default is
42. `--seeds 42,43,44` runs each seed in turn, in order, as a run of its own with its own outputs
and run log, which restarts as that seed alone; a seed listed twice runs twice, and `--seed` with
a list does the same. The runs share the prompt's encoding, so only the first loads the text
encoder. A restart runs one seed.

The [noise stream and sampler](ltx2/generation/basics.md#sampling-and-noise) also affect the result.
Save latents when you need to decode the same generated result again.

## Choose output names

```bash
kinomtl --prompt-file prompts/scene.txt --output renders/scene.mp4
kinomtl --prompt-file prompts/scene.txt --output-dir renders --output-prefix scene
```

An exact `--output` must end in `.mp4`, or in `.m4a` for a
[text-to-audio](ltx2/generation/text-to-audio.md) run, which writes an M4A in place of the MP4.
It is refused if that stem's output bundle or reservation already exists, including a dangling
symlink or sidecars from an interrupted run.

Without an exact path, the name is `DIR/PREFIX_YYYYMMDD_HHMMSS.mp4`, using local time:

| Part | Default |
| --- | --- |
| Directory | `outputs` |
| Prefix | The generation, size, frames, and seed, such as `ltx25_1024x576x121_s42`; for text to audio the generation, frames, and seed, such as `ltx25_audio_121_s42`, with `.m4a` |
| Suffix | None; `--output-suffix take2` adds `_take2` before the timestamp |

- Generated names gain `_2`, `_3`, and so on when a bundle name is taken.
- Prefixes are cleaned using Unicode character categories.
- The PNG directory participates only when PNG output is selected.

With several seeds, each run's name carries its seed: the default prefix already does, a given
prefix becomes `PREFIX_sSEED`, and `--output scene.mp4` becomes `scene_sSEED.mp4`, where a seed
listed twice is refused. Every seed's outputs are reserved before the first seed runs.

See [output files](ltx2/output.md) for each sidecar and what `--save-all-sidecars` saves.

## Read progress and save a record

The console shows the plan, then the phases, sampling steps, and results on stderr, with a time
on each line. `--verbose` also shows the detailed report; `--quiet` suppresses stderr and takes
precedence over verbose output.

`--save-run-log` writes `STEM_run.json`, containing the configuration, model fingerprints,
timings, process-memory samples, reports, and completed output paths. It is written when the run
starts and again when it completes, fails, or is interrupted. `--save-console-log` keeps the
command, console output, and DEBUG report in `STEM_console.log`.

`--save-effective-config` writes `STEM_config.toml` with the settings the run actually used.
Load it with `--config`. For a generated name, `--output-suffix` changes the suffix while keeping
the directory and prefix. For a saved exact path, choose a new `--output` or `--output-dir`.
For inspecting settings before a run, use
[configuration printing](CONFIG.md#inspect-or-save-the-configuration).

## Stop and restart

Each output takes its final name only when complete. While writing, the run uses:

| Output | Temporary name |
| --- | --- |
| A file | `NAME.partial-HEX` beside its final path |
| A PNG sequence | A directory, `NAME.partial-HEX` |
| A video whose soundtrack is replaced | `NAME.partial-HEX.mp4` |
| The run log of an interrupted run | `STEM_run.json.aborted-HEX` |

When you stop a run:

- **Ctrl-C, SIGTERM and SIGHUP** stop the run and remove its partial files, reservation marker,
  and owned GPU lock.
- **What remains:** completed sidecars and the console log, and a PNG sequence's partial directory
  with the frames already written, which a failure keeps as well. The run log lists it under
  `incomplete_outputs`.
- **SIGKILL or a machine shutdown** can leave markers and partials. Check that their recorded
  process has stopped before removing them.
- **Many seeds:** signal cleanup tracks at most 1,024 paths in one invocation, enough for about 80
  seeds that save every sidecar. Past that it warns once, naming the first path it cannot track. A
  signal then leaves the later partials and markers in place, and a later run log keeps its
  started record instead of the aborted one.

A saved run log together with its latent stations lets you
[decode again, rerun stage 2, or finish a draft](ltx2/restart/README.md). Saving only the MP4 does not provide a restart
point.

## Paths and text

- Paths retain their spelling. A leading `~` or `~/` expands from a nonempty `HOME`.
- An option's path that begins with any other `~`, such as `~name`, or with `~` while `HOME` is
  unset, is refused, since it would name a file or folder beginning with `~` in the working
  directory; write `./~name` for one.
- Repeated slashes, `.` and `..` are interpreted by the filesystem. A file path ending in `/` is
  refused.
- Prompts and TOML documents must be valid UTF-8. A path may contain other bytes: messages display
  them as `\xNN` without changing the path used to open the file.
- Run logs preserve such strings with the reserved JSON object `{"$bytes":"hex digits"}`; saved
  TOML uses the equivalent table. Literal text such as `\xff` remains literal.

## Shared GPU coordination

When `SHARED_TEMP_DIR` is set, generation uses its `gpu.lock` directory to coordinate with jobs
that honor that lock. A run under its parent process's lock proceeds under that ownership. If
another live job holds the lock, generation warns and proceeds; the lock is not a scheduler that
serializes all invocations. Wait for other GPU work before starting a run when measuring it.

An abandoned lock left by KinoMTL can be taken over with a warning; another tool's abandoned lock
is reported. Without `SHARED_TEMP_DIR`, generation uses no shared lock. The
[test suite](development/tests.md#gpu-lock-and-time-budget) refuses to run while another job holds the lock.
