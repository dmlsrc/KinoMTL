# Documentation conventions

[KinoMTL](../../README.md) | [Development](README.md) | [Tests](tests.md)

Where each kind of documentation belongs, how to lay out a page so readers can skim it, and the
checks a documentation change runs.

## Where documentation belongs

| Content | Place |
| --- | --- |
| Requirements, build, quick start, and navigation | The README; keep it focused on these |
| Shared behavior | `docs/USAGE.md` and `docs/CONFIG.md` |
| Model tasks | `docs/MODEL/` |
| Contributor details | `docs/development/` |

- A topic with subtopics gets its own folder, with a `README.md` index and one page per subtopic,
  as [`docs/ltx2/restart/`](../ltx2/restart/README.md) does. The index has a "Page | Read it to"
  table.
- Explain shared behavior once and link to it from the model guides.
- Keep model-specific limits and runnable examples with the workflow they affect.
- Put performance measurements in the performance guide with the hardware and settings used to
  obtain them.

## Page layout

- Every page opens with its navigation line and a one- or two-sentence summary. The navigation
  line links to the page's index and related guides, such as
  `[LTX2 overview](../README.md) | [Restart](README.md) | [Arguments](../arguments.md)`.
- Lead with what the reader can do, choose, or expect.
- Keep pages skimmable: short sections, bullets for rules and conditions, tables for options and
  comparisons, and numbered steps for procedures.
- Keep each paragraph short and focused on one point.
- Aim for pages under about 1,500 words.
- Link to the most specific page and anchor.

## Tables and lists

- Use tables for options, defaults, accepted values, and differences between choices.
- Group catalog options by task and use **Argument**, **Default**, **Value**, and **What it does**
  for the main option tables.
- Describe the effect the reader can observe or the choice they need to make.
- Give a new topic a heading, especially when changing subjects between tables.
- Keep each table's introduction and notes under its own heading.
- Keep option names and value labels short. Put longer explanations in the description column and
  table-wide notes directly below the table.
- Use lists for related items or ordered steps: bullets for rules and conditions, numbered steps
  for procedures.

## Workflow examples

### Draft and refine

- Give draft and refine examples their own place in generation guides.
- Show which controls belong to the built-in recipe and which belong to an explicit adapter entry,
  including which entry a modifier applies to.

### CLI and TOML

- Pair CLI and TOML examples when both are useful for the workflow.
- Keep the inputs and effective settings the same when the examples are presented as equivalents.
- A step list and a sigma window shown as equivalents should give the same strength at each step on
  the same schedule.
- Use brace-delimited records in TOML arrays, such as `adapters = [{ name = "sol25" }]`. Break
  longer records across lines inside the braces.

### Code blocks

- Give each independent example a short heading and a fenced code block, with a blank line between
  them.
- Each copy button copies the entire block. Keep commands together when they are meant to be copied
  and run as a set, with a blank line between commands.
- Give a command its own block when the reader must choose a result, edit a path, or take another
  action before running it.

## Documentation checks

### Argument coverage

Arguments belong in the shared or model catalog, including accepted-but-inactive options and
negative boolean spellings. The `documentation_arguments` CTest check reads the built runner's
`config inspect` output and help, then checks for exact flag tokens in those catalogs. It fails
with the missing spellings.

```bash
ctest --test-dir build -R '^documentation_arguments$' --output-on-failure
```

### Markdown and links

- Run `rumdl check .` for Markdown, using the repository's configuration.
- Check that every relative link and anchor resolves.

### Review

- Verify descriptions and defaults against the current declarations and behavior.
- Use `--print-config` to check the resolved settings of CLI and TOML examples.
- Review the rendered grouping of nearby tables and the copy boundaries of examples when changing
  their layout.
- Keep internal planning and machine-specific paths out of product documentation.
- Product docs describe the current implementation and must not present planned features as
  available.
