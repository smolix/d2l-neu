# Authoring slides

Slides live alongside book content in the same `chapter_*/<file>.md`
source. The book and the slide deck are different views of the same
file: book prose stays in the body of the file, slide content lives
in a `<!-- slides -->` section near the bottom, and code cells are
referenced from slides by stable `#<id>` anchors so they appear in
both places without duplication.

This doc covers:
- the slide syntax,
- cell-ID placeholders,
- output injection,
- the VS Code workflow,
- building, previewing, and troubleshooting.

For the design rationale, see `PLAN-slides-and-notebook-editing.md`.
For the source-directive reference, see `docs/syntax.md`.

> **Teaching first — intuition, narrative coherence, and diagrams before walls of words or code.**
> Read **[`docs/slide-guide.md`](slide-guide.md)** first for the pedagogical standard, active linebreak management rules, and Playwright + KaTeX verification loop. Each slide teaches *one* concept clearly: lead with concrete motivation and a visual or mathematical anchor, avoid both telegraphic "Claude staccato" fragments and pasted textbook paragraphs, and never include bureaucratic meta-slides (*"By the End of This Deck / Uses / Skips"*). Every slide in the rendered Chapter 1 reference decks (`chapter_preliminaries/*.md`) fits a `1280×720` Reveal canvas on a 14" MacBook screen with zero vertical or horizontal overflow.

---

## Quick start

```markdown
# My Chapter

Some prose for the book.

```{.python .input #intro-import}
import torch
```

More prose. Code cell at `intro-import` is shown in the book.

## A section

```{.python .input #intro-vec-loop}
c = [a[i] + b[i] for i in range(n)]
```

```{.python .input #intro-vec-add}
c = a + b
```

<!-- slides -->

# My Chapter

::: {.slide title="Vectorize"}
A naïve Python loop pays interpreter overhead per element:

@intro-vec-loop

. . .

A vectorized call hands the work to a C kernel:

@intro-vec-add
:::
```

The book renderer (`d2l_preprocess.py`) strips the `<!-- slides -->`
block before generating the chapter `.qmd`, so readers see only the
top half. The slide builder (`gen_slides.py`) reads only the bottom
half plus the code cells it references.

---

## The slide div

```markdown
::: {.slide title="…" layout="…" transition="…"}
slide content
:::
```

Attributes:

| Attribute              | Purpose                                                |
|------------------------|--------------------------------------------------------|
| `title="…"`            | Optional. Renders as a `## Title` slide heading.       |
| `only="fw[,fw]"`       | Render this slide **only** for the listed framework decks. For sections whose *framing* (not just code) differs per framework. |
| `except="fw[,fw]"`     | Render for all decks **except** the listed frameworks. |
| `layout="…"`           | Legacy section class (`2col`/`figure`/`code` → `.slide-<L>`). Prefer body-level `::: {.cols}` (see *Two-column layout* below). `tight`, `tall-output` and `code` change the output box and its row cap (see *Output injection*). |
| `transition="…"`       | Reveal.js transition. `fade`, `slide`, `convex`, `concave`, `zoom`, `none`. |
| `data-background-color="#…"`   | Slide background color.                        |
| `data-background-image="…"`    | Slide background image.                        |

`only=` / `except=` let one shared `<!-- slides -->` block emit *different
slides per framework* where the concept itself diverges (e.g. JAX arrays
are immutable, so its "writing" slide is genuinely different code **and**
prose, not just a code swap). Most cells differ only in code/output and
need no scoping — the `#@tab` mechanism handles those automatically.

Slides without a `title=` attribute render with a `---` separator and
no heading — useful for continuation slides under the same section.

The first slide in a file inherits the file's H1 as the deck title;
no `title=` needed.

### Section numbers: `§{label}` tokens

Never type another section's or chapter's number into slide text; chapter
renumbering is routine and hardcoded numbers rot. Name the target by the
`:label:` under its H1 and let `gen_slides.py` write the current number:

| Token | Renders as | Use |
|---|---|---|
| `§{sec_sgd}` | `§9.3` | a section, with the sign |
| `§{chap_optimization}` | `§9` | a chapter, with the sign |
| `§{num:sec_sgd}` | `9.3` | the bare number: `Chapter §{num:chap_optimization}`, `Section §{num:sec_sgd}`, the far end of `§{sec_sgd}–§{num:sec_momentum}` |

Tokens work anywhere in a slide section, slide titles included. Only the H1
labels of pages that `CHAPTER_NUMBERING` numbers resolve (a chapter `index.md`
or a section page); subsection (`##`) labels and unnumbered pages do not. An
unknown label, or a token above `<!-- slides -->` (book prose uses
`:numref:`), is an error: `tools/lint_source.py` reports it on save and
`gen_slides.py` prints `file:line: error: …` and exits non-zero before it
writes any deck. The cover kicker (`[Dive into Deep Learning · §N.M]{.kicker}`)
needs no token; `gen_slides.py` rewrites it from the file's own number.
Implementation: `tools/section_refs.py`; the one-shot
`tools/oneshot/slide_section_tokens.py` converts hardcoded numbers.

### Sub-slides (vertical)

```markdown
::: {.slide title="Profiling"}
@profile-overview

::: {.subslide title="Memory layout"}
@profile-memory
:::

::: {.subslide title="Cache misses"}
@profile-cache
:::
:::
```

Sub-slides become vertical slides under the parent in Reveal.js.
Press <kbd>↓</kbd> in the deck to navigate into them.

### Fragments

Quarto's reveal.js syntax passes through verbatim:

```markdown
::: {.slide title="…"}
First point.

. . .

Second point appears after one click.

::: {.fragment .fade-up}
Third point fades up.
:::

[inline highlight]{.fragment .highlight-blue}
:::
```

Snippets (`frag` in VS Code) cover the common cases.

### Visual vocabulary (the north-star building blocks)

The §2.1 (`ndarray`) and §2.3 (`linear-algebra`) decks established a small
set of authored classes, all styled in `_d2l-slides.scss`. Compose them
in the `<!-- slides -->` block:

| Markup | Renders as | Use |
|--------|-----------|-----|
| `[Section]{.kicker}` | small uppercase eyebrow label | one per content slide, under the title |
| `::: {.cover}` … `:::` | centered title-slide treatment | the first slide (deck H1 supplies the title) |
| `::: {.divider}` + `[01]{.dnum}` `[Title]{.dtitle}` `[sub]{.dsub}` | centered section divider | between section groups |
| `::: {.cols}` / `::: {.col}` | flex two-column row | code/prose beside a figure |
| `::: {.d2l-note}` / `{.d2l-note .rule}` / `{.d2l-note .warn}` | callout (blue / purple / amber) | a rule or warning, sparingly |

**Two-column layout.** Use nested divs, *not* `layout="2col"`:

```markdown
::: {.cols .vc}
::: {.col}
Prose / `@code-cell` on the left.
:::

::: {.col .fig}
@fig:my-diagram
:::
:::
```

- `.cols` is a flex row; add `.vc` to vertically center the columns.
- A plain `.col` flex-grows; the **figure** column takes a fixed width:
  `.fig` (≈44 %, content-heavy slides), `.fig .big` (≈54 %, figure-led),
  or `.narrow` (≈36 %, a short text/scalar column).
- **Don't** use Quarto's reserved `.callout` (it becomes a Quarto callout
  component) or `.columns`/`.column` (Quarto's own grid) — hence the
  `.d2l-note` and `.cols`/`.col` names.

Add or tweak classes in `_d2l-slides.scss` (pulled in via the deck's
`theme:` entry); never inline CSS in a deck.

---

## Code-cell placeholders

A line that is just a placeholder inside a slide div is replaced by the
slide builder. The forms:

| Placeholder | Emits |
|-------------|-------|
| `@<id>` | the code cell **and** its injected output |
| `@<id>@<fw>` | force a specific framework's variant (regardless of the deck) |
| `@!<id>` | **output only** — no code echo (cover/teaser figures) |
| `@-<id>` | **code only** — no output (verbose setup cells whose output would overflow; emitted without a label so `inject_outputs.py` skips it) |
| `@-<id>[1-24]` | **code lines 1–24 only**, no output (the first part of a long cell) |
| `@<id>[25-]` | code lines 25 to the end **and** the cell's output |
| `@<id>[25-, out=3]` | code lines 25 to the end and output item 3 only |
| `@!<id>[out=2]` | **output item 2 only**, no code (one of two stacked plots) |
| `@!<id>[out=2-]` | output items 2 to the last |
| `@fig:<id>` | inline a committed **diagram** SVG (`img/auto/<id>.svg`) — see *Diagrams* below |
| `@fig:<id>@<fw>` | prefer a framework variant (`img/auto/<id>-<fw>.svg`), else fall back to `<id>.svg` |

```markdown
::: {.slide}
First we set up our data:

@vec-init

Then we benchmark:

@vec-loop
:::
```

A `[...]` selector closes any cell form, after `@<fw>` if there is one
(`@<id>@jax[1-12]`). It holds a line range, an `out=` range, or both,
comma-separated. A range is `a-b`, `a-` (to the end), `-b` (from the first)
or a single `a`; numbers are 1-based and inclusive.

- **Lines** count the cell's code as the slide shows it: after the `#@tab`
  / `%%tab` line, `#@save` markers and `@d2l.add_to_class(...)` decorators
  are stripped and `tab.selected()` branches are flattened for the deck's
  framework. So line 1 is the first line on the slide, not the first line
  of the source fence, and the numbers can differ between framework
  variants. Blank lines at either end of a slice are dropped.
- **Output items** are the cell's stored outputs in order, after adjacent
  printed text of one stream is merged (as `inject_outputs.py` renders it)
  and error outputs are dropped: each plot (`display_data` image), each
  `execute_result`, and each run of printed text between them is one item.
  The usual slide rules then apply to the selection (text capped at 12
  lines; of more than two plots only the last is shown).

`python3 tools/gen_slides.py . _slides --files <chapter/file.md>
--frameworks pytorch jax --show-cell <id>` prints the cell numbered as
the selector counts it and lists its output items; it writes nothing. A
malformed selector, a line range past the cell's last line, an `out=` past
its last output item, a line range on `@!` or an `out=` on `@-` fails the
build (gen_slides.py exits 1 naming the deck and placeholder). The output
range reaches `inject_outputs.py` as a `#| d2l-output-items: "2-3"` cell
option in the deck `.qmd`; Quarto ignores it. When several placeholders
name one cell, each labelled fence is deduped to `<id>-fig<N>` as before
and all of them match the cell; a fragment's images are written as
`<stem>-<id>-<fw>-items-<k>.svg`, `k` being the plot's place in the whole
cell, so two fragments of one cell never overwrite each other's images.

### Resolution rules

`@<id>` resolves to the variant whose `#@tab` matches the deck's
framework, falling back to the variant tagged `#@tab all` (or
untagged) if no framework match exists. So a base ID like
`linreg-train-step` may have four variants in source — one per
framework — and each per-framework deck picks its own.

`@<id>@<fw>` forces a specific framework's variant regardless of the
deck. Use this when you want the same code in every framework's deck
(e.g., a PyTorch reference snippet shown in the JAX deck).

If a deck has no matching variant for `@<id>`, the slide builder
emits a warning and skips that placeholder. The deck still renders.

### Cell IDs

Every Python code fence in the corpus has a `#<id>` attribute,
assigned by `tools/add_cell_ids.py`. IDs are derived from the
section heading the cell sits under, with a numeric suffix for
sections that have more than one cell:

```
chapter_linear-regression/linear-regression.md, "Vectorization for
Speed" section, second code cell  →  `#linear-regression-vectorization-for-speed-2`
```

IDs are **immutable**. Once assigned to a cell, the ID stays even if
the surrounding section is renamed or the cell is moved. Behaves like
`:label:` — pick once, reference forever. The linter warns if a
section rename leaves the ID looking stale, but never errors.

To rename an ID by hand: edit the `#<id>` in the source fence info
string, then update every `@<id>` reference. The linter
(`tools/lint_source.py`) catches dangling references.

To add a new code cell, write the fence with no `#<id>` and run
`tools/add_cell_ids.py`. It assigns one and is idempotent (running
again is a no-op for existing IDs).

### `@d2l.add_to_class` and `#@save`

Library-bound cells stay library-bound in the book. In slides, the
`@d2l.add_to_class(...)` decorator is **stripped at emit time** so
the deck shows just the function body; if the rare `eval=true`
fallback fires, the decorator does not re-execute and double-register
the method. `#@save` markers and residual `%%tab` lines are
stripped too.

`tab.selected()` branches are flattened per the deck's framework, so
a multi-framework cell shows only the relevant code in any given
deck.

---

## Diagrams

Structural and geometric figures live in `diagrams/` as DOM-free SVG
builders, are rendered to `img/auto/<id>.svg`, and committed. Reference
one from a slide with `@fig:<id>`.

### The engine

```
diagrams/engine.mjs    helpers (grid, tx, arrow, block, chip, svg) + color tokens C
diagrams/<chapter>.mjs one function per diagram, keyed by a stable `<chapter>-<concept>` id
diagrams/registry.mjs  imports + spreads each chapter module
diagrams/render.mjs     node CLI → standalone img/auto/<id>.svg
```

```bash
.venv-pytorch/bin/python tools/figstyle/remake_ch02.py --js                  # all
.venv-pytorch/bin/python tools/figstyle/remake_ch02.py --js ndarray-reshape  # one
node diagrams/render.mjs --list                                              # known ids
```

`remake_ch02.py --js` runs the whole pipeline per id: `render.mjs` →
`tools/figstyle/outline_svg.py` (text to glyph outlines in the bundled
fonts) → `tools/figstyle/tightcrop.py` → copy to `img/` for book figures.
A bare `render.mjs` leaves live text and an uncropped canvas; never commit
that. See `diagrams/README.md`.

Add a chapter: create `diagrams/<file>.mjs` exporting `diagrams`, import
it in `registry.mjs`, render, and **commit the SVGs** (reviewable diffs,
no reader build step). Ids are global and **immutable** (same rule as
cell ids). `gen_slides.py` inlines the SVG into the deck via a pandoc
`{=html}` raw block. Its text is already outlined (Source Sans 3 /
Inconsolata glyphs), so it renders identically in the deck, the book, and
the PDF; each label keeps its string as an `aria-label`.

### Authoring diagrams — what we learned

- **Match the cell.** Draw the actual shapes/values the executed cell
  shows (read `outputs/<fw>/<chapter>/<file>.json`), so figure and the
  In/Out card agree (e.g. `transpose` uses the cell's real 3×2 matrix).
- **Portrait, not wide.** A wide-short figure is tiny in a column.
  Design column-friendly aspects — stack panels vertically (the
  `saving-memory` and `concat` figures became portrait this way). A
  `max-height` on `.dgm-svg` caps tall figures.
- **Geometric intuition pays off.** Arrows, angles, projections, lengths
  (e.g. `linear-algebra-matvec`, `linear-algebra-reduce-axes`,
  `calculus-secant-tangent`) carry meaning text can't. Use them generously.
- **Process & flow diagrams too.** Not only static shapes — a *mechanism*
  (forward build + reverse sweep in `autograd-comp-graph`, the descent path
  drawn on the contours of the matplotlib figure `calculus-gradient-field`)
  is itself a teaching figure. Annotate the
  two directions / steps directly on the graph.
- **Subscripts:** the unicode subscript `j` (ⱼ) is missing in many fonts
  and renders full-size — use SVG `<tspan baseline-shift="sub">` instead.
- **Colors:** use the `C` and `TOKENS` tokens only; keep them in sync with the scss.
- **Zero visual defects (`tools/build_module_diagrams.mjs`):** Before outlining `<text>` to paths, run `tools/build_module_diagrams.mjs diagrams/<module>.mjs`. It loads every diagram in headless Chromium and verifies **0 curve/line/arrow/circle/ellipse intersections with text** (`*-intersects-text`), **0 box borders cutting through text** (`rect-*-edge-cuts-text`), **0 text-on-text overlaps** (`text-overlap`), and **0 labels extending outside the `viewBox`** (`text-outside-viewbox`), then automatically runs `tools/figstyle/outline_svg.py` on the verified `img/auto/<id>.svg` files.
- **Visual density & de-densification target ($\ge 65\%$ visual slides):** At least $65\text{--}75\%$ of slides in every section deck (and at least 3 slides in every chapter opener `index.md`) should include a visual diagram (`@fig:<id>`), chapter SVG figure, or output plot (`@!<cell-id>`). When adding a diagram to a slide, always trim redundant prose, tables, or multi-line equation blocks down to 2–3 concise bullets in the left column.
- **Fullscreen view for mobile, iPad, and projectors:** `_d2l-slides-overlay.html` injects a Fullscreen toggle button into both the top navbar (`#d2l-nav-fullscreen`) and the bottom-left control cluster (`#d2l-deck-fullscreen`). Clicking either button triggers the native Fullscreen API (when supported) AND toggles `body.d2l-deck-fullscreen` (which hides `.d2l-deck-nav`, expands `.reveal-viewport` to `100dvh` for iOS Safari / mobile browsers, and calls `Reveal.layout()`).
- **Standalone SVGs must be valid XML.** `render.mjs` wraps the font-import
  `<style>` in `<![CDATA[…]]>` so the committed SVG parses as an `<img>`
  (book figures) and via rsvg→PDF. The *slide* path inlines the SVG and
  strips `<style>`, so it never hit this — but a diagram reused as a book
  figure (e.g. `autograd-comp-graph` is `fig_autograd_graph` in the
  chapter) needs the valid-XML form.

---

## Output injection

Slides have `eval: false` in their YAML, so Quarto never executes
Python at slide-render time. Outputs come from the per-framework
notebooks under `_notebooks/<fw>/`:

```
chapter_*/*.md → executed _notebooks/<fw>/<chapter>/<file>.ipynb
                                       │
                                       └── cell.metadata.id
                                               │
                                               ▼
_slides/<fw>/<chapter>/<file>.qmd  ←  inject_outputs.py slides
        ↑                                      │
        └── #| label: <id>          ──────────┘
```

The slide builder runs `inject_outputs.py slides` automatically when
`--render` is passed and `_notebooks/<fw>/` exists. To inject
manually:

```bash
python tools/inject_outputs.py slides --framework pytorch
```

Output is wrapped between `<!-- d2l:output -->` / `<!-- /d2l:output -->`
sentinels in the slide `.qmd`, so re-injection is idempotent.

Text output on a slide is capped at the rows its output box holds, so an
output never scrolls inside its box (the book keeps 40 lines,
`MAX_TEXT_LINES_BY_MODE` in `tools/inject_outputs.py`). The cap counts
rendered *rows*: the box wraps long lines (`white-space: pre-wrap`), so a
line longer than the row width counts as two or more. An output over the cap
keeps its first `ceil((cap-1)/2)` rows, a `...` line, and its last rows, the
whole block at most `cap` rows (`fit_slide_rows`). The PDF keeps its own
20 + `...` + 20 truncation and the HTML book shows everything.

The box heights are px of the 1280 x 720 slide (`$out-box*` in
`_d2l-slides.scss`), not vh: Reveal scales the whole slide to the window, so
a vh box would hold more rows on a tall screen than on a short one, and the
overflow probe (a 1280 x 800 window) would not show what a projector shows.
Rows measured in the probe:

| Slide | Box | Row height | Cap (full width / column) |
|---|---|---|---|
| default | 288 px (240 px in `.cols`) | 25.2 px (21.1 px in a column) | 10 / 10 |
| `layout="tall-output"` | 352 px | 25.2 / 21.1 px | 13 / 15 |
| `layout="tight"` | 176 px | 25.2 / 21.1 px | 6 / 7 |
| `layout="code"` (0.6em output text) | 224 px | 15.1 / 12.7 px | 14 / 16 |

A full-width row holds 100 characters; a `::: {.col}` holds fewer, from its
share of the width (`.fig` 44 %, `.fig .big` 54 %, `.narrow` 36 %, plain
columns split the rest). `gen_slides.py` passes a slide's cap and row width
to `inject_outputs.py` as the cell options `#| d2l-output-lines: 13` and
`#| d2l-output-width: 47` (`output_fit_options`; only values that differ from
the default 10 rows of 100 characters are written). Change a box height and
the `_OUTPUT_ROWS` table in `gen_slides.py` together, and re-measure with the
probe.

A slide whose 11–13 row table is the point can set `layout="tall-output"`
if the slide still fits 720 px; `layout="code"` shrinks the output text
instead, for 14 rows. `tools/check_slide_overflow.py` reports a box
that still scrolls (`clipped`; a bug in the caps above) and wrapped code
lines along with slide overflow. It runs each
deck in a child process under a watchdog (`--timeout`, default 120 s per deck;
`--slide-timeout`, default 30 s per slide) and exits 2 with `HANG at leaf
slide N` when Chromium stops responding, so one bad deck cannot stall a loop.

Paragraphs and list items use `text-wrap: wrap`, not `pretty`: Chromium's
pretty-wrap pass never finished on items that mix text with KaTeX math (inline
or display), and the deck hung at load or on that slide (training-recipes on
2026-11-22; generalization, weight-decay and optimal-control before #275).
Headings keep `balance`. The deck hash in `_slides/<fw>/.deckhashes.json` covers
`_d2l-slides.scss` and `_d2l-slides-overlay.html`, so an edit to either
re-renders every deck on the next `make slides`.

---

## VS Code workflow

### One-time setup

1. **Register the per-framework kernels** so notebook open auto-picks
   the right interpreter:
   ```bash
   make kernels
   ```
   This runs `ipykernel install --user` for each framework venv,
   creating `d2l-pytorch`, `d2l-tensorflow`, `d2l-jax`, `d2l-mxnet`.

2. **Install the workspace extension** (TypeScript source under
   `.vscode-extension/`):
   ```bash
   cd .vscode-extension
   npm install
   npm run compile
   npm run package
   code --install-extension d2l-tools-0.1.0.vsix
   ```

3. **Open the workspace.** VS Code will offer the recommended
   extensions (Quarto, Python, Jupyter, YAML) on first open.

### Day-to-day

The extension contributes these commands (Cmd-Shift-P palette):

| Command                         | Default keybind  | What it does |
|---------------------------------|------------------|--------------|
| `D2L: Edit Framework View`      | `Cmd+E Cmd+J`    | Opens the per-framework `.ipynb` for the active `.md`. Regens the notebook if stale. |
| `D2L: Switch Framework`         | `Cmd+E Cmd+S`    | Closes the current notebook, regens for the picked framework, opens it. |
| `D2L: Watch Slides`             | `Cmd+E Cmd+W`    | Spawns `tools/watch_slides.py` for the current `.md`. Browser opens at `localhost:4444`; saves trigger live reload. |
| `D2L: Reveal Source for Cell`   |                  | From a notebook cell, jumps to the matching `#<id>` in source. |
| `D2L: Lint Source`              |                  | Runs `tools/lint_source.py` on the current `.md`. |
| `D2L: Open Slide Preview`       |                  | One-shot render + browser open (no watcher). |
| `D2L: Toggle Sync Daemon`       |                  | Pause/resume notebook→source sync-back. |

Keybindings live in `.vscode/keybindings.json` (workspace-level only;
copy to user keybindings if you want them globally).

### Sync daemon

When `d2l.syncDaemon.enabled` is true (default), saving a per-fw
`.ipynb` invokes `tools/sync_back.py` after a 500 ms debounce. The
daemon round-trips:

- code cells via `cell.metadata.id` → matching `#<id>` fence in source,
- markdown cells with `<!-- d2l:prose id=… fw=<fw> -->` headers →
  matching `:begin_tab:`<fw>` block in source.

Status bar:

- `✓ d2l` — daemon idle, latest save synced cleanly.
- `⟳ d2l: syncing…` — sync_back running.
- `⚠ d2l: conflict` — source `.md` was edited externally between
  notebook open and save; click to view the diff.

### Snippets

Type these prefixes in a `.md` file (auto-trigger via the YAML
language association):

| Prefix         | Expands to                                              |
|----------------|---------------------------------------------------------|
| `slide`        | `::: {.slide title="…"}` … `:::`                        |
| `subslide`     | `::: {.subslide title="…"}` … `:::`                     |
| `frag`         | `::: {.fragment .fade-up}` … `:::` (with quick-pick)    |
| `pyin`         | Python input fence with placeholder `#<id>`             |
| `pyin-tab`     | Same plus `#@tab <fw>` directive                        |
| `pytab`        | `:begin_tab:`<fw>` … `:end_tab:`                        |
| `fwtag`        | `#@tab <fw>` (with framework quick-pick)                |
| `sec`          | Section heading + `:label:`sec_…``                      |
| `numref`       | `:numref:` reference                                    |
| `eqref`        | `:eqref:` reference                                     |
| `cite`         | `:cite:` reference                                      |
| `@`            | `@<cell-id>` placeholder                                |

### Lint on save

Saving a `chapter_*/*.md` triggers `lint_source.py` automatically.
Issues appear in the Problems pane:

- Unbalanced `::: {.slide}` / `:::` divs.
- `@<id>` placeholders that don't match any code fence.
- Duplicate `#<id>` (with overlapping `#@tab` framework sets).
- Unknown framework names in `#@tab`, `:begin_tab:`, or `@<id>@<fw>`.
- Unknown `:directive:` lines.

The same lint runs in pre-commit (`.pre-commit-config.yaml`) and on
demand via `D2L: Lint Source`.

---

## Building and previewing

### Single-deck preview (live reload)

```bash
make watch-slides FW=jax FILE=chapter_linear-regression/linear-regression.md
```

…or via VS Code: open the source `.md`, press `Cmd+E Cmd+W`, pick
`jax`. Browser tab opens automatically; saves trigger reload in
~500 ms.

### One-shot render

```bash
# All slides, all frameworks, parallel-safe
make -j4 slides

# One framework
make slides-pytorch

# Subset by file
make slides-pytorch SLIDES_FILTER="chapter_linear-regression/linear-regression.md"
```

`make slides` runs `gen_slides.py` for each framework, injects
notebook outputs (when present), and renders to HTML via
`quarto render --to revealjs` in a thread pool of 8 workers. CPU-only
— no GPU contention, parallel-safe across frameworks. It then builds
the PowerPoint, PDF and LaTeX versions of every deck (next sections).

### PowerPoint export

Every rendered deck also ships as an editable `.pptx` beside its
`.html`, for lecturers who teach from their own slides. The book's
right sidebar shows **Slides · <framework>** with four buttons, *HTML*,
*PDF*, *PowerPoint* and *LaTeX* (the last two download), and the slides
landing page has *PDF*, *PPTX* and *LaTeX* links per deck.

The **landing page** (`slides/index.html`, `tools/build_slides_index.py`)
lists every deck by part and chapter, numbered as in the book (`8.1`; a
chapter's overview deck carries the chapter number), with a card per part at
the top and a framework picker that shares the book's stored framework
choice. It is set inside the book's own page frame: the script takes a
rendered part page from `_book/` (the first `- part:` of `_quarto.yml`, one
directory deep like `slides/`) and replaces its main column, its margin
table of contents and its title, so the navbar, sidebar, search and footer
are the book's. The html recipe builds it before `quarto render` (frame of
the previous build) and again from `tools/integrate_slides.sh` once
`_book/` is fresh; with no rendered book it falls back to a plain page.

```bash
make slides-pptx-pytorch                 # after make slides-pytorch
make slides-pptx                         # all frameworks
python3 tools/slides_to_pptx.py _slides/pytorch/chapter_x/f.qmd /tmp/f.pptx --verbose
```

- `tools/slides_to_pptx.py` converts the deck's injected `.qmd` to pandoc
  markdown (diagram and figure SVGs become PNGs, `.cols` become two-column
  slides, kickers move into the first column, cells become plain code) and
  calls pandoc's pptx writer. Cells marked `#| echo: false` (output-only on
  the web) keep only their output. `--tree _slides/<fw>` converts a framework
  in parallel and skips decks whose `.pptx` is newer than the `.qmd` and
  the converter.
- `tools/pptx_fit.py` builds the template (16:9, Calibri/Consolas, the
  web deck's colours, a blue rule under each title, the D2L logo bottom
  right, "§N.M Title · d2l.ai" bottom left) and then sets each text box's
  font size so its content fits. It lays the text out with real font
  metrics (Carlito is metric-compatible with Calibri; code is measured
  conservatively) and picks the largest size up to 22 pt (titles 28 pt,
  tables 20 pt), down to 8 pt. Code runs at about three quarters of the
  body size; a code block with long lines shrinks further (to 0.55 of
  the body, not below 9.5 pt) so it does not wrap, and only then caps the
  prose size, down to a 12 pt body. Code blocks start at the left margin,
  and the line breaks pandoc leaves inside an output block's text become
  real line breaks. Text is measured after unescaping XML entities
  (`&quot;` is one character, not six; before 2026-11-24 a docstring's
  quotes shrank whole slides).
- A slide whose only content is one prose box (no code, picture or
  table) may grow to 26 pt (`SPARSE_MAX`), and a lone text box that still
  fills less than 60% of the body height (`SPARSE_FILL`) is centred
  vertically instead of leaving the lower half empty.
- `gen_slides.py` drops a slide whose source content all resolves away
  (typically a "Setup" slide holding only the standard imports cell,
  which every edition hides); a slide written with a title only stays.
- Slides that mix text with pictures or tables are laid out again
  (`_restack`): pandoc's own layouts for them overlap (text after a picture
  lands on it; a table after text goes into "Content with Caption", over
  the title) and never size table text. Each column is stacked top to
  bottom; text and tables share the largest size that leaves pictures half
  the column (or their full-width height), table columns are sized to their
  content, and pictures scale into the rest. A text column beside a
  column of pictures is not split 50/50: the picture column takes the
  width at which its pictures fill the height (at least 30% of the slide),
  and widens past half, up to 70%, only while the text stays within 2 pt
  of its 50/50 size.
- Pandoc moves whatever follows a picture or a table onto an untitled
  slide of its own. `slides_to_pptx.py` prevents that: pictures go into a
  right-hand column beside the text, and a slide with more after its table
  becomes one full-width column (pandoc does not split inside columns).
- Rasters are capped at 1,800 px and re-encoded (256-colour PNG for plots
  and diagrams, JPEG for photographs): a deck averages under 0.5 MB.
- The logo and footer live on the slide master, so a lecturer can restyle
  or remove them once (View → Slide Master). Equations are native,
  editable PowerPoint math. Pandoc puts every shape holding an equation
  in an `mc:AlternateContent` choice that requires Office 2010 math
  (`a14`); viewers without it (LibreOffice, python-pptx, other importers)
  drop the whole shape, so `pptx_fit.py` adds an `mc:Fallback` copy with
  each equation written as plain text (x², a/b, √x).
- **CJK and Arabic-script text** (a translated edition) is measured in the
  locale's fonts, not Carlito, which has no such glyphs and measured them by
  its `.notdef` box, about half a CJK character: Japanese decks were fitted
  for text half as wide as PowerPoint set it and ran off the slide (6 of 116
  slides in a 6-deck sample, 2026-11-29; 0 after). The theme names the
  fonts (`a:ea` from `fonts.pdf.cjk_sans`, else `fonts.pdf.cjk`; `a:cs` from
  `fonts.pdf.arabic_sans`, else `fonts.pdf.arabic`), the fit measures with
  the same files (`fc-match`; CJK counts 1 em a character when the font is
  missing, Arabic is shaped with raqm, bold in the bold face), CJK lines
  break between any two characters, and a paragraph with such text gets an
  exact line pitch (`LINE_WIDE` 1.45, `LINE_RTL` 1.6 times the size): the
  fonts' own line heights (1.45 em for Noto Sans CJK, 2.1 em for Noto Sans
  Arabic) would otherwise space the lines differently in each viewer. Latin
  text keeps the measurement and spacing above, so English decks are
  unchanged byte for byte (`PptxScripts` in `tools/test_i18n.py`).
- To check layouts, render real slides with LibreOffice (metric-compatible
  Carlito for Calibri; DejaVu Sans Mono, about 10% wider than Consolas,
  for code, so code that fits there fits in PowerPoint):
  `soffice --headless --convert-to pdf f.pptx`, then
  `pdftoppm -r 50 -png f.pdf p` and `montage p-*.png -tile 4x grid.png`.
  python-pptx does not read `mc:AlternateContent`, so it lists no shapes
  with math in them.

### Beamer PDF and LaTeX source

`make slides` also writes, beside each deck, `<deck>.pdf` (Beamer) and
`<deck>-latex.zip`, the self-contained LaTeX source for lecturers who build
their own decks: `<deck>.tex`, the D2L theme `d2l-beamer.tex`, the fitted
`sizes.tex`, `figures/` (vector PDFs for diagrams), the logo and a README.
It compiles with `xelatex <deck>.tex`; fonts fall back from Source Sans 3 /
Inconsolata to TeX Live's Source Sans Pro / Inconsolata zi4.

```bash
make slides-beamer-pytorch               # after make slides-pytorch
make slides-beamer                       # all frameworks
python3 tools/slides_to_beamer.py _slides/pytorch/chapter_x/f.qmd /tmp/f.pdf \
    --bundle /tmp/f-latex.zip --keep /tmp/f-src --verbose
```

- `tools/slides_to_beamer.py` reuses the PowerPoint converter's image
  handling and writes pandoc markdown for the beamer writer; injected
  outputs become a framed verbatim box (`tools/beamer/outputs.lua`).
- The look (`tools/beamer/d2l-beamer.tex`) is the PowerPoint template's,
  scaled to Beamer's 160 x 90 mm page: body 11.3 pt, title 15.1 pt.
- The fit is measured, not estimated: every frame records the positions of
  its first and last line (zref-savepos), and frames that run into the
  footline are re-set smaller (bisection over up to 7 XeLaTeX passes,
  11.3 pt down to 5 pt). Code lines too long for their column cap the size
  up front, but not below 8 pt; past that they wrap.
- An Arabic-script locale's decks build with LuaLaTeX and babel
  (build-system §6.6c). Its Arabic sans is scaled so that its alef stands as
  tall as the Latin sans's capitals (`rtl.match_scale`: Noto Sans Arabic,
  drawn to pair with Noto Sans, is 0.92 of its size beside Source Sans 3).
  Unscaled, the Arabic text stood about 8% taller than the Latin words,
  math and code beside it, and its marks added `\lineskip` between lines,
  so Arabic decks fitted about one size step smaller than English (mean
  frame size 8.9 pt against 9.7 pt for English in a 6-deck sample; 9.65 pt
  scaled).
- A deck takes about 15 s; `--tree` runs `--workers` decks in parallel and
  skips decks whose PDF and zip are newer than the `.qmd` and the tools.

### Outputs

Rendered decks live at:

```
_slides/<fw>/<chapter>/<file>.html
_slides/<fw>/<chapter>/<file>.pptx     # PowerPoint version
_slides/<fw>/<chapter>/<file>.pdf      # Beamer PDF
_slides/<fw>/<chapter>/<file>-latex.zip  # its LaTeX source
_slides/<fw>/<chapter>/<file>_files/   # libraries
_slides/<fw>/img/outputs/              # injected output images
```

Open one in a browser to view. For batch sharing, copy the whole
`_slides/<fw>/` tree.

### Executing notebooks locally (Apple Silicon)

Slide *rendering* is CPU-only and needs no framework. But the outputs a
deck shows come from **executed** notebooks (the committed `outputs/`
store), and execution now also works on a Mac: all four frameworks have
arm64 CPU builds wired into UV (`pyproject.toml` darwin extras + the macOS
mxnet wheel from the smolix/mxnet release). So one laptop can run a section
end-to-end:

```bash
make venv-pytorch venv-jax venv-tensorflow venv-mxnet   # one-time, per fw
# execute one notebook per framework (CPU; force the slots so no GPU is assumed):
make -B _notebooks/pytorch/chapter_x/foo.executed NUM_GPUS=0 GPU_SLOTS=0 CPU_SLOTS=2
# … repeat for jax/tensorflow/mxnet, then bless into the committed store:
make capture-outputs FILES=chapter_x/foo.md
```

After capture, `make slides` (or the book render) picks the new outputs up
by cell id. This means a deck built from freshly-edited cells no longer
needs the GPU box just to refresh outputs — author, execute, capture, and
build all on the Mac. (`tools/check_runtime_deps.py` has a darwin branch:
no CUDA/`ldd`, just an import smoke-test.)

---

## Migration & deploy (north-star rollout)

The switch from the old decks to north-star is **gradual and
source-driven**: a deck goes live in its north-star form only when one
exists; every other deck stays as the old deck, frozen, until upgraded.

- **What counts as north-star is auto-detected.** `tools/northstar_slides.py`
  flags a deck as north-star iff its `<!-- slides -->` block uses the
  vocabulary (`.cover`/`.divider`/`.kicker`/`@fig:`/`.cols`/`.d2l-note`).
  Rewrite a block → the deck becomes eligible automatically; no allowlist.
  `python tools/northstar_slides.py . ` prints the migration count.
- **Deploy substitutes only the north-star decks.**
  `tools/stage_northstar_slides.sh` overlays just those decks (+ the
  refreshed index, the new content-hashed theme CSS, and any plot assets
  they reference) onto `_book/slides/`, leaving the legacy decks untouched;
  `tools/upload_northstar_r2.sh` then pushes *only* that staged set to the
  `staging-d2l` R2 bucket (region `auto`). Legacy decks on the bucket are
  never overwritten.
- **One-off legacy fix:** `tools/patch_slides_navlink_r2.sh` patches the
  in-deck navbar "Slides" link on already-live legacy decks in place
  (byte-precise, idempotent) — the source overlay is fixed, but frozen
  decks need the in-place touch.

The in-deck chrome (`_d2l-slides-overlay.html`) uses paths relative to a
deck at `slides/<fw>/<chapter>/<file>.html` (3 dirs under root): the slides
landing is `../../index.html`, book home `../../../index.html`. Keep that
depth correct when editing the overlay.

---

## Authoring patterns

### Quality rules (learned building §2.1, §2.3, §2.4)

`ndarray.md`, `linear-algebra.md`, and `calculus.md` are the reference
decks; `docs/slides/north-star.html` is the visual bar. When authoring or
regenerating a deck:

1. **Teach the idea — diagram first.** Lead each slide with the picture of
   its one idea (a shape, a region, a tangent, a computational graph),
   then a minimal cell and a one-line caption. A slide that is mostly text
   or mostly code is wrong. Calculus is the model: 6 geometric diagrams
   carry the chapter; code is incidental.
2. **Build fresh to the bar.** A pre-existing `<!-- slides -->` block is a
   *source of ideas*, not a target — the north-star rewrite is markedly
   better than what it replaced. Cover, dividers, kickers, In/Out cards,
   2-col diagram pairings, callouts.
3. **Curate; one idea per slide.** Follow the notebook's teaching order
   but drop cells that don't teach (e.g. an `axis=[0,1]` cell redundant
   with the per-axis slide). Trim noisy output.
4. **Check per-framework *framing*, not just code.** Inspect all four
   `outputs/<fw>/…json` and the `#@tab` source. Where a concept itself
   differs (JAX immutability; TF `Variable`/`tf.function`; NumPy
   shared-vs-copy; **PyTorch gradient accumulation vs reset elsewhere**)
   write `only=`/`except=` scoped slides — and a framework diagram variant
   if needed. Where only code/output differ, one shared slide suffices.
   (Linear algebra and calculus needed *zero* scoped slides; ndarray
   needed several; autograd will too.)
5. **`. . .` fragments work only at slide top level — never inside a
   `::: {.col}`** (they render as a literal "..."). In a two-column
   slide, stack the cells or show one; put progressive reveals on
   full-width slides.
6. **Fit 720 px.** Verify with the overflow sweep (below) — no slide's
   `scrollHeight` should exceed the deck height. If a slide is too tall:
   shorten the intro, make a verbose setup cell `@-` (code-only), split
   it into two slides (`only=`-scoped continuations), or widen the
   content column. Don't rely on per-slide scrollbars. A long text output
   is cut to its box's rows automatically (*Output injection*); to show
   more of it, use `layout="tall-output"` (13 rows), or split an output of
   several items with `[out=…]` (one printed stream is a single item).

   **Splitting a long cell.** When one cell is the problem, show it in
   parts on consecutive slides (see *Code-cell placeholders*): code lines
   with `@-<id>[1-24]` then `@<id>[25-]` (the second part brings the
   output), or two stacked plots with `@!<id>[out=1]` then
   `@!<id>[out=2-]`. Cut code at a block boundary where you can; a
   fragment that starts mid-block still highlights, it just reads worse.
   `gen_slides.py --show-cell <id>` prints the numbers to cut at.
7. **Mind column width.** Cells with matrix/verbose output and long code
   need a *wide* content column; column **prose** is shrunk so it doesn't
   wrap to orphaned words. Wide-short diagrams should be redesigned
   portrait rather than squeezed.
8. **Verify across all four frameworks**, then hand to a human and
   iterate.

Overflow / scroll sweep (run in the rendered deck's console, or via
Playwright):

```js
const H = Reveal.getConfig().height;
[...document.querySelectorAll('.reveal .slides section.slide, .title-slide')]
  .filter(s => s.scrollHeight > H + 4)
  .map(s => s.querySelector('h2')?.textContent);   // → [] when clean
```

### Convert an existing slide deck to the new format

Inline `[**…**]` / `(**…**)` / `[~~…~~]` / `(~~…~~)` markers were
removed in favor of slide divs. If you find old markers in source,
run:

```bash
python tools/migrate_slide_markers.py
```

This converts them to a `<!-- slides -->` section with one `.slide`
div per slide group. The script is idempotent — files that already
have a `<!-- slides -->` section are left alone.

### Add a new slide

1. Open `chapter_x/foo.md`.
2. Scroll to the `<!-- slides -->` section (or add one near the
   bottom if missing).
3. Use the `slide` snippet to insert a new `.slide` div.
4. Add prose. Use `@<id>` placeholders to reference existing code
   cells, or write `pyin` snippets and let `add_cell_ids.py` assign
   IDs.
5. `Cmd+E Cmd+W` to preview.

### Reuse a code cell across decks

Same `@<id>` works in every framework's deck — the resolver picks
the right framework variant. To force a specific framework:
`@cell-id@pytorch`.

### Slide-only content

Any prose inside a `.slide` div that isn't echoed in the body is
slide-only by design — the book renderer strips the whole
`<!-- slides -->` section. There's no marker syntax for
"slide-only paragraph" anymore; just put it in a slide div.

### Hidden setup cells

Slides don't execute Python. If a deck depends on a setup cell that
isn't otherwise interesting to show, just don't reference it from a
slide div — the cell stays in source for the book and the executed
notebook, but doesn't appear in slides.

---

## Troubleshooting

### A callout renders without its `.warn` / `.rule` color

You used `::: {.callout}` — Quarto reserves that class and converts the
div into its own callout component, dropping your modifiers. Use
`::: {.d2l-note}` / `{.d2l-note .warn}` / `{.d2l-note .rule}` instead.

### A diagram renders as scrambled text / stray tags

The SVG was parsed as Markdown (so `[…]` in labels became links and `'`
a smart quote). `@fig:` already wraps the SVG in a `{=html}` raw block to
prevent this — only an issue if you hand-place a raw `<svg>` in a deck;
wrap it in a ` ```{=html} ` block.

### A `. . .` shows up as a literal "..."

It's inside a `::: {.col}` — fragment pauses work only at the slide's top
level. Move it out of the column, or restructure the slide.

### Slides don't rescale with the window

Reveal scales the slide canvas to fit; the **navbar** is scaled to match
by `_d2l-slides-overlay.html`. Don't set `scrollable: true` (per-slide
scroll containers fight the fit-to-window scaling), and don't pin a
`height`/`min-height` on `.reveal .slides` or a section.

### "@cell-id has no variant for `<fw>`"

The placeholder references a cell that doesn't exist for this deck's
framework. Either:
- The cell is `#@tab pytorch`-only and you're building the JAX deck.
  Use `@cell-id@pytorch` to force the PyTorch variant, or accept the
  warning and let the deck render without the cell.
- The cell has been removed; update or delete the placeholder.

### "placeholder @cell-id references unknown cell ID"

Linter warning. Either you typo'd the ID or the cell hasn't been
written yet. Run `tools/add_cell_ids.py` if a new fence is missing
its ID.

### Cell IDs in citation warnings during HTML build

```
[WARNING] Citeproc: citation gd-learning-rate-2 not found
```

Caused by Quarto's chunk-label processing. These are **warnings**,
not errors — the book still builds. Cell IDs without a `fig-`,
`tbl-`, `sec-` prefix are seen by Citeproc as unresolved citation
keys. Safe to ignore.

### "Unexpected end of JSON input" / "Address already in use"

Race conditions when running `make -j4 slides` (parallel renders
contending on Quarto's per-project cites cache, or ipykernel port
binding). The slide builder retries once on these transient errors.
A `RETRY OK` log line marks recoveries. If a deck still fails after
the retry, run that one alone:

```bash
make slides-jax SLIDES_FILTER="chapter_x/foo.md"
```

### Slide preview won't reload

`watch_slides.py` requires the `watchdog` Python package:

```bash
.venv-pytorch/bin/pip install watchdog
```

Or use any framework venv that's already synced.

### VS Code picks the wrong kernel

Make sure `make kernels` was run after the venvs were synced. Open
the notebook, click the kernel selector in the top-right, and pick
`d2l (<framework>)`. The next time it'll auto-select via
`metadata.kernelspec.name`.

---

## File locations

```
chapter_*/<file>.md                Source: book content + <!-- slides --> section
_d2l-slides.scss                   Slide styling/layout SCSS (root of repo)
_d2l-slides-overlay.html           Navbar + presenter button + nav-scale hook
docs/slides/north-star.html        The visual exemplar (the bar)
diagrams/<chapter>.mjs             DOM-free SVG diagram builders
diagrams/{engine,registry,render}.mjs   helpers · id→fn map · render CLI
img/auto/<id>.svg                  Rendered diagrams (committed)
_slides/<fw>/<chapter>/<file>.qmd  Generated slide source (gitignored)
_slides/<fw>/<chapter>/<file>.html Rendered deck (gitignored)
_slides/<fw>/img/outputs/          Injected output images (gitignored)

tools/add_cell_ids.py              Assigns/maintains #<id> on code fences
tools/migrate_slide_markers.py     One-shot: inline markers → slide divs
tools/strip_tab_all.py             One-shot: removes #@tab all / %%tab all
tools/gen_slides.py                Generates and renders slide .qmd (@fig/@-/@!/[...], only=/except=)
tools/inject_outputs.py            Injects notebook outputs (slides mode)
tools/audit_slides.py              Teachability/overflow audit (@fig/@-/@! aware)
tools/test_slide_cell_split.py     Tests for `@<id>[lines, out=items]` (incl. one real render)
tools/watch_slides.py              Live preview daemon
tools/lint_source.py               Source linter
tools/sync_back.py                 Notebook → source sync
tools/northstar_slides.py          Auto-detects which decks are north-star (migration gate)
tools/stage_northstar_slides.sh    Overlays only north-star decks → _book/slides/
tools/upload_northstar_r2.sh       Surgical R2 upload of the staged north-star set
tools/patch_slides_navlink_r2.sh   One-off: fix in-deck Slides nav link on live legacy decks
tools/build_slides_index.py        Slides landing page (in the book's frame) + manifest

.vscode/                           Workspace settings, keybindings, snippets
.vscode-extension/                 d2l-tools VS Code extension source
```
