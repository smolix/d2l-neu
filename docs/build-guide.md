# Build guide

Start here if you need to build, re-run or publish any part of the book and
have no prior context. This page gives the mental model, the vocabulary and
step-by-step recipes for the common tasks. The details and the reasons behind
them are in the reference, [`build-system.md`](build-system.md); the notebook
scheduler has its own reference, [`notebook-scheduler.md`](notebook-scheduler.md).
Every command here was checked against the Makefile, `make/*.mk` and `tools/`
on 2026-11-12.

`make` means GNU Make 4.3 or newer. On macOS the system `make` is 3.81 and the
Makefile stops with an error; install `gmake` (`sudo port install gmake`) and
type `gmake` wherever this page says `make`.

## 1. The mental model

The book is built in two halves that meet in one committed directory,
`outputs/`.

- **Execution** turns each source file into one Jupyter notebook per framework
  (PyTorch, TensorFlow, JAX, MXNet), runs the notebooks, and *captures* their
  outputs into `outputs/`. It needs the framework venvs and, for most
  notebooks, NVIDIA GPUs. A full run takes 2.5 to 3 hours on the 4×RTX 4090 box.
- **Rendering** turns the source files plus `outputs/` into the HTML book,
  PDFs, slides and notebook downloads. It never executes code (Quarto runs with
  `execute.enabled: false`) and needs only `.venv-build` (Quarto), so it runs
  on any laptop.

```mermaid
flowchart LR
    src["chapter_*/*.md<br/>source (committed)"]
    lib["d2l/*.py + d2l/_blocks/<br/>make lib"]
    nb["_notebooks/&lt;fw&gt;/*.ipynb<br/>make notebooks"]
    run["executed notebooks<br/>+ .executed stamps<br/>scheduler (GPU box)"]
    store[("outputs/<br/>committed store")]
    gate{"freshness gate<br/>audit_outputs.py"}
    html["_book/ (HTML)"]
    pdf["_pdf/ (PDFs, part PDFs)"]
    slides["_slides/ (decks)"]
    zips["notebook zips,<br/>hosted notebooks"]
    pub["R2 site, Colab branch"]
    src --> lib
    src --> nb
    lib --> run
    nb --> run
    run -->|make capture-outputs| store
    src --> gate
    store --> gate
    gate -->|make html| html
    store --> pdf
    store --> slides
    store --> zips
    html --> pub
    pdf --> pub
    zips --> pub
```

Three facts explain most of the build's behaviour:

1. **The render reads only `outputs/`.** Re-executing a notebook changes
   nothing in the book until you run `make capture-outputs` and commit the
   result. `make all` executes but does not capture.
2. **Outputs are keyed by stable cell ID.** Every Python code fence in a
   source file carries a `#<id>` that never changes; the store, the slides
   and the HTML all look outputs up by that ID.
3. **"Stale" means the code changed, not the output.** A notebook is stale
   when the code that produced its stored outputs differs from the current
   code, library or framework version. A training plot that would look
   different on a re-run is not stale.

### Directories

| Path | What it holds | In git? | Made by |
|---|---|---|---|
| `chapter_*/*.md` | Source of truth: prose, code cells, slides | yes | you |
| `chapter_*/*.qmd` | Quarto input for the HTML book | no | `d2l_preprocess.py` (`make html`) |
| `d2l/torch.py`, `tensorflow.py`, `jax.py`, `mxnet.py` | The `d2l` library imported by every notebook. The header above the `#####   WARNING` line is hand-written; the rest is generated from `#@save` blocks | yes | `make lib` |
| `d2l/_blocks/<fw>/*.py` | One shard per library symbol, used only for freshness | no | `make lib` |
| `_notebooks/<fw>/<chapter>/` | Generated `.ipynb`, `.executed` stamps, `.d` dependency lists, `.provenance.json` sidecars, `MANIFEST.mk` | no (scratch) | `make notebooks`, execution |
| `outputs/<fw>/<chapter>/<file>.json` | Captured text outputs and fingerprints, one manifest per notebook | yes | `make capture-outputs` |
| `outputs/<fw>/<chapter>/<file>/` | Captured images | yes (Git LFS) | `make capture-outputs` |
| `img/*.svg`, `img/auto/` | Book figures and slide diagrams | yes | figure generators, `diagrams/` |
| `_book/`, `_pdf/`, `_slides/`, `_hosted_notebooks/` | Rendered products | no | render targets |
| `img/outputs/`, `_pdf/<fw>/img/outputs/` | Render scratch | no | render targets |
| `logs/` | One log per target and run, `logs/<target>-YYYYMMDD-HHMMSS.log` | no | every recipe |
| `data/` | Downloaded datasets; kept by `make clean` | no | notebooks |
| `.venv-<fw>`, `.venv-lm`, `.venv-build` | One venv per framework; `.venv-lm` for the Language Models part (`chapter_lm-*`); Quarto | no | `make venv-<fw>`, `make venv-lm`, render targets |

## 2. Glossary

**Source file.** A `chapter_*/<file>.md`. Code cells are fenced
` ```{.python .input} ` blocks; `#@tab pytorch` (or `%%tab`) limits a cell to
some frameworks, untagged cells belong to all of them.

**Cell ID.** The `#<id>` on each code fence, assigned once by
`tools/add_cell_ids.py` and never renumbered. The store, slides (`@<id>`) and
HTML injection all key on it ([§4.2](build-system.md#42-the-one-index-that-matters-cell-id--output)).

**Stamp.** An empty file whose modification time records that a step ran.
The important one is `_notebooks/<fw>/<chapter>/<file>.executed`, touched
after a notebook executes successfully; Make and the scheduler re-run a
notebook when its stamp is missing or older than its `.ipynb` or a shard in
its `.d` file. Others: `.preprocess.stamp`, `d2l/.built`,
`_notebooks/<fw>/.generated`, `_slides/<fw>/.built`, `.figstamps/`.

**Manifest.** `outputs/<fw>/<chapter>/<file>.json`: the captured outputs of
one notebook in one framework, keyed by cell ID. Text is stored inline,
images as files next to it ([§2](build-system.md#2-the-committed-outputs-store-outputs)).

**Fingerprint.** A hash that stands for the code behind an output.
`code_fingerprint` (per cell) hashes that cell and every earlier code cell, so
editing cell 3 changes cells 3 to N. `d2l_lib_fingerprint` (per notebook)
hashes the library shards the notebook uses ([§3.1](build-system.md#31-the-two-freshness-signals)).

**Provenance.** The manifest's `provenance` block: `framework_version` (the
public version only, e.g. `torch==2.11.0`) and `d2l_lib_fingerprint`. Every
successful execution also writes an *execution sidecar*,
`_notebooks/<fw>/<chapter>/<file>.provenance.json`, recording the fingerprints
it ran under; capture checks it.

**Stale.** A notebook whose framework version, library fingerprint or any
cell's code fingerprint differs from the current tree, or that has code but no
manifest. *Hard* stale: a stale cell has text output (the page would print a
wrong value). *Soft* stale: only images are affected (an old but valid
sample) ([§3.2–3.3](build-system.md#32-stale--code-or-provenance-drift)).

**Capture (bless).** `make capture-outputs [FILES=...]`: copy outputs from
`_notebooks/` into `outputs/` and recompute fingerprints. Capture refuses
notebooks whose sidecar shows they ran under a different library or source
([§3.5](build-system.md#35-regenerated-when-a-new-render-occurs-the-requirement-made-concrete)).

**Freshness gate.** `tools/audit_outputs.py --verify-fresh`, the first step
of `make html`. It fails on hard-stale notebooks the host could re-run,
on orphaned cell IDs, on locked notebooks with changed code and on
unmaterialized LFS images. Slides and PDFs have no gate of their own.

**Host-capability tier.** Each notebook is classed `cpu`, `gpu` or
`multi-gpu`. The gate only fails on stale notebooks the host has enough GPUs
to re-run; the rest become warnings. A laptop therefore always renders
([§3.3a](build-system.md#33a-host-capability-aware-gate-render-anywhere)).

**Scheduler slot.** The unit `tools/notebook_scheduler.py` allocates: one GPU
slot per 7.5 GiB of each GPU's memory (3 per RTX 4090), one CPU slot per 8
cores. A notebook takes one slot unless it is listed as heavy, multi-GPU,
full-card or whole-box in `tools/runtime_env.py`
([notebook-scheduler.md §2](notebook-scheduler.md#2-per-notebook-resource-requirement)).

**`#@save` and shards.** A `#@save` comment in a code cell copies that
block into the `d2l` library (`make lib`, `tools/build_lib.py`). The library
is also split into one shard per symbol under `d2l/_blocks/<fw>/`; each
notebook's `.d` file lists the shards it reaches (transitively), which is how
a library edit marks exactly its users stale ([§3.4](build-system.md#34-the-d2l-save-ripple-made-precise)).

**`LIB_ONLY` files.** Source files listed in `LIB_ONLY_FILES` in
`tools/build_lib.py` that contribute `#@save` blocks to the library but are not
rendered or executed ([§3.4a](build-system.md#34a-build-only-library-sources-lib_only_files)).

**Lock.** A `<!-- execution: locked; requires: ... -->` line in a source
file. Builds then reuse the captured outputs instead of executing the notebook
([§3.7](build-system.md#37-locked-notebooks)).

**Materialize.** What a build does instead of executing a locked notebook:
it writes the stored outputs into the freshly generated `.ipynb` and touches
the stamp, so everything downstream works unchanged.

**Part PDF.** A PyTorch PDF of one part of the book (Basics, Advanced,
Language Models, Mathematics), cut out of the full PyTorch PDF by
`make pdf-parts` ([§6.6a](build-system.md#66a-per-part-pdfs-make-pdf-parts)).

**Hosted (Colab) notebooks.** Notebooks with a setup cell that installs pinned
packages and downloads the revision-pinned `d2l` helper, built by
`make hosted-notebooks` into `_hosted_notebooks/` and published to the
orphan `notebooks` branch by `make publish-colab`. The *notebook zips*
(`make notebook-zips`, `_book/notebooks/d2l-<fw>.zip`) are the offline
download ([§6.4.1](build-system.md#641-hosted-notebook-environment-contracts)).

## 3. Setup and target overview

```bash
./bootstrap.sh            # once per clone: git-lfs, node, .venv-build; pulls LFS images
./bootstrap.sh --pdf      # also TeX Live + rsvg-convert, for PDFs
make detect               # print GPUs, cores, RAM and the slot plan
make venv-pytorch         # a framework venv, only to execute notebooks
make venv-lm              # the Language Models part's venv (chapter_lm-*)
make help                 # the target list
```

The Language Models part (`chapter_lm-*`) runs in its own venv, `.venv-lm`:
PyTorch on the book's torch pin plus Transformers 5.22.2, `huggingface-hub`,
`accelerate`, the OpenAI client and scikit-learn (the `lm` extra in
`pyproject.toml`). No other venv carries these packages. Those notebooks are
still PyTorch notebooks everywhere else: stamps under `_notebooks/pytorch/`,
manifests under `outputs/pytorch/`, freshness keyed on the torch version.
`make _notebooks/pytorch/chapter_lm-<x>/<f>.executed` and the scheduler pick
`.venv-lm` by themselves; `make kernels` registers a `d2l-lm` kernel, which
the generated `chapter_lm-*` notebooks name. A Transformers or OpenAI bump
stales nothing (the audit only warns); re-run the part by hand after one.
Details: [`build-system.md` §6.4.2](build-system.md#642-execution-venvs-one-per-framework-plus-venv-lm).

| Target | What it does | Executes notebooks? | Needs |
|---|---|---|---|
| `html` | Freshness gate, then render `_book/` from `outputs/` | no | any host |
| `slides`, `slides-<fw>` | Render slide decks into `_slides/` | no | any host |
| `pdfs`, `pdf-<fw>` | Full-book PDFs into `_pdf/<fw>/` and `_book/pdf/` | no | XeLaTeX, rsvg-convert |
| `pdf-parts` | Part PDFs from the PyTorch book | no | as `pdf-pytorch` |
| `all-quick` | `lib`, `notebooks`, then slides, html, pdfs, part PDFs, zips, artifact check | no | any host + TeX |
| `lib` | Rebuild `d2l/*.py` and the shards | no | any host |
| `notebooks`, `notebooks-<fw>` | Generate `.ipynb` files (no execution) | no | `.venv-build` |
| `_notebooks/<fw>/<ch>/<f>.executed` | Execute one notebook | yes | that venv (`.venv-lm` for `chapter_lm-*`); GPU if it is a GPU notebook |
| `run-notebooks-<fw>`, `run-all-notebooks` | Execute every notebook whose stamp is stale | yes | GPU box |
| `capture-outputs [FILES=...] [UNLOCK=1]` | Copy executed outputs into `outputs/` | no | any host |
| `audit-outputs` | Report stale notebooks and integrity problems | no | any host |
| `refresh-stale` | Re-execute what the audit calls stale, then capture it | yes | GPU box |
| `render-fresh` | `refresh-stale`, then slides, html, pdfs, part PDFs | yes | GPU box |
| `all` | `lib`, `notebooks`, `run-all-notebooks`, then the `all-quick` render (no capture) | yes | GPU box, 2.5 to 3 h |
| `locks`, `rerun-locked FILES=...` | List locked notebooks; execute named ones | `rerun-locked` only | its hardware |
| `figures` | Re-run changed figure generators | no | `.venv-pytorch` |
| `deploy` | `all-quick`, then `publish-colab` and `upload-r2-delete` | no | credentials |
| `test-trap` | CPU regression tests for freshness, library deps, locks and venv routing | no | any host |
| `test-lm` | CPU unit tests of the Language Models library code (`tools/test_lm_*.py`, `test_build_lib_async.py`) | no | `.venv-lm` |
| `upload-data FILES=... PREFIX=lm/` | Upload versioned `DATA_HUB` artifacts to the `d2l-data` bucket; prints URL and sha1 | no | `~/.config/d2l/r2-data.env`, `aws` |
| `clean`, `veryclean` | Delete build products; `veryclean` also `data/` and `logs/` | no | any host |

## 4. Recipes

Each recipe lists the commands, what success looks like, and the common
failures. Replace `chapter_x/foo.md` with your file and `pytorch` with the
framework.

| Task | Recipe |
|---|---|
| Render the book on a laptop | [4.1](#41-render-the-book-on-a-laptop) |
| Change prose, captions or slides only | [4.2](#42-change-prose-only) |
| Re-run one notebook and show its new output | [4.3](#43-change-a-code-cell-and-refresh-its-outputs) |
| Change library (`#@save`) code: what to re-run | [4.4](#44-change-a-save-library-function) |
| Add, split or move a section | [4.5](#45-add-split-or-move-a-section) |
| Add a figure | [4.6](#46-add-a-figure) |
| Full rebuild; failed notebooks after `make all` | [4.7](#47-full-rebuild-on-the-gpu-box) |
| Keep a paid-API or A100 notebook from re-running | [4.8](#48-lock-an-expensive-notebook-paid-api-a100-multi-node) |
| PDFs and part PDFs | [4.9](#49-build-pdfs-and-part-pdfs) |
| Inspect the state of a notebook run | [4.10](#410-diagnose-a-notebook-run-you-did-not-start) |
| Publish (R2, Colab, forum) | [4.11](#411-publish) |
| Publish a data file for a `DATA_HUB` entry | [4.13](#413-publish-a-data-artifact-data_hub) |
| Delete data files no branch or tag names | [4.13a](#413a-pruning-unreferenced-lm-data) |
| `make html` says outputs are stale | [4.12](#412-diagnose-a-stale-or-failing-freshness-gate) |
| Build a translated edition, or build in another checkout | [4.14](#414-build-a-translated-edition-or-in-any-checkout) |
| Build or publish the staging book (new Language Models part) | [4.16](#416-the-two-books-release-and-staging) |
| Cut an English release tag (`en-YYYY.MM.DD`) | [4.15](#415-cut-an-english-release) |

### 4.1 Render the book on a laptop

```bash
./bootstrap.sh                          # once
make notebooks                          # optional: lets the gate see code edits
make html                               # about 10 to 15 minutes
python3 -m http.server 8000 -d _book    # http://localhost:8000/
```

Success: the run ends with `Output: _book/index.html`. Warnings about stale
GPU notebooks are expected on a laptop; they render from the store.

Common failures:

- `GNU Make >= 4.3 required`: use `gmake`.
- `FAIL (verify-fresh): N committed output image(s) are unmaterialized
  Git-LFS pointers`: run `git lfs pull`.
- `FAIL (verify-fresh): ... stale INLINE outputs you can re-run on this host`:
  see [4.12](#412-diagnose-a-stale-or-failing-freshness-gate).

The gate compares the store against the generated notebooks. Without
`_notebooks/` (a fresh clone) it can only detect missing manifests and library
drift, not edited code; `make notebooks` needs only `.venv-build`.

### 4.2 Change prose only

```bash
$EDITOR chapter_x/foo.md
python3 tools/lint_source.py chapter_x/foo.md
make html
make slides-pytorch SLIDES_FILTER=chapter_x/foo.md     # if the slides changed
```

Nothing re-executes: only code cells enter a fingerprint, so prose, captions,
references, exercises and slide text never make a notebook stale. If
`slides-pytorch` says it is up to date, force it with `make -B`.

Common failures: the linter reports a `$` closed directly before a digit or an
`:eqlabel:` that does not attach (both break the PDF; CLAUDE.md "Gotchas");
an unbalanced `]` in a figure caption detaches its label.

### 4.3 Change a code cell and refresh its outputs

Do this for every framework the cell belongs to (an untagged cell belongs to
all of the file's frameworks: `ls outputs/*/chapter_x/foo.json` lists them).
To see whether a notebook runs on CPU or needs a GPU (after any `make` run has
written the `MANIFEST.mk` files):

```bash
awk '/chapter_x\/foo\.executed/ {print $1}' _notebooks/*/MANIFEST.mk
# EXECUTED_CPU_pytorch → CPU notebook; EXECUTED_GPU_… / EXECUTED_MULTI_GPU_… → needs 1 / 2 GPUs
```

CPU notebooks re-run on any host, a Mac included; GPU notebooks need a GPU
host. The first execution in a framework creates `.venv-<fw>` (several GB of
wheels on Linux); the first `chapter_lm-*` notebook creates `.venv-lm`.

```bash
$EDITOR chapter_x/foo.md
python3 tools/add_cell_ids.py chapter_x/foo.md        # IDs for new cells
python3 tools/lint_source.py chapter_x/foo.md
rm -f _notebooks/pytorch/chapter_x/foo.executed       # force the re-run
make _notebooks/pytorch/chapter_x/foo.executed        # regenerate + execute
python3 tools/capture_outputs.py --frameworks pytorch chapter_x/foo.md
git diff --stat outputs/                              # review what changed
make html
git add chapter_x/foo.md outputs/ && git commit
```

When you re-ran every framework of the file, `make capture-outputs
FILES=chapter_x/foo.md` captures all of them at once. It captures every
generated notebook of that file, so do not use it after re-running only some
frameworks: a generated but unexecuted notebook would overwrite good outputs.

Success: `make` exits 0 and the stamp exists; capture prints `Captured N
notebooks`; `python3 tools/audit_outputs.py --stale` no longer lists the file.

Common failures:

- The notebook fails. Make stops without a stamp; the cause is in
  `logs/nb-errors/<fw>/<chapter>/<file>.log`, the full run in
  `logs/run-<fw>-*.log`. Fix the code; never comment out the failing call.
- `REFUSING to capture ... (the freshness-disagreement trap)`: the executed
  notebook ran under an older library or source. Re-run it, then capture.
- A memory-heavy JAX notebook runs out of GPU memory when started directly
  (a direct `make` uses a fixed 40% memory fraction). Run it through the
  scheduler, which sizes the fraction to the slots it reserves:

  ```bash
  rm -f _notebooks/jax/chapter_x/foo.executed
  python3 tools/notebook_scheduler.py --files chapter_x/foo.md --frameworks jax
  ```

`make -B _notebooks/...executed` also forces a re-run, but `-B` remakes every
prerequisite as well: it runs `uv sync` on `.venv-<fw>` and `.venv-build`,
rebuilds the library and regenerates the notebook. Deleting the stamp is
cheaper and also catches cells that were only moved or deleted, which do not
change the `.ipynb` timestamp.

### 4.4 Change a `#@save` library function

A `#@save` block is part of `d2l/<lib>.py`, which other notebooks import,
possibly in other chapters and frameworks.

```bash
$EDITOR chapter_y/bar.md                 # the #@save block
make lib                                 # rewrites d2l/*.py and the shards
git diff --stat d2l/                     # which libraries changed
make notebooks                           # so the audit can compare code
python3 tools/audit_outputs.py --stale   # every source file now stale
make audit-outputs                       # same, with framework and reason
```

Who goes stale: every notebook whose `.d` file lists a changed shard,
directly or through another library symbol (for example everything that
trains with `d2l.Trainer` when `ProgressBoard` changes). The reason column
reads `d2l_lib_fingerprint: sha256:... → sha256:...`. The audit does not see
changes to `d2l/__init__.py`, to package versions other than the framework's,
or to datasets ([§3.4](build-system.md#34-the-d2l-save-ripple-made-precise)).

Before any re-run, read every caller of the changed symbol
(`grep -rn "d2l.<name>" chapter_*/`): a library change is a change to all of
them. Then, on the GPU box:

```bash
ulimit -u 8000
make refresh-stale          # rm the stale stamps, execute them, capture them
```

`refresh-stale` captures even when some notebooks failed. Check the
`=== scheduler done: N/N ok, 0 failed ===` line; if anything failed, restore
its manifests (`git checkout -- outputs/<fw>/<chapter>/<file>.json
outputs/<fw>/<chapter>/<file>/`), fix it and re-run it as in 4.3. Commit the
source, `d2l/*.py` and `outputs/` together.

On a host with fewer GPUs than some stale notebooks need, do not use
`refresh-stale` or `run-all-notebooks`: the scheduler never skips a notebook
it cannot place and waits for ever once the rest is done. Re-run the CPU
notebooks one by one as in 4.3 and leave the rest to the GPU box.

Helpers used only by the Advanced part (chapters 9 to 17) are tagged
`#@tab pytorch, jax`; an untagged helper adds TensorFlow and MXNet copies and
makes those frameworks stale too. Language Models helpers (`chapter_lm-*`) are
tagged `%%tab pytorch`, import `transformers`, `openai` and the like inside
their functions (`import d2l.torch` must work without them), and come with CPU
tests in `tools/test_lm_*.py`: run `make test-lm` after `make lib`.

`DATA_HUB` entries are tracked per key: a notebook depends on an entry only if
its code, or a library function it calls, names the key as a string literal
(`d2l.download('ptb')`, `d2l.TokenEmbedding('glove.6b.100d')`). Registering a
new key stales nothing; changing an entry's URL or sha1 stales exactly the
notebooks that name it. Write keys out whole, never as `f'...{x}'`
([§3.4](build-system.md#34-the-d2l-save-ripple-made-precise)).

### 4.5 Add, split or move a section

1. **Files.** Create or `git mv` the `.md`. The first line is `# Title`
   followed by `:label:`sec_...``. Keep a moved section's label.
2. **Order and numbers.** Add the file to `_quarto.yml` and to
   `CHAPTER_NUMBERING` in `tools/d2l_preprocess.py` at the same position, and
   renumber the `[N, k]` entries after it. A file missing from the map renders
   unnumbered; dict order that differs from `_quarto.yml` silently
   misnumbers the PDF ([§4.1](build-system.md#41-execution-independent-numbering--cross-references)).
3. **Cell IDs.** Run `python3 tools/add_cell_ids.py chapter_x/new.md`. Cells
   that move keep their IDs; never edit an ID by hand.
4. **Labels and references.** Refer with `:numref:` only. A `subsec_X` label
   must not share its stem with a `sec_X` label (both become `sec-X`). Check
   with `python3 tools/lint_source.py --corpus`.
5. **Library.** Moving a `#@save` block under a different `:label:` changes
   its shard (the "Defined in" docstring) and stales its users; check with
   `make lib && git diff --stat d2l/` and 4.4.
6. **Outputs.** A new or renamed file has no manifest, which the gate treats
   as stale. A split leaves orphaned cell IDs in the old file's manifest,
   which fails the gate. Execute and capture both files (4.3) and
   `git rm -r` the manifests and image directories of files that no longer
   exist.
7. **Slides and forum.** Each file has its own `<!-- slides -->` section.
   New pages get a forum topic (4.11).
8. **Check.** `make html`; `img/front-book-org.svg` shows chapter numbers and
   is redrawn by `tools/gen_mdl_front_figures.py` (then `make figures`).

### 4.6 Add a figure

Illustrative figures are SVGs produced by committed matplotlib generators,
never drawn in a notebook cell. Follow the `mdl-figure` skill and the figure
rules in CLAUDE.md ("Content authoring"):

```bash
$EDITOR tools/gen_mdl_<chapter>_figures.py
make figures                                   # re-runs changed generators only
/opt/local/bin/rsvg-convert -z 2 img/mdl-<prefix>-<id>.svg -o /tmp/f.png   # look at it
git add tools/gen_mdl_<chapter>_figures.py img/mdl-<prefix>-<id>.svg   # + img/auto/ twin if synced
```

`make figures` also syncs `img/auto/<id>.svg` (the copy `@fig` slides read)
from `img/<id>.svg` and fails if the two differ (`tools/sync_auto_figures.py`).

Include it as `![caption](../img/<id>.svg)` plus `:label:`fig_...``.
`make figures` uses `.venv-pytorch` and is never part of `all` or
`all-quick`. Generators are byte-idempotent: a second run must leave
`git diff img/` empty.

### 4.7 Full rebuild on the GPU box

```bash
ulimit -u 8000                       # default 4096 threads is too few
make clean                           # optional: a pristine run; keeps data/
setsid nohup bash -c 'ulimit -u 8000; make all' \
    > logs/all-manual-$(date +%Y%m%d-%H%M%S).out 2>&1 < /dev/null &
```

Detach long runs as above (or use `tmux`): a run tied to your shell or to an
agent's background task dies with it. Follow progress in
`logs/scheduler-*.log`; each notebook prints `OK (Ns) [GPU 2] (k/total done)`
or `FAIL`. Do not edit source `.md` files while it runs (a source change
regenerates notebooks mid-run), and do not start `make html` or another
render in the same tree.

Success: the scheduler log ends with `=== scheduler done: N/N ok, 0 failed
===`, and `make all` exits 0 after rendering everything. Then capture the
new outputs, which `make all` did not do:

```bash
make capture-outputs                 # all notebooks: only after 0 failed
make audit-outputs                   # expect "✓ no stale notebooks."
git add outputs/ d2l/ && git commit
make all-quick                       # re-render from the new store
```

Settings that matter on this box:

- **Shared GPUs.** If another user's jobs occupy the cards, add
  `D2L_GPU_LIVE_GATE=1` and fewer slots, e.g.
  `make all GPU_SLOTS_PER=2,2,2,2` ([notebook-scheduler.md §5](notebook-scheduler.md#5-configuration--overrides)).
- **Timeouts.** A notebook may run 3600 s by default; longer ones are listed
  in `NOTEBOOK_TIMEOUTS` in `tools/runtime_env.py`.
- **Thread limit.** `RuntimeError: can't start new thread` or
  `Resource temporarily unavailable` means `ulimit -u` was too low; the
  notebooks that never started are counted as failed
  ([§13](build-system.md#13-failure-modes--gotchas)).

#### If the run reports failed notebooks

`make all` still renders the book and then exits non-zero; a non-zero exit
does not mean nothing was built.

1. List the failures: the `FAILED:` lines at the end of the scheduler log, or
   `python3 tools/notebook_run_summary.py`.
2. Read the cause in `logs/nb-errors/<fw>/<chapter>/<file>.log`.
3. Decide whether it is the notebook or the load. A JAX notebook that hits
   the timeout, an MXNet "Build with USE_OPENCV=1" error, or a thread error
   under full load usually passes when run alone. A traceback in the
   notebook's own code is a bug: fix the source.
4. Re-run only the failures. A failed notebook has no stamp, so
   `make run-all-notebooks` executes just those (plus anything you edited);
   for one notebook use the scheduler command in 4.3.
5. Capture once the summary says `0 failed`. To capture earlier, name the
   files that passed with `FILES=`, never the failed one: capture would
   store whatever the failed run left behind, or refuse the whole call.

### 4.8 Lock an expensive notebook (paid API, A100, multi-node)

Locks keep notebooks that cost money or special hardware (paid API calls,
A100 or multi-node runs) from re-running in every build. The behaviour, error
messages and edge cases are in [§3.7](build-system.md#37-locked-notebooks).

Lock a notebook once its captured outputs are good:

```bash
# 1. capture it normally (4.3); a lock needs a manifest
# 2. add one line to the source, outside code fences:
#    <!-- execution: locked; requires: openrouter -->
python3 tools/lint_source.py chapter_x/foo.md   # validates the directive
make locks                                      # status should be "clean"
git commit chapter_x/foo.md
```

From then on every build materializes it from `outputs/` and the scheduler
prints `LOCKED (skipped)`. Prose edits are fine; editing a code cell makes
`make html` fail until you re-run it.

Re-run it on purpose and replace its outputs:

```bash
make rerun-locked FILES=chapter_x/foo.md FRAMEWORKS=pytorch
make capture-outputs FILES=chapter_x/foo.md UNLOCK=1
make locks
git add outputs/ && git commit
```

Capture right after the re-run: until then the paid outputs exist only in
`_notebooks/`, which `make clean` deletes. A library or framework-version
change between the re-run and the capture only warns; a code edit in between
makes capture refuse, and the re-run must be repeated. A locked re-run may take
6 hours per notebook (`LOCKED_TIMEOUT=<seconds>` changes it).

To unlock, delete the directive line. The next scheduler run then executes
every notebook that was materialized while locked; capture it as in 4.3.
`make capture-outputs` never captures a materialized notebook, so store
outputs cannot be re-blessed as if they came from a run.

### 4.9 Build PDFs and part PDFs

```bash
./bootstrap.sh --pdf          # once: xelatex + rsvg-convert
make pdf-pytorch              # one book → _pdf/pytorch/_pdf/Dive-into-Deep-Learning-pytorch.pdf
make pdfs                     # all four, one after another
make pdf-parts                # part PDFs → _book/pdf/parts/ (builds pdf-pytorch first)
python3 tools/check_book_artifacts.py
```

Each `pdf-<fw>` also copies its PDF into `_book/pdf/`. `all-quick` and `all`
build the four books in parallel (`-j$(RENDER_JOBS)` with a capped Quarto
heap; `make detect` shows `RENDER_JOBS`); do not add your own `-j` without
that cap. Never run a PDF build at the same time as `make html`: the HTML
render walks `_pdf/` and aborts when a PDF render deletes its scratch
directory ([§6.8](build-system.md#68-html-render--why-its-a-single-quarto-render-not-parallel)).

Common failures ([§6.6](build-system.md#66-pdf-build-xelatex-via-quarto--pitfalls-and-how-its-kept-green)):

- `ERROR: /tmp has only N MiB free`: free space in `$TMPDIR` (Quarto stages
  there; a full `/tmp` used to produce half-length books).
- `main.lua:7348` assertion: stale scratch PDFs; `make clean` or
  `find img/outputs _pdf/*/img/outputs -name '*.pdf' -delete`.
- LaTeX errors such as `Environment psmallmatrix undefined` or
  `\symcal allowed only in math mode`: source math problems, see §6.6.

### 4.10 Diagnose a notebook run you did not start

The scheduler, stamps and logs together tell you the state of `_notebooks/`:

```bash
python3 tools/notebook_run_plan.py --list     # stamps missing, per framework and pool
python3 tools/notebook_run_summary.py         # OK / FAILED per framework, last error
ls logs/nb-errors/*/                          # per-notebook failure logs
ps -eLf -u $USER | wc -l                      # threads in use, against ulimit -u
```

### 4.11 Publish

`make deploy` runs `all-quick`, then `publish-colab` and `upload-r2-delete`
(both run even if the other fails). The parts:

```bash
make upload-r2-dry-run        # what would upload to the staging-d2l bucket
make upload-r2                # incremental upload of _book/ (needs .env, aws)
make upload-r2-delete         # also delete bucket objects missing from _book/
make upload-r2-full R2_BUCKET=temporary-d2l   # another bucket, full upload
make upload-r2-delete R2_BUCKET=d2l-en         # production: d2l.ai and en.d2l.ai
                              # (keys in ~/.config/cloudflare/d2l-buckets.env)
make publish-colab            # rebuild hosted notebooks, force-push the orphan
                              # `notebooks` branch, verify it
python3 tools/create_forum_topics.py           # pages without a forum link (dry run)
python3 tools/create_forum_topics.py --create  # create topics, insert the links
```

Buckets: `staging-d2l` serves d2l.smola.org and is the default; `d2l-en`
serves d2l.ai and en.d2l.ai. The staging site shows the staging book (`make
html PROFILE=staging` first), the production buckets the release book; the
upload refuses the other one ([4.16](#416-the-two-books-release-and-staging)). The previous edition stays in `d2l-en-v2` at
en-v2.d2l.ai, linked as "English (old)" at the bottom of the navbar's
language menu (`_quarto.yml`), with "中文 (第一版)" at zh-v1.d2l.ai; other
languages' old editions go under the same divider when their new sites
launch. That static menu is only the fallback for a failed load of
`languages.json`; keep English first and the rest of each group sorted by the
name it shows, as `l10n menu` sorts the runtime list (Latin-script names first,
then the other scripts). The language buckets (`d2l-<code>`: `d2l-zh`, `d2l-ru`,
`d2l-ja`, ...) share the `d2l-buckets.env` keys.

Rules: the `notebooks` branch is an orphan serving branch; never open a PR
from it or merge it. Forum topics need the key in
`~/.config/d2l/discourse.env`; commit the `[Discussions](...)` links the
script inserts.

Common failures: a standalone `make html` empties `_book/`, removing the
PDFs and notebook zips; `upload-r2-delete` would then delete them from the
bucket. Before uploading after a standalone `make html`, run
`make notebook-zips` and copy the PDFs back
(`cp _pdf/<fw>/_pdf/Dive-into-Deep-Learning-<fw>.pdf _book/pdf/`). Images
replaced under the same name stay cached by the CDN for up to 8 hours.

### 4.12 Diagnose a stale or failing freshness gate

`make html` stops with `Outputs stale — re-run + 'make capture-outputs', or
'make render-fresh'.` Above that line the gate printed what is wrong. To see
the full list without rendering:

```bash
make audit-outputs                          # human report: [HARD]/[soft], framework, reason
python3 tools/audit_outputs.py --stale      # just the source files
python3 tools/audit_outputs.py --stale-stamps   # the .executed stamps to delete
python3 tools/audit_outputs.py --json       # everything, for scripts
```

| Message | Meaning | Fix |
|---|---|---|
| `... stale INLINE outputs you can re-run on this host` | Code, library or framework version changed since capture, and the host has the GPUs to re-run it | Re-run and capture (4.3, 4.4), or `make render-fresh` on the GPU box |
| `⚠ N stale notebook(s) need more GPUs than this host has` | Same, but the host cannot run them | Nothing; a warning. The GPU box refreshes them |
| `N notebook(s) with code cells but NO manifest` | New or renamed file never captured | Execute and capture it |
| `ORPHANED cell ids` then `integrity errors above` | The store has a cell ID the notebook no longer has (cell deleted, file split) | Re-run and capture that notebook |
| `N LOCKED notebook(s) would show code beside outputs of other code` | A locked notebook's code changed | Revert the edit, or 4.8 re-run |
| `unmaterialized Git-LFS pointers` | Images not downloaded | `git lfs pull` |

Reasons in the report:

- `N cell(s) with changed code`: a code cell (or an earlier one) changed.
- `d2l_lib_fingerprint: ... → ...`: a `#@save` symbol it uses changed (4.4).
- `framework_version: torch==2.11.0 → torch==2.12.0`: your venv's
  framework is not the version the store was captured with. Usually the fix
  is `make venv-pytorch` to return to the pinned version, not a re-run.

For a staging preview while a planned re-run is pending,
`make html ALLOW_STALE=1` turns the failure into a warning. Such a build shows
old outputs beside new code; upload it only to a staging bucket
([§6.2a](build-system.md#62a-staging-override-make-html-allow_stale1)).

### 4.13 Publish a data artifact (`DATA_HUB`)

Data files that a `DATA_HUB` entry pins go to the R2 bucket `d2l-data`
(`https://d2l-data.smola.org/<key>`). Names carry their version
(`lm-arc-scores-v1.json`); a published file never changes.

```bash
make upload-data FILES="data/lm/rerun/lm-x-v1.json" PREFIX=lm/ DRY_RUN=1   # plan only
make upload-data FILES="data/lm/rerun/lm-x-v1.json" PREFIX=lm/             # upload
```

Success: per file a line `uploaded: <path>` with the key, size, sha1, URL and
a `d2l.DATA_HUB[...] = (url, sha1)` line to paste into the registering
`#@save` cell (log: `logs/upload-data-<TS>.log`). Under `PREFIX=lm/` the
line writes the URL as `d2l.LM_DATA_URL + '<file>'`: the Language Models
part names its base URL by that constant (a `#@save` in 18.1,
`chapter_lm-pretrained/hf-models.md`, with its own freshness shard), never
as `d2l.DATA_URL + 'lm/'` (the legacy S3 bucket). Re-running with the same
bytes reports `already uploaded (identical bytes)`.

Common failures:

- `REFUSED ... exists with other bytes`: the key is taken. Bump the version
  (`-v2`) and update the registering cell and every claim built on the file;
  `FORCE=1` overwrites, but readers who downloaded `-v1` keep the old bytes
  and fail its sha1.
- `credentials file ... not found` / `token verification failed: HTTP 401`:
  `~/.config/d2l/r2-data.env` must hold `CF_API_TOKEN=...`, a Cloudflare token
  scoped to `d2l-data`. The script derives the S3 keys from it and never
  prints them.
- Trial uploads go under `PREFIX=lm/_test/`; remove them with
  `python3 tools/upload_data_r2.py --delete lm/_test/<file>`.

Details: [`build-system.md` §6.9](build-system.md#69-makefile-layout-extracted-scripts--artifact-phase-timing).

### 4.13a Pruning unreferenced LM data

A new version never replaces the old object, so superseded `lm/` objects pile
up in `d2l-data`. Now and then, list and delete the ones nothing names:

```bash
make prune-data              # dry run: lists, deletes nothing, exits 0
make prune-data DELETE=1     # deletes the listed objects after a typed confirmation
```

Which objects are kept. Each key is reduced to its stem: the file name up to
its version marker, without extension or `.<part>` suffixes
(`lm-cpt-runs-v1.cpt-qwen-A.json.gz` → `lm-cpt-runs-v1`), plus the name of
each folder (`lm/fwedu-r2-v1/train-00001.bin` → `fwedu-r2-v1`). An object
stays if one of its stems occurs in any tracked file of any live branch of
`origin` (`main` among them) or of any tag (the `en-*` release tags the
translated books pin), and the occurrence counts:

- anywhere, when the same quote character (`'` or `"`) appears somewhere
  before it and somewhere after it on its line (the test does not check that
  the quotes enclose it);
- in a config file (`*.yaml`, `*.yml`, `*.toml`, `*.ini`, `*.cfg`, `*.mk`,
  `Makefile`), also as a whole unquoted token, as in the campaign output lists
  of `tools/lm_campaigns.yaml` (`… -> lm-mix-runs-t2-v1`); `lm-x-v12` does not
  count for `lm-x-v1`.

The match is textual: a key registered through a loop over a quoted key list
(as `chapter_lm-pretrained/api.md` does) stays, and so does a key that only
shows up in some unrelated string. A mention in Markdown prose, backticks
included, usually keeps nothing; it keeps its object when quote characters
happen to stand on both sides of it on its line (`it's `lm-x-v1`, don't`).
Over-keeping is the safe direction.

How the refs are read. The tool fetches the branches and tags of `origin`
(`--depth 1`) into a temporary bare repository that borrows this checkout's
object store, and runs `git grep` on each ref's whole tree there, wherever it
is started; nothing is checked out and this checkout's refs and objects stay
as they are. So a branch deleted on GitHub stops counting. `NO_FETCH=1` reads
the local remote-tracking refs and tags instead (a stale ref of a deleted
branch then still keeps its keys; the main checkout's configured refspec
fetches only `main`). **Push a branch before pruning**: commits that exist
only locally are not read, and only the grace period protects their keys.

Output (log `logs/prune-data-<TS>.log`): the refs read, the referenced count,
then the unreferenced objects with size and last-modified time; objects under
`_test/` in their own list (never matched; deletable past the grace period,
younger ones held back like the rest); and unreferenced objects younger than
`MIN_AGE_DAYS` (default 14) held back. All parts of a stem are held back while
any one of them is young (an upload still in progress). `DELETE=1` deletes the
unreferenced and `_test/` objects past the grace period, only after you type
`delete <count>` at the prompt, which names the count and the bytes. It checks
that each key is gone. If the objects to delete hold more than 25% of the
listed bytes, the run stops before the prompt (a dry run warns): a listing that
large more likely means a wrong reading of the refs than real garbage; check it,
then `ALLOW_LARGE=1` overrides. Deleting cannot be undone. A reader who still
pins a deleted key, say a fork, gets a 404 on its next download (files already
downloaded keep working).

Tests: `tools/test_prune_lm_data.py` (in `make test-lm`). Credentials and
failures: as `make upload-data` above.

### 4.14 Build a translated edition, or in any checkout

A translated edition is an English release with its prose replaced; it never
executes code. The `l10n build` tool of
[d2l-localization](https://github.com/smolix/d2l-localization) does the
following, and any checkout of d2l-neu builds the same way:

```bash
git worktree add /scratch/d2l-ja en-2026.12.01        # the pinned English tag
cd /scratch/d2l-ja
for v in .venv-build .venv-pytorch .venv-jax .venv-tensorflow .venv-mxnet .venv-lm .env data; do
  ln -s /home/smola/d2l-neu/$v $v                     # shared, read-only
done
git lfs pull                                          # if images are pointers
cp -r <ja>/book/chapter_* .                           # translated .md, same paths, same code
export D2L_LANG=ja D2L_LOCALE_FILE=<ja>/strings.yml
ulimit -u 8000
make html                                             # quick test
make all-quick                                        # HTML, PDFs, slides, notebook zips
```

What the build needs: the checkout itself (no git history beyond it), the
symlinked venvs, `data/` and `.env`, and nothing else untracked. A symlinked
`.venv-*` is never synced from that tree (`make/venvs.mk`), so the fresh
mtimes of its `pyproject.toml` cannot trigger a `uv sync` of the venvs
another checkout owns. Notebooks are only generated, never executed, so the
editable `d2l` path in the shared venvs does not matter.

The language switch:

- `D2L_LANG=<code>`: the ISO 639-1 code (default `en`).
- `D2L_LOCALE_FILE=<path>`: a YAML file with the schema of
  [`i18n/en.yml`](../i18n/en.yml) whose keys override English key by key; a
  key it lacks stays English. Without it, `i18n/<code>.yml` is used if it
  exists. `python3 tools/i18n.py check <file>` validates one (unknown keys,
  placeholders, setting types); `python3 tools/i18n.py show` prints the
  effective catalog.

The catalog holds every UI string the build emits outside the chapter
sources (navbar, the injected `_d2l-*.html` scripts, the slide index and
deck chrome, PowerPoint and Beamer covers and footers, PDF front matter,
notebook-zip README) and the settings: `lang` (BCP-47, given to Quarto so its
own UI and search are localized), `dir` (`ltr`/`rtl`), `fonts.html.*` and
`fonts.pdf.*` (a CJK font loads xeCJK; the build host needs TeX Live's xeCJK,
Ubuntu `texlive-lang-cjk`; an Arabic-script font, `fonts.pdf.arabic`, switches
the PDFs and Beamer decks to LuaLaTeX with babel, build-system §6.6c),
`fonts.emphasis` (`italic`, or `bold` for scripts
without italics: `*…*` in HTML, PDFs and Beamer), `pdf.lang`, `site.hosts`,
`forum.mode`, `forum.category`, and `quarto.<key>` overrides of Quarto's
language strings. `make html` first runs `tools/i18n.py render`: it renders
the `_d2l-*.html` templates (`{{t:key}}`, `{{tjs:key}}`) into `_i18n/`, the
404 page into `404.qmd`, the effective catalog into `_i18n/catalog.json`
(which the PDF, slide and PowerPoint/Beamer rules depend on, so a language
switch rebuilds them), and localizes `_quarto.yml` in place: navbar labels,
the language menu's fallback links, and a delimited block with `lang`, `dir`
and `language:` at the end; and the title of `references.qmd`
(`pdf.references`, the HTML bibliography page and its sidebar entry). A
`dir: rtl` locale's head include also gets the CSS that turns Quarto's
page arrows, sidebar chevrons and breadcrumb dividers to the reading
direction (build-system §6.6c). English renders every include byte for byte
as the template's English text and leaves `_quarto.yml` and
`references.qmd` as committed; an English run after a localized one
restores them.

What stays as it is:

- A translated `.md` replaces the English file at the same path; a file
  without a translation stays English. The page `index.md` is a source
  like any other and is translated the same way.
- Code cells must be byte-identical to English. Prose is outside every
  fingerprint, so a translated tree passes the freshness gate with the
  English `outputs/` store unchanged (`make audit-outputs` shows no stale
  notebook after `make notebooks`).
- The build recognises the `## Exercises` heading, the `[Discussions](...)`
  link, the slide-cover kicker `[Dive into Deep Learning · §N.M]{.kicker}`
  and the book title in either English or the catalog's text
  (`book.exercises_heading`, `book.discussions_link`, `book.title`).
- Cross-reference words come from Quarto's language file for `lang` (or the
  `quarto.crossref-*` overrides); `tools/fix_crossref_numbers.py` renumbers
  them in that language. The PDFs get the same words (Quarto's `language:`
  block) and `pdf.chapter` in the running heads (build-system §6.6d).
- Figures, covers and code comments stay English. Hosted Colab/Kaggle
  notebooks link to the English `notebooks` branch.

The navbar's language menu is filled at page load from
`https://d2l-data.smola.org/site/languages.json` (generated by
d2l-localization; `site.languages_url`), current languages first, then a
divider and the old editions, the build's own language marked. A current
language links to the same page on its host when that language's `pages`
list in languages.json has the page, and to its home page otherwise; no 404
page or error rule is involved (the zone's plan has none). Every real upload
to a production language bucket (`R2_BUCKET=d2l-<code>`) rewrites that
language's `pages` from the uploaded `_book/` (`tools/update_language_pages.py`,
keys in `~/.config/cloudflare/d2l-data.env`); the language list itself comes
from d2l-localization (`l10n menu --upload`). If the fetch fails (offline),
the static menu from `_quarto.yml` stays, each language linking to its home
page. The d2l-data bucket sends CORS headers for https://d2l.ai,
https://*.d2l.ai and https://d2l.smola.org.

### 4.15 Cut an English release

Translations build against tags `en-YYYY.MM.DD` (d2l-localization DESIGN §1).
A tag is cut only from a state that builds without execution:

```bash
git switch main && git pull
ulimit -u 8000
make all-quick                              # records the green build in .all-quick.ok
make release-check                          # the checks, no tag
make release TAG=en-2026.12.01 DRY_RUN=1    # checks + the git commands it would run
make release TAG=en-2026.12.01              # annotated tag, pushed over HTTPS (gh)
```

`tools/release.py` refuses unless: the tag is `en-YYYY.MM.DD` and new
(locally and on origin); HEAD is on origin/main; no tracked file is modified
and no untracked file sits under a build input (`chapter_*`, `outputs/`,
`img/`, `static/`, `tools/`, `i18n/`, ...); `tools/audit_outputs.py` reports
no stale, orphaned, missing or never-captured notebook and no locked
notebook with code drift; no Git-LFS pointer file is under `img/`, `static/`
or `outputs/`; and `.all-quick.ok` records an English `make all-quick` on a
clean tree at this exact commit. The push goes to
`https://github.com/smolix/d2l-neu.git` after `gh auth setup-git` (SSH needs a
hardware key).

### 4.16 The two books: release and staging

Until the new Language Models part is ready, two books are built from this
tree ([build-system §4.1a](build-system.md#41a-book-profiles-release-dlai-and-staging-d2lsmolaorg)):

- **release** (default): d2l.ai, the PDFs, `make deploy`, the translations
  and the `en-*` tags. The Language Models slot holds a short part page and
  the first edition's *NLP: Pretraining* (ch. 18) and *NLP: Applications*
  (ch. 19); Image Models is 20, the math appendix 21–26, Tools 27, the Attic
  28–30.
- **staging**: d2l.smola.org. The new Language Models part (ch. 18–31) and
  today's numbering after it.

```bash
make html                          # release book
make html PROFILE=staging          # staging book (switches _quarto.yml)
make upload-r2 PROFILE=staging     # staging-d2l: needs a PROFILE=staging _book/
make html                          # switch back: any make without PROFILE restores release
```

Rules:

- Never commit `_quarto.yml` in the staging state; `python3
  tools/book_profile.py check` says which state it is in, and `apply release`
  restores it (any plain `make` does too).
- New sections of the Language Models part go into `STAGING_NUMBERING` and
  the commented `# @profile staging` lines of `_quarto.yml`.
- Text outside that part that cites it wraps the reference in
  `[...]{.content-visible when-profile="staging"}` (and, where a
  first-edition section covers the topic, a `content-hidden` twin for
  release).
- Notebooks, the library, capture and `make audit-outputs` cover both
  books at once; nothing needs re-running when you switch.
- `upload_r2.sh` refuses a release build for `staging-d2l` and a staging
  build for `d2l-<code>`. After `make html PROFILE=staging` the slides and
  PDFs in `_book/` are whatever was last built (release); the incremental
  upload leaves the decks already on the staging bucket in place.

## 5. Rules that bite

| Rule | Why | More |
|---|---|---|
| Never edit `chapter_*/*.qmd` or `_notebooks/` files | They are regenerated from the `.md` on the next build | [architecture.md](architecture.md#html-multi-framework) |
| Never edit or reuse a cell ID | The store, slides and HTML find outputs by ID; a changed ID orphans them | [§4.2](build-system.md#42-the-one-index-that-matters-cell-id--output) |
| Capture only after a run that ended `0 failed` | Capture copies whatever is in `_notebooks/`, including what a failed run left | 4.7 |
| Capture only frameworks you executed | `FILES=` alone captures every generated notebook of the file | 4.3 |
| `make all` does not capture | The render reads `outputs/`, so new results stay invisible until captured and committed | [§6.4](build-system.md#64-aggregate--full-build-targets-the-rebuild-everything-path) |
| Never wrap `make html` in `-j`, and never run it next to PDF or slide renders or notebook runs | Quarto walks the whole tree at startup and aborts when another job deletes a directory; a split render is 15 to 20 times slower per page | [§6.8](build-system.md#68-html-render--why-its-a-single-quarto-render-not-parallel) |
| Never add an outer `make -j` around notebook execution | The scheduler owns all concurrency | [notebook-scheduler.md](notebook-scheduler.md) |
| Raise `ulimit -u` to 8000 before a full run | The default 4096 threads runs out at full concurrency | [§13](build-system.md#13-failure-modes--gotchas) |
| Do not edit source `.md` files during a notebook run | A source change regenerates notebooks mid-run | [§13](build-system.md#13-failure-modes--gotchas) |
| Never ship an `ALLOW_STALE=1` build | It shows outputs beside code that did not produce them | [§6.2a](build-system.md#62a-staging-override-make-html-allow_stale1) |
| Keep `CHAPTER_NUMBERING` order equal to `_quarto.yml` order | The PDF pairs chapters with the map by position | [§4.1](build-system.md#41-execution-independent-numbering--cross-references) |
| Do not upgrade a framework casually | `framework_version` stales that framework's whole store | [§3.1](build-system.md#31-the-two-freshness-signals) |
| Stop Quarto's `deno`/`pandoc` children when you stop a render | An orphaned render deletes the next render's temporary files | [§13](build-system.md#13-failure-modes--gotchas) |
| Never run MXNet GPU operations off the main thread | It corrupts the CUDA context and needs a reboot | [§6.7](build-system.md#67-resource-aware-scheduling-gpu--cpu--ram-autodetect) |

## 6. Where to read more

| Question | Read |
|---|---|
| What exactly makes a notebook stale? | [build-system.md §3.1–3.3a](build-system.md#3-freshness-model-the-heart-of-the-design) |
| Which notebooks does a library change reach, and what is not tracked? | [§3.4](build-system.md#34-the-d2l-save-ripple-made-precise) |
| Why did capture refuse? What is the sidecar? | [§3.5](build-system.md#35-regenerated-when-a-new-render-occurs-the-requirement-made-concrete) |
| Why is there colour or a progress bar in an output? | [§3.6](build-system.md#36-output-hygiene-no-terminal-decoration-in-the-store) |
| Everything about locks | [§3.7](build-system.md#37-locked-notebooks) |
| How numbering, labels and `CHAPTER_NUMBERING` work | [§4.1](build-system.md#41-execution-independent-numbering--cross-references) |
| What does each aggregate target run? | [§6.4](build-system.md#64-aggregate--full-build-targets-the-rebuild-everything-path) |
| Colab and hosted environment checks | [§6.4.1](build-system.md#641-hosted-notebook-environment-contracts) |
| Updating the MXNet wheel | [§6.5](build-system.md#65-updating-a-framework-wheel-pin-mxnet) |
| PDF pitfalls, part PDFs, page size | [§6.6–6.6b](build-system.md#66-pdf-build-xelatex-via-quarto--pitfalls-and-how-its-kept-green) |
| How the scheduler places notebooks; how to mark a heavy notebook | [notebook-scheduler.md §2–3](notebook-scheduler.md#2-per-notebook-resource-requirement) |
| Which Makefile module owns which target; R2 buckets and credentials | [§6.9](build-system.md#69-makefile-layout-extracted-scripts--artifact-phase-timing) |
| Known failure modes | [§13](build-system.md#13-failure-modes--gotchas) |
| What each tool and file is | [architecture.md](architecture.md) |
| How the build got here | [build-history.md](build-history.md) |
| Source syntax: `:label:`, `:numref:`, tabs | [syntax.md](syntax.md) |
