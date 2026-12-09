#!/usr/bin/env python3
"""Generate per-framework Reveal.js slides from d2l-en source.

The d2l source uses `::: {.slide}` fenced divs to define slides.
Each slide div contains text and `@<id>` (or `@<id>@<fw>`) placeholders
that reference code cells by their stable `#<id>` attributes.

  ::: {.slide title="Why vectorize?" layout="2col"}
  A naïve Python loop pays interpreter overhead per element:

  @vec-loop

  . . .

  A vectorized call hands the work to a C kernel:

  @vec-add
  :::

The slide builder:
  - Indexes code cells in the source by `#<id>` (per-framework variants
    differ via `#@tab`).
  - Resolves `@<id>` to the deck's framework variant (or `@<id>@<fw>`
    to a specific variant).
  - Strips `@d2l.add_to_class(...)` decorators from emitted code; slides
    do not add to the library.
  - Strips `#@save` markers and `%%tab` lines.
  - Flattens `tab.selected()` branches for the deck's framework.
  - Replaces section-number tokens (`§{sec_x}` → "§9.3", `§{num:sec_x}` →
    "9.3") from CHAPTER_NUMBERING; an unresolvable one fails the run
    (tools/section_refs.py).
  - Writes decks only for the file's frameworks (d2l_preprocess.page_frameworks)
    and deletes decks an earlier build left for other frameworks or files.

The output `.qmd` has `eval: false` — outputs are injected post-build
by `tools/inject_outputs.py slides`.

Rendering is CPU-only (no GPU env vars, no kernel cleanup) and parallel
across frameworks (`make -j4 slides`) and within a framework (thread
pool of 8 quarto-render subprocesses).

Usage:
    python tools/gen_slides.py <source_dir> <output_dir> [--render]
        [--frameworks pytorch jax] [--workers 8]
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from d2l_preprocess import (
    FRAMEWORKS, FRAMEWORK_DISPLAY, CHAPTER_NUMBERING,
    extract_tab, is_boilerplate, is_python_block,
    extract_cell_id, translate_directives, page_frameworks,
)
from build_lib import flatten_tab_branches
import i18n
import preamble
from exercise_refs import render as render_exercise_refs
import section_refs


# ──────────────────────────────────────────────────────────
# Source parsing
# ──────────────────────────────────────────────────────────

class SourceCell:
    """One Python code fence in source, indexed by cell_id+framework."""
    __slots__ = ('cell_id', 'tab', 'lines')
    def __init__(self, cell_id, tab, lines):
        self.cell_id, self.tab, self.lines = cell_id, tab, lines


_FENCE_OPEN_RE = re.compile(r'^```(.*)$')
_FENCE_CLOSE_RE = re.compile(r'^```\s*$')
_SLIDE_OPEN_RE = re.compile(r'^:{3,}\s*\{\.slide(?:\s+((?:[^{}\"]|\"[^\"]*\")*))?\}\s*$')
_SUBSLIDE_OPEN_RE = re.compile(r'^:{3,}\s*\{\.subslide(?:\s+((?:[^{}\"]|\"[^\"]*\")*))?\}\s*$')
_DIV_OPEN_RE = re.compile(r'^:{3,}\s*\{')
_DIV_CLOSE_RE = re.compile(r'^:{3,}\s*$')
# Placeholder forms (each on its own line):
#   @cell-id              → render code + injected output
#   @cell-id@pytorch      → force a specific framework variant
#   @!cell-id             → output-only (echo: false) — useful on
#                           cover/teaser slides where the figure
#                           matters but the code doesn't
#   @!cell-id@pytorch     → output-only with framework override
#   @-cell-id             → CODE-only (no output injected) — for setup
#                           cells whose verbose output would overflow;
#                           emitted without a `#| label:` so
#                           inject_outputs.py skips it
#   @cell-id[<sel>]       → part of the cell (any of the forms above may end
#                           in one): `[12-30]` code lines 12–30, `[25-]` line
#                           25 to the end, `[out=2]` / `[out=2-3]` only those
#                           output items, `[25-, out=2]` both. See
#                           parse_selector() and docs/slides.md
#                           "Splitting a long cell".
#   @fig:diagram-id       → inline a committed SVG diagram (img/auto/<id>.svg)
#                           so it inherits the page's loaded fonts (docs/slides-northstar-design.md §5.3)
#   @fig:diagram-id@jax   → prefer a fw variant (img/auto/<id>-jax.svg), else
#                           fall back to img/auto/<id>.svg
_PLACEHOLDER_RE = re.compile(
    r'^@(?P<echo>!)?(?P<codeonly>-)?(?P<id>[a-z][a-z0-9-]*)(?:@(?P<fw>\w+))?'
    r'(?:\[(?P<sel>[^\]]*)\])?\s*$')

# Cell option that carries an output-item selection from the deck .qmd to
# tools/inject_outputs.py (which reads it back; Quarto ignores it).
OUTPUT_ITEMS_OPTION = 'd2l-output-items'

# Cell options that size a text output to the slide's output box: the cap in
# rendered rows and the characters per row (inject_outputs.fit_slide_rows;
# its defaults, 10 rows of 100 characters, fit a full-width box on a plain
# slide and are not written). Measured in the 1280 x 720 slide (docs/slides.md
# "Output injection"): the box heights are px in _d2l-slides.scss ($out-box*),
# rows are 25.2 px at full width and 21.1 px in a column (`.cols` code font),
# 15.1 / 12.7 px on `layout="code"`; a block's code padding takes 10-15 px.
OUTPUT_LINES_OPTION = 'd2l-output-lines'
OUTPUT_WIDTH_OPTION = 'd2l-output-width'
_DEFAULT_OUTPUT_ROWS = 10
_DEFAULT_OUTPUT_WIDTH = 100
# (slide layout, in a column) -> rows the output box holds.
_OUTPUT_ROWS = {
    (None, False): 10, (None, True): 10,                   # 288 / 240 px
    ('tall-output', False): 13, ('tall-output', True): 15,  # 352 px
    ('tight', False): 6, ('tight', True): 7,               # 176 px
    ('code', False): 14, ('code', True): 16,               # 224 px
}
# Font scale of a layout's output text relative to the default (more
# characters per row): `.slide-code .cell-output { font-size: 0.6em }`.
_OUTPUT_FONT_SCALE = {'code': 0.6}
# Characters per row in a `::: {.col}`, from its share f of the content
# width: a fixed-width column holds 123 f - 12 characters; the plain columns
# split what the fixed ones leave, less a 4-character gap (measured: two
# plain columns 47, `.fig` 42 beside a plain 53, `.fig .big` 54 beside 41).
_COL_FIXED_SHARE = (('big', 0.54), ('narrow', 0.36), ('fig', 0.44))
_COL_CHARS, _COL_PAD, _COL_GAP = 123, 12, 4


class SlideSpecError(ValueError):
    """A placeholder whose selector is malformed or out of range."""


_RANGE_RE = re.compile(r'^(?P<a>\d+)?(?P<dash>-)?(?P<b>\d+)?$')


def _parse_range(text):
    """`7` → (7, 7); `3-9` → (3, 9); `25-` → (25, None); `-24` → (1, 24).

    1-based and inclusive; None as the end means "to the last". Raises
    ValueError on anything else.
    """
    m = _RANGE_RE.match(text.strip())
    if not m or not (m.group('a') or m.group('b')):
        raise ValueError(f'bad range {text.strip()!r}')
    a = int(m.group('a')) if m.group('a') else 1
    if m.group('dash'):
        b = int(m.group('b')) if m.group('b') else None
    else:
        b = a
    if a < 1 or (b is not None and b < a):
        raise ValueError(f'bad range {text.strip()!r}')
    return a, b


def parse_selector(sel):
    """Parse the `[...]` of a placeholder → (lines, outs).

    Comma-separated parts, at most one of each: a code-line range (`12-30`,
    `25-`, `-24`, `7`) and an output-item range (`out=2`, `out=2-3`,
    `out=2-`). Each comes back as (first, last-or-None), or None when absent.
    Raises ValueError on a malformed selector.
    """
    lines = outs = None
    parts = [p.strip() for p in sel.split(',')]
    if not any(parts):
        raise ValueError('empty selector []')
    for part in parts:
        if part.startswith('out='):
            if outs is not None:
                raise ValueError('two out= ranges')
            outs = _parse_range(part[len('out='):])
        else:
            if lines is not None:
                raise ValueError('two line ranges')
            lines = _parse_range(part)
    return lines, outs


def format_range(r):
    """Inverse of _parse_range for emission: (2, 2) → '2', (2, None) → '2-'."""
    a, b = r
    if b == a:
        return str(a)
    return f'{a}-' if b is None else f'{a}-{b}'


# A line that starts like a selector placeholder but fails _PLACEHOLDER_RE
# (`@id[1-2`, `@id[1-2] trailing`): an error, never literal slide text.
_BROKEN_SELECTOR_RE = re.compile(r'^@[!-]?[a-z][a-z0-9-]*(?:@\w+)?\[')

# `@fig:<id>` / `@fig:<id>@<fw>` — inline a static diagram SVG. Checked
# before _PLACEHOLDER_RE in _resolve_body (the `fig:` colon means a fig line
# never matches the cell-placeholder regex anyway, but order keeps it clear).
_FIG_RE = re.compile(
    r'^@fig:(?P<id>[a-z][a-z0-9-]*)(?:@(?P<fw>\w+))?\s*$')

# Directory of committed diagram SVGs (img/auto/<id>.svg), set from the
# source root in main(). Diagrams are inlined into the deck at gen time, so
# this is a build-time filesystem lookup, not a runtime href.
DIAGRAM_DIR = Path('img/auto')

# Match an @d2l.add_to_class(...) decorator line (nested parens and a trailing
# comment allowed). The bare @add_to_class of the oo-design lesson is kept.
_ADD_TO_CLASS_RE = re.compile(r'^@d2l\.add_to_class\(.*\)\s*(?:#.*)?$')


def index_source_cells(text):
    """Walk source, return a dict: cell_id → list[SourceCell].

    Each list contains one entry per framework variant. A cell with
    `#@tab pytorch` produces a SourceCell with tab='pytorch' (not 'all').
    Untagged cells get tab='all' from extract_tab.

    Boilerplate cells and non-Python fences are ignored.
    """
    lines = text.split('\n')
    cells = {}
    in_fence = False
    info = ''
    body = []
    for line in lines:
        if not in_fence:
            m = _FENCE_OPEN_RE.match(line)
            if m and not line.startswith('````'):
                info = m.group(1).strip()
                body = []
                in_fence = True
        else:
            if _FENCE_CLOSE_RE.match(line):
                if is_python_block(info) and not is_boilerplate(body):
                    cid = extract_cell_id(info)
                    if cid:
                        tab, cleaned = extract_tab(list(body))
                        cells.setdefault(cid, []).append(
                            SourceCell(cid, tab, cleaned))
                in_fence = False
            else:
                body.append(line)
    return cells


def select_variant(variants, framework, forced_fw=None):
    """Pick the SourceCell for the deck's framework.

    Resolution order:
      1. If forced_fw is set: a variant whose tab includes forced_fw.
      2. A variant whose tab includes the deck's framework.
      3. A variant tagged 'all'.
    Returns None if no match.
    """
    target = forced_fw or framework
    for v in variants:
        if v.tab == 'all':
            continue
        tabs = [t.strip() for t in v.tab.split(',')]
        if target in tabs:
            return v
    if forced_fw:
        return None  # explicit @<id>@<fw> doesn't fall back to 'all'
    for v in variants:
        if v.tab == 'all':
            return v
    return None


def clean_cell_lines(lines, framework):
    """Apply slide-emit cleanup to a code cell's source lines.

    - Drop `@d2l.add_to_class(...)` decorators (slides never extend the library)
    - Strip `#@save` markers
    - Drop residual `%%tab` lines
    - Flatten `tab.selected()` branches for the deck framework
    """
    out = []
    for line in lines:
        # strip #@save first: `@d2l.add_to_class(X)  #@save` is a decorator too
        line = re.sub(r'\s*#@save\b', '', line)
        if _ADD_TO_CLASS_RE.match(line.strip()):
            continue
        if re.match(r'^%%tab\s+', line):
            continue
        out.append(line)
    code = '\n'.join(out)
    code = flatten_tab_branches(code, framework)
    return code


# ──────────────────────────────────────────────────────────
# Slide div parsing
# ──────────────────────────────────────────────────────────

class Slide:
    __slots__ = ('attrs', 'body', 'subslides')
    def __init__(self, attrs):
        self.attrs = attrs           # parsed key=value dict
        self.body = []               # list of lines
        self.subslides = []          # list[Slide]


def _parse_attrs(attr_str):
    """Parse `title="…" layout=foo transition="bar"` style attribute string."""
    if not attr_str:
        return {}
    attrs = {}
    # Handle quoted values: key="…"
    for m in re.finditer(r'(\w[\w-]*)\s*=\s*"([^"]*)"', attr_str):
        attrs[m.group(1)] = m.group(2)
    # Handle unquoted: key=value
    for m in re.finditer(r'(\w[\w-]*)\s*=\s*([^\s"}]+)', attr_str):
        if m.group(1) not in attrs:
            attrs[m.group(1)] = m.group(2)
    return attrs


def parse_slide_blocks(text):
    """Return list[Slide]. Skips content outside slide divs.

    Handles nested `::: {.subslide}` divs by collecting them on the
    enclosing slide's `subslides` list (rendered as vertical sub-slides).
    Other nested divs (e.g. `::: {.fragment}`) pass through verbatim
    in the body.
    """
    lines = text.split('\n')
    slides = []
    i = 0
    while i < len(lines):
        m = _SLIDE_OPEN_RE.match(lines[i])
        if not m:
            i += 1
            continue
        slide = Slide(_parse_attrs(m.group(1) or ''))
        i += 1
        depth = 1  # depth of fenced divs we entered
        while i < len(lines):
            line = lines[i]
            sub = _SUBSLIDE_OPEN_RE.match(line)
            slide_open_inner = _SLIDE_OPEN_RE.match(line)
            other_open = (not sub and not slide_open_inner
                          and _DIV_OPEN_RE.match(line))
            close = _DIV_CLOSE_RE.match(line)
            if sub and depth == 1:
                # Subslide nested directly inside this slide
                ss = Slide(_parse_attrs(sub.group(1) or ''))
                i += 1
                ss_depth = 1
                while i < len(lines):
                    inner = lines[i]
                    if _DIV_OPEN_RE.match(inner):
                        ss_depth += 1
                    elif _DIV_CLOSE_RE.match(inner):
                        ss_depth -= 1
                        if ss_depth == 0:
                            i += 1
                            break
                    ss.body.append(inner)
                    i += 1
                slide.subslides.append(ss)
                continue
            if slide_open_inner or other_open:
                depth += 1
                slide.body.append(line)
            elif close:
                depth -= 1
                if depth == 0:
                    i += 1
                    break
                slide.body.append(line)
            else:
                slide.body.append(line)
            i += 1
        slides.append(slide)
    return slides


def has_framework_code(src_path, framework):
    """Does the file get a deck for `framework`? (d2l_preprocess.page_frameworks)

    A file with `#@tab` / `%%tab` tags gets decks for the frameworks they
    name. An untagged file (a chapter index, a prose-only section) follows its
    chapter's tagged sections, so the index of a PyTorch+JAX chapter gets no
    TensorFlow or MXNet deck; with no tagged sibling it gets all four.
    """
    return framework in page_frameworks(src_path)


# ──────────────────────────────────────────────────────────
# Slide qmd emission
# ──────────────────────────────────────────────────────────

def _emit_attrs(attrs):
    """Build Quarto-style attribute string for a slide heading."""
    parts = []
    if 'transition' in attrs:
        parts.append(f'data-transition="{attrs["transition"]}"')
    if 'layout' in attrs:
        parts.append(f'.slide-{attrs["layout"]}')
    for k, v in attrs.items():
        if k.startswith('data-background'):
            parts.append(f'{k}="{v}"')
    return parts


def _slide_applies(attrs, framework):
    """Per-framework slide scoping: `only="jax"` / `except="jax,tf"`.

    A slide with `only=` renders only for the listed frameworks; one with
    `except=` renders for all but the listed ones. Used when a concept's
    *framing* (not just its code) differs by framework — e.g. JAX
    immutability vs. PyTorch in-place writes (docs/slides-northstar-design.md §6). Comma-separated.
    """
    only = attrs.get('only')
    if only is not None:
        allowed = {t.strip() for t in only.split(',') if t.strip()}
        if framework not in allowed:
            return False
    excluded = attrs.get('except')
    if excluded is not None:
        denied = {t.strip() for t in excluded.split(',') if t.strip()}
        if framework in denied:
            return False
    return True


def _inline_diagram(fig_id, forced_fw, framework, slide_path, warnings):
    """Return raw-HTML lines inlining a committed diagram SVG, or [].

    Resolution: `@fig:<id>@<fw>` prefers `img/auto/<id>-<fw>.svg` and falls
    back to `img/auto/<id>.svg`; `@fig:<id>` uses `img/auto/<id>.svg`
    directly. The SVG is inlined (not `<img>`-referenced); its text is
    already outlined to glyph paths (tools/figstyle/outline_svg.py), so it
    needs no page fonts and carries no ids that could collide.
    """
    candidates = []
    if forced_fw:
        candidates.append(DIAGRAM_DIR / f'{fig_id}-{forced_fw}.svg')
    candidates.append(DIAGRAM_DIR / f'{fig_id}.svg')
    svg_path = next((p for p in candidates if p.is_file()), None)
    if svg_path is None:
        warnings.append(
            f'{slide_path}: @fig:{fig_id}'
            + (f'@{forced_fw}' if forced_fw else '')
            + f' → no SVG at {DIAGRAM_DIR}/{fig_id}.svg')
        return []
    raw = svg_path.read_text(encoding='utf-8')
    # Drop the XML prolog and the standalone font-@import <style> (the deck
    # already loads the fonts); keep only the <svg>…</svg> markup.
    start = raw.find('<svg')
    if start < 0:
        warnings.append(f'{slide_path}: {svg_path} has no <svg> root')
        return []
    svg = raw[start:].rstrip()
    svg = re.sub(r'<style>.*?</style>', '', svg, count=1, flags=re.S)

    # Add `class="dgm-svg"` and drop the fixed width/height on the root so
    # CSS (width:100%; height:auto) controls scaling; viewBox keeps aspect.
    def _fix_open(m):
        tag = m.group(0)
        tag = re.sub(r'\s+width="[^"]*"', '', tag)
        tag = re.sub(r'\s+height="[^"]*"', '', tag)
        if 'class=' not in tag:
            tag = tag[:-1] + ' class="dgm-svg">'
        return tag
    svg = re.sub(r'^<svg[^>]*>', _fix_open, svg, count=1)
    # Emit inside a pandoc `{=html}` raw block. A bare HTML block would let
    # pandoc parse markdown *inside* the SVG — `[...]` in labels like
    # `X.at[:].set` become spans and `'` becomes a smart quote, mangling the
    # tag nesting. A raw block passes the SVG through verbatim.
    return ['', '```{=html}', '<div class="dgm">', svg, '</div>', '```', '']


def _slice_code(code, line_range, framework, where):
    """Lines `line_range` (1-based, inclusive) of a cleaned slide cell.

    Lines count the code exactly as the slide emits it: after the `#@tab` /
    `%%tab` line, `#@save` markers and `@d2l.add_to_class` decorators are
    stripped and `tab.selected()` branches are flattened for `framework`
    (clean_cell_lines). Blank lines at either end of the slice are dropped.
    """
    lines = code.split('\n')
    n = len(lines)
    a, b = line_range
    b = n if b is None else b
    if a > n or b > n:
        raise SlideSpecError(
            f'{where}: line range {format_range(line_range)} is out of range; '
            f'the {framework} cell has {n} lines '
            f'(gen_slides.py --show-cell prints them numbered)')
    frag = lines[a - 1:b]
    while frag and not frag[0].strip():
        frag.pop(0)
    while frag and not frag[-1].strip():
        frag.pop()
    if not frag:
        raise SlideSpecError(
            f'{where}: lines {format_range(line_range)} of the {framework} '
            f'cell are all blank')
    return '\n'.join(frag)


def _col_share(classes):
    """Fixed width share of a `.col` with these classes, or None (plain)."""
    if 'big' in classes and 'fig' in classes:
        return 0.54
    for cls, share in _COL_FIXED_SHARE[1:]:
        if cls in classes:
            return share
    return None


def _column_widths(body_lines):
    """Characters per output row inside each `::: {.col}` of a slide body.

    Returns a list parallel to body_lines: the innermost enclosing column's
    row width in characters (default-font output), or None outside columns.
    """
    children = {}                 # .cols open index -> [child col classes]
    col_of = {}                   # .col open index -> its .cols open index
    stack = []
    for i, line in enumerate(body_lines):
        m = re.match(r'^:{3,}\s*\{([^}]*)\}', line)
        if m:
            classes = set(re.findall(r'\.([\w-]+)', m.group(1)))
            if 'col' in classes and stack and 'cols' in stack[-1][1]:
                children.setdefault(stack[-1][0], []).append(classes)
                col_of[i] = stack[-1][0]
            stack.append((i, classes))
        elif _DIV_CLOSE_RE.match(line) and stack:
            stack.pop()

    def width(i, classes):
        share = _col_share(classes)
        if share is not None:
            return _COL_CHARS * share - _COL_PAD
        sibs = children.get(col_of.get(i), [classes])
        fixed = [f for f in map(_col_share, sibs) if f is not None]
        n_plain = max(1, len(sibs) - len(fixed))
        return (_COL_CHARS * (1 - sum(fixed)) - _COL_GAP) / n_plain - _COL_PAD

    out, stack = [], []
    for i, line in enumerate(body_lines):
        m = re.match(r'^:{3,}\s*\{([^}]*)\}', line)
        if m:
            classes = set(re.findall(r'\.([\w-]+)', m.group(1)))
            w = (int(width(i, classes)) - 1 if 'col' in classes and i in col_of
                 else (stack[-1] if stack else None))
            stack.append(w)
        elif _DIV_CLOSE_RE.match(line) and stack:
            stack.pop()
        out.append(stack[-1] if stack else None)
    return out


def output_fit_options(layout, col_width):
    """`#|` option lines that size a slide's text output to its box.

    `layout` is the slide's `layout=` (None for none), `col_width` the row
    width in characters of the enclosing column (_column_widths) or None at
    full width. Only values that differ from inject_outputs' defaults are
    written.
    """
    key = layout if (layout, False) in _OUTPUT_ROWS else None
    rows = _OUTPUT_ROWS[(key, col_width is not None)]
    width = col_width if col_width is not None else _DEFAULT_OUTPUT_WIDTH
    width = int(width / _OUTPUT_FONT_SCALE.get(key, 1.0))
    opts = []
    if rows != _DEFAULT_OUTPUT_ROWS:
        opts.append(f'#| {OUTPUT_LINES_OPTION}: {rows}')
    if width != _DEFAULT_OUTPUT_WIDTH:
        opts.append(f'#| {OUTPUT_WIDTH_OPTION}: {width}')
    return opts


def _resolve_body(body_lines, source_cells, framework, slide_path,
                  warnings, layout=None):
    """Replace `@<id>` / `@<id>@<fw>` / `@fig:<id>` placeholder lines.

    Code placeholders become Quarto python fences; `@fig:` lines inline a
    diagram SVG. Other lines pass through verbatim. Returns output lines.
    A `[...]` selector (parse_selector) slices the code to a line range
    and/or passes an output-item range to inject_outputs.py as the
    `#| d2l-output-items:` cell option; a bad one raises SlideSpecError.
    `layout` (the slide's `layout=`) and the enclosing column size the text
    output to its box (output_fit_options).
    """
    out = []
    col_widths = _column_widths(body_lines)
    for line, col_width in zip(body_lines, col_widths):
        fig = _FIG_RE.match(line)
        if fig:
            out.extend(_inline_diagram(
                fig.group('id'), fig.group('fw'), framework,
                slide_path, warnings))
            continue
        m = _PLACEHOLDER_RE.match(line)
        if not m:
            if _BROKEN_SELECTOR_RE.match(line):
                raise SlideSpecError(
                    f'{slide_path}: {line.strip()}: malformed placeholder '
                    f'selector (expected `@<id>[...]` alone on its line)')
            out.append(line)
            continue
        cid = m.group('id')
        forced_fw = m.group('fw')
        echo_off = bool(m.group('echo'))
        code_only = bool(m.group('codeonly'))
        sel = m.group('sel')
        line_range = out_range = None
        if sel is not None:
            where = f'{slide_path}: {line.strip()}'
            try:
                line_range, out_range = parse_selector(sel)
            except ValueError as e:
                raise SlideSpecError(f'{where}: {e}') from None
            if echo_off and line_range:
                raise SlideSpecError(
                    f'{where}: an output-only @! placeholder takes no line '
                    f'range (use out=N, or drop the !)')
            if code_only and out_range:
                raise SlideSpecError(
                    f'{where}: a code-only @- placeholder takes no out= '
                    f'(drop the -)')
        variants = source_cells.get(cid)
        if not variants:
            warnings.append(f'{slide_path}: unknown @{cid}')
            out.append(line)
            continue
        cell = select_variant(variants, framework, forced_fw)
        if cell is None:
            warnings.append(
                f'{slide_path}: @{cid}'
                + (f'@{forced_fw}' if forced_fw else '')
                + f' has no variant for {framework}')
            continue
        code = clean_cell_lines(cell.lines, framework)
        # The standard imports cell is hidden in every rendered edition, as
        # in the book (tools/preamble.py); a different first cell still shows.
        if not code.strip() or preamble.is_canonical(code, framework):
            continue
        if line_range:
            code = _slice_code(code, line_range, framework,
                               f'{slide_path}: {line.strip()}')
        out.append('```{python}')
        # Code-only cells carry no label, so inject_outputs.py finds no
        # match and leaves them output-free.
        if not code_only:
            out.append(f'#| label: {cid}')
        if echo_off:
            out.append('#| echo: false')
        if out_range:
            out.append(f'#| {OUTPUT_ITEMS_OPTION}: "{format_range(out_range)}"')
        if not code_only:
            out.extend(output_fit_options(layout, col_width))
        out.append(code)
        out.append('```')
    return out


def _emit_slide(slide, source_cells, framework, slide_path, warnings,
                is_first):
    """Emit one slide as Quarto reveal.js markdown.

    The deck has the file H1 as its title (emitted by the caller). The
    first slide's content follows the H1 directly. Subsequent slides
    are separated by `---` (no title) or by `## <title>` if the slide
    has an explicit `title=` attribute.
    """
    body = _resolve_body(slide.body, source_cells, framework, slide_path,
                         warnings, layout=slide.attrs.get('layout'))
    # A slide whose source has content that all resolves away (typically a
    # "Setup" slide holding only the standard imports cell, which is hidden
    # in every edition) would render as a bare title; drop it.
    if (not is_first and any(str(l).strip() for l in slide.body)
            and not any(str(l).strip() for l in body)
            and not any(_slide_applies(ss.attrs, framework)
                        for ss in slide.subslides)):
        return []
    out = []
    title = slide.attrs.get('title')
    extras = _emit_attrs(slide.attrs)
    attr_str = (' {' + ' '.join(extras) + '}') if extras else ''
    if title:
        # Emit `## Title` separator. (Implicitly starts a new slide.)
        out.append('')
        out.append(f'## {title}{attr_str}')
        out.append('')
    elif not is_first:
        # Plain horizontal-rule slide separator
        if extras:
            out.append('')
            out.append(f'## {{{" ".join(extras)}}}')
            out.append('')
        else:
            out.append('')
            out.append('---')
            out.append('')
    out.extend(body)
    # Subslides (vertical sub-slides under the current slide)
    for ss in slide.subslides:
        if not _slide_applies(ss.attrs, framework):
            continue
        out.append('')
        ss_title = ss.attrs.get('title', '')
        ss_extras = _emit_attrs(ss.attrs)
        ss_attr = (' {' + ' '.join(ss_extras) + '}') if ss_extras else ''
        out.append(f'### {ss_title}{ss_attr}'.rstrip())
        out.append('')
        out.extend(_resolve_body(ss.body, source_cells, framework,
                                  slide_path, warnings,
                                  layout=ss.attrs.get('layout')))
    return out


def _localized_deck_css():
    """<style> for the In/Out tags of code cells when the locale renames
    them (_d2l-slides.scss sets the English ones) and for a right-to-left
    locale's progress bar (i18n.RTL_DECK_CSS), else ''."""
    rules = []
    for key, sel in (('slides.code_label', '.reveal .cell .sourceCode.cell-code::before'),
                     ('slides.output_label', '.reveal .cell-output::before')):
        if i18n.t(key) != i18n.en(key):
            rules.append(f'{sel} {{ content: {json.dumps(i18n.t(key), ensure_ascii=False)} !important; }}')
    if i18n.setting('dir') == 'rtl':
        rules.append(i18n.RTL_DECK_CSS)
    return '<style>' + ' '.join(rules) + '</style>' if rules else ''


def generate_slides_qmd(src_path, framework, warnings):
    """Generate a Reveal.js .qmd slide deck from a source .md file.

    Returns the .qmd content string, or None if the file has no slide
    divs or has no framework-applicable code.
    """
    if not has_framework_code(src_path, framework):
        return None

    text = Path(src_path).read_text(encoding='utf-8')
    # Section-number tokens (§{sec_x}, §{num:chap_x}) become the label's
    # current number (tools/section_refs.py). Done first, on the raw source,
    # so an error names the source line. Any unresolvable token raises
    # SectionRefError: never emit a deck with a token left in it.
    text = section_refs.resolve(text, str(src_path),
                                root=Path(src_path).resolve().parent.parent)
    # Slides cite exercises by number (":exref:`ex_...`"); render them as the
    # notebooks and the PDF do.
    text = render_exercise_refs(text, src_path, mode='plain')

    # Self-healing cover kickers: rewrite the section number in any
    # "[Dive into Deep Learning · §N.M]{.kicker}" line from CHAPTER_NUMBERING,
    # so slide covers survive chapter renumbering without hand edits.
    rel = None
    sp = str(src_path).replace('\\', '/')
    for key in CHAPTER_NUMBERING:
        if sp.endswith(key):
            rel = key
            break
    nums = CHAPTER_NUMBERING.get(rel) if rel else None
    if nums:
        section = '.'.join(str(n) for n in nums)
        # A translated source may keep the English book title or use its own.
        titles = '|'.join(re.escape(x) for x in i18n.variants('book.title'))
        text = re.sub(
            r'(\[(?:' + titles + r') · §)[0-9]+(?:\.[0-9]+)?(\]\{\.kicker\})',
            lambda m: m.group(1) + section + m.group(2), text)

    slides = parse_slide_blocks(text)
    if not slides:
        return None

    # Drop slides scoped out of this framework (only=/except=). Done before
    # emission so is_first / `---` separators reflect the surviving set.
    slides = [s for s in slides if _slide_applies(s.attrs, framework)]
    if not slides:
        return None

    source_cells = index_source_cells(text)

    # File-level title from H1
    file_title = None
    for line in text.split('\n'):
        s = line.strip()
        if s.startswith('# ') and not s.startswith('## '):
            file_title = re.sub(r'\s*\{#[^}]+\}', '', s[2:]).strip()
            break

    out = []
    out.append('---')
    # Set an explicit document `title:` (the file H1). This is load-bearing,
    # not cosmetic: without it, Quarto's jupyter engine auto-derives a title
    # by *promoting a body `##` heading* (the one near the last code cell),
    # which both spawns a phantom leading title-slide AND steals that
    # heading out of the body, merging two slides into one (overflow). With
    # an explicit title, the heading stays put and the auto title-slide is a
    # predictable duplicate of the real `# H1` cover, which
    # _strip_phantom_title_slide() removes from the rendered HTML. The deck
    # then opens cleanly on its `# H1` cover. See docs/slides.md.
    if file_title:
        _t = translate_directives(file_title)
        _t_yaml = _t.replace('\\', '\\\\').replace('"', '\\"')
        out.append(f'title: "{_t_yaml}"')
    # lang/dir of a localized build (none for English).
    out.extend(i18n.quarto_lang_yaml().splitlines())
    out.append('format:')
    out.append('  revealjs:')
    out.append('    theme: [simple, ../../../_d2l-slides.scss]')
    out.append('    width: 1280')
    out.append('    height: 720')
    out.append('    margin: 0.045')
    out.append('    slide-number: true')
    out.append('    chalkboard: true')
    # No `scrollable:` — it wraps marginally-tall slides in per-slide scroll
    # containers (the "scroll windows") that fight reveal's fit-to-window
    # scaling. Content is authored to fit 720px, so scaling alone suffices.
    out.append('    code-line-numbers: false')
    # The rendered UI-string copy of the overlay (tools/i18n.py render).
    out.append('    include-after-body: ../../../_i18n/_d2l-slides-overlay.html')
    head = _localized_deck_css()
    if head:
        out.append('    include-in-header:')
        out.append('      text: ' + json.dumps(head, ensure_ascii=False))
    # KaTeX renders math with bundled fonts (reliable for `\mathcal`,
    # `\mathbb`, etc.); MathJax 2.7 — Quarto's default for revealjs —
    # ships the math output via dynamic font requests that occasionally
    # render as boxes when the caligraphic / blackboard-bold fonts
    # don't load on time.
    out.append('    html-math-method: katex')
    out.append('execute:')
    out.append('  echo: true')
    out.append('  eval: false')
    out.append('---')
    out.append('')

    if file_title:
        out.append(f'# {translate_directives(file_title)}')
        out.append('')

    for i, slide in enumerate(slides):
        emitted = _emit_slide(slide, source_cells, framework,
                              str(src_path), warnings,
                              is_first=(i == 0))
        out.extend(emitted)
        out.append('')

    qmd = '\n'.join(out)
    # Cell labels must be unique per Quarto. When the same cell ID
    # appears in multiple placeholders (typically `@!id` on the cover
    # plus `@id` on a content slide), append `-fig{N}` to repeats so
    # quarto render accepts them. inject_outputs.py strips the
    # `-fig{N}` suffix when looking up the cell in the executed
    # notebook.
    qmd = _dedupe_labels(qmd)
    return qmd


_LABEL_RE = re.compile(r'^(\s*#\|\s*label:\s*)([a-z][a-z0-9-]*)(\s*)$',
                        re.MULTILINE)


def _dedupe_labels(text: str) -> str:
    """Suffix repeated `#| label: <id>` lines with `-fig{N}`."""
    seen = {}
    def sub(m):
        prefix, label, suffix = m.group(1), m.group(2), m.group(3)
        seen[label] = seen.get(label, 0) + 1
        if seen[label] == 1:
            return m.group(0)
        return f'{prefix}{label}-fig{seen[label]}{suffix}'
    return _LABEL_RE.sub(sub, text)


# A bogus `<section id="title-slide" class="quarto-title-block ...">` that
# Quarto's jupyter engine emits *before* the real `# H1` cover. Quarto
# auto-derives a document `title` from a body heading when a deck has
# `{python}` cells whose last code cell is followed by a heading + prose
# (the markdown engine and code-terminated decks are unaffected, which is
# why some decks phantom and others don't). The deck already carries its
# real cover as `<section ... class="title-slide slide level1 ...">` (the
# `# H1`), so this auto title-slide is a meaningless leading slide. The
# real cover is *never* `quarto-title-block`, so keying on that class
# strips only the phantom. See docs/slides.md "Phantom leading slide".
_PHANTOM_TITLE_SLIDE_RE = re.compile(
    r'<section id="title-slide" class="quarto-title-block\b'
    r'[^"]*">.*?</section>\s*',
    re.DOTALL)


def _bind_parenthesized_inline_boxes(html: str) -> str:
    """Prevent dangling '(' before or orphaned ')' after inline math/code."""
    html = re.sub(
        r'(\([~≈≤≥±]?\s*)(<span class="math inline">[^<]*</span>|<code>[^<]*</code>)([)\],.;:!?]*)',
        r'<span class="nowrap">\1\2\3</span>',
        html,
    )
    return html


def _strip_phantom_title_slide(html: str) -> str:
    """Remove Quarto's auto-generated `quarto-title-block` cover slide.

    Returns the HTML with the (at most one) leading phantom title-slide
    removed so every deck opens on its real `# H1` cover. Content-
    independent: it never matches the real cover (`title-slide slide
    level1`), only the auto-derived `quarto-title-block` section.
    """
    return _PHANTOM_TITLE_SLIDE_RE.sub('', html, count=1)


# ──────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────

def _render_deck_chunk(clone_dir, fw_dir, chunk_rels, base_env):
    """Render one chunk of decks in an ISOLATED clone project, then move the
    outputs back into fw_dir. The clone has its own .quarto cache, so parallel
    chunks never race on the shared crossref INDEX (the read-modify-write
    corruption that made the old multi-process single-project design unsafe).
    Returns {rel: [err_lines]} for decks that produced no HTML."""
    if clone_dir.exists():
        shutil.rmtree(clone_dir)
    clone_dir.mkdir(parents=True)
    (clone_dir / '_quarto.yml').write_text('project:\n  type: default\n',
                                            encoding='utf-8')
    # The clone is a direct child of _slides/, i.e. the SAME depth as a
    # framework dir, so every relative asset path inside a deck resolves
    # identically: ../../../ -> repo root (theme SCSS, static), ../../img and
    # ../../libs -> the shared _slides/ trees (reached without any per-clone
    # copy), and ../img -> this symlink into the repo img tree (figures).
    (clone_dir / 'img').symlink_to(Path('../../img'))
    data_dir = Path.cwd() / 'data'
    if data_dir.exists():
        (clone_dir / 'data').symlink_to(data_dir)
    for rel in chunk_rels:
        dst = clone_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fw_dir / rel, dst)

    proc = subprocess.run(
        ['quarto', 'render', *chunk_rels, '--to', 'revealjs', '--no-execute'],
        cwd=clone_dir, env=base_env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True)
    out_lines = (proc.stdout or '').splitlines()

    errors = {}
    for rel in chunk_rels:
        src_html = clone_dir / Path(rel).with_suffix('.html')
        if src_html.exists():
            dst_html = fw_dir / Path(rel).with_suffix('.html')
            dst_html.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src_html), str(dst_html))
            sidecar = Path(rel).stem + '_files'
            src_files = src_html.parent / sidecar
            if src_files.exists():
                dst_files = dst_html.parent / sidecar
                if dst_files.exists():
                    shutil.rmtree(dst_files)
                shutil.move(str(src_files), str(dst_files))
        else:
            errors[rel] = out_lines or ['no output written']
    shutil.rmtree(clone_dir, ignore_errors=True)
    return errors


def _render_decks_parallel(fw, fw_dir, output_root, rel_paths, base_env,
                           workers):
    """Render rel_paths across up to `workers` isolated clone projects in
    parallel. Returns (file_errors, elapsed_seconds)."""
    if not rel_paths:
        return {}, 0.0
    workers = max(1, min(workers, len(rel_paths)))
    # ~`workers` chunks: amortizes each clone's Quarto project setup (theme
    # SCSS compile) while keeping every worker busy.
    chunk_size = (len(rel_paths) + workers - 1) // workers
    chunks = [rel_paths[i:i + chunk_size]
              for i in range(0, len(rel_paths), chunk_size)]
    print(f'  Rendering {len(rel_paths)} deck(s) across {len(chunks)} '
          f'isolated clone(s) (workers={workers})', flush=True)
    file_errors = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(_render_deck_chunk,
                      output_root / f'.render-{fw}-{i}', fw_dir, chunk,
                      base_env): chunk
            for i, chunk in enumerate(chunks)}
        for fut in as_completed(futs):
            try:
                file_errors.update(fut.result())
            except Exception as exc:  # noqa: BLE001
                for rel in futs[fut]:
                    file_errors[rel] = [f'clone render raised: {exc!r}']
    return file_errors, time.time() - t0


def _remove_deck(fw_dir, rel):
    """Delete the generated/rendered deck of source `rel` under fw_dir.

    Removes `<stem>.qmd`, `<stem>.html`, its exports (`.pptx`, `.pdf`,
    `-latex.zip`), `<stem>_files/` and the render-error
    log. Returns True if anything was there.
    """
    base = fw_dir / rel[:-len('.md')]
    hit = False
    for p in (base.with_suffix('.qmd'), base.with_suffix('.html'),
              base.with_suffix('.pptx'), base.with_suffix('.pdf'),
              base.with_name(base.name + '-latex.zip'),
              fw_dir.parent / 'errors' / fw_dir.name / (rel[:-3] + '.log')):
        if p.is_file():
            p.unlink()
            hit = True
    files_dir = base.parent / f'{base.name}_files'
    if files_dir.is_dir():
        shutil.rmtree(files_dir)
        hit = True
    return hit


def show_cell(src_file, framework, cell_id):
    """Print one cell's slide code with line numbers, and its output items.

    The numbers are the ones a `@<id>[a-b]` / `[out=k]` selector counts
    (docs/slides.md "Splitting a long cell"). Outputs come from the
    committed store (outputs/<fw>/...), else _notebooks/.
    """
    from inject_outputs import resolve_id_outputs, output_items, describe_item
    text = Path(src_file).read_text(encoding='utf-8')
    print(f'=== {src_file} @{cell_id} ({framework}) ===')
    variants = index_source_cells(text).get(cell_id)
    cell = select_variant(variants, framework) if variants else None
    if cell is None:
        print('  (no such cell for this framework)')
        return
    code = clean_cell_lines(cell.lines, framework)
    for i, ln in enumerate(code.split('\n'), start=1):
        print(f'{i:4d} | {ln}')
    res = resolve_id_outputs('_notebooks', 'outputs', framework,
                             Path(src_file).parent.name, Path(src_file).stem)
    items = output_items((res[0] if res else {}).get(cell_id, []))
    print(f'  output items: {len(items)}')
    for k, item in enumerate(items, start=1):
        print(f'  out={k}: {describe_item(item)}')


def main():
    parser = argparse.ArgumentParser(
        description='Generate per-framework Reveal.js slides')
    parser.add_argument('source', type=Path, help='Source d2l-en directory')
    parser.add_argument('output', type=Path, help='Output directory')
    parser.add_argument('--frameworks', nargs='*',
                        default=list(FRAMEWORKS),
                        help='Frameworks to generate (default: all)')
    parser.add_argument('--render', action='store_true',
                        help='Also render slides to HTML')
    parser.add_argument('--workers', type=int, default=8,
                        help='Number of CPU workers for parallel rendering')
    parser.add_argument('--timeout', type=int, default=300,
                        help='Per-slide render timeout in seconds')
    parser.add_argument('--files', nargs='*', default=None,
                        help='Only process these source paths '
                             '(e.g. chapter_foo/bar.md)')
    parser.add_argument('--show-cell', metavar='CELL_ID', default=None,
                        help='Print the cell as a slide emits it, with the '
                             'line numbers and output items that a '
                             '`@<id>[...]` selector counts, for each '
                             '--frameworks; needs --files. Writes nothing.')
    args = parser.parse_args()

    src = args.source
    global DIAGRAM_DIR
    DIAGRAM_DIR = src / 'img' / 'auto'
    file_filter = set(args.files) if args.files else None
    files = list(CHAPTER_NUMBERING.keys())

    # Section-number tokens (§{label}) must all resolve before any deck is
    # written: report every bad one with file and line, then fail.
    token_problems = []
    for rel in files:
        if file_filter and rel not in file_filter:
            continue
        src_file = src / rel
        if src_file.exists():
            token_problems += section_refs.check(
                src_file.read_text(encoding='utf-8'), str(src_file), root=src)
    if token_problems:
        for path, line, msg in token_problems:
            print(f'{path}:{line}: error: {msg}', file=sys.stderr)
        print(f'\nERROR: {len(token_problems)} unresolvable section token(s) '
              f'in slide text (tools/section_refs.py). No decks written.',
              file=sys.stderr)
        sys.exit(1)

    if args.show_cell:
        if not file_filter:
            sys.exit('--show-cell needs --files <chapter/file.md>')
        for rel in sorted(file_filter):
            for fw in args.frameworks:
                show_cell(src / rel, fw, args.show_cell)
        return

    warnings = []
    render_failures = []   # (framework, deck path, error) across all frameworks
    for fw in args.frameworks:
        fw_dir = args.output / fw
        print(f'\n=== {FRAMEWORK_DISPLAY.get(fw, fw)} slides ===')
        spec_errors = []

        generated = 0
        generated_rels = set()
        removed = []
        for rel in files:
            if file_filter and rel not in file_filter:
                continue
            src_file = src / rel
            if not src_file.exists():
                continue

            try:
                content = generate_slides_qmd(src_file, fw, warnings)
            except SlideSpecError as e:
                spec_errors.append(str(e))
                continue
            if content is None:
                # No deck for this framework (any more): drop what an
                # earlier build left, so it reaches neither _book/slides
                # nor the bucket (integrate_slides.sh / upload_r2.sh copy
                # _slides/ wholesale).
                if _remove_deck(fw_dir, rel):
                    removed.append(rel)
                continue

            dst_file = fw_dir / rel.replace('.md', '.qmd')
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            dst_file.write_text(content, encoding='utf-8')
            generated += 1
            generated_rels.add(rel)

        # A full run also drops decks whose source left the book (a deleted
        # or moved file): every deck in fw_dir must come from this run.
        if not file_filter and fw_dir.is_dir():
            for q in sorted(fw_dir.glob('chapter_*/*.qmd')):
                rel = q.relative_to(fw_dir).with_suffix('.md').as_posix()
                if rel not in generated_rels and _remove_deck(fw_dir, rel):
                    removed.append(rel)
            for h in sorted(fw_dir.glob('chapter_*/*.html')):
                rel = h.relative_to(fw_dir).with_suffix('.md').as_posix()
                if rel not in generated_rels and _remove_deck(fw_dir, rel):
                    removed.append(rel)
        for rel in removed:
            print(f'  removed stale deck {fw}/{rel[:-3]}')
        if spec_errors:
            for err in spec_errors:
                print(f'error: {err}', file=sys.stderr)
            print(f'\nERROR: {len(spec_errors)} bad placeholder selector(s) '
                  f'in {fw} decks (docs/slides.md "Splitting a long cell").',
                  file=sys.stderr)
            sys.exit(1)

        if args.render and generated:
            # img / data symlinks (unchanged from previous behavior)
            img_link = fw_dir / 'img'
            if not img_link.exists():
                img_link.symlink_to(Path('../../img'))
            data_link = fw_dir / 'data'
            if not data_link.exists():
                data_dir = Path.cwd() / 'data'
                data_dir.mkdir(exist_ok=True)
                data_link.symlink_to(data_dir)

            # Place a minimal _quarto.yml per-framework so Quarto's
            # `.quarto/` cache (cites index, crossref index) is isolated
            # between frameworks. A shared cache at _slides/.quarto/
            # gets corrupted when one framework's render reads cached
            # state populated by a previous framework's run, producing
            # "Unexpected non-whitespace character after JSON" errors.
            fw_yml = fw_dir / '_quarto.yml'
            if not fw_yml.exists():
                fw_yml.write_text('project:\n  type: default\n',
                                   encoding='utf-8')
            # Remove any legacy shared _quarto.yml at _slides/ root and
            # its accompanying .quarto/ cache (left over from before
            # this fix).
            stale_root_yml = args.output / '_quarto.yml'
            if stale_root_yml.exists():
                stale_root_yml.unlink()
            stale_root_cache = args.output / '.quarto'
            if stale_root_cache.exists():
                shutil.rmtree(stale_root_cache)

            # Per-framework Quarto cache (xref/INDEX, idx/, cites/, …).
            # Prior builds of this tool ran 16 parallel `quarto render`
            # subprocesses that raced on INDEX without locking, producing
            # a JSON document followed by an orphan tail fragment. Once
            # corrupted, every subsequent render in the same project
            # dies with `SyntaxError: Unexpected non-whitespace
            # character after JSON …`. Wipe the cache so the new
            # single-project render starts from a clean slate.
            fw_cache = fw_dir / '.quarto'
            if fw_cache.exists():
                shutil.rmtree(fw_cache)

            # Inject notebook outputs into the slide qmds before rendering, so
            # the rendered HTML carries cached outputs. Source is the committed
            # outputs/ store when present (CPU-only, no execution), falling back
            # to executed _notebooks/. See docs/build-system.md.
            store_dir = Path('outputs')
            notebooks_dir = Path('_notebooks')
            has_store = (store_dir / fw).exists()
            has_nb = notebooks_dir.exists() and (notebooks_dir / fw).exists()
            if has_store or has_nb:
                from inject_outputs import inject_slides, OutputSelectionError
                img_outputs_dir = args.output / 'img' / 'outputs'
                try:
                    inject_slides(str(args.output), fw, str(notebooks_dir),
                                  str(img_outputs_dir),
                                  store_dir=str(store_dir) if has_store
                                  else None)
                except OutputSelectionError as e:
                    print(f'error: {e}', file=sys.stderr)
                    sys.exit(1)

            qmd_files = sorted(fw_dir.rglob('*.qmd'))
            # Honor the --files filter at render time too, so a one-shot
            # rebuild of a single deck doesn't re-render every existing
            # .qmd in the framework directory.
            if file_filter:
                stems = {Path(f).with_suffix('').as_posix()
                         for f in file_filter}
                qmd_files = [
                    q for q in qmd_files
                    if q.relative_to(fw_dir).with_suffix('').as_posix()
                       in stems]

            # Quarto needs nbformat (Python) to parse code chunks even
            # with eval: false. Use any framework's venv that exists.
            base_env = {**os.environ}
            for candidate in (Path(f'.venv-{fw}'), Path('.venv-pytorch'),
                              Path('.venv-jax'), Path('.venv-mxnet'),
                              Path('.venv-tensorflow'), Path('.venv-build')):
                py = candidate.absolute() / 'bin' / 'python'
                if py.exists():
                    base_env['QUARTO_PYTHON'] = str(py)
                    break

            # Quarto's launcher hard-defaults Deno/V8 to
            # --max-old-space-size=8192 (8 GiB). A single-project render of a
            # full framework's ~150 decks exhausts that heap and aborts
            # mid-run with rc=133 (V8 OOM "allocation failure"), silently
            # dropping every deck past ~#92 — e.g. all of the multilayer-
            # perceptrons chapter. The launcher appends QUARTO_DENO_V8_OPTIONS
            # *after* its 8192 default and V8 honours the last occurrence of a
            # flag, so this raises the ceiling.
            #
            # The Makefile (rebuild-book-artifacts) computes a RAM-aware heap
            # via detect_resources.py and passes it in; respect that. This
            # standalone default is only the floor for direct invocations of
            # this script — 24 GiB was still too small for the math-heavy book
            # (mxnet aborted at rc=133 during project setup), so use a 40 GiB
            # floor. Callers on small-RAM hosts should lower it AND render
            # frameworks sequentially (`make -j1 slides`) to fit.
            base_env.setdefault(
                'QUARTO_DENO_V8_OPTIONS',
                '--max-old-space-size=40960,--max-heap-size=40960')

            error_dir = fw_dir.parent / 'errors' / fw
            error_dir.mkdir(parents=True, exist_ok=True)

            # Render the framework as a single Quarto project. Quarto
            # renders files sequentially within one process, so its
            # writes to .quarto/xref/INDEX are not racing. Spawning N
            # parallel `quarto render <single.qmd>` subprocesses (the
            # previous design) was unsafe — the per-file workers all did
            # read-modify-write on the shared INDEX without locking, and
            # under contention a slow writer's bytes were truncated to
            # the fast writer's length, leaving a valid JSON document
            # followed by an orphan tail fragment. Subsequent renders
            # then died with `SyntaxError: Unexpected non-whitespace
            # character after JSON at position …` from
            # `crossrefIndexForOutputFile`. --workers is preserved as a
            # CLI knob for backwards compatibility but is now ignored.
            # ── Incremental render (#1) ──────────────────────────────────
            # Re-render only decks whose post-injection .qmd content hash
            # changed (this hash covers BOTH slide-text edits AND injected
            # code-output changes, so a changed evaluation also triggers a
            # re-render) or whose .html output is missing. Hashes persist in
            # _slides/<fw>/.deckhashes.json. A nav/prose-only rebuild becomes
            # zero deck renders; a deck whose text or outputs changed is never
            # skipped.
            all_rel = [str(q.relative_to(fw_dir)) for q in qmd_files]
            hash_store = fw_dir / '.deckhashes.json'
            try:
                old_hashes = json.loads(hash_store.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                old_hashes = {}
            # Each .qmd names the deck theme and overlay by path
            # (../../../ from <fw>/<chapter>/), so their content is folded
            # into every deck's hash: a theme or overlay edit re-renders all
            # decks, which link the theme CSS under a content-hashed name.
            theme_root = fw_dir.parent.parent
            theme_bytes = b''.join(
                (theme_root / f).read_bytes()
                if (theme_root / f).exists() else b''
                for f in ('_d2l-slides.scss',
                          '_i18n/_d2l-slides-overlay.html'))
            cur_hashes = {
                rel: hashlib.sha256(
                    (fw_dir / rel).read_bytes() + theme_bytes).hexdigest()
                for rel in all_rel}

            for rel in removed:
                old_hashes.pop(rel[:-3] + '.qmd', None)

            def _needs_render(rel):
                html = fw_dir / Path(rel).with_suffix('.html')
                return (cur_hashes[rel] != old_hashes.get(rel)
                        or not html.exists())

            rel_paths = [rel for rel in all_rel if _needs_render(rel)]
            total = len(rel_paths)
            n_skip = len(all_rel) - total
            print(f'  {len(all_rel)} deck(s): {total} changed/new to render, '
                  f'{n_skip} unchanged (skipped)')

            # --no-execute skips Quarto's per-deck Python-kernel startup;
            # code outputs are already injected. Render the changed decks
            # across up to --workers ISOLATED clone projects in parallel (#2):
            # each clone is a direct child of _slides/ (so a deck's ../../../
            # theme + static, ../../img/outputs and ../../libs shared trees,
            # and ../img figures all resolve exactly as in the framework dir)
            # with its OWN .quarto cache — sidestepping the crossref-INDEX
            # corruption that made the previous multi-process single-project
            # design unsafe. Rendered outputs are moved back into fw_dir; the
            # shared-libs dedup below then runs over fw_dir as before.
            file_errors, elapsed = _render_decks_parallel(
                fw, fw_dir, args.output, rel_paths, base_env, args.workers)
            rc = 1 if file_errors else 0

            # Any attempted deck without a corresponding .html output is a
            # failure (Quarto sometimes emits FAIL without a non-zero exit).
            failed_paths = set(file_errors.keys())
            for rel in rel_paths:
                html = fw_dir / Path(rel).with_suffix('.html')
                if not html.exists():
                    failed_paths.add(rel)

            # A non-zero exit that didn't surface as a per-file FAIL means the
            # project-level render died before any file re-rendered (typical
            # cause: a theme SCSS compile error). Old .html from a prior build
            # still exist, so the existence check above would otherwise report
            # 0 failures. Treat every attempted file as failed.
            if rc != 0 and not failed_paths:
                for rel in rel_paths:
                    failed_paths.add(rel)
                    file_errors.setdefault(rel, []).append(
                        f'quarto exited rc={rc} before any per-file render '
                        f'completed (likely theme SCSS compile error)')

            for rel in sorted(failed_paths):
                log_path = error_dir / Path(rel).with_suffix('.log')
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.write_text('\n'.join(file_errors.get(rel, [])) or
                                    'no output written')

            results = [
                (fw_dir / rel, rel not in failed_paths,
                 '\n'.join(file_errors.get(rel, [])) if rel in failed_paths
                 else None)
                for rel in rel_paths
            ]
            failures = [(q, err) for q, ok, err in results if not ok]
            render_failures.extend((fw, q, err) for q, err in failures)

            # Persist hashes so the next run skips unchanged decks. Start from
            # the previous map so a --files subset build does NOT discard the
            # hashes of decks it never touched; update every processed deck
            # that succeeded; drop failed decks so they retry next run. On a
            # full run (no --files filter) prune entries for decks that no
            # longer exist.
            new_hashes = dict(old_hashes)
            for rel in all_rel:
                if rel in failed_paths:
                    new_hashes.pop(rel, None)
                else:
                    new_hashes[rel] = cur_hashes[rel]
            if not file_filter:
                new_hashes = {rel: new_hashes[rel]
                              for rel in all_rel if rel in new_hashes}
            try:
                hash_store.write_text(
                    json.dumps(new_hashes, indent=0, sort_keys=True),
                    encoding='utf-8')
            except OSError:
                pass

            print(f'  Rendered {total - len(failures)} / {total} '
                  f'({len(failures)} failed), {n_skip} unchanged '
                  f'in {elapsed:.0f}s (rc={rc})')

            # Dedupe per-deck `<deck>_files/libs/` into a shared
            # `_slides/libs/`. Quarto writes a full copy of revealjs +
            # plugins (~115 files) next to every deck; with 261 decks
            # that balloons the deployed tree to ~30k extra files,
            # which makes incremental upload painfully slow. The libs
            # are byte-identical across decks (and across frameworks),
            # so we keep one copy and rewrite each deck's HTML to
            # point at it via a relative path.
            shared_libs = args.output / 'libs'
            for deck_html in sorted(fw_dir.rglob('*.html')):
                # Quarto's revealjs plugins ship .html assets (e.g.
                # speaker-view.html) under <deck>_files/libs/. Skip
                # anything inside a *_files/ tree — only top-level
                # deck HTMLs need rewriting.
                if any(p.endswith('_files') for p in deck_html.parts):
                    continue
                files_dir = deck_html.parent / f'{deck_html.stem}_files'
                per_deck_libs = files_dir / 'libs'
                # Merge per-deck libs into the shared tree on every
                # deck (not just when shared doesn't exist). Quarto
                # bakes a content-hash into the compiled theme CSS
                # filename (e.g. `quarto-<sha>.css`), and different
                # SCSS compiles across frameworks / across rebuilds
                # produce different hashes. The HTML rewrite below
                # only changes the *directory* prefix, so the
                # filename has to exist in shared — otherwise the
                # deck loads no theme CSS at all. Copy adds new
                # hashed siblings without clobbering existing ones.
                if per_deck_libs.exists():
                    shutil.copytree(per_deck_libs, shared_libs,
                                    dirs_exist_ok=True)
                rel_libs = os.path.relpath(
                    shared_libs, deck_html.parent) + '/'
                old_ref = f'{deck_html.stem}_files/libs/'
                text = deck_html.read_text(encoding='utf-8')
                new_text = text.replace(old_ref, rel_libs)
                # Strip Quarto's phantom auto-title-slide so the deck
                # opens on its real `# H1` cover (see
                # _strip_phantom_title_slide). Applies to every deck;
                # a no-op when no phantom is present.
                new_text = _strip_phantom_title_slide(new_text)
                new_text = _bind_parenthesized_inline_boxes(new_text)
                if new_text != text:
                    deck_html.write_text(new_text, encoding='utf-8')
                if per_deck_libs.exists():
                    shutil.rmtree(per_deck_libs)
                if files_dir.exists():
                    try:
                        files_dir.rmdir()
                    except OSError:
                        pass  # not empty — keep figure-revealjs/ etc.

        print(f'  Generated {generated} slide deck(s)')

    if warnings:
        print(f'\n{len(warnings)} placeholder warning(s):')
        for w in warnings[:30]:
            print(f'  {w}')
        if len(warnings) > 30:
            print(f'  ... and {len(warnings) - 30} more')

    print(f'\nDone. Slides in {args.output}/')

    # A non-empty render-failure set MUST be fatal. Previously main()
    # returned 0 even when quarto dropped decks (e.g. the V8-heap OOM that
    # silently lost ~40% of decks past ~#92), so the Makefile `.built` stamp
    # was touched and the broken slide set shipped. Exit non-zero so
    # `make slides` fails loudly and the stamp is not written.
    if render_failures:
        print(f'\nERROR: {len(render_failures)} slide deck(s) failed to '
              f'render — see _slides/errors/. Failing the build.',
              file=sys.stderr)
        for fw, q, _ in render_failures[:40]:
            print(f'  [{fw}] {q}', file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
