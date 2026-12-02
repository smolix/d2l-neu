#!/usr/bin/env python3
"""Convert d2l markdown files to Quarto .qmd format.

Usage:
    python d2l_preprocess.py <source_dir> <output_dir> [--primary pytorch]

Converts d2l-en markdown files to Quarto .qmd format with:
- Directive translation (labels, refs, citations, equations)
- Multi-framework tab display (primary framework executes, others display-only)
- Code block conversion to Quarto executable cells
- Prose tab sections (:begin_tab:/:end_tab:) to Quarto panel-tabsets
- No tabsets on pages of single-framework parts (SINGLE_FRAMEWORK_PARTS)
"""

import json
import re
import sys
import argparse
try:
    from exercise_refs import render as render_exercise_refs
    import i18n
    import preamble
except ImportError:  # imported as tools.d2l_preprocess
    from tools.exercise_refs import render as render_exercise_refs
    from tools import i18n
    from tools import preamble
from pathlib import Path
from typing import Optional

# ──────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────

FRAMEWORKS = ['pytorch', 'tensorflow', 'jax', 'mxnet']
FRAMEWORK_DISPLAY = {
    'pytorch': 'PyTorch',
    'mxnet': 'MXNet',
    'tensorflow': 'TensorFlow',
    'jax': 'JAX',
}

# Book parts that carry one framework. The HTML book renders the code cells,
# outputs and tab notes of their pages without the framework tab bar (no
# panel-tabset), and marks each page with its framework so the Slides and
# notebook buttons point at it whatever the reader chose on other pages.
# Keys are chapter-directory prefixes, values the part's framework. Only the
# HTML path (convert_file) reads this; PDFs, slides and notebooks are one
# framework each already. See docs/build-system.md §6.11. To switch the
# Image Models part on, add: 'chapter_image-models': 'pytorch',
SINGLE_FRAMEWORK_PARTS = {
    'chapter_lm-': 'pytorch',
}

# Hidden page marker read by _d2l-tabs.html and _d2l-notebooks.html.
SINGLE_FRAMEWORK_MARKER = (
    '```{{=html}}\n'
    '<div id="d2l-single-framework" data-framework="{fw}" hidden></div>\n'
    '```')


def single_framework(src_path):
    """The one framework of the part that holds src_path, or None."""
    chapter = Path(src_path).parent.name
    for prefix, fw in SINGLE_FRAMEWORK_PARTS.items():
        if chapter.startswith(prefix):
            return fw
    return None


_TAB_DIRECTIVE_RE = re.compile(r'^(?:#@tab|%%tab)\s+(.+)$', re.MULTILINE)


def tab_frameworks(text):
    """Frameworks named by the `#@tab` / `%%tab` lines of a source text.

    `all` is not a framework; a text with no tags (or only `all`) gives the
    empty set.
    """
    fws = set()
    for m in _TAB_DIRECTIVE_RE.finditer(text):
        fws |= {t.strip() for t in m.group(1).split(',')}
    return fws & set(FRAMEWORKS)


def _file_tab_frameworks(path):
    try:
        return tab_frameworks(Path(path).read_text(encoding='utf-8'))
    except OSError:
        return set()


def page_frameworks(src_path, text=None):
    """The frameworks a page carries, in FRAMEWORKS order.

    A page whose code cells are tagged carries the frameworks its tags name
    (the frameworks its code tabsets show). An untagged page (a chapter
    index, a prose-only section, or one whose cells are all untagged) takes
    the union over the tagged pages of its chapter directory, its siblings in
    ALL_CHAPTER_FILES; with no tagged sibling it carries all four. So the
    index of a PyTorch+JAX Advanced chapter is PyTorch+JAX, while a Basics,
    math or Tools index stays four-framework. LIB_ONLY files (absent from
    ALL_CHAPTER_FILES) are not siblings. Used for slide decks
    (gen_slides.has_framework_code) and exercise panes (expand_exercise_tabs).
    """
    src_path = Path(src_path)
    own = (tab_frameworks(text) if text is not None
           else _file_tab_frameworks(src_path))
    if not own:
        chapter = src_path.parent.name
        for rel in ALL_CHAPTER_FILES:
            rp = Path(rel)
            if rp.parent.name == chapter and rp.name != src_path.name:
                own |= _file_tab_frameworks(src_path.parent / rp.name)
    if not own:
        own = set(FRAMEWORKS)
    return [fw for fw in FRAMEWORKS if fw in own]


_current_src = None  # the file convert_file is converting, for warnings


def _warn_dropped(what, fws, solo):
    print(f'  WARNING: {_current_src or "?"}: {what} for '
          f'{", ".join(sorted(fws))} not rendered: a single-framework '
          f'({solo}) page (SINGLE_FRAMEWORK_PARTS)', file=sys.stderr)

# ──────────────────────────────────────────────────────────
# Block types
# ──────────────────────────────────────────────────────────

class MarkdownBlock:
    def __init__(self, lines):
        self.lines = lines

class CodeBlock:
    def __init__(self, info, lines, tab=None, cell_id=None):
        self.info = info       # info string after opening ```
        self.lines = lines     # code content lines
        self.tab = tab         # None, 'all', 'pytorch', etc.
        self.cell_id = cell_id # stable #<id> from info string, or None

class CodeTabSet:
    """Grouped consecutive framework-specific code blocks."""
    def __init__(self):
        self.tabs = {}         # framework -> list of code lines
        self.ids = {}          # framework -> cell_id (or None)

class TocBlock:
    """Table of contents block - handled by _quarto.yml, skipped in output."""
    def __init__(self, lines):
        self.lines = lines

# ──────────────────────────────────────────────────────────
# Parsing
# ──────────────────────────────────────────────────────────

def extract_tab(lines):
    """Extract tab marker from first line(s) of code.

    Returns (tab_string, cleaned_lines). Untagged Python cells default
    to 'all' (was None in the legacy convention) — every Python cell
    has a tab value after this call. Non-Python blocks bypass this
    function and keep tab=None.
    """
    if not lines:
        return 'all', lines

    # Skip leading blank lines
    start = 0
    while start < len(lines) and lines[start].strip() == '':
        start += 1
    if start >= len(lines):
        return 'all', lines

    first = lines[start]

    # %%tab style (IPython magic)
    m = re.match(r'^%%tab\s+([\w,\s]+)$', first)
    if m:
        return m.group(1).strip(), lines[start + 1:]

    # #@tab style (comment)
    m = re.match(r'^#@tab\s+([\w,\s]+)$', first)
    if m:
        return m.group(1).strip(), lines[start + 1:]

    return 'all', lines


def is_boilerplate(lines):
    """Check if code block is d2lbook tab setup boilerplate."""
    text = '\n'.join(lines)
    return ('%load_ext d2lbook.tab' in text
            or 'tab.interact_select' in text)


def is_python_block(info):
    """Check if a code fence info string indicates Python code."""
    return ('.python' in info or info == 'python'
            or info.startswith('{.python'))


# Match `#<id>` inside a fence info string (e.g. `{.python .input #foo}`).
# Anchored on whitespace or `{` so it doesn't confuse `#@tab` (which
# appears inside the fence body, never in the info string).
_CELL_ID_RE = re.compile(r'(?:^|[\s{])#([a-z][a-z0-9-]*)(?=\s|\}|$)')


def extract_cell_id(info):
    """Return the `#<id>` from a fence info string, or None."""
    m = _CELL_ID_RE.search(info)
    return m.group(1) if m else None


def clean_save_markers(lines):
    """Remove #@save markers from code lines."""
    return [re.sub(r'\s*#@save\b', '', line) for line in lines]


_SLIDES_BLOCK_RE = re.compile(
    r'(?ms)^<!--\s*slides\s*-->\s*\n.*\Z')


def strip_slide_divs(text):
    """Strip the trailing `<!-- slides -->` section from a source .md.

    Slide divs (`::: {.slide}` etc.) live below this marker and are
    consumed by `gen_slides.py`. The HTML book / PDF / per-fw notebook
    renders should not see them.

    Also drops the build-only `<!-- execution: locked; ... -->` directive
    (tools/locks.py), so it reaches no rendered page, PDF or notebook; the
    slide generator reads only slide divs and never sees it either.
    """
    from locks import strip_directive
    return strip_directive(_SLIDES_BLOCK_RE.sub('', text))


def parse_blocks(text):
    """Parse d2l markdown text into a list of blocks."""
    src_lines = text.split('\n')
    blocks = []
    md_lines = []
    i = 0

    while i < len(src_lines):
        line = src_lines[i]

        # Detect opening code fence
        m = re.match(r'^```(.*)$', line)
        if m and not line.startswith('````'):
            # Flush accumulated markdown
            if md_lines:
                blocks.append(MarkdownBlock(list(md_lines)))
                md_lines = []

            info = m.group(1).strip()
            code_lines = []
            i += 1

            # Collect until closing fence
            while i < len(src_lines):
                if re.match(r'^```\s*$', src_lines[i]):
                    i += 1
                    break
                code_lines.append(src_lines[i])
                i += 1

            # Classify the block
            if info == 'toc':
                blocks.append(TocBlock(code_lines))
            elif is_python_block(info):
                if is_boilerplate(code_lines):
                    # Drop the d2lbook tab boilerplate cell
                    continue
                tab, cleaned = extract_tab(code_lines)
                cleaned = clean_save_markers(cleaned)
                cell_id = extract_cell_id(info)
                blocks.append(CodeBlock(info, cleaned, tab, cell_id))
            else:
                # Non-Python code (bash, etc.) - keep as-is
                blocks.append(CodeBlock(info, code_lines, None))
        else:
            md_lines.append(line)
            i += 1

    if md_lines:
        blocks.append(MarkdownBlock(md_lines))

    return blocks


def group_code_tabs(blocks, primary):
    """Group consecutive framework-specific code blocks into CodeTabSets.

    Handles single-framework blocks (%%tab pytorch), multi-framework blocks
    (%%tab mxnet, pytorch), and skips blank lines between them.

    ALL framework-specific blocks end up in a CodeTabSet (even if only one
    framework has content), so that the tab visibility JS can hide them
    when a different framework is selected.
    """
    result = []
    i = 0

    def is_fw_specific(block):
        """Is this a code block tagged with specific framework(s)?"""
        if not isinstance(block, CodeBlock):
            return False
        if block.tab is None or block.tab == 'all':
            return False
        tabs = [t.strip() for t in block.tab.split(',')]
        return any(t in FRAMEWORKS for t in tabs)

    def is_blank_md(block):
        """Is this a MarkdownBlock containing only whitespace?"""
        return (isinstance(block, MarkdownBlock)
                and all(line.strip() == '' for line in block.lines))

    while i < len(blocks):
        block = blocks[i]

        if is_fw_specific(block):
            # Accumulate consecutive framework-specific blocks into a tabset,
            # skipping blank markdown lines between them.
            # Multi-framework blocks (e.g. "mxnet, pytorch") contribute their
            # code to each listed framework's tab.
            tabset = CodeTabSet()
            while i < len(blocks):
                if is_fw_specific(blocks[i]):
                    cb = blocks[i]
                    fws = [t.strip() for t in cb.tab.split(',')]
                    # Start a new tabset (separate code cell) when a listed
                    # framework already has content in this one, or when the
                    # cell id changes: the per-framework variants of one cell
                    # share its id, so a different id is a different cell
                    # (lenet's PyTorch-only init_cnn must not share a tabset
                    # with the MXNet LeNet class that follows it).
                    ids = {x for x in tabset.ids.values() if x is not None}
                    if (any(fw in tabset.tabs for fw in fws if fw in FRAMEWORKS)
                            or (cb.cell_id is not None and ids
                                and cb.cell_id not in ids)):
                        result.append(tabset)
                        tabset = CodeTabSet()
                    for fw in fws:
                        if fw in FRAMEWORKS:
                            tabset.tabs[fw] = cb.lines
                            tabset.ids[fw] = cb.cell_id
                    i += 1
                elif (is_blank_md(blocks[i])
                      and i + 1 < len(blocks)
                      and is_fw_specific(blocks[i + 1])):
                    # Skip blank lines between tab blocks
                    i += 1
                else:
                    break

            # Always keep as a tabset (even with 1 tab) so the
            # visibility JS can hide it when another framework is selected
            result.append(tabset)
        else:
            result.append(block)
            i += 1

    return result

def hide_canonical_preambles(blocks):
    """Drop the standard imports cell from a rendered page (HTML and PDF).

    A framework's code that equals its canonical preamble byte for byte
    (tools/preamble.py) is removed from its tabset, and a tabset left empty
    is dropped; so is an untagged cell that equals a canonical block. The
    installation page teaches the preamble once (preamble.TEACH_LABEL), so
    repeating it atop every section adds nothing. Any cell that differs
    stays visible, which keeps unique preambles on the page. Notebooks
    (gen_notebooks.py) do not call this: they need the imports to run.
    """
    out = []
    for block in blocks:
        if isinstance(block, CodeTabSet):
            for fw in [fw for fw, lines in block.tabs.items()
                       if preamble.is_canonical(lines, fw)]:
                del block.tabs[fw]
                block.ids.pop(fw, None)
            if not block.tabs:
                continue
        elif (isinstance(block, CodeBlock) and block.tab == 'all'
              and is_python_block(block.info)
              and preamble.is_canonical(block.lines)):
            continue
        out.append(block)
    return out

# ──────────────────────────────────────────────────────────
# Directive translation
# ──────────────────────────────────────────────────────────

def convert_label_id(label):
    """Convert d2l label to Quarto identifier.

    sec_linear_regression -> sec-linear-regression
    fig_wake_word         -> fig-wake-word
    tab_intro_decade      -> tbl-intro-decade
    eq_price-area         -> eq-price-area
    chap_introduction     -> sec-chap-introduction
    subsec_linear_model   -> sec-linear-model
    eq_sgd-xt+1-xstar     -> eq-sgd-xt-plus-1-xstar
    """
    prefix_map = [
        ('fig_',    'fig-'),
        ('img_',    'fig-'),     # d2l uses img_ for some figures
        ('tab_',    'tbl-'),
        ('table_',  'tbl-'),     # d2l uses table_ for some tables
        ('eq_',     'eq-'),
        ('eqref_',  'eq-'),      # some d2l eqlabels have eqref_ prefix
        ('sec_',    'sec-'),
        ('chap_',   'sec-chap-'),     # chapter index labels (distinct from sec_)
        ('subsec_', 'sec-'),
    ]
    for old, new in prefix_map:
        if label.startswith(old):
            rest = label[len(old):]
            return _sanitize_id(new + rest.replace('_', '-'))
    # No recognized prefix — use explicit mapping for known bare labels
    bare_label = label.replace('_', '-')
    return _sanitize_id(BARE_LABEL_MAP.get(bare_label, bare_label))


def _sanitize_id(ident):
    """Replace characters pandoc-crossref rejects in identifiers."""
    return ident.replace('+', '-plus-')


# Known bare labels (no standard prefix in original d2l source)
# mapped to their correct Quarto type prefix.
BARE_LABEL_MAP = {
    'asha': 'fig-asha',
    'field-visual': 'fig-field-visual',
    'distributed-scheduling': 'fig-distributed-scheduling',
    'synchronous-sh': 'fig-synchronous-sh',
    'oo-design-data': 'sec-oo-design-data',
    'oo-design-training': 'sec-oo-design-training',
    'oo-design-utilities': 'sec-oo-design-utilities',
    'subsec-connection-to-mat-transposition': 'sec-connection-to-mat-transposition',
}


def translate_directives(text):
    """Translate all d2l directives in markdown text to Quarto equivalents."""

    # ── Emphasis-wrapped display equations ──
    # (**$$equation$$**) → $$equation$$
    text = re.sub(r'\(\*\*(\$\$.*?\$\$)\*\*\)', r'\1', text)

    # ── Heading + label ──
    # # Heading\n:label:`sec_foo`  →  # Heading {#sec-foo}
    text = re.sub(
        r'^(#{1,6}\s+.+?)\s*\n:label:`([^`]+)`',
        lambda m: f'{m.group(1)} {{#{convert_label_id(m.group(2))}}}',
        text, flags=re.MULTILINE)

    # Captions may hold one level of balanced brackets (math like $E[R]$ or
    # $[a,b]$); a caption regex that stopped at the first ']' left the label
    # detached, printed as literal '{#fig-…}' text on the page.
    # ── Figure + width + label ──
    # ![caption](path)\n:width:`Npx`\n:label:`fig_foo`
    #   → ![caption](path){#fig-foo width="Npx"}
    text = re.sub(
        r'^(!\[(?:[^\[\]]|\[[^\[\]]*\])*\]\([^)]+\))\s*\n:width:`([^`]+)`\s*\n:label:`([^`]+)`',
        lambda m: (f'{m.group(1)}'
                   f'{{#{convert_label_id(m.group(3))} width="{m.group(2)}"}}'),
        text, flags=re.MULTILINE)

    # ── Figure + label (no width) ──
    # ![caption](path)\n:label:`fig_foo`  →  ![caption](path){#fig-foo}
    text = re.sub(
        r'^(!\[(?:[^\[\]]|\[[^\[\]]*\])*\]\([^)]+\))\s*\n:label:`([^`]+)`',
        lambda m: f'{m.group(1)}{{#{convert_label_id(m.group(2))}}}',
        text, flags=re.MULTILINE)

    # ── Standalone :width: (figure width without label, just strip it) ──
    text = re.sub(r'^:width:`[^`]+`\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^:height:`[^`]+`\s*$', '', text, flags=re.MULTILINE)

    # ── Display equation + label (same line) ──
    # $$...$$ :eqlabel:`eq_foo`  →  $$...$$ {#eq-foo}
    # eqlabel ALWAYS produces eq- prefix regardless of the label's own prefix
    def eqlabel_to_eq(label):
        """Force eq- prefix for equation labels."""
        converted = convert_label_id(label)
        # Strip any non-eq prefix that convert_label_id might have added
        for pfx in ('fig-', 'tbl-', 'sec-'):
            if converted.startswith(pfx):
                converted = 'eq-' + converted[len(pfx):]
                break
        if not converted.startswith('eq-'):
            converted = 'eq-' + converted
        return converted

    text = re.sub(
        r'(\$\$[^\n]*\$\$)\s*:eqlabel:`([^`]+)`',
        lambda m: f'{m.group(1)} {{#{eqlabel_to_eq(m.group(2))}}}',
        text)

    # ── Display equation + label (next line) ──
    # $$..$$\n:eqlabel:`eq_foo`  →  $$...$$ {#eq-foo}
    text = re.sub(
        r'(\$\$[^\n]*\$\$)[ \t]*\n[ \t]*:eqlabel:`([^`]+)`',
        lambda m: f'{m.group(1)} {{#{eqlabel_to_eq(m.group(2))}}}',
        text, flags=re.MULTILINE)

    # ── Multi-line display equation labels ──
    # $$\n...\n$$\n:eqlabel:`eq_foo`  (also indented inside a list item)
    text = re.sub(
        r'^([ \t]*\$\$)[ \t]*\n[ \t]*:eqlabel:`([^`]+)`',
        lambda m: f'{m.group(1)} {{#{eqlabel_to_eq(m.group(2))}}}',
        text, flags=re.MULTILINE)

    # ── Table caption + label ──
    # :Caption Text\n:label:`tab_foo`\n\n|...|
    # → <!-- tbl-caption:Caption Text {#tbl-foo} -->\n\n|...|
    # Post-processing will move this to after the table.
    def replace_table_header(m):
        caption = m.group(1).strip()
        label = m.group(2)
        qlabel = convert_label_id(label)
        return f'<!-- tbl-caption:{caption} {{#{qlabel}}} -->'

    text = re.sub(
        r'^:(?!label:|width:|height:|begin_tab:|end_tab:|eqlabel:|numref:|eqref:|ref:|cite|bibliography:|class:|func:|mod:)([^\n]+)\n:label:`([^`]+)`',
        replace_table_header,
        text, flags=re.MULTILINE)

    # ── Inline equation references ──
    # eqref always produces eq- prefix
    text = re.sub(
        r':eqref:`([^`\s]+)`',
        lambda m: f'@{eqlabel_to_eq(m.group(1))}',
        text)

    # ── Numbered cross-references (single or double backticks) ──
    text = re.sub(
        r':numref:`{1,2}([^`\s]+)`{1,2}',
        lambda m: f'@{convert_label_id(m.group(1))}',
        text)

    # ── Section range references ──
    # @sec-foo--@sec-bar → @sec-foo to @sec-bar
    text = re.sub(
        r'@(sec-[a-zA-Z0-9-]+)--@(sec-[a-zA-Z0-9-]+)',
        r'@\1 to @\2', text)
    # @sec-foo---word → @sec-foo --- word (em-dash separated from ref)
    text = re.sub(
        r'@(sec-[a-zA-Z0-9-]+)---(\w)',
        r'@\1 --- \2', text)

    # ── Named cross-references ──
    text = re.sub(
        r':ref:`([^`\s]+)`',
        lambda m: f'@{convert_label_id(m.group(1))}',
        text)

    # ── Citations (parenthetical) ──
    # :cite:`A.2020,B.2021` → [@A.2020; @B.2021]
    # A key with a character pandoc does not allow in a bare key (d2l.bib has
    # He.Zhang.Ren.ea.2016*1) is braced, @{key}; bare, pandoc cut the key at
    # the "*", cited the wrong entry, and paired the "*" with later emphasis.
    def cite_key(k):
        if re.fullmatch(r'\w(?:[\w:.#$%&\-+?<>~/]*\w)?', k):
            return f'@{k}'
        return f'@{{{k}}}'

    def replace_cite(m):
        keys = [k.strip() for k in m.group(1).split(',')]
        inner = '; '.join(cite_key(k) for k in keys)
        return f'[{inner}]'

    text = re.sub(r':cite:`([^`]+)`', replace_cite, text)

    # ── Citations (textual) ──
    # :citet:`Key.2023` → @Key.2023
    # Ensure trailing sentence punctuation doesn't attach to the citation key
    def replace_citet(m):
        keys = [k.strip() for k in m.group(1).split(',')]
        return '; '.join(cite_key(k) for k in keys)

    text = re.sub(r':citet:`([^`]+)`', replace_citet, text)

    # Fix citation keys with trailing sentence period: @Key.2023. → @Key.2023 .
    # Pandoc would otherwise treat "Key.2023." as the citation key.
    text = re.sub(r'(@[A-Z][A-Za-z.]+\.\d{4}[a-z]?)\.(\s)', r'\1 .\2', text)
    text = re.sub(r'(@[A-Z][A-Za-z.]+\.\d{4}[a-z]?)\.\n', r'\1 .\n', text)

    # The legacy inline slide markers ([**text**], (**text**), [~~text~~],
    # (~~text~~)) are gone from the corpus (slides live in <!-- slides -->
    # sections), so they are no longer stripped here. Stripping them ate
    # ordinary bold text in parentheses: "(**ELBO**)" rendered as "ELBO", and
    # a lazy match across lines unbalanced the ** of a whole paragraph.

    # ── LaTeX math fixes ──
    # _\mathcal{X} → _{\mathcal{X}} (required by unicode-math / XeTeX)
    text = re.sub(
        r'_\\(math(?:cal|bf|sf|it|rm|bb))\{([^}]*)\}',
        r'_{\\\1{\2}}', text)

    # ── Standalone :label: (catch-all for any remaining) ──
    text = re.sub(
        r'^:label:`([^`]+)`\s*$',
        lambda m: f'{{#{convert_label_id(m.group(1))}}}',
        text, flags=re.MULTILINE)

    # ── :bibliography: directive → handled by _quarto.yml, drop ──
    text = re.sub(r'^:bibliography:`[^`]+`\s*$', '', text, flags=re.MULTILINE)

    # ── Python cross-references ──
    text = re.sub(r':class:`([^`]+)`', r'`\1`', text)
    text = re.sub(r':func:`([^`]+)`', r'`\1`', text)
    text = re.sub(r':mod:`([^`]+)`', r'`\1`', text)

    return text


def _tab_fws(match):
    """Frameworks named by a :begin_tab: match ("mxnet, pytorch" names two)."""
    return {f.strip() for f in match.group(1).split(',')}


_EX_TAB_BEGIN = re.compile(r'^:begin_tab:`([^`]+)`\s*$')
_EX_ITEM = re.compile(r'^(\d+)\. ')
_EX_LABEL = re.compile(r':(?:eq)?label:`[^`]+`')
# Equations between these lines are not auto-numbered (number_all_equations).
NO_AUTO_EQ_BEGIN = '<!-- d2l:no-auto-eq -->'
NO_AUTO_EQ_END = '<!-- /d2l:no-auto-eq -->'


# Structural text of a section: its `## Exercises` heading and the
# `[Discussions](...)` forum link. A translated source may keep the English
# words or use the catalog's (tools/i18n.py: book.exercises_heading,
# book.discussions_link); both are recognised.
EXERCISES_HEADINGS = tuple('## ' + h for h in
                           i18n.variants('book.exercises_heading'))
DISCUSSIONS_LINKS = tuple(f'[{d}]' for d in
                          i18n.variants('book.discussions_link'))


def _exercise_body(lines):
    """(first, end) line indices of the body of `## Exercises`.

    The body runs from the line after the heading up to, not including, the
    Discussions link(s) (a `[Discussions]` line or the `:begin_tab:` wrapping
    one), `<!-- slides -->`, or the next `#`/`##` heading.
    """
    a = next((i for i, l in enumerate(lines)
              if l.startswith(EXERCISES_HEADINGS)), None)
    if a is None:
        return None
    for i in range(a + 1, len(lines)):
        l = lines[i]
        if l.startswith(('<!-- slides -->', *DISCUSSIONS_LINKS, '# ', '## ')):
            return a + 1, i
        if _EX_TAB_BEGIN.match(l):
            nxt = next((m for m in lines[i + 1:] if m.strip()), '')
            if nxt.startswith(DISCUSSIONS_LINKS):
                return a + 1, i
    return a + 1, len(lines)


def _number_exercise_items(seg):
    """Pair each line of one list segment with its problem number (or None).

    Mirrors tools/exercise_refs.py::labels_in, which numbers the :exref:
    references: a segment (untabbed run, or one :begin_tab: block) counts from
    its first marker, and an unindented paragraph restarts the count.
    """
    out, count = [], None
    for l in seg:
        n = None
        m = _EX_ITEM.match(l)
        if m:
            count = int(m.group(1)) if count is None else count + 1
            n = count
        elif l.strip() and not l[0].isspace() and not l.startswith('*Adapted from'):
            count = None
        out.append((l, n))
    return out


def _drop_labels(seg):
    """Remove :label:/:eqlabel: directives (and lines holding nothing else)."""
    out = []
    for l in seg:
        if _EX_LABEL.search(l):
            l = _EX_LABEL.sub('', l).rstrip()
            if not l.strip():
                continue
        out.append(l)
    return out


def expand_exercise_tabs(text, primary, frameworks=None):
    """Rewrite an Exercises list with :begin_tab: problems as one list per framework.

    convert_prose_tabs turns every :begin_tab: group into a column-0
    panel-tabset div, which ends the Markdown list: a tabbed problem became a
    tab pane with its own <ol>, the next problems a separate <ol start=N>, with
    a gap and a jump in indentation between them. Here the whole section body
    (up to the Discussions links) becomes one consecutive :begin_tab: block per
    framework, holding the complete list with that framework's variant of each
    tabbed problem (or without the problem if the framework has none), so
    convert_prose_tabs emits a single tabset whose panes each hold one list.

    Every framework of the page (`frameworks`, from page_frameworks; default
    all four) that has any content gets a pane, not only those named in the
    section's tab blocks: _d2l-tabs.html hides a tabset that lacks the
    reader's framework, so a missing pane would hide the untabbed problems too.
    A framework the page does not carry gets no pane, as its code gets no tab:
    a PyTorch+JAX page shows no TensorFlow or MXNet exercise list.

    Numbering: each item keeps the number tools/exercise_refs.py gives it, so
    :exref: references match. Pandoc numbers a list from its first marker; where
    a framework lacks a problem in mid-list, the list is broken with an HTML
    comment so the next item still shows its own number.

    Untabbed problems are repeated in every pane, so in all panes but the
    primary one their :label:/:eqlabel: are dropped and display equations are
    left unnumbered (between NO_AUTO_EQ_* markers): a hidden pane must not
    shift the equation numbers that the primary pane shows. Sections with code
    fences are left alone, since cells must not be duplicated.
    """
    lines = text.split('\n')
    r = _exercise_body(lines)
    if r is None:
        return text
    first, end = r
    body = lines[first:end]
    if not any(_EX_TAB_BEGIN.match(l) for l in body):
        return text
    if any(l.lstrip().startswith('```') for l in body):
        return text

    # Split the body into untabbed runs and tab groups. As in
    # convert_prose_tabs, blocks separated only by blank lines form one group,
    # and a framework that repeats starts a new group.
    segs = []  # ('shared', lines) or ('tabs', {fw: lines})
    pending = []
    i = 0
    while i < len(body):
        m = _EX_TAB_BEGIN.match(body[i])
        if not m:
            pending.append(body[i])
            i += 1
            continue
        j = next((k for k in range(i + 1, len(body))
                  if body[k].lstrip().startswith(':end_tab:')), None)
        if j is None:
            return text  # unbalanced; lint_source.py reports it
        fws = [f.strip() for f in m.group(1).split(',')]
        content = body[i + 1:j]
        group = segs[-1][1] if segs and segs[-1][0] == 'tabs' else None
        if (group is not None and not any(l.strip() for l in pending)
                and not set(fws) & set(group)):
            for fw in fws:
                group.setdefault(fw, content)
        else:
            if pending:
                segs.append(('shared', pending))
            segs.append(('tabs', {fw: content for fw in fws}))
        pending = []
        i = j + 1
    if pending:
        segs.append(('shared', pending))

    def strip_blank(seg):
        a, b = 0, len(seg)
        while a < b and not seg[a].strip():
            a += 1
        while b > a and not seg[b - 1].strip():
            b -= 1
        return seg[a:b]

    fws = [f for f in FRAMEWORKS if frameworks is None or f in frameworks]
    if not fws:
        return text
    if primary not in fws:
        primary = fws[0]
    out = []
    for fw in [primary] + [f for f in fws if f != primary]:
        pieces = []
        for kind, val in segs:
            seg = val if kind == 'shared' else val.get(fw)
            seg = strip_blank(seg or [])
            if not seg:
                continue
            if kind == 'shared' and fw != primary:
                seg = _drop_labels(seg)
            pieces.append(_number_exercise_items(seg))
        if not pieces:
            continue
        # A piece that continues the list follows it without a blank line,
        # so the joint alone does not make a tight list loose.
        pane, prev = [], None
        for k, piece in enumerate(pieces):
            if k and not (prev is not None and piece[0][1] is not None):
                pane.append('')
            for l, n in piece:
                if n is not None:
                    if prev is not None and n != prev + 1:
                        while pane and not pane[-1].strip():
                            pane.pop()
                        pane += ['', '<!-- -->', '']
                    prev = n
                elif (l.strip() and not l[0].isspace()
                      and not l.startswith('*Adapted from')):
                    prev = None
                pane.append(l)
        if fw != primary:
            pane = [NO_AUTO_EQ_BEGIN, ''] + pane + ['', NO_AUTO_EQ_END]
        out += [f':begin_tab:`{fw}`'] + pane + [':end_tab:', '']
    # Keep the Discussions tabs that follow out of this tab group.
    out += ['<!-- end of exercise tabs -->', '']
    return '\n'.join(lines[:first] + [''] + out + lines[end:])


def convert_prose_tabs(text, primary, solo=None):
    """Convert :begin_tab:/:end_tab: sections to Quarto panel-tabsets.

    On a single-framework page (solo, see SINGLE_FRAMEWORK_PARTS) a group
    becomes its solo pane's text with no tabset around it; panes for other
    frameworks are not rendered (a warning names them).

    IMPORTANT: Must be called on raw text BEFORE block parsing, because
    tab blocks can span code fences (e.g. installation instructions with
    embedded bash blocks). The regex uses DOTALL to match across code fences.
    """
    tab_pattern = re.compile(
        r':begin_tab:`([^`]+)`\s*\n(.*?)\n?:end_tab:',
        re.DOTALL)

    matches = list(tab_pattern.finditer(text))
    if not matches:
        return text

    # Group consecutive tab blocks (separated by only whitespace)
    groups = []
    current_group = [matches[0]]

    for i in range(1, len(matches)):
        between = text[matches[i-1].end():matches[i].start()]
        # A framework that repeats starts a new group: otherwise the later
        # block would be dropped, since each group keeps one block per framework.
        if between.strip() == '' and not _tab_fws(matches[i]) & set().union(
                *(_tab_fws(m) for m in current_group)):
            current_group.append(matches[i])
        else:
            groups.append(current_group)
            current_group = [matches[i]]
    groups.append(current_group)

    # Rebuild text with panel-tabsets
    parts = []
    last_end = 0

    for group in groups:
        group_start = group[0].start()
        parts.append(text[last_end:group_start])

        # Collect tabs in this group.
        # Keys can be multi-framework: "mxnet, pytorch" → applies to both.
        tab_contents = {}
        for match in group:
            fw_key = match.group(1)
            content = match.group(2).strip()
            fws = [f.strip() for f in fw_key.split(',')]
            for fw in fws:
                if fw not in tab_contents:
                    tab_contents[fw] = content

        if solo:
            others = set(tab_contents) - {solo}
            if others:
                _warn_dropped('tab note', others, solo)
            if solo in tab_contents:
                parts.append(f'\n{tab_contents[solo]}\n')
            last_end = group[-1].end()
            continue

        # Emit panel-tabset with primary framework first
        parts.append('::: {.panel-tabset group="framework"}\n')
        order = [primary] + [f for f in FRAMEWORKS if f != primary]
        for fw in order:
            if fw in tab_contents:
                display = FRAMEWORK_DISPLAY.get(fw, fw)
                parts.append(f'\n## {display}\n\n{tab_contents[fw]}\n')
        parts.append('\n:::\n')

        last_end = group[-1].end()

    parts.append(text[last_end:])
    return ''.join(parts)

# ──────────────────────────────────────────────────────────
# Table caption post-processing
# ──────────────────────────────────────────────────────────

def postprocess_table_captions(text):
    """Move table captions from before the table to after (Quarto style).

    Converts:
        <!-- tbl-caption:Caption {#tbl-foo} -->
        <blank lines>
        |...|...|
        |---|---|
        |...|...|

    To:
        |...|...|
        |---|---|
        |...|...|

        : Caption {#tbl-foo}
    """
    pattern = re.compile(
        r'<!-- tbl-caption:(.*?) -->\s*\n'
        r'((?:\s*\n)*)'          # optional blank lines
        r'((?:\|[^\n]+\n)+)',    # the table rows
        re.MULTILINE)

    def replace(m):
        caption_attr = m.group(1).strip()
        table = m.group(3).rstrip('\n')
        return f'{table}\n\n: {caption_attr}\n'

    text = pattern.sub(replace, text)

    # Fix bare {#tbl-*} on its own line (from standalone :label: conversion).
    # Convert to Quarto table caption format: `: Caption {#tbl-*}`
    # Use the PRECEDING :Caption line (d2l puts caption before the table).
    # Search backwards for d2l-style `:Caption.` line before each table.
    lines = text.split('\n')
    # First pass: find all bare {#tbl-*} lines and the caption that precedes their table
    tbl_labels = {}  # line_index → label
    for i, l in enumerate(lines):
        m = re.match(r'^\{#(tbl-[a-zA-Z0-9-]+)\}$', l.strip())
        if m:
            tbl_labels[i] = m.group(1)

    # For each table label, find the d2l-style :Caption line before the table
    for label_line, label in sorted(tbl_labels.items(), reverse=True):
        # Search backwards for the start of the table (first | line)
        table_start = label_line
        for j in range(label_line - 1, -1, -1):
            if lines[j].startswith('|'):
                table_start = j
            elif lines[j].strip() == '':
                continue
            else:
                break
        # Search backwards from table_start for :Caption line
        caption = ''
        caption_line = None
        for j in range(table_start - 1, max(table_start - 5, -1), -1):
            if j < 0:
                break
            cl = lines[j].strip()
            if cl.startswith(':') and not cl.startswith(':label') and not cl.startswith(':::') and len(cl) > 2:
                caption = cl[1:].strip().rstrip('.')
                caption_line = j
                break
            elif cl == '':
                continue
            else:
                break

        if not caption:
            caption = label.replace('tbl-', '').replace('-', ' ').title()

        # Replace the {#tbl-*} line with `: Caption {#tbl-*}`
        lines[label_line] = f'\n: {caption} {{#{label}}}\n'
        # Remove the d2l :Caption line if we found one
        if caption_line is not None:
            lines[caption_line] = ''

    text = '\n'.join(lines)

    return text

# ──────────────────────────────────────────────────────────
# Output generation
# ──────────────────────────────────────────────────────────

def emit_qmd(blocks, primary='pytorch', solo=None):
    """Generate .qmd content from processed blocks.

    On a single-framework page (solo, see SINGLE_FRAMEWORK_PARTS) a code
    tabset becomes its solo cell, an ordinary executable `{python}` cell with
    its `#| label:` and no tabset around it; inject_outputs.py then places
    the cell's outputs as for an untagged cell. Code for other frameworks is
    not rendered (a warning names it).
    """
    parts = []

    for block in blocks:
        if isinstance(block, MarkdownBlock):
            text = '\n'.join(block.lines)
            # Prose tabs already converted in convert_file before parsing
            text = translate_directives(text)
            parts.append(text)

        elif isinstance(block, CodeBlock):
            code = '\n'.join(block.lines)
            id_prefix = f'#| label: {block.cell_id}\n' if block.cell_id else ''

            if not is_python_block(block.info) and block.tab is None:
                # Non-Python block (bash, etc.) - keep as-is, no label
                lang = block.info or ''
                parts.append(f'\n```{lang}\n{code}\n```\n')

            elif block.tab is None or block.tab == 'all':
                # Shared or un-tabbed Python → executable
                parts.append(f'\n```{{python}}\n{id_prefix}{code}\n```\n')

            else:
                # Framework-specific block not in a tabset (shouldn't happen
                # after group_code_tabs, but handle gracefully)
                if primary in (block.tab or ''):
                    parts.append(f'\n```{{python}}\n{id_prefix}{code}\n```\n')
                else:
                    # Display-only: no label (Quarto would render `#| label:`
                    # as a literal comment in non-executed code blocks).
                    parts.append(f'\n```python\n{code}\n```\n')

        elif isinstance(block, CodeTabSet) and solo:
            others = set(block.tabs) - {solo}
            if others:
                cid = next((i for i in block.ids.values() if i), '')
                _warn_dropped(f'code cell {cid}'.strip(), others, solo)
            if solo in block.tabs:
                code = '\n'.join(block.tabs[solo])
                cid = block.ids.get(solo)
                id_prefix = f'#| label: {cid}\n' if cid else ''
                parts.append(f'\n```{{python}}\n{id_prefix}{code}\n```\n')

        elif isinstance(block, CodeTabSet):
            parts.append('\n::: {.panel-tabset group="framework"}\n')
            order = [primary] + [f for f in FRAMEWORKS if f != primary]

            for fw in order:
                if fw in block.tabs:
                    display = FRAMEWORK_DISPLAY.get(fw, fw)
                    code = '\n'.join(block.tabs[fw])
                    cid = block.ids.get(fw)

                    if fw == primary:
                        # Primary framework is executable; Quarto uses
                        # `#| label:` as the cell tag.
                        id_prefix = f'#| label: {cid}\n' if cid else ''
                        parts.append(
                            f'\n## {display}\n\n'
                            f'```{{python}}\n{id_prefix}{code}\n```\n')
                    else:
                        # Non-primary tabs are display-only (Quarto doesn't
                        # execute them), so `#| label:` would render as a
                        # literal Python comment. Instead, emit a hidden HTML
                        # comment before the fence so inject_outputs.py can
                        # still pair this tab to its framework's notebook
                        # cell by ID and inject its outputs into the right
                        # tab.
                        id_marker = f'<!-- cell-id: {cid} -->\n' if cid else ''
                        parts.append(
                            f'\n## {display}\n\n'
                            f'{id_marker}'
                            f'```python\n{code}\n```\n')

            parts.append('\n:::\n')

        elif isinstance(block, TocBlock):
            # Handled by _quarto.yml - skip
            pass

    output = '\n'.join(parts)

    # Clean up excessive blank lines (more than 2 consecutive)
    output = re.sub(r'\n{4,}', '\n\n\n', output)

    # Post-process table captions
    output = postprocess_table_captions(output)

    return output

# ──────────────────────────────────────────────────────────
# File conversion
# ──────────────────────────────────────────────────────────

def convert_file(src_path, primary='pytorch', chapter_number=None,
                 pandoc_chapter=None):
    """Convert a single d2l .md file to Quarto .qmd string.

    Args:
        chapter_number: Logical number, e.g. [2,1] for section 2.1
        pandoc_chapter: Pandoc's auto-assigned chapter number (file position).
            Used to compute number-offset so figure/equation numbering matches
            the logical chapter.
    """
    text = Path(src_path).read_text(encoding='utf-8')

    # Step 0: Strip the trailing `<!-- slides -->` block (and slide divs
    # below it). The book renderer should not see slide-only content.
    text = strip_slide_divs(text)

    # Step 0b: Render exercise-problem labels and references (tools/exercise_refs.py)
    text = render_exercise_refs(text, src_path, mode='html')

    # Step 1: Convert prose tabs on raw text BEFORE block parsing. An
    # Exercises list with tabbed problems first becomes one complete list
    # per framework, so the list is not split at each tab group.
    global _current_src
    _current_src = src_path
    solo = single_framework(src_path)
    if solo:
        primary = solo
    text = expand_exercise_tabs(text, primary, page_frameworks(src_path))
    text = convert_prose_tabs(text, primary, solo)

    # Step 2: Parse into blocks (code vs markdown)
    blocks = parse_blocks(text)

    # Step 3: Group consecutive framework-specific code blocks into tabsets
    blocks = group_code_tabs(blocks, primary)

    # Step 3b: Hide the standard imports cell (taught once, in
    # chapter_installation; notebooks keep it — see tools/preamble.py).
    blocks = hide_canonical_preambles(blocks)

    # Step 4: Emit .qmd output (directive translation happens per markdown block)
    output = emit_qmd(blocks, primary, solo)

    # Step 5: Auto-number all display equations that don't have labels
    rel_path = str(src_path).split('/')[-1].replace('.md', '')
    output = number_all_equations(output, rel_path)

    # Step 5b: Mark a single-framework page for the Slides/notebook buttons.
    if solo:
        output = (output.rstrip('\n') + '\n\n'
                  + SINGLE_FRAMEWORK_MARKER.format(fw=solo) + '\n')

    # Step 6: Add YAML front matter
    # Frontmatter files: suppress Pandoc auto-numbering.
    # Numbered files: no front matter needed — Pandoc auto-numbers headings
    # and the post-render script (fix_crossref_numbers.py) corrects the numbers.
    if chapter_number is None:
        output = '---\nnumber-sections: false\n---\n' + output

    return output


def number_all_equations(text, file_slug):
    """Add {#eq-*} labels to all display equations that don't have one.

    Quarto only numbers equations with explicit labels. d2l.ai numbers all
    display equations. This function auto-assigns labels like
    {#eq-linear-regression-auto-1}, {#eq-linear-regression-auto-2}, etc.
    """
    # Drop the NO_AUTO_EQ_* marker lines; skip[i] says whether line i lies
    # between them (equations starting there are left unnumbered).
    lines, skip, inside = [], [], False
    for line in text.split('\n'):
        if line.strip() in (NO_AUTO_EQ_BEGIN, NO_AUTO_EQ_END):
            inside = line.strip() == NO_AUTO_EQ_BEGIN
            continue
        lines.append(line)
        skip.append(inside)
    result = []
    eq_counter = 0
    i = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        no_auto = skip[i]

        # Single-line display equation: $$...$$ (opens and closes on one line,
        # optionally followed by {#eq-*} or trailing text on the same line)
        if stripped.startswith('$$') and stripped.count('$$') >= 2 and len(stripped) > 4:
            if '{#eq-' in line or no_auto:
                result.append(line)
            else:
                eq_counter += 1
                label = f'{{#eq-{file_slug}-auto-{eq_counter}}}'
                result.append(f'{line} {label}')
            i += 1
            continue

        # Multi-line display equation: line starts with $$ (possibly with content after)
        # The closing is a line that ends with $$ (possibly with content before)
        if stripped.startswith('$$') and not stripped.endswith('$$'):
            eq_lines = [line]
            i += 1
            while i < len(lines):
                l = lines[i]
                eq_lines.append(l)
                # Closing: line ends with $$ (possibly preceded by content)
                if l.strip().endswith('$$'):
                    i += 1
                    break
                i += 1

            # Check if closing line or next line has a label
            has_label = any('{#eq-' in el for el in eq_lines)
            if not has_label and i < len(lines) and '{#eq-' in lines[i]:
                has_label = True

            if not has_label and not no_auto:
                eq_counter += 1
                label = f'{{#eq-{file_slug}-auto-{eq_counter}}}'
                # Append label AFTER the closing $$ line
                eq_lines[-1] = f'{eq_lines[-1]} {label}'

            result.extend(eq_lines)
            continue

        result.append(line)
        i += 1

    return '\n'.join(result)


def number_headings(text, chapter_number):
    """Add hierarchical section numbers to markdown headings.

    chapter_number = [2, 1] means top-level heading is "2.1",
    sub-headings are "2.1.1", "2.1.2", etc.

    Skips headings inside ::: panel-tabset blocks (those are tab labels,
    not section headings).
    """
    prefix = '.'.join(str(n) for n in chapter_number)
    sub_counters = {}
    lines = text.split('\n')
    result = []
    in_tabset = 0  # nesting depth of ::: blocks

    for line in lines:
        # Track ::: div nesting
        stripped = line.strip()
        if stripped.startswith('::: '):
            in_tabset += 1
            result.append(line)
            continue
        elif stripped == ':::':
            in_tabset = max(0, in_tabset - 1)
            result.append(line)
            continue

        # Only number headings outside panel-tabsets
        m = re.match(r'^(#{1,6})\s+(.+)$', line)
        if m and in_tabset == 0:
            hashes = m.group(1)
            title = m.group(2)
            level = len(hashes)

            # Pandoc-style unnumbered headings (e.g. "## Resources {.unnumbered}")
            # get no number and do not advance the section counters.
            if re.search(r'\{[^}]*\.unnumbered[^}]*\}\s*$|\{\s*-\s*\}\s*$', title):
                result.append(line)
                continue

            if level == 1:
                # Top-level heading: use chapter_number directly
                sub_counters = {}
                result.append(f'{hashes} {prefix} {title}')
            else:
                # Sub-heading: chapter_number.counter...
                sub_level = level - 1
                sub_counters[sub_level] = sub_counters.get(sub_level, 0) + 1
                for k in range(sub_level + 1, 7):
                    sub_counters.pop(k, None)

                parts = [prefix]
                for i in range(1, sub_level + 1):
                    parts.append(str(sub_counters.get(i, 0)))
                num_str = '.'.join(parts)
                result.append(f'{hashes} {num_str} {title}')
        else:
            result.append(line)

    return '\n'.join(result)


_INDEX_PROFILE_RE = re.compile(
    r'^[ \t]*<!--\s*@profile\s+([\w-]+)\s*-->[ \t]*\n'
    r'(.*?)'
    r'^[ \t]*<!--\s*@profile\s+end\s*-->[ \t]*\n', re.M | re.S)
_INDEX_CHAPTERS_RE = re.compile(r'@@chapters:([\w-]+)@@')


def part_chapter_numbers(numbering):
    """{part directory: [chapter numbers]} from a CHAPTER_NUMBERING map.

    A part page is an unnumbered `chapter_x/index.md`; the chapters that
    follow it in the map, up to the next unnumbered index page, belong to it.
    """
    parts, current = {}, None
    for rel, nums in numbering.items():
        d, name = rel.split('/', 1)
        if name == 'index.md' and not nums:
            current = d
            parts[d] = []
        elif current and nums and len(nums) == 1:
            parts[current].append(nums[0])
    return parts


def apply_index_profile(text, profile, numbering):
    """The landing page's profile-specific pieces (tools/book_profile.py).

    `<!-- @profile staging -->` ... `<!-- @profile end -->` (or `release`)
    keeps its lines only in that profile; `@@chapters:<part dir>@@` becomes
    the part's chapter range in the profile's numbering ("21&ndash;26",
    or "20" for a one-chapter part).
    """
    def keep(m):
        name = m.group(1)
        if name not in ('release', 'staging'):
            raise ValueError(f'index.md: unknown profile {name!r}')
        return m.group(2) if name == profile else ''
    text = _INDEX_PROFILE_RE.sub(keep, text)
    if '@profile' in text:
        raise ValueError('index.md: unbalanced <!-- @profile --> markers')
    parts = part_chapter_numbers(numbering)

    def chapters(m):
        nums = parts.get(m.group(1))
        if not nums:
            raise ValueError(f'index.md: no numbered chapters in part '
                             f'{m.group(1)!r}')
        lo, hi = min(nums), max(nums)
        return str(lo) if lo == hi else f'{lo}&ndash;{hi}'
    return _INDEX_CHAPTERS_RE.sub(chapters, text)


def convert_index(src_path):
    """Convert the main book index.md.

    The TOC ```toc``` blocks are dropped (handled by _quarto.yml).
    All other content (markdown, raw HTML, divs) passes through so the
    landing page can be richly designed in index.md.
    """
    text = Path(src_path).read_text(encoding='utf-8')

    # Strip ```toc ... ``` fenced blocks (TOC is driven by _quarto.yml).
    text = re.sub(r'(?ms)^```toc\s*\n.*?^```\s*\n?', '', text)
    text = apply_index_profile(text, PROFILE, CHAPTER_NUMBERING)

    # If the source already starts with YAML front matter, keep it as-is;
    # otherwise inject one with the title + suppressed numbering.
    if text.lstrip().startswith('---'):
        return text

    title = json.dumps(i18n.t('book.title'), ensure_ascii=False)
    front = (
        '---\n'
        f'title: {title}\n'
        f'pagetitle: {title}\n'
        'number-sections: false\n'
        'toc: false\n'
        'page-layout: full\n'
        '---\n\n'
    )
    return front + text.lstrip()

# ──────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────

# Chapter numbering: maps source file to [chapter, section, ...] or None
# None = unnumbered (frontmatter/references). [1] = chapter 1. [2,3] = section 2.3.
# Generated from d2l-en/index.md and each chapter's toc block.
#
# Two book profiles (tools/book_profile.py, docs/build-system.md §4.1a): this
# literal is the STAGING book (d2l.smola.org), with the new Language Models
# part as chapters 18-31. The RELEASE book (d2l.ai, the default) is derived
# from it below: the first-edition NLP chapters (LEGACY_LM_NUMBERING) take the
# Language Models slot and every later chapter moves up. Edit this literal for
# any chapter outside the Language Models slot; both profiles follow.
STAGING_NUMBERING = {
    'chapter_preface/index.md': None,
    'chapter_installation/index.md': None,
    'chapter_notation/index.md': None,
    'chapter_introduction/index.md': None,
    # Part overview pages (unnumbered part title pages, like the preface).
    # Each part index MUST sit immediately before its first member chapter:
    # gen_pdf.py pairs the PDF's \chapter tex against CHAPTER_NUMBERING key
    # order positionally, so this dict's key order must equal _quarto.yml's
    # part/chapter order (build-system.md §4.1).
    'chapter_basics/index.md': None,
    'chapter_preliminaries/index.md': [1],
    'chapter_preliminaries/ndarray.md': [1, 1],
    'chapter_preliminaries/pandas.md': [1, 2],
    'chapter_preliminaries/linear-algebra.md': [1, 3],
    'chapter_preliminaries/calculus.md': [1, 4],
    'chapter_preliminaries/autograd.md': [1, 5],
    'chapter_preliminaries/probability.md': [1, 6],
    'chapter_linear-regression/index.md': [2],
    'chapter_linear-regression/linear-regression.md': [2, 1],
    'chapter_linear-regression/synthetic-regression-data.md': [2, 2],
    'chapter_linear-regression/linear-regression-scratch.md': [2, 3],
    'chapter_linear-regression/oo-design.md': [2, 4],
    'chapter_linear-regression/linear-regression-concise.md': [2, 5],
    'chapter_linear-regression/generalization.md': [2, 6],
    'chapter_linear-regression/weight-decay.md': [2, 7],
    'chapter_linear-classification/index.md': [3],
    'chapter_linear-classification/softmax-regression.md': [3, 1],
    'chapter_linear-classification/image-classification-dataset.md': [3, 2],
    'chapter_linear-classification/softmax-regression-scratch.md': [3, 3],
    'chapter_linear-classification/classification.md': [3, 4],
    'chapter_linear-classification/generalization-classification.md': [3, 5],
    'chapter_linear-classification/environment-and-distribution-shift.md': [3, 6],
    'chapter_multilayer-perceptrons/index.md': [4],
    'chapter_multilayer-perceptrons/mlp.md': [4, 1],
    'chapter_multilayer-perceptrons/mlp-implementation.md': [4, 2],
    'chapter_multilayer-perceptrons/backprop.md': [4, 3],
    'chapter_multilayer-perceptrons/numerical-stability-and-init.md': [4, 4],
    'chapter_multilayer-perceptrons/generalization-deep.md': [4, 5],
    'chapter_multilayer-perceptrons/dropout.md': [4, 6],
    'chapter_multilayer-perceptrons/kaggle-house-price.md': [4, 7],
    'chapter_builders-guide/index.md': [5],
    'chapter_builders-guide/model-construction.md': [5, 1],
    'chapter_builders-guide/parameters-state-memory.md': [5, 2],
    'chapter_builders-guide/init.md': [5, 3],
    'chapter_builders-guide/custom-layers.md': [5, 4],
    'chapter_builders-guide/numerics.md': [5, 5],
    'chapter_builders-guide/saving-loading.md': [5, 6],
    'chapter_builders-guide/gpus-devices-memory.md': [5, 7],
    'chapter_builders-guide/reproducibility-inspection.md': [5, 8],
    'chapter_convolutional-neural-networks/index.md': [6],
    'chapter_convolutional-neural-networks/why-conv.md': [6, 1],
    'chapter_convolutional-neural-networks/conv-layer.md': [6, 2],
    'chapter_convolutional-neural-networks/padding-and-strides.md': [6, 3],
    'chapter_convolutional-neural-networks/channels.md': [6, 4],
    'chapter_convolutional-neural-networks/pooling.md': [6, 5],
    'chapter_convolutional-neural-networks/lenet.md': [6, 6],
    'chapter_convolutional-modern/index.md': [7],
    'chapter_convolutional-modern/alexnet.md': [7, 1],
    'chapter_convolutional-modern/blocks.md': [7, 2],
    'chapter_convolutional-modern/batch-norm.md': [7, 3],
    'chapter_convolutional-modern/resnet.md': [7, 4],
    'chapter_convolutional-modern/efficient-convnets.md': [7, 5],
    'chapter_convolutional-modern/training-recipes.md': [7, 6],
    'chapter_convolutional-modern/convnext.md': [7, 7],
    'chapter_convolutional-modern/cnn-design.md': [7, 8],
    'chapter_recurrent-neural-networks/index.md': [8],
    'chapter_recurrent-neural-networks/sequence.md': [8, 1],
    'chapter_recurrent-neural-networks/text-sequence.md': [8, 2],
    'chapter_recurrent-neural-networks/language-model.md': [8, 3],
    'chapter_recurrent-neural-networks/rnn.md': [8, 4],
    'chapter_recurrent-neural-networks/bptt.md': [8, 5],
    'chapter_recurrent-neural-networks/decoding.md': [8, 6],
    'chapter_advanced/index.md': None,
    'chapter_optimization/index.md': [9],
    'chapter_optimization/gd.md': [9, 1],
    'chapter_optimization/sgd.md': [9, 2],
    'chapter_optimization/test-models.md': [9, 3],
    'chapter_optimization/momentum.md': [9, 4],
    'chapter_optimization/adam.md': [9, 5],
    'chapter_optimization/muon.md': [9, 6],
    'chapter_optimization/lr-scheduler.md': [9, 7],
    'chapter_optimization/batch-size.md': [9, 8],
    'chapter_optimization/scaling.md': [9, 9],
    'chapter_optimization/practice.md': [9, 10],
    'chapter_optimization/further-reading.md': [9, 11],
    'chapter_attention/index.md': [10],
    'chapter_attention/queries-keys-values.md': [10, 1],
    'chapter_attention/attention-scoring.md': [10, 2],
    'chapter_attention/multihead-attention.md': [10, 3],
    'chapter_attention/positional-information.md': [10, 4],
    'chapter_attention/attention-at-scale.md': [10, 5],
    'chapter_attention/windowed-linear-attention.md': [10, 6],
    'chapter_attention/what-attention-computes.md': [10, 7],
    'chapter_attention/further-reading.md': [10, 8],
    'chapter_transformers/index.md': [11],
    'chapter_transformers/transformer-block.md': [11, 1],
    'chapter_transformers/gpt.md': [11, 2],
    'chapter_transformers/kv-cache.md': [11, 3],
    'chapter_transformers/encoders-decoders.md': [11, 4],
    'chapter_transformers/vision-transformer.md': [11, 5],
    'chapter_transformers/scaling-laws.md': [11, 6],
    'chapter_transformers/moe.md': [11, 7],
    'chapter_transformers/further-reading.md': [11, 8],
    'chapter_recurrent-modern/index.md': [12],
    'chapter_recurrent-modern/lstm.md': [12, 1],
    'chapter_recurrent-modern/seq2seq.md': [12, 2],
    'chapter_recurrent-modern/linear-recurrence.md': [12, 3],
    'chapter_recurrent-modern/ssm.md': [12, 4],
    'chapter_recurrent-modern/mamba.md': [12, 5],
    'chapter_recurrent-modern/matrix-state.md': [12, 6],
    'chapter_recurrent-modern/deltanet.md': [12, 7],
    'chapter_recurrent-modern/hybrids.md': [12, 8],
    'chapter_recurrent-modern/further-reading.md': [12, 9],
    'chapter_computational-performance/index.md': [13],
    'chapter_computational-performance/performance-model.md': [13, 1],
    'chapter_computational-performance/hardware.md': [13, 2],
    'chapter_computational-performance/compilation.md': [13, 3],
    'chapter_computational-performance/memory-precision.md': [13, 4],
    'chapter_computational-performance/multiple-gpus.md': [13, 5],
    'chapter_computational-performance/multi-gpu-practice.md': [13, 6],
    'chapter_computational-performance/sharding.md': [13, 7],
    'chapter_computational-performance/fast-transformer.md': [13, 8],
    'chapter_computational-performance/further-reading.md': [13, 9],
    'chapter_reinforcement-learning/index.md': [14],
    'chapter_reinforcement-learning/mdp.md': [14, 1],
    'chapter_reinforcement-learning/value-iter.md': [14, 2],
    'chapter_reinforcement-learning/qlearning.md': [14, 3],
    'chapter_reinforcement-learning/exploration.md': [14, 4],
    'chapter_reinforcement-learning/imitation.md': [14, 5],
    'chapter_reinforcement-learning/optimal-control.md': [14, 6],
    'chapter_reinforcement-learning/policy-gradient.md': [14, 7],
    'chapter_reinforcement-learning/baselines.md': [14, 8],
    'chapter_reinforcement-learning/deep-rl.md': [14, 9],
    'chapter_deep-reinforcement-learning/index.md': [15],
    'chapter_deep-reinforcement-learning/actor-critic.md': [15, 1],
    'chapter_deep-reinforcement-learning/ppo.md': [15, 2],
    'chapter_deep-reinforcement-learning/regularized.md': [15, 3],
    'chapter_deep-reinforcement-learning/dqn.md': [15, 4],
    'chapter_deep-reinforcement-learning/sac.md': [15, 5],
    'chapter_deep-reinforcement-learning/model-based.md': [15, 6],
    'chapter_deep-reinforcement-learning/offline-rl.md': [15, 7],
    'chapter_deep-reinforcement-learning/rl-sequences.md': [15, 8],
    'chapter_deep-reinforcement-learning/further-reading.md': [15, 9],
    'chapter_generative-adversarial-networks/index.md': [16],
    'chapter_generative-adversarial-networks/gan.md': [16, 1],
    'chapter_generative-adversarial-networks/objectives.md': [16, 2],
    'chapter_generative-adversarial-networks/relativistic.md': [16, 3],
    'chapter_generative-adversarial-networks/convergence.md': [16, 4],
    'chapter_generative-adversarial-networks/dcgan.md': [16, 5],
    'chapter_generative-adversarial-networks/conditional.md': [16, 6],
    'chapter_generative-adversarial-networks/adversarial-losses.md': [16, 7],
    'chapter_generative-adversarial-networks/further-reading.md': [16, 8],
    'chapter_diffusion-models/index.md': [17],
    'chapter_diffusion-models/denoising.md': [17, 1],
    'chapter_diffusion-models/gaussian-paths.md': [17, 2],
    'chapter_diffusion-models/integration.md': [17, 3],
    'chapter_diffusion-models/image-diffusion.md': [17, 4],
    'chapter_diffusion-models/samplers.md': [17, 5],
    'chapter_diffusion-models/design-space.md': [17, 6],
    'chapter_diffusion-models/latent-diffusion.md': [17, 7],
    'chapter_diffusion-models/few-step.md': [17, 8],
    'chapter_diffusion-models/discrete-diffusion.md': [17, 9],
    'chapter_diffusion-models/further-reading.md': [17, 10],
    'chapter_language-models/index.md': None,
    'chapter_lm-pretrained/index.md': [18],
    'chapter_lm-pretrained/hf-models.md': [18, 1],
    'chapter_lm-pretrained/d2l-checkpoint.md': [18, 2],
    'chapter_lm-pretrained/prompting.md': [18, 3],
    'chapter_lm-pretrained/scoring.md': [18, 4],
    'chapter_lm-pretrained/eval-suites.md': [18, 5],
    'chapter_lm-pretrained/interpretability.md': [18, 6],
    'chapter_lm-pretrained/api.md': [18, 7],
    'chapter_lm-encoders/index.md': [19],
    'chapter_lm-encoders/word-embeddings.md': [19, 1],
    'chapter_lm-encoders/bert.md': [19, 2],
    'chapter_lm-encoders/text-embeddings.md': [19, 3],
    'chapter_lm-encoders/retrieval.md': [19, 4],
    'chapter_lm-encoders/rag.md': [19, 5],
    'chapter_lm-encoders/rag-failures.md': [19, 6],
    'chapter_lm-encoders/further-reading.md': [19, 7],
    'chapter_lm-data/index.md': [20],
    'chapter_lm-data/crawl.md': [20, 1],
    'chapter_lm-data/quality-filtering.md': [20, 2],
    'chapter_lm-data/dedup.md': [20, 3],
    'chapter_lm-data/data-mixtures.md': [20, 4],
    'chapter_lm-data/synthetic-data.md': [20, 5],
    'chapter_lm-data/tokenizers.md': [20, 6],
    'chapter_lm-pretraining/index.md': [21],
    'chapter_lm-pretraining/data-path.md': [21, 1],
    'chapter_lm-pretraining/reference-model.md': [21, 2],
    'chapter_lm-pretraining/low-precision.md': [21, 3],
    'chapter_lm-pretraining/continued-pretraining.md': [21, 4],
    'chapter_lm-pretraining/long-context.md': [21, 5],
    'chapter_lm-pretraining/budgets.md': [21, 6],
    'chapter_lm-hardware/index.md': [22],
    'chapter_lm-hardware/accelerator-design.md': [22, 1],
    'chapter_lm-hardware/kernels.md': [22, 2],
    'chapter_lm-hardware/workload-hardware.md': [22, 3],
    'chapter_lm-hardware/memory-tiers.md': [22, 4],
    'chapter_lm-hardware/server-paths.md': [22, 5],
    'chapter_lm-hardware/networks.md': [22, 6],
    'chapter_lm-hardware/collectives.md': [22, 7],
    'chapter_lm-hardware/energy-cost.md': [22, 8],
    'chapter_lm-parallelism/index.md': [23],
    'chapter_lm-parallelism/multinode-jobs.md': [23, 1],
    'chapter_lm-parallelism/fsdp.md': [23, 2],
    'chapter_lm-parallelism/tensor-parallel.md': [23, 3],
    'chapter_lm-parallelism/pipeline-parallel.md': [23, 4],
    'chapter_lm-parallelism/context-parallel.md': [23, 5],
    'chapter_lm-parallelism/expert-parallel.md': [23, 6],
    'chapter_lm-parallelism/composing-parallelism.md': [23, 7],
    'chapter_lm-parallelism/distributed-profiling.md': [23, 8],
    'chapter_lm-parallelism/checkpoints.md': [23, 9],
    'chapter_lm-parallelism/long-runs.md': [23, 10],
    'chapter_lm-finetuning/index.md': [24],
    'chapter_lm-finetuning/full-finetuning.md': [24, 1],
    'chapter_lm-finetuning/sft.md': [24, 2],
    'chapter_lm-finetuning/instruction-data.md': [24, 3],
    'chapter_lm-finetuning/lora.md': [24, 4],
    'chapter_lm-finetuning/qlora.md': [24, 5],
    'chapter_lm-finetuning/ft-multi-gpu.md': [24, 6],
    'chapter_lm-finetuning/merging.md': [24, 7],
    'chapter_lm-rl/index.md': [25],
    'chapter_lm-rl/reward-models.md': [25, 1],
    'chapter_lm-rl/rlhf-ppo.md': [25, 2],
    'chapter_lm-rl/dpo.md': [25, 3],
    'chapter_lm-rl/rlvr.md': [25, 4],
    'chapter_lm-rl/rl-systems.md': [25, 5],
    'chapter_lm-rl/overoptimization.md': [25, 6],
    'chapter_lm-rl/safety.md': [25, 7],
    'chapter_lm-rl/further-reading.md': [25, 8],
    'chapter_lm-reasoning/index.md': [26],
    'chapter_lm-reasoning/distillation.md': [26, 1],
    'chapter_lm-reasoning/onpolicy-distillation.md': [26, 2],
    'chapter_lm-reasoning/reasoning-training.md': [26, 3],
    'chapter_lm-reasoning/verifiers.md': [26, 4],
    'chapter_lm-reasoning/parallel-tts.md': [26, 5],
    'chapter_lm-reasoning/sequential-tts.md': [26, 6],
    'chapter_lm-agents/index.md': [27],
    'chapter_lm-agents/tool-calling.md': [27, 1],
    'chapter_lm-agents/structured-outputs.md': [27, 2],
    'chapter_lm-agents/agent-loops.md': [27, 3],
    'chapter_lm-agents/agentic-rl.md': [27, 4],
    'chapter_lm-agents/agent-eval.md': [27, 5],
    'chapter_lm-compression/index.md': [28],
    'chapter_lm-compression/quant-inference.md': [28, 1],
    'chapter_lm-compression/outliers.md': [28, 2],
    'chapter_lm-compression/gptq.md': [28, 3],
    'chapter_lm-compression/rotations.md': [28, 4],
    'chapter_lm-compression/qat.md': [28, 5],
    'chapter_lm-compression/pruning.md': [28, 6],
    'chapter_lm-compression/further-reading.md': [28, 7],
    'chapter_lm-inference/index.md': [29],
    'chapter_lm-inference/fast-decoder.md': [29, 1],
    'chapter_lm-inference/decode-kernels.md': [29, 2],
    'chapter_lm-inference/deterministic-inference.md': [29, 3],
    'chapter_lm-inference/speculative.md': [29, 4],
    'chapter_lm-inference/drafters.md': [29, 5],
    'chapter_lm-inference/kv-quantization.md': [29, 6],
    'chapter_lm-inference/kv-eviction.md': [29, 7],
    'chapter_lm-inference/on-device.md': [29, 8],
    'chapter_lm-serving/index.md': [30],
    'chapter_lm-serving/serving-workloads.md': [30, 1],
    'chapter_lm-serving/continuous-batching.md': [30, 2],
    'chapter_lm-serving/paged-kv.md': [30, 3],
    'chapter_lm-serving/prefix-caching.md': [30, 4],
    'chapter_lm-serving/overload-scheduling.md': [30, 5],
    'chapter_lm-serving/kv-stores.md': [30, 6],
    'chapter_lm-serving/distributed-serving.md': [30, 7],
    'chapter_lm-serving/disaggregation.md': [30, 8],
    'chapter_lm-serving/multi-model-serving.md': [30, 9],
    'chapter_lm-architectures/index.md': [31],
    'chapter_lm-architectures/reading-architectures.md': [31, 1],
    'chapter_lm-architectures/moe-design.md': [31, 2],
    'chapter_lm-architectures/mla.md': [31, 3],
    'chapter_lm-architectures/attention-refinements.md': [31, 4],
    'chapter_lm-architectures/sparse-attention.md': [31, 5],
    'chapter_lm-architectures/hybrids-at-scale.md': [31, 6],
    'chapter_lm-architectures/residual-stream.md': [31, 7],
    'chapter_lm-architectures/further-reading.md': [31, 8],
    'chapter_image-models/index.md': None,
    'chapter_computer-vision/index.md': [32],
    'chapter_computer-vision/image-augmentation.md': [32, 1],
    'chapter_computer-vision/fine-tuning.md': [32, 2],
    'chapter_computer-vision/bounding-box.md': [32, 3],
    'chapter_computer-vision/anchor.md': [32, 4],
    'chapter_computer-vision/multiscale-object-detection.md': [32, 5],
    'chapter_computer-vision/object-detection-dataset.md': [32, 6],
    'chapter_computer-vision/ssd.md': [32, 7],
    'chapter_computer-vision/rcnn.md': [32, 8],
    'chapter_computer-vision/semantic-segmentation-and-dataset.md': [32, 9],
    'chapter_computer-vision/transposed-conv.md': [32, 10],
    'chapter_computer-vision/fcn.md': [32, 11],
    'chapter_computer-vision/neural-style.md': [32, 12],
    'chapter_computer-vision/kaggle-cifar10.md': [32, 13],
    'chapter_computer-vision/kaggle-dog.md': [32, 14],
    'chapter_mathematics-for-deep-learning/index.md': None,
    'chapter_mdl-linear-algebra/index.md': [33],
    'chapter_mdl-linear-algebra/mdl-geometry-linear-algebraic-ops.md': [33, 1],
    'chapter_mdl-linear-algebra/mdl-linear-maps.md': [33, 2],
    'chapter_mdl-linear-algebra/mdl-eigendecomposition.md': [33, 3],
    'chapter_mdl-linear-algebra/mdl-spectra-in-practice.md': [33, 4],
    'chapter_mdl-linear-algebra/mdl-svd-low-rank.md': [33, 5],
    'chapter_mdl-linear-algebra/further-reading.md': [33, 6],
    'chapter_mdl-calculus/index.md': [34],
    'chapter_mdl-calculus/mdl-single-variable-calculus.md': [34, 1],
    'chapter_mdl-calculus/mdl-multivariable-calculus.md': [34, 2],
    'chapter_mdl-calculus/mdl-chain-rule-graphs.md': [34, 3],
    'chapter_mdl-calculus/mdl-matrix-calculus.md': [34, 4],
    'chapter_mdl-calculus/mdl-matrix-calculus-autodiff.md': [34, 5],
    'chapter_mdl-calculus/mdl-integral-calculus.md': [34, 6],
    'chapter_mdl-calculus/mdl-expectation-gradients.md': [34, 7],
    'chapter_mdl-calculus/further-reading.md': [34, 8],
    'chapter_mdl-optimization/index.md': [35],
    'chapter_mdl-optimization/mdl-gradient-based-optimization.md': [35, 1],
    'chapter_mdl-optimization/mdl-curvature-methods.md': [35, 2],
    'chapter_mdl-optimization/mdl-convexity.md': [35, 3],
    'chapter_mdl-optimization/mdl-stochastic-gradient-methods.md': [35, 4],
    'chapter_mdl-optimization/mdl-adaptive-stochastic-methods.md': [35, 5],
    'chapter_mdl-optimization/mdl-constrained-optimization-duality.md': [35, 6],
    'chapter_mdl-optimization/mdl-lagrangian-duality.md': [35, 7],
    'chapter_mdl-optimization/mdl-numerical-stability-conditioning.md': [35, 8],
    'chapter_mdl-optimization/further-reading.md': [35, 9],
    'chapter_mdl-probability-statistics/index.md': [36],
    'chapter_mdl-probability-statistics/mdl-random-variables.md': [36, 1],
    'chapter_mdl-probability-statistics/mdl-joint-distributions.md': [36, 2],
    'chapter_mdl-probability-statistics/mdl-distributions.md': [36, 3],
    'chapter_mdl-probability-statistics/mdl-exponential-family.md': [36, 4],
    'chapter_mdl-probability-statistics/mdl-statistics.md': [36, 5],
    'chapter_mdl-probability-statistics/mdl-maximum-likelihood.md': [36, 6],
    'chapter_mdl-probability-statistics/mdl-latent-em-elbo.md': [36, 7],
    'chapter_mdl-probability-statistics/mdl-bayesian-computation.md': [36, 8],
    'chapter_mdl-probability-statistics/mdl-concentration-generalization.md': [36, 9],
    'chapter_mdl-probability-statistics/mdl-generalization-bounds.md': [36, 10],
    'chapter_mdl-probability-statistics/mdl-naive-bayes.md': [36, 11],
    'chapter_mdl-probability-statistics/further-reading.md': [36, 12],
    'chapter_mdl-information-theory/index.md': [37],
    'chapter_mdl-information-theory/mdl-information-theory.md': [37, 1],
    'chapter_mdl-information-theory/mdl-coding-compression.md': [37, 2],
    'chapter_mdl-information-theory/mdl-divergences-distances.md': [37, 3],
    'chapter_mdl-information-theory/mdl-test-functions-transport.md': [37, 4],
    'chapter_mdl-information-theory/mdl-scores.md': [37, 5],
    'chapter_mdl-information-theory/mdl-mutual-information.md': [37, 6],
    'chapter_mdl-information-theory/mdl-mi-estimation.md': [37, 7],
    'chapter_mdl-information-theory/further-reading.md': [37, 8],
    'chapter_mdl-dynamics/index.md': [38],
    'chapter_mdl-dynamics/mdl-odes-solvers.md': [38, 1],
    'chapter_mdl-dynamics/mdl-numerical-solvers.md': [38, 2],
    'chapter_mdl-dynamics/mdl-neural-odes.md': [38, 3],
    'chapter_mdl-dynamics/mdl-sdes.md': [38, 4],
    'chapter_mdl-dynamics/mdl-fokker-planck-probability-flow.md': [38, 5],
    'chapter_mdl-dynamics/mdl-score-matching-diffusion-flow.md': [38, 6],
    'chapter_mdl-dynamics/mdl-flow-matching-transport.md': [38, 7],
    'chapter_mdl-dynamics/further-reading.md': [38, 8],
    'chapter_tools-for-deep-learning/index.md': None,
    'chapter_appendix-tools-for-deep-learning/index.md': [39],
    'chapter_appendix-tools-for-deep-learning/interactive-development.md': [39, 1],
    'chapter_appendix-tools-for-deep-learning/hosted-notebooks.md': [39, 2],
    'chapter_appendix-tools-for-deep-learning/cloud-instances.md': [39, 3],
    'chapter_appendix-tools-for-deep-learning/hardware.md': [39, 4],
    'chapter_appendix-tools-for-deep-learning/software-ecosystem.md': [39, 5],
    'chapter_appendix-tools-for-deep-learning/training-systems.md': [39, 6],
    'chapter_appendix-tools-for-deep-learning/model-serving.md': [39, 7],
    'chapter_appendix-tools-for-deep-learning/developers-guide.md': [39, 8],
    'chapter_appendix-tools-for-deep-learning/utils.md': [39, 9],
    'chapter_appendix-tools-for-deep-learning/d2l.md': [39, 10],
    'chapter_attic/index.md': None,
    'chapter_gaussian-processes/index.md': [40],
    'chapter_gaussian-processes/gp-intro.md': [40, 1],
    'chapter_gaussian-processes/gp-priors.md': [40, 2],
    'chapter_gaussian-processes/gp-inference.md': [40, 3],
    'chapter_hyperparameter-optimization/index.md': [41],
    'chapter_hyperparameter-optimization/hyperopt-intro.md': [41, 1],
    'chapter_hyperparameter-optimization/hyperopt-api.md': [41, 2],
    'chapter_hyperparameter-optimization/rs-async.md': [41, 3],
    'chapter_hyperparameter-optimization/sh-intro.md': [41, 4],
    'chapter_hyperparameter-optimization/sh-async.md': [41, 5],
    'chapter_recommender-systems/index.md': [42],
    'chapter_recommender-systems/recsys-intro.md': [42, 1],
    'chapter_recommender-systems/movielens.md': [42, 2],
    'chapter_recommender-systems/mf.md': [42, 3],
    'chapter_recommender-systems/autorec.md': [42, 4],
    'chapter_recommender-systems/ranking.md': [42, 5],
    'chapter_recommender-systems/neumf.md': [42, 6],
    'chapter_recommender-systems/seqrec.md': [42, 7],
    'chapter_recommender-systems/ctr.md': [42, 8],
    'chapter_recommender-systems/fm.md': [42, 9],
    'chapter_recommender-systems/deepfm.md': [42, 10],
    'chapter_references/zreferences.md': None,
}

# Release book: the first-edition chapters Natural Language Processing:
# Pretraining and Applications fill the Language Models slot (the part page
# chapter_language-models/index.md stays and says so) until the new part is
# ready. Their order is their index.md toc blocks'.
LEGACY_LM_NUMBERING = {
    'chapter_natural-language-processing-pretraining/index.md': [18],
    'chapter_natural-language-processing-pretraining/word2vec.md': [18, 1],
    'chapter_natural-language-processing-pretraining/approx-training.md': [18, 2],
    'chapter_natural-language-processing-pretraining/word-embedding-dataset.md': [18, 3],
    'chapter_natural-language-processing-pretraining/word2vec-pretraining.md': [18, 4],
    'chapter_natural-language-processing-pretraining/glove.md': [18, 5],
    'chapter_natural-language-processing-pretraining/subword-embedding.md': [18, 6],
    'chapter_natural-language-processing-pretraining/similarity-analogy.md': [18, 7],
    'chapter_natural-language-processing-pretraining/bert.md': [18, 8],
    'chapter_natural-language-processing-pretraining/bert-dataset.md': [18, 9],
    'chapter_natural-language-processing-pretraining/bert-pretraining.md': [18, 10],
    'chapter_natural-language-processing-applications/index.md': [19],
    'chapter_natural-language-processing-applications/sentiment-analysis-and-dataset.md': [19, 1],
    'chapter_natural-language-processing-applications/sentiment-analysis-rnn.md': [19, 2],
    'chapter_natural-language-processing-applications/sentiment-analysis-cnn.md': [19, 3],
    'chapter_natural-language-processing-applications/natural-language-inference-and-dataset.md': [19, 4],
    'chapter_natural-language-processing-applications/natural-language-inference-attention.md': [19, 5],
    'chapter_natural-language-processing-applications/finetuning-bert.md': [19, 6],
    'chapter_natural-language-processing-applications/natural-language-inference-bert.md': [19, 7],
}

LM_PART_PREFIX = 'chapter_lm-'


def _splice_lm_slot(staging, legacy, renumber):
    """`staging` with its chapter_lm-* entries replaced by `legacy`, in place.

    With `renumber`, chapters after the slot are shifted so that numbering
    stays consecutive (release); without it every value is kept (the union
    order used for the library and for corpus-wide tools).
    """
    lm_chapters = sorted({v[0] for k, v in staging.items()
                          if k.startswith(LM_PART_PREFIX) and v})
    legacy_chapters = sorted({v[0] for v in legacy.values() if v})
    assert lm_chapters and legacy_chapters[0] == lm_chapters[0], \
        'the legacy chapters must start where the Language Models part does'
    shift = len(legacy_chapters) - len(lm_chapters)
    out, placed = {}, False
    for rel, nums in staging.items():
        if rel.startswith(LM_PART_PREFIX):
            if not placed:
                out.update(legacy)
                placed = True
            if renumber:
                continue
        if renumber and nums and nums[0] > lm_chapters[-1]:
            nums = [nums[0] + shift, *nums[1:]]
        out[rel] = nums
    assert placed
    return out


RELEASE_NUMBERING = _splice_lm_slot(STAGING_NUMBERING, LEGACY_LM_NUMBERING,
                                    renumber=True)
CHAPTER_NUMBERING_BY_PROFILE = {
    'release': RELEASE_NUMBERING,
    'staging': STAGING_NUMBERING,
}

# Every rendered source of either profile, in one fixed order (the staging
# book with the legacy chapters just before the Language Models part). The
# d2l library is built in this order whatever the profile, so it carries both
# parts' #@save blocks and a symbol both define resolves to the Language
# Models copy (last writer wins, tools/build_lib.py). Corpus-wide tools
# (cell ids, lint, imports) walk it too.
ALL_CHAPTER_FILES = list(_splice_lm_slot(STAGING_NUMBERING,
                                         LEGACY_LM_NUMBERING, renumber=False))

try:
    import book_profile
except ImportError:  # imported as tools.d2l_preprocess
    from tools import book_profile
PROFILE = book_profile.current()
# The active profile's map. Its key order must equal the active _quarto.yml's
# chapter order (gen_pdf.py checks it).
CHAPTER_NUMBERING = CHAPTER_NUMBERING_BY_PROFILE[PROFILE]

CHAPTER_FILES = list(CHAPTER_NUMBERING.keys())

# These reference pages remain part of the HTML book, where their searchable
# API listings are useful, but are intentionally omitted from the PDFs.
PDF_EXCLUDED_FILES = frozenset({
    'chapter_appendix-tools-for-deep-learning/utils.md',
    'chapter_appendix-tools-for-deep-learning/d2l.md',
})
PDF_CHAPTER_FILES = [
    rel for rel in CHAPTER_FILES if rel not in PDF_EXCLUDED_FILES
]


def main():
    parser = argparse.ArgumentParser(
        description='Convert d2l-en markdown to Quarto .qmd format')
    parser.add_argument('source', type=Path,
                        help='Source d2l-en directory')
    parser.add_argument('output', type=Path,
                        help='Output directory for .qmd files')
    parser.add_argument('--primary', default='pytorch',
                        help='Primary framework (default: pytorch)')
    parser.add_argument('--files', nargs='*',
                        help='Specific files to convert (default: all chapters)')
    args = parser.parse_args()

    files = args.files or CHAPTER_FILES
    src = args.source
    dst = args.output

    def _write_if_changed(path, content):
        """Preserve mtime when content unchanged so downstream Make rules
        (HTML/PDF render) don't re-fire unnecessarily."""
        new_bytes = content.encode('utf-8')
        if path.exists() and path.read_bytes() == new_bytes:
            return False
        path.write_bytes(new_bytes)
        return True

    # Convert main index
    index_dst = dst / 'index.qmd'
    index_dst.parent.mkdir(parents=True, exist_ok=True)
    if _write_if_changed(index_dst, convert_index(src / 'index.md')):
        print(f'  index.md -> index.qmd')

    # Convert chapter files. Compute pandoc_chapter (file position in book,
    # 1-indexed) for number-offset calculation.
    n_changed = 0
    for pos, rel in enumerate(files, start=1):
        src_file = src / rel
        if not src_file.exists():
            print(f'  SKIP {rel} (not found)')
            continue

        dst_file = dst / rel.replace('.md', '.qmd')
        dst_file.parent.mkdir(parents=True, exist_ok=True)

        ch_num = CHAPTER_NUMBERING.get(rel)
        output = convert_file(src_file, args.primary,
                              chapter_number=ch_num, pandoc_chapter=pos)
        if _write_if_changed(dst_file, output):
            n_changed += 1

    print(f'\nConverted {len(files)} files to {dst} ({n_changed} updated)')


if __name__ == '__main__':
    main()
