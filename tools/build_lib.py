#!/usr/bin/env python3
"""Build the d2l Python package from d2l-en source files.

Extracts code blocks marked with #@save from each framework's notebook source,
merges @d2l.add_to_class methods into their target classes, adds docstring
references, and appends framework-specific aliases.

Usage:
    python tools/build_lib.py ../d2l-en d2l/ [--frameworks pytorch jax]
"""

import re
import ast
import sys
import hashlib
import argparse
import configparser
from pathlib import Path
from collections import OrderedDict

sys.path.insert(0, str(Path(__file__).parent))
from d2l_preprocess import (
    ALL_CHAPTER_FILES, FRAMEWORKS,
    parse_blocks, extract_tab, is_boilerplate, is_python_block,
    clean_save_markers, CodeBlock, MarkdownBlock, CodeTabSet, TocBlock,
)

# Build-only sources: unlisted files that carry #@save blocks for the
# library without being part of the rendered book (no CHAPTER_NUMBERING
# entry, no outputs). `make lib` scans them for #@save blocks, but they must
# never be generated or executed as notebooks (their cells reference nn/tf/…
# with no imports cell — see each file's header). gen_notebooks.py imports
# this list to keep them out of the notebook set.
LIB_ONLY_FILES = [
    'chapter_computational-performance/legacy-multigpu-lib.md',
    'chapter_optimization/legacy-timer-lib.md',
    'chapter_appendix-tools-for-deep-learning/hyperparameters-lib.md',
    # 18.5's suite registry, adapters and cache I/O, and 18.7's API client
    # scaffolding: library code the sections explain in a sentence but do
    # not show. Appended (not early): nothing uses them at import time.
    'chapter_lm-pretrained/eval-suites-lib.md',
    'chapter_lm-pretrained/api-lib.md',
    # 18.1's kernel routing (the Transformers workaround behind load_hf) and
    # its timing, profiling and capacity harness.
    'chapter_lm-pretrained/hf-models-lib.md',
    # 18.2's Hub download behind load_qwen3 and the argument plumbing of
    # generate (stopping defaults, prompt ids, random streams, unwrapping).
    'chapter_lm-pretrained/d2l-checkpoint-lib.md',
    # 18.3's label-token checks, the two read-out branches its models never
    # take (soft-capped heads, d2l GPTs) and the AG News title cleanup.
    'chapter_lm-pretrained/prompting-lib.md',
    # 18.4's tokenization behind score_choices and bits_per_byte, the
    # branches its models never take, the POSIX parts of run_python_tests
    # and the chapter's measured-result plumbing (download_keyed, D2L_RERUN).
    'chapter_lm-pretrained/scoring-lib.md',
    # 18.6's argument checks of intervene, the Hub document walk, the UD
    # reader, the cluster bootstrap, the regeneration bookkeeping and the
    # steering measurements.
    'chapter_lm-pretrained/interpretability-lib.md',
    # 19.4's corpus builder (cleaning, chunkers, BookCorpus) and embedding
    # cache, and 19.5's question-set reader: explained in a sentence each.
    'chapter_lm-encoders/retrieval-lib.md',
    'chapter_lm-encoders/rag-lib.md',
    # Two BPETokenizer methods of the retired seq2seq translator, kept so
    # the tokenizer's library block (and every notebook using it) is unchanged.
    'chapter_recurrent-modern/legacy-tokenizer-lib.md',
    # The frozen Transformer encoder (and its TensorFlow/MXNet attention
    # primitives) and a plotting helper that the first-edition NLP chapters
    # of the release book need from sections since rewritten or retired.
    'chapter_natural-language-processing-pretraining/legacy-transformer-lib.md',
    # The CUDA-graph replay behind the 25-Gaussians training step of the GAN
    # convergence section, explained there in one sentence.
    'chapter_generative-adversarial-networks/convergence-lib.md',
    # Chapter 20: 20.1's WARC reader and block-checked fetch internals, the
    # crawl pin and registered domains; 20.4's token pools and byte lengths;
    # 20.6's shard writer, special-string-safe encoding and URL rule.
    'chapter_lm-data/crawl-lib.md',
    'chapter_lm-data/mixtures-lib.md',
    'chapter_lm-data/tokenizers-lib.md',
    # Chapter 21: the chapter's registries and load-or-regenerate plumbing,
    # the packed-attention and stream internals (21.1), the run behind
    # pretrain, its jobs and checkpoint readers (21.2), and each later
    # section's registry entries and drivers (21.3-21.6); early-lib.md holds
    # the `dataclasses` import PretrainConfig needs at import time (early).
    'chapter_lm-pretraining/early-lib.md',
    'chapter_lm-pretraining/data-path-lib.md',
    'chapter_lm-pretraining/reference-model-lib.md',
    'chapter_lm-pretraining/low-precision-lib.md',
    'chapter_lm-pretraining/continued-pretraining-lib.md',
    'chapter_lm-pretraining/long-context-lib.md',
    'chapter_lm-pretraining/budgets-lib.md',
    # Chapter 22: the chapter's measurement plumbing (registries, _hw_result,
    # BenchLog internals, campaign readers, tool runner) and 22.1's spec
    # loader, microbenchmark kernels and displays (first: its empty
    # registries exist before the later files add entries to them).
    'chapter_lm-hardware/accelerator-design-lib.md',
    # 22.2's Triton binding (a stub when Triton is absent), the flash SDPA
    # wrapper, sweeps, timers and displays (early, see LIB_ONLY_EARLY_FILES).
    'chapter_lm-hardware/kernels-lib.md',
    # 22.3's workload configurations, grid and MoE regeneration, model fits,
    # InferenceX reader and displays.
    'chapter_lm-hardware/workload-hardware-lib.md',
    # 22.4's sweeps (host links, DRAM, fio, object store, CPU optimizer), the
    # offloaded run and displays.
    'chapter_lm-hardware/memory-tiers-lib.md',
    # 22.5's captures, GPU matrix, NCCL sweeps (nccl-tests or a
    # torch.distributed fallback), fits and the box's alpha-beta reader.
    'chapter_lm-hardware/server-paths-lib.md',
    # 22.6's loopback sweeps, quoted latencies and the layout plot.
    'chapter_lm-hardware/networks-lib.md',
    # 22.7's NCCL INFO digest, forced-pair sweeps, tuner check and
    # hierarchical benchmark.
    'chapter_lm-hardware/collectives-lib.md',
    # 22.8's power profiles, energy runs, price reader and cost displays.
    'chapter_lm-hardware/energy-cost-lib.md',
]

# A LIB_ONLY file whose symbols are referenced at *module-import time* by a
# later chapter (e.g. as a default argument `def f(..., split_f=d2l.split_batch)`
# in ch. 19's train_batch_ch13) must be emitted BEFORE that consumer, or the
# default evaluates against a not-yet-defined attribute ("partially initialized
# module"). Files listed here are prepended (emitted before the numbered
# chapters) instead of appended. Last-writer-wins de-duplication is unchanged —
# a rendered chapter that redefines the same symbol in the same framework still
# wins — so early emission cannot shadow a rendered definition; it only makes
# the symbol available in time. (Such a file's own blocks must be self-ordered:
# a symbol used as another block's import-time default must appear earlier in
# the file. legacy-multigpu-lib puts split_batch before evaluate_accuracy_gpus.)
LIB_ONLY_EARLY_FILES = {
    'chapter_computational-performance/legacy-multigpu-lib.md',
    # `d2l.HyperParameters`, the import-time base class of the classes in
    # sec_oo-design; the book shows only its method (utils.md).
    'chapter_appendix-tools-for-deep-learning/hyperparameters-lib.md',
    # `triton` and `tl` (or their stand-ins without Triton), evaluated by the
    # `@triton.jit` kernels and `tl.constexpr` annotations of sec_lm_kernels
    # when d2l.torch is imported.
    'chapter_lm-hardware/kernels-lib.md',
    # `import dataclasses` for 21.2's `@dataclasses.dataclass PretrainConfig`,
    # attached to a named block (`_jsonable`) so that it stays out of the
    # `_preamble` shard every notebook depends on.
    'chapter_lm-pretraining/early-lib.md',
}

# Source files whose saved blocks keep the "Defined in" label of the file
# they moved out of. The label is part of each symbol's library shard, which
# notebook freshness keys on: the test-model harness moved from adam.md
# (sec_adam) to test-models.md (sec_test_models), and keeping sec_adam keeps
# its many consumers outside the chapter fresh. Remove at the next full
# re-execution of the book.
DOCSTRING_LABEL_OVERRIDES = {
    'chapter_optimization/test-models.md': 'sec_adam',
    'chapter_optimization/gd.md': 'sec_gd',
}

# ──────────────────────────────────────────────────────────
# Block extraction
# ──────────────────────────────────────────────────────────

# A function definition line, coroutine functions included: every place that
# recognises `def` recognises `async def` too (18.7's `ChatAPI.achat` and
# `chat_batch`). DEF is the regex fragment; DEF_PREFIXES serves the
# `str.startswith` tests.
DEF = r'(?:async\s+)?def'
DEF_PREFIXES = ('def ', 'async def ')


def _is_def(line):
    """True if *line* starts (at column 0) with `def` or `async def`."""
    return line.startswith(DEF_PREFIXES)


def _collect_tab_body(lines, start, body_indent=None):
    """Collect indented body lines starting at *start*. Returns (body_lines, next_i)."""
    body_lines = []
    i = start
    while i < len(lines):
        l = lines[i]
        if l.strip() == '':
            body_lines.append(l)
            i += 1
            continue
        current_indent = len(l) - len(l.lstrip())
        if body_indent is None:
            body_indent = current_indent
        if current_indent >= body_indent:
            body_lines.append(l)
            i += 1
        else:
            break
    return body_lines, i, body_indent


def _resolve_nested_tabs(body_lines, framework):
    """Resolve nested tab.selected() inside a collected body, inlining or
    dropping in place (without changing indentation).  This ensures that
    when the caller de-indents the body, nested content lands at the
    correct depth relative to surrounding code (e.g. inside __init__)."""
    result = []
    i = 0
    while i < len(body_lines):
        line = body_lines[i]
        m = re.match(r'^(\s*)if (tab\.selected\(.+?)\):\s*(#.*)?$', line)
        if m:
            fws = re.findall(r"'(\w+)'", m.group(2))
            keep = framework in fws
            inner_body, i, _ = _collect_tab_body(body_lines, i + 1)
            if keep:
                result.extend(inner_body)
        else:
            result.append(line)
            i += 1
    return result


def flatten_tab_branches(code, framework):
    """Flatten tab.selected() branches, keeping only the target framework.

    Transforms:
        if tab.selected('pytorch'):
            x = torch.tensor(1)
        if tab.selected('tensorflow'):
            x = tf.constant(1)

    Into (for framework='pytorch'):
        x = torch.tensor(1)

    Handles nested tab.selected() inside an outer block correctly by
    resolving inner branches *before* de-indenting, so content like
    ``self.training = None`` stays inside the preceding method body.
    """
    lines = code.split('\n')
    result = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r'^(\s*)if (tab\.selected\(.+?)\):\s*(#.*)?$', line)
        if m:
            indent = m.group(1)
            fws = re.findall(r"'(\w+)'", m.group(2))
            keep = framework in fws

            body_lines, i, body_indent = _collect_tab_body(lines, i + 1)

            if keep and body_lines:
                # Resolve any nested tab branches in-place first
                body_lines = _resolve_nested_tabs(body_lines, framework)
                # De-indent: strip body_indent chars, prepend outer indent
                for bl in body_lines:
                    if bl.strip():
                        result.append(indent + bl[body_indent:])
                    else:
                        result.append(bl)
        else:
            result.append(line)
            i += 1

    out = '\n'.join(result)
    # Recurse only while a pass changes something: an unmatched
    # ``tab.selected(`` (e.g. inside a string) must not loop forever.
    if 'tab.selected(' in out and out != code:
        return flatten_tab_branches(out, framework)
    return out


def save_blocks(source):
    """Extract all code blocks following #@save markers.

    Returns a list of extracted code strings (one per #@save marker).
    """
    lines = source.split('\n')
    results = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.search(r'#\s*@save', line)
        if not m:
            i += 1
            continue

        block_lines = []
        # Keep code BEFORE the marker on the same line
        prefix = line[:m.start()].rstrip()
        if prefix:
            block_lines.append(prefix)

        # Collect the block that follows
        i += 1
        if not prefix:
            # Standalone #@save: peek at the first non-blank line
            first_real = ''
            for j in range(i, len(lines)):
                if lines[j].strip():
                    first_real = lines[j]
                    break
            if (_is_def(first_real) or
                    first_real.startswith('class ') or
                    first_real.startswith('@')):
                # def/class definition — use indentation-based collection
                while i < len(lines):
                    l = lines[i]
                    if (l.startswith(' ') or l.startswith('\t') or
                            l.strip() == '' or _is_def(l) or
                            l.startswith('class ') or l.startswith('@')):
                        block_lines.append(l)
                        i += 1
                    else:
                        break
            else:
                # Top-level statements (imports, assignments).
                # Collect until a blank line.
                while i < len(lines):
                    l = lines[i]
                    if l.strip() == '':
                        break
                    block_lines.append(l)
                    i += 1
        else:
            # Inline #@save (e.g. "def func():  #@save" or "@decorator  #@save")
            # Collect any extra decorators, then the def/class and its body.
            got_def = _is_def(prefix) or prefix.startswith('class ')
            while i < len(lines):
                l = lines[i]
                if l.startswith(' ') or l.startswith('\t') or l.strip() == '':
                    block_lines.append(l)
                    i += 1
                elif not got_def and (_is_def(l) or
                                      l.startswith('class ')):
                    block_lines.append(l)
                    got_def = True
                    i += 1
                elif not got_def and l.startswith('@'):
                    block_lines.append(l)
                    i += 1
                else:
                    break

        text = '\n'.join(block_lines).rstrip()
        if text:
            results.append(text)

    return results


def find_section_label(text_before_code):
    """Find the most recent :label:`sec_*` in preceding markdown text."""
    labels = re.findall(r':label:`(sec_[^`]+)`', text_before_code)
    if labels:
        return labels[-1]
    # Also check Quarto-style labels
    labels = re.findall(r'\{#(sec-[^}]+)\}', text_before_code)
    if labels:
        return labels[-1]
    return ''


def extract_save_blocks(src_path, framework):
    """Extract all #@save blocks from a source .md file for a given framework.

    Parses the raw .md file directly (does NOT use the preprocessor's
    parse_blocks, which strips #@save markers).

    Returns list of (code_block, section_label, source_file) tuples.
    """
    text = Path(src_path).read_text(encoding='utf-8')
    lines = text.split('\n')

    saved = []
    markdown_so_far = ''
    label_override = next((label for rel, label
                           in DOCSTRING_LABEL_OVERRIDES.items()
                           if Path(src_path).as_posix().endswith(rel)), None)
    i = 0

    while i < len(lines):
        line = lines[i]

        # Check for code fence start
        m = re.match(r'^```(.*)$', line)
        if m and not line.startswith('````'):
            info = m.group(1).strip()
            code_lines = []
            i += 1
            while i < len(lines) and not re.match(r'^```\s*$', lines[i]):
                code_lines.append(lines[i])
                i += 1
            i += 1  # skip closing ```

            if not is_python_block(info):
                continue
            if is_boilerplate(code_lines):
                continue

            # Extract tab marker
            tab, cleaned = extract_tab(code_lines)

            # Check if this block is for our framework
            if tab is not None and tab != 'all':
                tabs = [t.strip() for t in tab.split(',')]
                if framework not in tabs:
                    continue

            # Look for #@save in the code (using CLEANED lines, minus tab marker)
            code = '\n'.join(cleaned)
            if '#@save' not in code and '# @save' not in code:
                continue

            # Flatten tab.selected() branches for the target framework
            code = flatten_tab_branches(code, framework)

            for extracted in save_blocks(code):
                label = (label_override or
                         find_section_label(markdown_so_far))
                saved.append((extracted, label, str(src_path)))
        else:
            markdown_so_far += line + '\n'
            i += 1

    return saved


# ──────────────────────────────────────────────────────────
# Block refactoring
# ──────────────────────────────────────────────────────────

def add_docstring_labels(blocks):
    """Add 'Defined in :numref:`sec_*`' to function/class docstrings."""
    result = []
    for code, label, source in blocks:
        if not label:
            result.append((code, label, source))
            continue

        lines = code.split('\n')
        new_lines = []
        label_added = False

        for i, line in enumerate(lines):
            new_lines.append(line)
            # Look for docstring opening after def/class
            if not label_added and (_is_def(line.strip()) or
                                     line.strip().startswith('class ')):
                # Find the docstring
                for j in range(i + 1, min(i + 5, len(lines))):
                    if '"""' in lines[j]:
                        indent = len(lines[j]) - len(lines[j].lstrip())
                        spaces = ' ' * indent
                        # Single-line docstring: """text"""
                        if lines[j].count('"""') >= 2:
                            # Insert label before closing """
                            doc = lines[j].rstrip()
                            if doc.endswith('"""'):
                                doc = doc[:-3].rstrip()
                                lines[j] = (f'{doc}\n\n'
                                           f'{spaces}Defined in :numref:`{label}`"""')
                                label_added = True
                        else:
                            # Multi-line: insert the label before the closing
                            # """, keeping any text that shares its line
                            # (`    last line."""`) instead of overwriting it.
                            for k in range(j + 1, len(lines)):
                                q = lines[k].find('"""')
                                if q >= 0:
                                    text = lines[k][:q].rstrip()
                                    lines[k] = (
                                        (f'{text}\n' if text.strip() else '')
                                        + f'\n{spaces}Defined in '
                                        f':numref:`{label}`' + lines[k][q:])
                                    label_added = True
                                    break
                        break

        result.append(('\n'.join(lines) if label_added else code, label, source))
    return result


def _string_body_lines(code):
    """Indices of the lines of `code` that lie inside a multi-line string
    literal after its opening line (a driver script held in a triple-quoted
    string). Such lines define nothing in the library, so the name scanners
    skip them; without this, a column-0 `k = ...` inside a script string
    became a bogus shard that unrelated notebooks then depended on. Code
    that does not parse is scanned line by line as before."""
    try:  # magic lines become blank, so line numbers still align
        tree = ast.parse('\n'.join(
            '' if line.lstrip().startswith('%') else line
            for line in code.split('\n')))
    except SyntaxError:
        return set()
    inside = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Constant, ast.JoinedStr)) and (
                isinstance(node, ast.JoinedStr) or isinstance(node.value, str)):
            inside.update(range(node.lineno, node.end_lineno))
    return inside


def _code_lines(code):
    """The lines of `code`, with those inside string literals left out."""
    lines = code.split('\n')
    if '\'\'\'' not in code and '"""' not in code:
        return lines
    skip = _string_body_lines(code)
    return [line for i, line in enumerate(lines) if i not in skip]


def _block_defined_names(code):
    """Return the top-level names a block defines (class/def/assignment)."""
    names = set()
    for line in _code_lines(code):
        m = re.match(rf'(class|{DEF})\s+(\w+)', line.lstrip())
        if m:
            names.add(m.group(2))
            continue
        m = re.match(r'(\w+)\s*=', line)
        if m:
            names.add(m.group(1))
    return names


def _block_shard_names(code):
    """Return the module-level names a block defines, in source order.

    Only *unindented* `class`/`def`/assignment lines count: a helper `def`
    nested inside a function or method body is not a library symbol. (The
    `plot` block defines a nested `has_one_axis`; naming the shard after it
    hid `plot` from every notebook's dependency list.) Each returned name gets
    its own shard, so a block that defines two top-level symbols is tracked
    under both.
    """
    names = []
    for line in _code_lines(code):
        m = (re.match(rf'(?:class|{DEF})\s+(\w+)', line)
             or re.match(r'(\w+)\s*(?::[^=]*)?=(?!=)', line))
        if m and m.group(1) not in names:
            names.append(m.group(1))
    return names


def _block_d2l_references(code):
    """Return the set of d2l.X symbols this block references (bases + calls).

    Keeps the analysis shallow: matches class-base lists and decorator calls,
    which is where an unresolved reference at import time would blow up.
    """
    refs = set()
    for m in re.finditer(r'^class\s+\w+\(([^)]*)\):', code, re.MULTILINE):
        for b in m.group(1).split(','):
            b = b.strip()
            if b.startswith('d2l.'):
                refs.add(b[4:].split('(', 1)[0])
    for m in re.finditer(r'@d2l\.(\w+)', code):
        refs.add(m.group(1))
    return refs


def drop_unresolved_blocks(blocks, extra_names):
    """Drop #@save blocks whose bases/decorators reference d2l.X that nothing
    in this framework defines.

    A class like ``SuccessiveHalvingScheduler(d2l.HPOScheduler)`` lands in a
    framework's save-blocks even when its parent is gated to `%%tab pytorch`;
    left in, it raises at import time. Iterate until stable because dropping
    one block may orphan others (e.g. subclasses of the dropped class).
    """
    blocks = list(blocks)
    while True:
        defined = set(extra_names)
        for code, _, _ in blocks:
            defined |= _block_defined_names(code)
        drop = []
        for i, (code, _, source) in enumerate(blocks):
            refs = _block_d2l_references(code)
            missing = refs - defined
            if missing:
                drop.append((i, missing, source))
        if not drop:
            return blocks
        for i, missing, source in drop:
            top = re.search(rf'^(class|{DEF})\s+(\w+)', blocks[i][0],
                            re.MULTILINE)
            name = top.group(2) if top else '(anonymous)'
            print(f'    drop {name}: unresolved {sorted(missing)} '
                  f'(from {Path(source).name})')
        blocks = [b for i, b in enumerate(blocks) if i not in {d[0] for d in drop}]


def merge_add_to_class(blocks):
    """Merge @d2l.add_to_class(ClassName) methods into class bodies."""
    # First pass: find all class definitions and their indices
    class_indices = {}
    for i, (code, label, source) in enumerate(blocks):
        m = re.match(r'class\s+(\w+)', code)
        if m:
            class_indices[m.group(1)] = i

    # Second pass: find @d2l.add_to_class decorators and merge
    merged = list(blocks)
    to_remove = set()

    for i, (code, label, source) in enumerate(blocks):
        m = re.match(r'@d2l\.add_to_class\((?:d2l\.)?(\w+)\)', code)
        if m:
            class_name = m.group(1)
            if class_name in class_indices:
                # Extract the method (skip the decorator line)
                method_lines = code.split('\n')
                method_start = 1  # skip decorator line
                method_code = '\n'.join(method_lines[method_start:])
                # Indent the method with 4 spaces
                indented = '\n'.join(
                    ('    ' + l if l.strip() else l)
                    for l in method_code.split('\n'))

                # Append to the class block
                ci = class_indices[class_name]
                class_code, cl, cs = merged[ci]
                merged[ci] = (class_code + '\n\n' + indented, cl, cs)
                to_remove.add(i)

    return [b for i, b in enumerate(merged) if i not in to_remove]


def _dedup_class_methods(code):
    """Remove duplicate method defs within a class body, keeping the last."""
    lines = code.split('\n')
    method_spans = []
    i = 0
    while i < len(lines):
        m = re.match(rf'^(    ){DEF} (\w+)\(', lines[i])
        if m:
            name = m.group(2)
            start = i
            while start > 0 and re.match(r'^    @', lines[start - 1]):
                start -= 1
            i += 1
            while i < len(lines) and (lines[i].startswith('        ')
                                       or lines[i].strip() == ''):
                i += 1
            end = i
            while end > start and lines[end - 1].strip() == '':
                end -= 1
            method_spans.append((name, start, end))
        else:
            i += 1

    seen_last = {}
    for idx, (name, start, end) in enumerate(method_spans):
        seen_last[name] = idx

    drop_lines = set()
    for idx, (name, start, end) in enumerate(method_spans):
        if seen_last[name] != idx:
            for j in range(start, end):
                drop_lines.add(j)

    if not drop_lines:
        return code
    kept = [l for i, l in enumerate(lines) if i not in drop_lines]
    return re.sub(r'\n{3,}', '\n\n', '\n'.join(kept))


def deduplicate_blocks(blocks):
    """Remove earlier blocks when a later block redefines the same name.

    Also deduplicates methods within class bodies (e.g. placeholder stubs
    replaced by real implementations via add_to_class merging).
    """
    result = []
    for code, label, source in blocks:
        if re.match(r'class\s+\w+', code):
            code = _dedup_class_methods(code)
        result.append((code, label, source))

    name_to_last = {}
    for i, (code, _, _) in enumerate(result):
        names = set()
        for m in re.finditer(rf'^(?:{DEF}|class)\s+(\w+)', code, re.MULTILINE):
            names.add(m.group(1))
        if len(names) == 1:
            name = next(iter(names))
            name_to_last[name] = i

    drop = set()
    seen = {}
    for i, (code, _, _) in enumerate(result):
        names = set()
        for m in re.finditer(rf'^(?:{DEF}|class)\s+(\w+)', code, re.MULTILINE):
            names.add(m.group(1))
        if len(names) == 1:
            name = next(iter(names))
            if name in seen and name_to_last.get(name) == i:
                drop.add(seen[name])
            seen[name] = i

    return [b for i, b in enumerate(result) if i not in drop]


# ──────────────────────────────────────────────────────────
# Alias generation
# ──────────────────────────────────────────────────────────

def parse_alias_config(config_str, split_by_comma=True):
    """Parse alias config string into (from, to) pairs."""
    if not config_str:
        return []

    if split_by_comma:
        items = [s.strip() for s in config_str.replace('\n', ',').split(',')]
        items = [s for s in items if s]
    else:
        items = [s.strip() for s in config_str.strip().split('\n')]
        items = [s for s in items if s]

    pairs = []
    for item in items:
        if '->' in item:
            a, b = item.split('->', 1)
            pairs.append((a.strip(), b.strip()))
        else:
            pairs.append((item.strip(), item.strip()))
    return pairs


def generate_aliases(lib_config):
    """Generate alias code from a library config section."""
    lines = []
    lib_name = lib_config.get('lib_name', '')

    # Simple aliases: name = lib_name.name (or name = lib_name.target)
    if 'simple_alias' in lib_config:
        for src, dst in parse_alias_config(lib_config['simple_alias']):
            # Handle exp( pattern (trailing paren in config)
            src = src.rstrip('(')
            dst = dst.rstrip('(')
            lines.append(f'{src} = {lib_name}.{dst}')

    # Fluent aliases: name = lambda x, *a, **k: x.method(*a, **k)
    if 'fluent_alias' in lib_config:
        for src, dst in parse_alias_config(lib_config['fluent_alias']):
            chain = '.'.join(f'{part}(*args, **kwargs)'
                           if i == len(dst.split('.')) - 1
                           else part
                           for i, part in enumerate(dst.split('.')))
            lines.append(
                f'{src} = lambda x, *args, **kwargs: x.{chain}')

    # Custom alias code
    if 'alias' in lib_config:
        for line in lib_config['alias'].strip().split('\n'):
            line = line.strip()
            if line:
                lines.append(line)

    return '\n'.join(lines)


# ──────────────────────────────────────────────────────────
# Library file generation
# ──────────────────────────────────────────────────────────

HEADER = """\
#################   WARNING   ################
# The below part is generated automatically through:
#    python tools/build_lib.py
# Don't edit it directly

import sys
d2l = sys.modules[__name__]
"""


# ──────────────────────────────────────────────────────────
# Per-key registry shards
# ──────────────────────────────────────────────────────────

# Registries whose entries get one freshness shard per key. A notebook then
# depends only on the keys it names (as a string literal, in its own code or in
# a library shard it reaches; see scan_d2l_usage.py), so registering a new
# dataset stales nothing. Every other registry (`HF_REVISIONS[...] = ...`)
# keeps one shard per container.
# PRETRAIN_ARTIFACTS (chapter 21: load name -> DATA_HUB key) is keyed too, so
# a page literal reaches one entry and, through its key literal, one DATA_HUB
# shard.
# HW_ARTIFACTS, HW_CAMPAIGNS and HW_STATIC (chapter 22: box results, campaign
# logs and static tables, name -> DATA_HUB key) are keyed the same way.
KEYED_REGISTRIES = ('DATA_HUB', 'PRETRAIN_ARTIFACTS', 'HW_ARTIFACTS',
                    'HW_CAMPAIGNS', 'HW_STATIC')

_SAFE_KEY = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')


def registry_shard_name(container, key):
    """Shard name (file stem) of one registry entry: `DATA_HUB.<key>`.

    A key that is not a plain file name (`[A-Za-z0-9][A-Za-z0-9._-]*`) is
    sanitised and suffixed with a hash of the original, so the name stays
    unique and safe as a Make prerequisite. scan_d2l_usage.py maps a string
    literal to its shard with this same function.
    """
    if _SAFE_KEY.fullmatch(key):
        return f'{container}.{key}'
    safe = re.sub(r'[^A-Za-z0-9._-]', '_', key)
    digest = hashlib.sha1(key.encode('utf-8')).hexdigest()[:8]
    return f'{container}.{safe}-{digest}'


def registry_entries(code, containers=KEYED_REGISTRIES):
    """Split a block into its keyed registry entries and the rest.

    Returns `(entries, rest)`: `entries` lists `(shard_name, text)` for each
    module-level statement `[d2l.]C['key'] = ...` with C in *containers* and a
    string-literal key (text = the statement's full source lines); `rest` is
    True when the block has any other statement. A block that does not parse
    gives `([], True)` (no splitting).
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return [], True
    lines = code.split('\n')
    entries, rest = [], False
    for stmt in tree.body:
        target = (stmt.targets[0] if isinstance(stmt, ast.Assign)
                  and len(stmt.targets) == 1 else None)
        if (isinstance(target, ast.Subscript)
                and isinstance(target.slice, ast.Constant)
                and isinstance(target.slice.value, str)):
            box = target.value
            name = (box.id if isinstance(box, ast.Name) else
                    box.attr if isinstance(box, ast.Attribute)
                    and isinstance(box.value, ast.Name)
                    and box.value.id == 'd2l' else None)
            if name in containers:
                text = '\n'.join(lines[stmt.lineno - 1:stmt.end_lineno])
                entries.append(
                    (registry_shard_name(name, target.slice.value), text))
                continue
        rest = True
    return entries, rest


def reorder_blocks_by_dependency(blocks):
    """Defer a block until the classes it subclasses are defined.

    Blocks are collected in ALL_CHAPTER_FILES order, and book order can
    put a subclass's chapter before its base's (after the 2026-07 part
    restructure, AttentionDecoder in ch. 10 subclasses Decoder from ch. 13).
    The emitted module resolves `class X(d2l.Y)` at import time via the
    `d2l = sys.modules[__name__]` self-alias, so Y must be defined first.
    Only class-base references are treated as edges — names inside function
    bodies resolve lazily and would create spurious cycles. On a genuine
    cycle the remainder is emitted in original order.
    """
    defined_by = {}
    for i, (code, _, _) in enumerate(blocks):
        for name in _block_defined_names(code):
            defined_by.setdefault(name, i)
    base_re = re.compile(r'^\s*class\s+\w+\(([^)]*)\)', re.MULTILINE)
    deps = []
    for i, (code, _, _) in enumerate(blocks):
        need = set()
        for m in base_re.finditer(code):
            for base in m.group(1).split(','):
                base = base.strip()
                if base.startswith('d2l.'):
                    base = base[4:]
                j = defined_by.get(base)
                if j is not None and j != i:
                    need.add(j)
        deps.append(need)
    order, emitted = [], set()
    remaining = list(range(len(blocks)))
    while remaining:
        progressed = False
        for i in list(remaining):
            if deps[i] <= emitted:
                order.append(i)
                emitted.add(i)
                remaining.remove(i)
                progressed = True
        if not progressed:
            order.extend(remaining)
            break
    if order != list(range(len(blocks))):
        n = sum(1 for pos, i in enumerate(order) if i != pos)
        print(f'  Reordered {n} blocks for class-definition order')
    return [blocks[i] for i in order]


def build_library(src_dir, output_file, framework, lib_config, files,
                  extra_modules=None):
    """Build a framework-specific library file."""
    print(f'  Extracting #@save blocks for {framework}...')

    # Extract all save blocks from all source files
    all_blocks = []
    for rel in files:
        src_file = src_dir / rel
        if not src_file.exists():
            continue
        blocks = extract_save_blocks(src_file, framework)
        all_blocks.extend(blocks)

    print(f'  Found {len(all_blocks)} #@save blocks')

    # Refactor: add docstring labels, merge add_to_class methods, deduplicate
    all_blocks = add_docstring_labels(all_blocks)
    all_blocks = merge_add_to_class(all_blocks)
    all_blocks = deduplicate_blocks(all_blocks)

    # Compute names provided by the preamble + alias config so we can detect
    # blocks whose d2l.X references have no definition in this framework.
    preamble_for_scan = ''
    output_path = Path(output_file)
    if output_path.exists():
        existing = output_path.read_text()
        preamble_for_scan = (existing[:existing.index('#####')]
                             if '#####' in existing else existing)
    alias_code = generate_aliases(lib_config)
    extra_names = _block_defined_names(preamble_for_scan) | _block_defined_names(alias_code)

    before = len(all_blocks)
    all_blocks = drop_unresolved_blocks(all_blocks, extra_names)
    if len(all_blocks) != before:
        print(f'  Dropped {before - len(all_blocks)} orphan blocks')

    all_blocks = reorder_blocks_by_dependency(all_blocks)

    print(f'  After merging: {len(all_blocks)} blocks')

    # Read existing preamble (custom header before WARNING)
    preamble = ''
    output_path = Path(output_file)
    if output_path.exists():
        existing = output_path.read_text()
        if '#####' in existing:
            preamble = existing[:existing.index('#####')]
        elif existing.strip():
            preamble = existing

    # Build the new content in-memory, then write only if it differs from
    # what's already on disk. Preserving the mtime when content is unchanged
    # prevents downstream per-notebook .executed stamps from invalidating
    # every time `make lib` runs.
    parts = []
    if preamble:
        parts.append(preamble)
    parts.append(HEADER + '\n')
    for code, label, source in all_blocks:
        parts.append(code + '\n\n')
    aliases = generate_aliases(lib_config)
    if aliases:
        parts.append('\n' + aliases + '\n')
    new_content = ''.join(parts).encode('utf-8')

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and output_path.read_bytes() == new_content:
        print(f'  Unchanged: {output_file}')
    else:
        output_path.write_bytes(new_content)
        print(f'  Written to {output_file}')

    # Phase-2: also write per-symbol shards under d2l/_blocks/<fw>/<sym>.py.
    # These aren't imported at runtime — they're dependency anchors for the
    # Make build system so that a per-notebook `.executed` stamp can pin to
    # the exact symbols it consumes. Each shard is content-aware so an
    # unrelated edit elsewhere doesn't bump its mtime.
    fw_name = output_path.stem  # 'torch', 'tensorflow', 'jax', 'mxnet'
    # Map framework file stems back to the framework tag stored in MANIFEST.
    stem_to_fw = {'torch': 'pytorch', 'tensorflow': 'tensorflow',
                  'jax': 'jax', 'mxnet': 'mxnet'}
    fw_tag = stem_to_fw.get(fw_name, fw_name)
    shard_dir = output_path.parent / '_blocks' / fw_tag
    shard_dir.mkdir(parents=True, exist_ok=True)

    # Collect new symbols and their content. Every module-level name a block
    # defines gets a shard holding the whole block (see _block_shard_names).
    # If two blocks still claim one name (a symbol redefined inside a
    # multi-name block, which deduplicate_blocks leaves alone), the shard
    # holds both blocks, so an edit to either flags the name's users.
    shard_code = OrderedDict()
    # Hand-written module code that every notebook of this framework imports:
    # the preamble of d2l/<fw>.py and the #@save blocks that define no library
    # name (the preface imports, `import regex`, ...). It goes into one shard,
    # `_preamble`, that scan_d2l_usage.py adds to every notebook's list.
    shard_code['_preamble'] = [preamble] if preamble else []
    # Blocks that define no name (registry entries such as
    # `d2l.DATA_HUB['x'] = ...`, and imports) come from many chapters, so
    # their emission order follows the chapter order. The shards only feed the
    # freshness fingerprints (the library itself keeps emission order), so
    # these blocks are sorted within their shard: moving a chapter must not
    # change a shard's bytes and mark every notebook that uses it stale.
    unnamed = OrderedDict()
    for code, label, source in all_blocks:
        # `d2l = sys.modules[__name__]` (preface imports) is the module's
        # self-alias, not a symbol.
        names = [n for n in _block_shard_names(code) if n != 'd2l']
        # Each `DATA_HUB['key'] = ...` statement also gets its own shard,
        # `DATA_HUB.<key>` (KEYED_REGISTRIES), whether its block is a pure
        # registry block or a named one (`GPT2_URL = ...` plus three
        # entries). The notebook scan follows string-literal keys to it.
        entries, rest = registry_entries(code)
        for shard, text in entries:
            unnamed.setdefault(shard, []).append(text)
        if not names:
            if entries and not rest:
                continue
            # Other registry entries go to the shard of the container they
            # fill (`HF_REVISIONS[...]`); so does a keyed entry whose block
            # cannot be split (a computed key). Anything else (imports)
            # goes to the preamble shard.
            m = re.match(r'(?:d2l\.)?(\w+)\[', code.lstrip())
            unnamed.setdefault(m.group(1) if m else '_preamble', []).append(code)
            continue
        for name in names:
            shard_code.setdefault(name, []).append(code)
    for name, codes in unnamed.items():
        shard_code.setdefault(name, []).extend(sorted(codes))
    # config.ini aliases (`reshape = torch.reshape`, ...): one shard per name,
    # after any block of the same name (the alias is emitted last and wins).
    for line in aliases.split('\n'):
        m = re.match(r'(\w+)\s*=', line)
        if m:
            shard_code.setdefault(m.group(1), []).append(line)
    # Hand-written modules next to the libraries (d2l/nnx_resnet.py, imported
    # as `from d2l.nnx_resnet import ...`): a shard named after the module,
    # which the notebook scan matches through the text `d2l.nnx_resnet`.
    for mod in extra_modules or ():
        shard_code.setdefault(Path(mod).stem, []).append(
            Path(mod).read_text(encoding='utf-8').rstrip('\n'))
    if not shard_code['_preamble']:
        del shard_code['_preamble']
    seen_shards = set()
    n_shard_written = 0
    for name, codes in shard_code.items():
        if len(codes) > 1 and name not in ('_preamble',) + KEYED_REGISTRIES:
            print(f'  note: {len(codes)} blocks define {name}; '
                  f'shard {name}.py holds all of them')
        shard_path = shard_dir / f'{name}.py'
        seen_shards.add(shard_path.name)
        new = ('\n\n'.join(codes) + '\n').encode('utf-8')
        if shard_path.exists() and shard_path.read_bytes() == new:
            continue
        shard_path.write_bytes(new)
        n_shard_written += 1

    # Prune stale shards (symbols that no longer exist in this framework).
    for old in shard_dir.glob('*.py'):
        if old.name not in seen_shards:
            old.unlink()

    if n_shard_written:
        print(f'  Wrote {n_shard_written} shard(s) under {shard_dir}/')

    # Per-framework MANIFEST.mk lists every shard so Make knows the symbol
    # universe. Used by the per-notebook .d files generated downstream.
    shard_files = sorted(shard_dir.glob('*.py'))
    manifest = (f'# Auto-generated by tools/build_lib.py — do not edit.\n'
                f'D2L_SHARDS_{fw_tag} := '
                + ' '.join(str(p) for p in shard_files) + '\n')
    manifest_path = shard_dir / 'MANIFEST.mk'
    new_manifest = manifest.encode('utf-8')
    if not (manifest_path.exists() and manifest_path.read_bytes() == new_manifest):
        manifest_path.write_bytes(new_manifest)


# ──────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Build the d2l Python package from source')
    parser.add_argument('source', type=Path, help='Source d2l-en directory')
    parser.add_argument('output', type=Path, help='Output d2l/ package directory')
    parser.add_argument('--frameworks', nargs='*',
                        default=['pytorch', 'tensorflow', 'jax', 'mxnet'],
                        help='Frameworks to build (default: all)')
    parser.add_argument('--config', type=Path, default=None,
                        help='Path to config.ini (default: <source>/config.ini)')
    args = parser.parse_args()

    config_path = args.config or args.source / 'config.ini'
    config = configparser.ConfigParser()
    config.read(config_path)

    # Build-only sources (module-level LIB_ONLY_FILES): appended last so
    # last-writer-wins de-dup never lets them shadow a rendered chapter's
    # definition — EXCEPT files in LIB_ONLY_EARLY_FILES, which are prepended
    # because a later chapter references their symbols at import time (see the
    # LIB_ONLY_EARLY_FILES comment). De-dup semantics are order-independent for
    # these files (no same-framework collisions with rendered chapters), so
    # prepending changes only emit order, not which copy wins.
    early = [f for f in LIB_ONLY_FILES
             if f in LIB_ONLY_EARLY_FILES and (args.source / f).exists()]
    late = [f for f in LIB_ONLY_FILES
            if f not in LIB_ONLY_EARLY_FILES and (args.source / f).exists()]
    files = early + ALL_CHAPTER_FILES + late

    # Copy __init__.py
    init_src = args.source / 'd2l' / '__init__.py'
    init_dst = args.output / '__init__.py'
    init_dst.parent.mkdir(parents=True, exist_ok=True)
    if init_src.exists():
        init_dst.write_text(init_src.read_text())
        print(f'Copied __init__.py')

    # Hand-written modules in the source d2l/ package besides the four
    # generated libraries (d2l/nnx_resnet.py). They get a dependency shard.
    lib_stems = {'__init__', 'torch', 'tensorflow', 'jax', 'mxnet'}
    extra_modules = sorted(p for p in (args.source / 'd2l').glob('*.py')
                           if p.stem not in lib_stems)

    # Build each framework
    for fw in args.frameworks:
        fw_tab = fw
        section = f'library-{fw}'
        if not config.has_section(section):
            print(f'\nSKIP {fw}: no [{section}] in config.ini')
            continue

        lib_config = dict(config[section])
        lib_file = lib_config.get('lib_file', f'd2l/{fw}.py')
        output_file = args.output / Path(lib_file).name

        print(f'\n=== {fw} → {output_file} ===')

        # Use existing preamble from the current library file
        existing_lib = args.source / lib_file
        if existing_lib.exists():
            # Copy preamble (everything before the WARNING header)
            existing = existing_lib.read_text()
            if '#####' in existing:
                preamble = existing[:existing.index('#####')]
            else:
                preamble = existing
            output_file.parent.mkdir(parents=True, exist_ok=True)
            with open(output_file, 'w') as f:
                f.write(preamble)

        build_library(args.source, output_file, fw_tab, lib_config, files,
                      extra_modules)

    # Copy setup.py
    setup_src = args.source / 'setup.py'
    setup_dst = args.output.parent / 'setup.py'
    if setup_src.exists() and not setup_dst.exists():
        setup_dst.write_text(setup_src.read_text())
        print(f'\nCopied setup.py')

    print('\nDone.')


if __name__ == '__main__':
    main()
