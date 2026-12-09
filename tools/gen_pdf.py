#!/usr/bin/env python3
"""Generate single-framework .qmd files for PDF rendering.

Unlike the HTML book (which shows all frameworks in tabs), the PDF version
shows only one framework. This script generates .qmd files with:
- Only the selected framework's code (no tabs)
- Only the selected framework's prose
- Discussion sections stripped (website-only)
- Slide markers stripped

Usage:
    python tools/gen_pdf.py <source_dir> <output_dir> [--framework pytorch]
    Then: quarto render <output_dir> --to pdf
"""

import re
import argparse
import shutil
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from d2l_preprocess import (
    FRAMEWORKS, FRAMEWORK_DISPLAY, CHAPTER_NUMBERING, PDF_CHAPTER_FILES,
    parse_blocks, extract_tab, is_boilerplate, is_python_block,
    clean_save_markers, translate_directives,
    CodeBlock, MarkdownBlock, CodeTabSet, TocBlock,
)
from build_lib import flatten_tab_branches
import i18n


# A dark, conventional hyperlink blue that remains legible in print. Quarto's
# LaTeX template loads xcolor with the dvipsnames palette, which defines it.
PDF_LINK_COLOR = 'NavyBlue'

# Page and type of every PDF: the full per-framework books and the per-part
# books cut from them (tools/build_part_pdfs.py inherits this preamble). The
# page is the covers' 7 x 10 in trim size. At 10pt the 5.55 in text block
# holds about the line that the old A4 page's 6.27 in block held at 11pt, so
# wide display equations and tables fit as before (build-system.md §6.6a).
PDF_FONTSIZE = '10pt'
PDF_GEOMETRY = ('paperwidth=7in', 'paperheight=10in', 'inner=0.8in',
                'outer=0.65in', 'top=0.8in', 'bottom=0.85in', 'twoside')


def _tab_fws(match):
    """Frameworks named by a :begin_tab: match ("mxnet, pytorch" names two)."""
    return {f.strip() for f in match.group(1).split(',')}


def convert_prose_tabs_single(text, framework):
    """Keep only the target framework's prose tab content."""
    tab_pattern = re.compile(
        r':begin_tab:`([^`]+)`\s*\n(.*?)\n?:end_tab:', re.DOTALL)

    matches = list(tab_pattern.finditer(text))
    if not matches:
        return text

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

    parts = []
    last_end = 0
    for group in groups:
        group_start = group[0].start()
        parts.append(text[last_end:group_start])

        for match in group:
            fw_key = match.group(1)
            content = match.group(2).strip()
            fws = [f.strip() for f in fw_key.split(',')]
            if framework in fws:
                parts.append(content + '\n')
                break

        last_end = group[-1].end()

    parts.append(text[last_end:])
    return ''.join(parts)


def localize_external_images(text):
    """Replace external image URLs with local paths."""
    # GitHub user-images SVGs → local copies
    def replace_github_svg(m):
        url = m.group(0)
        fname = url.split('/')[-1]
        base = fname.replace('.svg', '')
        return f'../img/gp-{base}.svg'

    text = re.sub(
        r'https://user-images\.githubusercontent\.com/[^\s)]+\.svg',
        replace_github_svg, text)
    return text


def _discussions_re():
    """'Discussions?' or, in a translated source, its catalog text too."""
    return '|'.join(['Discussions?'] + [re.escape(x) for x in
                     i18n.variants('book.discussions_link')[1:]])


def strip_discussions(text):
    """Remove Discussion sections and links (website-only content)."""
    word = _discussions_re()
    # Remove ## Discussion headings and content until next heading or EOF
    text = re.sub(
        r'^##\s+(?:' + word + r')\s*\n.*?(?=^##\s|\Z)',
        '', text, flags=re.MULTILINE | re.DOTALL)
    # Remove standalone discussion links (website-only): both the current
    # d2l.discourse.group domain and the legacy discuss.d2l.ai one.
    text = re.sub(
        r'^\[(?:' + word + r')\]\(https://(?:discuss\.d2l\.ai|d2l\.discourse\.group)/[^)]*\)\s*$',
        '', text, flags=re.MULTILINE)
    return text


def emit_pdf_qmd(blocks, framework):
    """Emit single-framework .qmd for PDF rendering."""
    parts = []

    for block in blocks:
        if isinstance(block, MarkdownBlock):
            text = '\n'.join(block.lines)
            text = translate_directives(text)
            text = strip_discussions(text)
            parts.append(text)

        elif isinstance(block, CodeBlock):
            code = '\n'.join(block.lines)
            id_prefix = f'#| label: {block.cell_id}\n' if block.cell_id else ''

            if not is_python_block(block.info) and block.tab is None:
                lang = block.info or ''
                parts.append(f'\n```{lang}\n{code}\n```\n')
            elif block.tab is None or block.tab == 'all':
                # Flatten tab.selected() branches
                code = flatten_tab_branches(code, framework)
                parts.append(f'\n```{{python}}\n{id_prefix}{code}\n```\n')
            elif framework in (block.tab or ''):
                code = flatten_tab_branches(code, framework)
                parts.append(f'\n```{{python}}\n{id_prefix}{code}\n```\n')
            # else: different framework, skip

        elif isinstance(block, CodeTabSet):
            if framework in block.tabs:
                code = '\n'.join(block.tabs[framework])
                code = flatten_tab_branches(code, framework)
                cid = block.ids.get(framework)
                id_prefix = f'#| label: {cid}\n' if cid else ''
                parts.append(f'\n```{{python}}\n{id_prefix}{code}\n```\n')
            # else: framework has no code, skip

        elif isinstance(block, TocBlock):
            pass

    output = '\n'.join(parts)
    output = re.sub(r'\n{4,}', '\n\n\n', output)

    # Post-process table captions (same as HTML preprocessor)
    from d2l_preprocess import postprocess_table_captions, number_all_equations
    output = postprocess_table_captions(output)

    return output


def _add_equation_numbers(output, src_path):
    """Add auto-numbering to display equations."""
    from d2l_preprocess import number_all_equations
    file_slug = str(src_path).split('/')[-1].replace('.md', '')
    return number_all_equations(output, file_slug)


def _pdf_excluded_ref_replacements():
    """Labels defined in PDF_EXCLUDED_FILES cannot resolve inside the PDF
    (their pages render on the website only), so rewrite @-references to
    them as plain text.  Returns {quarto_id: replacement_text}."""
    import re as _re
    from d2l_preprocess import PDF_EXCLUDED_FILES, convert_label_id
    root = Path(__file__).parent.parent
    repl = {}
    for rel in sorted(PDF_EXCLUDED_FILES):
        text = (root / rel).read_text(encoding='utf-8')
        m = _re.search(r'^# (.+)$', text, _re.M)
        title = m.group(1).strip() if m else rel
        for label in _re.findall(r':label:`([^`]+)`', text):
            repl[convert_label_id(label)] = i18n.t('pdf.online_appendix',
                                                   title=title)
    return repl


def convert_file_pdf(src_path, framework, chapter_number=None):
    """Convert a d2l .md file to single-framework .qmd for PDF."""
    from d2l_preprocess import strip_slide_divs
    text = Path(src_path).read_text(encoding='utf-8')
    text = strip_slide_divs(text)
    from exercise_refs import render as render_exercise_refs
    text = render_exercise_refs(text, src_path, mode='plain')

    # Localize external images and filter prose tabs
    text = localize_external_images(text)
    text = convert_prose_tabs_single(text, framework)

    # Parse into blocks
    blocks = parse_blocks(text)

    # Group code tabs (reuse preprocessor logic)
    from d2l_preprocess import group_code_tabs, hide_canonical_preambles
    blocks = group_code_tabs(blocks, framework)
    # The standard imports cell is taught once and hidden (tools/preamble.py).
    blocks = hide_canonical_preambles(blocks)

    # Emit single-framework output
    output = emit_pdf_qmd(blocks, framework)

    # References to PDF-excluded pages (website-only appendices) would
    # emit "Unable to resolve crossref" warnings and dead "??" links.
    import re as _re
    for qid, phrase in _pdf_excluded_ref_replacements().items():
        output = _re.sub(r'@' + _re.escape(qid) + r'(?![\w-])', phrase,
                         output)

    # Quarto 1.9.37 has a LaTeX-only crossref bug: for an emergent,
    # edition-specific subset of section labels it freezes `@sec-X` into the
    # .tex as a bare parent-chapter number (dropping the section digit, the
    # "Section"/"Chapter" word, and the hyperlink) instead of a live
    # `\ref{sec-X}`. HTML is unaffected. We sidestep it by emitting explicit
    # LaTeX refs for every section/chapter crossref, so xelatex resolves them
    # directly (hyperref, already loaded by Quarto, hyperlinks `\ref`). The
    # label-type map is the prefix: chap_ -> sec-chap- reads "Chapter N";
    # sec_/subsec_ -> sec- reads "Section N.M" (see convert_label_id).
    # PDF-only — the HTML path (d2l_preprocess) must not be touched.
    chapter, section = i18n.t('pdf.chapter'), i18n.t('pdf.section')
    output = _re.sub(r'@sec-chap-([A-Za-z0-9-]+)',
                     lambda m: f'`{chapter}~\\ref{{sec-chap-{m.group(1)}}}`{{=latex}}',
                     output)
    output = _re.sub(r'@sec-(?!chap-)([A-Za-z0-9-]+)',
                     lambda m: f'`{section}~\\ref{{sec-{m.group(1)}}}`{{=latex}}',
                     output)

    # Auto-number all display equations
    output = _add_equation_numbers(output, src_path)

    # Add front matter for unnumbered chapters
    if chapter_number is None:
        output = '---\nnumber-sections: false\n---\n' + output

    return output


def main():
    parser = argparse.ArgumentParser(
        description='Generate single-framework .qmd for PDF rendering')
    parser.add_argument('source', type=Path, help='Source d2l-en directory')
    parser.add_argument('output', type=Path, help='Output directory')
    parser.add_argument('--framework', default='pytorch',
                        help='Framework (default: pytorch)')
    args = parser.parse_args()

    src = args.source
    fw = args.framework
    dst = args.output
    files = PDF_CHAPTER_FILES

    # CHAPTER_NUMBERING dict order is the PDF's physical chapter order, and
    # fix_latex.py later pairs the tex's \chapter commands against it
    # positionally — so it must match _quarto.yml's chapter order, and logical
    # numbers must be non-decreasing along it. A dict renumbered but not
    # reordered silently misnumbers the whole PDF (build-system.md §4.1).
    quarto_yml = Path(__file__).parent.parent / '_quarto.yml'
    if quarto_yml.exists():
        # Lines of the inactive book profile are commented out
        # (tools/book_profile.py); only the active ones count.
        toc = '\n'.join(
            line for line in quarto_yml.read_text(encoding='utf-8').split('\n')
            if not line.lstrip().startswith('#'))
        yml_order = re.findall(r'- (?:part: )?(chapter_[\w-]+/[\w.-]+)\.qmd',
                               toc)
        dict_order = [rel[:-3] for rel in CHAPTER_NUMBERING
                      if rel != 'chapter_references/zreferences.md']
        if yml_order != dict_order:
            diverge = next(
                (f'  _quarto.yml: {a}\n  NUMBERING:   {b}'
                 for a, b in zip(yml_order, dict_order) if a != b),
                f'lengths {len(yml_order)} vs {len(dict_order)}')
            sys.exit('ERROR: CHAPTER_NUMBERING dict order != _quarto.yml '
                     f'chapter order; first divergence:\n{diverge}')
    numbered = [CHAPTER_NUMBERING[rel] for rel in files
                if CHAPTER_NUMBERING.get(rel)]
    if numbered != sorted(numbered):
        sys.exit('ERROR: CHAPTER_NUMBERING logical numbers are not '
                 'monotone in dict order — the PDF would misnumber.')

    print(f'Generating PDF sources for {FRAMEWORK_DISPLAY.get(fw, fw)}...')

    # Generate .qmd files
    converted = 0
    for rel in files:
        src_file = src / rel
        if not src_file.exists():
            continue

        dst_file = dst / rel.replace('.md', '.qmd')
        dst_file.parent.mkdir(parents=True, exist_ok=True)

        ch_num = CHAPTER_NUMBERING.get(rel)
        output = convert_file_pdf(src_file, fw, chapter_number=ch_num)
        dst_file.write_text(output, encoding='utf-8')
        converted += 1

    # Generate index.qmd
    index_dst = dst / 'index.qmd'
    index_dst.write_text(
        f'---\ntitle: {_yaml_str(i18n.t("book.title"))}\n---\n\n'
        f'{i18n.t("pdf.blurb")}\n',
        encoding='utf-8')

    # Generate references.qmd
    refs_dst = dst / 'references.qmd'
    refs_dst.write_text(f'# {i18n.t("pdf.references")} {{.unnumbered}}\n\n'
                        '::: {#refs}\n:::\n', encoding='utf-8')

    # Copy assets from the project (d2l-neu), not from the source (d2l-en)
    project_dir = Path(__file__).parent.parent
    for asset in ['d2l.bib', 'img']:
        asset_src = project_dir / asset
        if not asset_src.exists():
            # Fallback to source
            asset_src = src / asset
        asset_dst = dst / asset
        if asset_dst.exists() or asset_dst.is_symlink():
            if asset_dst.is_dir() and not asset_dst.is_symlink():
                # Sync new/updated files individually — a one-time exists-skip
                # left a chapter's newly-added figure permanently missing from
                # every subsequent PDF build (XeLaTeX "File ... is missing").
                for f in asset_src.rglob('*'):
                    if f.is_dir() or f.suffix == '.pdf':
                        continue
                    out = asset_dst / f.relative_to(asset_src)
                    if not out.exists() or f.stat().st_mtime > out.stat().st_mtime:
                        out.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(f, out)
            elif (asset_dst.is_file() and not asset_dst.is_symlink()
                    and asset_src.stat().st_mtime > asset_dst.stat().st_mtime):
                shutil.copy2(asset_src, asset_dst)
            continue
        if asset_src.is_dir():
            shutil.copytree(asset_src, asset_dst,
                           ignore=shutil.ignore_patterns('*.pdf'))
        else:
            shutil.copy2(asset_src, asset_dst)

    # Copy static files. Refresh on every run: the old `if not exists` guard
    # meant an edit to static/d2l-preamble.tex (the LaTeX preamble Quarto
    # include-in-header's) never reached an already-generated _pdf/<fw>/, so
    # preamble changes silently did nothing until someone deleted the tree.
    # Re-copying static/ (~21 MB, mostly fonts) costs a fraction of a second
    # against a multi-minute PDF build, so an unconditional copy is the cheap
    # correct answer rather than a per-file staleness check.
    static_src = Path(__file__).parent.parent / 'static'
    static_dst = dst / 'static'
    shutil.copytree(static_src, static_dst, dirs_exist_ok=True)

    # Copy SVG→PDF lua filter
    lua_src = Path(__file__).parent.parent / '_svg-to-pdf.lua'
    if lua_src.exists():
        shutil.copy2(lua_src, dst / '_svg-to-pdf.lua')

    # Generate _quarto.yml for PDF
    _write_quarto_yml(dst, fw, files)

    # Pre-convert SVGs to PDF
    import subprocess
    svg_script = Path(__file__).parent / 'convert_svg.sh'
    if svg_script.exists():
        subprocess.run(['bash', str(svg_script), str(dst / 'img')],
                      capture_output=True)

    print(f'Generated {converted} .qmd files in {dst}/')
    print(f'To render: cd {dst} && quarto render --to pdf')


def _yaml_str(s):
    """A YAML double-quoted scalar (JSON's escapes are valid YAML)."""
    import json
    return json.dumps(s, ensure_ascii=False)


def _font_yaml(kind, english_name, options):
    """The `<kind>font:` entry: the bundled English font with its static/fonts
    options, or a locale's system font by name (fonts.pdf.<kind>)."""
    name = i18n.setting(f'fonts.pdf.{kind}')
    if name == english_name:
        return f'    {kind}font: "{name}"\n    {kind}fontoptions:\n' + ''.join(
            f'      - {o}\n' for o in options)
    return f'    {kind}font: {_yaml_str(name)}\n'


def _latin_font(kind, english_name, options):
    """(name, fontspec options) of the `<kind>font` _font_yaml writes."""
    name = i18n.setting(f'fonts.pdf.{kind}')
    return (name, list(options) if name == english_name else [])


def _locale_yaml(rtl_cfg=None):
    """Language settings of a localized PDF ('' for English): pandoc `lang`
    and text direction. Under LuaLaTeX with babel (rtl_cfg) neither: pandoc
    would load bidi or a second babel, and babel sets both."""
    out = ''
    if rtl_cfg:
        return out
    if i18n.setting('pdf.lang'):
        out += f'    lang: {_yaml_str(i18n.setting("pdf.lang"))}\n'
    if i18n.setting('dir') == 'rtl':
        out += '    dir: rtl\n'
    return out


def _write_rtl_preambles(dst, rtl_cfg, latin):
    """static/d2l-rtl-preamble.tex (babel and fonts) and
    static/d2l-preamble-luatex.tex (d2l-preamble.tex for LuaLaTeX) of an
    Arabic-script locale (tools/rtl.py)."""
    import rtl
    try:
        book = rtl.book_preamble(rtl.with_files(rtl_cfg), latin, i18n.quarto_words())
        base = rtl.luatex_preamble(
            (Path(__file__).resolve().parent.parent / 'static' / 'd2l-preamble.tex')
            .read_text(encoding='utf-8'))
    except ValueError as e:
        sys.exit(f'ERROR: {e}')
    (dst / 'static').mkdir(parents=True, exist_ok=True)
    (dst / 'static' / 'd2l-rtl-preamble.tex').write_text(book, encoding='utf-8')
    (dst / 'static' / 'd2l-preamble-luatex.tex').write_text(base, encoding='utf-8')


def _quarto_language_yaml():
    """Quarto's `language:` block of a localized PDF ('' for English): the
    words the HTML book shows (i18n.quarto_words()), so that captions and
    references read "図 1.5", "式 2.3", "目次" whether or not the PDF sets a
    pandoc `lang`."""
    words = i18n.quarto_words()
    if not words:
        return ''
    return ('\n# Quarto\'s words (captions, references, contents) in the language\n'
            'language:\n' + ''.join(f'  {k}: {_yaml_str(v)}\n' for k, v in words.items()))


TEX_SPECIAL = re.compile(r'[\\{}%#$&^_~]')


def _book_names_preamble(rtl_cfg=None):
    """The chapter word of a localized PDF's chapter headings and running
    heads (book.cls \\chaptername; "Chapter 1", "CHAPTER 1. ..."), from
    pdf.chapter: babel sets it only for a pdf.lang it has a module for, and
    CJK locales set none. '' for English and under babel (rtl_cfg), where
    tools/rtl.py sets the caption names."""
    chapter = i18n.t('pdf.chapter')
    if rtl_cfg or chapter == i18n.en('pdf.chapter') or TEX_SPECIAL.search(chapter):
        return ''
    return ('% The chapter word (headings, running heads) in the language.\n'
            f'\\AtBeginDocument{{\\renewcommand*\\chaptername{{{chapter}}}}}\n')


def _write_quarto_yml(dst, framework, files):
    """Write a PDF-specific _quarto.yml."""
    fw_display = FRAMEWORK_DISPLAY.get(framework, framework)
    body_opts = ('Path=static/fonts/', 'Extension=.ttf', 'UprightFont=*-Regular',
                 'BoldFont=*-Bold', 'ItalicFont=*-Italic')
    mono_opts = ('Path=static/fonts/', 'Extension=.ttf', 'UprightFont=*-Regular',
                 'BoldFont=*-Bold', 'Scale=0.9')
    rtl_cfg = i18n.rtl_pdf()
    preambles = ['static/d2l-preamble.tex']
    if rtl_cfg:
        # LuaLaTeX with babel: the fonts are set in d2l-rtl-preamble.tex
        fonts = ''
        _write_rtl_preambles(dst, rtl_cfg, {
            'rm': _latin_font('main', 'SourceSerif4', body_opts),
            'sf': _latin_font('sans', 'SourceSans3', body_opts),
            'tt': _latin_font('mono', 'Inconsolata', mono_opts)})
        preambles = ['static/d2l-rtl-preamble.tex', 'static/d2l-preamble-luatex.tex']
    else:
        fonts = (_font_yaml('main', 'SourceSerif4', body_opts) +
                 _font_yaml('sans', 'SourceSans3', body_opts) +
                 _font_yaml('mono', 'Inconsolata', mono_opts))
    locale_tex = i18n.latex_locale_preamble() + _book_names_preamble(rtl_cfg)
    if locale_tex:
        (dst / 'static').mkdir(parents=True, exist_ok=True)
        (dst / 'static' / 'd2l-i18n-preamble.tex').write_text(
            '% Generated by tools/gen_pdf.py from the locale (tools/i18n.py).\n'
            + locale_tex, encoding='utf-8')
        preambles.append('static/d2l-i18n-preamble.tex')
    if len(preambles) > 1:
        header = '    include-in-header:\n' + ''.join(f'      - {p}\n' for p in preambles)
    else:
        header = f'    include-in-header: {preambles[0]}\n'

    geometry = '\n'.join(f'      - {opt}' for opt in PDF_GEOMETRY)

    # Build chapters list
    chapters = ['    - index.qmd\n']
    for rel in files:
        qmd = rel.replace('.md', '.qmd')
        chapters.append(f'    - {qmd}\n')
    chapters.append('    - references.qmd\n')

    yml = f"""project:
  type: book
  output-dir: _pdf

book:
  title: {_yaml_str(i18n.t('book.title'))}
  # Fixed name: build_one_pdf.sh looks for Dive-into-Deep-Learning.tex, and
  # Quarto would otherwise derive it from the (possibly translated) title.
  output-file: Dive-into-Deep-Learning
  subtitle: {_yaml_str(i18n.t('pdf.subtitle', fw=fw_display))}
  author:
    - Alexander J. Smola
  date: today
  chapters:
{''.join(chapters)}
bibliography: d2l.bib
link-citations: true
number-sections: true
crossref:
  chapters: true

# Same as the HTML _quarto.yml: a line starting "@label." is otherwise an
# example-list item whose label shadows the crossref.
from: markdown-example_lists

filters:
  - _svg-to-pdf.lua

format:
  latex:
    pdf-engine: {rtl_cfg['engine'] if rtl_cfg else 'xelatex'}
    documentclass: book
    fontsize: {PDF_FONTSIZE}
    classoption:
      - twoside
      - openright
{fonts}{_locale_yaml(rtl_cfg)}    geometry:
{geometry}
    linkcolor: "{PDF_LINK_COLOR}"
    citecolor: "{PDF_LINK_COLOR}"
    urlcolor: "{PDF_LINK_COLOR}"
{header}    toc: true
    toc-depth: 2
    code-block-bg: "#f2f2f2"
    fig-pos: "htbp"
    keep-tex: true
    latex-auto-install: false

execute:
  enabled: false
  echo: true
"""
    yml += _quarto_language_yaml()
    (dst / '_quarto.yml').write_text(yml, encoding='utf-8')


if __name__ == '__main__':
    main()
