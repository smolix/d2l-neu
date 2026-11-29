#!/usr/bin/env python3
"""Right-to-left PDFs, Beamer decks and PowerPoint decks (Arabic script).

The PDF pipeline is XeLaTeX with fontspec, which cannot switch fonts per
script inside a paragraph, so Arabic text with Latin terms, code and math does
not set. LuaLaTeX with babel does: `bidi=basic` orders the mixed runs,
`onchar=ids fonts` switches between the Arabic font and the book's Latin fonts
by character, and luaotfload fallbacks supply the symbols, Greek and CJK that
neither has. A locale opts in with two settings (system fonts, `fc-list`):

    fonts.pdf.arabic: "Noto Naskh Arabic"       # body text (serif)
    fonts.pdf.arabic_sans: "Noto Sans Arabic"   # headings, Beamer decks, code comments

Either key set switches the locale's PDFs and Beamer decks to LuaLaTeX
(i18n.pdf_engine()); unset (English and every other language), nothing
changes. gen_pdf.py then writes the PDF _quarto.yml without fontspec font
lines, `lang` and `dir`, and includes two generated preambles instead of
static/d2l-preamble.tex: static/d2l-rtl-preamble.tex (`book_preamble`: babel,
fonts, fallbacks) and static/d2l-preamble-luatex.tex (`luatex_preamble`:
d2l-preamble.tex without its XeTeX-only font fallback). slides_to_beamer.py
adds `beamer_preamble` to the deck header. Independently of the fonts, a
`dir: rtl` locale gets right-to-left paragraphs in its PowerPoint decks
(`rtl_pptx`).

Standard library only, but for Pillow (the build venv's) measuring the
fonts in `match_scale`. Tests: tools/test_i18n.py.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

KEYS = ('fonts.pdf.arabic', 'fonts.pdf.arabic_sans')
# babel's name of each language written in Arabic script the build knows
BABEL = {'ar': 'arabic', 'fa': 'persian', 'ur': 'urdu'}
ENGINE = 'lualatex'

# Fallback fonts the book ships in static/fonts/ (static/d2l-preamble.tex
# uses the same ones under XeLaTeX): symbols and Greek, math alphanumerics,
# CJK, Devanagari. Each chain starts with the text font a glyph would match.
FALLBACK = ('DejaVuSans-subset.ttf', 'NotoSansMath-Regular-subset.ttf',
            'NotoSansSC-Regular-subset.otf', 'NotoSansDevanagari-Regular-subset.ttf')
FALLBACK_MONO = ('DejaVuSansMono-subset.ttf',) + FALLBACK


def config(flat: dict, code: str) -> dict | None:
    """The RTL settings of a flat catalog, or None when it sets no
    Arabic-script font. ValueError for settings that cannot work."""
    main, sans = (flat.get(k) for k in KEYS)
    if main is None and sans is None:
        return None
    for k, v in zip(KEYS, (main, sans)):
        if v is not None and (not isinstance(v, str) or not v.strip()):
            raise ValueError(f'{k}: expected a font name, got {v!r}')
    if code not in BABEL:
        raise ValueError(f'{KEYS[0]} is set, but there is no babel language for '
                         f'{code!r} in tools/rtl.py (known: {", ".join(sorted(BABEL))})')
    if flat.get('dir') != 'rtl':
        raise ValueError(f'{KEYS[0]} is set, but dir is {flat.get("dir")!r}, not rtl')
    if flat.get('fonts.pdf.cjk'):
        raise ValueError(f'{KEYS[0]} and fonts.pdf.cjk are both set: xeCJK needs XeLaTeX, '
                         'the Arabic-script fonts LuaLaTeX')
    return {'engine': ENGINE, 'babel': BABEL[code], 'rm': main or sans, 'sf': sans or main}


def with_files(cfg: dict) -> dict:
    """`cfg` with the installed files of its fonts (`resolve`); ValueError
    for a font the build host lacks."""
    files = {}
    for name in {cfg['rm'], cfg['sf']}:
        files[name] = resolve(name)
        if not files[name]:
            raise ValueError(f'PDF font {name!r} is not installed (fc-list finds no file); '
                             'on Ubuntu: apt install fonts-noto-core')
    return dict(cfg, files=files)


def _fallbacks(font_dir: str, latin: dict, bold: bool = False) -> str:
    """\\directlua defining the fallback chains d2lfb (Latin text), d2lfbtt
    (code), d2lfbrm and d2lfbsf (Arabic text: the Latin serif or sans first,
    for punctuation and Greek), and with `bold` d2lfbrmbf and d2lfbsfbf (the
    same with the Latin bold first, for the Arabic bold fonts). A font
    kpathsea cannot find is left out, so a Beamer bundle builds without the
    d2l fonts installed. (No #, %, ~ or backslash: TeX reads the Lua code
    first.)"""
    def chain(name, files):
        # TeX Live's Latin Modern Sans last: a chain is never empty
        items = ', '.join([f"'{font_dir}{f}'" for f in files] + ["'lmsans10-regular.otf'"])
        return f"  luaotfload.add_fallback('{name}', chain({{{items}}}))\n"
    rm, sf = (_regular_file(*latin[k]) if latin.get(k) else None for k in ('rm', 'sf'))
    return ('\\directlua{\n'
            '  local function chain(names)\n'
            '    local out = {}\n'
            '    for _, n in ipairs(names) do\n'
            "      local p = kpse.find_file(n, 'truetype fonts') or kpse.find_file(n, 'opentype fonts')\n"
            "      if p then table.insert(out, '[' .. p .. ']:') end\n"
            '    end\n'
            '    return out\n'
            '  end\n'
            + chain('d2lfb', FALLBACK) + chain('d2lfbtt', FALLBACK_MONO)
            + chain('d2lfbrm', ((rm,) if rm else ()) + FALLBACK)
            + chain('d2lfbsf', ((sf,) if sf else ()) + FALLBACK)
            + (''.join(chain(f'd2lfb{k}bf', ((f,) if f else ()) + FALLBACK)
                       for k, f in (('rm', _bold_file(*latin['rm']) if latin.get('rm') else None),
                                    ('sf', _bold_file(*latin['sf']) if latin.get('sf') else None)))
               if bold else '')
            + '}\n')


def _regular_file(name: str, opts: list) -> str | None:
    """The upright font file of a fontspec font given by file name
    (UprightFont=*-Regular, Extension=.ttf), else None."""
    o = dict(x.split('=', 1) for x in opts if '=' in x)
    if 'Extension' in o and o.get('UprightFont', '').startswith('*'):
        return name + o['UprightFont'][1:] + o['Extension']
    return None


def _bold_file(name: str, opts: list) -> str | None:
    """The bold font file of a fontspec font given by file name
    (BoldFont=*-Bold, Extension=.ttf), else None."""
    o = dict(x.split('=', 1) for x in opts if '=' in x)
    if 'Extension' in o and o.get('BoldFont', '').startswith('*'):
        return name + o['BoldFont'][1:] + o['Extension']
    return None


def _opts(opts: list, *extra) -> str:
    return '[' + ','.join(list(opts) + list(extra)) + ']'


def _common(cfg: dict, latin_fonts: bool = True) -> str:
    """babel. With `latin_fonts` False, Latin runs in the language's text
    switch only the language (hyphenation), not the font: the Arabic fonts'
    fallback chains set them (d2lfbsf, d2lfbsfbf). The Beamer decks need
    that: under LuaTeX 1.17 / babel 24.1 the font switches of `onchar=ids
    fonts` for English corrupt node attribute lists in some list items with
    inline math ("invalid list tail", "Infinite glue shrinkage", "trying to
    delete an attribute reference"), about one deck in five."""
    lang = cfg['babel']
    latin = 'ids fonts' if latin_fonts else 'ids'
    return ('\\usepackage[bidi=basic,layout=tabular.lists.graphics.captions,provide=*]{babel}\n'
            f'\\babelprovide[main,import,onchar=ids fonts]{{{lang}}}\n'
            # no hyphenation of Latin words: in a right-to-left line a
            # hyphenated English word gets its hyphen on the wrong side
            f'\\babelprovide[import,onchar={latin},hyphenrules=nohyphenation]{{english}}\n'
            # onchar's font mapping runs at every \\selectfont and switches
            # families to find the matching font, which LaTeX refuses in math
            # mode (fvextra's line-break arrow sets its font there)
            '\\makeatletter\n\\let\\dtlrtl@mapdir\\bbl@mapdir\n'
            '\\def\\bbl@mapdir#1{\\ifmmode\\else\\dtlrtl@mapdir{#1}\\fi}\n\\makeatother\n')


SHAPES = (('upright', 'UprightFont'), ('bold', 'BoldFont'), ('italic', 'ItalicFont'),
          ('bolditalic', 'BoldItalicFont'))


def resolve(name: str) -> dict | None:
    """The files of an installed font family (fc-list): {dir, upright, bold,
    italic, bolditalic} (shapes it lacks left out), or None when it is not
    installed. The preambles load the Arabic-script fonts by file, as
    LuaLaTeX finds them by name only through luaotfload's font database,
    which a run with OSFONTDIR set (the Beamer decks) rebuilds without the
    system fonts."""
    try:
        r = subprocess.run(['fc-list', '-f', '%{file}|%{weight}|%{slant}\\n', name],
                           capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    files = []
    for line in r.stdout.splitlines():
        parts = line.rsplit('|', 2)
        if len(parts) == 3 and parts[1].strip().isdigit() and parts[2].strip().isdigit():
            files.append((Path(parts[0]), int(parts[1]), int(parts[2])))
    if not files:
        return None
    want = {'upright': (80, 0), 'bold': (200, 0), 'italic': (80, 100), 'bolditalic': (200, 100)}
    out = {}
    for shape, (w, s) in want.items():
        cand = [f for f in files if (f[2] > 0) == (s > 0) and (f[1] >= 180) == (w >= 180)]
        if cand:
            out[shape] = min(cand, key=lambda f: (abs(f[1] - w), str(f[0])))[0]
    if 'upright' not in out:
        return None
    d = out['upright'].parent
    return dict({'dir': str(d) + '/'},
                **{k: f.name for k, f in out.items() if f.parent == d})


# The Beamer decks' Latin sans, whose capitals the Arabic sans is matched to
LATIN_SANS = Path(__file__).resolve().parent.parent / 'static/fonts/SourceSans3-Regular.ttf'


def match_scale(arabic: Path | str, latin: Path | str = LATIN_SANS) -> float | None:
    """fontspec's Scale for the Arabic font file `arabic` that makes its alef
    as tall as the capitals of `latin`, to two places; None when they already
    match (within 2%) or a font cannot be measured. An Arabic face drawn to
    pair with a Latin one (Noto Sans Arabic with Noto Sans: alef 0.714 em,
    the cap height) is larger at the same size than the decks' Source Sans 3
    (cap height 0.660 em), so its text stands taller than the Latin words,
    math and code beside it, and a deck fits a size step smaller than
    English. fontspec's Scale=MatchUppercase cannot do this: it reads the
    OS/2 cap height, which an Arabic font sets to its own Latin or not at
    all."""
    try:
        from PIL import ImageFont
        a = ImageFont.truetype(str(arabic), 1000)
        b = ImageFont.truetype(str(latin), 1000)
        alef = -a.getbbox('\u0627', anchor='ls')[1]
        cap = -b.getbbox('H', anchor='ls')[1]
    except (ImportError, OSError, ValueError, TypeError):
        return None
    if alef <= 0 or cap <= 0:
        return None
    k = cap / alef
    return None if abs(k - 1) < 0.025 else round(k, 2)


def _arabic_font(cfg: dict, fam: str, name: str, fallback: str, by_file_only: bool,
                 scale: float | None = None, bold: bool = False) -> str:
    """`bold` (the Beamer decks): the bold shape falls back to the chain with
    the Latin bold first, since Latin runs keep the Arabic font there
    (`_common`), and luaotfload's node mode shapes the text."""
    # The book: HarfBuzz. Node mode shapes Arabic too, but with babel's onchar
    # font switching and unicode-math it ends some paragraphs with a node
    # list LuaTeX's line breaker rejects ("invalid list tail"). In the decks,
    # without the font switching, it is the other way round: HarfBuzz breaks
    # table cells and list items that hold inline math ("Infinite glue
    # shrinkage"), node mode does not.
    lang = cfg['babel']
    feats = (f'UprightFeatures={{RawFeature={{fallback={fallback}}}}},'
             f'BoldFeatures={{RawFeature={{fallback={fallback}bf}}}}' if bold else
             f'Renderer=HarfBuzz,RawFeature={{fallback={fallback}}}')
    if scale:
        feats = f'Scale={scale:g},' + feats
    by_name = f'\\babelfont[{lang}]{{{fam}}}[{feats}]{{{name}}}'
    files = (cfg.get('files') or {}).get(name)
    if not files:
        return by_name + '\n'
    # the upright file is the font's name (an UprightFont= of a file is not found)
    opts = ','.join([f'Path={files["dir"]}'] + [f'{key}={files[s]}' for s, key in SHAPES
                                                if s in files and s != 'upright'] + [feats])
    by_file = f'\\babelfont[{lang}]{{{fam}}}[{opts}]{{{files["upright"]}}}'
    if by_file_only:
        return by_file + '\n'
    # the Beamer LaTeX bundle also builds where the font sits elsewhere
    return (f'\\IfFileExists{{{files["dir"]}{files["upright"]}}}%\n'
            f'  {{{by_file}}}%\n  {{{by_name}}}\n')


def _arabic_fonts(cfg: dict, by_file_only: bool = True, match: bool = False,
                  bold: bool = False, sans_only: bool = False) -> str:
    """The Arabic-script fonts; `match` (the Beamer decks, set in sans)
    scales the Arabic sans to the Latin sans (`match_scale`). With
    `sans_only` (the decks) \\rmfamily gets the sans font with the same
    options, i.e. the same font: a \\textrm{GPU} in math would otherwise use
    the serif only for its fallback glyphs, and LuaTeX stops on a font with
    no glyphs of its own ("there are no glyphs in the subset")."""
    def scale(name):
        f = (cfg.get('files') or {}).get(name)
        return match_scale(Path(f['dir']) / f['upright']) if match and f else None
    rm, rmfb = (cfg['sf'], 'd2lfbsf') if sans_only else (cfg['rm'], 'd2lfbrm')
    return (_arabic_font(cfg, 'rm', rm, rmfb, by_file_only,
                         scale(cfg['sf']) if sans_only else None, bold)
            + _arabic_font(cfg, 'sf', cfg['sf'], 'd2lfbsf', by_file_only, scale(cfg['sf']), bold)
            + _arabic_font(cfg, 'tt', cfg['sf'], 'd2lfbsf', by_file_only, scale(cfg['sf']), bold))


# Equation numbers on the left, as books in Arabic script set them: amsmath's
# leqno switch (\tag too). babel's bidi=basic leaves them at the right
# margin, i.e. at the start of a right-to-left line. \csname: no
# \makeatletter needed, and \relax where amsmath is not loaded.
EQNO_LEFT = '\\csname tagsleft@true\\endcsname\n'


LTR_ENVS = ('Shaded', 'Highlighting', 'verbatim', 'Verbatim')


def _ltr(envs=LTR_ENVS) -> str:
    """Code, cell output and the bibliography left to right in English;
    \\texttt too, or its parentheses mirror; URLs, which url.sty sets in
    math mode, where the Arabic font has no Latin letters and no fallback.
    \\texttt in math (`\\[\\texttt{mask} = ...\\]`) stays as it is: the
    language switch selects a font family, which LaTeX refuses in math mode."""
    return ('\\usepackage{etoolbox}\n'
            '\\AtBeginDocument{\\def\\UrlFont{\\csname otherlanguage*\\endcsname{english}}}\n'
            + ''.join(f'\\AtBeginEnvironment{{{e}}}{{\\selectlanguage{{english}}}}\n'
                      for e in envs)
            + '\\AtBeginEnvironment{CSLReferences}{\\selectlanguage{english}\\let\\emph\\textit}\n'
            '\\let\\dtlrtltexttt\\texttt\n'
            '\\renewcommand{\\texttt}[1]{\\ifmmode\\dtlrtltexttt{#1}\\else'
            '\\foreignlanguage{english}{\\dtlrtltexttt{#1}}\\fi}\n')


# babel caption names (babel-<lang>.ini keys) set from Quarto's words that
# the locale gives (its quarto.* keys)
CAPTIONS = (('crossref-fig-title', 'figure'), ('crossref-tbl-title', 'table'),
            ('crossref-ch-prefix', 'chapter'), ('crossref-apx-prefix', 'appendix'),
            ('section-title-references', 'bib'), ('toc-title-document', 'contents'))


def _captions(cfg: dict, quarto: dict | None = None) -> str:
    """The language's caption names (\\figurename, \\chaptername, ...): Quarto's
    words where the locale has them, else babel's. babel sets them again each
    time a code block's \\selectlanguage{english} ends, which would undo
    Quarto's \\AtBeginDocument names after the first code block; and Quarto
    writes its English defaults (\\contentsname) after babel's, so babel's are
    applied once more at the end of \\begin{document}."""
    lang = cfg['babel']
    out = [f'\\setlocalecaption{{{lang}}}{{{name}}}{{{quarto[key]}}}\n'
           for key, name in CAPTIONS
           if quarto and isinstance(quarto.get(key), str)
           and not re.search(r'[\\{}%#$&^_~]', quarto[key])]
    out.append(f'\\AddToHook{{begindocument/end}}{{\\csname captions{lang}\\endcsname}}\n')
    return ''.join(out)


def book_preamble(cfg: dict, latin: dict, quarto: dict | None = None) -> str:
    """static/d2l-rtl-preamble.tex: babel with the language as main and
    English for Latin runs, the book's Latin fonts (`latin`: {rm, sf, tt:
    (name, fontspec options)}, gen_pdf.py's) for English and the math
    alphabets, the Arabic-script fonts for the language, the caption names
    from `quarto` (the locale's Quarto words, i18n.quarto_overrides())."""
    out = ['% Generated by tools/gen_pdf.py (tools/rtl.py): right-to-left text with\n'
           '% LuaLaTeX and babel, in place of the fontspec font lines.\n',
           _fallbacks('./static/fonts/', latin), _common(cfg)]
    fb = {'rm': 'd2lfb', 'sf': 'd2lfb', 'tt': 'd2lfbtt'}
    for k in ('rm', 'sf', 'tt'):
        if latin.get(k):
            name, opts = latin[k]
            out.append(f'\\babelfont{{{k}}}{_opts(opts, f"RawFeature={{fallback={fb[k]}}}")}'
                       f'{{{name}}}\n')
    out.append(_arabic_fonts(cfg))
    # unicode-math sets \mathrm, \mathbf, ... in the text font, which babel
    # makes the Arabic one: keep the Latin fonts English math has.
    for k, cmd in (('rm', 'setmathrm'), ('sf', 'setmathsf'), ('tt', 'setmathtt')):
        if latin.get(k):
            name, opts = latin[k]
            out.append(f'\\{cmd}{_opts(opts)}{{{name}}}\n')
    out.append(_ltr())
    out.append(_captions(cfg, quarto))
    out.append(EQNO_LEFT)
    return ''.join(out)


def beamer_preamble(cfg: dict) -> str:
    """The deck header's addition: as `book_preamble`, with the D2L Beamer
    theme's fonts (Source Sans 3, Inconsolata, found by file name) when
    they are installed."""
    latin = {'sf': ('SourceSans3', ['Extension=.ttf', 'UprightFont=*-Regular',
                                    'BoldFont=*-Bold', 'ItalicFont=*-Italic',
                                    'BoldItalicFont=*-Bold']),
             'tt': ('Inconsolata', ['Extension=.ttf', 'UprightFont=*-Regular',
                                    'BoldFont=*-Bold'])}
    out = ['% Right-to-left text with LuaLaTeX and babel (build with lualatex).\n',
           _fallbacks('', latin, bold=True), _common(cfg, latin_fonts=False)]
    for k, fb in (('sf', 'd2lfb'), ('tt', 'd2lfbtt')):
        name, opts = latin[k]
        out.append(f'\\IfFontExistsTF{{{name}-Regular.ttf}}{{\\babelfont{{{k}}}'
                   f'{_opts(opts, f"RawFeature={{fallback={fb}}}")}{{{name}}}}}{{}}\n')
    out.append(_arabic_fonts(cfg, by_file_only=False, match=True, bold=True, sans_only=True))
    out.append('\\setmathrm{Latin Modern Roman}\n')
    out.append(_ltr(LTR_ENVS + ('Output',)))
    return ''.join(out)


XETEX_START = "% Characters the book's fonts lack."
XETEX_END = '\\XeTeXinterchartokenstate=1\n'


def luatex_preamble(text: str) -> str:
    """static/d2l-preamble.tex without its XeTeX-only part (the
    fallback fonts by inter-character tokens; the RTL preamble's luaotfload
    fallbacks do that job)."""
    a, b = text.find(XETEX_START), text.find(XETEX_END)
    if a < 0 or b < a:
        raise ValueError('d2l-preamble.tex: the XeTeX font-fallback block was not found '
                         '(update tools/rtl.py)')
    out = (text[:a] + '% (XeTeX font fallback left out: LuaLaTeX uses the luaotfload\n'
           '% fallbacks of d2l-rtl-preamble.tex.)\n' + text[b + len(XETEX_END):])
    if re.search(r'\\(XeTeX|newXeTeX)', out):
        raise ValueError('d2l-preamble.tex: XeTeX primitives outside the fallback block')
    return out


# ── PowerPoint ───────────────────────────────────────────────────────

RTL_CHARS = re.compile('[\u0590-\u08ff\ufb1d-\ufdff\ufe70-\ufefe]')   # Hebrew, Arabic
PARA = re.compile(r'<a:p>(.*?)</a:p>', re.S)
TEXT = re.compile(r'<a:t>([^<]*)</a:t>')


def _rtl_para(m) -> str:
    """One <a:p>: right to left (rtl="1", right-aligned unless centred)
    when its text has a right-to-left letter."""
    body = m.group(1)
    if not RTL_CHARS.search(''.join(TEXT.findall(body))):
        return m.group(0)
    pm = re.match(r'<a:pPr\b([^>]*?)(/?)>', body)
    if not pm:
        return '<a:p><a:pPr rtl="1" algn="r"/>' + body + '</a:p>'
    attrs = pm.group(1).rstrip()
    if 'rtl=' not in attrs:
        attrs += ' rtl="1"'
    if 'algn=' not in attrs:
        attrs += ' algn="r"'
    return f'<a:p><a:pPr{attrs}{pm.group(2)}>' + body[pm.end():] + '</a:p>'


def rtl_pptx_xml(xml: str) -> str:
    return PARA.sub(_rtl_para, xml)


def rtl_pptx(path: Path):
    """Set the right-to-left paragraphs of a deck written by
    slides_to_pptx.py (pandoc's pptx writer leaves every paragraph left to
    right): bullets, alignment and the order of mixed runs follow."""
    import shutil
    import tempfile
    import zipfile
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.pptx', delete=False) as tmp:
        out = Path(tmp.name)
    try:
        with zipfile.ZipFile(path) as zin, zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as zout:
            for info in zin.infolist():
                data = zin.read(info)
                if re.fullmatch(r'ppt/slides/slide\d+\.xml', info.filename):
                    data = rtl_pptx_xml(data.decode('utf-8')).encode('utf-8')
                zout.writestr(info, data)
        shutil.move(out, path)
    finally:
        out.unlink(missing_ok=True)
