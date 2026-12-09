#!/usr/bin/env python3
"""Tests of the UI string catalog (tools/i18n.py, i18n/en.yml).

    python3 tools/test_i18n.py

English must leave every output as it was: the rendered includes carry no
placeholder, _quarto.yml is untouched, and the English literals kept outside
the catalog agree with it. A pseudo-locale must reach every emitter, and a
later English run must restore _quarto.yml byte for byte.
"""
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
import i18n  # noqa: E402

PSEUDO = """\
lang: ja
nav.slides: スライド
nav.pdf_parts: 部 (PyTorch)
book.title: ディープラーニング入門
book.exercises_heading: 練習問題
book.discussions_link: ディスカッション
share.label: 共有
toc_slides.label: "スライド · {fw}"
slides.code_label: 入力
fonts.html.google: ["Noto Sans JP:wght@400;700"]
fonts.html.sans: "'Source Sans 3', 'Noto Sans JP', sans-serif"
fonts.pdf.cjk: Noto Serif CJK JP
quarto.crossref-ch-prefix: 章
"""


class Env:
    """Set D2L_* variables for a block, then restore them."""

    def __init__(self, **env):
        self.env = env

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in ('D2L_LANG', 'D2L_LOCALE_FILE')}
        for k in self.old:
            os.environ.pop(k, None)
        os.environ.update(self.env)
        i18n.reset()
        i18n._quarto_language.cache_clear()

    def __exit__(self, *exc):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        i18n.reset()
        i18n._quarto_language.cache_clear()


def pseudo_file(tmp):
    p = Path(tmp) / 'xx.yml'
    p.write_text(PSEUDO, encoding='utf-8')
    return p


class EnglishIsIdentity(unittest.TestCase):
    def test_templates_render_without_placeholders(self):
        with Env():
            for name in i18n.TEMPLATES:
                out = i18n.render_template((REPO / name).read_text(), name)
                self.assertNotIn('{{t', out, name)

    def test_quarto_yml_untouched(self):
        with Env():
            text = (REPO / '_quarto.yml').read_text(encoding='utf-8')
            self.assertEqual(i18n.localize_quarto_text(text), text)
            self.assertTrue(i18n.is_english())

    def test_every_navbar_key_found(self):
        import yaml
        root = yaml.compose((REPO / '_quarto.yml').read_text(encoding='utf-8'))
        keys = {k for k, _ in i18n._quarto_targets(root)}
        nav = {k for k in i18n.english() if k.startswith('nav.')}
        self.assertEqual(nav | {'book.title'}, keys)

    def test_english_literals_outside_catalog_agree(self):
        # _d2l-slides.scss draws the English In/Out tags itself.
        scss = (REPO / '_d2l-slides.scss').read_text(encoding='utf-8')
        for key in ('slides.code_label', 'slides.output_label'):
            self.assertIn(f'content: "{i18n.en(key)}"', scss)

    def test_every_template_key_exists(self):
        for name in i18n.TEMPLATES:
            for _, key in i18n._TEMPLATE.findall((REPO / name).read_text()):
                self.assertIn(key, i18n.english(), f'{name}: {key}')

    def test_english_catalog_checks_clean(self):
        self.assertEqual(i18n.check_file(i18n.CATALOG), [])

    def test_references_page_untouched(self):
        with Env():
            self.assertEqual(i18n.references_page(),
                             (REPO / 'references.qmd').read_text(encoding='utf-8'))


class PseudoLocale(unittest.TestCase):
    def test_fill_and_plural(self):
        with Env():
            self.assertEqual(i18n.t('toc_slides.label', fw='JAX'), 'Slides · JAX')
            self.assertEqual(i18n.tn('slides_index.decks', 1), '1 deck')
            self.assertEqual(i18n.tn('slides_index.decks', 3), '3 decks')
            # braces that are not placeholders stay
            self.assertIn('\\input{d2l-beamer}', i18n.t('slides.beamer_readme'))

    def test_override_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            with Env(D2L_LANG='xx', D2L_LOCALE_FILE=str(pseudo_file(tmp))):
                self.assertEqual(i18n.code(), 'xx')
                self.assertEqual(i18n.setting('lang'), 'ja')
                self.assertEqual(i18n.t('nav.slides'), 'スライド')
                self.assertEqual(i18n.t('nav.courses'), 'Courses')  # fallback
                self.assertEqual(i18n.variants('book.exercises_heading'),
                                 ('Exercises', '練習問題'))
                self.assertEqual(i18n.quarto_term('crossref-ch-prefix'), '章')
                self.assertFalse(i18n.is_english())
                self.assertIn('xeCJK', i18n.latex_cjk_preamble())
                self.assertEqual(i18n.quarto_lang_yaml(), 'lang: "ja"\n')

    def test_emphasis_setting(self):
        with Env():
            self.assertEqual(i18n.emphasis(), 'italic')
            self.assertEqual(i18n.latex_locale_preamble(), '')
            self.assertNotIn('font-weight: bold', i18n._head_extras())
        with tempfile.TemporaryDirectory() as tmp:
            bold = Path(tmp) / 'bold.yml'
            bold.write_text(PSEUDO + 'fonts.emphasis: bold\n', encoding='utf-8')
            with Env(D2L_LANG='xx', D2L_LOCALE_FILE=str(bold)):
                self.assertIn('em { font-style: normal; font-weight: bold; }',
                              i18n._head_extras())
                pre = i18n.latex_locale_preamble()
                self.assertIn('xeCJK', pre)
                self.assertIn('\\renewcommand{\\emph}[1]{\\textbf{#1}}', pre)
            bad = Path(tmp) / 'bad.yml'
            bad.write_text(PSEUDO + 'fonts.emphasis: dots\n', encoding='utf-8')
            with Env(D2L_LANG='xx', D2L_LOCALE_FILE=str(bad)):
                with self.assertRaises(SystemExit):
                    i18n.emphasis()

    def test_quarto_yml_round_trip(self):
        text = (REPO / '_quarto.yml').read_text(encoding='utf-8')
        with tempfile.TemporaryDirectory() as tmp:
            with Env(D2L_LANG='ja', D2L_LOCALE_FILE=str(pseudo_file(tmp))):
                loc = i18n.localize_quarto_text(text)
        import yaml
        cfg = yaml.safe_load(loc)
        self.assertEqual(cfg['lang'], 'ja')
        self.assertEqual(cfg['language']['crossref-ch-prefix'], '章')
        self.assertEqual(cfg['book']['title'], 'ディープラーニング入門')
        right = cfg['book']['navbar']['right']
        self.assertEqual(right[0]['text'], 'スライド')
        menu = right[-1]['menu']
        current = menu[:[m['text'] for m in menu].index('---')]
        langs = {m['text'][:2]: m['href'] for m in current}
        self.assertEqual(langs['ja'], '/')
        self.assertEqual(langs['en'], 'https://d2l.ai')
        with Env():
            self.assertEqual(i18n.localize_quarto_text(loc), text)

    def test_render_includes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in i18n.TEMPLATES:
                (root / name).write_text((REPO / name).read_text())
            with Env(D2L_LANG='ja', D2L_LOCALE_FILE=str(pseudo_file(tmp))):
                i18n.render_includes(root, verbose=False)
            tabs = (root / '_i18n' / '_d2l-tabs.html').read_text()
            self.assertIn("'共有'", tabs)
            self.assertIn("'スライド · {fw}'", tabs)
            head = (root / '_i18n' / '_d2l-favicon.html').read_text()
            self.assertIn('Noto+Sans+JP', head)
            self.assertIn('Page not found', (root / '404.qmd').read_text())
            self.assertEqual((root / 'references.qmd').read_text().splitlines()[0],
                             '# References {.unnumbered}')
            langs = (root / '_i18n' / '_d2l-languages.html').read_text()
            self.assertIn("var CURRENT = 'ja';", langs)

    def test_detectors_accept_translated_headings(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, 'D2L_LANG': 'ja',
                   'D2L_LOCALE_FILE': str(pseudo_file(tmp))}
            code = (
                'import sys; sys.path.insert(0, %r)\n'
                'import d2l_preprocess as d, exercise_refs as e\n'
                'lines = ["# T", "", "## 練習問題", "", "1. a", "   :exlabel:`ex_a`",'
                ' "2. b", "", "[ディスカッション](https://d2l.discourse.group/t/1)"]\n'
                'print(d._exercise_body(lines), e.labels_in("\\n".join(lines)))\n'
                % str(TOOLS))
            r = subprocess.run([sys.executable, '-c', code], env=env,
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stdout.strip(), "(3, 8) {'ex_a': {1}}")

    def test_check_file_reports_problems(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'bad.yml'
            p.write_text('nav.slide: x\ntoc_slides.label: "Slides"\ndir: up\n',
                         encoding='utf-8')
            problems = i18n.check_file(p)
            self.assertTrue(any('unknown key' in x for x in problems))
            self.assertTrue(any('placeholders' in x for x in problems))
            self.assertTrue(any(x.startswith('dir:') for x in problems))
            self.assertEqual(i18n.check_file(pseudo_file(tmp)), [])

    def test_gen_pdf_localizes_front_matter(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, 'D2L_LANG': 'ja',
                   'D2L_LOCALE_FILE': str(pseudo_file(tmp))}
            code = ('import sys; from pathlib import Path; sys.path.insert(0, %r)\n'
                    'import gen_pdf\n'
                    'gen_pdf._write_quarto_yml(Path(%r), "jax", [])\n'
                    'print(gen_pdf.strip_discussions("A\\n\\n## ディスカッション\\n\\nx\\n"))\n'
                    % (str(TOOLS), tmp))
            r = subprocess.run([sys.executable, '-c', code], env=env,
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stdout.strip(), 'A')
            yml = (Path(tmp) / '_quarto.yml').read_text(encoding='utf-8')
            self.assertIn('title: "ディープラーニング入門"', yml)
            self.assertIn('static/d2l-i18n-preamble.tex', yml)
            self.assertTrue(re.search(r'mainfont: "SourceSerif4"', yml))

    def test_quarto_words(self):
        with Env():
            self.assertEqual(i18n.quarto_words(), {})
        with tempfile.TemporaryDirectory() as tmp:
            with Env(D2L_LANG='ja', D2L_LOCALE_FILE=str(pseudo_file(tmp))):
                words = i18n.quarto_words()
                self.assertEqual(words['crossref-ch-prefix'], '章')   # the override
                self.assertEqual(list(words), sorted(words))
                if i18n._quarto_language_dir():                     # Quarto's ja file
                    self.assertEqual(words['crossref-fig-title'], '図')
                    self.assertEqual(words['crossref-eq-prefix'], '式')
                    self.assertEqual(words['toc-title-document'], '目次')

    def test_gen_pdf_language_block(self):
        """Every localized PDF gets Quarto's words and the chapter word, with
        or without a pandoc `lang` (ja sets none: no babel for CJK)."""
        with tempfile.TemporaryDirectory() as tmp:
            loc = Path(tmp) / 'xx.yml'
            loc.write_text(PSEUDO + 'pdf.chapter: 章\n', encoding='utf-8')
            env = {**os.environ, 'D2L_LANG': 'ja', 'D2L_LOCALE_FILE': str(loc)}
            code = ('import sys; from pathlib import Path; sys.path.insert(0, %r)\n'
                    'import gen_pdf\n'
                    'gen_pdf._write_quarto_yml(Path(%r), "pytorch", [])\n'
                    % (str(TOOLS), tmp))
            r = subprocess.run([sys.executable, '-c', code], env=env,
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            yml = (Path(tmp) / '_quarto.yml').read_text(encoding='utf-8')
            self.assertNotIn('    lang:', yml)
            self.assertIn('\nlanguage:\n', yml)
            self.assertIn('  crossref-ch-prefix: "章"\n', yml)
            pre = (Path(tmp) / 'static' / 'd2l-i18n-preamble.tex').read_text(encoding='utf-8')
            self.assertIn('\\AtBeginDocument{\\renewcommand*\\chaptername{章}}\n', pre)
            self.assertIn('\\usepackage{xeCJK}', pre)


ARABIC = """\
lang: ar
dir: rtl
book.title: الغوص في التعلم العميق
fonts.pdf.arabic: Noto Naskh Arabic
fonts.pdf.arabic_sans: Noto Sans Arabic
fonts.emphasis: bold
quarto.crossref-fig-title: الشكل
"""
FONT_FILES = {'Noto Naskh Arabic': {'dir': '/f/', 'upright': 'Naskh-Regular.ttf',
                                    'bold': 'Naskh-Bold.ttf'},
              'Noto Sans Arabic': {'dir': '/f/', 'upright': 'Sans-Regular.ttf'}}
LATIN = {'rm': ('SourceSerif4', ['Path=static/fonts/', 'Extension=.ttf',
                                 'UprightFont=*-Regular', 'BoldFont=*-Bold']),
         'sf': ('SourceSans3', ['Path=static/fonts/', 'Extension=.ttf',
                                'UprightFont=*-Regular']),
         'tt': ('Inconsolata', ['Path=static/fonts/', 'Extension=.ttf',
                                'UprightFont=*-Regular', 'Scale=0.9'])}


def arabic_file(tmp, extra=''):
    p = Path(tmp) / 'ar.yml'
    p.write_text(ARABIC + extra, encoding='utf-8')
    return p


class RightToLeft(unittest.TestCase):
    """Arabic-script locales: LuaLaTeX with babel (tools/rtl.py)."""

    def cfg(self):
        import rtl
        return dict(rtl.config({'dir': 'rtl', 'fonts.pdf.arabic': 'Noto Naskh Arabic',
                                'fonts.pdf.arabic_sans': 'Noto Sans Arabic'}, 'ar'),
                    files=FONT_FILES)

    def test_engine(self):
        with Env():
            self.assertIsNone(i18n.rtl_pdf())
            self.assertEqual(i18n.pdf_engine(), 'xelatex')
        with tempfile.TemporaryDirectory() as tmp:
            with Env(D2L_LANG='ja', D2L_LOCALE_FILE=str(pseudo_file(tmp))):
                self.assertEqual(i18n.pdf_engine(), 'xelatex')
            with Env(D2L_LANG='ar', D2L_LOCALE_FILE=str(arabic_file(tmp))):
                self.assertEqual(i18n.rtl_pdf(),
                                 {'engine': 'lualatex', 'babel': 'arabic',
                                  'rm': 'Noto Naskh Arabic', 'sf': 'Noto Sans Arabic'})
                self.assertEqual(i18n.pdf_engine(), 'lualatex')
            r = subprocess.run([sys.executable, str(TOOLS / 'i18n.py'), 'pdf-engine'],
                               env={**os.environ, 'D2L_LANG': 'ar',
                                    'D2L_LOCALE_FILE': str(arabic_file(tmp))},
                               capture_output=True, text=True)
            self.assertEqual(r.stdout.strip(), 'lualatex', r.stderr)

    def test_html_chrome(self):
        # previous/next arrows, the collapsed sidebar chevron and the
        # breadcrumb divider in the reading direction; nothing for English
        # or a left-to-right locale
        import gen_slides
        with Env():
            self.assertNotIn('[dir=rtl]', i18n._head_extras())
            self.assertEqual(gen_slides._localized_deck_css(), '')
        with tempfile.TemporaryDirectory() as tmp:
            with Env(D2L_LANG='ja', D2L_LOCALE_FILE=str(pseudo_file(tmp))):
                self.assertNotIn('[dir=rtl]', i18n._head_extras())
            with Env(D2L_LANG='ar', D2L_LOCALE_FILE=str(arabic_file(tmp))):
                head = i18n._head_extras()
                self.assertIn(i18n.RTL_HTML_CSS, head)
                for sel in ('[dir=rtl] .nav-page .bi-arrow-left-short::before',
                            '[dir=rtl] .nav-page .bi-arrow-right-short::before',
                            '.sidebar-item-toggle[aria-expanded=false] .bi-chevron-right',
                            '[dir=rtl] .breadcrumb-item + .breadcrumb-item::before'):
                    self.assertIn(sel, head)
                # code stays left to right, in the pages and the decks
                self.assertIn('[dir=rtl] div.sourceCode, [dir=rtl] pre, [dir=rtl] .cell-output '
                              '{ direction: ltr; text-align: left; }', head)
                self.assertIn('[dir=rtl] .reveal pre { direction: ltr;', i18n.RTL_DECK_CSS)
                # the desktop logo box moves to the right edge
                self.assertIn('[dir=rtl] body.nav-sidebar #quarto-sidebar .sidebar-header '
                              '{ left: auto !important; right: 0 !important;', head)
                # every selector is scoped to right-to-left pages (including
                # those inside the desktop @media block)
                for group in re.findall(r'([^{}]+)\{[^{}]*\}', i18n.RTL_HTML_CSS):
                    for sel in group.split(','):
                        self.assertTrue(sel.strip().startswith('[dir=rtl] '), sel)
                self.assertEqual(head.count('<style>'), 1)
                self.assertIn(i18n.RTL_DECK_CSS, gen_slides._localized_deck_css())

    def test_references_title(self):
        with tempfile.TemporaryDirectory() as tmp:
            with Env(D2L_LANG='ar', D2L_LOCALE_FILE=str(arabic_file(
                    tmp, 'pdf.references: المراجع\n'))):
                self.assertEqual(i18n.references_page(),
                                 '# المراجع {.unnumbered}\n\n::: {#refs}\n:::\n')

    def test_broken_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            for extra, lang in (('dir: ltr\n', 'ar'), ('fonts.pdf.cjk: Noto Serif CJK JP\n', 'ar'),
                                ('', 'de'), ('fonts.pdf.arabic: ""\n', 'ar')):
                p = Path(tmp) / f'{lang}.yml'
                p.write_text(ARABIC + extra, encoding='utf-8')
                with Env(D2L_LANG=lang, D2L_LOCALE_FILE=str(p)):
                    with self.assertRaises(SystemExit, msg=extra):
                        i18n.pdf_engine()
                self.assertTrue(i18n.check_file(p), extra)
            self.assertEqual(i18n.check_file(arabic_file(tmp)), [])

    def test_book_preamble(self):
        import rtl
        tex = rtl.book_preamble(self.cfg(), LATIN)
        for line in ('\\usepackage[bidi=basic,layout=tabular.lists.graphics.captions,'
                     'provide=*]{babel}\n',
                     '\\babelprovide[main,import,onchar=ids fonts]{arabic}\n',
                     '\\babelfont{rm}[Path=static/fonts/,Extension=.ttf,UprightFont=*-Regular,'
                     'BoldFont=*-Bold,RawFeature={fallback=d2lfb}]{SourceSerif4}\n',
                     '\\babelfont[arabic]{rm}[Path=/f/,BoldFont=Naskh-Bold.ttf,'
                     'Renderer=HarfBuzz,RawFeature={fallback=d2lfbrm}]{Naskh-Regular.ttf}\n',
                     '\\setmathrm[Path=static/fonts/,Extension=.ttf,UprightFont=*-Regular,'
                     'BoldFont=*-Bold]{SourceSerif4}\n',
                     '\\AtBeginEnvironment{Shaded}{\\selectlanguage{english}}\n',
                     # the book's Latin runs switch the font too
                     '\\babelprovide[import,onchar=ids fonts,hyphenrules=nohyphenation]{english}\n',
                     # \\texttt keeps its plain meaning in math
                     '\\renewcommand{\\texttt}[1]{\\ifmmode\\dtlrtltexttt{#1}\\else'
                     '\\foreignlanguage{english}{\\dtlrtltexttt{#1}}\\fi}\n'):
            self.assertIn(line, tex)
        self.assertNotIn('XeTeX', tex)
        # equation numbers on the left of the right-to-left page
        self.assertIn('\\csname tagsleft@true\\endcsname\n', tex)
        # TeX reads \directlua's argument first: no comment, parameter or
        # active characters, no control sequences; chains never empty
        for tex in (tex, rtl.beamer_preamble(self.cfg())):
            lua = tex[tex.index('\\directlua{') + len('\\directlua{'):]
            lua = lua[:lua.index('\n}\n')]
            for ch in '#%~\\':
                self.assertNotIn(ch, lua)
            self.assertIn("'lmsans10-regular.otf'", lua)

    def test_beamer_preamble(self):
        import rtl
        tex = rtl.beamer_preamble(self.cfg())
        # Under LuaTeX 1.17 / babel 24.1 the book's settings stopped one deck
        # in five (node-list errors in list items and table cells with inline
        # math). Latin runs switch the language only and take their glyphs
        # from the Arabic fonts' fallback chains (a bold chain for the bold
        # shape); node mode, not HarfBuzz; the sans for \\rmfamily.
        self.assertIn('\\babelprovide[import,onchar=ids,hyphenrules=nohyphenation]{english}\n',
                      tex)
        self.assertNotIn('HarfBuzz', tex)
        self.assertNotIn('Naskh', tex)
        feats = ('UprightFeatures={RawFeature={fallback=d2lfbsf}},'
                 'BoldFeatures={RawFeature={fallback=d2lfbsfbf}}')
        self.assertIn('\\IfFileExists{/f/Sans-Regular.ttf}%\n', tex)
        self.assertIn('{\\babelfont[arabic]{rm}[' + feats + ']{Noto Sans Arabic}}\n',
                      tex)                                     # elsewhere: by name
        self.assertIn("add_fallback('d2lfbsfbf', chain({'SourceSans3-Bold.ttf'", tex)
        self.assertIn('\\renewcommand{\\texttt}[1]{\\ifmmode\\dtlrtltexttt{#1}\\else', tex)
        self.assertIn('\\AtBeginEnvironment{Output}{\\selectlanguage{english}}\n', tex)

    def test_beamer_arabic_scale(self):
        import rtl
        sans = rtl.resolve('Noto Sans Arabic')
        if not sans or not rtl.LATIN_SANS.exists():
            self.skipTest('Noto Sans Arabic or static/fonts/SourceSans3 missing')
        # alef 0.714 em against Source Sans 3's capitals 0.660 em
        self.assertEqual(rtl.match_scale(Path(sans['dir']) / sans['upright']), 0.92)
        self.assertIsNone(rtl.match_scale(rtl.LATIN_SANS, rtl.LATIN_SANS))
        self.assertIsNone(rtl.match_scale('/nonexistent.ttf'))
        cfg = dict(self.cfg(), files={'Noto Naskh Arabic': FONT_FILES['Noto Naskh Arabic'],
                                      'Noto Sans Arabic': sans})
        tex = rtl.beamer_preamble(cfg)
        # rm (the sans, in the decks), sf and tt, each by file and by name
        self.assertEqual(tex.count('Scale=0.92,UprightFeatures='), 6)
        self.assertNotIn('Scale=0.92', rtl.book_preamble(cfg, LATIN))

    def test_luatex_preamble(self):
        import rtl
        text = (REPO / 'static' / 'd2l-preamble.tex').read_text(encoding='utf-8')
        out = rtl.luatex_preamble(text)
        self.assertNotIn('XeTeX', out.replace('% (XeTeX font fallback', ''))
        self.assertIn('\\usepackage{fvextra}', out)
        with self.assertRaises(ValueError):
            rtl.luatex_preamble('\\usepackage{fvextra}\n')

    def test_pptx(self):
        import rtl
        x = ('<a:p><a:pPr lvl="0" /><a:r><a:t>سبب </a:t></a:r><a:r><a:t>inv(X)</a:t></a:r></a:p>'
             '<a:p><a:pPr marL="0"><a:buNone /></a:pPr><a:r><a:t>X = 1</a:t></a:r></a:p>'
             '<a:p><a:r><a:t>مثال</a:t></a:r></a:p>'
             '<a:p><a:pPr algn="ctr"/><a:r><a:t>مثال</a:t></a:r></a:p>')
        out = rtl.rtl_pptx_xml(x)
        self.assertEqual(out, x.replace('<a:pPr lvl="0" />', '<a:pPr lvl="0" rtl="1" algn="r"/>')
                         .replace('<a:p><a:r><a:t>مثال', '<a:p><a:pPr rtl="1" algn="r"/><a:r><a:t>مثال')
                         .replace('<a:pPr algn="ctr"/>', '<a:pPr algn="ctr" rtl="1"/>'))
        self.assertEqual(rtl.rtl_pptx_xml(out), out)

    def test_pptx_code_ltr(self):
        import rtl
        mono = '<a:rPr sz="1000"><a:latin typeface="Consolas" /></a:rPr>'
        lre, pdf = '‪', '‬'
        x = ('<p:txBody>'
             # inline code in Arabic text: embedded left to right, code font for digits
             '<a:p><a:pPr lvl="0"/><a:r><a:rPr /><a:t>بالشكل </a:t></a:r>'
             f'<a:r>{mono}<a:t>(256, 1, 28)</a:t></a:r></a:p>'
             # a list item of inline code only: joins the right-to-left list
             '<a:p><a:pPr lvl="0"><a:buAutoNum type="arabicPeriod" /></a:pPr>'
             f'<a:r>{mono}<a:t>x[:64, ::2]</a:t></a:r></a:p>'
             # a code block (code font only, no bullet) stays, Arabic comment or not
             '<a:p><a:pPr marL="0"><a:lnSpc><a:spcPts val="1062"/></a:lnSpc><a:buNone /></a:pPr>'
             f'<a:r>{mono}<a:t>y = f(x)  # تعليق</a:t></a:r></a:p>'
             # display math and an empty paragraph stay
             '<a:p><a:pPr><a:buNone /></a:pPr><a14:m><m:oMathPara><m:r><m:t>x</m:t></m:r>'
             '</m:oMathPara></a14:m></a:p><a:p><a:pPr lvl="0"/></a:p>'
             '</p:txBody>'
             # a body without right-to-left text stays
             f'<a:tc><a:txBody><a:p><a:r>{mono}<a:t>f(1)</a:t></a:r></a:p></a:txBody></a:tc>')
        out = rtl.rtl_pptx_xml(x)
        paras, before = rtl.PARA.findall(out), rtl.PARA.findall(x)
        self.assertIn('<a:latin typeface="Consolas" /><a:cs typeface="Consolas" /></a:rPr>'
                      f'<a:t>{lre}(256, 1, 28){pdf}</a:t>', paras[0])
        self.assertIn('<a:pPr lvl="0" rtl="1" algn="r"/>', paras[0])
        self.assertIn('rtl="1"', paras[1])
        self.assertIn(f'<a:t>{lre}x[:64, ::2]{pdf}</a:t>', paras[1])
        for i in (2, 3, 4, 5):
            self.assertEqual(paras[i], before[i])
        self.assertEqual(rtl.rtl_pptx_xml(out), out)
        latin = x.replace('بالشكل', 'shape').replace('تعليق', 'note')
        self.assertEqual(rtl.rtl_pptx_xml(latin), latin)        # no right-to-left text

    def test_pptx_fallback_follows_choice(self):
        import rtl
        # an inline-math list item turns; a display equation, plain text in
        # the Fallback, stays as its Choice counterpart does
        choice = ('<mc:Choice Requires="a14"><p:txBody>'
                  '<a:p><a:r><a:t>نص</a:t></a:r></a:p>'
                  '<a:p><a:pPr lvl="1" /><a14:m><m:oMath><m:r><m:t>x=1</m:t></m:r></m:oMath></a14:m></a:p>'
                  '<a:p><a:pPr lvl="0" /><a14:m><m:oMathPara><m:r><m:t>y=2</m:t></m:r>'
                  '</m:oMathPara></a14:m></a:p></p:txBody></mc:Choice>')
        fallback = ('<mc:Fallback><p:txBody><a:p><a:r><a:t>نص</a:t></a:r></a:p>'
                    '<a:p><a:pPr lvl="1" /><a:r><a:rPr/><a:t>x=1</a:t></a:r></a:p>'
                    '<a:p><a:pPr lvl="0" /><a:r><a:rPr/><a:t>y=2</a:t></a:r></a:p>'
                    '</p:txBody></mc:Fallback>')
        out = rtl.rtl_pptx_xml(f'<mc:AlternateContent>{choice}{fallback}</mc:AlternateContent>')
        cut = out.index('<mc:Fallback>')
        ch, fb = rtl.PARA.findall(out[:cut]), rtl.PARA.findall(out[cut:])
        self.assertIn('rtl="1"', ch[1])
        self.assertNotIn('rtl="1"', ch[2])
        self.assertIn('<a:pPr lvl="1" rtl="1" algn="r"/>', fb[1])
        self.assertIn('<a:t>‪x=1‬</a:t>', fb[1])
        self.assertEqual(fb[2], rtl.PARA.findall(fallback)[2])

    def test_gen_pdf(self):
        import rtl
        if not (rtl.resolve('Noto Naskh Arabic') and rtl.resolve('Noto Sans Arabic')):
            self.skipTest('Noto Naskh/Sans Arabic not installed')
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, 'D2L_LANG': 'ar', 'D2L_LOCALE_FILE': str(arabic_file(tmp))}
            code = ('import sys; from pathlib import Path; sys.path.insert(0, %r)\n'
                    'import gen_pdf\n'
                    'gen_pdf._write_quarto_yml(Path(%r), "pytorch", [])\n'
                    % (str(TOOLS), tmp))
            r = subprocess.run([sys.executable, '-c', code], env=env,
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            yml = (Path(tmp) / '_quarto.yml').read_text(encoding='utf-8')
            self.assertIn('    pdf-engine: lualatex\n', yml)
            for gone in ('mainfont', 'sansfont', 'monofont', '    dir:', '    lang:',
                         'static/d2l-preamble.tex'):
                self.assertNotIn(gone, yml)
            self.assertIn('    include-in-header:\n      - static/d2l-rtl-preamble.tex\n'
                          '      - static/d2l-preamble-luatex.tex\n'
                          '      - static/d2l-i18n-preamble.tex\n', yml)
            self.assertIn('language:\n  crossref-fig-title: "الشكل"\n', yml)
            static = Path(tmp) / 'static'
            pre = (static / 'd2l-rtl-preamble.tex').read_text(encoding='utf-8')
            self.assertIn('{SourceSerif4}\n', pre)
            self.assertIn('\\babelfont[arabic]{rm}[Path=', pre)
            self.assertIn('\\setlocalecaption{arabic}{figure}{الشكل}\n', pre)
            self.assertIn('\\AddToHook{begindocument/end}{\\csname captionsarabic\\endcsname}\n',
                          pre)
            self.assertNotIn('\\XeTeXinterchartokenstate',
                             (static / 'd2l-preamble-luatex.tex').read_text(encoding='utf-8'))


class VersionPage(unittest.TestCase):
    def test_space_after_small(self):
        import build_date
        with Env():
            self.assertIn('\\noindent{\\small\\textit{', build_date.version_page_tex())
        with tempfile.TemporaryDirectory() as tmp:
            with Env(D2L_LANG='ar', D2L_LOCALE_FILE=str(arabic_file(
                    tmp, 'pdf.version: "كتاب {book}، الإصدار {date}."\n'))):
                # under LuaTeX "\smallكتاب" would be one undefined control sequence
                self.assertIn('\\noindent{\\small كتاب \\textit{', build_date.version_page_tex())


class PptxScripts(unittest.TestCase):
    """The PowerPoint fit (tools/pptx_fit.py) for CJK and Arabic-script text."""

    def setUp(self):
        import pptx_fit
        self.f = pptx_fit

    def test_latin_unchanged(self):
        f = self.f
        with Env():
            self.assertEqual(f.text_width('Linear algebra', 20),
                             f._font('Carlito-Regular.ttf', 20).getlength('Linear algebra') / 10)
            self.assertEqual(f.line_height([('Linear', False), ('algebra', True)]), f.LINE)
            self.assertEqual(f._pieces('torch.Tensor'), ['torch.Tensor'])
            self.assertEqual(f.mono_width('x = 1', 10), 5 * f.MONO_EM * 10)
            self.assertIsNone(f.locale_font('ea'))
            theme = ('<a:minorFont><a:latin typeface="Arial"/><a:ea typeface=""/>'
                     '<a:cs typeface=""/></a:minorFont>')
            self.assertEqual(f._restyle_theme(theme), theme.replace('Arial', 'Calibri'))
            p = '<a:p><a:pPr lvl="0" /><a:r><a:t>Linear algebra</a:t></a:r></a:p>'
            self.assertEqual(f._pitch(p, 20), p)

    def test_cjk(self):
        f = self.f
        # a CJK character is about 1 em wide (Carlito measures half that)
        self.assertGreater(f.text_width('線形代数', 20), 4 * 20 * 0.95)
        self.assertEqual(f._pieces('テンソルtorch.Tensorの'),
                         ['テ', 'ン', 'ソ', 'ル', 'torch.Tensor', 'の'])
        # no spaces, yet the line breaks between characters
        self.assertEqual(f.wrap_lines([('線形代数' * 5, False)], 200, 20), 2)
        self.assertEqual(f.line_height([('線形代数', False)]), f.LINE_WIDE)
        # Korean wraps at spaces: a Hangul word stays whole, 1 em a character
        self.assertEqual(f._pieces('선형대수'), ['선형대수'])
        self.assertGreater(f.text_width('선형대수', 20), 4 * 20 * 0.9)
        # Korean wraps at spaces: a Hangul word stays whole, 1 em a character
        self.assertEqual(f._pieces('선형대수'), ['선형대수'])
        self.assertGreater(f.text_width('선형대수', 20), 4 * 20 * 0.9)
        self.assertGreater(f.mono_width('x = 1  # 行列', 10), 12 * f.MONO_EM * 10)

    def test_pitch(self):
        f = self.f
        self.assertEqual(
            f._set_pitch('<a:p><a:pPr lvl="0" /><a:r><a:t>x</a:t></a:r></a:p>', 25),
            '<a:p><a:pPr lvl="0"><a:lnSpc><a:spcPts val="2500"/></a:lnSpc></a:pPr>'
            '<a:r><a:t>x</a:t></a:r></a:p>')
        self.assertEqual(
            f._set_pitch('<a:p><a:pPr marL="0"><a:buNone /></a:pPr><a:r/></a:p>', 25),
            '<a:p><a:pPr marL="0"><a:lnSpc><a:spcPts val="2500"/></a:lnSpc>'
            '<a:buNone /></a:pPr><a:r/></a:p>')
        p = f._set_pitch('<a:p><a:r><a:t>x</a:t></a:r></a:p>', 25)
        self.assertEqual(p, '<a:p><a:pPr><a:lnSpc><a:spcPts val="2500"/></a:lnSpc></a:pPr>'
                            '<a:r><a:t>x</a:t></a:r></a:p>')
        self.assertEqual(f._set_pitch(p, 30), p)
        ar = '<a:p><a:r><a:t>الجبر الخطي</a:t></a:r></a:p>'
        self.assertIn(f'<a:spcPts val="{int(round(f.LINE_RTL * 20 * 100))}"/>',
                      f._pitch(ar, 20))

    def test_theme_fonts(self):
        f = self.f
        theme = ('<a:majorFont><a:latin typeface="Arial"/><a:ea typeface=""/>'
                 '<a:cs typeface=""/></a:majorFont><a:minorFont><a:latin typeface="Arial"/>'
                 '<a:ea typeface=""/><a:cs typeface=""/></a:minorFont>')
        with tempfile.TemporaryDirectory() as tmp:
            with Env(D2L_LANG='ja', D2L_LOCALE_FILE=str(pseudo_file(tmp))):
                out = f._restyle_theme(theme)
                self.assertEqual(out.count('<a:ea typeface="Noto Serif CJK JP"/>'), 2)
                self.assertEqual(out.count('<a:cs typeface=""/>'), 2)
            with Env(D2L_LANG='ar', D2L_LOCALE_FILE=str(arabic_file(tmp))):
                out = f._restyle_theme(theme)
                self.assertEqual(out.count('<a:cs typeface="Noto Sans Arabic"/>'), 2)
                self.assertEqual(f.line_height([('الجبر', False)]), f.LINE_RTL)


if __name__ == '__main__':
    unittest.main(verbosity=1)
