#!/usr/bin/env python3
"""CPU tests of the two book profiles (tools/book_profile.py).

    python3 tools/test_book_profile.py
"""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))

import book_profile  # noqa: E402
import d2l_preprocess as dp  # noqa: E402


def toc_order(text):
    """Chapter pages of a _quarto.yml text, active lines only."""
    toc = '\n'.join(line for line in text.split('\n')
                    if not line.lstrip().startswith('#'))
    return re.findall(r'- (?:part: )?(chapter_[\w-]+/[\w.-]+)\.qmd', toc)


class TestBookProfile(unittest.TestCase):
    def setUp(self):
        self.text = (ROOT / '_quarto.yml').read_text(encoding='utf-8')

    def test_committed_file_is_release(self):
        self.assertEqual(book_profile._state(self.text), 'release')

    def test_round_trip(self):
        staging = book_profile.render(self.text, 'staging')
        self.assertNotEqual(staging, self.text)
        self.assertEqual(book_profile._state(staging), 'staging')
        self.assertEqual(book_profile.render(staging, 'release'), self.text)
        self.assertEqual(book_profile.render(self.text, 'release'), self.text)

    def test_toc_matches_numbering(self):
        # gen_pdf.py / fix_latex.py pair the PDF's chapters with the map by
        # position: dict order must equal the profile's _quarto.yml order.
        for profile in book_profile.PROFILES:
            text = book_profile.render(self.text, profile)
            numbering = dp.CHAPTER_NUMBERING_BY_PROFILE[profile]
            want = [rel[:-3] for rel in numbering
                    if rel != 'chapter_references/zreferences.md']
            self.assertEqual(toc_order(text), want, profile)

    def test_release_numbers(self):
        # Ruled 2026-12-02: NLP Pretraining 18, Applications 19, Image Models
        # 20, math 21-26, Tools 27, Attic 28-30.
        rel = dp.RELEASE_NUMBERING
        chap = {k.split('/')[0]: v[0] for k, v in rel.items()
                if v and len(v) == 1}
        self.assertEqual(chap['chapter_natural-language-processing-pretraining'], 18)
        self.assertEqual(chap['chapter_natural-language-processing-applications'], 19)
        self.assertEqual(chap['chapter_computer-vision'], 20)
        self.assertEqual(chap['chapter_mdl-linear-algebra'], 21)
        self.assertEqual(chap['chapter_mdl-dynamics'], 26)
        self.assertEqual(chap['chapter_appendix-tools-for-deep-learning'], 27)
        self.assertEqual(chap['chapter_gaussian-processes'], 28)
        self.assertEqual(chap['chapter_recommender-systems'], 30)
        self.assertFalse(any(k.startswith('chapter_lm-') for k in rel))
        stg = dp.STAGING_NUMBERING
        self.assertEqual(stg['chapter_computer-vision/index.md'], [32])
        self.assertFalse(any(k.startswith('chapter_natural-language')
                             for k in stg))

    def test_library_order_covers_both(self):
        files = set(dp.ALL_CHAPTER_FILES)
        for numbering in dp.CHAPTER_NUMBERING_BY_PROFILE.values():
            self.assertTrue(set(numbering) <= files)
        order = dp.ALL_CHAPTER_FILES
        legacy = order.index('chapter_natural-language-processing-pretraining/index.md')
        lm = order.index('chapter_lm-pretrained/index.md')
        # The Language Models copy of a symbol both define wins (last writer).
        self.assertLess(legacy, lm)

    def test_index_profile_blocks(self):
        src = (ROOT / 'index.md').read_text(encoding='utf-8')
        rel = dp.apply_index_profile(src, 'release', dp.RELEASE_NUMBERING)
        stg = dp.apply_index_profile(src, 'staging', dp.STAGING_NUMBERING)
        for text in (rel, stg):
            self.assertNotIn('@profile', text)
            self.assertNotIn('@@chapters', text)
        lm_card = 'Dive-into-Deep-Learning-language-models-pytorch.pdf"><img'
        self.assertNotIn(lm_card, rel)
        self.assertIn(lm_card, stg)
        self.assertIn('Chapters 21&ndash;26', rel)
        self.assertIn('Chapters 33&ndash;38', stg)


if __name__ == '__main__':
    unittest.main()
