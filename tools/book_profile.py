#!/usr/bin/env python3
"""Book profiles: which edition of the book a build renders.

Two profiles share one source tree (docs/build-system.md §4.1a):

* ``release`` (the default): what d2l.ai, the PDFs, ``make deploy`` and the
  translations build. Until the new Language Models part is ready, its slot
  holds the first-edition chapters *Natural Language Processing: Pretraining*
  and *Applications*, numbered 18 and 19; Image Models is 20, the math
  appendix 21-26, Tools 27 and the Attic 28-30.
* ``staging``: the work-in-progress book on d2l.smola.org, with the new
  Language Models part (chapters 18-31) and the later chapters numbered
  from there (Image Models 32, ...).

Only the Language Models slot of the table of contents differs. Quarto's own
profiles cannot express that: a profile file's ``book.chapters`` list is
*concatenated* with the base list, not substituted for it, and d2l-localization
reads the book structure from ``_quarto.yml`` alone. So ``_quarto.yml`` holds
both variants of the slot between marker lines, the inactive one commented
out::

    # @profile release
    - part: chapter_language-models/index.qmd
      chapters: ...
    # @profile staging
    #- part: chapter_language-models/index.qmd
    #  chapters: ...
    # @profile end

``apply(profile)`` toggles the comments in place; the committed file is always
in the release state (``check`` verifies it, and every ``make`` run without
``PROFILE=staging`` restores it). The numbering for each profile is in
``tools/d2l_preprocess.py`` (``CHAPTER_NUMBERING_BY_PROFILE``).

The active profile is ``$D2L_PROFILE`` when set (the Makefile exports it from
``PROFILE``), otherwise the state ``_quarto.yml`` is in, so a tool run by hand
always agrees with the table of contents on disk. Quarto sees the same name as
``QUARTO_PROFILE``, which page sources use for profile-specific prose:
``::: {.content-visible when-profile="staging"}``.

Usage::

    python3 tools/book_profile.py current        # print the active profile
    python3 tools/book_profile.py apply staging  # switch _quarto.yml
    python3 tools/book_profile.py check          # fail unless _quarto.yml is release
"""

import os
import re
import sys
from pathlib import Path

PROFILES = ('release', 'staging')
DEFAULT = 'release'
ENV = 'D2L_PROFILE'

ROOT = Path(__file__).resolve().parent.parent
QUARTO_YML = ROOT / '_quarto.yml'

_MARK = re.compile(r'^(?P<indent>[ \t]*)# @profile (?P<name>[\w-]+)[ \t]*$')


class ProfileError(Exception):
    pass


def _sections(lines):
    """[(start, end, indent, {profile: (first, last)})] for each marked block.

    `start`/`end` are the indices of the first `# @profile <name>` line and of
    the `# @profile end` line; each profile's content is lines[first:last].
    """
    blocks, i = [], 0
    while i < len(lines):
        m = _MARK.match(lines[i])
        if not m or m.group('name') == 'end':
            if m:
                raise ProfileError(f'_quarto.yml:{i + 1}: "# @profile end" '
                                   f'without a block')
            i += 1
            continue
        start, indent, spans = i, m.group('indent'), {}
        name, first = m.group('name'), i + 1
        j = i + 1
        while True:
            if j >= len(lines):
                raise ProfileError(f'_quarto.yml:{start + 1}: profile block '
                                   f'has no "# @profile end"')
            mj = _MARK.match(lines[j])
            if mj:
                if mj.group('indent') != indent:
                    raise ProfileError(f'_quarto.yml:{j + 1}: marker indent '
                                       f'differs from line {start + 1}')
                spans[name] = (first, j)
                if mj.group('name') == 'end':
                    break
                name, first = mj.group('name'), j + 1
                if name in spans:
                    raise ProfileError(f'_quarto.yml:{j + 1}: profile {name} '
                                       f'twice in one block')
            j += 1
        unknown = set(spans) - set(PROFILES)
        if unknown:
            raise ProfileError(f'_quarto.yml:{start + 1}: unknown profile(s) '
                               f'{sorted(unknown)}')
        blocks.append((start, j, indent, spans))
        i = j + 1
    return blocks


def _is_off(line, indent):
    return line.startswith(indent + '#')


def _state(text):
    """The profile whose blocks are active, or None (no blocks / mixed)."""
    lines = text.split('\n')
    active = set()
    for _, _, indent, spans in _sections(lines):
        for name, (a, b) in spans.items():
            body = [ln for ln in lines[a:b] if ln.strip()]
            if body and not any(_is_off(ln, indent) for ln in body):
                active.add(name)
    if len(active) == 1:
        return active.pop()
    if not active:
        return None
    raise ProfileError(f'_quarto.yml: blocks of several profiles are active '
                       f'({sorted(active)}); run tools/book_profile.py apply')


def render(text, profile):
    """`text` with `profile`'s blocks active and every other block off."""
    if profile not in PROFILES:
        raise ProfileError(f'unknown profile {profile!r} '
                           f'(one of {", ".join(PROFILES)})')
    lines = text.split('\n')
    for _, _, indent, spans in _sections(lines):
        for name, (a, b) in spans.items():
            for k in range(a, b):
                ln = lines[k]
                if not ln.strip():
                    continue
                if not ln.startswith(indent):
                    raise ProfileError(f'_quarto.yml:{k + 1}: line is indented '
                                       f'less than its profile marker')
                off = _is_off(ln, indent)
                if name == profile and off:
                    lines[k] = indent + ln[len(indent) + 1:]
                elif name != profile and not off:
                    lines[k] = indent + '#' + ln[len(indent):]
    return '\n'.join(lines)


def applied(path=QUARTO_YML):
    """The profile `_quarto.yml` is in (release when it has no blocks)."""
    try:
        text = Path(path).read_text(encoding='utf-8')
    except FileNotFoundError:
        return DEFAULT
    return _state(text) or DEFAULT


def current():
    """The active profile: $D2L_PROFILE, else the state of _quarto.yml."""
    env = os.environ.get(ENV, '').strip()
    if env:
        if env not in PROFILES:
            raise ProfileError(f'{ENV}={env!r} is not a profile '
                               f'(one of {", ".join(PROFILES)})')
        return env
    return applied()


def apply(profile, path=QUARTO_YML):
    """Switch `_quarto.yml` to `profile`; True if the file changed.

    The file is rewritten only when its content changes, so an unchanged
    profile keeps its mtime and triggers no re-render.
    """
    path = Path(path)
    old = path.read_text(encoding='utf-8')
    new = render(old, profile)
    if new == old:
        return False
    tmp = path.with_name(path.name + '.profile-tmp')
    tmp.write_text(new, encoding='utf-8')
    os.replace(tmp, path)
    return True


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0
    cmd = argv[0]
    try:
        if cmd == 'current':
            print(current())
        elif cmd == 'apply' and len(argv) == 2:
            if apply(argv[1]):
                print(f'_quarto.yml: switched to the {argv[1]} profile')
        elif cmd == 'check':
            state = applied()
            if state != DEFAULT:
                print(f'ERROR: _quarto.yml is in the {state} profile; the '
                      f'committed file must be {DEFAULT} (run '
                      f'`python3 tools/book_profile.py apply {DEFAULT}`)',
                      file=sys.stderr)
                return 1
            print(f'_quarto.yml: {state} profile')
        else:
            print(f'usage: book_profile.py current | apply <{"|".join(PROFILES)}>'
                  f' | check', file=sys.stderr)
            return 2
    except ProfileError as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
