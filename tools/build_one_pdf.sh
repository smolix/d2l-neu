#!/usr/bin/env bash
# Build one framework's PDF from generated _pdf/<fw>/ sources.
#
# Extracted verbatim (behavior-preserving) from the Makefile PDF_RULE so the
# recipe no longer needs the quadruple-$ escaping that a define/$(eval) template
# forces. Run from the project root:
#
#   QUARTO=/abs/path/to/quarto tools/build_one_pdf.sh <framework>
#
# Produces _pdf/<fw>/_pdf/Dive-into-Deep-Learning-<fw>.pdf and copies it to
# _book/pdf/.
#
# Control flow is deliberate (no blanket `set -e`), but the two steps whose
# failure produces a WRONG book — quarto's LaTeX generation and the final PDF
# publish — hard-fail with explicit checks. A 2026-08-02 /tmp-full incident
# showed why: quarto crashed mid-write, this script compiled the truncated
# .tex it left behind, and a plausible-looking half-book PDF sailed through
# `check_book_artifacts.py`'s byte-size floor. The backstop now also checks
# page counts, but the first line of defense is failing here, at the source.

fw="$1"
[ -n "$fw" ] || { echo "usage: build_one_pdf.sh <framework>" >&2; exit 2; }
root="$(pwd)"
quarto="${QUARTO:-$root/.venv-build/bin/quarto}"
# xelatex, or lualatex for an Arabic-script locale (fonts.pdf.arabic; tools/rtl.py)
engine="$(python3 tools/i18n.py pdf-engine)" || exit 1

# Inject from the committed store (outputs/), falling back to _notebooks/ —
# the same guard as the HTML recipe. Testing only for _notebooks/ skipped the
# injection on a fresh clone, which has the store but no executed notebooks.
if [ -d outputs ] || [ -d _notebooks ]; then
	echo "Injecting notebook outputs for $fw..."
	# Per-framework image dir: chapters without this framework's tab fall back
	# to another framework's outputs, so a shared img/outputs/ had concurrent
	# PDF renders converting the SAME *.svg; Quarto's convert_svg then read a
	# half-written .pdf from the other session and failed its assert
	# (main.lua:7348). A private tree makes the four renders independent.
	python3 tools/inject_outputs.py pdf --framework "$fw" --pdf-dir "_pdf/$fw" \
		--img-dir "_pdf/$fw/img/outputs"
fi

# Pre-convert every SVG → PDF (Quarto shells rsvg-convert per figure); only
# reconvert when the SVG is newer than its PDF.
count=0
for svg in "_pdf/$fw"/img/*.svg; do
	[ -f "$svg" ] || continue
	pdf="${svg%.svg}.pdf"
	if [ ! -f "$pdf" ] || [ "$svg" -nt "$pdf" ]; then
		rsvg-convert -f pdf -o "$pdf" "$svg" 2>/dev/null && count=$((count + 1))
	fi
done
[ "$count" -gt 0 ] && echo "Converted $count SVGs to PDF" || true

# Render LaTeX ONLY — skip quarto's ~2 discarded xelatex passes (we compile the
# fix_latex-patched .tex ourselves below). `quarto --to latex` writes the book to
# _pdf/<fw>/_pdf/book-latex/Dive-into-Deep-Learning.tex with image paths relative
# to the PROJECT ROOT (chapter_x/../img/...), so copy it up to _pdf/<fw>/ and
# compile there (where chapter_*/ + img/ live).
cd "_pdf/$fw" && "$quarto" render --to latex
quarto_rc=$?
cd "$root"
if [ "$quarto_rc" -ne 0 ]; then
	echo "ERROR: quarto render --to latex failed for $fw (rc=$quarto_rc);" >&2
	echo "       refusing to compile a possibly truncated .tex. Check disk" >&2
	echo "       space on /tmp (quarto sessions live there) and the log." >&2
	exit 1
fi

src_tex="$(find "_pdf/$fw" -name Dive-into-Deep-Learning.tex -path '*book-latex*' -print -quit 2>/dev/null)"
[ -n "$src_tex" ] || src_tex="$(find "_pdf/$fw" -name Dive-into-Deep-Learning.tex -printf '%T@ %p\n' 2>/dev/null | sort -rn | head -1 | cut -d' ' -f2-)"
[ -n "$src_tex" ] || { echo "ERROR: quarto --to latex produced no Dive-into-Deep-Learning.tex under _pdf/$fw"; exit 1; }
cp -f "$src_tex" "_pdf/$fw/Dive-into-Deep-Learning.tex"
python3 tools/fix_latex.py "_pdf/$fw/Dive-into-Deep-Learning.tex"

# Remove any prior run's published PDF first, so the post-compile existence
# check below proves THIS run produced one (a stale file must not stand in).
rm -f "_pdf/$fw/_pdf/Dive-into-Deep-Learning-$fw.pdf"
cd "_pdf/$fw"
"$engine" -interaction=nonstopmode Dive-into-Deep-Learning.tex > /dev/null 2>&1
"$engine" -interaction=nonstopmode Dive-into-Deep-Learning.tex > /dev/null 2>&1
"$engine" -interaction=nonstopmode Dive-into-Deep-Learning.tex > /dev/null 2>&1
cd "$root"

# Publish the fix_latex-patched PDF (hierarchical chapter/section numbering) —
# NOT quarto's own pre-fix compile under _pdf/<fw>/_pdf/.
if [ -f "_pdf/$fw/Dive-into-Deep-Learning.pdf" ]; then
	mkdir -p "_pdf/$fw/_pdf"
	mv -f "_pdf/$fw/Dive-into-Deep-Learning.pdf" "_pdf/$fw/_pdf/Dive-into-Deep-Learning-$fw.pdf"
fi
if [ ! -f "_pdf/$fw/_pdf/Dive-into-Deep-Learning-$fw.pdf" ]; then
	echo "ERROR: $engine produced no PDF for $fw — see _pdf/$fw/Dive-into-Deep-Learning.log" >&2
	exit 1
fi
mkdir -p _book/pdf
cp "_pdf/$fw/_pdf/Dive-into-Deep-Learning-$fw.pdf" _book/pdf/
