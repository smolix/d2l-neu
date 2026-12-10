#!/usr/bin/env python3
"""Generate the short worked solutions of sec_lm_continued_pretraining (21.4).

Recipe 2's mix (tools/build_pretraining_data.py, TRACES['mix']) holds 40% of
its 84M tokens in short chain-of-thought solutions. Author ruling 2026-12-09:
they are no longer NuminaMath-CoT's (solutions rewritten by GPT-4o) but
generated here by an Apache-2.0 teacher on human-written problems with known
answers, keeping only solutions whose final answer matches the reference
(rejection sampling). This script writes the raw solutions and collects
the usable ones into one file, which the builder reads (hosted as
lm-cpt-short-qwen3-8b-v1) and wraps as NuminaMath-CoT's solutions were
("<think> {solution}\\n</think>\\n\\n$\\boxed{X}$", wrap_messages); the
teacher's text is kept verbatim (markdown headings and all).

Problems (training splits only; pinned revisions; licences from the cards):
  * gsm8k: openai/gsm8k @740312ad (MIT), config main, split train (7,473
    problems); reference = the number after '####' (commas removed).
  * math: EleutherAI/hendrycks_math @21a56338 (MIT; Hendrycks et al. 2021),
    all seven subject configs, split train (7,500 problems); reference = the
    content of the last \\boxed{} of the human solution; meta keeps level and
    type. Problems whose solution has no closed box are dropped ('no_box'),
    and those whose solution boxes an answer the MATH equivalence does not
    equate with the last box ('multi_ref': the last box would be a partial
    reference).
  * aqua: deepmind/aqua_rat @33301c6a (Apache-2.0; Ling et al. 2017),
    config raw, split train (97,467 items, many duplicates). Kept only when
    the correct option, after its letter, a currency prefix ($, Rs., INR,
    the pound, euro and rupee signs) and unit words are stripped, is one
    plain number (integer, decimal, a leading '.' kept, or a/b); any other
    prefix ('less than', 'a loss of', 'divisible by') or a qualifying
    suffix ('% loss', '3 pm') drops it ('option');
    the question is shown without the options, so questions that point at
    them ("which of the following", ...) are dropped ('refers_options');
    reference = that number.
  Each problem: source, problem_id (sha1 of the problem text after NFKC,
  lower case and one space per whitespace run), problem, reference, meta.
  Exact duplicate problem_ids keep the first (sources in the order above,
  rows in file order); drops are counted per source ('duplicate').

Teacher: Qwen/Qwen3-8B @b968826d (Apache-2.0), bf16, vLLM offline, chat
template with enable_thinking=False; user turn = problem + PROMPT_SUFFIX
(Qwen's documented math prompt). Sampling = Qwen3's documented non-thinking
settings: temperature 0.7, top_p 0.8, top_k 20, min_p 0, max_tokens 2048.
One request per (problem, sample k) with seed crc32(f'{problem_id}:{k}'), so
a sample does not depend on batching, sharding or the other samples.
K samples per problem per source from --samples (e.g. gsm8k=4,math=4,aqua=2).
Prompts longer than max_model_len - max_tokens tokens are skipped (counted).
vLLM on one 24 GB RTX 4090: the bf16 weights take 15.3 GiB, so
gpu_memory_utilization 0.92 leaves 4.85 GiB of KV cache (144 KiB per token:
36 layers x 8 KV heads x 128 x 2 x 2 bytes; vLLM reports 35,280 tokens);
max_model_len 4096 (the longest prompt, about 1,700 tokens, plus 2,048 new
tokens fits); max_num_seqs 64 (prompt plus reply average about 400-900
tokens, so about 40-80 sequences fill the cache; more would only preempt).

Verification (per reply): the content of the last \\boxed{...} with balanced
braces (as the builder's last_boxed). gsm8k and aqua: numeric comparison
after normalization (\\text{}/\\mathrm{} unwrapped; $, \\$, the pound,
euro, rupee and yen signs, thousands commas, %, a leading "x =", leading
currency and trailing unit words and a trailing period removed;
\\frac{a}{b}, a/b and mixed numbers to a value; relative tolerance 1e-6);
an answer holding more than one number ('3 or 4', '5 hours 30 minutes';
a ^2/^3 exponent does not count) or digits in its unit tail is wrong.
math: the official MATH equivalence
(strip_string / is_equiv, ported from github.com/hendrycks/math, MIT),
except that a hedged answer is wrong (math_hedged: a \\text{ that starts
with 'and'/'or', or digits after '\\text{ ', which the equivalence's unit
cut would drop). SCORER names this scorer's version.
multi_box = the reply's boxes hold more than one distinct (stripped) content,
which the builder drops.

Stages and outputs (default --out /data2/workspace/smola-d2l-run4/gen/):
  --stage problems  (CPU; needs pyarrow and huggingface_hub, e.g. .venv-lm)
                    problems.jsonl.gz (all problems after the filters, in
                    sorted problem_id order) and problems.json (counts per
                    source and rule, pins).
  --stage generate  (vLLM venv /home/smola/venvs/vllm-judge, one process per
                    GPU: --shard i --shards n) reads problems.jsonl.gz from
                    --problems (default <out>/problems.jsonl.gz), selects
                    --limit problems per source (the first in sorted
                    problem_id order; 0 = all), takes every n-th from i in
                    sorted problem_id order, and writes chunks of --chunk
                    problems as part-<shard>-<chunk>.jsonl.gz (written to
                    .tmp, then renamed; a rerun skips finished chunks). Each
                    line: problem_id, source, k, seed, prompt_tokens,
                    n_tokens (output tokens), finish_reason, answer,
                    correct, multi_box, text. meta.json records pins,
                    prompt, sampling, engine settings and versions.
  --stage collect   (CPU, .venv-lm) reads every part file of --out and
                    refuses an unfinished or inconsistent generation (each
                    shard's chunks against problems.jsonl.gz and the limit,
                    shards, chunk and samples in meta.json; a problem with
                    no reply must be over the prompt budget, re-checked
                    with the teacher's tokenizer; meta.json's teacher,
                    prompt, sampling, engine and chat template must be this
                    script's, the problems file its recorded sha1);
                    re-checks every problem against its upstream row with
                    the current filters (parse_row: a problem the filters
                    now drop is dropped with its replies, counted per rule
                    as dropped_at_collect); re-scores every reply
                    with this script's scorer (a stored 'correct' may
                    predate scorer fixes) and writes the usable ones
                    (correct, finish_reason 'stop', not multi_box) to ONE
                    deterministic file (gzip with no name and time 0),
                    --collect-out, default <out>/cpt-short-qwen3-8b-v1
                    .jsonl.gz: per line problem_id, source, k, rank (0-based
                    among the problem's usable solutions, by k), problem,
                    reference, answer, solution (the reply verbatim),
                    n_tokens, in (problem_id, k) order; and its summary, the
                    .json sibling (counts per source, pins, prompt,
                    sampling, scorer version, the problems file's sha1,
                    licences, provenance, attribution, and the licence
                    notices: GSM8K's and MATH's MIT notices, AQuA-RAT's
                    Apache-2.0 notice, the Apache License 2.0 text of
                    Qwen3-8B's repository). Prints the sha1 and size of
                    both for DATA_HUB: the file is hosted as
                    lm-cpt-short-qwen3-8b-v1.jsonl.gz, the summary as
                    lm-cpt-short-qwen3-8b-v1.json (key ...-notices).

    HF_HOME=/home/smola/.cache/hf-lm .venv-lm/bin/python \\
        tools/gen_cpt_short.py --stage problems
    HF_HOME=/home/smola/.cache/hf-lm CUDA_VISIBLE_DEVICES=0 \\
        /home/smola/venvs/vllm-judge/bin/python tools/gen_cpt_short.py \\
        --stage generate --shard 0 --shards 4 --samples gsm8k=4,math=4,aqua=1
    HF_HOME=/home/smola/.cache/hf-lm .venv-lm/bin/python \\
        tools/gen_cpt_short.py --stage collect

Expected time: the problems stage about a minute (small parquet files). The
generate stage, measured on one RTX 4090 (probe 2026-12-09, 300 problems per
source, k=2): about 1,900 output tokens/s, 3.6 requests/s, plus 3 minutes
of engine start-up (load, torch.compile, CUDA graphs) per process.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import zlib
from fractions import Fraction

OUT = '/data2/workspace/smola-d2l-run4/gen'
SOURCES = {  # source: (repo, revision, files, licence)
    'gsm8k': ('openai/gsm8k', '740312add88f781978c0658806c59bc2815b9866',
              ['main/train-00000-of-00001.parquet'], 'MIT'),
    'math': ('EleutherAI/hendrycks_math',
             '21a5633873b6a120296cce3e2df9d5550074f4a3',
             [f'{s}/train-00000-of-00001.parquet' for s in (
                 'algebra', 'counting_and_probability', 'geometry',
                 'intermediate_algebra', 'number_theory', 'prealgebra',
                 'precalculus')], 'MIT'),
    'aqua': ('deepmind/aqua_rat', '33301c6a050c96af81f63cad5562cb5363e88971',
             ['raw/train-00000-of-00001.parquet'], 'Apache-2.0')}
TEACHER = dict(model='Qwen/Qwen3-8B',
               revision='b968826d9c46dd6066d109eabc6255188de91218',
               licence='Apache-2.0', dtype='bfloat16')
PROMPT_SUFFIX = ('\n\nPlease reason step by step, and put your final answer '
                 'within \\boxed{}.')
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0,
                max_tokens=2048)
ENGINE = dict(max_model_len=4096, gpu_memory_utilization=0.92,
              max_num_seqs=64)
OPTION_REFS = re.compile(
    r'which of the following|of the following|among the following|'
    r'following (?:is|are|could|can|must|options?)|the options|'
    r'none of these|answer choices', re.I)


def problem_id(text):
    """sha1 of the text after NFKC, lower case, one space per whitespace
    run (the builder's question id)."""
    norm = ' '.join(unicodedata.normalize('NFKC', text).lower().split())
    return hashlib.sha1(norm.encode('utf-8')).hexdigest()


def seed_of(pid, k):
    return zlib.crc32(f'{pid}:{k}'.encode())


# ---------------------------------------------------------------------------
# boxes (as tools/build_pretraining_data.py's boxed_answers / last_boxed)

def boxed_answers(text):
    """The contents of every closed \\boxed{...} in text (braces balanced),
    in order."""
    out, at = [], text.find('\\boxed{')
    while at >= 0:
        start, depth = at + len('\\boxed{'), 0
        for i in range(start, len(text)):
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                if not depth:
                    out.append(text[start:i])
                    break
                depth -= 1
        at = text.find('\\boxed{', at + 1)
    return out


def last_boxed(text):
    """The content of text's last \\boxed{...} (braces balanced), or None."""
    at = text.rfind('\\boxed{')
    if at < 0:
        return None
    last = boxed_answers(text[at:])
    return last[0] if last else None


# ---------------------------------------------------------------------------
# MATH equivalence: ported from github.com/hendrycks/math
# (modeling/math_equivalence.py, MIT licence, Hendrycks et al. 2021),
# logic unchanged.

def _fix_fracs(string):
    substrs = string.split('\\frac')
    new_str = substrs[0]
    if len(substrs) > 1:
        for substr in substrs[1:]:
            new_str += '\\frac'
            if substr and substr[0] == '{':
                new_str += substr
            else:
                if len(substr) < 2:
                    return string
                a, b = substr[0], substr[1]
                if b != '{':
                    new_str += '{' + a + '}{' + b + '}' + substr[2:]
                else:
                    new_str += '{' + a + '}' + b + substr[2:]
    return new_str


def _fix_a_slash_b(string):
    if len(string.split('/')) != 2:
        return string
    a, b = string.split('/')
    try:
        a, b = int(a), int(b)
        assert string == f'{a}/{b}'
        return '\\frac{' + str(a) + '}{' + str(b) + '}'
    except (ValueError, AssertionError):
        return string


def _remove_right_units(string):
    # "\\text{ " only ever occurs (at least in the val set) when describing
    # units
    if '\\text{ ' in string:
        splits = string.split('\\text{ ')
        assert len(splits) == 2
        return splits[0]
    return string


def _fix_sqrt(string):
    if '\\sqrt' not in string:
        return string
    splits = string.split('\\sqrt')
    new_string = splits[0]
    for split in splits[1:]:
        if split[:1] != '{':
            new_string += '\\sqrt{' + split[:1] + '}' + split[1:]
        else:
            new_string += '\\sqrt' + split
    return new_string


def strip_string(string):
    string = string.replace('\n', '')
    string = string.replace('\\!', '')
    string = string.replace('\\\\', '\\')
    string = string.replace('tfrac', 'frac')
    string = string.replace('dfrac', 'frac')
    string = string.replace('\\left', '')
    string = string.replace('\\right', '')
    string = string.replace('^{\\circ}', '')
    string = string.replace('^\\circ', '')
    string = string.replace('\\$', '')
    string = _remove_right_units(string)
    string = string.replace('\\%', '')
    # (the original's second replace, of "\%", is the same string)
    string = string.replace(' .', ' 0.')
    string = string.replace('{.', '{0.')
    if len(string) == 0:
        return string
    if string[0] == '.':
        string = '0' + string
    if len(string.split('=')) == 2:
        if len(string.split('=')[0]) <= 2:
            string = string.split('=')[1]
    string = _fix_sqrt(string)
    string = string.replace(' ', '')
    string = _fix_fracs(string)
    if string == '0.5':
        string = '\\frac{1}{2}'
    string = _fix_a_slash_b(string)
    return string


def is_equiv(str1, str2):
    if str1 is None and str2 is None:
        return True
    if str1 is None or str2 is None:
        return False
    try:
        return strip_string(str1) == strip_string(str2)
    except Exception:  # the original's bare except (e.g. two '\\text{ ')
        return str1 == str2


# ---------------------------------------------------------------------------
# numbers (gsm8k, aqua)

NUM = r'-?\d+(?:\.\d+)?|-?\.\d+'
CURRENCY_WORD = re.compile(
    r'^(?:Rs\.?|INR|USD|US|dollars?|rupees?|euros?|pounds?|sterling)\s*'
    r'(?=-?\.?\d)', re.I)


def count_numbers(s):
    """How many numbers s holds, a fraction (\\frac{a}{b}, a/b, a mixed
    number) counting as one and a ^2/^3 exponent as none."""
    t = re.sub(r'\^\{?[23]\}?', ' ', s)
    t = re.sub(r'-?\d+\s*\\frac\{\d+\}\{\d+\}', ' \x00 ', t)
    t = re.sub(r'\\frac\{[^{}]*\}\{[^{}]*\}', ' \x00 ', t)
    t = re.sub(rf'(?:{NUM})\s*/\s*(?:{NUM})', ' \x00 ', t)
    return len(re.findall(r'\x00|\d+(?:\.\d+)?|\.\d+', t))


def to_number(s):
    """A Fraction for s when, after normalization, it is one number (an
    integer, decimal, a/b, \\frac{a}{b} or a mixed number), else None."""
    if s is None:
        return None
    s = s.strip()
    s = re.sub(r'\\(?:text|textbf|mathrm|mbox|textrm)\s*\{([^{}]*)\}',
               r' \1 ', s)
    s = s.replace('\\$', '').replace('$', '').replace('\\%', '')
    s = re.sub(r'\\(?:pounds|euro|yen)\b|[\u00a3\u20ac\u20b9\u00a5]', '', s)
    s = s.replace('%', '').replace('{,}', '').replace('\\,', '')
    s = s.replace('\\!', '').replace('\\ ', ' ').replace('~', ' ')
    s = re.sub(r'(?<=\d),(?=\d{3}\b)', '', s)
    s = re.sub(r'\\[dt]frac', r'\\frac', s).replace('\\left', '')
    s = s.replace('\\right', '').replace('^{\\circ}', '')
    s = s.replace('^\\circ', '')
    s = s.strip().rstrip('.').strip()
    if count_numbers(s) > 1:  # '3 or 4', '5 \\text{ and } 7', '5e3'
        return None
    # a leading "x =", trailing unit words (no digit but a ^2 or ^3) and a
    # leading currency word
    s = re.sub(r'^[A-Za-z]\w{0,2}\s*=\s*', '', s)
    s = re.sub(r'(?<=[\d}])\s*[A-Za-z](?:[A-Za-z\s./]|\^\{?[23]\}?)*$', '',
               s).strip()
    s = re.sub(CURRENCY_WORD, '', s).strip()  # Rs. 5
    s = s.rstrip('.').strip()
    try:
        m = re.fullmatch(rf'({NUM})', s)
        if m:
            return Fraction(m.group(1))
        m = re.fullmatch(r'(-?)\\frac\{(' + NUM + r')\}\{(' + NUM + r')\}', s)
        if m:
            v = Fraction(m.group(2)) / Fraction(m.group(3))
            return -v if m.group(1) else v
        m = re.fullmatch(rf'({NUM})\s*/\s*({NUM})', s)
        if m:
            return Fraction(m.group(1)) / Fraction(m.group(2))
        m = re.fullmatch(r'(-?\d+)\s*\\frac\{(\d+)\}\{(\d+)\}', s)  # 2\frac12
        if m:
            w, f = int(m.group(1)), Fraction(int(m.group(2)),
                                             int(m.group(3)))
            return w - f if w < 0 else w + f
    except (ValueError, ZeroDivisionError):
        return None
    return None


def numbers_equal(a, b, rtol=1e-6):
    if a is None or b is None:
        return False
    return abs(a - b) <= rtol * max(abs(a), abs(b), Fraction(1, 10**12))


def math_hedged(answer):
    """Whether a MATH answer hides a second value behind the official
    equivalence's unit cut (_remove_right_units drops everything after
    '\\text{ '): a '\\text{' that starts with 'and'/'or', or text after
    '\\text{ ' that holds a digit ('5 \\text{ and } -5')."""
    if re.search(r'\\text\{\s*(?:and|or)\b', answer):
        return True
    return '\\text{ ' in answer and bool(
        re.search(r'\d', answer.split('\\text{ ', 1)[1]))


def correct(source, answer, reference):
    """Whether a boxed answer matches the reference: MATH by the official
    equivalence (a hedged answer, math_hedged, never), GSM8K and AQuA by
    value (to_number; an answer holding more than one number never)."""
    if answer is None:
        return False
    if source == 'math':
        return not math_hedged(answer) and is_equiv(answer, reference)
    return numbers_equal(to_number(answer), to_number(reference))


# ---------------------------------------------------------------------------
# problems

def _rows(source):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    repo, rev, files, _ = SOURCES[source]
    for name in files:
        path = hf_hub_download(repo, name, repo_type='dataset', revision=rev)
        yield name, pq.read_table(path).to_pylist()


AQUA_OPTION = re.compile(
    r'((?:US\s*\$|\$|Rs\.?|INR|USD|euros?|sterling|[\u20b9\u20ac\u00a3])?)'
    r'\s*(-?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*\d+(?:\.\d+)?)?)'  # the number
    r'\s*([A-Za-z%\u00b0$.\s/\u00b2\u00b3^]*)', re.I)  # unit suffix (km/hr)
AQUA_QUALIFIER = re.compile(  # suffix words that change the number's meaning
    r'\b(?:loss|gain|profit|less|more|than|decrease|increase|am|pm|x)\b',
    re.I)


def aqua_number(option):
    """The number of an AQuA option 'C)Rs. 1,200' (as a string), or None
    when the option, its letter, a currency prefix ($, Rs., INR, euro,
    sterling, the pound, euro and rupee signs) and unit words stripped, is
    not one plain number (integer, decimal, a leading '.' kept, or a/b).
    Any other prefix ('less than', 'a loss of', 'divisible by') or a
    qualifying suffix (AQUA_QUALIFIER: '% loss', '3 pm') gives None."""
    text = option.strip()
    while re.match(r'^[A-Ea-e]\s*\)', text):  # 'A)A)250' occurs
        text = re.sub(r'^[A-Ea-e]\s*\)\s*', '', text)
    text = re.sub(r'(?<=\d),(?=\d{3}\b)', '', text)
    text = re.sub(r'/-$', '', text.strip())  # 'Rs.1000/-'
    m = AQUA_OPTION.fullmatch(text)
    if not m or AQUA_QUALIFIER.search(m.group(3)):
        return None
    return re.sub(r'\s+', '', m.group(2))


def parse_row(source, name, i, row):
    """(problem, reference, meta, None) for an upstream row that passes the
    filters, else (None, None, None, reason). math: 'no_box' (no closed
    \\boxed{} in the human solution), 'multi_ref' (it boxes an answer the
    MATH equivalence does not equate with its last: the last box would be
    a partial reference); aqua:
    'option' (aqua_number), 'refers_options' (OPTION_REFS)."""
    meta = dict(file=name, row=i)
    if source == 'gsm8k':
        reference = row['answer'].split('####')[-1].strip().replace(',', '')
        return row['question'], reference, meta, None
    if source == 'math':
        reference = last_boxed(row['solution'])
        if reference is None or not reference.strip():
            return None, None, None, 'no_box'
        if any(not is_equiv(b, reference)
               for b in boxed_answers(row['solution'])):
            return None, None, None, 'multi_ref'
        meta.update(level=row['level'], type=row['type'])
        return row['problem'], reference, meta, None
    letter = row['correct'].strip().upper()
    options = {o.strip()[:1].upper(): o for o in row['options']}
    reference = aqua_number(options.get(letter, ''))
    if reference is None:
        return None, None, None, 'option'
    if OPTION_REFS.search(row['question']):
        return None, None, None, 'refers_options'
    meta.update(correct=letter, options=row['options'])
    return row['question'], reference, meta, None


def load_problems():
    """All problems after the filters (parse_row), deduplicated (the first
    of an exact problem_id kept), and the counts per source and rule."""
    out, seen, counts = [], set(), {}
    for source in SOURCES:
        c = counts[source] = dict(rows=0, kept=0, duplicate=0)
        for name, rows in _rows(source):
            for i, row in enumerate(rows):
                c['rows'] += 1
                problem, reference, meta, why = parse_row(source, name, i,
                                                          row)
                if why:
                    c[why] = c.get(why, 0) + 1
                    continue
                pid = problem_id(problem)
                if pid in seen:
                    c['duplicate'] += 1
                    continue
                seen.add(pid)
                c['kept'] += 1
                out.append(dict(source=source, problem_id=pid,
                                problem=problem, reference=reference,
                                meta=meta))
    out.sort(key=lambda p: p['problem_id'])
    return out, counts


def recheck_problems(problems, rows_of=None):
    """The problems of a generation under the current filters, without
    regenerating: each problem's upstream row (meta file and row) parsed
    again by parse_row. Returns ({problem_id: problem, its reference
    re-derived}, {source: {rule: problems dropped, 'reference_changed':
    n}}). rows_of(source) -> {file: rows} (default: the pinned parquet
    files, _rows)."""
    rows_of = rows_of or (lambda src: dict(_rows(src)))
    upstream = {s: rows_of(s) for s in SOURCES}
    kept, counts = {}, {s: {} for s in SOURCES}
    for p in problems:
        src, m = p['source'], p['meta']
        problem, reference, _, why = parse_row(
            src, m['file'], m['row'], upstream[src][m['file']][m['row']])
        c = counts[src]
        if why:
            c[why] = c.get(why, 0) + 1
            continue
        if problem != p['problem']:
            sys.exit(f"{p['problem_id']}: the upstream row's problem differs")
        if reference != p['reference']:
            c['reference_changed'] = c.get('reference_changed', 0) + 1
        kept[p['problem_id']] = dict(p, reference=reference)
    return kept, counts


def stage_problems(args):
    os.makedirs(args.out, exist_ok=True)
    problems, counts = load_problems()
    path = os.path.join(args.out, 'problems.jsonl.gz')
    with gzip.open(path + '.tmp', 'wt', encoding='utf-8') as f:
        for p in problems:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')
    os.replace(path + '.tmp', path)
    info = dict(sources={s: dict(repo=r, revision=v, files=fs, licence=lc)
                         for s, (r, v, fs, lc) in SOURCES.items()},
                counts=counts, total=len(problems))
    with open(os.path.join(args.out, 'problems.json'), 'w') as f:
        json.dump(info, f, indent=1)
    print(json.dumps(counts, indent=1))
    print(f'{len(problems)} problems -> {path}')


# ---------------------------------------------------------------------------
# generation

def parse_samples(text):
    out = {s: 1 for s in SOURCES}
    for part in text.split(','):
        if '=' in part:
            s, k = part.split('=')
            if s.strip() not in SOURCES:
                raise SystemExit(f'unknown source {s!r}')
            out[s.strip()] = int(k)
        elif part.strip():
            out = {s: int(part) for s in SOURCES}
    return out


def read_problems(path, limit):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        problems = [json.loads(line) for line in f]
    problems.sort(key=lambda p: p['problem_id'])
    if limit:
        taken = {s: 0 for s in SOURCES}
        kept = []
        for p in problems:
            if taken[p['source']] < limit:
                taken[p['source']] += 1
                kept.append(p)
        problems = kept
    return problems


def write_meta(args, samples, versions):
    meta = dict(teacher=TEACHER, prompt_suffix=PROMPT_SUFFIX,
                chat_template=dict(enable_thinking=False,
                                   add_generation_prompt=True),
                sampling=SAMPLING, seed="zlib.crc32(f'{problem_id}:{k}')",
                engine=ENGINE, samples=samples, limit=args.limit,
                shards=args.shards, chunk=args.chunk,
                problems=os.path.abspath(args.problems),
                problems_sha1=file_sha1(args.problems),
                sources={s: dict(repo=r, revision=v, licence=lc)
                         for s, (r, v, _, lc) in SOURCES.items()},
                versions=versions)
    path = os.path.join(args.out, 'meta.json')
    with open(path + f'.tmp{args.shard}', 'w') as f:
        json.dump(meta, f, indent=1)
    os.replace(path + f'.tmp{args.shard}', path)


def stage_generate(args):
    import torch
    import transformers
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    os.makedirs(args.out, exist_ok=True)
    samples = parse_samples(args.samples)
    problems = read_problems(args.problems, args.limit)
    problems = problems[args.shard::args.shards]
    chunks = [problems[i:i + args.chunk]
              for i in range(0, len(problems), args.chunk)]
    todo = [c for c in range(len(chunks)) if not os.path.exists(
        os.path.join(args.out, f'part-{args.shard}-{c:04d}.jsonl.gz'))]
    print(f'shard {args.shard}/{args.shards}: {len(problems)} problems, '
          f'{len(chunks)} chunks, {len(todo)} to do; samples {samples}',
          flush=True)
    write_meta(args, samples, dict(vllm=vllm.__version__,
                                   torch=torch.__version__,
                                   transformers=transformers.__version__,
                                   python=sys.version.split()[0]))
    if not todo:
        return
    llm = LLM(model=TEACHER['model'], revision=TEACHER['revision'],
              tokenizer_revision=TEACHER['revision'], dtype=TEACHER['dtype'],
              seed=0, **ENGINE)
    tok = llm.get_tokenizer()
    budget = ENGINE['max_model_len'] - SAMPLING['max_tokens']
    t0, done_tokens, done_requests = time.time(), 0, 0
    for n_done, c in enumerate(todo, 1):
        prompts, params, keys, skipped = [], [], [], 0
        for p in chunks[c]:
            ids = tok.apply_chat_template(
                [dict(role='user', content=p['problem'] + PROMPT_SUFFIX)],
                tokenize=True, add_generation_prompt=True,
                enable_thinking=False)
            if hasattr(ids, 'input_ids'):
                ids = ids['input_ids']
            if len(ids) > budget:
                skipped += 1
                continue
            for k in range(samples[p['source']]):
                prompts.append(TokensPrompt(prompt_token_ids=list(ids)))
                params.append(SamplingParams(seed=seed_of(p['problem_id'], k),
                                             **SAMPLING))
                keys.append((p, k, len(ids)))
        tc = time.time()
        outs = llm.generate(prompts, params, use_tqdm=False)
        dt = time.time() - tc
        path = os.path.join(args.out, f'part-{args.shard}-{c:04d}.jsonl.gz')
        ntok = nok = 0
        with gzip.open(path + '.tmp', 'wt', encoding='utf-8') as f:
            for (p, k, plen), out in zip(keys, outs):
                o = out.outputs[0]
                boxes = {b.strip() for b in boxed_answers(o.text)}
                answer = last_boxed(o.text)
                ok = correct(p['source'], answer, p['reference'])
                ntok += len(o.token_ids)
                nok += ok
                f.write(json.dumps(dict(
                    problem_id=p['problem_id'], source=p['source'], k=k,
                    seed=seed_of(p['problem_id'], k), prompt_tokens=plen,
                    n_tokens=len(o.token_ids), finish_reason=o.finish_reason,
                    answer=answer, correct=ok, multi_box=len(boxes) > 1,
                    text=o.text), ensure_ascii=False) + '\n')
        os.replace(path + '.tmp', path)
        done_tokens += ntok
        done_requests += len(keys)
        el = time.time() - t0
        print(f'chunk {c} ({n_done}/{len(todo)}): {len(keys)} requests, '
              f'{skipped} problems over the prompt budget, {nok} correct, '
              f'{ntok} tokens in {dt:.0f} s ({ntok / dt:.0f} tok/s, '
              f'{len(keys) / dt:.2f} req/s); total {done_tokens} tokens, '
              f'{done_tokens / el:.0f} tok/s, {el / 60:.1f} min', flush=True)


# ---------------------------------------------------------------------------
# collection

COLLECT = 'cpt-short-qwen3-8b-v1'  # the file's stem; hosted as lm-<stem>
FIELDS = ('problem_id', 'source', 'k', 'rank', 'problem', 'reference',
          'answer', 'solution', 'n_tokens')
PROVENANCE = {  # repeated in the builder's mix.json and manifest
    'gsm8k': 'GSM8K train problems (openai/gsm8k @740312ad, MIT): written '
             'by human problem writers',
    'math': 'MATH train problems (EleutherAI/hendrycks_math @21a56338, '
            'MIT): competition problems (AMC, AIME, ...) collected via AoPS',
    'aqua': 'AQuA-RAT train problems (deepmind/aqua_rat @33301c6a, '
            'Apache-2.0): seed problems from GMAT/GRE-prep sites and '
            'Mechanical-Turk-written variants; items whose correct option '
            'is one number, shown without the options',
    'solutions': 'chain-of-thought solutions generated by Qwen/Qwen3-8B '
                 '@b968826d (Apache-2.0, non-thinking mode) with '
                 'tools/gen_cpt_short.py, kept only when the final answer '
                 'matches the reference (rejection sampling)'}


def score_reply(source, reply, reference):
    """(answer, correct, multi_box, usable) of a generated reply under this
    script's scorer: usable = correct, finished ('stop'), one distinct
    boxed answer."""
    text = reply['text']
    answer = last_boxed(text)
    ok = correct(source, answer, reference)
    multi = len({b.strip() for b in boxed_answers(text)}) > 1
    return answer, ok, multi, (ok and not multi and
                               reply['finish_reason'] == 'stop')


def prompt_too_long(problems):
    """Whether each problem's prompt is over generate's budget (the
    teacher's tokenizer and chat template, as stage_generate)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TEACHER['model'],
                                        revision=TEACHER['revision'])
    budget = ENGINE['max_model_len'] - SAMPLING['max_tokens']
    out = []
    for p in problems:
        ids = tok.apply_chat_template(
            [dict(role='user', content=p['problem'] + PROMPT_SUFFIX)],
            tokenize=True, add_generation_prompt=True, enable_thinking=False)
        if not isinstance(ids, list):
            ids = ids['input_ids']
        out.append(len(ids) > budget)
    return out


def read_replies(gen_dir, meta, problems_path):
    """Every reply of a finished generation, checked against meta.json
    (limit, shards, chunk, samples): each shard's chunk files present, each
    holding exactly the requests of its problems (all K samples of a
    problem, or none when its prompt is over the budget, which is
    re-checked), no other part file. Returns (problem by id, replies, the
    skipped problems' ids); exits on any gap."""
    samples, shards, chunk = meta['samples'], meta['shards'], meta['chunk']
    problems = read_problems(problems_path, meta['limit'])
    problem_of = {p['problem_id']: p for p in problems}
    expected, replies, skipped = set(), [], []
    for s in range(shards):
        mine = problems[s::shards]
        for c in range(0, len(mine), chunk):
            name = f'part-{s}-{c // chunk:04d}.jsonl.gz'
            expected.add(name)
            path = os.path.join(gen_dir, name)
            if not os.path.exists(path):
                sys.exit(f'{path} is missing: shard {s} is not finished')
            with gzip.open(path, 'rt', encoding='utf-8') as f:
                rows = [json.loads(line) for line in f]
            got = {}
            for r in rows:
                got.setdefault(r['problem_id'], []).append(r['k'])
            for p in mine[c:c + chunk]:
                ks = sorted(got.pop(p['problem_id'], []))
                if not ks:
                    skipped.append(p)
                elif ks != list(range(samples[p['source']])):
                    sys.exit(f'{path}: {p["problem_id"]} has samples {ks}, '
                             f'meta.json asks {samples[p["source"]]}')
            if got:
                sys.exit(f'{path}: {len(got)} problems not in its chunk')
            if any(r['source'] != problem_of[r['problem_id']]['source']
                   for r in rows):
                sys.exit(f'{path}: a reply\'s source is not its problem\'s')
            replies += rows
    extra = sorted({n for n in os.listdir(gen_dir)
                    if n.startswith('part-')} - expected)
    if extra:
        sys.exit(f'{gen_dir}: part files meta.json does not ask for: '
                 f'{extra[:5]}')
    if skipped and not all(prompt_too_long(skipped)):
        sys.exit(f'{gen_dir}: {len(skipped)} problems have no reply, not '
                 'all over the prompt budget')
    return problem_of, replies, sorted(p['problem_id'] for p in skipped)


def collect_rows(problem_of, replies):
    """(the usable solutions in (problem_id, k) order, each with its rank
    among its problem's usable solutions; the counts per source). Every
    reply is re-scored (score_reply): its stored verdict may predate
    scorer fixes. problem_of holds the problems asked."""
    keys = ('problems', 'problems_usable', 'generated', 'correct', 'usable',
            'cut', 'multi_box', 'tokens_generated', 'tokens_usable',
            'rescored')
    counts = {s: dict.fromkeys(keys, 0) for s in SOURCES}
    asked = {r['problem_id'] for r in replies}
    for pid in asked:
        counts[problem_of[pid]['source']]['problems'] += 1
    rows, rank = [], {}
    for r in sorted(replies, key=lambda r: (r['problem_id'], r['k'])):
        p = problem_of[r['problem_id']]
        c = counts[p['source']]
        answer, ok, multi, use = score_reply(p['source'], r, p['reference'])
        c['generated'] += 1
        c['correct'] += ok
        c['cut'] += r['finish_reason'] != 'stop'
        c['multi_box'] += ok and multi
        c['tokens_generated'] += r['n_tokens']
        c['rescored'] += ok != r['correct']
        if not use:
            continue
        n = rank.get(p['problem_id'], 0)
        rank[p['problem_id']] = n + 1
        c['usable'] += 1
        c['problems_usable'] += n == 0
        c['tokens_usable'] += r['n_tokens']
        rows.append(dict(zip(FIELDS, (
            p['problem_id'], p['source'], r['k'], n, p['problem'],
            p['reference'], answer, r['text'], r['n_tokens']))))
    return rows, counts


def write_gz_lines(rows, path):
    """rows as JSON lines in a gzip file with no name and time 0 (the same
    rows give the same bytes); returns (sha1, size)."""
    with open(path + '.tmp', 'wb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw,
                           mtime=0) as f:
            for r in rows:
                f.write((json.dumps(r, ensure_ascii=False) + '\n').encode())
    os.replace(path + '.tmp', path)
    with open(path, 'rb') as f:
        return hashlib.sha1(f.read()).hexdigest(), os.path.getsize(path)


SCORER = ('2 (2026-12-10): to_number rejects an answer holding more than '
          'one number and digits in a unit tail; MATH rejects hedged answers '
          '(math_hedged); problems re-checked with parse_row (multi_ref, '
          'AQuA currency-only prefixes)')
CHAT_TEMPLATE = dict(enable_thinking=False, add_generation_prompt=True)
MIT = (  # the MIT licence as GSM8K's and MATH's repositories carry it
    'MIT License\n\n{copyright}\n\nPermission is hereby granted, free of '
    'charge, to any person obtaining a copy\nof this software and '
    'associated documentation files (the "Software"), to deal\nin the '
    'Software without restriction, including without limitation the '
    'rights\nto use, copy, modify, merge, publish, distribute, sublicense, '
    'and/or sell\ncopies of the Software, and to permit persons to whom '
    'the Software is\nfurnished to do so, subject to the following '
    'conditions:\n\nThe above copyright notice and this permission notice '
    'shall be included in all\ncopies or substantial portions of the '
    'Software.\n\nTHE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF '
    'ANY KIND, EXPRESS OR\nIMPLIED, INCLUDING BUT NOT LIMITED TO THE '
    'WARRANTIES OF MERCHANTABILITY,\nFITNESS FOR A PARTICULAR PURPOSE AND '
    'NONINFRINGEMENT. IN NO EVENT SHALL THE\nAUTHORS OR COPYRIGHT HOLDERS '
    'BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER\nLIABILITY, WHETHER IN AN '
    'ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,\nOUT OF OR IN '
    'CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE\n'
    'SOFTWARE.\n')
AQUA_NOTICE = (  # github.com/google-deepmind/AQuA LICENSE, verbatim
    'Copyright 2017 Google Inc.\n\nLicensed under the Apache License, '
    'Version 2.0 (the "License");\nyou may not use this file except in '
    'compliance with the License.\nYou may obtain a copy of the License '
    'at\n\n    http://www.apache.org/licenses/LICENSE-2.0\n\nUnless '
    'required by applicable law or agreed to in writing, software\n'
    'distributed under the License is distributed on an "AS IS" BASIS,\n'
    'WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or '
    'implied.\nSee the License for the specific language governing '
    'permissions and\nlimitations under the License.\n')
ATTRIBUTION = (
    'Short chain-of-thought solutions generated by Qwen3-8B (Qwen/Qwen3-8B, '
    'Apache-2.0; Qwen team) on the training problems of GSM8K '
    '(openai/gsm8k, MIT; Cobbe et al. 2021), MATH (EleutherAI/'
    'hendrycks_math, MIT; Hendrycks et al. 2021) and AQuA-RAT '
    '(deepmind/aqua_rat, Apache-2.0; Ling et al. 2017), kept only when the '
    'final answer matches the reference. Problems reproduced verbatim '
    'under their licences (notices below). Made for Dive into Deep '
    'Learning, section "Continued Pretraining and Mid-Training".')


def apache_text():
    """The Apache License 2.0 as Qwen3-8B's repository carries it at the
    pin (its LICENSE file, which ends with Qwen's copyright line)."""
    from huggingface_hub import hf_hub_download
    with open(hf_hub_download(TEACHER['model'], 'LICENSE',
                              revision=TEACHER['revision'])) as f:
        return f.read()


def notices():
    """The licence notices the hosted file's problems and solutions need:
    the MIT notices of GSM8K and MATH (copyright lines from their
    repositories' LICENSE files), AQuA-RAT's Apache-2.0 notice, and the
    Apache License 2.0 text from Qwen3-8B's repository."""
    gh = 'https://github.com/{}/blob/{}/LICENSE'
    return dict(
        gsm8k=dict(licence='MIT', source=gh.format(
            'openai/grade-school-math',
            '3101c7d5072418e28b9008a6636bde82a006892c'),
            text=MIT.format(copyright='Copyright (c) 2021 OpenAI')),
        math=dict(licence='MIT', source=gh.format(
            'hendrycks/math', '985bdc1696e88e8643f081a0ff4719da39f2ae2a'),
            text=MIT.format(copyright='Copyright (c) 2021 Dan Hendrycks')),
        aqua=dict(licence='Apache-2.0', source=gh.format(
            'google-deepmind/AQuA',
            '26b64ed1f22208c6742f47df547dfd65088ec30d'),
            text=AQUA_NOTICE + '\n(The License\'s text: solutions.text.)'),
        solutions=dict(licence='Apache-2.0', source=(
            f"https://huggingface.co/{TEACHER['model']}/blob/"
            f"{TEACHER['revision']}/LICENSE"), text=apache_text()))


def file_sha1(path):
    with open(path, 'rb') as f:
        return hashlib.sha1(f.read()).hexdigest()


def stage_collect(args):
    with open(os.path.join(args.out, 'meta.json')) as f:
        meta = json.load(f)
    for k, want in (('teacher', TEACHER), ('prompt_suffix', PROMPT_SUFFIX),
                    ('sampling', SAMPLING), ('engine', ENGINE),
                    ('chat_template', CHAT_TEMPLATE)):
        if meta[k] != want:
            sys.exit(f"meta.json's {k} {meta[k]!r} is not this script's "
                     f'{want!r}')
    path = args.problems or meta['problems']
    problems_sha1 = file_sha1(path)
    if meta.get('problems_sha1', problems_sha1) != problems_sha1:
        sys.exit(f'{path}: sha1 {problems_sha1}, meta.json records '
                 f"{meta['problems_sha1']}")
    problem_of, replies, skipped = read_replies(args.out, meta, path)
    asked = {r['problem_id'] for r in replies}
    kept, dropped = recheck_problems([problem_of[p] for p in sorted(asked)])
    replies = [r for r in replies if r['problem_id'] in kept]
    rows, counts = collect_rows(kept, replies)
    for s, c in counts.items():
        c['dropped_at_collect'] = dropped[s]
    out = args.collect_out or os.path.join(args.out, COLLECT + '.jsonl.gz')
    if not out.endswith('.jsonl.gz'):
        sys.exit(f'{out}: the collect file ends in .jsonl.gz')
    sha1, size = write_gz_lines(rows, out)
    summary = dict(
        file=os.path.basename(out), sha1=sha1, size=size, rows=len(rows),
        fields=list(FIELDS),
        order='(problem_id, k); rank: 0-based among the problem\'s usable '
              'solutions, by k',
        usable='correct under the final scorer (re-scored at collect), '
               "finish_reason 'stop', one distinct boxed answer",
        scorer=SCORER, problems=dict(file=os.path.basename(path),
                                     sha1=problems_sha1),
        counts=counts, skipped_prompt=skipped,
        teacher=TEACHER, prompt_suffix=PROMPT_SUFFIX,
        chat_template=meta['chat_template'], sampling=SAMPLING,
        seed=meta['seed'], engine=meta['engine'], samples=meta['samples'],
        limit=meta['limit'], versions=meta['versions'],
        sources={s: dict(repo=r, revision=v, files=fs, licence=lc)
                 for s, (r, v, fs, lc) in SOURCES.items()},
        licences=dict({s: lc for s, (_, _, _, lc) in SOURCES.items()},
                      solutions=TEACHER['licence']),
        provenance=PROVENANCE, attribution=ATTRIBUTION, notices=notices())
    spath = out[:-len('.jsonl.gz')] + '.json'
    with open(spath + '.tmp', 'w') as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
        f.write('\n')
    os.replace(spath + '.tmp', spath)
    for s, c in counts.items():
        print(f"{s}: {c['problems']:,} problems ({c['problems_usable']:,} "
              f"with a usable solution), {c['generated']:,} replies, "
              f"{c['correct']:,} correct, {c['usable']:,} usable, "
              f"{c['tokens_usable']:,} usable solution tokens; "
              f"{c['rescored']} verdicts changed by re-scoring; dropped at "
              f"collect {c['dropped_at_collect']}")
    if skipped:
        print(f'{len(skipped)} problems over the prompt budget')
    print(f'{len(rows):,} solutions -> {out}\nsummary -> {spath}')
    key = 'lm-' + COLLECT
    print(f"DATA_HUB['{key}'] = (d2l.LM_DATA_URL + '{key}.jsonl.gz', "
          f"'{sha1}')  # {size:,} bytes ({size / 2**20:.1f} MB)")
    print(f"DATA_HUB['{key}-notices'] = (d2l.LM_DATA_URL + '{key}.json', "
          f"'{file_sha1(spath)}')  # the summary: licences, notices, "
          'provenance')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--stage', choices=('problems', 'generate', 'collect'),
                    required=True)
    ap.add_argument('--out', default=OUT,
                    help='the generation folder (collect reads it)')
    ap.add_argument('--problems', default=None,
                    help='problems.jsonl.gz (default <out>/problems.jsonl.gz;'
                         ' collect: the one meta.json names)')
    ap.add_argument('--collect-out', default=None,
                    help=f'collect: the output (default <out>/{COLLECT}'
                         '.jsonl.gz; its summary is the .json sibling)')
    ap.add_argument('--limit', type=int, default=0,
                    help='problems per source, first in problem_id order '
                         '(0 = all)')
    ap.add_argument('--samples', default='gsm8k=4,math=4,aqua=1',
                    help='samples per problem: K or source=K,...')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--shards', type=int, default=1)
    ap.add_argument('--chunk', type=int, default=1000,
                    help='problems per chunk file')
    args = ap.parse_args()
    if args.stage == 'collect':
        stage_collect(args)
        return
    if args.problems is None:
        args.problems = os.path.join(args.out, 'problems.jsonl.gz')
    if args.stage == 'problems':
        stage_problems(args)
    else:
        stage_generate(args)


if __name__ == '__main__':
    main()
