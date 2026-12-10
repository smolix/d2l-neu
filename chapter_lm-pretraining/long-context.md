# Long-Context Training
:label:`sec_lm_long_context`

The reference model of :numref:`sec_lm_reference_model` has read three
billion tokens and never more than 4,096 of them at a time, a window that
we abbreviate as 4K. Most of what the model read was shorter still: the
median document of its corpus is a web page of some six hundred tokens. A
novel has eighty thousand or more. Suppose that we want the model to read
a few chapters of a novel at once, say 16K tokens, four times its window.
What has to change?

In the code, almost nothing. The model encodes positions by rotations, and
:numref:`subsec_pos-context-extension` showed that rescaling the rotation
angles lets a trained model accept inputs longer than any it was trained
on. That takes one line, and the model then *accepts* 16K tokens. Whether
it *uses* them is another question, and this section is about telling the
two apart.

Three numbers are easily confused here: the window that a model accepts,
the window on which it was trained, and the distance across which it can
find something that it has read. Model cards state the first. A reader who
hands the model a long document cares about the third. The usual evidence
for a successful extension is a loss that stays low at the new positions,
and the idea of this section is that such a loss speaks only to the first
number. It shows that the model tolerates the positions. Whether the model
draws on distant tokens has to be asked directly, with a task that cannot
be solved without them.

:numref:`sec_lm_continued_pretraining` continued a finished model on new
data, and it read the long-context stages of a released model for
everything except the use of their length. Here we continue a model at a
new length ourselves, and we go from the cheapest experiment to the most
expensive. First we rescale the positions and train
nothing. Then we ask what training at 16K costs and what data it needs,
and we build three measurements of context, each with a test of the
measurement itself. Finally we train the reference model at 16K in three
ways and read the outcome with all three.

```{.python .input #long-context-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #long-context-imports-extra}
%%tab pytorch
import pandas as pd
```

Let us look at the model before we explain anything. The probe in the next
cell is built later in the section, and for now it is enough to know what
it asks. We hide eight lines of the form `key value` in a stretch of a
book, and after the stretch we name one of the keys. The model is right if,
among the eight values, it gives the highest score to the one that stood
next to this key. A guess is right one time in eight.

The cell asks twice. First it takes the model as it was trained and looks
for values that lie 128 to 256 tokens back and for values 2K to 4K back,
both inside the trained window. Then it applies the simplest rescaling,
position interpolation (PI), which divides every rotation angle by four,
so that the positions of a 16K window produce the angles of a 4K window.
For this model the cell prints the loss in each quarter of a 16K window
and the share of values found 128 to 256 tokens back and 8K to 16K back.

```{.python .input #long-context-opening}
%%tab pytorch
model = d2l.load_reference_model(device=d2l.try_gpu())  # trained at 4K
tok, L, s = d2l.lc_tokenizer(), model.max_len, 4
pct = lambda b: f'{b.rate:.0%} [{b.lo:.0%}, {b.hi:.0%}]'  # Wilson 95%
bins = d2l.recall_by_gap(d2l.needle_recall(
    model, d2l.needle_windows(tok, L, 100)), L).set_index('gap_lo')
print(f'trained window ({L // 1024}K): recall {pct(bins.loc[128])} '
      f'128-256 back, {pct(bins.loc[L // 2])} 2-4K back (chance 12.5%)')
d_head = model.blks[0].attention.head_dim
model.set_rope(d2l.rope_inv_freq(d_head, scheme='pi', s=s, L=L),
               scheme='pi', scale=s)  # model.max_len is now s * L
books = d2l.test_books(32, s * L)
pos = d2l.nll_by_position(model, books, range(0, s * L + 1, L))
print('PI at 16K, no training: loss by position ' + ', '.join(
    f'{b} {v:.2f}' for b, v in zip(pos['bucket'], pos['nll'])))
bins = d2l.recall_by_gap(d2l.needle_recall(
    model, d2l.needle_windows(tok, s * L, 100)), s * L).set_index('gap_lo')
near, far = bins.loc[128], bins.loc[s * L // 2]
print(f'recall at 128-256 back, query at 16K: {pct(near)}')
print(f'recall at 8K-16K back: {pct(far)}')
rising = (pos['lo'].iloc[1:] > pos['hi'].iloc[0]).any()
side = lambda b: 'above' if b.lo > 1 / 8 else 'at'
print(f'reading: loss {"rising" if rising else "flat"} beyond 4K; recall '
      f'{side(near)} chance 128-256 back, {side(far)} chance 8-16K back')
```

The first line is about the model as it was trained. Its brackets are 95%
Wilson intervals, the confidence intervals for a proportion that we used
in :numref:`chap_lm_data`. A value a few hundred tokens back is found
about four times in five. A value in the far half of the window is found
less than once in five, not far above the one in eight of a guess. The
model does not retrieve across the window on which it was trained, so the
second of our three numbers already exceeds the third.

The other lines are about the rescaled model. Its loss is the same in all
four quarters of the window, about 4.9 nats, and by the usual reading the
extension has worked, since nothing gets worse beyond 4K. But two things
are wrong. Inside its own window the unchanged model predicts these books
at about 3.5 nats per token, a number that the table of all schemes prints
further down, so the curve is flat at a level 1.4 nats worse than before.
And where the unchanged model found four values in five at the short gap,
the rescaled one finds about one in five. The failure 8K to 16K back
therefore says nothing about distance. Interpolation without training has
broken copying at every distance, and a loss curve can be flat at whatever
level the model has been reduced to.

## Extension without Training

Rotary position embeddings (RoPE, :numref:`subsec_pos-rope`) split the
queries and keys of a head of width $d_h$ into $d_h/2$ pairs of
coordinates and rotate pair $m$ at position $i$ by the angle $i\omega_m$.
The frequencies $\omega_m = 10000^{-2m/d_h}$ fall geometrically from one
radian per token to about $10^{-4}$. An attention score then depends on
the positions $i$ and $j$ only through the angles $(i - j)\,\omega_m$.

Let $T_0$ be the trained window, $T$ the window we want and $s = T/T_0$
the *scale*; here $T_0 = 4{,}096$ and $s = 4$. The trouble with a longer
window is confined to the slow pairs. Pair $m$ turns
$r_m = T_0\omega_m/2\pi$ times within the trained window. A fast pair has
been round the circle many times, and no gap can show it an angle that it
has not seen. A pair with $r_m < 1$ has seen only an arc, and a gap longer
than $T_0$ takes it beyond that arc. The three schemes of
:numref:`subsec_pos-context-extension` differ in which pairs they slow
down.

- *Position interpolation* :cite:`Chen.Wong.Chen.ea.2023` divides every
  frequency by $s$. All gaps up to $T$ then produce angles that occurred
  in training. The fast pairs are slowed with the rest, however, and they
  are the ones that tell neighbouring tokens apart.
- *NTK-aware scaling* raises the base from $10000$ to
  $10000\,s^{d_h/(d_h-2)}$, which multiplies $\omega_m$ by
  $s^{-2m/(d_h-2)}$. The fastest pair is unchanged, the slowest is divided
  by $s$, and the others lie on a geometric curve between the two.
- *YaRN* :cite:`Peng.Quesnelle.Fan.ea.2024` decides pair by pair from the
  number of turns. Pairs that turn more than 32 times within $T_0$ keep
  their frequency, and pairs that turn less than once are divided by $s$.
  For the pairs between, a weight $\gamma_m$ rises from 0 to 1, linearly
  in the pair index in the common implementations and in ours.

In a formula, YaRN replaces the frequencies by

$$
\omega_m' = \omega_m \Bigl(1 - \gamma_m + \frac{\gamma_m}{s}\Bigr).
$$
:eqlabel:`eq_lm_lc_yarn`

A pair with $\gamma_m = 0$ is left alone, and a pair with $\gamma_m = 1$
is interpolated. YaRN has a second part. It multiplies queries and keys by
$0.1\ln s + 1$, so every attention logit grows by the square of this
factor, about 1.3 for $s = 4$, and the softmax becomes sharper. We call
this factor the *scale on queries and keys*. Its authors found the formula
by fitting it on models without fine-tuning, and they relate it to the
entropy of attention. Presumably a query in a longer window faces more
keys, its weights spread, and a sharper softmax gathers them again. This
gloss is ours and not theirs, and
Exercise :exref:`ex_lm_long_context-temperature` asks how far it carries.

For the reference model the pairs can be counted by hand. Its heads have
width $d_h = 64$, hence 32 pairs with $\omega_m = 10000^{-m/32}$. Solving
$T_0\omega_m/2\pi = r$ for the pair index gives

$$
m(r) = \frac{d_h}{2} \cdot \frac{\ln\bigl(T_0/(2\pi r)\bigr)}{\ln 10000},
$$

that is, $m(32) = 10.5$ and $m(1) = 22.5$. Pairs 0 to 10 turn more than 32
times and are untouched, pairs 23 to 31 turn less than once and are
interpolated, and the twelve pairs between them are blended. Note what
$m(1)$ says about the model before any scaling: 23 of its 32 pairs
complete a turn inside 4K, and only nine can ever meet a new angle.

The function below returns the frequencies under each scheme. Its argument
`L` is the trained window $T_0$ (in the text, $L$ counts blocks), and
`alpha` and `beta` are the turn counts 1 and 32 that bound the ramp.

```{.python .input #long-context-rope-inv-freq}
%%tab pytorch
#@save
def rope_inv_freq(d_head, base=10000.0, scheme='none', s=1.0, L=4096,
                  alpha=1.0, beta=32.0):
    """RoPE frequencies of the d_head / 2 pairs for a window s times the
    trained length L: 'none' (the base frequencies), 'pi' (all divided by
    s), 'ntk' (the base raised by s^(d / (d - 2))), or 'yarn' (pairs that
    turn more than beta times within L kept, less than alpha times divided
    by s, a linear ramp over the pair index between)."""
    if scheme not in ('none', 'pi', 'ntk', 'yarn'):
        raise ValueError(f'unknown scheme {scheme!r}')
    if scheme == 'ntk':
        base = base * s ** (d_head / (d_head - 2))
    theta = 1.0 / base ** (torch.arange(0, d_head, 2, dtype=torch.float32,
                                        device='cpu') / d_head)
    if scheme == 'pi':
        return theta / s
    if scheme == 'yarn':  # the pair index m at which a pair turns r times
        m = lambda r: d_head * math.log(L / (2 * math.pi * r)) / (
            2 * math.log(base))
        ramp = ((torch.arange(d_head // 2) - m(beta))
                / (m(alpha) - m(beta))).clamp(0, 1)
        return theta * (ramp / s + 1 - ramp)
    return theta

#@save
def yarn_mscale(s):
    """YaRN's scale of queries and keys, 0.1 ln s + 1 (1 for s <= 1): the
    attention logits grow by its square, the softmax scale stays."""
    return 0.1 * math.log(s) + 1.0 if s > 1 else 1.0
```

The next cell checks the function against what we have just derived. At
scale 1 every scheme must return the base frequencies, interpolation must
be a plain division, and YaRN must give 9 interpolated, 12 blended and 11
untouched pairs. The last check compares our frequencies with the YaRN
initialization of the Transformers library, which rounds the two ends of
the ramp to whole pairs unless it is told otherwise. The plot shows
$\omega_m'/\omega_m$ for each pair; the code writes $\theta$ for $\omega$.

```{.python .input #long-context-scheme-checks}
%%tab pytorch
d_head, L_r2 = 64, 4096  # the reference model's head width and length
theta = d2l.rope_inv_freq(d_head)
same = max((d2l.rope_inv_freq(d_head, scheme=k, s=1) - theta).abs().max()
           for k in ('pi', 'ntk', 'yarn'))
print(f's = 1: max |Δ| {same:.1e}')
pi = d2l.rope_inv_freq(d_head, scheme='pi', s=4)
print(f'PI equals θ/s: {torch.equal(pi, theta / 4)}')
yarn = d2l.rope_inv_freq(d_head, scheme='yarn', s=4, L=L_r2)
ratio = yarn / theta
pairs = [int(m.sum()) for m in (ratio == 1 / 4, (ratio > 1 / 4) & (ratio < 1),
                                ratio == 1)]
print('YaRN pairs: {} interpolated, {} blended, {} untouched'.format(*pairs))
print(f'yarn_mscale(4) = {d2l.yarn_mscale(4):.4f}')
hf, _ = d2l.transformers_yarn(d_head, s=4, L=L_r2, truncate=False)
rounded, _ = d2l.transformers_yarn(d_head, s=4, L=L_r2, truncate=True)
print(f'vs Transformers (truncate=False): {(yarn - hf).abs().max():.1e}; '
      f'truncate=True differs by {(yarn - rounded).abs().max():.1e}')
assert same < 1e-6 and (yarn - hf).abs().max() < 1e-6  # as derived
assert torch.equal(pi, theta / 4) and pairs == [9, 12, 11]
ntk = d2l.rope_inv_freq(d_head, scheme='ntk', s=4)
d2l.plot(torch.arange(d_head // 2), [pi / theta, ntk / theta, ratio],
         'pair index m', 'θ′ / θ', legend=['PI', 'NTK', 'YaRN'],
         ylim=(0, 1.05), figsize=(4, 2.5))
```

All checks pass, and the scale on queries and keys is 1.14. The plot shows
the three schemes side by side. PI is the horizontal line at a quarter,
and YaRN is the ramp from one down to a quarter. NTK-aware scaling runs
between them and is mildly wrong at both ends. It slows fast pairs that
needed no change, and it compresses pairs 23 to 30 by less than $s$, so
that they still leave their trained arc, pair 23 by 43% (Exercise
:exref:`ex_lm_long_context-pairs`).

Two warnings for practice. The scheme and the scale are part of the model.
A checkpoint that was extended with one scheme and is served with another
computes angles on which it was never trained, which is why the
checkpoints of this section store both in their configuration. And the
scale on queries and keys must enter once: an implementation that also
lowers the temperature of the softmax sharpens twice.

So far we have only changed which angles the model sees. What the model
does with them is a matter of training and of measurement, and both need
some preparation.

## Schedule and Data

### The Cost of Length

A longer window costs more per token. :numref:`sec_lm_reference_model`
counted the training FLOPs per token as

$$
F(T) = 6N_{\textrm{mm}} + 12LHd_hT,
$$

where $N_{\textrm{mm}}$ is the number of weights in matrices that
multiply, and the second term counts the attention scores of $L$ blocks
with $H$ heads of width $d_h$. The first term does not depend on the
window and the second grows in proportion to it. We write
$a(T) = 12LHd_hT/F(T)$ for the *attention share* of the cost. The next
cell evaluates $F$ and $a$ for the reference model at 4K, 8K and 16K.

```{.python .input #long-context-attention-share}
%%tab pytorch
arch, lengths = d2l.r2_config('r2').arch, (4096, 8192, 16_384)
F_mm = d2l.flops_per_token(arch)  # the weight matrices, no attention scores
cost = {T: d2l.flops_per_token(arch, T) for T in lengths}  # dense scores
half = {T: d2l.flops_per_token(arch, T, causal_half=True) for T in lengths}
flops = ' / '.join(f'{cost[T] / 1e9:.2f}' for T in lengths)
share = ' / '.join(f'{1 - F_mm / cost[T]:.2f}' for T in lengths)
share_half = ' / '.join(f'{1 - F_mm / half[T]:.2f}' for T in lengths)
print(f'F, dense attention: {flops} GFLOP per token at 4K / 8K / 16K')
print(f'attention share: {share} (causal half: {share_half})')
stage, total = 40e6, 100e6  # tokens at 8K, all tokens of the arm
saving = stage * (cost[8192] - cost[16_384]) / (total * cost[16_384])
print(f'{stage / 1e6:.0f}M of {total / 1e6:.0f}M tokens at 8K: '
      f"{saving:+.0%} of the arm's compute")
ratio = d2l.flop_counter_per_token(arch, 16_384) / cost[16_384]
print(f'FlopCounterMode at 16K (dense scores as well): ratio {ratio:.3f}')
assert abs(ratio - 1) < 0.03  # the count agrees with the profiler
print('16K windows, no document mask: '
      f'×{cost[16_384] / cost[4096]:.2f} the FLOPs of 4K windows')
```

A token in a window of 4K costs 1.51 GFLOP, a little under half of it for
attention scores. In a window of 16K it costs 3.55 GFLOP, which is 2.35
times as much, and three quarters of that are scores. The figures in
parentheses are the shares for a kernel that skips the masked upper half
of the score matrix. We keep the convention of the full matrix, and the
profiler agrees with the formula because it counts the same products.

The first consequence is a schedule. A token at 8K costs 2.19 GFLOP, so a
run that spends 40 of its 100 million tokens at 8K before it moves to 16K
saves $0.4\,(1 - 2.19/3.55) = 15\%$ of its compute. Production recipes
lengthen the window in such stages. The largest Llama 3 model went from 8K
to 128K in six of them and moved on whenever short-context evaluations had
recovered and a needle test was solved at the new length
:cite:`Grattafiori.Dubey.Jauhri.ea.2024`. Whether a stage at 8K also
changes the result, and not only the cost, is one of the things we
measure below.

### Data with Long-Range Dependencies

The second consequence concerns what fills the window. A kernel that
computes the whole score matrix, as our count assumes, charges the factor
of 2.35 for every token of a 16K window, whatever the window contains.
Consider what it would contain if we packed it from the reference corpus.
The mean document there has about a thousand tokens
(:numref:`sec_lm_data_path`; the median of six hundred is smaller because
a few pages are very long). A window therefore holds some sixteen
documents, and under the document mask none of them sees another. Such a
window is sixteen short examples laid end to end. It contains no
dependency longer than a document and teaches nothing about distance, at
more than twice the cost per token. Without the mask the tokens do attend
across documents, and what they find there is unrelated text.

A long window needs long documents, then, and we take books and long
scientific papers. Long documents alone are not the answer either.
:citet:`Gao.Wettig.Yen.ea.2025` extended a model of 8 billion parameters
to long windows and found that training on long documents only hurt its
scores on long-context tasks. A mixture with about 40% short data was
best, and masking attention between the documents of a window helped as
well. Our runs mix half long documents with half replay, the share of old
text that :numref:`sec_lm_continued_pretraining` put into a continued run.
Here it consists of short documents, fresh pages of the kind on which the
model was trained, packed under document masks. The two halves are drawn
by the seeded mixture of that section, so the share of a single batch
fluctuates around one half and a resumed run reads what it would have
read. The replay keeps the short-context skills in training while the
long half teaches the new length.

## Three Measurements of Context

Why should one measurement not suffice? The loss is an average over all
tokens, and most tokens of a text can be predicted from their immediate
surroundings. :citet:`Sun.Krishna.Mattarella-Micke.ea.2021` gave
long-range language models more than 2,000 tokens of context and found
that this improved the prediction of a small set of tokens only, chiefly
tokens that could be copied from the distant text. An average over all
tokens is therefore a blunt instrument for the use of distance. The study
of data mixtures cited above makes the same point from the other side: as
its authors raised the share of long documents, perplexity on books kept
improving, while with long documents alone the scores on long-context
tasks fell. So we add two sharper measurements to the loss. One isolates
the tokens for which distant text matters. The other plants the distant
dependency itself, and we begin with it, since the opening has already
used it.

### Needle Recall by Gap

A *needle* is a line `key value` of two common words, each a single
token, inserted at a line break of a held-out book. A window receives
eight needles. After the window comes the query, a line break followed by
one of the keys, and the answer is the next token.

We compare the model's scores for the eight values of the window and call
the share of queries on which the right value wins the *recall*. A guess
is right with probability 1/8. No key or value of a window occurs in its
text, so each query has one right answer.

The quantity of interest is the *gap*, the number of tokens from the query
back to the value. Gaps are drawn log-uniformly between 32 tokens and
nearly the whole window, and we report recall in octave bins of the gap:
32 to 64 tokens, 64 to 128, and so on up to the window.

Why index by gap, when needle tests usually report the length of the
window and the depth of the needle in it? Because the gap is what
attention has to bridge. A value 200 tokens before the query poses the
same task in a window of 4K as in one of 16K, and bins of gap put models
with different windows on one axis. The task is the easiest member of the
family of synthetic tasks that RULER :cite:`Hsieh.Sun.Kriman.ea.2024`
assembled for measuring context: one step of literal copying. A model that
fails it at some gap has no claim to that distance. A model that passes
has shown that it can copy, and no more.

```{.python .input #long-context-recall-task}
%%tab pytorch
#@save
def needle_windows(tokenizer, L, n, seed=0, n_needles=8):
    """n needle windows of L tokens: test-book text with n_needles lines
    '<key> <value>' inserted after line breaks. The prefix holds the first
    L - 2 tokens; the query of needle j is '\\n<key j>' at positions L - 2
    and L - 1, its answer value j. A needle's gap runs from its value to
    the query (L - 1), log-uniform in (32, L - 64]. Returns
    Needles(prefix (n, L - 2), keys (n, k), values (n, k), gaps (n, k), nl)."""
    nl, = d2l._encode(tokenizer, '\n')
    key_pool, value_pool = d2l.needle_pools(tokenizer)
    text = d2l.test_books(n, L - 3 - 3 * n_needles, seed, tokenizer)
    ends, out = d2l._line_ends(tokenizer), ([], [], [], [])
    for i, t in enumerate(text):
        g = torch.Generator().manual_seed(seed * 1_000_003 + L * 1009 + i)
        gaps, at = d2l._needle_slots(ends[t], L, n_needles, g)
        words = d2l._text_words(tokenizer, t)
        keys = d2l._needle_pick(key_pool, words, t, n_needles, g)
        values = d2l._needle_pick(value_pool, words, t, n_needles, g)
        lines = torch.tensor([[k, v, nl] for (_, k), (_, v) in
                              zip(keys, values)])
        parts, prev = [], 0
        for j, a in enumerate(at.tolist()):  # after text token a
            parts += [t[prev:a + 1], lines[j]]
            prev = a + 1
        for x, v in zip(out, (torch.cat(parts + [t[prev:]]), lines[:, 0],
                              lines[:, 1], gaps)):
            x.append(v)
    return d2l.Needles(*map(torch.stack, out), nl)
```

Before any model is measured, the probe itself is tested. An *oracle*
that looks up the last earlier occurrence of the queried key and copies
the token after it must score 100% at every length. Every word of the two
pools must be a single token in the form in which a window uses it. No key
or value may occur in the text of its window, and every needle must sit
where its gap says and be the only one of its kind in the window. These
four are what the output calls the pilot checks. Finally, the octave bins
must partition the queries.

```{.python .input #long-context-task-checks}
%%tab pytorch
nd = {n: d2l.needle_windows(tok, n, 20) for n in (4096, 16_384)}
w, (keys, values) = nd[16_384], d2l.needle_pools(tok)
print(f'window: {w.prefix.shape[1] + 2:,} tokens, {w.keys.shape[1]} '
      f'needles, gaps {int(w.gaps.min()):,} to {int(w.gaps.max()):,}; '
      f'{len(keys):,} keys, {len(values):,} values')
oracle = {}
for length, w in nd.items():
    checks = d2l.needle_diagnostics(tok, w)
    assert all(checks.values()), checks  # the pilot's checks of a miss
    rec = d2l.needle_oracle(w)
    assert d2l.recall_by_gap(rec, length)['n'].sum() == len(rec)  # bins
    oracle[length] = rec['correct'].mean()
print('oracle copier: ' + ', '.join(f'{h:.0%}' for h in oracle.values())
      + ' at 4K, 16K; the pilot checks hold at both')
```

Over twenty windows of 16K the gaps range from 34 to 16,000 tokens, the
needles are drawn from 359 keys and 1,829 values, and the oracle is never
wrong.

A probe can still fail for a reason that has nothing to do with context.
Suppose that we had written each needle as a sentence, "The value of amber
anchor is 48213.", and asked with "The value of amber anchor is". This
looks more natural, but it asks for two things: to find a key of two
words, and then to reproduce a number that is several tokens long. The
next table compares this template with our one-step needle (the column
`one-hop`) on the same 200 book windows of 1K tokens, short enough to lie
inside the trained window of every model in it. The rows are the oracle,
the 25M-parameter model of the small preset (`t1`), the reference model
(`r2`) and Qwen3-0.6B-Base, the released base model that
:numref:`sec_lm_continued_pretraining` continued. The last column is the
difference between the formats, paired by item.

```{.python .input #long-context-format-table}
%%tab pytorch
probe = d2l.lc_probe_runs(t1_steps=(509, 1017, 1526),
                          r2_steps=(500, 1000, 2000, 3000, 4000, 6000))
d2l.show_lc_format(probe)
```

The two models of this chapter fail the template: the reference model
answers at the guessing rate and the small model below it. (Below is
possible: the queried line sits in the middle of the window, so a model
that returns the value of the latest line, as the small one presumably
does, is almost always wrong.) On the one-step needle the same models, on
the same windows, are right in about seven and about four cases of ten.
Qwen3-0.6B-Base solves both formats almost always, so the template is
solvable. It is too hard for models of our size for reasons of format. Had
we used it, we would have reported that the reference model retrieves
nothing 500 tokens back, which is false. A probe measures a skill of
format and a skill of distance together, and the format should be so easy
that only the distance is left.

We now ask how far a model copies. The plot below shows recall against the
gap for checkpoints of the two runs of :numref:`sec_lm_reference_model`,
each at its trained length: the small preset at 1K and the reference model
at 4K. To summarize such a curve in one number, we define the *reach* of a
model as the upper edge of the largest octave bin up to which every bin
has a lower 95% Wilson bound of at least 0.5. A weaker threshold gives a
second number: recall is *detectable to* the largest bin up to which every
lower bound exceeds 0.25, twice the guessing rate. Both thresholds are
conventions of this section, fixed before the runs. The dotted lines of
the plot mark them, and the dashed line marks the guessing rate.

```{.python .input #long-context-reach-train}
%%tab pytorch
d2l.show_reach_train(probe)
```

Copying appears early and abruptly. At step 509 the small model is at the
guessing rate for every gap, and at step 1,017 it finds six values in ten
at the shortest gaps. The reference model finds one value in five at step
500, already above chance, and seven in ten by step 1,000. This is
presumably the formation of induction heads, the two-layer circuit of
:numref:`sec_what-attention-computes` that finds an earlier occurrence of
the current token and copies what followed it. We have not opened the
checkpoints to look for the circuit, but
:citet:`Olsson.Elhage.Nanda.ea.2022` observed the same sudden onset early
in training. Two runs are no basis for a law in steps or in tokens, and we
claim none.

Reach is another matter. Once copying exists, it extends to longer gaps
slowly. Between step 1,000 and step 6,000 the reference model's recall 256
to 1K tokens back rises by 0.1, and its reach, 1,024 tokens at four
checkpoints in a row, is 2,048 only at the last. Even then the far half of
its own window is out of reach, as the opening showed. A likely reason is
the data: under the document mask a token can copy only from its own
document, and few documents of the reference corpus offer anything 2K
tokens back.

The number itself is fragile. The reference model's recall 1K to 2K back
is close to one half, which is where the threshold sits. Its reach
therefore reads 2,048 on the 500 windows used here and 1,024 on the 250
windows of a later table. Reach summarizes a curve. When two models must
be compared, we compare their recall on the same queries.

### Loss by Position and the Long-Context Gain

The other two measurements use natural text. The *loss by position* is the
mean next-token loss over the positions of a bucket, here the four
quarters of a 16K window. Positions within one book are not independent,
so its intervals resample whole windows.

The *long-context gain* isolates the tokens to which Sun et al. pointed.
Take a rare word, by which we mean a token outside the 2,000 most frequent
that spells a word of three or more letters, and suppose that it has
occurred before in the window, more than 256 tokens back. Score it twice:
once given the whole window before it, and once given a short context that
does not contain the earlier occurrence. For the short context we slide a
window of 256 tokens in steps of 128, so that every token sees its last
128 to 256 tokens. The gain is the second loss minus the first, averaged
over such tokens in bins of the gap. It is positive when the model
predicts the repeated word better for having the whole window.

```{.python .input #long-context-measures}
%%tab pytorch
#@save
def nll_by_position(model, windows, edges, ctx=None):
    """Mean next-token loss (nats) of windows (n, T + 1) in each position
    bucket [edges[k], edges[k + 1]), with a 95% interval from resampling
    whole windows: DataFrame(bucket, nll, lo, hi)."""
    nll = d2l.window_nlls(model, windows, ctx).double()  # (n, T)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        part = nll[:, lo:hi]
        rows.append((d2l.bucket_name(lo, hi), *d2l.window_ci(
            part.sum(1), torch.full((len(part),), float(hi - lo)))))
    return pd.DataFrame(rows, columns=['bucket', 'nll', 'lo', 'hi'])

#@save
def long_context_gain(model, windows, short_len, long_len, min_gap,
                      rare_ids, edges):
    """Loss drop (nats) from seeing the whole window of long_len tokens
    instead of the last short_len / 2 to short_len tokens, on rare tokens
    whose previous occurrence lies at least min_gap back, per gap bucket
    (edges[k], edges[k + 1]]: DataFrame(bucket, gain, lo, hi, n)."""
    windows = torch.as_tensor(windows)[:, :long_len + 1]
    gain = (d2l.sliding_nlls(model, windows, short_len)
            - d2l.window_nlls(model, windows))
    gap = d2l.repeat_gaps(windows, rare_ids)  # 0: no earlier occurrence
    pairs = list(zip(edges[:-1], edges[1:]))
    sums, counts = d2l.gain_sums(gain, gap, pairs, min_gap)
    rows = [(d2l.bucket_name(lo, hi), *d2l.window_ci(sums[:, k],
                                                     counts[:, k]),
             int(counts[:, k].sum())) for k, (lo, hi) in enumerate(pairs)]
    return pd.DataFrame(rows, columns=['bucket', 'gain', 'lo', 'hi', 'n'])
```

Both functions are checked on cases with known answers. The bucket means
must average to the loss over the whole window. For the gain we build a
sequence of 1,024 distinct random tokens from a vocabulary of
$V = 2{,}048$, followed by the same tokens again. A model that copies, the
induction head as an oracle, should gain $\ln V = 7.62$ nats on the second
half, because without the first half every token there is one of $V$
equally likely ones. A model that ignores its context should gain nothing.

```{.python .input #long-context-measure-checks}
%%tab pytorch
edges = range(0, s * L + 1, L)
parts = d2l.nll_by_position(model, books[:4], edges)
whole = d2l.nll_by_position(model, books[:4], [0, s * L])
gap = abs(parts['nll'].mean() - whole['nll'][0])
print(f'bucket means average to the total: |Δ| {gap:.1e}')
assert gap < 1e-6
V, T, short = 2048, 2048, 256  # vocabulary, window, short context
torch.manual_seed(0)
x = torch.stack([torch.randperm(V)[:T // 2] for _ in range(8)])
repeat = torch.cat([x, x, x[:, :1]], 1)  # every token again T / 2 later
gain = {name: d2l.long_context_gain(
            m, repeat, short_len=short, long_len=T, min_gap=short,
            rare_ids=torch.arange(V), edges=[short, T])['gain'][0]
        for name, m in (('oracle', d2l.CopyOracle(V)),
                        ('unigram', d2l.UnigramModel(V)))}
print(f'long-context gain: oracle {gain["oracle"]:+.2f} nats, '
      f'unigram {gain["unigram"]:.3f}')
assert gain['oracle'] > 0.99 * math.log(V) and abs(gain['unigram']) < 1e-3
```

### The Baseline without Training

Before we can measure anything we need text, and the next table lists it.
The first three rows are the training mixture that we asked for above.
Its long half consists of 456 books of the PG-19 collection
:cite:`Rae.Potapenko.Jayakumar.ea.2019`, public-domain texts with a median
length of 80,000 tokens, and of 858 scientific papers of at least 8K
tokens from the peS2o corpus. The short replay consists of web pages from
the same source as the reference corpus, none of which the reference run
has read. The last row holds a hundred further books of PG-19 that no run
reads. Every loss and every needle measurement on books in this section
cuts its windows from them at seeded random offsets, the same for every
model that shares the reference tokenizer.

```{.python .input #long-context-data}
%%tab pytorch
long = d2l.long_data('t2')
print(long.table.to_string(index=False, formatters={
    'documents': '{:,}'.format, 'tokens': '{:,}'.format,
    'median length': '{:,.0f}'.format}))
```

We can now complete the experiment of the opening: every scheme at scale
4, without training, on 64 loss windows and 250 needle windows of 16K
tokens. The table asks two things of each scheme. Does the loss stay level
from the first quarter of the window to the last? And does the model still
copy across a short gap, 128 to 256 tokens? The row `none` runs the model
beyond its window with no scaling at all, and the last row is YaRN without
its scale on queries and keys. The entries after `±` are the half-widths
of 95% intervals.

```{.python .input #long-context-zeroshot}
%%tab pytorch
SCHEMES = {'none': dict(scheme='none', s=4), 'PI': dict(scheme='pi', s=4),
           'NTK': dict(scheme='ntk', s=4), 'YaRN': dict(scheme='yarn', s=4),
           'YaRN, mscale 1': dict(scheme='yarn', s=4, mscale=1.0)}
zs = d2l.lc_zeroshot('r2', schemes=SCHEMES, lengths=(4096, 16_384))
d2l.show_lc_zeroshot(zs)
```

Without scaling, the model loses 2.6 nats by the last quarter of the
window. It no longer copies across a short gap either, although RoPE is
relative and a gap of 200 tokens looks the same at position 16K as at
position 300. What has changed is presumably the 12K tokens further back,
whose keys now compete for attention at angles that the slow pairs have
never seen. PI makes the loss flat, at 4.9 nats where the model had 3.55,
and retrieves nothing, as in the opening. NTK-aware scaling keeps the loss
of the first quarter and loses a third of a nat by the last, as one would
expect of a scheme that lets some pairs leave their arc, and it does not
copy either.

YaRN is in another class. Its loss is flat at 3.59, within 0.04 nats of
the unscaled model in its own window, and it finds four values in five at
short gaps. So does the unscaled model at 4K, which is the control in the
line under the table. The last two lines compare YaRN with the other
schemes on the same windows and queries. Their recall is taken over all
gaps of 32 to 512 tokens, which we call *near recall* from here on. They
confirm the order: on near recall by a wide margin, on the loss by more
than a nat against PI and by a resolved 0.03 nats against NTK-aware
scaling. And the scale on queries and keys is no detail: without it recall
at the short gap falls from 0.81 to 0.55 and the reach to zero.

The last column holds the surprise of the table. The reach of YaRN is
8,192 tokens, and the same model without scaling reaches 1,024 inside its
window. How can a rescaling that trains nothing lengthen the distance
across which a model copies?

Here is a reading that fits the numbers. YaRN divides the angles of the
nine slowest pairs by four, so a gap of 6K tokens presents them with the
angles that a gap of 1.5K presented in training. The fast pairs have
turned many times at either gap and tell the two apart no better than they
did before. To the slow pairs, the text has moved four times closer. The
unscaled model finds about half of the values 1K to 2K back and fails 2K
to 4K back. YaRN without training finds two in three 4K to 8K back, an
octave that the table omits, and fails 8K to 16K back. Its curve looks
like the original stretched by four and, if anything, a little raised.

The frequencies are not the whole explanation. The last row of the table
has the same frequencies without the scale on queries and keys, and its
reach is zero. We therefore hold the reading loosely. If it is right,
scaling moves the range that a model has to longer gaps and creates none.
It also joins what we said about the data: the slow pairs never learned
to copy at large angles because few documents asked them to, and YaRN
lends them angles at which they did learn.
Exercise :exref:`ex_lm_long_context-scale-reach` tests the reading at
other scales.

## The Trained Arms

### The Length Schedule

We now train. There are three arms, runs that differ only in how the window
is extended. Each starts from the final checkpoint of the reference run and
reads 100M tokens, about 3% of what the model had read before. Two arms
train at 16K from the first step, one with PI and one with YaRN. The third
is a progressive YaRN arm that reads its first 40M tokens at 8K with scale
2 and the rest at 16K with scale 4.

The recipe follows from the situation. The model is trained already, so
the learning rate is low: $10^{-4}$, a sixth of the peak of the reference
run, held constant after 20 steps of warmup and decayed linearly to zero
over the last 15% of the steps. The optimizer starts with fresh moments,
since a checkpoint holds weights and no optimizer state, and the warmup is
what such a cold start needs (:numref:`sec_lm_continued_pretraining`). A
batch holds 262,144 tokens, sixteen windows of 16K, on average half of
them from long documents and half replay. PI and YaRN are run with three
seeds of the data order, and the progressive arm with one.

```{.python .input #long-context-schedule}
%%tab pytorch
ARMS = {  # stages: (window T, RoPE scale s, share of the tokens)
    'PI': dict(scheme='pi', stages=((16_384, 4, 1.0),), seeds=(0, 1, 2)),
    'YaRN': dict(scheme='yarn', stages=((16_384, 4, 1.0),), seeds=(0, 1, 2)),
    'YaRN-prog': dict(scheme='yarn', stages=((8_192, 2, 0.4),
                                             (16_384, 4, 0.6)), seeds=(0,))}
TOKENS = 100_000_000
print(f'{"arm":<10} {"stage 1":<20} {"stage 2":<20} {"tokens":<7} seeds')
for arm, a in ARMS.items():
    stages = [f'{T // 1024}K × {share * TOKENS / 1e6:.0f}M, s = {sc}'
              for T, sc, share in a['stages']] + ['-']
    print(f'{arm:<10} {stages[0]:<20} {stages[1]:<20} '
          f'{TOKENS / 1e6:<7.0f} {len(a["seeds"])}')
```

### Three Arms at 16K

The next table has one row per arm, averaged over its seeds. It is wide,
so let us say first where the question of this section sits in it: in the
middle column, `16K − 4K ctx`. Do the tokens beyond 4K help? The column
takes the targets in the second half of each window and scores them
twice, once given the whole window and once given less. The lesser
context is a window of 4K that slides in steps of 2K, so that each target
sees only its last 2K to 4K tokens. The column prints the first loss
minus the second, and a negative value means that the context further
back helps. We explain the other columns as we read them.

Two rows serve as references. The row `base` is the reference model scaled
by PI without training, with the validation loss of the unscaled model.
Qwen3-0.6B-Base, whose authors trained it on windows of 32K
:cite:`Yang.Li.Yang.ea.2025`, has recall only, since its losses are in the
tokens of another tokenizer.

```{.python .input #long-context-arms}
%%tab pytorch
lc = d2l.lc_arms(ARMS, base='r2', tokens=TOKENS, seq_len=16_384,
                 batch_tokens=262_144, peak_lr=1e-4, warmup=20,
                 decay_frac=0.15, long_share=0.5)
d2l.show_lc_table(lc)
d2l.plot_lc_train(lc.logs)
```

Let us take the measurements in turn, beginning with the loss. We pass
over the first column, the validation loss inside the old window, until
we ask what the extension cost. The column `NLL 12-16K` is the loss in
the last quarter of 16K windows of the test books. All three arms end
between 3.15 and 3.17 nats there, where PI had begun at 4.9 and YaRN at
3.6. This is below the 3.55 of the unscaled model in its own window, and
we should not credit the length with the difference. The arms have read
fifty million tokens of long documents in the meantime, most of them
books. Their loss in the first quarter of the window, which needs no long
context at all, has fallen to about 3.2 as well.

The column that isolates the length is the one we singled out. Context
beyond the last 2K to 4K tokens now lowers the loss by 0.02 nats, where
in the row of the model without training it raises the loss by about as
much. The sign has turned and the interval is far from zero. The effect
is small.

Recall separates the schemes. The column `near` is near recall, and YaRN
keeps the recall of about 0.8 at short gaps that it had before training,
while PI has come most of the way back from chance, to 0.67. The column
`far` is *far recall*, the recall over all gaps of 4K to 16K, and there
every arm finds about one value in four, twice the guessing rate. This
average covers two octaves that differ, as the curves below will show: the
arms find about two values in five 4K to 8K back and are at the guessing
rate beyond 8K.

The last two columns say the same in thresholds. The reach is 512 tokens
for PI and 4,096 for YaRN, and recall is detectable to 8,192 tokens for
every arm and no further. Qwen3-0.6B-Base finds three values in four
beyond 4K, and its reach is the whole window. The probe can be solved at
16K, then. Our extended model does not solve it.

The line under the table compares the progressive arm with one-shot YaRN
at seed 0 of each, and the two cannot be told apart. On the loss, on near
recall and on far recall the paired differences are at most 0.01, with
intervals that include zero. The plot shows the training loss of each
arm's first seed, with a dotted line where the progressive arm switches to
16K. Its curve coincides with that of one-shot YaRN from the first step,
and there is nothing to see at the switch. The stage at 8K saved 15% of
the compute at no cost that we can measure, with one seed of each arm. The
two reaches, 2,048 and 4,096, look like a difference and are none: they
are thresholded readings of two curves that the paired comparison cannot
separate.

The training curves also show what PI costs. It starts well over a nat
above YaRN and needs about 30M tokens to come down to it, and even then a
sliver stays between the curves. At the end of the run the table shows PI
0.02 nats behind on the test books.

The next two panels show the two loss measurements. On the left is the
loss by position for the three trained arms and for the two schemes
without training. On the right is the loss of the targets in the second
half of each window as a function of the context they are given. A
context of $c$ tokens is again a window that slides by half its length, so
that each target sees its last $c/2$ to $c$ tokens, and the curve is drawn
relative to its value at $c = 256$. Its unit is bits per byte
(:numref:`subsec_lm_bpb`), so that Qwen3-0.6B-Base with its own tokenizer
can be drawn in the same panel. A model that accepts context without using
it gives a flat line on the right. The legend, in which *zero-shot* means
without training, has the colours of the right panel. In the left panel
the models are best told apart by their level: the trained arms lie near
3.2 nats, YaRN without training near 3.6 and PI without training near
4.9.

```{.python .input #long-context-position}
%%tab pytorch
d2l.show_lc_loss(lc)
```

On the left, every curve is level or falls slightly with the position.
None of these models, trained or not, has trouble at the new positions as
such, and they differ in their level. On the right, PI without training is
the only model for which more context is worse. YaRN without training
profits from the first 4K tokens of context at least as much as the
trained arms and then turns up slightly, whereas the curves of the trained
arms keep falling to the full window. That last step, from 4K to the whole
window, is what training at 16K added. Most of what context gives, it
gives within the first thousand tokens. Qwen3-0.6B-Base gains more at
every length, with one reservation: the books of PG-19 are public and are
probably among its training data, which flatters its loss. Its needle
recall is not affected, since the needles are random.

### Retrieval before and after Training

We turn to recall against the gap, and we bring one question to it. The
unscaled model lost its recall in the last octave of its window, 2K to 4K
back. Has the extension removed that collapse, or only moved it to the
last octave of the new window? The left panel shows the arms at 16K and
the right panel the same models inside the old window at 4K, with Wilson
bands. The curve named `base` is PI without training on the left and the
unscaled model on the right, and the grey curve is Qwen3-0.6B-Base. The
cell also contains the definition of reach as a function, and it prints
the reach of each arm at seed 0.

```{.python .input #long-context-recall-grid}
%%tab pytorch
#@save
def reach(bins, lo=0.5, strict=False):
    """The upper edge of the largest octave bin of gap up to which every
    bin's lower 95% Wilson bound is at least lo (above lo if strict); 0
    when the first bin fails."""
    b = bins.sort_values('gap_lo')
    ok = (b['lo'] > lo if strict else b['lo'] >= lo).to_numpy()
    k = len(ok) if ok.all() else int(ok.argmin())  # bins that pass
    return int(b['gap_hi'].iloc[k - 1]) if k else 0

d2l.show_lc_recall(lc, reach)
```

At 16K the two YaRN arms lie on top of each other. They find more than
four values in five at gaps up to 256 tokens, about three in five between
512 and 2K and about two in five between 4K and 8K. Beyond 8K they are
back at the guessing rate. PI runs about a tenth below them until the
curves nearly meet between 4K and 8K. The answer to our question is
therefore that the collapse has moved. It sat in the last octave of the
4K window, and it now sits in the last octave of the 16K window.
Qwen3-0.6B-Base shows that it need not be there at all. This model falls
from 0.99 at the shortest gaps to three in four at the longest, so a
model four times the size of ours, given a long-context stage by its
authors, bridges the whole window.

The right panel shows what the extension did inside the old window. At
4K the unscaled model collapses in its last octave and the extended
models do not. The printed differences, `far − base top octave`, put a
number on this. They compare unlike things: an arm's far recall, which is
the mean of its last two octaves at 16K, is set against the unscaled
model's recall in the one last octave of its window at 4K. Each arm finds
7 to 9 points more beyond 4K than the unscaled model found 2K to 4K back.

We should not credit the training with this improvement. YaRN without
training already found about seven values in ten 2K to 4K back in a window
of 4K, and the trained arms' curves in the right panel end below that. So
the comparison that matters is one that the table of arms cannot make,
since its `base` row is the weakest baseline, PI without training. Let us
set the trained YaRN arm against YaRN without training.

Before training, YaRN found about two values in three 4K to 8K back, and
its reach was 8,192 tokens. After 100M tokens of training the curve above
shows about two in five in that octave, and the reach is 4,096. Training
improved every loss in the table, and it took away part of the retrieval
at a distance that the rescaled model had before. Of our own models, the
one that retrieved furthest is the one that we did not train.

We warned against comparing two reaches, so let us make sure of this
pair. The 250 windows of the model without training are the first 250 of
the 500 on which each trained seed is scored, so every query that it
answered was also put to the trained arm. The larger sample favours the
trained arm: more queries narrow the intervals, which makes a threshold
easier to pass, and the trained arm fails the threshold that the model
without training passed. And with some two hundred queries in the octave
even in the smaller sample, two in three and two in five are far apart.
What no cell prints yet is the difference paired by query, and
Exercise :exref:`ex_lm_long_context-reach-lost` begins with it.

We did not expect this, and we have not established its cause. The
evaluations made during training, which the next subsection reads in
full, give one clue. They are coarse, with 50 needle windows each. But in
all three seeds far recall is already lower at the first evaluation,
after 17M tokens, than it was before the first step, and it stays at that
level to the end. Whatever was lost was lost within the first sixth of
the run.

That ranks the candidate explanations. The first is the start of the run.
A learning rate of $10^{-4}$, reached within 20 steps by an optimizer
with fresh moments, may disturb the heads that copy before the loss has
anything to say about it. :numref:`sec_lm_continued_pretraining` watched
such a start on another model at this rate: without replay the loss on old
text had made most of its rise after six steps, and a quarter of replay
cut that early rise to a quarter. The authors of YaRN fine-tuned at
$2 \times 10^{-5}$, a fifth of our rate.

The second is the data. Books may offer too little reward for literal
copying across thousands of tokens, and replay offers none. The third is
the length of the run. The recipes cited above train at the new length
until retrieval at that length succeeds, and they spend far more tokens
on it than we did. Qwen3 had hundreds of billions, SmolLM3 a hundred
billion (:numref:`sec_lm_continued_pretraining`) and the largest Llama 3
model about 800 billion, against our hundred million. A hundred million
may simply be too few, with the loss of reach a passing stage, although a
loss that is complete after a sixth of the run and level afterwards does
not look like one. Each of these can be tested
(Exercise :exref:`ex_lm_long_context-reach-lost`).

Until then the result stands as measured: under this recipe, training at
16K improved what the loss measures and did not improve retrieval beyond
4K. The practical consequence does not wait for the cause. Measure recall
by gap before training and after it, because no loss in the table would
have shown what was lost.

### The Gain on Repeated Words

The third measurement is the long-context gain, per octave of the gap
between a rare word and its previous occurrence.

```{.python .input #long-context-gain}
%%tab pytorch
d2l.show_lc_gain(lc)
```

The gain is positive at every gap and for every arm, and the arms do not
differ. A rare word that last occurred some 300 tokens ago is predicted
1.5 nats better with the whole window than with the short context alone.
One that last occurred 10K tokens ago is predicted 0.1 nats better. This
fits the 0.02 nats that the far context gives on average over all tokens:
rare words that return after such a gap are few, and each gains little.

The gain has a limit that the needle does not have. It compares the whole
window with the last 128 to 256 tokens, so everything between
contributes, and not only the previous occurrence. A word last seen 10K
tokens ago may be easier to predict because the last 2K tokens are about
the same subject. The gain at a large gap is therefore an upper bound on
what the model takes from that distance
(Exercise :exref:`ex_lm_long_context-gain`). It is positive 8K to 16K
back, where needle recall is at the guessing rate, and by itself that
proves little. The column `16K − 4K ctx` is the better witness, because
its comparison already contains the last 2K to 4K tokens. Together the
two say that the trained model takes a little from text several thousand
tokens back. Whether any of it comes from beyond 8K, where the needle
finds nothing, neither of them can tell.

### Order of Recovery

In which order do the three measurements come back? During training, each
arm was evaluated before its first step and then every 64 steps, about
17M tokens, on 50 needle windows and 16 test windows of 16K. The table
gives the number of tokens after which each of four criteria is first
met:

- **loss:** the loss in the last quarter of the window is within 0.05
  nats of the unscaled model's loss in its own window, on the same books;
- **near recall:** its lower Wilson bound is at least 0.5;
- **far recall:** its lower Wilson bound is above 0.25;
- **gain:** the long-context gain beyond 4K has a lower bound above zero.

An entry `at start` means that the criterion held before the first step.
The first stage of the progressive arm is evaluated at 8K and is not
counted.

```{.python .input #long-context-first-steps}
%%tab pytorch
MARGIN = 0.05  # nats above the base's loss on its trained window
d2l.show_lc_first_steps(lc, margin=MARGIN)
```

Only PI has an order to read, and it is the same in all three seeds. The
loss and the gain meet their criteria at the first evaluation, after 17M
tokens. Near recall follows after 50M to 67M tokens, and far recall is not
reached within the 100M. Somebody who watched the loss alone would have
declared the extension complete after a sixth of the run, two or three
evaluations before the model could again copy across a few hundred
tokens. The loss criterion is also the most lenient of the four, because
the arms are learning the books while they learn the length.

YaRN meets all four criteria before the first step and so gives no order,
and the progressive arm meets all four at its first evaluation at 16K. A
table of first crossings has a blind spot, however. It cannot show a
measure that falls, and YaRN's far recall, as we saw, was lower at every
later evaluation than at the start.

Where the measurements can be ordered, then, the loss recovers first and
retrieval last. A loss that has recovered overstates what the model can do
with its length.

### The Cost at Short Context

An extension should not damage what the model could do before. The next
table gives, for each arm, the change from the base in three quantities.
The first is the validation loss on the reference corpus at 4K, which was
the first column of the table of arms. The second is the mean accuracy on
the five multiple-choice tasks of :numref:`sec_lm_reference_model`, with
at most 2,000 items of each. The third is near recall at 4K. The
intervals are paired by window, by item and by query.

```{.python .input #long-context-short-cost}
%%tab pytorch
d2l.show_lc_short(lc)
```

There is a cost, and for YaRN it is small. Its validation loss at 4K is
0.01 nats above the base and that of PI 0.03 nats, both resolved, which
is to say that their intervals exclude zero. On the tasks PI loses about
0.8 points. YaRN loses about half a point, which is at the edge of what
this suite resolves, since its interval reaches zero, and the progressive
arm's loss of similar size is not resolved. PI also loses 8 points of
near recall inside the old window, and YaRN none. The cost has a
counterpart at full scale. The two long-context stages of SmolLM3, which
:numref:`sec_lm_continued_pretraining` read from its public checkpoints,
raised its bits per byte on web text by about half a percent together,
which is also the order of YaRN's 0.01 nats on a loss of 3.03. Llama 3
left a stage when its short-context evaluations had recovered completely.
By that standard 100M tokens were not quite enough for either scheme.

### Seeds at Small Scale

Three seeds bound the difference between two schemes only loosely. We
therefore repeat the comparison where seeds are cheap: on the model of the
small preset, trained at 1K, extended to 4K with 16M tokens per arm and
five seeds of the data order. The rule for reading the differences is
fixed beforehand. Every seed is scored on the same evaluation windows, so
each difference between YaRN and PI gets two intervals, one over the seeds
and one from resampling the windows, and we claim a direction only where
both exclude zero. The output prints the wider of the two and names it.

```{.python .input #long-context-t1}
%%tab pytorch
ARMS_T1 = {  # the t1 checkpoint (trained at 1K) to 4K; seeds: data order
    'PI': dict(scheme='pi', stages=((4096, 4, 1.0),), seeds=(0, 1, 2, 3, 4)),
    'YaRN': dict(scheme='yarn', stages=((4096, 4, 1.0),),
                 seeds=(0, 1, 2, 3, 4)),
    'YaRN-prog': dict(scheme='yarn', stages=((2048, 2, 0.4),
                                             (4096, 4, 0.6)), seeds=(0,))}
t1 = d2l.lc_arms(ARMS_T1, base='t1', tokens=16_000_000, seq_len=4096,
                 batch_tokens=65_536)
d2l.show_lc_seeds(t1, lc, 'YaRN', 'PI')  # T2 never uses the stand-in
```

The table has the columns of the table of arms, with the small model
scaled by PI without training as its `base` row, and one more: recall 32
to 64 tokens back inside the old window of 1K. The small scale repeats
the reference scale in miniature. Training brings the loss at the new
positions from 5.3 to about 4.0 nats, YaRN ends with a reach of 512
tokens and PI with none, and recall beyond the old window is again about
twice the guessing rate. Here the extension has also cost some copying
inside the old window: the small model found 0.76 of the values 32 to 64
tokens back before, and finds 0.69 after YaRN and 0.60 after PI.

The lines under the table carry the comparison, with T1 for the small
scale and T2 for the reference scale. With five seeds YaRN is ahead of PI
on all three measures, by 0.05 nats of loss, 0.10 of near recall and 0.05
of far recall. At the reference scale it is ahead by 0.02 nats and by
0.13 of near recall, and the far recalls differ by less than 0.03.

Between the two schemes, then, the choice is easy. YaRN is better before
training, better after it on the loss and on near recall at both scales,
less costly at short context, and worse on no measure. Use it with its
scale on queries and keys.

## Toward a Million Tokens

Released models advertise windows of a hundred thousand tokens and of a
million. What separates them from our 16K? In part it is effort, three to
four orders of magnitude more tokens in the long-context stage, as we
have seen. Whether more tokens, a gentler start, a larger model or other
data would close our gap, these runs cannot say. They offer three
observations: reach grew slowly while the model was pretrained at 4K, it
shrank when we continued the training at 16K, and a model four times
larger, with a long-context stage of its authors, reaches 16K.

In part it is arithmetic. By the formula for $F(T)$, a token in a window
of a million costs about 170 GFLOP, more than a hundred times a token at
4K, and nearly all of it is attention scores. The keys and values that
the reference model caches for one sequence (:numref:`sec_kv-cache`) take
18,432 bytes per token, which makes about 18 GB at that length. Models
with such windows do not compute dense attention over all of it, and
sparse and linear forms of attention are a subject of
:numref:`chap_lm_architectures`.

The measurement has to grow as well. A needle is the easiest long-context
task there is. Suites such as HELMET :cite:`Yen.Gao.Hou.ea.2025` test
question answering, summarization and retrieval-augmented generation over
long inputs, and their authors report that synthetic tests do not reliably
predict those scores. Whether a model that finds a needle a million tokens
back can also follow an argument across a book is a question that none of
our three measurements answers.

## Summary

A model has three lengths: the window it accepts, the window on which it
was trained, and the distance across which it retrieves. Rescaling RoPE
changes the first in one line, and of the three schemes YaRN alone left
the reference model intact at 16K without any training. Training at 16K
costs 2.35 times as much per token as at 4K and, by published experience,
needs long documents mixed with short ones; a first stage at 8K saved 15%
of the compute with no measurable difference. We measured context by the
loss at each position, by the gain on rare repeated words and by the
recall of planted needles as a function of their gap. After
100M tokens the loss had recovered first and context beyond the last few
thousand tokens lowered it by 0.02 nats, but retrieval reached 4K at
best, and for YaRN it reached less far than before training. A loss that
is flat across a window shows that the model tolerates the window, and
only a task that needs distant tokens shows whether the model uses them.

## Exercises

1. **Pairs and turns.** Let $r_m = T_0\omega_m/2\pi$ be the number of
   turns of RoPE pair $m$ within the trained window.
    1. Derive the pair index $m(r)$ at which a pair turns $r$ times, and
       verify the counts 9, 12 and 11 for $d_h = 64$ and
       $T_0 = 4{,}096$. What are the three counts for heads of width 128,
       for which YaRN's bounds of 1 and 32 turns were chosen?
    1. Show that NTK-aware scaling multiplies $\omega_m$ by
       $s^{-2m/(d_h-2)}$. For $s = 4$ and $d_h = 64$, by which factor
       does the largest angle that pair $m$ meets in a window of $sT_0$
       exceed the largest it met in training? Which pairs leave their
       trained arc, and which pair leaves it furthest?
    1. Which pairs meet a new angle under YaRN, and which under PI? Use
       your answers to explain the order of the last-quarter losses of the
       four schemes in the table of models without training.
   :exlabel:`ex_lm_long_context-pairs`

1. **Temperature and entropy.** A query attends to $n$ keys with weights
   $p_j \propto \exp(\lambda z_j)$.
    1. Show that the entropy $H$ of the weights satisfies
       $\mathrm{d}H/\mathrm{d}\lambda = -\lambda\,\textrm{Var}_p(z)$, so
       that sharpening always lowers it.
    1. For scores of small variance $\sigma^2$ show that
       $H \approx \ln n - \lambda^2\sigma^2/2$. YaRN at $s = 4$ raises
       $\lambda$ by a factor of 1.30. How much entropy does this remove,
       and how does that compare with the $\ln 4$ nats that four times as
       many keys add to a uniform distribution?
    1. In the light of the second part, can the scale on queries and keys
       be meant to hold the entropy of attention constant? Name another
       effect of a longer window on the weights that a sharper softmax
       would offset.
   :exlabel:`ex_lm_long_context-temperature`

1. **The cost of a schedule.** For the reference model,
   $F(T) = 0.83 + 0.166\,T/1{,}000$ GFLOP per token.
    1. A schedule reads 20% of its tokens at 4K, 30% at 8K and 50% at 16K.
       How much compute does it save against a run at 16K throughout?
    1. At which window does the attention share reach 0.9, and at which
       0.99? What does a token cost in a window of a million tokens?
    1. A kernel that skips the masked half of the score matrix halves the
       second term. Recompute the saving of the two-stage schedule of this
       section under this count. Does the case for a progressive schedule
       become stronger or weaker with a better kernel?

1. [code] **Scale and reach.** The section read the reach of YaRN without
   training as the reach of the base moved to gaps $s$ times as long.
    1. Before running anything, predict from the base's recall by gap at
       which gap YaRN without training falls below one half at $s = 2$ in
       a window of 8K, and at $s = 8$ in a window of 32K.
    1. Test the prediction on 100 needle windows each. Follow the opening
       cell, with `d2l.rope_inv_freq(..., scheme='yarn', s=s)` and with
       `d2l.yarn_mscale(s)` as the `mscale` argument of `model.set_rope`.
    1. Repeat the experiment at $s = 8$ and 32K from the trained YaRN
       arm, `d2l.load_reference_model(preset='r2-16k-yarn')`. Does a
       model that was trained at scale 4 tolerate scale 8 better than the
       base did?
   :exlabel:`ex_lm_long_context-scale-reach`

1. [code] **Recall and depth.** Needle tests usually report recall by the
   depth of the needle in the window, and :citet:`Liu.Lin.Hewitt.ea.2024`
   found that models answer best when the relevant text is at the start or
   at the end of the context and worst when it is in the middle. With the
   query at the end of the window, the depth of a needle is one minus its
   gap divided by the window length. The tables `lc.needles` and
   `lc.ref_needles` hold one row per query (model, seed, window length,
   window, needle, gap, correct). Bin the queries at 16K into ten equal
   bins of depth for Qwen3-0.6B-Base and for the YaRN arm. Is there any
   sign of an advantage
   for needles at the very start of the window? Why do equal bins of depth
   hide most of what the bins of gap showed?

1. [code] **The gain of the distant occurrence alone.** The long-context
   gain compares the whole window with a context of at most 256 tokens,
   so text between the two occurrences of a rare token contributes to it.
    1. Define a variant in which the short context of a token with gap $g$
       consists of its last $g - 1$ tokens, which is everything after the
       earlier occurrence. What does the difference between the two
       variants measure?
    1. Implement the variant for a few hundred rare tokens with gaps of 4K
       to 8K in the test books, one forward pass per token, for the
       trained YaRN arm. How much of the 0.2 nats reported for this bin is
       left?
   :exlabel:`ex_lm_long_context-gain`

1. [code] **Data and scheme at small scale.** The small preset's model
   extends from 1K to 4K with 16M tokens per arm, a short run on one GPU.
   The call of the last code cell trains instead of loading stored results
   when the environment variable `D2L_RERUN` is set to `lc-t1`, and it
   then trains every arm and seed of `ARMS_T1`, so reduce the dictionary
   to what you need. Each run keeps a folder
   `../data/lm/rerun/ch21/lc/t1-<arm>-s<seed>` that records its
   configuration, and the library refuses to train another configuration
   into it: move the folder away between variants.
    1. Train one seed of the YaRN arm with `long_share` at 0, 0.5 and 1.
       Which of the columns of the table respond to the share of long
       documents, and which do not? Compare with the finding that long
       documents alone hurt.
    1. Add an arm with `scheme='ntk'` and compare it with PI and YaRN
       after training. Does the order of the schemes without training
       survive it?

1. **Why did training shorten the reach?** After 100M tokens the YaRN arm
   retrieved less far than YaRN without training. The section named three
   candidate causes: the start of the run with its learning rate, the
   data, and the length of the run.
    1. [code] The section compared the two models by their recall 4K to
       8K back without a paired interval. The tables `lc.zs_needles` and
       `lc.needles` hold one row per query (model, seed, window length,
       window, needle, gap, correct), and the first 250 windows are the
       same in both. Compute the difference with `d2l.recall_paired`, for
       each seed, 4K to 8K back and 2K to 4K back. Then read the counts
       `far_k` and `far_n` of the YaRN arms in `lc.timeline`. When was
       the retrieval lost?
    1. For each cause, describe a run that would test it, and say which
       outcome would count for the cause and which against it. How short
       can each run be, given your answer to the first part?
    1. A fourth proposal is to add needles to the training windows. Would
       a rise in needle recall after such training show that the model
       uses long context better? What would you measure in addition?
    1. [code] Carry out the cheapest of your tests on the small preset's
       model, after checking whether YaRN without training outreaches the
       trained arm there as well.
   :exlabel:`ex_lm_long_context-reach-lost`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §21.5]{.kicker}

Accepting a longer window is not the same as using it<br>**RoPE rescaling · cost of length · needle recall by gap · long-context gain · three trained arms**
:::
:::

::: {.slide title="Three Lengths of One Model"}
[The question]{.kicker}

The reference model read 3.15B tokens and never more than 4,096 (4K) at a
time. We want it to read 16K.

::: {.d2l-note .rule}
A loss that stays low at new positions shows that the model tolerates them.
Whether it draws on distant tokens has to be asked directly, with a task
that cannot be solved without them.
:::

| length | set by | reference model |
|---|---|---|
| window accepted | the position encoding: one line of rescaling | 16K after rescaling |
| window trained | the training run | 4K |
| distance of retrieval | what training taught the model to copy across | 1K to 2K tokens |
:::

::: {.slide title="A Flat Loss and Broken Copying"}
[Opening experiment]{.kicker}

Eight lines `key value` are hidden in book text; a query names one key, and
a guess among the eight values is right one time in eight. First the
unchanged model, then position interpolation (PI), which divides every
rotation angle by four, at 16K without training.

@!long-context-opening

::: {.d2l-note .warn}
The loss is flat across 16K at about 4.9 nats, 1.4 nats above the model's
level in its own window, and recall at the short gap falls from four in
five to about one in five. The far failure says nothing about distance: a
loss curve can be flat at whatever level the model has been reduced to.
:::
:::

::: {.slide title="Fast Pairs Turn Many Times, Slow Pairs See an Arc"}
[Extension without training]{.kicker}

- **RoPE** rotates pair $m$ of a head at position $i$ by $i\omega_m$ with
  $\omega_m = 10000^{-2m/d_h}$; a score sees only $(i - j)\,\omega_m$.
- **Turns in the trained window** $T_0$: $r_m = T_0\omega_m/2\pi$. A pair
  with $r_m \ge 1$ has met every angle. A pair with $r_m < 1$ has met an
  arc, and a gap beyond $T_0$ leaves the arc.
- **Pair index for $r$ turns:**

$$m(r) = \frac{d_h}{2} \cdot \frac{\ln\bigl(T_0/(2\pi r)\bigr)}{\ln 10000}$$

- **Reference model** ($d_h = 64$, 32 pairs, $T_0 = 4{,}096$):
  $m(32) = 10.5$ and $m(1) = 22.5$, so 23 pairs complete a turn inside 4K
  and only 9 can meet a new angle.
:::

::: {.slide title="Three Schemes for a Window s Times as Long"}
[Extension without training]{.kicker}

::: {.cols .vc}
::: {.col}
- **PI** divides every frequency by $s$. No angle is new, but the fast
  pairs, which tell neighbours apart, are slowed as well.
- **NTK-aware scaling** raises the base, so pair $m$ is multiplied by
  $s^{-2m/(d_h-2)}$: fast pairs change although they need not, and pairs
  23 to 30 still leave their arc, by up to 43%.
- **YaRN** keeps pairs with more than 32 turns, divides pairs with less
  than one turn by $s$, and blends linearly in the pair index between.
:::

::: {.col .fig}
@!long-context-scheme-checks[out=2]
:::
:::
:::

::: {.slide title="YaRN: a Ramp and a Sharper Softmax"}
[Extension without training]{.kicker}

$$\omega_m' = \omega_m \Bigl(1 - \gamma_m + \frac{\gamma_m}{s}\Bigr)$$

The weight $\gamma_m$ rises linearly in $m$ from 0 at $m(32)$ to 1 at
$m(1)$. Queries and keys are also multiplied by $0.1\ln s + 1$, so every
attention logit grows by its square (1.3 at $s = 4$).

@!long-context-scheme-checks[out=1]

::: {.d2l-note .warn}
Scheme and scale are part of the model and belong in the checkpoint. The
scale on queries and keys must enter once: lowering the softmax temperature
as well sharpens twice.
:::
:::

::: {.slide title="The Cost of a Longer Window"}
[Schedule]{.kicker}

Training FLOPs per token: weights that multiply, plus the attention scores
of $L$ blocks with $H$ heads of width $d_h$, which grow with the window.

$$F(T) = 6N_{\textrm{mm}} + 12LHd_hT, \qquad a(T) = \frac{12LHd_hT}{F(T)}$$

@!long-context-attention-share

::: {.d2l-note}
A token at 16K costs 2.35 times a token at 4K. Spending 40M of 100M tokens
at 8K first saves $0.4\,(1 - 2.19/3.55) = 15\%$. Production recipes lengthen
the window in stages and move on when short-context scores have recovered
and a needle test is solved.
:::
:::

::: {.slide title="What Fills a Window of 16K"}
[Data]{.kicker}

The mean web page of the reference corpus has about 1,000 tokens. Sixteen
of them fill a window, and under the document mask none sees another: no
dependency is longer than a document.

@!long-context-data

::: {.d2l-note}
The arms read half long documents (books, long papers) and half short
replay under document masks. Published experience: long documents alone
hurt long-context tasks, and a mixture with about 40% short data was best.
:::
:::

::: {.slide title="Three Measurements, Three Questions"}
[Measuring context]{.kicker}

Most tokens are predicted from nearby text, so a loss averaged over all
tokens is a blunt instrument for the use of distance.

| measurement | question | text |
|---|---|---|
| loss by position | does the model predict as well at the new positions? | natural, all tokens |
| long-context gain | does the whole window help where a rare token repeats? | natural, rare repeated tokens |
| needle recall by gap | can the model copy one token across a given distance? | planted `key value` lines |
:::

::: {.slide title="The Needle Probe: One Step of Literal Copying"}
[Needle recall]{.kicker}

- **Needle:** a line `key value` of two single-token words at a line break
  of a held-out book; eight per window; no key or value occurs in the text.
- **Query:** a line break and one key. The eight values are scored, so
  chance is 1/8.
- **Gap:** tokens from the query back to the value, log-uniform from 32 to
  the window. Recall is reported in octave bins of the gap, which is what
  attention has to bridge.

@!long-context-task-checks

::: {.d2l-note}
An oracle that copies the token after the last earlier occurrence of the
key must be right every time, at every length.
:::
:::

::: {.slide title="A Probe Can Fail for the Wrong Reason"}
[Needle recall]{.kicker}

A template, "The value of amber anchor is 48213.", asks for two things: to
match a key of two words and to reproduce a number of several tokens. Same
200 windows of 1K tokens for both formats (`one-hop` is our one-step
needle); `t1` is the 25M-parameter model, `r2` the reference model.

@!long-context-format-table

::: {.d2l-note .warn}
Our models fail the template and solve the one-step needle; a released
model of 0.6B parameters solves both. A probe measures format and distance
together, so the format must be easy enough to leave only the distance.
:::
:::

::: {.slide title="Reach: a Thresholded Summary of the Curve"}
[Needle recall]{.kicker}

- **Reach:** one number for a curve of recall against the gap: the upper
  edge of the largest octave bin up to which every bin has a lower 95%
  Wilson bound of at least 0.5.
- **Detectable to:** the same with a bound above 0.25, twice chance.
- Both thresholds are conventions, fixed before the runs.

@!long-context-reach-train[out=1]

::: {.d2l-note .warn}
The reference model's recall 1K to 2K back is close to 0.5, so its reach
reads 2,048 on 500 windows and 1,024 on 250. To compare two models,
compare their recall on the same queries.
:::
:::

::: {.slide title="Copying Appears Early; Reach Grows Slowly"}
[Needle recall during pretraining]{.kicker}

Recall by gap at checkpoints of the small preset (trained at 1K) and of the
reference run (trained at 4K); dashed line: chance; dotted lines: the two
thresholds.

@!long-context-reach-train[out=2]

::: {.d2l-note}
Onset: at or barely above chance near step 500, six to seven values in ten
at short gaps by step 1,000, presumably the formation of induction heads.
Growth: recall 256 to 1K back rises by 0.1 over the next 5,000 steps. The
far half of the model's own window stays out of reach, likely because
under the document mask few documents offer anything 2K back.
:::
:::

::: {.slide title="Loss by Position and the Long-Context Gain"}
[Two measurements on natural text]{.kicker}

- **Loss by position:** mean loss per quarter of a 16K window; intervals
  resample whole windows, since positions in a book are not independent.
- **Long-context gain:** for a rare word whose previous occurrence lies
  more than 256 tokens back, the loss given a short context (a window of
  256 tokens sliding by 128, so the last 128 to 256 tokens) minus the loss
  given the whole window.
- **Check:** 1,024 random tokens of a vocabulary of $V = 2{,}048$, then
  the same again. A copier should gain $\ln V = 7.62$ nats, a model that
  ignores context nothing.

@!long-context-measure-checks
:::

::: {.slide title="Four Schemes at 16K without Training" layout="tall-output"}
[Baseline]{.kicker}

Scale 4, no training; 64 loss windows and 250 needle windows.

@!long-context-zeroshot

::: {.d2l-note}
Unscaled, the loss rises by 2.6 nats. PI is flat but 1.4 nats too high, and
NTK-aware scaling loses a third of a nat; neither copies. YaRN keeps the
loss and four values in five at short gaps, and needs its scale on queries
and keys to do so.
:::
:::

::: {.slide title="A Reading: Rescaling Moves the Range"}
[Baseline]{.kicker}

YaRN divides the angles of the nine slowest pairs by four. To them a gap of
6K looks like a gap of 1.5K in training; the fast pairs have turned many
times at either gap. The frequencies are not the whole explanation: with
the same frequencies and no scale on queries and keys, the reach is 0.

| | unscaled model in its 4K window | YaRN at 16K, no training |
|---|---|---|
| recall about one half or better | up to 1K to 2K back | up to 4K to 8K back (two in three) |
| recall far below one half | 2K to 4K back (under one in five) | 8K to 16K back (one in eight) |
| reach | 1,024 | 8,192 |
:::

::: {.slide title="Three Arms of 100M Tokens Each"}
[Training]{.kicker}

Each arm starts from the final checkpoint of the reference run and reads 3%
of what the model had read before.

@!long-context-schedule

::: {.d2l-note}
Learning rate $10^{-4}$, a sixth of the reference peak: 20 warmup steps,
constant, linear decay over the last 15%. Fresh optimizer moments. Batches
of sixteen 16K windows, on average half long documents and half replay.
Three seeds of the data order for PI and YaRN, one for the progressive arm.
:::
:::

::: {.slide title="After Training: Loss, Recall and Reach" layout="tall-output"}
[Trained arms]{.kicker}

`16K − 4K ctx`: loss given the whole window minus loss given only the last
2K to 4K tokens; `near` covers gaps of 32 to 512, `far` gaps of 4K to 16K;
`base` is PI without training.

@!long-context-arms[out=1]

::: {.d2l-note}
The loss at the new positions is at the level of the old ones, and the far
context now helps, by 0.02 nats. YaRN keeps near recall at 0.8. Beyond 4K
every arm finds one value in four (two in five 4K to 8K back, chance beyond
8K); a 0.6B model trained to 32K by its authors finds three in four.
:::
:::

::: {.slide title="One-Shot and Progressive Training Coincide"}
[Trained arms]{.kicker}

::: {.cols .vc}
::: {.col}
- **PI** starts well over a nat above YaRN and needs about 30M tokens to
  come down to it; 0.02 nats remain at the end.
- **Progressive YaRN** (dotted line: switch from 8K to 16K) cannot be told
  from one-shot YaRN on loss, near recall or far recall, at 15% less
  compute. One seed each.
- Their reaches, 2,048 and 4,096, are thresholded readings of curves that
  the paired comparison cannot separate.
:::

::: {.col .fig}
@!long-context-arms[out=2]
:::
:::
:::

::: {.slide title="Loss by Position and by Context Given"}
[Trained arms]{.kicker}

@!long-context-position

::: {.d2l-note}
Left, by level (the legend's colours are those of the right panel): trained
arms near 3.2 nats, YaRN without training near 3.6, PI without training
near 4.9; all level. Right: only PI without training gets worse with more
context; the trained arms keep gaining up to the full window, most of it
within the first 1K.
:::
:::

::: {.slide title="Recall by Gap after Training"}
[Trained arms]{.kicker}

@!long-context-recall-grid[out=2]

::: {.d2l-note}
At 16K the YaRN arms find over four values in five up to 256 tokens back,
two in five 4K to 8K back, and are at chance beyond 8K; PI lies about a
tenth lower. The grey curve, a 0.6B model with a long-context stage,
bridges the whole window.
:::
:::

::: {.slide title="Training Shortened the Reach of YaRN"}
[Trained arms]{.kicker}

::: {.d2l-note .warn}
Training improved every loss and took away part of the retrieval at a
distance, by the first evaluation at 17M tokens in all three seeds. The
cause is not established. Candidates: a learning rate five times that of
the YaRN authors after 20 warmup steps, data with little reward for
literal copying, a run too short.
:::

| YaRN at 16K | without training | after 100M tokens |
|---|---|---|
| loss, last quarter of the window | 3.58 | 3.15 |
| loss from context beyond the last 2K to 4K | a small rise | 0.02 nats lower |
| recall 4K to 8K back, same windows | two in three | two in five |
| reach | 8,192 | 4,096 |
:::

::: {.slide title="The Long-Context Gain by Gap"}
[Trained arms]{.kicker}

::: {.cols .vc}
::: {.col}
- A rare word last seen about 300 tokens ago is predicted **1.5 nats**
  better with the whole window than with the last 128 to 256 tokens.
- One last seen 10K tokens ago gains **0.1 nats**. The arms do not differ.
- **Limit:** text between the two occurrences contributes too, so the gain
  at a large gap is an upper bound on what comes from that distance.
- It is positive 8K to 16K back, where needle recall is at chance; alone,
  that proves little.
:::

::: {.col .fig}
@!long-context-gain[out=2]
:::
:::
:::

::: {.slide title="Order of Recovery: Loss First, Retrieval Last"}
[Trained arms]{.kicker}

Tokens until each criterion first holds, from evaluations every 17M tokens:
loss within 0.05 nats of the base in its window; near recall bound at least
0.5; far recall bound above 0.25; lower bound of the gain beyond 4K above
zero.

@!long-context-first-steps

::: {.d2l-note}
PI: loss and gain after 17M tokens, near recall after 50M to 67M, far
recall not within 100M. YaRN meets everything before the first step and
gives no order; first crossings cannot show that its far recall then fell.
A recovered loss overstates what the model can do with its length.
:::
:::

::: {.slide title="The Cost at Short Context"}
[Trained arms]{.kicker}

Change from the base: validation loss at 4K, mean accuracy on five
multiple-choice tasks, near recall at 4K; paired 95% intervals.

@!long-context-short-cost

::: {.d2l-note}
YaRN costs 0.01 nats and about half a point, the latter at the edge of
what the tasks resolve. PI costs 0.03 nats, 0.8 points and 8 points of near
recall. By the standard of complete recovery, 100M tokens were not quite
enough for either scheme.
:::
:::

::: {.slide title="YaRN against PI over Seeds and Scales" layout="tall-output"}
[Seeds]{.kicker}

Small scale (T1): the 25M-parameter model, trained at 1K, extended to 4K
with five seeds. Reference scale (T2): three seeds.

@!long-context-t1

::: {.d2l-note}
YaRN is ahead on loss and near recall at both scales and on far recall at
the small one, and worse on no measure. Use YaRN with its scale on queries
and keys.
:::
:::

::: {.slide title="From 16K toward a Million Tokens"}
[Outlook]{.kicker}

- **Effort:** our long-context stage had 100M tokens; released recipes
  report hundreds of billions.
- **Arithmetic:** the same formula $F(T)$, and a cache of keys and values
  of 18,432 bytes per token. Models with such windows do not compute dense
  attention over all of it; sparse and linear attention take over.
- **Measurement:** a needle is the easiest long-context task. Natural tasks
  over long inputs are the next tier, and synthetic tests do not reliably
  predict them.

| window | GFLOP per token | attention share | cache, one sequence |
|---|---|---|---|
| 4K | 1.51 | 0.45 | 75 MB |
| 16K | 3.55 | 0.77 | 0.3 GB |
| 1M | about 170 | above 0.99 | about 18 GB |
:::

::: {.slide title="Check: Three Quick Questions"}
[Check]{.kicker}

1. For $d_h = 64$ and $T_0 = 4{,}096$, how often does pair 16 turn within
   the trained window? What does YaRN do with it?
2. A run reads 60M tokens at 8K and then 40M at 16K. How much compute does
   it save against 100M tokens at 16K?
3. A rescaled model has a flat loss up to 16K, and its needle recall 100
   tokens back is at chance. What does its failure 10K back say about
   distance?

::: {.d2l-note .fragment .fade-up}
**Answers.** (1) $\omega_{16} = 0.01$, so $r = 40.96/2\pi \approx 6.5$
turns: between 1 and 32, hence blended. (2) $0.6\,(1 - 2.19/3.55) = 23\%$.
(3) Nothing. Copying is broken at every gap, so the far failure is not a
failure of distance.
:::
:::

::: {.slide title="Summary: What Each Measurement Said"}
[Takeaways]{.kicker}

| measurement | without training (YaRN) | after 100M tokens | verdict |
|---|---|---|---|
| loss by position | flat at the old level | flat, lower after reading books | the positions are tolerated |
| loss from the far context | a small rise | 0.02 nats lower | a small use of length, learned |
| long-context gain | positive beyond 4K | 1.5 nats at 300 tokens, 0.1 at 10K | an upper bound per distance |
| needle recall at short gaps | 0.8 | 0.8 (PI 0.67) | intact with YaRN |
| needle recall, 4K to 8K back | two in three | two in five | worse after training |
| reach | 8,192 | 4,096 (PI 512) | retrieval needs its own test |
:::
