# Training Budgets beyond the Compute Optimum
:label:`sec_lm_budgets`

Every section of this chapter has taken two numbers for granted. The
reference model has 138 million parameters, and it was trained on 3.15
billion tokens. We never asked where the two numbers came from, or whether a
model of half the size that reads twice the tokens, at the same expense,
would have served us better.

:numref:`sec_scaling-laws` gave a rule for this choice. The loss of a
language model falls as a power law in its parameters and in its training
tokens, and for a fixed amount of training compute the lowest loss is
reached with roughly twenty tokens per parameter. The same section noted
that the small models which people release and run were trained on
hundreds or thousands of tokens per parameter, and it gave the reason in a
sentence. A model is paid for twice, once when it is trained and again for
every token that it generates, and the rule counts the first bill only.
The second bill grows with the size of the model and with the number of
tokens that its users will ask for. When that number is large, a smaller
model that was trained for longer reaches the same loss at a lower total
cost.

How much smaller should the model be, and how far can the answer be
trusted? Both questions were left open. In this section we write the two
bills into one objective and solve it. That is the easy part, and it takes
one line of calculus.

The answer is only as good as three things that enter it, and the rest of
the section examines them in turn. A generated token does not cost what a
count of arithmetic operations suggests, so we measure its cost on a GPU.
Training for longer needs more text, and text that is read again is worth
less each time. And the law has constants, which belong to the corpus and
the tokenizer on which they were fitted. We have twelve finished runs from
:numref:`subsec_lm_ref_ladder`, so we fit the law to them and ask how much
twelve runs can tell us. It turns out to be less than one would hope, and
knowing how much less is the most useful result of the section.

```{.python .input #budgets-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #budgets-imports-extra}
%%tab pytorch
import pandas as pd
from scipy import optimize, special
```

## The Compute-Optimal Rule and Released Models

Let us begin with the rule and with our own model.
:numref:`sec_scaling-laws` wrote the validation loss of a model with $N$
parameters that was trained on $D$ tokens as

$$
\mathcal{L}(N, D) = L_\infty + \frac{A}{N^\alpha} + \frac{B}{D^\beta}.
$$
:eqlabel:`eq_lm_bud_law`

The first term is a floor that no model reaches. The second is what a model
loses for being of finite size, and the third is what it loses for having
read a finite amount of text. The form is due to
:citet:`hoffmann2022training` and is called the Chinchilla law, after the
model that they trained by it. Training costs about $6N$ floating-point
operations (FLOPs) per token, so a budget of $C$ FLOPs admits every pair
with $6ND = C$, and :numref:`sec_scaling-laws` gave the pair with the lowest
loss in closed form. Two sets of constants are in use, those published by
Hoffmann et al. and a later refit of the same runs by
:citet:`Besiroglu.Erdil.Barnett.ea.2024`. The next cell evaluates the closed
form under both at the compute of the reference run and sets the result
beside what we trained. In the code and in its printed fits the floor
$L_\infty$ is called `E`, and the reference model goes by the name of its
preset, `r2`. The last line of the output is the model that
:numref:`sec_scaling-laws` singled out, Llama 3 8B
:cite:`Grattafiori.Dubey.Jauhri.ea.2024`.

```{.python .input #budgets-opening}
%%tab pytorch
FITS = {  # (E, A, B, α, β) of eq_chinchilla_law, as in sec_scaling-laws
    # Hoffmann et al. (2022); d2l.HOFFMANN_FIT (the simulated ladder) too
    'Hoffmann': (1.69, 406.4, 410.7, 0.34, 0.28),
    'Besiroglu': (1.82, 482.0, 2085.4, 0.348, 0.366)}  # their refit (2024)

def train_optimum(C, E, A, B, alpha, beta):
    """(N*, D*) of eq_chinchilla_optimum at training compute C = 6ND."""
    G = (alpha * A / (beta * B)) ** (1 / (alpha + beta))
    N = G * (C / 6) ** (beta / (alpha + beta))
    return N, C / (6 * N)

cfg = d2l.r2_config('r2')
D_r2 = cfg.steps * cfg.global_batch * cfg.arch.T  # training tokens
C_r2 = d2l.flops_per_token(cfg.arch) * D_r2  # 6ND, no attention term
N_r2 = C_r2 / (6 * D_r2)
print(f'reference model: {N_r2 / 1e6:.0f}M parameters, {D_r2 / 1e9:.2f}B '
      f'tokens, {D_r2 / N_r2:.1f} tokens per parameter')
train_opt = {k: train_optimum(C_r2, *fit) for k, fit in FITS.items()}
print('training-optimal at its compute: N* = ' + ', '.join(
    f'{N / 1e6:.0f}M ({k})' for k, (N, D) in train_opt.items())
    + '; D*/N* = ' + ', '.join(f'{D / N:.0f}' for N, D in train_opt.values()))
N_llama, D_llama = 8.0e9, 15e12  # Llama 3 8B: parameters, training tokens
print(f'Llama 3 8B: ≈ {D_llama / 1e12:.0f}T tokens / {N_llama / 1e9:.1f}B '
      f'≈ {D_llama / N_llama:,.0f} per parameter')
```

The reference model sits where the rule puts it. At its compute both fits
ask for a model of 124 to 132 million parameters with 25 to 28 tokens per
parameter, and we trained 138 million parameters on 22.7 tokens each. By
the rule there was nothing to gain from another split. Llama 3 8B is a
different matter. With about 15 trillion tokens for 8 billion parameters it
stands at almost 1,900 tokens per parameter, close to a hundred times the
rule's twenty. It is not an exception, as :numref:`tab_lm_bud_released`
shows.

:Training budgets of released models, from their reports and model cards, sorted by tokens per parameter. The report on Qwen3 states one token count for all sizes of the family.
:label:`tab_lm_bud_released`

| Model | Parameters $N$ | Training tokens $D$ | $D/N$ |
|---|---|---|---|
| Chinchilla :cite:`hoffmann2022training` | 70B | 1.4T | 20 |
| reference model (this chapter) | 138M | 3.15B | 23 |
| Llama 3 405B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` | 405B | 15.6T | 39 |
| OLMo 2 7B :cite:`OLMo.2025` | 7B | 4T | 570 |
| Llama 3 8B | 8B | 15T | 1,900 |
| SmolLM2 :cite:`BenAllal.Lozhkov.Bakouch.ea.2025` | 1.7B | 11T | 6,500 |
| Qwen3-0.6B :cite:`Yang.Li.Yang.ea.2025` | 0.6B | 36T | 60,000 |

The two largest models of the table keep close to the rule. Below ten
billion parameters every model was trained on hundreds or thousands of
tokens per parameter, and the smallest on tens of thousands. One laboratory
trained Llama 3 405B at 39 tokens per parameter and Llama 3 8B at 1,900, in
the same year. Training compute alone cannot explain the second number. A
small model is small because somebody intends to run it often, and that
intention has to enter the calculation.

## The Lifetime Objective and Its Optimum

### The First-Order Condition

Suppose that a model, once trained, will generate $D_{\textrm{inf}}$ tokens
over its life. We call this number the *demand*. A generated token costs a
forward pass, $2N$ FLOPs, where a training token costs $6N$ for the forward
and the backward pass together. (A token that the model reads as part of a
prompt costs the same forward pass and may be counted as demand.) The
lifetime cost of the model in FLOPs is therefore

$$
C_{\textrm{life}}(N, D) = N\,(6D + 2D_{\textrm{inf}}).
$$
:eqlabel:`eq_lm_bud_cost`

This is the objective that :citet:`Sardana.Portes.Doubov.ea.2024` proposed.
A second change comes with it. The rule of :numref:`sec_scaling-laws` fixed
the compute and asked for the lowest loss. A model that is built to be used
has a quality to reach, so we now fix the loss at a target $\ell$ and ask
for the lowest cost. The candidates are the pairs $(N, D)$ on the contour
$\mathcal{L}(N, D) = \ell$ of :eqref:`eq_lm_bud_law`. To move along the
contour it helps to name the two losses,

$$
\Delta_N = \frac{A}{N^\alpha}, \qquad \Delta_D = \frac{B}{D^\beta},
\qquad \Delta_N + \Delta_D = \ell - L_\infty.
$$

The contour fixes their sum. A smaller model has a larger $\Delta_N$ and
must make up for it with more tokens, that is, with a smaller $\Delta_D$.

Where on the contour is the cost lowest? It is easiest to think in
percentages. With 1% more parameters the power law $A/N^\alpha$ falls by
$\alpha$ percent, so the loss falls by $0.01\,\alpha\Delta_N$. Likewise 1%
more tokens lower the loss by $0.01\,\beta\Delta_D$. Now the costs of the
two steps. Both bills in :eqref:`eq_lm_bud_cost` are proportional to $N$,
so 1% more parameters cost 1% more, whatever the demand. Tokens enter the
training bill alone, so 1% more tokens raise the lifetime cost by only
$s$ percent, where $s = 6D / (6D + 2D_{\textrm{inf}})$ is the share of
training in the lifetime cost. At the optimum the last percent of cost must
lower the loss by the same amount wherever it is spent. Otherwise we could
move cost from one side to the other and reach the target for less. Hence
$\alpha\Delta_N = \beta\Delta_D / s$, or

$$
\alpha\,\Delta_N = \beta\,\Delta_D \left(1 + \frac{D_{\textrm{inf}}}{3D}\right).
$$
:eqlabel:`eq_lm_bud_foc`

The bracket is the lifetime cost divided by the training cost. Without
demand it equals one, and the condition is the balance
$\alpha\Delta_N = \beta\Delta_D$ of the training optimum, which is the
closed form of :numref:`sec_scaling-laws` in another guise. With demand the
bracket exceeds one, so $\Delta_N$ must be larger in relation to
$\Delta_D$: the optimal model is smaller, concedes more loss to its size,
and recovers it with tokens. This is the whole effect, and everything else
in this section is a question of how large it is. (Exercise
:exref:`ex_scaling-laws-training-for-inference` of
:numref:`sec_scaling-laws` reaches the same condition with a Lagrange
multiplier.)

The condition has one solution, and we can say where it lies. Let $N$ grow
along the contour. The left side falls with $\Delta_N$. On the right,
$\Delta_D$ rises and $D$ falls, so the right side rises. The two sides
cross once. The crossing lies above the smallest model that can reach the
target at all,

$$
N_{\min} = \left(\frac{A}{\ell - L_\infty}\right)^{1/\alpha},
$$

for which $\Delta_N$ uses up the whole allowance and $\Delta_D$ must be
zero. Such a model needs infinitely many tokens. A larger demand raises the
right side for every $N$ and moves the crossing to the left, toward
$N_{\min}$ and never past it. Think of $N_{\min}$ as a wall: no amount of
text makes a smaller model reach the target.

Let us work one case by hand. Hoffmann et al. published $L_\infty = 1.69$,
$A = 406.4$, $B = 410.7$, $\alpha = 0.34$ and $\beta = 0.28$. For a target
of $\ell = 2.0$ nats there are 0.31 nats to divide. Without demand the
balance $\alpha\Delta_N = \beta\Delta_D$ assigns to $\Delta_N$ the share
$\beta/(\alpha + \beta)$ of this allowance, so that
$\Delta_N = 0.31 \cdot 0.28 / 0.62 = 0.14$ and $\Delta_D = 0.17$. The term
with the larger exponent takes the smaller share, since each percent of
cost removes more of it. Inverting the two power laws gives
$N = (406.4/0.14)^{1/0.34} \approx 15.3$ billion parameters and
$D = (410.7/0.17)^{1/0.28} \approx 1.2$ trillion tokens, or 79 tokens per
parameter. The wall stands at
$N_{\min} = (406.4/0.31)^{1/0.34} \approx 1.5$ billion parameters.

With demand there is no closed form, since $D$ now enters the bracket of
:eqref:`eq_lm_bud_foc` as well, and we solve for $\log N$ numerically. In
the code below, `a` and `b` are $\Delta_N$ and $\Delta_D$, and
`solve_optimum` looks for the sign change of the condition between the
wall and a point far enough to its right.

```{.python .input #budgets-solve-optimum}
%%tab pytorch
def lifetime_cost(N, D, D_inf):
    """Training plus inference FLOPs: 6N per training token, 2N per
    generated token."""
    return N * (6 * D + 2 * D_inf)

def contour_tokens(N, loss, E, A, B, alpha, beta):
    """The D at which N parameters reach the loss: L(N, D) = loss."""
    return (B / (loss - E - A * N ** -alpha)) ** (1 / beta)

def log_n_min(loss, E, A, B, alpha, beta):
    """log N_min: there a = A N^-α alone is loss - E, so b = 0 and the
    model needs infinitely many tokens."""
    return math.log(A / (loss - E)) / alpha

def solve_optimum(loss, D_inf, *fit):
    """(N*, D*) minimizing lifetime_cost on the contour L(N, D) = loss: the
    root in log N of α a = β b (1 + D_inf / 3D), a = A N^-α, b = loss-E-a."""
    E, A, B, alpha, beta = fit

    def foc(log_N):  # positive below the optimum, negative above it
        N = math.exp(log_N)
        a = A * N ** -alpha
        b = loss - E - a
        inv_D = (b / B) ** (1 / beta)  # 1/D on the contour: 0 at N_min
        return alpha * a - beta * b * (1 + D_inf * inv_D / 3)

    lo = log_n_min(loss, *fit)
    hi = lo + 1
    while foc(hi) > 0:  # foc falls in N: step up until it changes sign
        hi += 1
    N = math.exp(optimize.brentq(foc, lo + 1e-9, hi, xtol=1e-14, rtol=1e-14))
    return N, contour_tokens(N, loss, *fit)
```

The next cell solves the condition under both fits for three demands: none,
$10^{12}$ generated tokens, which is about as many as the training-optimal
model reads in training, and $10^{13}$. It also makes two checks. Without
demand the root must agree with the closed form, and over a grid of demands
from $10^9$ to $10^{15}$ tokens the optimal size must fall.

```{.python .input #budgets-optimum-checks}
%%tab pytorch
LOSS, DEMANDS = 2.0, (0, 1e12, 1e13)  # target loss (nats), generated tokens
print(f'{"fit":>9} {"D_inf":>6} {"N*":>7} {"D*":>7} {"D*/N*":>6} '
      f'{"lifetime FLOPs":>15}')
for name, fit in FITS.items():
    for D_inf in DEMANDS:
        N, D = solve_optimum(LOSS, D_inf, *fit)
        print(f'{name:>9} {D_inf:>6g} {N / 1e9:6.1f}B {D / 1e12:6.2f}T '
              f'{D / N:6.0f} {lifetime_cost(N, D, D_inf):15.2e}')
err = 0.0
for fit in FITS.values():  # no demand: the closed form, eq_chinchilla_optimum
    N0, D0 = solve_optimum(LOSS, 0, *fit)
    err = max(err, abs(N0 / train_optimum(6 * N0 * D0, *fit)[0] - 1))
grid = np.logspace(9, 15, 25)  # generated tokens
falls = all(np.all(np.diff([solve_optimum(LOSS, x, *fit)[0] for x in grid])
                   < 0) for fit in FITS.values())
print(f'closed form at D_inf = 0: relative error {err:.1e}; '
      f'N* decreasing in demand: {falls}')
assert err < 1e-8 and falls
```

The first row is our hand calculation. Under Hoffmann's constants a demand
of $10^{12}$ tokens lowers the optimal size from 15.3 to 11.5 billion
parameters, and $10^{13}$ tokens lower it to 6.5 billion, while the tokens
per parameter rise from 79 to 143 to 600. Is the smaller model worth its
longer training? Compare the last column with what the training-optimal
model would cost at the same demand. At $10^{13}$ tokens the model of 15.3
billion parameters has a training bill of $1.1 \times 10^{23}$ FLOPs and an
inference bill of
$2 \cdot 15.3 \times 10^{9} \cdot 10^{13} \approx 3.1 \times 10^{23}$,
together $4.2 \times 10^{23}$. The lifetime optimum costs
$2.8 \times 10^{23}$. It spends over a third more on training and saves
more than half of the inference bill.

Under the refit of Besiroglu et al. the direction is the same and the level
is not. Its optimal models are three times as large and read a quarter of
the tokens per parameter, at every demand in the table.

A reader who was promised twenty tokens per parameter may stop at the 79 of
the first row. Under Hoffmann's own constants the twenty is not a constant
at all. Their two exponents differ, and this lets the optimal ratio drift
upward with the budget: it was 28 at the compute of our reference model and
is 79 at a budget some forty thousand times larger. The exponents of the
refit are nearly equal, and its ratio stays near twenty at every budget.

Neither set of constants describes our model, or any model that the reader
is likely to train. Both were fitted to the same runs of one family of
models on one corpus with one tokenizer. What carries over is the
structure: demand moves the optimum along the contour toward the wall, at a
rate that the exponents set. The numbers of the table illustrate this
structure. They are not properties of real models and should not be quoted
as such.

### Cost against Model Size

How sharp is the optimum? The question matters because nobody knows the
demand for a model before it is released. The next cell draws the lifetime
cost of every model on the contour for four demands, from a little above
the wall to about twenty billion parameters.

```{.python .input #budgets-lifetime-cost}
%%tab pytorch
hoff = FITS['Hoffmann']
N_min = math.exp(log_n_min(LOSS, *hoff))  # the smallest model reaching LOSS
Ns = N_min * np.logspace(0.25, 1.1, 200)  # 1.8 to 12.6 times N_min
Ds = contour_tokens(Ns, LOSS, *hoff)  # their tokens on the contour
levels = (0, 1e11, 1e12, 1e13)  # generated tokens
optima = [solve_optimum(LOSS, x, *hoff) for x in levels]
(N_c, D_c), (N_s, D_s) = optima[0], optima[-1]  # training-optimal, smallest
D_even = 3 * (N_s * D_s - N_c * D_c) / (N_c - N_s)  # equal lifetime cost
costs = {x: lifetime_cost(Ns, Ds, x) for x in (*levels, D_even)}
dots = [(n, lifetime_cost(n, d, x)) for (n, d), x in zip(optima, levels)]
crosses = [(n, lifetime_cost(n, d, D_even)) for n, d in (optima[0],
                                                          optima[-1])]
d2l.plot_lifetime_cost(Ns, costs, dots, crosses)
```

Each curve shows the lifetime cost of the models that reach a loss of 2.0
under Hoffmann's constants, and the dot marks its minimum. Two things can be
read from the shape. The first is that the minima are shallow and lopsided.
On the left all four curves rise steeply and together toward the wall at
1.5 billion parameters, where the training bill grows without bound
whatever the demand. On the right they rise slowly. At a demand of
$10^{13}$ tokens a model of twice the optimal size costs about a third more
over its life, and a model of half the optimal size costs nearly twice as
much. An error toward the larger model is cheap. An error toward the wall is
not.

The second is that a small demand changes nothing. The curve for $10^{11}$
tokens can hardly be told from the curve for none. Demand begins to matter
when the inference bill is comparable with the training bill. Since a
generated token costs a third of a training token, this happens when the
model generates a few times as many tokens as it has read.

The dotted curve answers a question that a planner will ask: from which
demand on is the longer training recovered? Take two finished designs, the
training optimum of 15.3 billion parameters and the optimum for $10^{13}$
tokens, which has 6.5 billion parameters and reads three times the tokens.
The smaller model costs more to train and less per generated token, so at
some demand the two cost the same over their lives. This is the
*break-even demand*, and the dotted curve is drawn for it, with the two
designs marked by crosses at equal height. Here it is about
$2.3 \times 10^{12}$ tokens, roughly twice what the larger model read in
training. Below it the smaller model does not recover its extra training.

One caution belongs here. We have treated the demand as a property of the
task, the same for every model that reaches the loss. A smaller model may
need a longer prompt or more tokens of reasoning for the same task, and
this raises the very demand that made it attractive. Training moves the
demand as well: in :numref:`sec_lm_continued_pretraining` one stage of
training on reasoning traces tripled the length of a model's median reply
to the same problems.

### Disagreement between the Two Fits

We have two sets of constants, and they give different answers. How
different, measured against the decision we are trying to make? The next
cell computes the optimal tokens per parameter for demands from $10^9$ to
$10^{14}$ under both fits. A planner can err in two ways: about the
constants, and about the demand. The cell compares the two errors. At each
demand it sets the gap between the two fits beside the change that a
tenfold larger demand would make under either fit.

```{.python .input #budgets-ratio-band}
%%tab pytorch
demand = np.logspace(9, 14, 41)  # generated tokens, 8 points per decade
ratio = {k: np.array([D / N for N, D in (solve_optimum(LOSS, x, *fit)
                                         for x in demand)])
         for k, fit in FITS.items()}
assert all(np.all(np.diff(r) > 0) for r in ratio.values())  # claim 4
gap = np.abs(np.log(ratio['Hoffmann'] / ratio['Besiroglu']))[:-8]
tenfold = np.max([np.abs(np.log(r[8:] / r[:-8])) for r in ratio.values()], 0)
wide = demand[:-8][gap > tenfold]
if len(wide):  # below the grid a 10x change in demand moves neither curve
    start = 'up to' if wide[0] == demand[0] else (
        f'from {d2l.fmt_power(wide[0])} to')
    print('the fits differ by more than a 10× change in demand moves them:'
          f' every D_inf {start} {d2l.fmt_power(wide[-1])}')
else:
    print(f'the fits differ by at most {np.exp(gap.max()):.1f}× (D_inf = '
          f'{d2l.fmt_power(demand[gap.argmax()])}), less than a 10× change '
          'in demand moves them')
d2l.plot_ratio_band(demand, ratio)
```

The two curves run side by side: at every demand the fits differ by a
factor of about four. Up to about $7 \times 10^{11}$ generated tokens,
misjudging the demand by a factor of ten moves the optimal ratio by less
than the choice between the two fits does. In that range it is worth less
to know how much the model will be used than to know which constants are
right. Beyond it the demand takes over. From $10^{12}$ to $10^{13}$ tokens
the optimal ratio grows fourfold under either fit, while the factor of four
between the fits stays where it was.

For this reason the section names no optimal ratio. When two designs
compare one way under one fit and the other way under the other, the
comparison is undecided, and it is better to say so. Remember also that
the two fits are readings of the same experiment. A new corpus or a new
tokenizer may differ from both by more than they differ from each other,
which is why we will fit our own runs before the section ends. First,
however, the FLOP count itself deserves a second look.

## Measured Inference Cost

The objective :eqref:`eq_lm_bud_cost` prices a generated token at a third
of a training token, because it counts FLOPs. GPU time, however, is billed
by the second, and a second of decoding performs far fewer FLOPs than a
second of training. :numref:`subsec_kv-cache-prefill-decode` gave the
reason: a step that produces one token per sequence reads every weight of
the model from memory in order to do a small amount of arithmetic with it.

### A Decode Roofline

Let us count the bytes and the operations of one decoding step for a batch
of $b$ sequences, each with $T$ tokens in its key-value cache. The step
reads all $N$ weights once, at $w$ bytes each, whatever the batch. It reads
the cache of every sequence, at $k$ bytes per cached token for the keys and
values of all blocks. And it performs $2N$ FLOPs per sequence. Let
$\beta_{\textrm{mem}}$ be the memory bandwidth in bytes per second. This is
the $\beta$ of :numref:`sec_perf_model`, which needs a subscript here
because $\beta$ is taken by the exponent of the law. Let $P$ be the peak
arithmetic rate in FLOPs per second. Then the step cannot take less than
the larger of two times, one for the bytes and one for the arithmetic,

$$
t_{\textrm{mem}} = \frac{Nw + bTk}{\beta_{\textrm{mem}}},
\qquad
t_{\textrm{cmp}} = \frac{2Nb}{P},
$$

and since it produces $b$ tokens, the rate of decoding is at most

$$
r_{\textrm{dec}} = \frac{b}{\max(t_{\textrm{mem}},\, t_{\textrm{cmp}})}
$$
:eqlabel:`eq_lm_bud_roofline`

tokens per second. This is the roofline of :numref:`sec_perf_model` for a
decoding step, and it adds the arithmetic to the bound of
:numref:`subsec_kv-cache-batching`.

Which of the two times is larger? Leave the cache aside for a moment. In
bf16 a weight has $w = 2$ bytes, so a step at batch $b$ performs $2Nb$
FLOPs on $2N$ bytes, which is $b$ FLOPs per byte. The RTX 4090 offers
$P = 165$ TFLOP/s in bf16 and, by its datasheet, 1,008 GB/s of bandwidth
(:numref:`tab_gpu_specs`), so it can perform 164 FLOPs in the time that one
byte takes to arrive. At batch 1 the GPU does one operation for every byte
that it reads, and it could have done 164. Decoding at small batch is bound
by memory, and the cache only makes it more so.

As for the cache, the reference model has 18 blocks with 4 key-value heads
of width 64. Keys and values at two bytes per number make
$k = 2 \cdot 18 \cdot 4 \cdot 64 \cdot 2 = 18{,}432$ bytes per cached
token, so a context of 1,024 tokens adds 19 MB to 277 MB of weights. The
cell computes the bound at batch 1 for the reference model and for three
released models of the Qwen3 family, of 0.6, 1.7 and 4 billion parameters.

```{.python .input #budgets-decode-roofline}
%%tab pytorch
BW = 1008e9  # RTX 4090 memory bandwidth, bytes/s (NVIDIA's specification)
PEAK = d2l.GPU_PEAK_BF16['NVIDIA GeForce RTX 4090']  # dense bf16 FLOP/s
MODELS = ('r2', 'Qwen/Qwen3-0.6B', 'Qwen/Qwen3-1.7B', 'Qwen/Qwen3-4B')
CTX = 1024  # tokens already in each sequence's cache

def decode_roofline(N, w, kv_bytes, ctx, batch, bw=BW, peak=PEAK):
    """Tokens per second of a decode step: the larger of the memory time
    (weights once, every sequence's cache) and the compute time."""
    t_mem = (N * w + batch * ctx * kv_bytes) / bw
    t_cmp = 2 * N * batch / peak
    return batch / np.maximum(t_mem, t_cmp)

arch = cfg.arch
kv_r2 = 2 * arch.L * arch.H_kv * arch.d_h * 2  # keys and values, 2 bytes each
shapes = d2l.decode_shapes(MODELS)  # parameters and cache bytes per token
assert shapes['kv_bytes'][0] == kv_r2
print(f'KV cache per token: {kv_r2:,} bytes (reference model)')
roof = decode_roofline(shapes['params'], 2, shapes['kv_bytes'], CTX, 1)
print('roofline at batch 1, context 1,024 (tok/s): ' + ', '.join(
    f'{m.split("/")[-1]} {r:,.0f}' for m, r in zip(MODELS, roof)))
```

By this bound the reference model could decode about 3,400 tokens per
second for a single sequence, and the 4B model 123. At batch 1 the bound is
little more than the bandwidth divided by the bytes of the weights: thirty
times the weights give about a thirtieth of the rate. So far this is
arithmetic. A roofline is a bound and not a prediction, and the next
question is how close a real decoder comes to it.

### Measured Decode Rates

The function `d2l.decode_rates` returns measurements that were made once,
on one RTX 4090 with nothing else running on it, and that are distributed
with the book. For each model and for batches of 1, 8, 32 and 128
sequences, a cache of 1,024 positions is filled with random keys and
values, and 128 further tokens are decoded. The time of a step does not
depend on what the cache contains. The time of the 128 steps is divided by
128, and the table reports the median of three repeats.

The step is a plain PyTorch function written for this measurement, and the
output calls it *eager*. The word here means that the operations are those
of the model as written, none of them fused by a compiler. It does not
mean that Python launches them one by one: the step is recorded once as a
CUDA graph and replayed, so that the host does not launch every kernel
separately (:numref:`subsec_comp-overhead`).

The table prints tokens per second, and its last column divides the rate
at batch 1 by the roofline. This roofline differs from the previous cell's
in two details. A step of the measurement reads the whole cache buffer of
$1{,}024 + 128$ positions. And the bandwidth is the 918 GB/s that a large
copy reaches on this card, which we measure in the next subsection, in
place of the datasheet's number.

```{.python .input #budgets-decode-rates}
%%tab pytorch
NEW_TOKENS = 128  # decode steps per timed repeat
dec = d2l.decode_rates(MODELS, batches=(1, 8, 32, 128), ctx=CTX,
                       new_tokens=NEW_TOKENS)
rates, box = dec.rates, dec.box.iloc[0]  # box: the card's constants
BW_ACH = d2l.copy_bandwidth(box, BW)  # what a large copy reaches (next cell)
assert BW_ACH <= BW  # no kernel beats the datasheet
# A step reads the whole cache buffer of CTX + NEW_TOKENS slots
rates['roofline'] = decode_roofline(rates['params'], 2, rates['kv_bytes'],
                                    CTX + NEW_TOKENS, rates['batch'],
                                    bw=BW_ACH)
d2l.show_decode_table(rates)
d2l.plot_decode(rates)
```

Read the last column first. At batch 1 the reference model reaches a
quarter of its roofline, and the 4B model four fifths. The bound is missed,
and it is missed by the most for the smallest model. We devote the next
subsection to this gap.

Then read along a row. Eight sequences decode about six times as many
tokens per second as one. The weights are read once for the whole batch, so
the largest part of a step is shared. Batching is not free, however. A step
at batch 8 takes 1.2 to 1.5 times as long as a step at batch 1, because
eight caches are read where one was read before. The byte count of
:eqref:`eq_lm_bud_roofline` predicts 1.15 to 1.7. And the gain wears off:
from batch 32 to batch 128 the reference model gains a factor of 1.7 for
four times the sequences. At batch 128 its step reads 2.7 GB of cache and
0.28 GB of weights. A model that was small when we counted its parameters
is no longer small when we count what its users make it remember. This is
why the number of parameters alone is a poor measure of serving cost.

The dash in the last row is a limit of another kind. The 4B model with 128
caches does not fit into the 24 GB of the card. Capacity decides which
batches exist, and bandwidth decides how fast they run. In the plot the
dashed rooflines bend over as the cache grows, and the measured curves of
the three smaller models close in on them. The longer a step takes, the
less its fixed costs matter, and these fixed costs are our next subject.

### Anatomy of a Batch-1 Step

Why does a step at batch 1 take up to four times as long as its bytes
require? A bound that is missed by a factor of four for one model and by a
quarter for another is of little use until we know what it leaves out. It
leaves out two things, and both can be measured.

The first is the bandwidth itself. The 1,008 GB/s of the datasheet is what
the memory interface can deliver. To see what a kernel obtains, we copy a
buffer of 2 GiB from one place in the memory of the GPU to another. A copy
reads every byte and writes it, so it moves twice the size of the buffer.

The second is that a step consists of many operations, a sequence of
several hundred to more than a thousand kernels: matrix products,
normalizations, additions, the rotations of the position encoding, the
copies that write into the cache. :numref:`sec_perf_model` showed that an
operation launched from Python costs some ten microseconds before it does
any work, and
:numref:`subsec_comp-overhead` that a CUDA graph removes the part of this
that the host contributes. Something remains, because every kernel must
still start, run and finish on the GPU. We measure the remainder with a
CUDA graph of 1,000 kernels, each of which adds two numbers. Let $c$ be this
cost per kernel and $n_k$ the number of kernels in a step, counted in a
profiler trace. A step at batch 1 should then take about

$$
t_{\textrm{step}} \approx \frac{Nw + Tk}{\beta_{\textrm{mem}}} + n_k\,c,
$$
:eqlabel:`eq_lm_bud_step`

with the measured bandwidth for $\beta_{\textrm{mem}}$. The first term
grows with the size of the model. The second grows with the number of its
operations, that is, with its depth and not with its width.

The cell prints the two constants of the card and two tables. The first
table sets the two terms beside the measured step. The second runs the same
step in three ways. *Eager* is the measurement of the previous cell.
*Compiled* passes the step through `torch.compile`, which fuses chains of
element-wise operations into single kernels (:numref:`sec_compilation`),
before the graph is recorded. *Dedicated* is a serving engine written for
decoding. We use vLLM :cite:`Kwon.Li.Zhuang.ea.2023`, the engine that ran
the judge model in :numref:`sec_lm_rag`, in the version that the output
names. It stands here as one example of its kind, and the column is not a
ranking of engines.

```{.python .input #budgets-anatomy-of-a-batch-1-step}
%%tab pytorch
one = rates[rates['batch'] == 1].set_index('model')
st = dec.stacks.set_index('model')  # rows by model size
step_bytes = 2 * one['params'] + (CTX + NEW_TOKENS) * one['kv_bytes']
anatomy = pd.DataFrame(dict(
    weights_mb=2 * one['params'] / 1e6,
    kernels=st['eager_ops'],  # GPU operations of one eager step
    bytes_ms=1e3 * step_bytes / BW_ACH,  # bytes over the copy bandwidth
    fixed_ms=1e-3 * st['eager_ops'] * box['kernel_us']))  # n_k · c
anatomy['model_ms'] = anatomy['bytes_ms'] + anatomy['fixed_ms']
anatomy['eager'] = one['ms']  # measured: CUDA graph of the eager step
anatomy['compiled'] = st['compiled_ms']  # fused by torch.compile
anatomy['compiled_kernels'] = st['compiled_ops']  # its GPU operations
anatomy['dedicated'], anatomy['stack'] = st['dedicated_ms'], st['dedicated']
d2l.show_decode_anatomy(anatomy, box, BW)
d2l.plot_decode_anatomy(anatomy)
```

A large copy reaches 918 GB/s, 91% of the datasheet, and the quartiles of
its twenty repeats round to the same number. This is the bandwidth that
belongs in the roofline, and the previous table already used it. A kernel
in a CUDA graph costs 0.85 microseconds even when it has almost nothing to
do. That is less than a tenth of a launch from Python, and it is not zero.

Now the first table. The reference model has 277 MB of weights and launches
770 kernels per step. Reading its bytes takes 0.32 ms, and starting its
kernels takes 0.66 ms. The step spends twice as long on getting kernels
under way as on the memory traffic that the roofline counts. For the 4B
model the weights have grown thirtyfold and the kernels have merely
doubled, so the bytes take 8.9 ms and the kernels 1.35 ms. Along the table
the share of the fixed cost in the measured step falls from about a half to
about an eighth. This is why the smallest model misses its roofline by the
most: a narrower model does not launch fewer kernels. The four models have
18, 28, 28 and 36 blocks, and each launches about 44 kernels per block,
whatever its width.

When are the two terms equal? When the bytes of the weights take as long
as the kernels. For a thousand kernels that is
$0.85\,\textrm{ms} \times 918\,\textrm{GB/s} \approx 780$ MB, or 390
million parameters in bf16. Below roughly 400 million parameters a batch-1
decoding step on this card consists mostly of kernels starting.

The two terms do not explain everything. Their sum lies within 15% of the
measured step for the two larger models and falls short by about a quarter
for the two smaller ones, by 0.4 ms for the reference model and 0.7 ms for
Qwen3-0.6B. Divided by the number of kernels, the shortfall is close to
half a microsecond per kernel in every row. It is as if a kernel that does
real work cost more to start and to finish than one that adds two numbers.
That is a guess. The two larger models would show the same shortfall if
their kernels read the weights at less than the bandwidth of a copy, and
we have not measured where this time goes.

The second table shows what can be done. Compilation cuts the number of
kernels to about a third, and the step becomes shorter by half for the
reference model and by a sixth for the 4B model. The compiled step of the
4B model takes 9.4 ms against 8.9 ms for its bytes alone. At this size a
decoder that fuses its kernels runs within a few percent of the bandwidth
bound, and whatever is left to gain must come from moving fewer bytes.

The dedicated engine is faster than the eager step for the three Qwen3
models, by a third for the smallest and a seventh for the largest. For the
two larger ones it matches the compiled step to within a few percent. For
the reference model it is slower than our plain eager step, 1.42 against
1.34 ms. A serving engine does work on the host at every step, such as
scheduling requests and sampling tokens. A likely reason is that this work,
invisible beside the 9 ms of a 4B model, is no longer small beside 0.3 ms
of weights. We did not measure it separately.

In the plot each bar stacks the two terms as shares of the eager step, and
the markers show the three measured steps. What should one choose? For a
model of a few hundred million parameters that decodes one sequence at a
time, the kernels matter more than the bytes, and the step should be
compiled. For a model of several billion parameters the step is its bytes.
There the options are a larger batch and weights that take fewer bytes.

For the budget the anatomy carries a warning. The lifetime objective
charges a generated token in proportion to $N$, so that a model of half
the size generates at half the cost. At batch 1 and below a few hundred
million parameters this is not what the card does. A narrower model
launches as many kernels, and its step is hardly shorter. In that regime
the objective promises a saving from small models that the GPU does not
deliver.

### The Optimum in GPU-Seconds

We can now state both bills in one unit, seconds of an RTX 4090, and solve
the problem again. For training we take the measured throughput of the
reference run, whose model FLOPs utilization (MFU) was 0.55
(:numref:`sec_lm_reference_model`). We assume that a model of another size
trains at the same utilization, so that its seconds per token are
proportional to $N$. For decoding we assume that the model is served at
batch 32 and not at batch 1. A demand that is large enough to matter comes
from many users at once, and a server collects their requests into
batches. Here we cannot use the measurements directly, because the optima
lie between 5 and 15 billion parameters and the largest model that we
could measure on this card has 4 billion. We therefore use the roofline
:eqref:`eq_lm_bud_roofline` at batch 32, with the cache of the 4B model,
as a formula for the dependence on $N$, and multiply it by the fraction
$\eta$ of this roofline that the 4B model reached. What is left of the
kernel costs at this batch is contained in $\eta$. (A power law through
the four measured rates would do worse. It would continue the slope of the
small models, whose steps at batch 32 are mostly cache, into a range where
the steps are mostly weights.)

Both assumptions are bold. A model of ten billion parameters cannot be
trained on one card with 24 GB of memory at any useful speed, and we price
it as if it could. The calculation is made in the currency of this card,
not on it.

```{.python .input #budgets-measured-optimum}
%%tab pytorch
log = d2l.reference_run_log()  # r2's training log, or its labelled stand-in
train = d2l.training_rate(log)  # GPU-seconds per token at train.N
big = rates[rates['batch'] == 32].iloc[-1]  # the largest model, batch 32
measured = not math.isnan(big['tok_s'])
eta = big['tok_s'] / big['roofline'] if measured else 1.0  # its efficiency

def decode_seconds(N):  # GPU-seconds per generated token at batch 32
    return 1 / (eta * decode_roofline(N, 2, big['kv_bytes'],
                                      CTX + NEW_TOKENS, 32, bw=BW_ACH))

def gpu_seconds(N, D, D_inf):  # lifetime GPU-seconds on one RTX 4090
    return D * train.seconds * N / train.N + D_inf * decode_seconds(N)

def measured_optimum(loss, D_inf, *fit):
    """N* minimizing gpu_seconds on the contour, searched in log N."""
    def log_cost(log_N):
        N = math.exp(log_N)
        return math.log(gpu_seconds(N, contour_tokens(N, loss, *fit), D_inf))
    lo = log_n_min(loss, *fit)
    return math.exp(optimize.minimize_scalar(
        log_cost, bounds=(lo + 1e-6, lo + 10), method='bounded',
        options=dict(xatol=1e-9)).x)

print(f'{"D_inf":>6} {"N* (FLOPs)":>11} {"N* (GPU-s)":>11} {"ratio":>6}')
for D_inf in (1e11, 1e12, 1e13):
    N_f = solve_optimum(LOSS, D_inf, *hoff)[0]
    N_t = measured_optimum(LOSS, D_inf, *hoff)
    print(f'{d2l.fmt_power(D_inf):>6} {N_f / 1e9:10.1f}B {N_t / 1e9:10.1f}B '
          f'{N_t / N_f:6.2f}')
print(f'training at MFU {train.mfu:.2f}; decode at batch 32: roofline × '
      + (f'{eta:.2f} ({big["model"].split("/")[-1]} measured)' if measured
         else '1 (rates pending)'))
```

The last line explains the table. Training ran at 0.55 of the peak
arithmetic of the card. Decoding at batch 32 reached 0.77 of its roofline
for the 4B model, and that roofline is a bound of memory: 1,684 tokens per
second at $2N$ FLOPs each are about 14 TFLOP/s, less than a tenth of the
peak.

What does this do to the two prices? Take the 4B model. A generated token
costs 1/1,684 of a second, or 0.6 ms. The reference run needed 3.8 hours on
four cards for 3.15 billion tokens (:numref:`sec_lm_reference_model`),
which is about 17 microseconds of GPU time per token. The 4B model is 29
times as large, so at the same utilization one of its training tokens
would take about 0.5 ms. In seconds of this card a generated token thus
costs about as much as a training token, where the FLOP count said a
third.

The optimum moves accordingly, and by less than one might now expect. At
$10^{12}$ and $10^{13}$ generated tokens the optimal model is about a sixth
and a fifth smaller than under the FLOP count. At $10^{11}$ tokens the two
agree to within 4%, since so small a demand hardly moved the optimum in the
first place. Why is the shift so modest, when the weight of a generated
token has tripled? For two reasons. A part of the decoding time does not
shrink with the model. At batch 32 the step of the 4B model reads about
5 GB of cache beside 8 GB of weights, and the calculation charges the same
cache to a model of any size. Only the part of the price that grows with
$N$ can move the optimum, and this part is about 0.7 of a training token:
twice the third of the FLOP count, not three times. And the optimum
responds gently to demand in any case. We saw above that a tenfold demand
shrinks the optimal model by less than half.

The demand of this calculation counts generated tokens only. A prompt is
processed in one pass over all its positions, which is bound by arithmetic
as training is (:numref:`subsec_kv-cache-prefill-decode`). Its tokens
should therefore stay close to the third of a training token that the FLOP
count gave them. We did not measure a prefill here.

The direction of the shift is general. Decoding is bound by memory where
training is mostly arithmetic, so a count of seconds moves the optimum
further toward small models than a count of FLOPs does. The size of the
shift belongs to this card, this batch, this context and this decoder. On
another accelerator the bandwidth, the peak and their ratio are different,
and a large model is spread over several devices. What the rates depend on
is the subject of :numref:`chap_lm_hardware`.

## Repeated Data

Every optimum of this section asks for more tokens than the rule did: 600
per parameter in place of 79 in the worked case under Hoffmann's constants,
and thousands in :numref:`tab_lm_bud_released`. Where do they come from?
Good text is finite (:numref:`chap_lm_data`), and a run that needs more
tokens than it has must read some of them again.
:numref:`subsec_lm_mix_temperature` introduced the estimate of
:citet:`Muennighoff.Rush.Barak.ea.2023` for what a repeated token is worth.
If $U$ unique tokens are read for $E$ epochs, that is, with $R = E - 1$
repetitions, the model learns about as much as from

$$
D' = U + U R^* \left(1 - e^{-R/R^*}\right)
$$
:eqlabel:`eq_lm_bud_effective`

fresh tokens, where $R^* \approx 15.4$ is a constant that the authors
fitted to their runs. (The $E$ of this subsection counts epochs, as in
:numref:`subsec_lm_mix_temperature`. It is not the `E` of the code, which
is the floor $L_\infty$.) The form is a summary of experiments and has no
derivation. Its derivative is what a planner needs. One more epoch at
epoch $E$ adds $dD'/dE = U e^{-(E-1)/R^*}$ effective tokens, so the worth
of an epoch, measured in epochs of fresh text, decays exponentially on a
scale of $R^*$ epochs. The cell checks `d2l.effective_tokens`, the function
of :numref:`subsec_lm_mix_temperature`, in two ways: one epoch must be
worth $U$, and the derivative must agree with finite differences. Then it
evaluates the derivative at the 4th, the 16th and the 40th epoch.

```{.python .input #budgets-repeated-data}
%%tab pytorch
U, R_star = 1.0, 15.4  # unique tokens (one unit); Muennighoff et al.'s R*
def eff(epochs):  # effective tokens D' of U unique tokens repeated
    return d2l.effective_tokens(U, epochs, r_star=R_star)

print(f'effective tokens at one epoch equal U: {eff(1.0) == U}')
epoch, h = np.array([4.0, 16.0, 40.0]), 1e-5  # epochs, step
fd = (eff(epoch + h) - eff(epoch - h)) / (2 * h)
marginal = U * np.exp(-(epoch - 1) / R_star)  # dD'/dE above one epoch
print(f'derivative vs finite differences: {np.abs(fd - marginal).max():.1e}')
print("marginal value dD'/dE at epoch 4 / 16 / 40: " + ' / '.join(
    f'{m:.2f}' for m in marginal) + ' of a fresh epoch')
epochs = np.linspace(1, 60, 237)
d2l.plot(epochs, [epochs * U, eff(epochs), np.full_like(epochs,
                                                       U * (1 + R_star))],
         'epochs over U unique tokens', "effective tokens D' / U",
         legend=['fresh data', 'repeated', 'limit U(1 + R*)'],
         fmts=('k:', '-', 'k--'), ylim=(0, 25), figsize=(4.5, 3))
```

The fourth epoch is still worth 0.82 of a fresh one. The sixteenth is worth
0.38 and the fortieth 0.08, a twelfth of a fresh epoch. The value keeps
falling, so from the fortieth epoch on it takes about 26 further passes to
learn as much as from one epoch of new text, and all the passes that could
ever follow are worth 1.2 epochs together. In the plot the effective tokens
leave the dotted line of fresh data early and flatten under the dashed
limit $U(1 + R^*) = 16.4\,U$. However often a corpus is read, it is never
worth more than 16.4 corpora of its size read once. The approach to the
limit is expensive, too: the worth of ten epochs of fresh text takes 14.5
epochs of repeated text.

When does this bite? Suppose that a budget like the largest of
:numref:`tab_lm_bud_released`, 36 trillion tokens, had to be drawn from a
pool of 9 trillion, about the size of the pool described in
:numref:`subsec_lm_mix_cases`. (The pairing is ours: the budget is one
model's and the pool another's.) That is four epochs, and by
:eqref:`eq_lm_bud_effective` they are worth 3.7 epochs of fresh text. A
loss of some 7% will cost no planner any sleep. The warning concerns runs
that go into tens of epochs, and those are the runs of people with little
text.

For the budget this means that the $D$ of the contour counts effective
tokens, while the training bill counts the tokens that are processed, $UE$.
With enough fresh text the two agree, and nothing in this section changes.
When text is short, each further reduction of $\Delta_D$ costs more than
the law says, and below $\Delta_D = B\,(16.4\,U)^{-\beta}$ it cannot be had
at any cost. The wall moves to the right, and the optimum moves back toward
larger models. Exercise :exref:`ex_lm_budgets-repeated` works this out.

## Fitting the Law on the Ladder

All optima so far were computed with constants that somebody else fitted to
other models, on another corpus, with another tokenizer, and the two
published sets disagree by a factor of four. Whoever plans a real run fits
the law to small runs of their own and extrapolates. We are in a position
to try this. :numref:`subsec_lm_ref_ladder` left us the *ladder*: three
smaller models of 25, 54 and 88 million parameters, trained with the recipe
of the reference model at half its batch, and the reference model itself.
Each of the four is finished at about 5, 10 and 20 tokens per parameter.
The two shorter budgets were finished by a decay of the learning rate that
branches from the stable phase of the run, the stretch of constant
learning rate between warmup and decay. Can twelve runs tell us the
constants?

### The Ladder's Points

The cell lists the twelve points. Each is a finished run, with its learning
rate decayed to zero, and all are evaluated on the same held-out tokens.

```{.python .input #budgets-ladder-points}
%%tab pytorch
pts = d2l.ladder_points()  # 21.2's ladder: finished and plateau points
fin = pts[pts['finished']].reset_index(drop=True)
print(f'{"size":>11} {"N":>6} {"tokens":>7} {"D/N":>5} {"val loss":>8}')
for r in fin.itertuples():
    print(f'{r.size:>11} {r.N / 1e6:5.0f}M {r.tokens / 1e9:6.2f}B '
          f'{r.tokens_per_param:5.1f} {r.val_loss:8.3f}')
```

The sizes span a factor of 5.5, from 25 to 138 million parameters, and the
tokens a factor of 25, from 0.13 to 3.15 billion. The losses run from 4.6
down to 3.0 nats. With twelve points and five constants ($L_\infty$, $A$,
$B$, $\alpha$ and $\beta$) seven degrees of freedom remain. The two spans
will matter below. Note also what $N$ counts here: all parameters, the tied
embedding included. The embedding is 18% of the reference model and half of
the smallest model of the ladder, and an exercise asks what this does to
the fit.

### Fitting the Chinchilla Form

We follow the procedure of Hoffmann et al. The law is fitted to the
logarithm of the loss, where the right side of :eqref:`eq_lm_bud_law`
becomes the logarithm of a sum of three exponentials. The residuals enter
through a Huber loss, which is quadratic for residuals below a threshold,
here $10^{-3}$, and linear beyond it, so that a single bad point cannot
steer the fit. Our residuals will turn out to be more than ten times the
threshold, so for us the fit minimizes absolute deviations for the most
part. The objective has flat directions and several local minima. It is
therefore minimized by L-BFGS :cite:`Liu.Nocedal.1989` from many starting
points, and the best result is kept. The first cell defines the law and the
objective with its gradient, and the second the search.

```{.python .input #budgets-fitting-the-chinchilla-form-1}
%%tab pytorch
def law(N, D, E, A, B, alpha, beta):  # eq_chinchilla_law
    return E + A / N ** alpha + B / D ** beta

def huber_objective(p, logN, logD, logL, delta=1e-3):
    """Huber loss of the residuals LSE(e, a − α log N, b − β log D) − log L,
    and its gradient in p = (e, a, b, α, β)."""
    e, a, b, alpha, beta = p
    terms = np.stack([np.full_like(logN, e), a - alpha * logN,
                      b - beta * logD])
    lse = np.logaddexp.reduce(terms, axis=0)  # log of the law's loss
    r = lse - logL
    g = np.exp(terms - lse) * np.clip(r, -delta, delta)  # softmax × ψ(r)
    grad = np.r_[g.sum(1), -g[1] @ logN, -g[2] @ logD]
    return special.huber(delta, r).sum(), grad
```

```{.python .input #budgets-fit-law}
%%tab pytorch
BOUNDS = [(-2, 3), (-5, 40), (-5, 40), (0, 3), (0, 3)]  # e, a, b, α, β
HOFFMANN_STARTS = np.stack(np.meshgrid(  # e, a, b, α, β: their grid
    np.arange(-1, 1.5, 0.5), np.arange(0, 30, 5), np.arange(0, 30, 5),
    np.arange(0, 2.5, 0.5), np.arange(0, 2.5, 0.5)), -1).reshape(-1, 5)
TOL = dict(ftol=1e-15, gtol=1e-14, maxiter=5000)  # the loss is about 1e-5

def fit_law(N, D, L, init=None, seed=0):
    """(E, A, B, α, β) minimizing huber_objective within BOUNDS (which keep
    exp() finite when a ladder cannot pin an exponent), refined from the 8
    best of HOFFMANN_STARTS, or from the 2 best of init and 7 perturbations
    of it."""
    data = np.log(N), np.log(D), np.log(L)
    if init is None:
        starts, refine = HOFFMANN_STARTS, 8
    else:
        p = np.r_[np.log(init[:3]), init[3:]]
        noise = np.random.default_rng(seed).standard_normal((7, 5))
        starts = np.clip(p + np.r_[np.zeros((1, 5)), 0.1 * noise],
                         *np.array(BOUNDS).T)
        refine = 2
    best = np.argsort([huber_objective(s, *data)[0] for s in starts])
    fit = min((optimize.minimize(huber_objective, starts[i], data, jac=True,
                                 method='L-BFGS-B', bounds=BOUNDS,
                                 options=TOL) for i in best[:refine]),
              key=lambda res: res.fun)
    return (*np.exp(fit.x[:3]), *fit.x[3:])
```

One detail of `fit_law` is easy to miss, and the rest of the section
depends on it. The objective is tiny. A point whose residual is 0.01 in the
logarithm contributes about $10^{-5}$ to it, and all twelve points together
about $10^{-4}$. SciPy's L-BFGS routine stops when no component of the
gradient exceeds $10^{-5}$, or when a step lowers the objective by less
than about $2 \times 10^{-9}$. Neither threshold shrinks with an objective
that is itself so small. With its default settings the routine therefore
declares convergence early, while the fit is still close to its starting
point, and the result depends on where it started. The settings in `TOL`
tighten both rules by many orders of magnitude. The main fit then evaluates
the objective at the 4,500 starting points of Hoffmann et al.'s grid and
refines the eight best. We shall meet the stopping rules again when the
fit is repeated many times.

```{.python .input #budgets-fitting-the-chinchilla-form-2}
%%tab pytorch
d2l.show_ladder_label(fin)  # a stand-in ladder's numbers carry its label
N, D, L = (fin[c].to_numpy(float) for c in ('N', 'tokens', 'val_loss'))
params = fit_law(N, D, L)
dof = len(L) - len(params)
rms = math.sqrt(np.sum((L - law(N, D, *params)) ** 2) / dof)
print('E = {:.2f}, A = {:.3g}, B = {:.3g}, α = {:.2f}, β = {:.2f}'.format(
    *params))
print(f'residual RMS: {rms:.4f} nats ({dof} degrees of freedom)')
```

The fit puts the floor at 2.89 nats and both exponents near 0.8, more than
twice the published values. Before we make anything of this, look at the
residual and at the floor. The residual is 0.05 nats, several times the
seed spread of 0.012 nats that the small preset showed in
:numref:`subsec_lm_ref_noise`. The points do not scatter about the fitted
surface by chance alone. Over this range they do not quite have its shape.
Most of the misfit sits in two points, the shortest and the longest budget
of the reference model, which is also the one size that was trained at
twice the batch of the others.

And a floor of 2.89 lies only 0.125 nats below the best model of the ladder.
It says that no model, however large and however long it is trained, could
improve on our 138 million parameters by more than an eighth of a nat. That
is hard to believe. The last step of the ladder alone, from 88 to 138
million parameters at about twenty tokens each, lowered the loss by 0.15
nats. With so high a floor the remaining losses are small, and the
exponents must be steep to produce them. A lower floor with gentler
exponents might describe the twelve points almost as well. Whether it would
is a question that we can put to the procedure itself.

### Recovery of Known Exponents

Suppose that the law held exactly, with the constants we have just fitted,
and that our runs differed from it by noise of 0.05 nats and nothing else.
Would the procedure find the exponents again? This is a question about the
procedure and about the design, that is, about which sizes and budgets
were run. It can be answered without training anything. The cell simulates
200 ladders at the same twelve pairs $(N, D)$, with Gaussian noise of the
size of the residual, and refits each. A refit does not repeat the search
over the grid. It starts from the fitted constants and from seven random
perturbations of them, and refines the best two.

This is where the stopping rules matter most. All refits start in the
same place. If they stopped early they would all stay near it, and their
spread, which is our measure of uncertainty, would come out far too small.
An optimizer that stops early manufactures confidence.

```{.python .input #budgets-recovery}
%%tab pytorch
d2l.show_ladder_label(fin)
rng = np.random.default_rng(0)
sims = np.array([fit_law(N, D, law(N, D, *params) + rng.normal(
    0, rms, len(L)), init=params)[3:] for _ in range(200)])
for j, name in enumerate(('α', 'β')):
    lo, med, hi = np.percentile(sims[:, j], [5, 50, 95])
    pinned = '' if hi - lo <= 0.3 else '; the ladder cannot pin this exponent'
    print(f'recovered {name}: median {med:.2f} (true {params[3 + j]:.2f}), '
          f'90% range [{lo:.2f}, {hi:.2f}]{pinned}')
```

In the median the refits return what was put in: 0.74 for $\alpha$ and
0.84 for $\beta$, against 0.74 and 0.82. This is no great feat, since
every refit started at the true constants. And we have one ladder, which
is one draw, and the draws are far apart. Nine in ten of the recovered
values of $\alpha$ lie between 0.04 and 2.44, a factor of sixty. The token
exponent $\beta$ is held between 0.63 and 1.04, which is better and still
a range of 0.4. The cell reports both as not pinned, by its rule that a
90% range should be no wider than 0.3.

The difference between the two exponents has a plain cause. The tokens of
the ladder vary by a factor of 25, and every size is seen at three budgets.
The sizes vary by a factor of 5.5. Over so short a range a constant plus a
power law is nearly a straight line in $\log N$. A line has two parameters,
and the law spends three on it: the floor $L_\infty$, the constant $A$ and
the exponent $\alpha$. They can be traded against each other with little
change in the fit. Note how generous the test was. The law was true by
construction, the noise was Gaussian, every refit started from the true
constants, and the exponent could still not be recovered.

### Intervals for the Exponents

The simulation assumed that the law is right. The bootstrap
:cite:`Efron.1979` does not: it resamples the measured points. We keep the
four sizes and draw, within each size, three of its three budgets with
replacement. This is done 1,000 times, with a refit each time, and the
2.5th and 97.5th percentiles of the fitted exponents form a 95% interval.

```{.python .input #budgets-intervals}
%%tab pytorch
simulated = d2l.show_ladder_label(fin)
RESAMPLES = 1000  # 500 if cells 12-17 exceed 90 s on the committed ladder
rng = np.random.default_rng(1)
by_size = [np.flatnonzero(fin['size'] == s) for s in fin['size'].unique()]
draws = [np.concatenate([rng.choice(i, len(i)) for i in by_size])
         for _ in range(RESAMPLES)]  # budgets resampled within each size
boot = np.array([fit_law(N[i], D[i], L[i], init=params) for i in draws])
inside = {}
print(f'95% intervals from {RESAMPLES:,} resamples')
for j, name in ((3, 'α'), (4, 'β')):
    lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
    inside[name] = [k for k, fit in FITS.items() if lo <= fit[j] <= hi]
    print(f'{name}: {params[j]:.2f} [{lo:.2f}, {hi:.2f}]; ' + ', '.join(
        f'{k} {fit[j]:g}' for k, fit in FITS.items()))
count = {2: 'both fits', 1: 'one fit', 0: 'neither fit'}
if simulated:  # generated from Hoffmann's constants: containment is circular
    print("simulated ladder: generated at Hoffmann's α and β, so no verdict")
else:
    print('published value inside the 95% interval: ' + '; '.join(
        f'{n} {count[len(k)]}' + (f' ({k[0]})' if len(k) == 1 else '')
        for n, k in inside.items()))
```

The bootstrap agrees with the simulation about $\alpha$, whose interval
runs from 0.05 to 2.45, and it is less sure about $\beta$, from 0.18 to
0.99. The last line of the output states that the published exponents lie
inside both intervals. It would be easy to report this as agreement with
Chinchilla, and it would be wrong. The interval for $\alpha$ also contains
0.1 and 2. An interval that contains almost everything confirms nothing:
our ladder is compatible with the published exponents because it is
compatible with nearly any exponents.

### A Withheld Point

If the fit cannot tell us its exponents, can it at least predict a loss?
The proper test is a run that the fit has not seen, and the hardest choice
among ours is the corner of the ladder: the reference model at its full
budget, the largest model with the most tokens. We withhold it, fit the
other eleven points with a full search, and predict the twelfth. The
interval comes from the bootstrap resamples that happened not to contain
the point, each with noise of the size of the residual added to its
prediction. It is less clean than the prediction: those refits started
from the fit to all twelve points, and so the interval is not quite blind
to the point that it is meant to cover.

```{.python .input #budgets-withheld}
%%tab pytorch
d2l.show_ladder_label(fin)
rng = np.random.default_rng(2)
w = int(np.lexsort((D, N))[-1])  # the largest model's largest budget
keep = np.arange(len(L)) != w
p_w = fit_law(N[keep], D[keep], L[keep])  # a full search: no start saw w
pred = law(N[w], D[w], *p_w)
out = [law(N[w], D[w], *p) + rng.normal(0, rms)
       for p, i in zip(boot, draws) if w not in i]
lo, hi = np.percentile(out, [2.5, 97.5])
print(f'predicted {pred:.3f} [{lo:.3f}, {hi:.3f}], measured {L[w]:.3f} '
      f'({len(out)} resamples without it)')
d2l.plot_ladder_fit(fin, lambda n, d: law(n, d, *p_w), w, (pred, lo, hi))
```

The prediction is 3.10 nats, the measurement 3.015, and the interval from
2.96 to 3.25 contains it. So the fit errs by 0.08 nats, on the pessimistic
side, for a run with nearly twice the tokens of any run that it saw. The
same fit could not tell an exponent of 0.1 from an exponent of 2. Both
statements hold at once, and the trade-off between floor, constant and
exponent is the reason. Many combinations of the three describe almost the
same surface over the region of the data. They agree about losses there
and nearby, and they disagree about the constants. A scaling law fitted to
a small ladder is a fair predictor of losses and a poor witness to its own
constants.

We should not make too much of the prediction either. Its interval is
0.14 nats wide on either side, which is the difference between the two
largest sizes of the ladder. And in the plot the fitted curves of the
three larger sizes lie within about a tenth of a nat of each other at the
right edge. The fit expects little from further size, and the withheld run
did better than that. The fit to all twelve points expects no more. We
noted that it misses this very point, and it does so by nearly as much. A
fit that minimizes absolute deviations does not bend toward a single
point, whether it sees the point or not.

### Plateau Points

One more check concerns the points that may enter a fit at all. Each decay
of the ladder was branched from a state in the stable phase of its run,
where the learning rate was still at its peak. There are eight such states,
two for each size, and the output calls them *plateau points*. It is
tempting to use them: twenty points in place of twelve, at no cost. But a
model whose learning rate has not decayed is not a finished model. In the
reference run the decay alone lowered the loss by about 0.11 nats
(:numref:`sec_lm_reference_model`), nine times the seed spread.

The warning is an old one. :citet:`kaplan2020scaling` read the losses of
their short budgets off the intermediate checkpoints of one long schedule,
and Hoffmann et al. pointed out that such losses are too high and make
data look less useful than it is (:numref:`sec_scaling-laws`). Later
reanalyses attribute most of the disagreement between the two studies to
other causes, among them whether the embedding was counted and how the
small models were tuned
:cite:`Pearce.Song.2024,Porian.Wortsman.Jitsev.ea.2024`. That an
unfinished point is biased is not in dispute. The cell adds the eight
states to the fit.

```{.python .input #budgets-plateau}
%%tab pytorch
simulated = d2l.show_ladder_label(pts)
plateau = (~pts['finished']).sum()
if simulated:
    print('simulated ladder: no plateau points to add')
else:
    p_all = fit_law(*(pts[c].to_numpy(float) for c in (
        'N', 'tokens', 'val_loss')), init=params)
    shift, sd = np.subtract(p_all[3:], params[3:]), boot[:, 3:].std(0)
    print(f'with {plateau} plateau points: α = {p_all[3]:.2f}, '
          f'β = {p_all[4]:.2f}')
    print(f'shift vs the finished-point fit: Δα = {shift[0]:+.2f} '
          f'({shift[0] / sd[0]:+.1f} bootstrap SDs), Δβ = {shift[1]:+.2f} '
          f'({shift[1] / sd[1]:+.1f} SDs)')
```

With the plateau points $\alpha$ moves from 0.74 to 2.45 and $\beta$ from
0.82 to 0.63. Neither move settles anything. The new $\alpha$ is the upper
end of the bootstrap interval that we computed without the plateau points,
and the new $\beta$ lies well inside its interval. The output counts 2.1
standard deviations for $\alpha$, but for an interval as lopsided as this
one a standard deviation is a poor yardstick. A ladder that cannot name
its exponents cannot show a bias in them either. The case against the
plateau points is the direct one: 0.11 nats between an unfinished model
and a finished one, which is more than twice the residual of the fit. A
point enters a scaling fit as a finished run or not at all.

### The Lifetime Optimum under the Ladder's Fit

We end where the section began, with the lifetime optimum, now under
constants of our own. The target is the loss that the ladder reached, 3.015
nats. The demands are none, $10^{11}$ and $10^{12}$ tokens, which are large
for a model that read $3 \times 10^9$ tokens in training. Each bootstrap
fit is solved as well, where it can be. A resampled fit whose floor lies
above the target, or whose wall is astronomically far away, has no usable
optimum, and the cell counts the others.

```{.python .input #budgets-ladder-optimum}
%%tab pytorch
d2l.show_ladder_label(fin)
target = L[w]  # the loss the ladder reaches: its largest finished point
MAX_LOG = 50  # usable: N_min and D_min between 1 and e^50

def reaches(loss, E, A, B, alpha, beta):  # D_min: N_min, roles swapped
    return (E < loss and min(alpha, beta) > 0
            and 0 < log_n_min(loss, E, A, B, alpha, beta) < MAX_LOG
            and 0 < log_n_min(loss, E, B, A, beta, alpha) < MAX_LOG)

usable = [p for p in boot if reaches(target, *p)]
print(f'{"D_inf":>6} {"N*":>5} {"95% range":>12} {"D*/N*":>6} '
      f'{"95% range":>12}')
for D_inf in (0, 1e11, 1e12):
    N_o, D_o = solve_optimum(target, D_inf, *params)
    sol = np.array([solve_optimum(target, D_inf, *p) for p in usable])
    n_lo, n_hi = np.percentile(sol[:, 0], [2.5, 97.5]) / 1e6
    r_lo, r_hi = np.percentile(sol[:, 1] / sol[:, 0], [2.5, 97.5])
    n_rng = f'[{n_lo:.0f}, {n_hi:.0f}]M'
    r_rng = f'[{d2l.fmt_sig(r_lo)}, {d2l.fmt_sig(r_hi)}]'
    print(f'{d2l.fmt_power(D_inf):>6} {N_o / 1e6:4.0f}M {n_rng:>12} '
          f'{d2l.fmt_sig(D_o / N_o):>6} {r_rng:>12}')
if len(usable) < len(boot):
    print(f'({len(usable)} of {len(boot)} resamples reach the target loss)')
```

Under the fit the optimal model shrinks from 258 to 151 to 123 million
parameters as the demand grows, and the optimal ratio rises from 23 to 100
to 348 tokens per parameter. The direction is as it must be. We showed
above that the optimal size falls with the demand for any positive
exponents, so it does in each of the 946 usable fits. The ladder adds
nothing to this statement and takes nothing away from it. What we wanted
from the ladder is the level, and here the intervals speak plainly. Without
demand the optimal ratio lies between about 5 and 400. At $10^{12}$ tokens
it lies between about 200 and 11,000. Every row spans a factor of more
than forty.

The first row needs a warning. It says that the cheapest route to a loss of
3.015 is a model of 258 million parameters with 23 tokens each, which is
5.9 billion tokens and $9 \times 10^{18}$ FLOPs. The reference run reached
this loss with 138 million parameters and 3.15 billion tokens, for
$2.6 \times 10^{18}$ FLOPs, less than a third of the alleged optimum. In
the loss the fit is not far off, for its residual is 0.05 nats. But the
target lies 0.125 nats above the fitted floor, and 0.05 nats is 40% of that
distance. Close to its floor, a law of this form turns hundredths of a nat
into factors of compute. No verdict on the size of the reference model
follows from this row, and its interval, from 22 to 412 million parameters,
says the same.

What, then, can a small ladder decide? It can check that the form of the
law describes its runs to a few hundredths of a nat, and it can predict the
loss of a run nearby. It cannot name the constants, and so it cannot name
the optimal ratio. For that the runs must span far more than a factor of
five in size. Hoffmann et al. trained more than 400 models over a range of
more than two hundred in size, and two readings of their runs still differ
by a factor of four.

## Summary

A model is paid for twice, in training and for every token that it
generates. When both bills are counted, the cheapest model that reaches a
given loss is smaller and reads more tokens per parameter than the training
rule prescribes, and the first-order condition
$\alpha\Delta_N = \beta\Delta_D\,(1 + D_{\textrm{inf}}/3D)$ says by how
much. The minimum is shallow, with a wall on the side of small models, and
the two published sets of constants disagree about its tokens per
parameter by a factor of four. Decoding is bound by memory: in seconds of
our GPU a generated token cost about as much as a training token, not a
third of one, which moved the optimum a further sixth to a fifth toward
small models. Repeated text loses value with every epoch and is never worth
more than about sixteen corpora of fresh text. Fitted to our twelve runs,
the law predicted a withheld loss to 0.08 nats and left its exponents
undetermined: a small ladder can check the form of a scaling law, and it
cannot supply the constants.

## Exercises

1. **The break-even demand.** Two finished models reach the same loss, a
   larger one with $(N_c, D_c)$ and a smaller one with $(N_s, D_s)$, where
   $N_s < N_c$ and $N_sD_s > N_cD_c$.
    1. Show that their lifetime costs :eqref:`eq_lm_bud_cost` are equal at
       the demand $D_{\textrm{even}} = 3\,(N_sD_s - N_cD_c)/(N_c - N_s)$.
    1. Evaluate it for the first and the third row of the table of optima
       and compare with the value in the legend of the plot.
    1. Explain without calculation why the break-even demand of the
       training optimum and the optimum for a demand $D_{\textrm{inf}}$
       must be smaller than $D_{\textrm{inf}}$.
   :exlabel:`ex_lm_budgets-break-even`

1. **The demand that justifies a model.** Solve :eqref:`eq_lm_bud_foc` for
   the demand: a model with $(N, D)$ is lifetime-optimal for its own loss
   at $D_{\textrm{inf}} = 3D\,(\alpha\Delta_N/(\beta\Delta_D) - 1)$.
    1. Evaluate this for Llama 3 8B, with 8 billion parameters and 15
       trillion tokens, under both sets of constants in `FITS`. How many
       times its training tokens would the model have to generate?
    1. What does the formula return for a model that is larger than the
       training optimum for its loss, and what does that mean?
    1. The two answers of the first part differ by a factor of almost
       three. Relate this to the band between the two fits.
   :exlabel:`ex_lm_budgets-llama`

1. **Budgets under repeated data.** A corpus holds $U$ unique tokens. A
   run reads it for $E \ge 1$ epochs, so it processes $UE$ tokens at
   $6N$ FLOPs each and learns as from the $D'(E)$ fresh
   tokens of :eqref:`eq_lm_bud_effective`.
    1. Repeat the argument that led to :eqref:`eq_lm_bud_foc` with $E$ in
       place of $D$. Show that the condition becomes
       $\alpha\Delta_N = \beta\Delta_D\,(1 + D_{\textrm{inf}}/(3UE))\,\rho(E)$
       with $\rho(E) = UE\,e^{-(E-1)/R^*}/D'(E)$, and that
       $\rho(1) = 1$ and $\rho$ decreases in $E$.
    1. In which direction does $\rho < 1$ move the optimal size, and why?
    1. Show that the wall moves to
       $N_{\min} = (A/(\ell - L_\infty - B\,(U(1 + R^*))^{-\beta}))^{1/\alpha}$.
       For Hoffmann's constants and $\ell = 2.0$, how many unique tokens
       are needed for the target to be reachable at all?
   :exlabel:`ex_lm_budgets-repeated`

1. **One point fewer.** Refit the ladder twelve times, each time without
   one of its points, starting each refit with `init=params`.
    1. Which point moves $\alpha$ the most, and which $\beta$? Are they the
       points you expected?
    1. Compare the range of the twelve values of $\alpha$ with its
       bootstrap interval. Why is the leave-one-out range narrower?
    1. $N$ counts all parameters, and the tied embedding holds $Vd$ of
       them, half of the smallest model. Refit with the parameters outside
       the embedding in place of $N$ (the widths and the vocabulary are in
       `d2l.r2_config(size).arch`). How do the floor and $\alpha$ change?
       Which count would you use to extrapolate to a model of several
       billion parameters, and why?
    1. Suppose that you could afford one more run. Use the recovery
       simulation to decide between a fourth budget for the reference
       model and a model of 300 million parameters at one budget: add the
       candidate point to the twelve pairs $(N, D)$, simulate, and compare
       the 90% ranges of $\alpha$.

1. **A premature stop.** Rebind `TOL = dict(maxiter=5000)`, so that
   SciPy's default stopping rules apply, and run the recovery cell again
   without refitting `params`.
    1. How wide are the 90% ranges of the two exponents now? Compare them
       with the ranges in the text.
    1. The simulated ladders are the same as before. Why are the ranges
       narrower, and which of the two results should you believe?
    1. A paper reports a scaling exponent with a narrow bootstrap interval.
       Which details of the fit would you ask for before you believe the
       interval?

1. **The optimum under other prices.** The optimum in GPU-seconds used an
   MFU of 0.55, a serving batch of 32 and $\eta = 0.77$.
    1. Recompute the three ratios of the table for an MFU of 0.3 (rebind
       `train = train._replace(seconds=train.seconds * 0.55 / 0.3)`) and,
       separately, for $\eta = 0.5$. Which of the two matters more, and
       why do they act in opposite directions?
    1. Replace the batch of 32 by 1 and by 128 in `decode_seconds`. Explain
       the direction of the change with the two terms of $t_{\textrm{mem}}$.
    1. The text states that below about 400 million parameters a batch-1
       step consists mostly of kernels starting. Is this still true of the
       compiled step? Use the second table of the anatomy cell, and say
       what the answer means for the reference model.

1. **Active and total parameters.** In a mixture-of-experts model each
   token passes through a small part of the feed-forward weights, so the
   model has $N_{\textrm{total}}$ parameters, of which
   $N_{\textrm{active}}$ take part in the computation for one token.
    1. Which of the two counts enters the training bill, which the
       inference bill in FLOPs, and which the term $Nw$ of the decode
       roofline :eqref:`eq_lm_bud_roofline` at batch 1 and at batch 128?
    1. Why can the law :eqref:`eq_lm_bud_law`, fitted to dense models, not
       be applied by inserting either count for $N$? Which runs would you
       need in order to fit a law for such models?

1. **A second ladder.** :numref:`subsec_scaling-laws-five-sizes` printed
   the losses of five model sizes at three budgets on WikiText-103, and
   Exercise :exref:`ex_scaling-laws-fit-grid` of that section asked for a
   fit.
    1. Fit the fifteen points with `fit_law` and compute bootstrap
       intervals for $\alpha$ and $\beta$ as in this section.
    1. Give three reasons why these exponents cannot be compared with those
       of the ladder, even where the intervals overlap. Consider what each
       of the two fits measured, and how.

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §21.6]{.kicker}

A model is paid for twice: in training and for every token it generates<br>**lifetime objective · first-order condition · decode roofline · kernel fixed cost · repeated data · fitting a scaling law**
:::
:::

::: {.slide title="Is the Reference Model Where the Rule Puts It?"}
[The question]{.kicker}

The loss of a model with $N$ parameters trained on $D$ tokens follows a
floor plus two power laws. At a fixed training compute of $6ND$ FLOPs the
lowest loss is reached near twenty tokens per parameter.

$$\mathcal{L}(N, D) = L_\infty + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

@!budgets-opening

::: {.d2l-note}
Under two published sets of constants the rule asks for 124M to 132M
parameters at the compute of the reference run. We trained 138M. A released
model of 8B parameters stands at almost 1,900 tokens per parameter.
:::
:::

::: {.slide title="Released Small Models Ignore the Rule"}
[The question]{.kicker}

Budgets from reports and model cards, sorted by tokens per parameter. The
Qwen3 report states one token count for all sizes of the family.

| Model | Parameters $N$ | Training tokens $D$ | $D/N$ |
|---|---|---|---|
| Chinchilla | 70B | 1.4T | 20 |
| reference model | 138M | 3.15B | 23 |
| Llama 3 405B | 405B | 15.6T | 39 |
| OLMo 2 7B | 7B | 4T | 570 |
| Llama 3 8B | 8B | 15T | 1,900 |
| SmolLM2 | 1.7B | 11T | 6,500 |
| Qwen3-0.6B | 0.6B | 36T | 60,000 |
:::

::: {.slide title="A Model Is Paid for Twice"}
[The lifetime objective]{.kicker}

A model that will generate $D_{\textrm{inf}}$ tokens, the **demand**, pays
$6N$ FLOPs per training token and $2N$ per generated token:

$$C_{\textrm{life}}(N, D) = N\,(6D + 2D_{\textrm{inf}})$$

- **New problem:** fix the loss at a target $\ell$ and minimize the cost.
  The candidates lie on the contour $\mathcal{L}(N, D) = \ell$.
- **Two losses with a fixed sum:** $\Delta_N = A/N^\alpha$ for finite size
  and $\Delta_D = B/D^\beta$ for finite data, with
  $\Delta_N + \Delta_D = \ell - L_\infty$.
- **Trade along the contour:** a smaller model concedes more loss to its
  size and must recover it with more tokens.

::: {.d2l-note .rule}
Both bills are proportional to $N$. Tokens enter the training bill alone.
:::
:::

::: {.slide title="The First-Order Condition in Percentages"}
[The lifetime objective]{.kicker}

- **Gain of 1% more parameters:** the loss falls by $0.01\,\alpha\Delta_N$,
  and the lifetime cost rises by 1%.
- **Gain of 1% more tokens:** the loss falls by $0.01\,\beta\Delta_D$, and
  the cost rises by only $s$ percent, where
  $s = 6D/(6D + 2D_{\textrm{inf}})$ is the share of training in the cost.
- **Optimum:** the last percent of cost lowers the loss equally on both
  sides, $\alpha\Delta_N = \beta\Delta_D/s$:

$$\alpha\,\Delta_N = \beta\,\Delta_D\left(1 + \frac{D_{\textrm{inf}}}{3D}\right)$$

::: {.d2l-note .rule}
The bracket is lifetime cost over training cost. Without demand it is 1 and
the condition is the balance of the training optimum. With demand the
optimal model is smaller and reads more tokens.
:::
:::

::: {.slide title="One Root, to the Right of a Wall"}
[The lifetime objective]{.kicker}

- **Uniqueness:** as $N$ grows along the contour the left side falls and
  the right side rises, so they cross once.
- **The wall:** $N_{\min} = (A/(\ell - L_\infty))^{1/\alpha}$ reaches the
  target only with infinitely many tokens. More demand moves the root
  toward the wall and never past it.
- **By hand** (Hoffmann et al.: $L_\infty = 1.69$, $A = 406.4$,
  $B = 410.7$, $\alpha = 0.34$, $\beta = 0.28$; target $\ell = 2.0$, no
  demand): 0.31 nats split as $\Delta_N = 0.14$ and $\Delta_D = 0.17$.

$$N = \Bigl(\tfrac{406.4}{0.14}\Bigr)^{1/0.34} \approx 15.3\textrm{B}, \qquad D = \Bigl(\tfrac{410.7}{0.17}\Bigr)^{1/0.28} \approx 1.2\textrm{T}$$

::: {.d2l-note}
The wall stands at $(406.4/0.31)^{1/0.34} \approx 1.5$B parameters. With
demand, $D$ appears on both sides and the root is found numerically.
:::
:::

::: {.slide title="Demand Shrinks the Optimal Model"}
[The lifetime objective]{.kicker}

Target loss 2.0 nats; demands of none, $10^{12}$ and $10^{13}$ generated
tokens; two published sets of constants.

@!budgets-optimum-checks

::: {.d2l-note}
At $10^{13}$ tokens the training-optimal 15.3B model would cost
$4.2 \times 10^{23}$ FLOPs over its life, the optimum $2.8 \times 10^{23}$.
The constants belong to another corpus and tokenizer: the table shows the
structure, never a property of real models.
:::
:::

::: {.slide title="A Shallow Minimum with a Wall on One Side"}
[The lifetime objective]{.kicker}

::: {.cols .vc}
::: {.col}
- **Lopsided:** at $10^{13}$ tokens, twice the optimal size costs about a
  third more, half the optimal size nearly twice as much.
- **Small demand is invisible:** $10^{11}$ tokens hardly move the curve.
  Demand counts once the model generates a few times what it read.
- **Break-even** (dotted, crosses): the 6.5B design recovers its longer
  training against the 15.3B design from about $2.3 \times 10^{12}$
  generated tokens on.
:::

::: {.col .fig .big}
@!budgets-lifetime-cost
:::
:::
:::

::: {.slide title="Two Fits, a Factor of Four Apart"}
[The lifetime objective]{.kicker}

::: {.cols .vc}
::: {.col}
- The two published fits are readings of the same runs and differ by a
  factor of about four in the optimal ratio at every demand.
- Up to about $7 \times 10^{11}$ generated tokens, a tenfold error in the
  demand moves the optimal ratio by less than the choice of fit does.
- No single optimal ratio can be named. A comparison of two designs that
  flips between the fits is undecided.
:::

::: {.col .fig .big}
@!budgets-ratio-band[out=2]
:::
:::
:::

::: {.slide title="A Decode Step Is Bound by Memory"}
[Measured inference cost]{.kicker}

A step for $b$ sequences with $T$ cached tokens reads $N$ weights of $w$
bytes once and $k$ cache bytes per token, and performs $2N$ FLOPs per
sequence.

$$r_{\textrm{dec}} = \frac{b}{\max(t_{\textrm{mem}},\, t_{\textrm{cmp}})}, \qquad t_{\textrm{mem}} = \frac{Nw + bTk}{\beta_{\textrm{mem}}}, \qquad t_{\textrm{cmp}} = \frac{2Nb}{P}$$

- **Intensity:** in bf16 a step at batch $b$ does $b$ FLOPs per weight
  byte. An RTX 4090 (165 TFLOP/s, 1,008 GB/s) can do 164 per byte.
- **Cache:** 18 blocks, 4 key-value heads of width 64, keys and values at 2
  bytes: $k = 18{,}432$ bytes per cached token.

@!budgets-decode-roofline
:::

::: {.slide title="Measured Rates against the Roofline"}
[Measured inference cost]{.kicker}

One RTX 4090; 1,024 cached tokens, 128 decoded; the step is plain PyTorch
without fusion ("eager"), replayed as a CUDA graph; `r2` is the reference
model. Roofline at the 918 GB/s that a large copy reaches.

@!budgets-decode-rates[out=1]

::: {.d2l-note .warn}
A roofline is a bound, not a prediction. At batch 1 the reference model
reaches a quarter of it and the 4B model four fifths. The 4B model with 128
caches does not fit into 24 GB.
:::
:::

::: {.slide title="Batching Shares the Weights, Not the Cache"}
[Measured inference cost]{.kicker}

::: {.cols .vc}
::: {.col}
- **Shared weights:** eight sequences decode about six times the tokens
  per second of one.
- **Not free:** a step at batch 8 takes 1.2 to 1.5 times a step at batch 1,
  since eight caches are read; the byte count predicts 1.15 to 1.7.
- **Saturation:** at batch 128 the reference model reads 2.7 GB of cache
  and 0.28 GB of weights per step. Parameters are not serving cost.
:::

::: {.col .fig .big}
@!budgets-decode-rates[out=2]
:::
:::
:::

::: {.slide title="Anatomy of a Batch-1 Step: Bytes plus Kernels"}
[Measured inference cost]{.kicker}

::: {.cols .vc}
::: {.col}
$$t_{\textrm{step}} \approx \frac{Nw + Tk}{\beta_{\textrm{mem}}} + n_k\,c$$

- **Bandwidth** $\beta_{\textrm{mem}}$: what a copy of 2 GiB reaches,
  counting bytes read and written.
- **Fixed cost** $c$ per kernel: from a CUDA graph of 1,000 kernels that
  each add two numbers.
- **Kernels** $n_k$ per step grow with depth, about 44 per block, and not
  with width.
:::

::: {.col .fig}
@!budgets-anatomy-of-a-batch-1-step[out=2]
:::
:::
:::

::: {.slide title="Kernel Starts Dominate Small Models at Batch 1" layout="tall-output"}
[Measured inference cost]{.kicker}

Times in ms; `kernels` counts the GPU operations of one step; dedicated is
a serving engine, one example of its kind.

@!budgets-anatomy-of-a-batch-1-step[out=1]

::: {.d2l-note}
The fixed cost is half of the reference model's step and an eighth of the
4B model's. Below about 400M parameters a batch-1 step is mostly kernels
starting. Compiling fuses kernels to a third; at 4B the compiled step is
within about 5% of its bytes.
:::
:::

::: {.slide title="The Optimum in GPU-Seconds"}
[Measured inference cost]{.kicker}

Both bills in seconds of one RTX 4090: training at the reference run's
utilization, scaled in proportion to $N$; decoding at batch 32, as a busy
server would, from the roofline times the fraction $\eta$ that the 4B
model reached.

@!budgets-measured-optimum

::: {.d2l-note}
For the 4B model a generated token takes 0.6 ms and a training token at
the reference run's utilization about 0.5 ms: about equal, where the FLOP
count said a third. Only the part that grows with $N$ moves the optimum,
about 0.7 of a training token, so the optimal model is a sixth to a fifth
smaller at $10^{12}$ and $10^{13}$ tokens. The size of the shift belongs to
this card and batch.
:::
:::

::: {.slide title="Repeated Text Loses Value with Every Epoch"}
[Repeated data]{.kicker}

::: {.cols .vc}
::: {.col}
$U$ unique tokens read for $E$ epochs, $R = E - 1$, are worth

$$D' = U + UR^*\bigl(1 - e^{-R/R^*}\bigr)$$

fresh tokens, with a fitted $R^* \approx 15.4$.

- **Marginal epoch:** $e^{-(E-1)/R^*}$ of a fresh one, which is 0.82 at
  the 4th epoch, 0.38 at the 16th and 0.08 at the 40th.
- **Limit:** $16.4\,U$, however many passes.
- **Budget:** the contour counts $D'$, the training bill counts $UE$.
:::

::: {.col .fig}
@!budgets-repeated-data[out=2]
:::
:::
:::

::: {.slide title="Fitting the Law to Twelve Runs"}
[Fitting the ladder]{.kicker}

Four sizes from 25M to 138M parameters, each finished at about 5, 10 and 20
tokens per parameter: twelve points, five constants, seven degrees of
freedom.

- **Procedure of Hoffmann et al.:** fit $\log\mathcal{L}$ with a Huber
  loss; evaluate a grid of 4,500 starts and refine the eight best with
  L-BFGS.
- **Pitfall:** the objective is about $10^{-4}$, and SciPy's default
  stopping thresholds do not shrink with it. Refits that stop near their
  common start make every interval too narrow.

@!budgets-fitting-the-chinchilla-form-2

::: {.d2l-note .warn}
A floor of 2.89 nats, 0.125 below our best model, is hard to believe: the
last step in size alone gained 0.15 nats. The residual is several times
the seed spread of 0.012 nats.
:::
:::

::: {.slide title="Twelve Points Cannot Pin the Exponents"}
[Fitting the ladder]{.kicker}

200 simulated ladders from the fitted law with noise of the residual, then
1,000 bootstrap resamples of the measured budgets within each size.

@!budgets-recovery

@!budgets-intervals

::: {.d2l-note .warn}
Sizes span a factor of 5.5: a floor plus a power law is nearly a line in
$\log N$, with three constants for two degrees of freedom. An interval that
contains almost everything confirms nothing.
:::
:::

::: {.slide title="A Fair Predictor, a Poor Witness"}
[Fitting the ladder]{.kicker}

::: {.cols .vc}
::: {.col}
- **Withheld:** the reference model at its full budget; the other eleven
  points are fitted with a full search.
- **Result:** predicted 3.10 nats, measured 3.015, an error of 0.08. The
  interval of 2.96 to 3.25 comes from refits that started at the
  twelve-point fit.
- **Reading:** many combinations of floor, constant and exponent describe
  the same surface near the data. They agree about losses and disagree
  about constants.
:::

::: {.col .fig .big}
@!budgets-withheld[out=2]
:::
:::
:::

::: {.slide title="Unfinished Runs Do Not Enter a Fit"}
[Pitfall]{.kicker}

Each short budget was finished by a decay of the learning rate that
branches from the stable phase. The eight branch states are **plateau
points**: more data for the fit, at no cost.

@!budgets-plateau

::: {.d2l-note .warn}
A model whose learning rate has not decayed is not finished: in the
reference run the decay alone was worth about 0.11 nats, nine times the
seed spread. The exponents move, but only within intervals that were
already too wide to show a bias. The 0.11 nats are the case against
plateau points.
:::
:::

::: {.slide title="The Ladder's Lifetime Optimum"}
[Fitting the ladder]{.kicker}

Target: the loss that the ladder reached, 3.015 nats. Ranges from the
bootstrap fits that reach it.

@!budgets-ladder-optimum

::: {.d2l-note .warn}
The direction holds for any positive exponents, so the ladder adds nothing
to it. The level spans a factor of more than forty in every row. Near its
floor the law turns hundredths of a nat into factors of compute: no verdict
on the reference model's size follows.
:::
:::

::: {.slide title="Concept Check"}
[Check]{.kicker}

1. Under Hoffmann's constants a loss of 2.0 leaves 0.31 nats above the
   floor. Without demand, how are they divided, and why?
2. Reading 277 MB of weights at 918 GB/s takes 0.30 ms. Why does the
   reference model's batch-1 step take 1.34 ms?
3. After 40 epochs over a corpus, how many further epochs teach as much
   as one epoch of fresh text?

::: {.d2l-note .fragment .fade-up}
1. $\alpha\Delta_N = \beta\Delta_D$ gives $\Delta_N = 0.31 \cdot 0.28/0.62 = 0.14$
   and $\Delta_D = 0.17$: the larger exponent takes the smaller share.
2. 770 kernels at 0.85 µs add 0.66 ms, and the step takes about half a
   microsecond more per kernel than this count explains.
3. About 26. The 40th epoch is worth $e^{-39/15.4} = 0.08$ and the value
   keeps falling: all later epochs together are worth 1.2.
:::
:::

::: {.slide title="Summary: What Enters a Training Budget"}
[Summary]{.kicker}

| Quantity | Form | What we found |
|---|---|---|
| lifetime cost | $N(6D + 2D_{\textrm{inf}})$ at a target loss | smaller model, more tokens per parameter |
| optimum | $\alpha\Delta_N = \beta\Delta_D(1 + D_{\textrm{inf}}/3D)$ | shallow minimum, wall at $N_{\min}$ |
| published constants | two fits of the same runs | optimal ratio differs fourfold |
| decode step, batch 1 | bytes over bandwidth plus $n_k c$ | a quarter to four fifths of the roofline |
| GPU-seconds, batch 32 | measured MFU and decode rate | optimum a sixth to a fifth smaller |
| repeated data | $D' \le 16.4\,U$ | 40th epoch worth 0.08 |
| twelve-point fit | five constants | loss predicted, exponents not pinned |
:::
