# The Reference Pretraining Run
:label:`sec_lm_reference_model`

With the data path of :numref:`sec_lm_data_path` in place we can start the
job that it was built for. The job will occupy four GPUs for an evening, and
nobody will watch it. Tomorrow morning there will be a file with one row of
numbers per step, and somebody, often not the person who launched the run,
has to decide from it whether the run went well. What should the log
contain? What should each of its columns read while the run is healthy? And
what does the log show when the run is not?

The idea of this section is that the first two questions can be answered
before the run starts. The number of parameters, the arithmetic per token,
the loss at the first step, the size of an AdamW update, the largest score
that an attention head can produce: each has a value that we can work out on
paper, and each can then be checked against the run. A column that departs
from its prediction is the part of a log worth reading, and a departure has a
mechanism. The recipe itself is not new: its ingredients come from the
chapters on optimization and on transformers, and we restate each in a
clause where it is used. What is new is the run as an object of study.

The run trains the *reference model* of this chapter, a decoder with 138
million parameters. We first build the model and count what it costs. Then
we train it and read its log, its checkpoints, and a set of smaller runs
that the end of the chapter will need. Finally we raise the learning rate
until training fails, because the reference run, as we are about to see,
gives us no failure to study.

```{.python .input #reference-model-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #reference-model-the-reference-pretraining-run-1}
%%tab pytorch
import collections
import dataclasses
import pandas as pd
import tempfile
import time
import warnings
from torch.utils.flop_counter import FlopCounterMode
```

Before we explain anything, let us ask the finished log for the worst moment
of the run: the step whose gradient norm is largest in relation to the
median of the hundred steps before it. Should that event be mild, less than
three times the median, the cell turns to a second run that we meet near
the end of the section: the same model, trained for 500 steps at ten times
the learning rate. For that run it reports the step at which the loss lies
furthest above that of the reference run.

```{.python .input #reference-model-opening}
%%tab pytorch
MILD, DELTA = 3, 0.3  # a mild event; a loss failure: DELTA above baseline
log = d2l.reference_run_log()
event = d2l.gradient_event(log, mild=MILD, delta=DELTA)
print(f'largest gradient event: step {event.step} (hour {event.hour:.1f}), '
      f'norm {event.ratio:.1f}× its running median'
      + (' (mild)' if event.mild else ''))
print(f'{event.source}, step {event.at}: largest attention logit '
      f'{event.max_logit:.0f} (layer {event.layer})')
change = (f'loss non-finite at step {event.nonfinite}' if event.nonfinite
          else f'loss change over the next 200 steps: {event.dloss:+.3f}')
print(f'{event.source}: {change}')
```

The worst event in 6,000 steps is a gradient norm 2.9 times its recent
median, within the first ten minutes, while the learning rate was still
warming up. Nothing else happened. A healthy run is boring, and its log
should be too.

So the cell went to the run at ten times the learning rate. There the
largest attention logit, the largest score that enters an attention softmax
anywhere in the model, reads 131, about three times the largest value that
the reference run ever logs. Now look at the third line: the mean loss of
the next 200 steps lies 1.8 nats *below* that of the steps before. A reader
of the loss curve sees a run that trains well, and so far it does. Only the
logit column shows a regime that the reference run never enters. Whether it
is harmless we ask in the last part of the section. To ask at all, we need
a log with more columns than the loss, and we need to know what each should
read.

## The Reference Model and Its Cost

The first three predictions concern the model alone, before any data has
passed through it: its size, its arithmetic and its first loss.

### The Configuration

The reference model is a decoder of the kind that
:numref:`sec_lm_d2l_checkpoint` ported from a released checkpoint: pre-norm
blocks with RMSNorm, rotary positions, SwiGLU feed-forward layers, and
grouped-query attention, in which several query heads share one key head and
one value head. It has $L = 18$ blocks of width $d = 768$. Each block has
$H = 12$ query heads of width $d_h = 64$, which share $H_{kv} = 4$ key-value
heads, and a feed-forward layer of width $f = 2{,}048$. The vocabulary is
that of the reference tokenizer of :numref:`subsec_lm_tok_reference`,
$V = 32{,}768$ tokens, and the input embedding and the output layer share one
matrix. A training window holds $T = 4{,}096$ tokens, which we abbreviate as
4K. The size is a compromise: large enough that a window of 4K tokens and
shared key-value heads make sense, and small enough that four GPUs with
24 GB each can train it in one evening.

A run is more than an architecture, and so its description has two parts in
the code. `Arch` holds the numbers above. `PretrainConfig` adds everything
else that determines a run: the batch, the schedule of the learning rate,
the settings of AdamW, and what the run logs and saves. Most of its fields
are options of the log and of the checkpoints. They can be skimmed now and
looked up when a later cell uses one.

```{.python .input #reference-model-config}
%%tab pytorch
#@save
Arch = collections.namedtuple('Arch',
                              'L d H H_kv d_h f vocab T rope_base qk_norm tie')

@dataclasses.dataclass  #@save
class PretrainConfig:
    """One pretraining run: the architecture, the batch (in sequences of
    arch.T tokens), the WSD schedule, AdamW, and what the run saves."""
    preset: str
    arch: Arch
    steps: int
    global_batch: int
    micro_batch: int
    peak_lr: float
    warmup: int
    decay: int
    final_lr: float = 0.0
    betas: tuple = (0.9, 0.95)
    eps: float = 1e-8
    wd: float = 0.1
    clip: float = 1.0           # None: log the gradient norm, never clip
    clip_from: int = None       # clip after this many updates (None: all)
    z_loss: float = 1e-4
    dtype: str = 'bf16'
    compile: bool = True
    ddp: bool = False
    probe_every: int = 50       # update RMS per module
    stats_every: int = 50       # attention logit and entropy, log Z
    val_every: int = 250
    val_tokens: int = 2 ** 21
    ckpt_steps: tuple = ()      # bf16 weights after these steps
    state_steps: tuple = ()     # full training state after these steps
    state_every: int = 0        # and every state_every steps (last two kept)
    branches: tuple = ()        # (from_step, decay_steps) after the main run
    data: str = '100m'
    data_seed: int = 0
    seed: int = 0
    out_dir: str = None

    def accum(self, world):
        """Micro-batches per step on each of world GPUs."""
        if self.global_batch % (self.micro_batch * world):
            raise ValueError(f'{self.global_batch} sequences do not split '
                             f'into {world} x {self.micro_batch}')
        return self.global_batch // (self.micro_batch * world)
```

The models and runs of this chapter are *presets*, rows in two tables, one
of shapes and one of schedules. The function `r2_config` builds the
configuration of a preset, and keyword arguments replace single fields,
which is how later cells change a learning rate or a seed.

```{.python .input #reference-model-preset-tables}
%%tab pytorch
#@save
R2_ARCHS = {  # L, d, H, H_kv, f, qk_norm, T (head width 64, V = 32,768)
    'r2': (18, 768, 12, 4, 2048, False, 4096),
    'r2_short': (18, 768, 12, 4, 2048, False, 4096),
    't1': (8, 384, 6, 2, 1024, False, 1024),
    'fp8': (8, 768, 12, 4, 2048, True, 1024),
    'ladder-25m': (8, 384, 6, 2, 1024, False, 4096),
    'ladder-54m': (10, 576, 9, 3, 1536, False, 4096),
    'ladder-88m': (10, 768, 12, 4, 2048, False, 4096)}

#@save
R2_SCHEDULES = {  # sequences per step, steps, warmup, decay, peak LR, data
    'r2': (128, 6000, 300, 900, 6e-4, '4b'),
    'r2_short': (128, 2000, 100, 300, 6e-4, '4b'),
    't1': (64, 1526, 76, 229, 1e-3, '100m'),
    'fp8': (16, 1221, 60, 183, 1e-3, '100m'),
    'ladder-25m': (64, 1920, 48, 288, 1e-3, '4b'),
    'ladder-54m': (64, 4141, 104, 621, 8e-4, '4b'),
    'ladder-88m': (64, 6721, 168, 1008, 7e-4, '4b')}

#@save
def r2_config(preset='r2', **overrides):
    """The PretrainConfig of a preset; keyword arguments replace fields."""
    L, d, H, H_kv, f, qk_norm, T = R2_ARCHS[preset]
    arch = Arch(L, d, H, H_kv, d // H, f, 32768, T, 1e4, qk_norm, True)
    B, steps, warmup, decay, lr, data = R2_SCHEDULES[preset]
    # the largest micro-batch that fits a 24 GB card (r2 at 8 does not)
    micro = 16 if T < 4096 else 4 if preset.startswith('r2') else 8
    cfg = PretrainConfig(preset, arch, steps, B, micro_batch=micro,
                         peak_lr=lr, warmup=warmup, decay=decay, data=data,
                         **d2l._preset_saves(preset))
    return dataclasses.replace(cfg, **overrides)
```

```{.python .input #reference-model-presets}
%%tab pytorch
print(f'{"preset":>10} {"L":>3} {"d":>4} {"heads":>5} {"f":>5} {"T":>5} '
      f'{"batch tokens":>12} {"steps":>5} {"tokens":>13}')
for preset in R2_ARCHS:
    c = r2_config(preset)
    a, B = c.arch, c.global_batch * c.arch.T
    print(f'{preset:>10} {a.L:>3} {a.d:>4} {f"{a.H}/{a.H_kv}":>5} {a.f:>5} '
          f'{a.T:>5} {B:>12,} {c.steps:>5} {B * c.steps:>13,}')
```

Three kinds of rows matter in this section. The first row, `r2`, is the
reference run: 6,000 steps of 128 windows each, about 3.15 billion (3.15B)
tokens in all. Wherever a table below prints `r2`, it means the reference
model. The row `t1` is the *small preset*: a model of 8 blocks and width 384
on windows of 1,024 tokens, trained on 100 million tokens. It trains in
minutes on one GPU, so we can afford to train it many times, with several
seeds and at learning rates that ruin it. The three `ladder` rows are smaller
models on the reference window; they wait until we have read the reference
run. The rows `r2_short` and `fp8` are not used in this section.

### Parameters

How many parameters is that? Counting them term by term is the first
prediction of the section, and the easiest to check. In each block, the
query projection and the output projection of attention are matrices of
size $d \times Hd_h$, and the key and value projections are
$d \times H_{kv}d_h$. SwiGLU has three matrices of size $d \times f$, and
each of the two RMSNorms of a block has a gain vector with $d$ entries. No
layer has a bias. The tied embedding is counted once, and the final RMSNorm
adds another $d$:

$$
N = L\left(2dHd_h + 2dH_{kv}d_h + 3df + 2d\right) + Vd + d.
$$
:eqlabel:`eq_lm_ref_params`

With the numbers of the reference model each block holds 6,292,992
parameters and the embedding 25,165,824. The cell evaluates the formula,
builds the model on PyTorch's `meta` device, which keeps shapes and
allocates no memory, and counts. The code calls the count `P`. We write $N$
and keep $P$ for the peak throughput of a GPU, as
:numref:`sec_perf_model` does.

```{.python .input #reference-model-param-count}
%%tab pytorch
cfg = r2_config('r2')
L, d, H, H_kv, d_h, f, V = (cfg.arch.L, cfg.arch.d, cfg.arch.H,
                            cfg.arch.H_kv, cfg.arch.d_h, cfg.arch.f,
                            cfg.arch.vocab)
P_formula = L * (2 * d * H * d_h + 2 * d * H_kv * d_h + 3 * d * f + 2 * d
                 + 2 * d_h * cfg.arch.qk_norm) + V * d + d
with torch.device('meta'):  # shapes only, no memory
    P = sum(p.numel() for p in d2l.PackedGPT.from_arch(cfg.arch).parameters())
assert P == P_formula
D = cfg.steps * cfg.global_batch * cfg.arch.T
print(f'parameters: {P_formula:,} (formula) = {P:,} (counted)')
print(f'embedding share: {V * d / P:.1%}')
print(f'tokens per parameter: {D / P:.1f}')
```

The formula and the count agree to the last parameter. The embedding holds
18.2% of them; with the 50,257 tokens of GPT-2's vocabulary it would hold a
quarter, which is one reason why a small model is better served by a small
vocabulary. The run reads 22.7 tokens for every parameter.

### FLOPs per Token and MFU

The second prediction is the arithmetic. :numref:`sec_scaling-laws` counted
$6N$ floating-point operations (FLOPs) per token of training: a matrix with
$n$ weights costs $2n$ operations per token in the forward pass and $4n$ in
the backward pass. Two refinements make the count exact enough to compare
with a machine. Only matrices that multiply cost anything, so we replace $N$
by $N_{\textrm{mm}}$, the parameters of the block matrices and of the output
layer, which leaves out the gains. And attention computes scores. For each
token and block, $H$ heads form $T$ inner products of width $d_h$ with the
keys and then a weighted sum of $T$ values. That is $4Hd_hT$ operations in
the forward pass and three times as many in training, so the training FLOPs
per token are

$$
F = 6N_{\textrm{mm}} + 12LHd_hT.
$$
:eqlabel:`eq_lm_ref_flops`

The embedding matrix shows that parameters and FLOPs are different things.
It enters $N$ once and $N_{\textrm{mm}}$ once, but for different reasons. As
the input embedding it is a table lookup and costs no arithmetic. As the
output layer it is a matrix product with all $V$ rows, the single largest
product of the model.

The second term follows a convention, that of
:citet:`chowdhery2022palm`: it charges for the full $T \times T$ matrix of
scores, although a causal model needs only the half below the diagonal. An
implementation that skips the masked half does less work, and
`causal_half=True` counts it that way. The choice is not a detail. It
changes $F$ by more than a fifth for the reference model and by a tenth for
the small preset, and every utilization figure changes with it. We state our
convention once, the full matrix, and use the function below everywhere.

Dividing the FLOPs that a run performs per second by the most that the
hardware could perform gives the *model FLOPs utilization* (MFU):

$$
\textrm{MFU} = \frac{(\textrm{tokens per second}) \cdot F}{(\textrm{number of GPUs}) \cdot P}.
$$

Here $P$ is the peak arithmetic throughput of one GPU in the number format
of the run, the compute roof of :numref:`sec_perf_model`. For an RTX 4090
that multiplies in bf16 it is 165 TFLOP/s. An MFU of one half says that half
of the arithmetic that the GPUs could have done went into the products that
$F$ counts.

```{.python .input #reference-model-flops}
%%tab pytorch
#@save
def flops_per_token(arch, T=None, causal_half=False):
    """Training FLOPs per token, 6 N_mm + 12 L H d_h T, of an Arch or a
    Transformers config (divide by 3 for a forward pass). N_mm counts the
    matrix parameters (the head once more when untied); T=None leaves out
    the attention scores; causal_half halves them."""
    L, d, H, H_kv, d_h, f, V, tie = d2l._arch_fields(arch)
    N_mm = L * (2 * d * H * d_h + 2 * d * H_kv * d_h + 3 * d * f) + V * d
    N_mm += 0 if tie else V * d
    attn = 0 if T is None else 12 * L * H * d_h * T // (2 if causal_half
                                                        else 1)
    return 6 * N_mm + attn

#@save
def mfu(tokens_per_s, arch, peak_flops, n_gpus=1, *, T=None,
        causal_half=False):
    """Model FLOPs utilization: achieved training FLOP/s over the peak of
    n_gpus; T defaults to the arch's sequence length, if it has one."""
    T = T if T is not None else getattr(arch, 'T', getattr(arch, 'seq_len',
                                                           None))
    F_tok = flops_per_token(arch, T=T, causal_half=causal_half)
    return tokens_per_s * F_tok / (peak_flops * n_gpus)
```

Is the formula right? PyTorch can count the FLOPs of the operations it
executes. We run one forward and one backward pass under its counter, again
on the `meta` device, where nothing is computed.

```{.python .input #reference-model-flops-check}
%%tab pytorch
T = cfg.arch.T
with torch.device('meta'):  # shapes only: no memory, no arithmetic
    model = d2l.PackedGPT.from_arch(cfg.arch)
    X = torch.randint(V, (1, T))
with FlopCounterMode(display=False) as counter:
    logits = model(X)
    F.cross_entropy(logits.flatten(0, 1).float(), X.flatten()).backward()
F_formula = flops_per_token(cfg.arch, T=T)
F_counted = counter.get_total_flops() / T
print(f'formula: {F_formula:,} FLOPs per token')
print(f'counted: {F_counted:,.0f}')
print(f'ratio: {F_counted / F_formula:.3f}')
```

The two numbers are identical, 1.51 GFLOP per token, and this is less
impressive than it looks. PyTorch's counter has formulas only for matrix
products, attention included, and it charges attention for the full square,
which is our convention. The agreement therefore says that no term of the
formula is wrong or missing among the products. It does not say that a step
costs nothing else: normalizations, the softmax and every elementwise
operation are counted by neither side. We will meet their cost shortly, as
part of the distance between the MFU we measure and 1. Note also how the two
terms compare. At a window of 4K tokens the attention scores are 45% of the
arithmetic, so the second term is no small correction to $6N$ here.

### The Loss at Initialization

The third prediction is the first number that the log will print. At
initialization the entries of the embedding matrix are independent draws
from a normal distribution with standard deviation $\sigma = 0.02$. The
final RMSNorm hands the output layer a vector $\mathbf{h}$ of unit RMS,
that is, of squared length $d$. The output logit of token $w$ is the inner
product of $\mathbf{h}$ with row $w$ of the embedding matrix, which is also
the output layer, so the logits are independent normal variables with
variance $d\sigma^2$. The loss is the logarithm of the sum of their
exponentials minus the logit of the target. The logit of the target is zero
on average, and a sum of $V$ exponentials of normal variables is close to
$V$ times their mean, $e^{d\sigma^2/2}$. Hence

$$
\ell_0 \approx \ln V + \frac{d\sigma^2}{2} = 10.40 + 0.15 = 10.55.
$$

The first term is the loss of a uniform guess over the vocabulary. The
second says that the model starts slightly worse than uniform, because
random logits prefer some wrong tokens.

```{.python .input #reference-model-init-loss}
%%tab pytorch
sigma = 0.02  # the initialization's standard deviation
predicted = math.log(V) + d * sigma ** 2 / 2
torch.manual_seed(0)
model = d2l.PackedGPT.from_arch(cfg.arch)
measured = d2l.val_loss(model, cfg, tokens=4 * T)  # four sequences
assert abs(measured - predicted) < 0.1
print(f'predicted: {predicted:.2f}')
print(f'measured: {measured:.2f}')
```

The loss measured on four windows is 10.53. This is the cheapest test in the
section. A new model whose first loss is more than a tenth of a nat away
from its prediction has a fault in its initialization or in its loss, and
one forward pass finds it.

## The Training Loop and Its Log

The remaining predictions concern the run, and to check them we need the
loop that trains the model and writes the log. What the loop records is the
answer to the first of our three questions, so we build it before we read
what it wrote.

### The Schedule and the Parameter Groups

The learning rate follows the warmup-stable-decay schedule of
:numref:`sec_scheduler`. It rises linearly over the first 300 steps, stays
at its peak of $6 \times 10^{-4}$, and falls linearly to zero over the last
900. We call the three parts *warmup*, the *stable phase* and the *decay*.
Nothing in the stable phase depends on how long the run will be, a property
that we use later to finish one run at several lengths. AdamW applies weight
decay to the matrices only; the embedding and the gains are exempt
(:numref:`subsec_adamw-what-not-to-decay`).

We use AdamW throughout and do not race it against other optimizers. Others
have done so with more care than a section could. Against a carefully tuned
AdamW, optimizers that precondition whole matrices, such as Muon
(:numref:`sec_muon`), reach the same loss about 1.4 times faster for models
of 0.1 billion parameters, and the advantage shrinks to about 1.1 times at
1.2 billion :cite:`Wen.Hall.Ma.ea.2025`. A factor of this size is welcome,
and it changes nothing in what a log should read. An exercise tries Muon on
the small preset.

```{.python .input #reference-model-wsd}
%%tab pytorch
#@save
def wsd_lr(step, total, warmup, decay, peak, final=0.0):
    """Warmup-stable-decay: linear warmup, constant peak, linear decay to
    final over the last decay steps."""
    if step < warmup:
        return peak * (step + 1) / warmup
    if step < total - decay:
        return peak
    return final + (peak - final) * (total - step) / decay

#@save
def param_groups(model, wd):
    """AdamW groups: weight decay on the matrices, none on embeddings,
    position tables and gains."""
    decay, rest = [], []
    for name, p in model.named_parameters():
        no_decay = p.ndim < 2 or name.split('.')[0] in ('token_emb', 'pos_emb')
        (rest if no_decay else decay).append((name, p))
    return [dict(params=[p for _, p in g], names=[n for n, _ in g],
                 weight_decay=w) for g, w in ((decay, wd), (rest, 0.0))]
```

```{.python .input #reference-model-groups-check}
%%tab pytorch
groups = param_groups(model, cfg.wd)
n_t, n_p = ([len(g['params']) for g in groups],
            [sum(p.numel() for p in g['params']) for g in groups])
print(f'decayed tensors: {n_t[0]} ({n_p[0]:,} parameters); not decayed: '
      f'{n_t[1]} ({n_p[1]:,})')
steps = (0, cfg.warmup - 1, cfg.steps - cfg.decay,
         cfg.steps - cfg.decay // 2, cfg.steps - 1)
lrs = [wsd_lr(t, cfg.steps, cfg.warmup, cfg.decay, cfg.peak_lr)
       for t in steps]
print(f'lr at steps {", ".join(map(str, steps))}: '
      + ', '.join(f'{lr:.2e}' for lr in lrs))
```

The 126 matrices of the blocks, with 113 million parameters, are decayed.
The 38 other tensors, the embedding and 37 gain vectors, are not. The
learning rate reads as planned at the first step, at the end of warmup, at
the start and the middle of the decay, and at the last step.

### One Step

A step of the reference run does not fit on one GPU at once. Its 128 windows
are spread over four GPUs, and each GPU processes its 32 windows as eight
*micro-batches* of four, accumulating the gradients.
:numref:`sec_lm_data_path` showed what the accumulated loss must be divided
by: the number of valid targets of the whole step, over all micro-batches
and all GPUs. The gradient is then the token-weighted mean and equals that
of one large batch. The function below receives this count as `n_valid`.

Beyond the accumulation, three things in the step are worth a remark. The
loss includes the z-loss of :citet:`chowdhery2022palm`, a penalty of
$10^{-4}(\ln Z)^2$ on the logarithm of the normalizer
$Z = \sum_w e^{o_w}$ of the output softmax over the logits $o_w$. The
penalty keeps the output logits from drifting as a whole
(:numref:`subsec_practice-spikes`), and the step returns the mean of
$\ln Z$ so that the drift can be watched. The gradient norm is recorded
*before* clipping: clipping at 1.0 rescales every gradient whose norm
exceeds 1, and the clipped norm would hide the growth that a reader of the
log is looking for. And `clip_from` can switch clipping on in the middle of
a run, which an experiment at the end of the section needs.

```{.python .input #reference-model-step}
%%tab pytorch
#@save
def pretrain_step(model, optimizer, micro_batches, cfg, n_valid, step=None):
    """One step on this rank's micro-batches; n_valid is the step's global
    count of valid targets, so the gradient is the token-weighted mean over
    every rank and micro-batch. step counts the updates before this one,
    as state_steps does, so clipping at cfg.clip starts at log step
    cfg.clip_from + 1. Returns loss, pre-clip norm, clipped and the mean
    log-partition log_z of the output softmax."""
    world, nll, lse = d2l._rank_world()[1], 0.0, 0.0
    for k, mb in enumerate(micro_batches):
        ctx = d2l.PackCtx(mb['doc_ids'], mb['pos_ids'])
        with d2l._no_sync(model, k < len(micro_batches) - 1):  # sync last
            with torch.autocast(mb['input_ids'].device.type, torch.bfloat16,
                                enabled=cfg.dtype == 'bf16'):
                H, W = model(mb['input_ids'], ctx, return_hidden=True)
                loss, _, part, part_lse = d2l.chunked_lm_loss_and_nll(
                    H, W, mb['labels'], z_loss=cfg.z_loss, return_lse=True)
            (loss * world / n_valid).backward()  # DDP averages the ranks
        nll, lse = nll + part.detach(), lse + part_lse.detach()
    on = step is None or cfg.clip_from is None or step >= cfg.clip_from
    clip = (cfg.clip if on else None) or math.inf
    params = [p for g in optimizer.param_groups for p in g['params']]
    norm = torch.nn.utils.clip_grad_norm_(params, clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    loss, log_z = d2l._all_reduce_sum(torch.stack([nll, lse])) / n_valid
    return dict(loss=loss, grad_norm=norm, clipped=norm > clip, log_z=log_z)
```

### The Loop

The loop sets the learning rate, takes the batch of the step from the
stream of :numref:`sec_lm_data_path`, calls `pretrain_step` and records a
row. In that stream the batch of a step depends on the files, the seed and
the step and on nothing else, so any step of a run can be played again,
which the last part of the section does many times. Here is what the loop
records, and how often.

- Every step: the loss, the gradient norm before clipping, whether the step
  was clipped, tokens per second and the MFU.
- Every 50 steps: for each kind of module, the RMS of the update that it
  has just received.
- Every 50 steps, and every 10 in the reference run: for each block, the
  largest attention logit and the mean entropy of the attention weights,
  which is low when queries attend to few keys, together with the mean
  $\ln Z$ of the output softmax.
- Every 250 steps: the validation loss on about two million held-out
  tokens.

The attention statistics need a remark. Fast attention kernels return the
output of attention and never its scores, so the loop computes the scores
explicitly, on one training sequence per GPU. The monitor therefore sees a
sample of the batch and can miss the largest logit in it.

The loop also writes two kinds of files. A *checkpoint* holds the weights.
A full *state* holds the weights, the moments of the optimizer, the step and
the position in the data, which is everything needed to continue as if
nothing had happened. From a state, a run can be resumed, replayed, or given
a different ending. The `hooks` are functions called after every step; later
cells use them to record batches and to rescale weights. The handling of
several GPUs and of the files is in the library class `_PretrainRun`.

```{.python .input #reference-model-pretrain}
%%tab pytorch
#@save
def pretrain(model, stream, cfg, val_fn=None, hooks=(), resume=None):
    """Train model on stream under cfg, then each of cfg.branches from its
    saved state; one row per step (a DataFrame). resume: a state file, or
    'auto' for the latest one in cfg.out_dir."""
    run = d2l._PretrainRun(model, stream, cfg, val_fn, resume)
    for seg in run.segments():  # the main run, then each branch
        for step in range(seg.start, seg.total):
            lr = wsd_lr(step, seg.total, cfg.warmup, seg.decay, cfg.peak_lr,
                        cfg.final_lr)
            for group in run.optimizer.param_groups:
                group['lr'] = lr
            t0 = time.perf_counter()
            batch, micro, n_valid = run.batch(step)  # this rank's part
            t1 = time.perf_counter()
            before = run.snapshot(step)  # weights before, at probe steps
            out = pretrain_step(run.model, run.optimizer, micro, cfg, n_valid,
                                step)
            row = dict(step=step + 1, tokens=(step + 1) * run.step_tokens,
                       lr=lr, **out)
            run.record(seg, row, batch, before, t1 - t0, t0)
            for hook in hooks:
                hook(step, run.raw, run.optimizer, batch, row)
            if run.stopped(row):  # a non-finite loss ends the segment
                break
    return run.finish()
```

Two properties of the loop can be checked in seconds on a toy model with
two blocks on the CPU. First, accumulation must not change the step: one
micro-batch of eight windows and four micro-batches of two should give the
same losses.

```{.python .input #reference-model-loop-checks}
%%tab pytorch
train = d2l.reference_shards('100m')
toy = d2l.Arch(L=2, d=32, H=4, H_kv=2, d_h=8, f=64, vocab=V, T=32,
               rope_base=1e4, qk_norm=False, tie=True)

def toy_run(micro, out_dir=None, hooks=(), resume=None):
    c = PretrainConfig('toy', toy, steps=40, global_batch=8, micro_batch=micro,
                       peak_lr=3e-3, warmup=4, decay=8, dtype='fp32',
                       compile=False, probe_every=0, stats_every=0,
                       val_every=0, state_steps=(20,), out_dir=out_dir)
    torch.manual_seed(0)
    model = d2l.PackedGPT.from_arch(toy, backend='sdpa')
    stream = d2l.PackedStream(train, toy.T, c.global_batch)
    return pretrain(model, stream, c, hooks=hooks, resume=resume)

full, micro4 = toy_run(8), toy_run(2)  # one micro-batch of 8, four of 2
assert (full['loss'] - micro4['loss']).abs().max() < 1e-4
print(f'accumulation 1 vs 4: max |Δ loss| = '
      f'{(full["loss"] - micro4["loss"]).abs().max():.1e}')
```

The losses of the two runs differ by $2 \times 10^{-6}$, which is rounding.
Second, a job that is killed must resume onto the same batches. The classic
silent failure here is a resumed run whose schedule starts again at step
zero. Such a run trains, its loss looks plausible, and its learning rate is
wrong until the end. The cell kills a job right after it has written its
state at step 20, starts it again, and compares it with a job that was
never interrupted.

```{.python .input #reference-model-loop-resume}
%%tab pytorch
seen = collections.defaultdict(dict)  # run: {step: its batch}
def keep(run):
    return lambda step, model, opt, batch, row: seen[run].__setitem__(
        row['step'], batch['input_ids'])

class Crash(Exception):
    pass

def crash_after_20(step, model, opt, batch, row):
    if row['step'] == 20:
        raise Crash  # the job dies after writing its step-20 state

full = toy_run(8, hooks=[keep('full')])
with tempfile.TemporaryDirectory() as job:
    try:
        toy_run(8, job, hooks=[crash_after_20])
    except Crash:
        pass
    resumed = toy_run(8, job, hooks=[keep('resumed')], resume='auto')
same = all(torch.equal(seen['full'][t], b) for t, b in seen['resumed'].items())
assert same and len(seen['resumed']) == 20
print(f'resume at step 20: batches {"identical" if same else "differ"}, '
      f'max |Δ loss| = {(full["loss"] - resumed["loss"]).abs().max():.1e}')
```

The resumed job sees the same 20 batches and, on the CPU in fp32, reports
the same losses to the last bit.

### Three Seeds of the Small Preset
:label:`subsec_lm_ref_noise`

Before we read the reference run we need a yardstick. When two runs end
with losses that differ by 0.02 nats, is that a difference? The answer
depends on how much two runs differ that are meant to be the same, and the
only way to find out is to train one configuration several times. We cannot
afford this for the reference model, so we do it for the small preset: three
seeds, each with its own initialization and its own order of the data.

```{.python .input #reference-model-t1-runs}
%%tab pytorch
t1 = d2l.launch_pretrain([r2_config('t1', seed=s) for s in (0, 1, 2)],
                         n_gpus=1)
t1_cfg = r2_config('t1')
print(f'{"seed":>4} {"val loss":>8} {"val bits per byte":>17} '
      f'{"tokens/s":>8} {"MFU":>5}')
finals = []
for seed, g in t1[t1['run'] == 't1'].groupby('seed'):
    stable = g[g['step'].between(t1_cfg.warmup + 1,
                                 t1_cfg.steps - t1_cfg.decay)]
    finals.append(g['val_loss'].dropna().iloc[-1])
    bpb = d2l.val_bpb(finals[-1], t1_cfg)
    print(f'{seed:>4} {finals[-1]:8.3f} {bpb:17.3f}'
          f' {stable["tok_s"].median() / 1e3:7.0f}k '
          f'{stable["mfu"].median():5.2f}')
t1_spread = max(finals) - min(finals)
print(f'spread (max − min): {t1_spread:.3f}')
```

The three runs end within 0.012 nats of each other. This *seed spread*, the
largest final loss minus the smallest, is the yardstick for the rest of the
chapter. We call a difference between two runs *resolved* when its 95%
interval excludes zero (:numref:`subsec_lm_eval_paired`). Where we have no
interval, a difference counts only if it is several times the seed spread,
and anything less is noise.

The yardstick comes with two caveats. Three runs give a coarse estimate of
a spread. And we shall hold the reference model, which is more than five
times as large and reads thirty times as many tokens, to the spread of the
small one, for no better reason than that we cannot afford to measure its
own. This is a bold step. The comparisons that rest on it below come out at
nine times the spread and more, so they would survive a spread several
times larger.

The other columns of the table are quickly read. The third expresses the
loss in bits per byte of text, which does not depend on the tokenizer
(:numref:`sec_lm_scoring`). The last two say how fast the small model
trains: about 170,000 tokens per second, at an MFU of 0.19. Four fifths of
the arithmetic that the GPU offers goes unused. We return to this number as
soon as we have its counterpart for the reference run.

### The Reference Run's Log

Now the run itself. It trained on four RTX 4090 GPUs, with the gradients of
the four averaged at every step as in :numref:`sec_multi_gpu_concise`. Its
log ships with the book. The function `launch_pretrain` returns the
committed log of a run with the given configuration, as it did for the
three seeds above, and trains only on request.

```{.python .input #reference-model-reference-run}
%%tab pytorch
log = d2l.launch_pretrain(r2_config('r2'), n_gpus=4)
main = log[log['run'] == log['run'].iloc[0]]
run_cfg = r2_config(main['run'].iloc[0])  # t1 while the run is pending
stable = main[main['step'].between(run_cfg.warmup + 1,
                                   run_cfg.steps - run_cfg.decay)]
q1, med, q3 = stable['mfu'].quantile([0.25, 0.5, 0.75])
hours = (main['time'].iloc[-1] - main['time'].iloc[0]
         + main['step_s'].iloc[0]) / 3600
end = main['val_loss'].dropna().iloc[-1]
last = main.filter(like='max_logit_').dropna(how='all').iloc[-1].astype(float)
gpu = main['gpu'].iloc[0].replace('NVIDIA GeForce ', '')
print(f'tokens: {main["tokens"].iloc[-1]:,} in {main["step"].iloc[-1]:,} '
      'steps')
print(f'wall clock: {hours:.1f} h on {main["world"].iloc[0]} × {gpu} '
      f'(restarts: {main["job_start"].nunique() - 1})')
print(f'MFU (stable phase, median [IQR]): {med:.2f} [{q1:.2f}, {q3:.2f}]')
print(f'final val loss: {end:.2f} (bits per byte: '
      f'{d2l.val_bpb(end, run_cfg):.3f})')
print(f'largest attention logit at the end: {last.max():.0f} '
      f'(layer {int(last.idxmax().rsplit("_", 1)[1]) + 1})')
print(f'steps clipped: {main["clipped"].mean():.0%}')
```

The run took 3.8 hours and was never restarted. It ends at a validation
loss of 3.03 nats per token, a little under one bit per byte. The log
computes this loss on two million held-out tokens. Two later cells score the
same final checkpoint on other samples of the validation set, one million
tokens and the whole set, and print 3.031 and 3.015. The third digit belongs
to the sample and not to the model.

The MFU of the run is 0.55: a little more than half of the peak arithmetic
of four GPUs went into the matrix products and attention scores that $F$
counts. Compare this with the 0.19 of the small preset. The hardware is the
same and so is the code. The model differs. A step of the small model
consists of small matrix products on short windows, which run far below the
peak of the GPU (:numref:`sec_perf_model`), and a larger part of its time
goes to the operations that the FLOP count leaves out. MFU is a property of
a model and a machine together. Quoted for one model, it says little about
another.

Only 2% of the steps were clipped, and the largest attention logit at the
end is 28. The next cell plots the main columns of the log against the
step. The dashed lines mark the end of warmup and the start of the decay.

```{.python .input #reference-model-dashboard}
%%tab pytorch
boundaries = (run_cfg.warmup, run_cfg.steps - run_cfg.decay)
d2l.plot_run_log(log, ['loss', 'grad_norm', 'rms', 'max_logit', 'mfu'],
                 marks=boundaries)
```

Read the panels from the top. The loss falls from the predicted 10.5 and
bends down once more when the decay begins. The gradient norm starts near
10, falls below 1 during warmup, stays flat through the stable phase and
falls with the learning rate in the decay. It exceeds the clipping
threshold only in the first few hundred steps, which is where the clipped
2% lie. The largest attention logit rises during warmup to a little over
40 and then settles near 30. It does not grow, and we will see later what
growth looks like. The MFU is a flat line with dips in the second half of
the stable phase that have no counterpart in any other panel: whatever
slowed those steps, it was not the model. The middle panel, the size of the
updates, deserves a subsection of its own.

### Update Size by Module

How large should an update be? For Adam there is a clean answer in one
extreme case. Adam divides a running mean of the gradient by the square
root of a running mean of its square. Suppose that the gradient of a
coordinate is pure noise: independent from step to step, with mean zero and
a fixed variance. The denominator is then close to the standard deviation
of the gradient. The numerator averages past gradients with weights
$(1-\beta_1)\beta_1^k$, and the variance of such an average is the variance
of the gradient times
$(1-\beta_1)^2\sum_k \beta_1^{2k} = (1-\beta_1)/(1+\beta_1)$. Measured in
units of the learning rate, the update of a coordinate whose gradient is
noise therefore has the RMS

$$
\sqrt{\frac{1-\beta_1}{1+\beta_1}} = 0.229 \quad \textrm{for } \beta_1 = 0.9.
$$

We call 0.229 the *noise value*. At the other extreme, a gradient that
stays the same from step to step gives an update of one learning rate
(:numref:`sec_adam`). The update RMS per unit learning rate thus says how
much of a module's gradient is consistent from step to step. The loop logs
it for every kind of module, as the median over the blocks and with the
weight decay taken out. The cell below compares the stable phase with the
decay in two units: per unit learning rate, and *absolute*, which means
multiplied by the learning rate of the phase.

```{.python .input #reference-model-update-size-by-module-1}
%%tab pytorch
#@save
def update_rms_by_phase(log, cfg, stable_from):
    """Medians per module kind of the logged update RMS (columns rms_<kind>,
    in units of the learning rate) over the stable phase (steps stable_from
    to the decay's start) and the decay; abs_<phase> multiplies them by the
    phase's median learning rate: the size of the update itself."""
    run = log.set_index('step')
    rms = run.filter(like='rms_').dropna(how='all')
    decay_from = cfg.steps - cfg.decay
    out = {}
    for phase, rows in (('stable', rms.loc[stable_from:decay_from]),
                        ('decay', rms.loc[decay_from + 1:])):
        assert len(rows), f'the {phase} phase has no probe steps'
        out[phase] = rows.median()
        out[f'abs_{phase}'] = out[phase] * run.loc[rows.index, 'lr'].median()
    return pd.DataFrame(out).rename(lambda c: c.removeprefix('rms_'))
```

```{.python .input #reference-model-update-rms}
%%tab pytorch
beta1 = run_cfg.betas[0]
noise_floor = math.sqrt((1 - beta1) / (1 + beta1))
STABLE_FROM = run_cfg.steps // 6  # r2: step 1,000, past warmup's transient
MODULES = ['W_q', 'W_k', 'W_v', 'W_o', 'W_g', 'W_1', 'W_2', 'token_emb',
           'norm']
rms = update_rms_by_phase(main, run_cfg, STABLE_FROM).loc[MODULES]
per_lr = rms['decay'] / rms['stable']
absolute = rms['abs_decay'] / rms['abs_stable']
assert (absolute < 1).all(), 'an update grew in the decay'
print(f'update RMS per unit learning rate ({run_cfg.preset} run); '
      'absolute: times the median lr')
print(f'{"module":>9} {"stable":>7} {"decay":>7} '
      f'{f"stable ÷ {noise_floor:.3f}":>15} '
      f'{"decay ÷ stable: per lr":>23} {"absolute":>9}')
for m in MODULES:
    print(f'{m:>9} {rms.at[m, "stable"]:7.3f} {rms.at[m, "decay"]:7.3f} '
          f'{rms.at[m, "stable"] / noise_floor:15.2f} {per_lr[m]:23.2f} '
          f'{absolute[m]:9.2f}')
```

Take the stable phase first, the third column of numbers. Every module sits
a little below the noise value, between 0.83 and 0.94 of it, with one
exception: the value projection `W_v` at 0.73, whose line is still rising
in the plot above. Our model cannot produce a ratio below one, since a
consistent part of the gradient only adds to the update. Which of its
assumptions fails? One candidate is independence. If successive gradients
of a coordinate tend to point in opposite directions, as they do when a
step overshoots along a steep direction, they cancel in the running mean
and the update falls below the noise value. We have not measured this
correlation and leave the shortfall open; an exercise works out how large
it would have to be. The main reading is firm all the same. At a batch of
half a million tokens, the gradient that AdamW sees in each coordinate is
almost entirely noise, and the model trains anyway, on the small consistent
part accumulated over thousands of steps. An update size near 0.23 is what
an optimizer working as designed shows. A value far from it, in either
direction, is the departure to explain.

The decay needs both units, and they say different things. Per unit
learning rate the update rises slightly in the decay, by 2 to 19%, and
stays close to the noise value. The update itself is this number times the
learning rate. Since the learning rate of the decay is about half the peak
on average, the absolute update halves, as the last column shows. The run
slows down in the decay because we slow it down. Its gradients look much as
they did before.

One row must not be read like the others. The RMS of the embedding
averages over all rows of the matrix, including the rows of tokens that do
not occur in the batch of the step. Those rows receive no gradient and move
only by what is left in the running means, so the ratio of the embedding
does not compare noise with signal.

### Epsilon Headroom

Adam's denominator is not quite the root of the second moment. It is
$\sqrt{\hat v} + \epsilon$, with $\hat v$ the running mean of the squared
gradient and $\epsilon = 10^{-8}$, a constant that prevents a division by
zero and that nobody thinks about. Should we? If $\sqrt{\hat v}$ came down
to the size of $\epsilon$ in many coordinates, their updates would shrink,
and nothing in the loss curve would announce it. At scale this has
happened. :citet:`Molybog.Albert.Chen.ea.2023` link loss spikes in models
of 7 to 546 billion parameters to layers whose gradients have fallen to the
size of $\epsilon$. :citet:`Wortsman.Liu.Xiao.ea.2024` find the gradient RMS
of their largest models near $10^{-8}$ and the updates shrinking with it.
OLMo 2 lowered an $\epsilon$ of $10^{-5}$, the default of some code bases,
to $10^{-8}$ and saw its gradient norm settle sooner :cite:`OLMo.2025`.

The check costs one pass over a saved state of the optimizer: read
$\sqrt{\hat v}$ of every coordinate and ask how far above $\epsilon$ it
lies. We do this for two states, the small preset at the end of its stable
phase and the reference run at the start of its decay. Then we test the
mechanism with one more run of the small preset, whose $\epsilon$ is set to
the median $\sqrt{\hat v}$ of its matrices, $5 \times 10^{-5}$, a value
fixed before the run.

```{.python .input #reference-model-epsilon-headroom}
%%tab pytorch
PAIR_LR = 1e-3  # t1's peak rate; the T1 grid's clip cell at it is eps 1e-8
headroom = d2l.adam_eps_headroom(PAIR_LR)
if len(headroom.pair):  # the new eps: the t1 matrices' median, 1 digit
    assert headroom.eps == float(f'{headroom.matrix_median:.0e}')
    sci = lambda x: f'{x:.0e}'.replace('e-0', 'e-')
    print(f'{"model":>5} {"group":>9} {"median sqrt(v)":>14} '
          f'{"below 1e-5":>10} {"below 1e-7":>10}')
    for r in headroom.readout.itertuples():
        print(f'{r.model:>5} {r.group:>9} {r.median:14.1e} '
              f'{r.below_hi:10.2%} {r.below_lo:10.2%}')
    pair = headroom.pair
    base = pair[pair['eps'] == d2l.EPS_BASE].set_index('seed')
    new = pair[pair['eps'] == headroom.eps].iloc[0]
    print(f't1 pair at lr {sci(PAIR_LR)}: eps {sci(d2l.EPS_BASE)} → val '
          f'{base.at[0, "val_loss"]:.3f} (seed 1: '
          f'{base.at[1, "val_loss"]:.3f}), update RMS ÷ lr '
          f'{base.at[0, "update_rms"]:.3f}')
    print(f'{"":19} eps {sci(new["eps"])} → val {new["val_loss"]:.3f}, '
          f'update RMS ÷ lr {new["update_rms"]:.3f}')
```

Start with the medians. They lie between $2 \times 10^{-5}$ and $10^{-4}$
in the small model (`t1`) and between $5 \times 10^{-6}$ and
$2 \times 10^{-5}$ in the reference model (`r2`), hundreds to thousands of
times above $10^{-8}$. Only the embedding has coordinates below $10^{-7}$,
fewer than 1% of them, which are rows of rare tokens. The default is safe
for both models. An $\epsilon$ of $10^{-5}$ would not have been: most
coordinates of the reference model's matrices lie below it.

The last two lines are the test. The run with the default $\epsilon$ is the
small preset with gradient clipping, taken from a grid of runs that we meet
in the last part of the section. Its two seeds end at 4.07, within the
range of the three seeds above. With $\epsilon$ at the median, the update
per unit learning rate halves, from 0.19 to 0.10, and the validation loss
rises by 0.15 nats, more than ten times the seed spread. This is a large
effect produced on purpose, with an $\epsilon$ five thousand times the
default. It shows the mechanism and is not a tuning result: $\epsilon$ is a
brake on the coordinates whose gradients are small.

The medians of the reference model are several times lower than those of
the small model, so its margin is smaller. We cannot read a law of model
size from two states that also differ in the length of training and in the
phase of the schedule. What we can take away is the readout. For a model or
a batch much larger than anything in this chapter, look at
$\sqrt{\hat v}$ before trusting $10^{-8}$.

### Alarms on a Quiet Run

The log has several columns that could warn of trouble: the gradient norm,
the largest attention logit, the loss itself. Which of them warns first is
a question for a run in trouble, and we take it up in
:numref:`subsec_lm_ref_instabilities`. A quiet run can answer a more modest
question, and it should be answered first: how often does an alarm ring
when nothing is wrong?

An alarm needs a definition of "moves" that treats every series alike. Ours
compares a series with its own recent trend. A straight line is fitted to
the 200 steps before a chosen step. The series has *moved* when its mean
over 20 steps leaves the prediction of that line by more than three
standard errors, at some point in the 200 steps that follow. Because the
reference is a line, a curve that keeps falling at its old rate does not
count as moving. (The function works on medians over blocks of ten steps,
the interval at which the logit is logged.)

```{.python .input #reference-model-lead-lag}
%%tab pytorch
#@save
def moved(x, at, before=200, window=20, horizon=200, k=3, grid=10):
    """Steps after `at` until x moves (None within `horizon`): on blocks of
    `grid` steps (medians), the mean residual over `window` steps from the
    line fitted to the `before` steps before `at` leaves k standard errors
    of that line's prediction (residual scatter plus extrapolation)."""
    x = x.dropna()
    b = x.groupby((x.index - at) // grid).median()  # block j: at + grid * j
    ref, after = b.loc[-(before // grid):-1], b.loc[0:horizon // grid - 1]
    j, i = ref.index.to_numpy(float), after.index.to_numpy(float)
    line = np.polyfit(j, ref.to_numpy(), 1)
    s2 = ((ref - np.polyval(line, j)) ** 2).sum() / (len(j) - 2)
    w = max(1, window // grid)
    resid = (after - np.polyval(line, i)).rolling(w).mean()
    mid = pd.Series(i, after.index).rolling(w).mean() - j.mean()
    se = np.sqrt(s2 * (1 / w + 1 / len(j)
                       + mid ** 2 / ((j - j.mean()) ** 2).sum()))
    out = resid[resid.abs() > k * se]
    return int(grid * (out.index[0] + 1)) if len(out) else None
```

We apply the test at the three steps of the run where something could have
happened: the two boundaries of the schedule and the gradient event of the
opening. As a control we apply it at 20 evenly spaced steps of the stable
phase at which nothing happens.

```{.python .input #reference-model-lead-lag-table}
%%tab pytorch
run = main.set_index('step')
series = {'grad norm': run['grad_norm'],
          'largest logit': run.filter(like='max_logit_').max(axis=1),
          'loss': run['loss']}
grid = max(int(np.median(np.diff(x.dropna().index)))  # the coarsest
           for x in series.values())                  # sampling, for all
decay_from = run_cfg.steps - run_cfg.decay
events = {'end of warmup': run_cfg.warmup, 'start of decay': decay_from,
          'gradient event' + (' (mild)' if event.mild else ''): event.step}
null = np.linspace(STABLE_FROM + 200, decay_from - 200, 20).round()
print(f'steps until each series moves ({run_cfg.preset} run)')
print(f'{"event":>23} ' + ' '.join(f'{k:>13}' for k in series))
for name, at in events.items():
    if at - 200 < STABLE_FROM:  # the line would extrapolate warmup's ramp
        print(f'{name:>23} {"(reference in warmup: not read)":>41}')
        continue
    lags = ['—' if m is None else f'+{m}'
            for m in (moved(x, at, grid=grid) for x in series.values())]
    print(f'{name:>23} ' + ' '.join(f'{m:>13}' for m in lags))
cells = []
for x in series.values():  # how often, and how late, each fires at random
    lags = [m for m in (moved(x, int(t), grid=grid) for t in null)
            if m is not None]
    cells.append(f'{len(lags)}/{len(null)}'
                 + (f', +{np.median(lags):.0f}' if lags else ''))
print(f'{"20 stable steps (null)":>23} '
      + ' '.join(f'{c:>13}' for c in cells))
```

Two of the three events lie in or next to warmup, where every series is
bending and a straight line is no reference, so the cell declines to read
them. At the start of the decay no series moves within 200 steps: the
learning rate falls gradually, and so does everything else. The last row is
the number we came for. At steps where nothing happens each series rings
once in 20 tries, about as often as the same test rings on white noise. A
reader who applies such a test to three columns every few hundred steps
will therefore see it ring during a healthy run, and should know this
before believing it during a doubtful one. About the order of the columns
the table says nothing, since this run had nothing to warn of. To learn
which monitor reacts to trouble we shall have to make trouble.

## Checkpoints and the Ladder

The log says whether the run trained as predicted. It cannot say what the
run produced. For that we turn to the weights and states that the run saved
on its way: we score them, compare neighbours, and use the saved states to
obtain further finished runs at little cost.

### Checkpoint Scores

The loss is what we can optimize, not what we want from a language model.
Eleven checkpoints of the run were therefore scored twice: on the
validation loss, also expressed in bits per byte, and on five
multiple-choice tasks with all their items, using the evaluation suite of
:numref:`sec_lm_eval_suites`. The tasks ask for the plausible continuation
of a short scene (HellaSwag), answers to school science questions (ARC-Easy
and SciQ), everyday physical reasoning (PIQA) and the referent of a pronoun
(Winogrande). They were chosen because a model of this size can be above
chance on them. On harder tasks such as ARC-Challenge or MMLU a model with
138 million parameters would sit near chance from the first checkpoint to
the last, and a column of 25% teaches nothing.

```{.python .input #reference-model-checkpoint-evals}
%%tab pytorch
STEPS = (500, 1000, 2000, 3000, 4000, 4500, 4800, 5100, 5400, 5700, 6000)
SUITE = ('hellaswag', 'arc_easy', 'piqa', 'sciq', 'winogrande')
ev = d2l.reference_evals(STEPS, tasks=SUITE)
d2l.plot(ev.table['bpb'], ev.table[list(SUITE)].mean(axis=1),
         'validation bits per byte', 'suite mean accuracy', fmts=('o',))
print(f'{"step":>6} {"val loss":>8} {"BPB":>6} '
      + ' '.join(f'{t:>10}' for t in SUITE))
for _, r in ev.table.iterrows():
    print(f'{r["step"]:>6.0f} {r["val_loss"]:8.3f} {r["bpb"]:6.3f} '
          + ' '.join(f'{r[t]:10.3f}' for t in SUITE))
print(f'{"chance":>6} {"":>8} {"":>6} '
      + ' '.join(f'{ev.chance[t]:10.3f}' for t in SUITE))
```

Every column but the last improves with training. HellaSwag rises from 26%
to 31% against a chance level of 25%, ARC-Easy from 34% to 46%, SciQ from
40% to 69%. Winogrande never moves more than four points from 50%, its
chance level, so its column is noise, and we say so instead of reading it.
The plot sets the mean accuracy against the bits per byte. The eleven
points lie close to one curve, with a scatter of about half a point: on
this suite and at this size, a lower validation loss is a better model.
This is convenient and it is not guaranteed, which is why the plot is worth
making for every new run.

The last rows show what the decay does. Between step 5,100, where the
decay begins, and step 6,000 the validation loss falls by 0.11 nats, as
much as in the 2,100 steps before. This is nine times the seed spread of
the small preset.

### Adjacent Checkpoints

Is the checkpoint at step 6,000 better on the suite than the one at step
5,700? Their accuracies differ by fractions of a point, and each is
measured on a finite set of items. Both checkpoints answer the same items,
so the right tool is the paired bootstrap of
:numref:`subsec_lm_eval_paired`, which resamples items and looks at the
difference of the two scores on each resample.

```{.python .input #reference-model-adjacent}
%%tab pytorch
items = ev.items.sort_values(['task', 'item_id'])
n_items = items[items['step'] == STEPS[-1]].groupby('task').size()

def suite_scores(step):
    """Per-item scores weighted so that their mean is the suite mean."""
    it = items[items['step'] == step]
    w = len(it) / (len(SUITE) * it['task'].map(n_items))
    return (it['score'] * w).to_numpy()

print(f'{"pair":>12} {"Δ accuracy":>10} {"95% CI":>16} {"resolved?":>13}')
for a, b in ((5100, 6000), (5700, 6000), (4000, 5100)):
    r = d2l.paired_bootstrap(suite_scores(b), suite_scores(a))
    lo, hi = r.ci
    resolved = 'yes' if lo > 0 or hi < 0 else 'not resolved'
    print(f'{f"{a} → {b}":>12} {100 * r.mean:+9.1f}p {100 * lo:+7.1f} to '
          f'{100 * hi:+.1f} {resolved:>13}')
```

The decay as a whole is resolved. From step 5,100 to step 6,000 the suite
gains 0.9 points, with an interval from 0.2 to 1.6, and the stretch from
4,000 to 5,100 is resolved as well. The last 300 steps are not: 0.2 points,
with an interval that contains zero. The loss says that those steps helped,
and this suite cannot confirm it. Differences of about a point are at the
limit of what five tasks can see. Readers who compare two checkpoints of
their own run should expect the same.

### Per-Domain Bits per Byte

One validation loss averages over many kinds of text. The next plot splits
it. The validation documents of the training corpus are web pages, and we
group them by the kind of site they came from: Wikipedia, universities
(`edu`), government (`gov`), other sites under `.org`, and the rest. One
text is added that is not from the corpus at all: held-out sections of this
book, the collection that :numref:`subsec_lm_book_corpus` assembled.

```{.python .input #reference-model-domains}
%%tab pytorch
domains = ev.domains.pivot(index='step', columns='domain', values='bpb')
d2l.plot(domains.index.to_numpy(), domains.to_numpy().T, 'step',
         'bits per byte', legend=list(domains), figsize=(5, 3))
```

The five groups of web text lie close together, near one bit per byte at
the end, and improve in parallel, the decay included. Government pages are
the easiest of the five and Wikipedia is the hardest. The book costs about
1.7 bits per byte. It improves throughout as well, but a textbook full of
formulas and code is unlike the training data and remains much harder to
predict. The validation loss describes the model on text like its training
data, and one number for "the" loss of a model hides this.

### The Branch Point, Averaging and Selection Bias

We now use the property of the stable phase noted earlier. At step 5,100
the run wrote a full state. Up to that step nothing in the run depended on
its total length, so this state is a *branch point*: a decay of any length
can be started from it without repeating the 5,100 steps before
(:numref:`subsec_scheduler-branching`). The run kept two earlier branch
points as well, at steps 1,275 and 2,550. They will give us shorter
finished runs at the cost of their decays alone.

Is the decay necessary, though? It removes the noise that the last updates
at a high learning rate leave in the weights, and there is a more direct
way to do that: average the weights of several checkpoints of the stable
phase (:numref:`subsec_practice-weight-averaging`). Let us compare the two.

```{.python .input #reference-model-averaging}
%%tab pytorch
AVERAGED, VAL_TOKENS = (4000, 4500, 4800, 5100), 2 ** 20
models = d2l.load_reference_models(AVERAGED + (6000,), dtype=torch.float32)
states = [models[t].state_dict() for t in AVERAGED]
average = models[AVERAGED[0]]  # its weights become the average
average.load_state_dict({k: sum(st[k] for st in states) / len(states)
                         for k in states[0]})
loss = {t: d2l.val_loss(m, run_cfg, VAL_TOKENS) for t, m in (
    ('average', average), (5100, models[5100]), (6000, models[6000]))}
print(f'average of four stable checkpoints: {loss["average"]:.3f} '
      f'(s5100: {loss[5100]:.3f}; s6000 after decay: {loss[6000]:.3f})')
```

Averaging four checkpoints of the stable phase lowers the loss from 3.14 to
3.08 without a single further step. The decay reaches 3.03. Averaging thus
recovers about half of what the decay gives. It is a good way to evaluate a
run that is still in its stable phase, and no replacement for finishing it.

A last warning concerns the choice of a checkpoint. If we pick the best of
eleven checkpoints by its score on the suite and then report that score, we
report the maximum of eleven noisy numbers, which is biased upward. To
measure the bias we split the items into two random halves, choose the best
checkpoint on one half and score it on the other, and repeat this 200
times.

```{.python .input #reference-model-selection-bias}
%%tab pytorch
scores = items.pivot_table(index=['task', 'item_id'], columns='step',
                           values='score')
task = scores.index.get_level_values('task')
rng, gains, last = np.random.default_rng(0), [], STEPS[-1]
for _ in range(200):  # choose on one half of the items, re-score the other
    half = rng.random(len(scores)) < 0.5
    pick = scores[half].groupby(task[half]).mean().mean()
    other = scores[~half].groupby(task[~half]).mean().mean()
    best = pick.idxmax()
    gains.append((pick[best] - pick[last], other[best] - other[last]))
chosen, held = 100 * np.array(gains).T
print(f'best-of-11 on half the items: {chosen.mean():+.1f} points; on the '
      f'other half: {held.mean():+.1f} (bias {(chosen - held).mean():.1f} '
      f'± {(chosen - held).std():.1f} points)')
```

The bias is 0.1 points with a spread of 0.3: none that we can measure. The
table of scores shows why. The checkpoints improve steadily, the best one
is almost always the last, and choosing it is hardly a choice. Selection
bias needs candidates that are nearly tied. It will appear on the day we
compare eleven runs that differ in a hyperparameter of little effect, and
that is the day to hold out items.

### The Ladder
:label:`subsec_lm_ref_ladder`

One run gives one point: a model of one size, trained on one number of
tokens, with one final loss. To say how the loss depends on size and on
data we need more points, and branch points make them affordable. The
*ladder* consists of three smaller models of 25, 54 and 88 million
parameters, trained with the same recipe at half the batch. Each is trained
on about 20 tokens per parameter, and two decays branched from its stable
phase finish it at about 10 and 5 tokens per parameter as well. The two
early branch points of the reference run do the same for the reference
model. This gives twelve finished points from four runs and eight short
decays.

```{.python .input #reference-model-ladder}
%%tab pytorch
LADDER = ('ladder-25m', 'ladder-54m', 'ladder-88m')
ladder = d2l.launch_pretrain([r2_config(p) for p in LADDER], n_gpus=4)
pts = d2l.ladder_evals(ladder, log, tasks=SUITE)
d2l.plot_ladder_runs(ladder, log)
```

The lines are the validation losses of the four runs against the tokens
read, and the dots are the branched endings. Two things can be read before
any number. At equal tokens a larger model is not always ahead. Early on,
the reference model is behind all three smaller ones (its warmup alone
lasts 157 million tokens), and it is ahead of them only from roughly 600
million tokens on. And every line ends with a bend downward, the decay. A
loss taken from the stable phase must therefore never be compared with the
loss of a finished run.

```{.python .input #reference-model-ladder-table}
%%tab pytorch
done = pts.points[pts.points['finished'].astype(bool)]
print(f'{"size":>11} {"P":>11}   val loss (tokens per parameter)')
for size, g in done.sort_values(['P', 'tokens']).groupby('size', sort=False):
    print(f'{size:>11} {int(g["P"].iloc[0]):>11,} ' + ' '.join(
        f'{v:6.3f} ({n:4.1f})' for v, n in zip(g['val_loss'],
                                               g['tokens_per_param'])))
```

Read the table along a row and down a column. Along a row, doubling the
tokens lowers the loss by 0.15 to 0.6 nats. Down a column, each step in
size lowers it by at least 0.13 nats, which is more than ten times the seed
spread. The twelve points are ordered by size and by budget beyond doubt.
The points of the reference model lie at slightly more tokens per parameter
than the others, as the table states, and its last entry, 3.015, is the
final checkpoint scored on the whole validation set. What the twelve points
say about the best way to divide a budget between parameters and tokens is
a question for a fit, and :numref:`sec_lm_budgets` carries it out.

## Instabilities
:label:`subsec_lm_ref_instabilities`

So far every column has read as predicted, and the last question of the
opening is still open: what does a log show when the run is not healthy? To
see a departure we must produce one. A well-documented failure of a
transformer at a high learning rate begins in the scores of attention
:cite:`Wortsman.Liu.Xiao.ea.2024`. (The other instability that these
authors describe, a drift of the output logits, is what the z-loss
addresses.) We first show on paper why the scores of attention can grow,
then list the remedies, and then make runs fail on purpose. A second kind
of failure, a single bad batch, comes last.

### The Logit Bound and the Conservation Law

An *attention logit* is a score that enters the softmax of attention. For a
query at position $i$ and a key at position $j$ of one head it is

$$
s_{ij} = \frac{\mathbf{x}_i \mathbf{W}_Q \mathbf{W}_K^\top \mathbf{x}_j^\top}{\sqrt{d_h}},
$$

where the row vectors $\mathbf{x}_i$ and $\mathbf{x}_j$ are the normalized
inputs of the block and $\mathbf{W}_Q, \mathbf{W}_K \in \mathbb{R}^{d \times d_h}$
project them to the head. (Rotary positions rotate queries and keys and
change no length, so we leave them out.) How large can $s_{ij}$ become?
RMSNorm gives every input a length of at most $g\sqrt{d}$, where $g$ is the
largest entry of its gain. A matrix stretches a vector by at most its
largest singular value, the spectral norm $\|\mathbf{W}\|_2$. The
Cauchy–Schwarz inequality then gives

$$
|s_{ij}| \le \frac{g^2 d\, \|\mathbf{W}_Q\|_2\, \|\mathbf{W}_K\|_2}{\sqrt{d_h}}.
$$
:eqlabel:`eq_lm_ref_logit_bound`

Nothing in the architecture limits an attention logit, then, except the
size of two weight matrices, and the limit grows with their product. Take a
small example: for a width of 256, a head of width 64, unit gains and
spectral norms of 4 and 5, the bound is $256 \cdot 20 / 8 = 640$. (At the
width of the reference model, 768, the same norms would allow 1,920.) A
softmax turns a difference of 640 between two logits into a ratio of
$e^{640}$ between two weights. Long before that, the head attends to a
single key.

QK-norm (:numref:`subsec_qk-norm`) removes the dependence on the weights.
It normalizes every query and every key to unit RMS and multiplies them by
learned gains $\mathbf{g}_q$ and $\mathbf{g}_k$, so that
$|s_{ij}| \le \sqrt{d_h}\,\|\mathbf{g}_q\|_\infty \|\mathbf{g}_k\|_\infty$
however large the projections become. The cell samples $10^5$ pairs of
random inputs for both cases. For QK-norm it also multiplies the inputs by
1,000.

```{.python .input #reference-model-logit-bound}
%%tab pytorch
d_x, d_k, n = 256, 64, 10 ** 5  # width, head dimension, samples
torch.manual_seed(0)

def with_norm(W, s):  # W rescaled to spectral norm s
    return W * s / torch.linalg.matrix_norm(W, ord=2)

def unit_rms(v):
    return v / v.pow(2).mean(-1, keepdim=True).sqrt()

W_Q, W_K = with_norm(torch.randn(d_k, d_x), 4), with_norm(
    torch.randn(d_k, d_x), 5)
x_i, x_j = unit_rms(torch.randn(2, n, d_x))  # RMSNorm outputs, gain 1
score = ((x_i @ W_Q.T) * (x_j @ W_K.T)).sum(-1) / math.sqrt(d_k)
bound = d_x * 4 * 5 / math.sqrt(d_k)
g_q, g_k = 1 + torch.rand(d_k), 1 + torch.rand(d_k)  # QK-norm gains
q, k = g_q * unit_rms(1e3 * x_i @ W_Q.T), g_k * unit_rms(1e3 * x_j @ W_K.T)
score_n = (q * k).sum(-1) / math.sqrt(d_k)
bound_n = math.sqrt(d_k) * g_q.max() * g_k.max()
assert score.abs().max() <= bound and score_n.abs().max() <= bound_n
print(f'largest |s| over 1e5 samples: {score.abs().max():.1f} (bound '
      f'{bound:.0f})')
print(f'with QK-norm, inputs scaled by 1e3: largest |s| '
      f'{score_n.abs().max():.1f} (bound √d_h‖g_q‖∞‖g_k‖∞ = {bound_n:.1f})')
```

Both bounds hold, and neither is close. Random inputs reach 42 where 640 is
allowed. The bound is attained only when a query lies along the direction
that $\mathbf{W}_Q$ stretches most, a key along the corresponding direction
of $\mathbf{W}_K$, and the two projections are parallel. Random vectors do
none of this. Training can do all of it, and it is rewarded for doing so
whenever a head gains from attending sharply. The bound says what the
weights permit. Why should the weights grow?

Consider the smallest case: one query weight $a$ and one key weight $b$,
so that the logit for unit inputs is $s = ab$. Let
$G = \partial\ell/\partial s$ be the derivative of the loss with respect to
the logit. Gradient descent with a very small step, called *gradient flow*,
changes the two weights at the rates $\dot a = -Gb$ and $\dot b = -Ga$,
where a dot denotes the rate of change. The squares $a^2$ and $b^2$ then
both change at the rate $-2Gab$, so their difference $a^2 - b^2$ never
changes: the two weights can only grow together. The logit itself changes
at the rate

$$
\dot s = \dot a\, b + a\, \dot b = -G\,(a^2 + b^2), \qquad a^2 + b^2 \ge 2|s|.
$$

As long as the loss asks for a larger logit, the logit grows at a rate at
least proportional to its own size. The larger it already is, the faster
the same gradient moves it. This is a positive feedback, and it is built
into every product of two trained matrices.

For matrices the same computation goes through with transposes. Write
$\mathbf{M} = \mathbf{W}_Q\mathbf{W}_K^\top$ for the product on which the
logits depend and $\mathbf{G} = \partial\ell/\partial\mathbf{M}$. Then
$\dot{\mathbf{W}}_Q = -\mathbf{G}\mathbf{W}_K$ and
$\dot{\mathbf{W}}_K = -\mathbf{G}^\top\mathbf{W}_Q$, and

$$
\mathbf{W}_Q^\top\mathbf{W}_Q - \mathbf{W}_K^\top\mathbf{W}_K = \textrm{const},
\qquad
\dot{\mathbf{M}} = -\mathbf{G}\,\mathbf{W}_K\mathbf{W}_K^\top - \mathbf{W}_Q\mathbf{W}_Q^\top\,\mathbf{G}.
$$
:eqlabel:`eq_lm_ref_conservation`

The first equation is a conservation law: whatever training does to the
size of the query projection, it does to the key projection too. The second
is the feedback: the product moves at a rate set by
$\mathbf{W}_Q\mathbf{W}_Q^\top$ and $\mathbf{W}_K\mathbf{W}_K^\top$, which
grow as the product grows. The derivation assumes plain gradient descent
with a small step and no weight decay, and we should say what survives
without these assumptions. Under AdamW the difference is no longer
conserved exactly, and weight decay pulls both matrices back. The feedback
remains: the logit is a product of two trained matrices, and the rate at
which it moves grows with their size. The cell checks the conservation law
on a small bilinear model, trained by gradient descent for 20,000 steps.

```{.python .input #reference-model-conservation}
%%tab pytorch
m, w, r, eta = 64, 16, 4, 1e-4  # samples, width, rank, step size
X = torch.randn(m, w, dtype=torch.float64) / math.sqrt(w)
target = torch.randn(m, m, dtype=torch.float64)
A, B = 0.3 * torch.randn(2, w, r, dtype=torch.float64)  # W_Q, W_K
C0, G0 = A.T @ A - B.T @ B, A.T @ A
for _ in range(20_000):  # gradient descent on 1/2 ||X A B^T X^T - target||^2
    grad = X.T @ (X @ A @ B.T @ X.T - target) @ X  # dL/dM, M = A B^T
    A, B = A - eta * grad @ B, B - eta * grad.T @ A
drift = torch.linalg.norm(A.T @ A - B.T @ B - C0) / torch.linalg.norm(C0)
moved_q = torch.linalg.norm(A.T @ A - G0) / torch.linalg.norm(G0)
assert drift < 1e-2
print(f'relative drift of W_Qᵀ W_Q − W_Kᵀ W_K: {drift:.1e} (W_Qᵀ W_Q '
      f'itself moved {moved_q:.0%})')
```

The matrix $\mathbf{W}_Q^\top\mathbf{W}_Q$ changes by 68% during training.
Its difference with $\mathbf{W}_K^\top\mathbf{W}_K$ changes by one part in
a thousand, the error of taking finite steps.

### Monitors and Remedies

Two columns of the log watch this process, and `attn_logit_stats` computes
both. The largest attention logit of a block is the cause. The *attention
entropy* is the effect. The entropy of one query's attention weights is
$\ln n$ when the query attends evenly to $n$ keys and zero when it attends
to one, and we log its mean over the queries and heads of a block. A mean
near zero says that the heads of the block have locked on to single keys.
We say that a run has *collapsed* when the mean entropy of some block falls
below 0.1 nats, a threshold fixed before any of the runs below.

Four remedies are in use, and each changes one thing.

- *QK-norm* bounds the logit by construction, as above. It is part of the
  architecture and has to be chosen before training.
- *QK-clip* leaves the architecture alone and repairs the weights. After an
  optimizer step, every head whose largest logit $S$ exceeds a threshold
  $\tau$ has its query and key projections multiplied by $\sqrt{\tau/S}$
  each. This multiplies the logits of the head by $\tau/S$ and returns the
  largest to $\tau$. Kimi K2, a model with a trillion parameters, was
  trained in this way with $\tau = 100$, taking $S$ over the whole batch,
  and its authors report a loss curve without spikes
  :cite:`Kimi.Team.2025`.
- *Softcap* replaces every logit $s$ by $c\tanh(s/c)$, so that the softmax
  never sees more than $c$. The weights remain free to grow.
- *z-loss* acts on the output softmax and not on attention: it penalizes
  $(\ln Z)^2$ and stops a drift of the output logits. We keep it at
  $10^{-4}$ in every run and do not measure its effect here; an exercise
  does.

When a run has failed in spite of all this, practitioners *rewind*: they
return to a state from before the failure and skip the batches that
preceded it (:numref:`subsec_practice-spikes`). We come to bad batches at
the end of the section. The next cell also holds two functions that are
used later: one builds a bad batch, and the other condenses a grid of
learning rates into one number.

```{.python .input #reference-model-instability}
%%tab pytorch
#@save
LogitStats = collections.namedtuple('LogitStats', ['max_logit', 'entropy'])

@torch.no_grad()  #@save
def attn_logit_stats(model, batch, max_seqs=1, chunk=512):
    """Largest attention logit (before a softcap) and mean attention entropy
    (of the softmax the block computes, after its softcap) of every head,
    per block, on the first max_seqs sequences of batch, from explicit
    scores (fused kernels return none); under DDP the maximum is over all
    ranks."""
    X, ctx = d2l._probe_inputs(batch, max_seqs, model)
    stats = {}
    for l, (attn, Y, tables) in enumerate(d2l._attention_inputs(model, X,
                                                                ctx)):
        q, k, _ = attn.qkv(Y, tables=tables)
        k = k.repeat_interleave(attn.num_heads // attn.num_kv_heads, 1)
        m, ent = d2l._chunked_logit_stats(q, k, ctx, chunk,
                                          getattr(attn, 'softcap', None))
        stats[l] = LogitStats(d2l._all_reduce_max(m), ent)
    return stats

#@save
def softcap(x, c):
    """Smoothly cap x to (-c, c)."""
    return c * torch.tanh(x / c)

#@save
def make_bad_batch(batch, kind='random', vocab=32768, seed=0, k=None,
                   period=None, pool=None):
    """A batch shaped like batch of one-document windows, targets shifted
    ids: uniform random ids >= 32 ('random'), one repeated id ('repeat'),
    or ('ngram') k of batch's rows (all if k is None; the others untouched)
    replaced by one n-gram of period of the ids >= 32 of pool (default:
    batch's own), repeated."""
    B, T = batch['input_ids'].shape
    g = torch.Generator().manual_seed(seed)
    pos = torch.arange(T, dtype=torch.int32).expand(B, T).contiguous()
    if kind == 'ngram':  # OLMo 2's spike shape
        pool = (batch['input_ids'] if pool is None else pool).flatten().cpu()
        pool = pool[pool >= 32]
        start = int(torch.randint(len(pool) - period + 1, (), generator=g))
        ids = pool[start:start + period].repeat(T // period + 1)[:T + 1]
        rows = torch.randperm(B, generator=g)[:k]
        bad = {key: v.clone() for key, v in batch.items()}
        for key, v in (('input_ids', ids[:-1]), ('labels', ids[1:]),
                       ('doc_ids', 0), ('pos_ids', pos[0])):
            bad[key][rows] = torch.as_tensor(v).to(bad[key])
        return bad
    if kind not in ('random', 'repeat'):
        raise ValueError(f'unknown bad-batch kind {kind!r}')
    ids = (torch.randint(32, vocab, (B, T + 1), generator=g) if kind ==
           'random' else torch.full((B, T + 1), 32 + seed % (vocab - 32)))
    return dict(input_ids=ids[:, :-1].contiguous(), labels=ids[:, 1:].clone(),
                doc_ids=torch.zeros_like(pos), pos_ids=pos)

#@save
def lr_sensitivity(final_losses, l0):
    """Wortsman et al.'s sensitivity: the mean over learning rates of
    min(loss, l0) - min(losses); a non-finite loss counts as l0."""
    x = torch.tensor([float(v) for v in final_losses], dtype=torch.float64)
    x = torch.where(torch.isfinite(x), x, l0).clamp(max=l0)
    return float((x - x.min()).mean())
```

A first check concerns softcap with $c = 50$: its values, and its derivative
far beyond the cap.

```{.python .input #reference-model-softcap-check}
%%tab pytorch
logit = torch.linspace(-200, 200, 4001, requires_grad=True)
capped = softcap(logit, 50)
capped.sum().backward()
at_200 = logit.grad[(logit.detach() - 200).abs().argmin()]
assert capped.abs().max() < 50
print(f'softcap(s, 50): max |s| = {capped.abs().max():.2f} over s ∈ [−200, '
      f'200]; gradient at s = 200: {at_200:.1e}')
```

The cap holds, and it has a side effect. At a raw logit of 200 the
derivative of the cap is about one thousandth, so a logit far beyond the
cap receives almost no gradient through it, and the loss has almost no
means of pulling it back. Softcap hides a large logit from the softmax. It
does not shrink it.

QK-clip is a few lines. Grouped-query attention adds one complication: a
key head serves several query heads, and it can be scaled by one factor
only. The function takes the largest logit of the group. The head that set
this maximum returns to $\tau$. The other heads of the group end below
$\tau$, and a head that was below $\tau$ already has its logits reduced as
well, although its own query weights are left alone.

```{.python .input #reference-model-qk-clip}
%%tab pytorch
#@save
def qk_clip_(model, stats, tau, alpha=0.5):
    """Rescale in place the query and key rows of every head whose largest
    logit S exceeds tau: W_q by (tau/S)^alpha, W_k by (tau/S)^(1-alpha); a
    key head shared by a group of query heads uses the group's maximum.
    Heads at or below tau (a largest logit can be negative) keep factor 1.
    Returns each block's per-head logit factors; {} under QK-norm."""
    import warnings
    raw = d2l._unwrap(model)
    if raw.blks[0].attention.qk_norm:
        warnings.warn('qk_clip_ does nothing under QK-norm')
        return {}
    factors = {}
    with torch.no_grad():
        for l, s in stats.items():
            attn = raw.blks[l].attention
            S = s.max_logit.to(attn.W_q.weight.device).float()
            S_kv = S.view(attn.num_kv_heads, -1).amax(1)  # per key head
            f_q = torch.where(S > tau, tau / S, 1.0) ** alpha
            f_k = torch.where(S_kv > tau, tau / S_kv, 1.0) ** (1 - alpha)
            d_h = attn.head_dim
            attn.W_q.weight.mul_(f_q.repeat_interleave(d_h)[:, None])
            attn.W_k.weight.mul_(f_k.repeat_interleave(d_h)[:, None])
            factors[l] = f_q * f_k.repeat_interleave(S.numel() //
                                                     S_kv.numel())
    return factors
```

The next cell checks the function on a toy model with one block. (With two
blocks, clipping the first would change the inputs of the second.) After a
clip, the head that set its key head's maximum should have a largest logit
of $\tau$, and the query weights of heads below $\tau$ should be untouched.

```{.python .input #reference-model-qk-clip-check}
%%tab pytorch
torch.manual_seed(0)
one_block = d2l.PackedGPT.from_arch(toy._replace(L=1), backend='sdpa').eval()
attn = one_block.blks[0].attention
with torch.no_grad():  # large logits in query heads 0-1 and key head 0
    attn.W_q.weight[:2 * toy.d_h] *= 6
    attn.W_k.weight[:toy.d_h] *= 3
batch = d2l.PackedStream(train, toy.T, 4).batch(0)
S = attn_logit_stats(one_block, batch)[0].max_logit
tau = 0.6 * float(S.max())
W_q0 = attn.W_q.weight.detach().clone()
qk_clip_(one_block, attn_logit_stats(one_block, batch), tau)
S1 = attn_logit_stats(one_block, batch)[0].max_logit
hit = S > tau
owns = hit & (S == S.view(toy.H_kv, -1).amax(1).repeat_interleave(
    toy.H // toy.H_kv))  # the head that sets its key head's maximum
err = float(((S1[owns] - tau).abs() / tau).max())
W_q1 = attn.W_q.weight.detach().clone()
below = torch.equal(W_q1.view(toy.H, toy.d_h, -1)[~hit],
                    W_q0.view(toy.H, toy.d_h, -1)[~hit])
assert err < 1e-5 and below
print(f'after clip: max logit = τ to {err:.1e} relative')
print(f'heads below τ: {"bit-identical" if below else "changed"}')
```

```{.python .input #reference-model-qk-clip-again}
%%tab pytorch
qk_clip_(one_block, attn_logit_stats(one_block, batch), tau)  # again
rounding = float(((attn.W_q.weight.detach() - W_q1).abs() / W_q1.abs()).max())
torch.manual_seed(0)
normed = d2l.PackedGPT.from_arch(toy._replace(L=1, qk_norm=True))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    factors = qk_clip_(normed, attn_logit_stats(normed, batch), tau)
assert factors == {} and caught
print(f'second clip: weights move by at most {rounding:.0e} (rounding)')
print(f'under QK-norm: no layer clipped, {len(caught)} warning')
```

A second clip changes nothing beyond rounding, as it should. And under
QK-norm the function declines to act, with a warning. The normalization
divides out any factor that a clip multiplies in, so the two remedies do
not combine, and one has to choose.

### The Stable Learning-Rate Range

Now we make runs fail. The experiment is a grid on the small preset: six
peak learning rates, from the preset's own $10^{-3}$ upward by factors of
two to $3.2 \times 10^{-2}$, two seeds, and six *arms*. An arm is one of a
set of runs that differ in a single setting; the code and its tables say
`variant`.

- `none`, the baseline, has no bound on the attention logit.
- `qk_norm`, `qk_clip` and `softcap` (with $c = 50$) are the three remedies
  for attention.
- `clip` and `warmup` are baselines with what a practitioner would try
  first, gradient clipping at 1.0 and a warmup four times as long.

All arms except `clip` train without gradient clipping, and every run uses
the full schedule of the preset, 1,526 steps. The two seeds differ in
initialization and in the order of the data. All arms of a seed see the
same batches, so that arms can be compared in pairs. The threshold of
QK-clip follows a rule fixed beforehand: the largest logit of a healthy run
between the end of warmup and step 400, rounded up to a multiple of ten.
This gives $\tau = 30$.

How should a curve of final loss against learning rate be summarized in one
number? :citet:`Wortsman.Liu.Xiao.ea.2024` propose the *learning-rate
sensitivity*: the mean over the rates of the grid of the final loss minus
the best final loss of the arm, where a loss above the loss at
initialization counts as that loss. A sensitivity of zero means that every
rate works equally well. (We cap at $\ln V = 10.40$, a little below the
10.53 that we measured at initialization; no run of the grid comes near
either.) As a second point of reference we train a model with no blocks at
all, an embedding followed by the output layer. This is a bigram model: it
can learn which token tends to follow which and nothing more.

```{.python .input #reference-model-stable-lr}
%%tab pytorch
#@save
def tau_rule(log, lo, hi):
    """QK-clip's threshold, fixed before the run that uses it: ten times the
    ceiling of a tenth of the largest logit in log over steps lo to hi."""
    rows = log[log['step'].between(lo, hi)]
    return 10 * math.ceil(rows.filter(like='max_logit_').max().max() / 10)

#@save
def first_collapsed_rate(arms, variant, seed=None, floor=0.1):
    """The smallest learning rate at which an arm of variant (of seed, if
    given) had a layer whose mean attention entropy fell below floor nats
    at some statistics step; None if no rate collapsed."""
    hit = arms[(arms['variant'] == variant) & (arms['min_entropy'] < floor)]
    if seed is not None:
        hit = hit[hit['seed'] == seed]
    return float(hit['lr'].min()) if len(hit) else None

#@save
def departure(x, start, before=200, window=20, k=3):
    """The first step from start + before on at which the rolling median of
    x over window steps leaves k MAD around the median of x over the before
    steps from start (for a paired series, so no trend line); None if it
    never does."""
    x = x[x.index >= start].dropna()
    ref = x[x.index < start + before]
    center = ref.median()
    mad = (ref - center).abs().median()
    roll = x.rolling(window).median()
    out = roll[(roll.index >= start + before)
               & ((roll - center).abs() > k * mad)]
    return int(out.index[0]) if len(out) else None
```

```{.python .input #reference-model-stable-lr-arms}
%%tab pytorch
LRS = (1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2)
VARIANTS = ('none', 'qk_norm', 'qk_clip', 'softcap', 'clip', 'warmup')
TAU_T1 = tau_rule(t1[t1['seed'] == 0], t1_cfg.warmup, 400)
inst = d2l.instability_arms(r2_config('t1', clip=None), lrs=LRS,
                            variants=VARIANTS, seeds=(0, 1), tau=TAU_T1)
arms = inst.table.assign(  # diverged: ln V, as the sensitivity counts it
    loss=inst.table['val_loss'].fillna(math.inf).clip(upper=math.log(V)))
mean = arms.groupby(['variant', 'lr'])['loss'].mean()  # of the two seeds
top = LRS[-1]
print(f'{"variant":>8} {"best lr":>7} {"sensitivity":>11} '
      f'{f"{top:g} − best":>12} {"largest logit":>13} '
      f'{f"> 1,000 at {top:g}":>21}')  # first step, at the top rate
for v in VARIANTS:
    m, g = mean[v], arms[arms['variant'] == v]
    at_top = g.loc[g['lr'] == top, 'first_logit_1000']  # one per seed
    hit = at_top.dropna()
    alarm = (f'step {int(hit.min()):,} ({len(hit)} of {len(at_top)})'
             if len(hit) else '—')  # the earliest, and how many seeds
    print(f'{v:>8} {m.idxmin():7g} {lr_sensitivity(m, math.log(V)):11.2f} '
          f'{m[top] - m.min():12.2f} {g["max_logit"].max():13,.0f} '
          f'{alarm:>21}')
print(f'zero-layer reference: {inst.zero_layer:.2f}')
print(f'τ (t1) = {inst.tau}')
```

Each row is an arm. Read the sensitivity first. Without a bound on the
logit it is 1.14 nats: averaged over the grid, the baseline loses more than
a nat against its own best rate. With QK-norm it is 0.12 and with QK-clip
0.15. The fourth column says the same for the top rate, where the baseline
ends 2.9 nats above its best, QK-norm 0.2 and QK-clip 0.3. Softcap has a
sensitivity of 0.25, but at the top rate it ends about a nat above its
best.

Now the last two rows, the baselines with what every recipe contains.
Gradient clipping leaves the range where it was, at a sensitivity of 1.10.
A warmup four times as long does a little more: its best rate is
$4 \times 10^{-3}$ where the baseline's is $10^{-3}$, and its sensitivity
is 0.90. At the top rate both fail as the baseline does. Neither of them
bounds the logit, which reaches about a million in all three rows.

The logit column needs care for two arms. For softcap it is the logit
before the cap. The softmax sees at most 50 while the product behind it
reaches $10^5$, which is the objection that the authors of Kimi K2 raise
against softcap. For QK-clip the value 169 lies above $\tau = 30$ because
the monitor reads the logit after the optimizer step and before the clip of
that step, and because monitor and clip each see only one sequence. In the
three arms without a bound the last column shows how early the growth sets
in: at the top rate the baseline's logit passes 1,000 by step 50. The next
cell follows the baseline along the grid.

```{.python .input #reference-model-stable-lr-edge}
%%tab pytorch
by_seed = arms.pivot_table('loss', 'lr', ['variant', 'seed'])
gap = by_seed['none'] - by_seed['qk_norm']  # paired: same seed, batches
spread = (by_seed['none'][0] - by_seed['none'][1]).abs()
noise = 3 * max(spread[LRS[0]],
                abs(by_seed['qk_norm'][0] - by_seed['qk_norm'][1])[LRS[0]])
clip_gap = mean['clip'] - mean['none']
dead = arms[arms['min_entropy'] < 0.1]
print(f'Δ = baseline − QK-norm (paired); 3 × seed difference at '
      f'{LRS[0]:g}: {noise:.3f}')
print(f'{"lr":>7} {"Δ seed 0":>9} {"Δ seed 1":>9} {"resolved":>9} '
      f'{"clip − none":>11} {"seed diff":>9} {"collapsed":>9}')
for lr in LRS:
    hit = ((dead['variant'] == 'none') & (dead['lr'] == lr)).any()
    print(f'{lr:7g} {gap.loc[lr, 0]:+9.3f} {gap.loc[lr, 1]:+9.3f} '
          f'{"yes" if (gap.loc[lr] > noise).all() else "no":>9} '
          f'{clip_gap[lr]:+11.3f} {spread[lr]:9.3f} '
          f'{"yes" if hit else "no":>9}')
base, low = arms[arms['variant'] == 'none'], dead[dead['variant'] == 'none']
print(f'collapsed baseline cells: {len(low)} of {len(base)}; finite: '
      f'{int(low["first_nonfinite"].isna().sum())}; above the zero-layer '
      f'loss: {int((low["loss"] > inst.zero_layer).sum())}')
print(f'{"":>21}' + ''.join(f'{v:>9}' for v in VARIANTS))
rates = [first_collapsed_rate(arms, v) for v in VARIANTS]
print(f'{"first collapsed rate":>21}'
      + ''.join(f'{"—" if r is None else f"{r:g}":>9}' for r in rates))
print(f'{"smallest entropy":>21}' + ''.join(
    f'{arms.loc[arms["variant"] == v, "min_entropy"].min():9.3f}'
    for v in VARIANTS))
```

The table compares the baseline with its QK-norm pair, the run with the
same seed and the same batches. At the preset's own rate the baseline is
0.03 nats behind in both seeds. That is little, but it is more than 0.023,
three times the larger of the two arms' seed differences at this rate,
which is the test that the column `resolved` applies here in place of an
interval. At $2 \times 10^{-3}$ and $4 \times 10^{-3}$ the gap is between
0.05 and 0.14 nats. At $8 \times 10^{-3}$ it jumps to between 0.9 and 1.6
nats, and at the two highest rates it is 2.3 to 2.8. The usable range of
the baseline ends near $4 \times 10^{-3}$, four times the preset's rate.

The column `clip − none` corrects an expectation, and the column next to
it says how far to trust the correction. Gradient clipping does lower the
final loss of the baseline. At $2 \times 10^{-3}$, $4 \times 10^{-3}$ and
$1.6 \times 10^{-2}$ the gain is about 0.1 nats, well above the difference
between the two seeds. At $8 \times 10^{-3}$ and $3.2 \times 10^{-2}$ the
seeds differ by nearly as much as the gain or by far more, and we conclude
nothing. At the lower rates the clip is active almost only in the first
hundred steps, so what it gains there it gains at the start of training.
What clipping does not do is prevent the collapse. The first collapsed rate
of the clipped arm is one step of the grid later, and from there on it
fails as the baseline does.

The lines below the table describe the failure. Seven of the twelve
baseline runs collapsed, and all seven end with a finite loss. No run of
the grid produced a NaN. The model keeps training with attention that has
stopped attending. Four of the seven end above 6.47, the loss of the bigram
model, which was trained once at one rate and could only do better if
tuned. A model whose attention has collapsed can thus be worse than a model
without attention. This is the reason to log entropies and logits: in its
loss curve a collapsed run looks like a run that learns slowly.

The last two rows of the output say which arms collapsed. They give, for
each arm, the first rate at which it did and the smallest entropy that any
block reached at any step of any of its runs. The baseline and its two
relatives with clipping and long warmup collapsed at some rate. None of the
three arms with a remedy for attention did, and QK-clip comes closest to
the threshold, with 0.105 nats at the top rate.

The table also obliges us to an admission. QK-norm is ahead of the
baseline at every rate that we tested, the preset's own included, and the
released decoder that our model follows uses it. The reference model was
trained without QK-norm for a reason that belongs to this chapter and not
to good practice: with QK-norm there would be no instability to study and
nothing for QK-clip to do. Readers who train a model in order to use it
should turn QK-norm on.

```{.python .input #reference-model-stable-lr-plot}
%%tab pytorch
end = t1_cfg.steps - t1_cfg.decay  # the last step at the peak rate
end -= end % d2l.INST_STATS_EVERY  # its last statistics step
d2l.plot_lr_grid(arms, {'loss': ('final val loss', inst.zero_layer),
                        'max_logit': ('largest logit', TAU_T1),
                        'peak_entropy': (f'entropy at step {end:,} (nats)',
                                         None)},
                 VARIANTS, logy=['max_logit'])
```

The plot shows the same runs, both seeds as points and a line through
their mean. Read the panels from right to left. The third shows the entropy
of the block with the lowest entropy at one step, the end of the stable
phase, where the table took the smallest of the whole run. It is at or
near zero for the three arms without a bound from $8 \times 10^{-3}$ on,
and between 1.6 and 2.7 nats for QK-norm at every rate. In the second, the
largest logit of those three arms climbs by four orders of magnitude across
the grid, while that of QK-norm stays between 15 and 32. In the first, the
loss departs where the entropy reaches zero, with one exception. At
$8 \times 10^{-3}$ the arm with the long warmup has lost its entropy in
both seeds, and its loss is level with that of QK-norm all the same. One
step up the grid it fails like the others. We have no explanation for a
collapse that costs no loss, and we record it as a warning: a low entropy
says where to look, and it is not yet a verdict on the run.

Softcap is instructive in another way. Its raw logit climbs with the
baseline's, but its entropy never falls below about 0.3 nats, and its loss
stays within a nat of its best. Most of the damage of a large logit is done
through the softmax.

### Monitors at the Onset of Collapse

We can now ask the question that the reference log could not answer. Which
column of a log warns of a collapse, and which of them tells a collapse
apart from a run that merely learns more slowly? Take the baseline at the
lowest rate at which it collapsed, $4 \times 10^{-3}$ with seed 0, and its
QK-norm pair. The cell records the first step at which each of four alarms
goes off:

- the largest logit exceeds 1,000;
- the smallest entropy falls below 0.1 nats;
- the gradient norm, taken relative to the pair's, leaves the range that it
  had in the 200 steps after warmup;
- the loss, averaged over 20 steps, lies 0.1 nats above the pair's.

All four thresholds were fixed before the runs. The last line of the output
applies the loss alarm to the two lower rates, at which this seed did not
collapse.

```{.python .input #reference-model-who-moves-first-at-t1}
%%tab pytorch
lr_c = first_collapsed_rate(arms, 'none', seed=0)
if lr_c is None:  # pre-registered: the claim is dropped
    print('no baseline rate collapsed: every entropy stayed above 0.1 nats')
else:
    start = t1_cfg.warmup  # the grad-norm band: the 200 steps from here
    steps = d2l.collapse_crossings(inst, lr_c, start, seed=0)
    rule = 'loss 0.1 above QK-norm'
    at = steps[rule]
    print(f'baseline at lr {lr_c:g} (first collapsed rate), seed 0')
    for name, s in steps.items():
        lead = ('' if s is None or at is None or s == at else
                f', {abs(at - s)} steps {"before" if s < at else "after"} '
                'the loss')
        never = (f'never (searched from step {start + 200})'
                 if name == 'grad norm moves' else 'never')
        print(f'{name:>22}: ' + (never if s is None else f'step {s:,}')
              + lead)
    calm = arms[(arms['variant'] == 'none') & (arms['seed'] == 0)
                & (arms['min_entropy'] >= 0.1)]  # the same rule, no collapse
    null = [(lr, d2l.collapse_crossings(inst, lr, start)[rule])
            for lr in sorted(calm['lr'])]
    print(f'{"loss rule, no collapse":>22}: ' + ', '.join(
        f'{"never" if s is None else f"step {s:,}"} at {lr:g}'
        for lr, s in null))
    tr = inst.traces[(inst.traces['seed'] == 0) & (inst.traces['lr'] == lr_c)]
    pair = tr[tr['variant'].isin(['none', 'qk_norm'])].copy()
    loss = pair.pivot(index='step', columns='variant', values='loss')
    gap = (loss['none'] - loss['qk_norm']).rolling(20).mean()  # the rule's
    pair['loss − QK-norm'] = pair['step'].map(gap).where(
        pair['variant'] == 'none')  # one line: the baseline's gap
    d2l.plot_traces(pair, ['max_logit', 'min_entropy', 'grad_norm',
                           'loss − QK-norm'],
                    by='variant', logy=['max_logit', 'grad_norm'],
                    dashed=['qk_norm'], refs={'loss − QK-norm': 0.1},
                    figsize=(5, 5), legend=dict(loc='lower right', ncol=2))
```

The loss alarm goes off first, at step 51, and the entropy crosses its
threshold only 309 steps later. Is the loss then the early warning? Look at
the last line: the same alarm also goes off at $10^{-3}$ and at
$2 \times 10^{-3}$, where nothing collapses. It reports that the run with
QK-norm is ahead, after 46 steps at $2 \times 10^{-3}$ and after 564 at
$10^{-3}$, and it cannot tell a collapse from an ordinary deficit. An alarm
that rings in every run is no warning.

The other two alarms fail in the opposite way. The logit alarm never rings:
at this rate the largest logit peaks below 500, and a threshold of 1,000
was too high for it. The gradient-norm test cannot be applied at all,
because its reference window, the 200 steps after warmup, begins after the
run has already changed. By step 90 the entropy is down to about 0.2 nats,
so the test would compare the run with a version of itself that is already
on its way to collapse.

What remains is the plot. The entropy of the baseline falls to about 0.2
nats within the first hundred steps, hovers there, and first dips below 0.1
at step 360, while its QK-norm pair holds about 2 nats. Its largest logit
is more than ten times that of the pair for most of the run. The gradient
norms of the two runs are hard to tell apart, and the loss gap opens in
healthy runs too. The two columns that mean something are therefore the
attention entropy and the largest logit, the latter with a threshold that
suits the model. In which order they cross is of little use at this scale.

Two reservations belong here. This rate is a borderline case: the entropy
of the second seed stopped just above the threshold, and the loss gap is no
larger here than at $2 \times 10^{-3}$. One step further up the grid the
loss fails beyond doubt. And the entropy is specific without being
infallible. In the baseline, every run that ended 0.9 nats or more behind
its pair had collapsed, and no run that kept its entropy lost more than
0.14 nats. But this run and the two runs with the long warmup at
$8 \times 10^{-3}$ collapsed by our definition and lost little.

### The Largest Logit and Model Size

A learning rate is usually tuned on a small model and then used on a large
one. Is a rate that is safe for the small model safe for the large one?
:citet:`Wortsman.Liu.Xiao.ea.2024` found that it is not: without a bound on
the logit, the rate at which their models diverge falls as the models grow.
We can test this with the shapes at hand. Four models, from the small
preset to the shape of the reference model, are trained on windows of 1,024
tokens with the recipe of the grid's baseline, for 300 steps at four rates
and with two seeds. The statistic is the largest logit at step 300. To
make the test a prediction, a line of log logit against log size is
fitted, per rate, to
the three smaller shapes only. Its prediction for the largest shape, with a
95% interval, was stored before that shape was trained. Size here means the
parameters outside the embedding, 12.6 to 113.3 million, since the
embedding takes no part in attention.

```{.python .input #reference-model-the-largest-logit-and-model-size-1}
%%tab pytorch
#@save
def logit_fit(runs, at, level=0.95):
    """Per rate: the least-squares line of log largest logit on log N
    through runs (columns lr, seed, N, logit), its slope with a level
    interval (slope_hw, the half-width), and its prediction at N = at with
    a level prediction interval for the mean of log logit over as many
    seeds as runs has, back in logit units. A rate with a non-finite logit
    (a diverged run) gets no line: dropping the point would censor the
    largest logits."""
    rows = []
    for lr, g in runs.groupby('lr'):
        x, y = np.log(g['N'].to_numpy(float)), np.log(g['logit'].to_numpy())
        n, x0 = len(x), math.log(at)
        if n < 3 or not np.isfinite(y).all():  # no interval from two points
            continue
        b, a = np.polyfit(x, y, 1)
        s = math.sqrt(((y - a - b * x) ** 2).sum() / (n - 2))  # residual sd
        sxx, t = ((x - x.mean()) ** 2).sum(), d2l.t_quantile(n - 2, level)
        h = t * s * math.sqrt(1 / g['seed'].nunique() + 1 / n
                              + (x0 - x.mean()) ** 2 / sxx)
        y0 = a + b * x0
        rows.append(dict(lr=lr, slope=b, slope_hw=t * s / math.sqrt(sxx),
                         intercept=a, predicted=math.exp(y0),
                         lo=math.exp(y0 - h), hi=math.exp(y0 + h)))
    return pd.DataFrame(rows, columns=['lr', 'slope', 'slope_hw', 'intercept',
                                       'predicted', 'lo', 'hi'])
```

```{.python .input #reference-model-the-largest-logit-and-model-size-2}
%%tab pytorch
SHAPES = ('t1', 'ladder-54m', 'ladder-88m', 'r2')  # the last one held out
xfer = d2l.size_transfer(SHAPES, lrs=(2e-3, 4e-3, 8e-3, 1.6e-2),
                         seeds=(0, 1), steps=300)
runs, held = xfer.table, xfer.table['shape'] == SHAPES[-1]
if xfer.gate == 'no-go':  # the pilot's pre-registered rule
    print(f'pilot: no size trend from {runs["N"].min() / 1e6:.1f}M to '
          f'{runs["N"].max() / 1e6:.1f}M parameters at 300 steps '
          '(gate failed)')
    for lr, g in runs.groupby('lr'):  # a diverged pilot run, if any
        if note := d2l.diverged_note(g):
            print(f'lr {lr:g}: {note}')
elif held.any():  # the full transfer ran
    N = runs.loc[held, 'N'].iloc[0]
    fit = logit_fit(runs[~held], at=N)
    assert np.allclose(fit.to_numpy(float),  # the prediction stored before
                       xfer.fit[fit.columns].to_numpy(float))  # r2 ran
    print(f'{"lr":>6} {"slope ± 95%":>12} '
          f'{f"logit at {N / 1e6:.1f}M, predicted [95%]":>32} '
          f'{"measured":>9}')
    for lr, g in runs.groupby('lr'):
        h = g[g['shape'] == SHAPES[-1]]  # the held-out runs at lr
        if lr not in fit['lr'].values:  # a diverged run at a smaller shape
            print(f'{lr:6g} no fit: {d2l.diverged_note(g.drop(h.index))}')
            continue
        r = fit[fit['lr'] == lr].iloc[0]
        pi = f'{r.predicted:,.0f} [{r.lo:,.0f}–{r.hi:,.0f}]'
        if h['first_nonfinite'].notna().any():
            m = f'diverged (step {h["first_nonfinite"].min():.0f})'
        else:  # the geometric mean of the two seeds
            m = math.exp(np.log(h['logit']).mean())
            m = f'{m:9,.0f} ' + ('inside' if r.lo <= m <= r.hi else 'outside')
        print(f'{lr:6g} {r.slope:5.2f} ± {r.slope_hw:.2f} {pi:>32} {m}')
    d2l.plot_size_transfer(xfer, fit, held=SHAPES[-1])
```

At every rate the slope is positive with an interval clear of zero, and
three of the four slopes are close to 1. At a fixed learning rate and a
fixed step, the largest attention logit grows about in proportion to the
size of the model. The held-out shape, drawn with open markers, agrees
with the fit as far as two seeds can show: its measured logit lies inside
the predicted interval at all four rates. The intervals are wide, up to an
order of magnitude from end to end, and the measured value lies below the
prediction at the three higher rates, so "consistent with the fit" is all
that we may say. The practical consequence is firm enough. In a model nine
times as large, the same rate produces a logit several times as large by
the same step, and about nine times as large where the slope is 1. A rate
that leaves the attention of a small model alone may not leave that of a
large model alone, and the monitor that shows it costs one probe every few
steps.

### Ten Times the Learning Rate

Does the reference model itself fail at a high rate? The last experiment
at full size trains it for 500 steps at $6 \times 10^{-3}$, ten times its
rate, with the reference recipe otherwise unchanged, gradient clipping
included. One arm runs as it is and one with QK-clip, whose threshold
$\tau = 50$ comes from the same rule as before, applied to steps 300 to 500
of the reference log. The first 500 steps of the reference run are the
baseline. This is the run that the opening of the section looked at.

```{.python .input #reference-model-ten-x}
%%tab pytorch
TAU = tau_rule(log, 300, 500)
t2 = d2l.instability_arms(r2_config('r2'), lrs=(6e-3,),
                          variants=('none', 'qk_clip'), steps=500, tau=TAU)
d2l.plot_traces(t2.traces, ['max_logit', 'loss'], by=['lr', 'variant'],
                logy=['max_logit'])
```

```{.python .input #reference-model-ten-x-table}
%%tab pytorch
names = {'baseline': 'baseline', 'none': 'no cure', 'qk_clip': '+ QK-clip'}
print(f'τ = {t2.tau}')  # TAU, or the T1 grid's τ while the arms are pending
print(f'{"arm":>18} {"final loss":>10} {"largest logit":>13} '
      f'{"first non-finite step":>21}')
for _, r in t2.table.iterrows():
    first = '—' if pd.isna(r['first_nonfinite']) else int(
        r['first_nonfinite'])
    print(f'{f"{r.lr:g} {names[r.variant]}":>18} {r["final_loss"]:10.3f} '
          f'{r["max_logit"]:13.0f} {first:>21}')
```

The run does not fail. At ten times the learning rate the largest logit
grows about tenfold, to about 400 (the row labelled "no cure"), and the
loss shows none of it. On the contrary, both runs at the high rate are
*ahead* of the baseline at step 500, at 3.97 and 3.95 against 4.18, as one
expects of a higher rate early in training. QK-clip holds the logit between
50 and 70 at a loss within 0.02 nats of the arm without it, so it removes
the growth at no cost that we can see.

We should say plainly what this experiment does not show. Five hundred
steps are not a run, and we do not know what the model without QK-clip
would have done in the 5,500 steps that remain. The question that the
opening left open, whether a logit of this size is harmless, is therefore
not settled at full size. The evidence that logit growth ends in collapse
is the grid on the small preset. The runs at full size add three things:
the reference recipe has margin, a logit can grow tenfold under a loss
curve that looks better than the baseline's, and QK-clip stops the growth.

### One Bad Batch under Adam

The second way for a run to go wrong has nothing to do with attention.
Suppose that somewhere in three billion tokens there is a batch unlike the
others, and that its gradient is many times larger than any gradient before
it. The reference run met no such batch, as we saw: its worst gradient was
2.9 times the median. Other runs have. What does Adam do with it?

Let us compute the step. Suppose that the gradient of a coordinate jumps to
a value far above its history. The running mean of the gradient takes up
the fraction $1 - \beta_1$ of the new value, the running mean of the square
takes up the fraction $1 - \beta_2$ of its square, and the history is
negligible in both. The update is the ratio of the first to the root of
the second,

$$
\frac{1-\beta_1}{\sqrt{1-\beta_2}} \textrm{ learning rates},
$$

which is 0.45 for $\beta_2 = 0.95$ and 3.2 for $\beta_2 = 0.999$. (At step
300, where the bias correction of the second moment is still at work, the
latter is 1.6.) The size of the bad gradient has cancelled. Every
coordinate moves by a fixed multiple of the learning rate in the direction
that the bad batch dictates. Compare this with an ordinary step, 0.23
learning rates in a direction that is mostly noise. Here is the simplest
reason why language models are trained with $\beta_2 = 0.95$ and not with
Adam's default of 0.999: with a short memory for the squared gradient, the
denominator catches up with a sudden gradient within the same step.

The experiment replays history. From a saved state of the small preset we
continue training twice for 150 steps: once with a bad batch substituted at
one step, and once with the ordinary batch left in its place. Both replays
see identical data before and after that step, so the difference of their
losses, the *excess loss*, is the effect of the one batch.

Four things are varied, as the tuple `ARMS` in the cell lists them:

- $\beta_2$, 0.95 or 0.999, each on a model that was trained with that
  value up to the saved state;
- the state from which the replay starts: step 76 (the end of warmup), step
  250, or step 1,297 (the end of the stable phase);
- the kind of bad batch: `random` fills the sequences with uniformly random
  tokens, and `n-gram` fills them with one phrase of seven tokens repeated
  to the end of the window, the kind of text that OLMo 2 found in batches
  that preceded its spikes :cite:`OLMo.2025`;
- the number of the 64 sequences that are replaced: all of them in a random
  batch, and 1, 8 or 64 in an n-gram batch.

Six arms are run a second time with gradient clipping at 1.0 from the saved
state on. All other replays run without clipping, and all run at a constant
rate of $10^{-3}$.

Two limits should be stated before the results. Replays are not exact to
the bit on this GPU. Two replays of one state with the same batches differ
by up to 0.0025 nats, the *replay floor*, and an excess below about twice
that value means nothing. And every row is a single replay, so we read
directions and round sizes.

```{.python .input #reference-model-spike}
%%tab pytorch
ARMS = (  # β2, state (step), bad step, batch, sequences of 64, clip twin
    (0.95, 250, 300, 'random', 64, True),
    (0.95, 250, 300, 'ngram', 1, True),
    (0.95, 250, 300, 'ngram', 8, True),
    (0.95, 250, 300, 'ngram', 64, True),
    (0.999, 250, 300, 'random', 64, True),
    (0.999, 250, 300, 'ngram', 8, True),
    (0.95, 76, 80, 'ngram', 8, False),
    (0.95, 1297, 1301, 'ngram', 8, False))
spike = d2l.spike_replay(r2_config('t1', clip=None), ARMS, period=7,
                         source=300)
d2l.plot_spike(spike)
```

```{.python .input #reference-model-spike-table}
%%tab pytorch
def show(v, fmt):  # steps: None (NaN) = not back within the window
    if fmt != 'steps':
        return f'{v:{fmt}}'
    return f'>{d2l.SPIKE_WINDOW}' if pd.isna(v) else f'{v:.0f}'

def pair(r, col, fmt):  # no clip / clip; '—' where there is no clip twin
    twin = not pd.isna(r.peak_clip)
    return (f'{show(getattr(r, col), fmt)} / '
            + (show(getattr(r, col + '_clip'), fmt) if twin else '—'))

if len(spike.table):  # nothing but the label while the result is pending
    print(f'{"β2":>5} {"state":>5} {"batch":>10} {"norm÷med":>8} '
          f'{"peak excess":>15} {"steps < 2×floor":>15} '
          f'{"summed excess":>15}')
    for r in spike.table.itertuples():
        batch = 'random' if r.batch == 'random' else f'n-gram ×{r.k}'
        print(f'{r.beta2:>5g} {r.state:>5} {batch:>10} {r.norm_ratio:8.1f} '
              f'{pair(r, "peak", ".4f"):>15} {pair(r, "recover", "steps"):>15}'
              f' {pair(r, "total", ".2f"):>15}')
    print(f'replay floor (same state, same batches, no bad batch): '
          f'{spike.floor:.1e}')
```

A cell with two numbers reads "without clipping / with clipping". The
column `norm÷med` is the gradient norm of the bad batch over the median
norm of the replay with the ordinary batch. The column `steps < 2×floor`
counts the steps until the excess stays below twice the floor, and `>100`
means that it did not within the window. Take the numbers without clipping
first.

A batch of noise is expensive, and more so under a long memory. The random
batch costs about 0.6 nats at its peak with $\beta_2 = 0.95$ and about 2
nats with 0.999, where the first step is three and a half times as large.
In neither case has the loss returned to that of the ordinary replay after
100 steps. The plot shows the excess falling quickly at first and then
levelling off far above the floor: a model does not forget one bad step in
a hundred good ones. An exercise asks where the damage is kept. (The two
values of $\beta_2$ come from two different training runs, so this compares
two models and is not a paired difference. Its direction agrees with the
computation.)

Repeated n-grams cost more the more sequences carry them. One sequence of
64 cannot be detected: its peak, 0.005 nats, is below twice the floor.
Eight sequences give a peak of 0.03 and sixty-four a peak of 0.11, and the
summed excess grows in the same order. A single degenerate document in a
batch is harmless. A batch full of them is not.

The state matters as well. The same batch of eight sequences has its
largest effect on the state at step 250, a smaller one at step 76 and the
smallest at the end of the stable phase. The last is also the only row in
which the run recovers within the window, after 23 steps. The early row
should be read with reserve, since the ordinary batch at its step happened
to be a gradient event of its own.

Now the numbers with clipping. Clipping reduced the summed excess in every
row that had a real excess, by a factor of two to six at
$\beta_2 = 0.95$ and by a factor of about sixty for the random batch at
0.999. For the peak there is a natural prediction: clipping a gradient of
norm $n > 1$ to norm 1 should cut the damage by the factor $n$. The table
prints the norm relative to the median and not $n$ itself, so we quote the
factors from the recorded norms. At $\beta_2 = 0.999$ the prediction holds.
The gradient of the random batch was scaled down 24-fold and its peak falls
26-fold, and for the n-gram batch both factors are 1.8. At
$\beta_2 = 0.95$ it does not hold. The gradient of the random batch was
scaled down 14-fold and its peak falls fourfold. With sixty-four bad
sequences the factors are 17 and 1.7, and the peak of the batch with eight
bad sequences does not fall at all.

A likely reason is the computation above. With
$\beta_2 = 0.95$ a single step puts 5% of the squared bad gradient into the
second moment, which is enough for the denominator to follow the scale of
the gradient. The update then hardly depends on that scale, and scaling
the gradient down changes little. With 0.999 the fraction is 0.1%, the
denominator lags, and the update is proportional to the gradient that
clipping shrinks. We offer this as a reading of two or three rows per
setting; the experiment was not designed to test it.

The gradient norm before clipping, the one that the loop logs, shows every
bad batch but the smallest. It is more than 30 times the median for random
tokens and for sixty-four bad sequences, 2.5 to 5 times for eight, and
nothing unusual for one.

The replays also suggest a procedure, which
:numref:`tab_lm_inst_diagnosis` summarizes. When a loss departs from what
it should read, return to a saved state and replay the steps twice, once as
they were and once with the suspected batch replaced by another. If the
departure goes when the batch goes, the cause is the data, and the batch is
skipped. If it returns with ordinary batches, the cause is the state of the
model, and the remedies of this section apply. And if two replays of the
same batches differ from each other, the difference is the arithmetic of
the machine, which sets the floor for everything else. In our replays the
state changed the size of a spike, which was 13 times the floor from step
250 and 4 times from step 1,297. It never produced one. The failure that
needs no bad batch is the collapse that we saw on the grid.

:Three causes of a loss that departs from what it should read, how replays tell them apart, and the example measured in this section.
:label:`tab_lm_inst_diagnosis`

| Cause | Signature in replays | Measured here |
|---|---|---|
| bad data | the departure follows one batch and is absent when another batch takes its place | eight repeated-n-gram sequences in a batch of 64: a peak excess of 4 to 13 times the floor from three states |
| unstable state | the departure appears with ordinary batches, and a lower rate or a bound on the logit removes it | the baseline of the grid from $4 \times 10^{-3}$ on: an entropy below 0.1 nats with no bad batch, where QK-norm on the same batches does not collapse |
| numerics | two replays of one state with the same batches differ | up to 0.0025 nats on this GPU |

### The Repeated N-gram Filter

If bad batches are bad data, the cheapest remedy is to remove the data.
OLMo 2 drops every document that contains 32 or more consecutive
repetitions of an n-gram of 1 to 13 tokens, and reports fewer spikes as a
result, though not none :cite:`OLMo.2025`. How many of our training windows
would such a rule flag? We apply it to the windows of 1,024 tokens of the
small preset's training set.

```{.python .input #reference-model-olmo-2-s-repeated-n-gram-rule}
%%tab pytorch
flags = d2l.repeated_ngram_flags(train, T=1024, min_repeats=32, max_n=13)
k, n = len(flags.table), flags.windows
print(f"windows flagged by OLMo 2's rule: {k:,} of {n:,} ({k / n:.3%})")
if k:
    r = flags.table.iloc[0]
    print(f'example: n-gram of length {r["period"]} repeated '
          f'{r["repeats"]} times: {r["text"]}')
```

Six windows in a hundred thousand, and the example is a row of bullets,
which is formatting and not a degenerate document. The training set is
FineWeb-Edu as released, and the pipeline behind it has already applied the
repetition rules of :numref:`sec_lm_quality_filtering`, which leave this
rule next to nothing to find. The count also places our replays. With six
flagged windows in 97,656, a batch of 64 windows contains one of them about
once in 250 batches, and one bad sequence in a batch is the case that we
could not even detect. A batch with eight of them belongs to a corpus that
skipped such filtering.

We began with three questions about a log. :numref:`tab_lm_ref_log`
collects the answers: the columns that the log contained, what each read
while a run was healthy, and what it read in the failures that we produced.

:The columns of the training log, what each read in the healthy runs of this section, and what it read in the failures that were produced on purpose.
:label:`tab_lm_ref_log`

| Column | Healthy run | Failure and its cause |
|---|---|---|
| loss at the first step | $\ln V + d\sigma^2/2$, here 10.55 | off by more than 0.1: initialization or loss at fault |
| gradient norm before clipping | falls during warmup, then flat; never more than 3 times its recent median | one step at several to 30 times its median: a bad batch |
| update RMS per unit learning rate | a little below 0.229 for every matrix | half of that: $\epsilon$ as large as $\sqrt{\hat v}$ |
| largest attention logit | a few tens, not growing | hundreds and more within a few hundred steps: a rate too high for a model without a bound on the logit |
| smallest attention entropy | at the preset's rate 1.5 nats or more at the end of the stable phase; with QK-norm above 0.6 at every rate and step | below 0.1 nats: collapsed attention |
| validation loss | falls, and the decay adds a last 0.1 nats; differences of less than several seed spreads (0.012 nats) are noise | 1 to 3 nats behind the paired run, finite throughout: collapsed attention |
| MFU | flat, at a value that belongs to this model on this machine | dips that no other column shares: look at the machine |

One setting was never varied in any run that a GPU trained for this
section, healthy or collapsed: every matrix product was computed in
sixteen-bit floating point. The same GPUs also multiply in eight bits, and
newer ones in four. Whether a run survives that arithmetic, and what it
gains, is the next question.

## Summary

A pretraining run is read through its log, and most columns of a log have
a value that can be computed before the run starts: the parameter count,
the FLOPs per token and with them the MFU, the loss at initialization, the
size of an AdamW update when the gradient is noise. Our reference run, a
decoder with 138M parameters trained on 3.15B tokens, matched each
prediction and did nothing else of note; its checkpoints, weight averaging
and the decay were read against the seed spread of a small preset. Without
a bound on the attention logit the usable range of learning rates is
narrow. Beyond it attention collapses without a NaN or an error, so that
the loss shows only a run that learns slowly, while the attention entropy
and the largest logit show why. QK-norm and QK-clip remove the failure where
gradient clipping and a longer warmup do not, and since the largest logit
grows with model size, a rate tuned on a small model has less margin on a
large one. A single bad batch is a separate failure, against which a short
memory for the squared gradient, clipping and clean data help.

## Exercises

1. **The embedding in two counts.** The tied embedding enters
   :eqref:`eq_lm_ref_params` as $Vd$ parameters and
   :eqref:`eq_lm_ref_flops` as $6Vd$ FLOPs per token.
    1. Explain why the input lookup costs no FLOPs while the output layer
       costs $2Vd$ in the forward pass and $4Vd$ in the backward pass.
    1. How do $N$ and $F$ change if the two matrices are untied?
    1. For the reference model, which share of $F$ is the output layer at
       $T = 4{,}096$, and which at $T = 1{,}024$? What does this say about
       the cost of a larger vocabulary for a small model?

1. **The share of the decay.** A warmup-stable-decay schedule spends the
   last fraction $\delta$ of its steps on a linear decay to zero. Ignore
   the warmup.
    1. Show that the decay holds the fraction $\delta/(2-\delta)$ of the
       sum of all learning rates, about 8% for $\delta = 0.15$.
    1. In the reference run the decay lowered the validation loss by 0.11
       nats, as much as the 2,100 steps before it. Compare the loss gained
       per unit of summed learning rate in the two stretches. What does the
       comparison say about what the decay does?

1. **QK-clip on paper.** A head has largest logit $S > \tau$. QK-clip
   multiplies its query projection by $(\tau/S)^{\alpha}$ and its key
   projection by $(\tau/S)^{1-\alpha}$.
    1. Show that every logit of the head is multiplied by $\tau/S$ for any
       $\alpha$.
    1. What does the clip do to
       $\mathbf{W}_Q^\top\mathbf{W}_Q - \mathbf{W}_K^\top\mathbf{W}_K$ of
       the head? For which $\alpha$ does a head with
       $\mathbf{W}_Q^\top\mathbf{W}_Q = \mathbf{W}_K^\top\mathbf{W}_K$ keep
       this property?
    1. After the clip the largest logit on the monitored sequence is
       $\tau$. Does :eqref:`eq_lm_ref_logit_bound` now bound the logits of
       the next batch by $\tau$? Use your answer to explain the value 169
       in the grid's table.

1. **Adam after one large gradient.** Assume that the gradient of a
   coordinate at step $t$ is so large that the history of both moments is
   negligible, and that all later gradients are negligible.
    1. Derive the update $(1-\beta_1)/\sqrt{1-\beta_2}$ in units of the
       learning rate, and show that the bias correction of the second
       moment turns the 3.2 of $\beta_2 = 0.999$ into 1.6 at $t = 300$.
    1. Show that $k$ steps later the update is smaller by the factor
       $(\beta_1/\sqrt{\beta_2})^k$. After how many steps has it fallen
       below the noise value 0.229 for $\beta_2 = 0.95$, and for
       $\beta_2 = 0.999$ at $t = 300$?
    1. The measured excess loss lasts for more than 100 steps. Where is the
       damage stored, if not in the state of the optimizer?

1. **Update sizes away from the noise value.** Take the log of one seed of
   the small preset (the DataFrame `t1` above, or a run of your own: build
   the model with `d2l.PackedGPT.from_arch`, the stream with
   `d2l.PackedStream`, and call `pretrain` as the toy check does).
    1. Compute the update RMS per unit learning rate of every kind of
       module during warmup, in the stable phase and in the decay. Which
       modules are furthest from 0.229, and in which direction?
    1. In the plot of the reference run the embedding starts near 0.75. A
       gradient that stays the same from step to step gives an update of
       one learning rate. Explain why an update size close to 1 is to be
       expected in the first steps.
    1. Suppose that the gradients of a coordinate have mean zero, a fixed
       variance, and a correlation of $\rho^{k}$ between two steps that lie
       $k$ apart, with $-1 < \rho < 1$. Show that the update RMS is
       $\sqrt{(1-\beta_1)(1+\beta_1\rho)/((1+\beta_1)(1-\beta_1\rho))}$
       learning rates. Which $\rho$ would account for the 0.85 of the noise
       value that the key projection shows, and how could you measure
       $\rho$ in a run?

1. **Learning rate and the largest logit.** Take the measured column of
   the size-transfer table.
    1. By which factor does the largest logit at step 300 grow when the
       learning rate doubles?
    1. Suppose that under AdamW every entry of $\mathbf{W}_Q$ and
       $\mathbf{W}_K$ moves by a fixed multiple of the learning rate per
       step. Which factor would you expect? Name one effect that could
       make the measured factor larger.

1. **Weight decay at a high rate.** PyTorch's AdamW multiplies the weight
   decay by the learning rate, so the baseline at the top rate of the grid
   is decayed 32 times as strongly as at the preset's rate. Predict whether
   this helps or hurts against logit growth, given that decay pulls on
   $\mathbf{W}_Q$ and $\mathbf{W}_K$. Then train the baseline of the small
   preset at $3.2 \times 10^{-2}$ without gradient clipping, once with
   `wd=0.1` and once with `wd=0.1 / 32`, and compare the largest logit, the
   smallest entropy and the final loss.

1. **Four ways to finish a run.** Train the small preset with a full state
   saved at step 1,297, the end of its stable phase. From this state,
   finish the run with the preset's decay of 229 steps, with a decay twice
   as long, with an exponential moving average of the weights over the
   stable phase (:numref:`subsec_practice-weight-averaging`), and with the
   average of four checkpoints. Which differences in validation loss are
   several times the seed spread of 0.012 nats?

1. **A drift of the output logits.** The step function returns `log_z`,
   the mean $\ln Z$ of the output softmax. Train the small preset with
   QK-norm at a peak rate of $8 \times 10^{-3}$ for ten times its steps,
   once with `z_loss=1e-4` and once with `z_loss=0` (about two hours on one
   GPU). Ten times the steps are a billion tokens, so take them from the
   larger token set, `data='4b'`, or accept ten passes over the preset's
   100 million. Does $\ln Z$ drift apart in the two runs, and does the
   validation loss show a difference of several seed spreads?

1. **Muon on the small preset (open).** Replace AdamW by the Muon
   optimizer of :numref:`sec_muon` for the matrices of the small preset and
   tune the learning rate of both optimizers. How many steps does each need
   to reach the final loss of the AdamW runs in this section? Is the ratio
   consistent with the factor of 1.4 that
   :citet:`Wen.Hall.Ma.ea.2025` report for models of 0.1 billion
   parameters?

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §21.2]{.kicker}

A run read from its log, one predicted column at a time<br>**predicted log columns · MFU · seed spread · checkpoints and the ladder · attention-logit growth · QK-norm and QK-clip · bad batches**
:::
:::

::: {.slide title="A Long Run Is Read from Its Log"}
[The problem]{.kicker}

- A pretraining job occupies four GPUs for an evening and nobody watches it. Next morning a file with one row per step has to say whether the run went well.
- What should the log contain, what should each column read in a healthy run, and what does it show when the run is not healthy?

The worst moment of the reference run, and the same model at ten times the learning rate:

@!reference-model-opening

::: {.d2l-note .warn}
At ten times the rate the largest attention logit is three times the reference run's, and the mean loss of the next 200 steps is 1.8 nats lower. The loss curve shows a run that trains well. Only the logit column shows a regime that the reference run never enters.
:::
:::

::: {.slide title="Every Column of the Log Has a Predicted Value"}
[The idea]{.kicker}

A departure from the prediction is the part of a log worth reading, and every departure has a mechanism.

| Column | Predicted on paper | Measured |
|---|---|---|
| parameters $N$ | 138,440,448 | equal to the last parameter |
| training FLOPs per token $F$ | 1.51 GFLOP at 4,096 tokens | equal (matrix products) |
| loss at the first step | $\ln V + d\sigma^2/2 = 10.55$ | 10.53 |
| update RMS, in learning rates | 0.229 if the gradient is noise | 0.17 to 0.22 |
| largest attention logit | bounded by two weight norms | about 30, not growing |
:::

::: {.slide title="The Reference Model: 18 Blocks, Width 768, 4K Window"}
[The model]{.kicker}

- A decoder with RMSNorm, rotary positions, SwiGLU and grouped-query attention: 12 query heads of width 64 share 4 key-value heads; tied embedding of 32,768 tokens.
- `r2` is the reference run, 3.15B tokens. `t1` is the small preset, which trains in minutes and can be run with many seeds and at rates that ruin it.

@!reference-model-presets
:::

::: {.slide title="Parameters, Counted Term by Term"}
[First prediction]{.kicker}

$$N = L\left(2dHd_h + 2dH_{kv}d_h + 3df + 2d\right) + Vd + d$$

- Per block: query and output projections ($d \times Hd_h$), key and value projections ($d \times H_{kv}d_h$), three SwiGLU matrices ($d \times f$), two gain vectors. No biases.
- The tied embedding counts once: 18.2% of the model here, a quarter with GPT-2's 50,257 tokens.

@!reference-model-param-count
:::

::: {.slide title="FLOPs per Token: Matrices Plus Attention Scores"}
[Second prediction]{.kicker}

$$F = 6N_{\textrm{mm}} + 12LHd_hT$$

- $6N_{\textrm{mm}}$: a matrix weight costs 2 FLOPs per token forward and 4 backward. The embedding lookup is free; the output layer is the largest single product.
- $12LHd_hT$: scores and weighted sums over the full $T \times T$ matrix (the convention of PaLM). Counting the causal half would lower $F$ by more than a fifth.
- At $T = 4{,}096$ the attention scores are 45% of $F$.

@!reference-model-flops-check
:::

::: {.slide title="MFU: the Fraction of Peak Arithmetic a Run Uses"}
[Utilization]{.kicker}

$$\textrm{MFU} = \frac{(\textrm{tokens per second}) \cdot F}{(\textrm{number of GPUs}) \cdot P}$$

- $P$ is the peak arithmetic rate of one GPU in the number format of the run: 165 TFLOP/s for an RTX 4090 that multiplies in bf16.
- Same hardware, same code, two models. Small matrix products on short windows run far below peak, and the operations that $F$ leaves out take a larger share. MFU belongs to a model and a machine together.

| Run | Model and window | MFU |
|---|---|---|
| small preset, one GPU | 25M parameters, 1,024 tokens | 0.19 |
| reference run, four GPUs | 138M parameters, 4,096 tokens | 0.55 |
:::

::: {.slide title="The Loss at Initialization Is ln V + dσ²/2"}
[Third prediction]{.kicker}

- The output logits are inner products of a unit-RMS vector ($\|\mathbf{h}\|^2 = d$) with embedding rows drawn from $\mathcal{N}(0, \sigma^2)$: independent normal variables with variance $d\sigma^2$.
- The log of a sum of $V$ such exponentials is close to $\ln V + d\sigma^2/2$, and the target's logit is zero on average.
- With $\sigma = 0.02$ and $d = 768$: $10.40 + 0.15 = 10.55$.

@!reference-model-init-loss

::: {.d2l-note}
A first loss more than 0.1 nats from its prediction is a fault in the initialization or in the loss. One forward pass finds it.
:::
:::

::: {.slide title="Schedule: Warmup, Stable Phase, Decay"}
[The recipe]{.kicker}

300 steps of warmup, a peak of $6 \times 10^{-4}$, and a linear decay over the last 900 of 6,000 steps:

@-reference-model-wsd[2-9]

::: {.d2l-note}
AdamW with $\beta_2 = 0.95$ and weight decay on the 126 matrices only, gradient clipping at 1.0, z-loss $10^{-4}(\ln Z)^2$. The stable phase does not depend on the length of the run, so a decay can be branched from any state in it.
:::
:::

::: {.slide title="What the Loop Logs, and How Often"}
[The log]{.kicker}

| Column | Every | Purpose |
|---|---|---|
| loss, gradient norm *before* clipping, tokens/s, MFU | step | the clipped norm would hide growth |
| update RMS per kind of module, in learning rates | 50 steps | noise or signal |
| largest attention logit and attention entropy per block | 50 steps (10 in `r2`) | cause and effect of a collapse |
| mean $\ln Z$ of the output softmax | 50 steps (10 in `r2`) | drift of the output logits |
| validation loss | 250 steps | 2M held-out tokens |
| checkpoints and full states | chosen steps | resume, replay, branch |
:::

::: {.slide title="Two Checks of the Loop on a Toy Model"}
[Correctness]{.kicker}

- **Accumulation.** One micro-batch of 8 windows and four of 2 must give the same step: the loss is divided by the step's global count of valid targets.
- **Resume.** A job killed after writing its state at step 20 must continue on the same batches. A schedule that starts again at step zero is the classic silent failure.

@!reference-model-loop-checks

@!reference-model-loop-resume
:::

::: {.slide title="Three Seeds Give the Yardstick: 0.012 Nats"}
[Noise]{.kicker}

The small preset trained three times, each with its own initialization and data order:

@!reference-model-t1-runs

::: {.d2l-note .rule}
A difference is *resolved* when its 95% interval excludes zero. Without an interval, a difference that is not several seed spreads is noise. The larger models are held to this spread too, which is an assumption: their own spread is too expensive to measure.
:::
:::

::: {.slide title="The Reference Run: 3.8 Hours and No Event"}
[The run]{.kicker}

::: {.cols .vc}
::: {.col}
- 3.15B tokens on four RTX 4090s without a restart; validation loss 3.03, a little under one bit per byte; MFU 0.55.
- The gradient norm exceeds the clipping threshold only early: 2% of steps are clipped.
- The largest attention logit rises to a little over 40 in warmup and settles near 30. It does not grow.
- The worst event: a gradient norm 2.9 times its recent median, in warmup.
:::

::: {.col .fig}
@!reference-model-dashboard
:::
:::
:::

::: {.slide title="Adam's Update of Pure Noise: 0.229 Learning Rates"}
[Update size]{.kicker}

- Adam divides a running mean of the gradient by the root of a running mean of its square.
- If the gradient is noise (independent steps, mean zero), the denominator is its standard deviation, and the running mean has $(1-\beta_1)/(1+\beta_1)$ of its variance:

$$\textrm{update RMS} = \sqrt{\frac{1-\beta_1}{1+\beta_1}} = 0.229 \textrm{ learning rates for } \beta_1 = 0.9$$

- A gradient that stays the same from step to step gives 1 learning rate. The measured value says how consistent a module's gradient is from step to step.
:::

::: {.slide title="Every Matrix Sits Just Below the Noise Value" layout="tall-output"}
[Update size, measured]{.kicker}

@!reference-model-update-rms

::: {.d2l-note}
Stable phase: 0.83 to 0.94 of the noise value (value projection 0.73, still rising). In the decay the update per learning rate rises by 2 to 19%, and the absolute update halves with the learning rate.
:::
:::

::: {.slide title="Epsilon Headroom: Read √v Before Trusting 1e-8" layout="tall-output"}
[Adam's epsilon]{.kicker}

Adam divides by $\sqrt{\hat v} + \epsilon$. Where $\sqrt{\hat v}$ comes down to $\epsilon$, updates shrink and the loss curve does not say so.

@!reference-model-epsilon-headroom

::: {.d2l-note}
The medians are hundreds to thousands of times $10^{-8}$: safe here. An $\epsilon$ at the median, $5 \times 10^{-5}$, halves the update and costs 0.15 nats, which shows the mechanism at an exaggerated value.
:::
:::

::: {.slide title="On a Quiet Run an Alarm Rings Once in 20 Tries"}
[False alarms]{.kicker}

A series has *moved* when its 20-step mean leaves the line fitted to the 200 steps before by three standard errors. The test is applied at the boundaries of the schedule and at 20 quiet steps of the stable phase:

@!reference-model-lead-lag-table

::: {.d2l-note}
At the start of the decay nothing moves. At quiet steps every series rings once in 20 tries, as often as on white noise: know the false-alarm rate of an alarm before believing it. Which column warns first can only be asked of a run in trouble.
:::
:::

::: {.slide title="Loss and Accuracy Move Together on This Suite"}
[Checkpoints]{.kicker}

::: {.cols .vc}
::: {.col}
- Eleven checkpoints on five multiple-choice tasks with all items: HellaSwag 26% to 31% (chance 25%), ARC-Easy 34% to 46%, SciQ 40% to 69%.
- Winogrande stays within four points of chance, so its column is noise.
- The decay, steps 5,100 to 6,000, lowers the validation loss by 0.11 nats: nine times the seed spread.
:::

::: {.col .fig}
@!reference-model-checkpoint-evals[out=2]
:::
:::
:::

::: {.slide title="A Point on the Suite Is at the Limit of Resolution"}
[Adjacent checkpoints]{.kicker}

Is the checkpoint at step 6,000 better on the suite than the one at step 5,700? Both answer the same items, so the difference is tested by a paired bootstrap over items:

@!reference-model-adjacent

::: {.d2l-note}
The decay as a whole is resolved, and so is the stretch before it. The last 300 steps are not, although the loss says that they helped. Differences of about a point are at the limit of what five tasks can see.
:::
:::

::: {.slide title="Averaging Recovers Half of the Decay; No Selection Bias"}
[Averaging and selection]{.kicker}

- **Averaging** the weights of four stable-phase checkpoints removes part of the noise that a high learning rate leaves in them, without a further step:

@!reference-model-averaging

- **Selection.** The best of eleven checkpoints is a maximum of noisy scores. Chosen on half the items and scored on the other half, 200 times:

@!reference-model-selection-bias

::: {.d2l-note}
From 3.14 to 3.08 by averaging, to 3.03 by the decay. No measurable selection bias, because the best checkpoint is almost always the last: bias needs candidates that are nearly tied.
:::
:::

::: {.slide title="One Validation Loss Hides the Kind of Text"}
[Per-domain bits per byte]{.kicker}

::: {.cols .vc}
::: {.col}
- Validation documents grouped by the kind of site, plus a held-out book that is not from the corpus.
- The five web groups end near one bit per byte and improve in parallel, the decay included.
- The book costs about 1.7 bits per byte: text unlike the training data stays much harder.
:::

::: {.col .fig}
@!reference-model-domains
:::
:::
:::

::: {.slide title="The Ladder: Twelve Finished Points from Four Runs"}
[Branch points]{.kicker}

::: {.cols .vc}
::: {.col}
- A full state in the stable phase is a *branch point*: a decay of any length can start from it.
- Three smaller models (25M, 54M, 88M) at about 20 tokens per parameter, with branched decays at 10 and 5; the reference run likewise.
- Ordered by size and by budget; the smallest gap is 0.13 nats, more than ten times the seed spread.
- Every line ends with the bend of the decay: never compare a stable-phase loss with a finished one.
:::

::: {.col .fig}
@!reference-model-ladder
:::
:::
:::

::: {.slide title="Attention Logits Are Bounded Only by Weight Norms"}
[Instabilities]{.kicker}

$$s_{ij} = \frac{\mathbf{x}_i \mathbf{W}_Q \mathbf{W}_K^\top \mathbf{x}_j^\top}{\sqrt{d_h}}, \qquad |s_{ij}| \le \frac{g^2 d\,\|\mathbf{W}_Q\|_2\,\|\mathbf{W}_K\|_2}{\sqrt{d_h}}$$

- Width 256, head width 64, spectral norms 4 and 5: the bound is 640, and a softmax turns a gap of 640 into a weight ratio of $e^{640}$.
- QK-norm normalizes queries and keys: $|s_{ij}| \le \sqrt{d_h}\,\|\mathbf{g}_q\|_\infty\|\mathbf{g}_k\|_\infty$, whatever the weights.

@!reference-model-logit-bound
:::

::: {.slide title="Query and Key Weights Grow Together"}
[The mechanism]{.kicker}

- Smallest case: one query weight $a$, one key weight $b$, logit $s = ab$, and $G = \partial\ell/\partial s$. Gradient flow gives $\dot a = -Gb$ and $\dot b = -Ga$.
- Both squares change at the rate $-2Gab$, so $a^2 - b^2$ is conserved.
- $\dot s = -G\,(a^2 + b^2)$ with $a^2 + b^2 \ge 2|s|$: the larger the logit, the faster the same gradient moves it.
- For matrices, $\mathbf{W}_Q^\top\mathbf{W}_Q - \mathbf{W}_K^\top\mathbf{W}_K$ is conserved under gradient flow. AdamW breaks the law and keeps the feedback.

@!reference-model-conservation
:::

::: {.slide title="Four Remedies, and Rewinding When They Fail"}
[Remedies]{.kicker}

A run has *collapsed* when the mean attention entropy of some block is below 0.1 nats: its heads attend to single keys.

| Remedy | What it changes | Limit |
|---|---|---|
| QK-norm | normalizes queries and keys; the logit is bounded by construction | part of the architecture |
| QK-clip | after a step, scales a head's $\mathbf{W}_Q$ and $\mathbf{W}_K$ by $\sqrt{\tau/S}$ if its largest logit $S > \tau$ | sees a sample; no effect under QK-norm |
| softcap | $s \mapsto c\tanh(s/c)$ before the softmax | the raw logit grows; no gradient pulls it back |
| z-loss | penalizes $(\ln Z)^2$ of the output softmax | output logits, not attention |
| rewind | return to an earlier state and skip batches | after the failure |
:::

::: {.slide title="Without a Logit Bound, Collapse Begins near 4e-3"}
[The grid]{.kicker}

Small preset, full schedule: six rates, two seeds, six arms. Dotted: the loss of a bigram model, which has no blocks (left), and $\tau = 30$ (middle).

@!reference-model-stable-lr-plot

::: {.d2l-note .warn}
From $8 \times 10^{-3}$ the baseline ends 1 to 3 nats above its QK-norm pair with an entropy of zero, with or without gradient clipping. A warmup four times as long holds out one step of the grid longer and fails from $1.6 \times 10^{-2}$.
:::
:::

::: {.slide title="Sensitivity: 0.12 with QK-Norm, 1.14 Without"}
[The grid in numbers]{.kicker}

Learning-rate sensitivity: the mean over the grid of the final loss minus the best loss of the arm.

@!reference-model-stable-lr-arms

::: {.d2l-note .warn}
Gradient clipping (1.10) does not widen the range, and a warmup four times as long (0.90) widens it by one step of the grid. Neither bounds the logit. QK-norm is ahead at every rate tested; the reference model omits it only so that the instability can be studied.
:::
:::

::: {.slide title="A Collapse Shows in the Loss Only as Slow Learning"}
[Monitors]{.kicker}

::: {.cols .vc}
::: {.col}
- Seven of twelve baseline runs collapsed. All end with a finite loss, four of them above the bigram model (6.47). No run produced a NaN.
- The loss lies 0.1 nats above the QK-norm pair from step 51, but the same alarm rings at rates that never collapse.
- The entropy falls to about 0.2 nats within 100 steps and dips below 0.1 at step 360; the largest logit is more than ten times the pair's. These two columns are specific, though one arm lost its entropy and kept its loss.
:::

::: {.col .fig}
@!reference-model-who-moves-first-at-t1[out=2]
:::
:::
:::

::: {.slide title="The Largest Logit Grows with Model Size"}
[Size transfer]{.kicker}

::: {.cols .vc}
::: {.col}
- Four shapes with 12.6M to 113.3M parameters outside the embedding; 300 steps, four rates, two seeds.
- Lines fitted to the three smaller shapes; the prediction for the largest was stored before it ran.
- Slopes near 1. The held-out logits (open markers) lie inside all four 95% intervals, which are wide.
- A rate tuned on a small model has less margin on a large one.
:::

::: {.col .fig}
@!reference-model-the-largest-logit-and-model-size-2[out=2]
:::
:::
:::

::: {.slide title="Ten Times the Rate: Logit Tenfold, Loss Ahead"}
[Reference scale]{.kicker}

::: {.cols .vc}
::: {.col}
- 500 steps at $6 \times 10^{-3}$ with the reference recipe: no failure.
- The largest logit grows from 43 to about 400. The loss at step 500 is 3.97, ahead of the baseline's 4.18.
- QK-clip with $\tau = 50$ holds the logit between 50 and 70 at the same loss.
- 500 steps are not a run. The evidence for collapse is the grid.
:::

::: {.col .fig}
@!reference-model-ten-x
:::
:::
:::

::: {.slide title="One Bad Batch: Adam's Step Ignores Its Size"}
[Bad batches]{.kicker}

::: {.cols .vc}
::: {.col}
- After one gradient far above its history, Adam moves every coordinate by $(1-\beta_1)/\sqrt{1-\beta_2}$ learning rates: 0.45 at $\beta_2 = 0.95$, 3.2 at 0.999. An ordinary step is 0.23.
- Paired replays from one saved state, with and without the bad batch, give the excess loss. Replay floor: 0.0025 nats.
- Random tokens cost 0.6 nats at the peak ($\beta_2 = 0.95$) and 2 nats (0.999), and are not healed after 100 steps.
:::

::: {.col .fig .big}
@!reference-model-spike
:::
:::
:::

::: {.slide title="Bad Batches, Measured: Count, β2 and Clipping" layout="tall-output"}
[Bad batches, measured]{.kicker}

Each pair reads "without clipping / with clipping at 1.0".

@!reference-model-spike-table

::: {.d2l-note}
Repeated n-grams cost more the more sequences carry them; one of 64 cannot be detected. Clipping cuts the summed excess in every real case. Its cut of the peak matches the factor by which the gradient was scaled down at $\beta_2 = 0.999$ and falls short of it at 0.95.
:::
:::

::: {.slide title="Clean Data First, Then Diagnosis by Replay"}
[Bad batches, in practice]{.kicker}

OLMo 2 drops documents with 32 or more repetitions of an n-gram of 1 to 13 tokens. On the training windows of the small preset the rule finds one window in 16,000, so a batch of 64 holds a flagged window about once in 250 batches:

@!reference-model-olmo-2-s-repeated-n-gram-rule

When a loss departs, replay from a saved state, once as it was and once with the suspected batch replaced:

| Cause | Signature in replays | Measured |
|---|---|---|
| bad data | the departure goes when another batch takes its place | 8 n-gram sequences of 64: a peak of 4 to 13 times the floor |
| unstable state | the departure returns with ordinary batches | the grid's baseline from $4 \times 10^{-3}$: collapse with no bad batch |
| numerics | two replays of the same batches differ | up to 0.0025 nats on this GPU |
:::

::: {.slide title="What Each Column Read, Healthy and in Failure"}
[The log, read]{.kicker}

| Column | Healthy run | Failure and its cause |
|---|---|---|
| loss at the first step | $\ln V + d\sigma^2/2 = 10.55$ | off by more than 0.1: initialization or loss |
| gradient norm before clipping | flat after warmup, at most 3 times its recent median | several to 30 times the median at one step: a bad batch |
| update RMS, in learning rates | a little below 0.229 | half of that: $\epsilon$ as large as $\sqrt{\hat v}$ |
| largest attention logit | a few tens, not growing | hundreds and more: no bound on the logit at this rate |
| smallest attention entropy | 1.5 nats or more at the preset's rate | below 0.1 nats: collapsed attention |
| validation loss | the decay adds a last 0.1 nats | 1 to 3 nats behind its pair, finite throughout: collapse |
| MFU | flat for one model on one machine | dips that no other column shares: the machine |
:::

::: {.slide title="Check: Three Readings of a Log"}
[Check]{.kicker}

1. A new model with $V = 50{,}000$, $d = 1{,}024$ and $\sigma = 0.02$ reports a first loss of 11.9. Is it healthy?
2. In the stable phase a matrix shows an update RMS of 0.11 learning rates. What do you check?
3. The loss falls smoothly, and block 7 reads an attention entropy of 0.05 nats. What has happened?

::: {.d2l-note .fragment .fade-up}
**Answers.** (1) No: $\ln V + d\sigma^2/2 = 10.82 + 0.20 = 11.02$, and 11.9 is 0.9 nats off. (2) Half the noise value 0.229: read $\sqrt{\hat v}$ against $\epsilon$. (3) The attention of block 7 has collapsed, and the loss shows it only as slower learning: lower the rate or bound the logit with QK-norm or QK-clip.
:::
:::

::: {.slide title="Summary: Columns, Predictions, Failures"}
[Takeaways]{.kicker}

| Question | Answer |
|---|---|
| cost of the model | $N = 138{,}440{,}448$; $F = 6N_{\textrm{mm}} + 12LHd_hT$, 1.51 GFLOP; MFU 0.55 |
| yardstick for noise | seed spread 0.012 nats; resolved means the interval excludes zero |
| a healthy log | loss from 10.55; updates near 0.229 learning rates; logit about 30; no event |
| failure at high rates | logit growth and entropy collapse; in the loss only a run that learns slowly, and no NaN |
| remedies for attention | QK-norm or QK-clip; gradient clipping and a longer warmup do not bound the logit |
| one bad batch | $\beta_2 = 0.95$, clipping, the n-gram filter; replays to diagnose |
:::
