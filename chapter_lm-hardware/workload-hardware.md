# Training, Prefill and Decode Workloads
:label:`sec_lm_workload_hardware`

A language model meets a GPU in three ways. It is trained on it, it reads a
prompt on it, and it writes on it, one token at a time. We know something
about each. Training is large matrix products, and so is reading a prompt,
which :numref:`subsec_hw-two-workloads` called *prefill*: both run on the
compute roof, at the peak arithmetic rate of the chip. Writing, or *decode*,
for one user is limited by memory bandwidth, because every token reads every
weight. Batching helps. A chip has a *ridge point*, the number of FLOPs that
it can perform in the time it reads one byte, which is 164 for an RTX 4090.
:numref:`sec_perf_model` applied one weight matrix to a batch of tokens and
found that the product turns compute-bound between a batch of 128 and one
of 256, as the ridge point predicts. And :numref:`sec_lm_kernels` has just
shown how much care a kernel needs to reach the compute roof, and that all
of the care is in vain for a product with a single row.

A decoder multiplies one row per user. Is it enough, then, to collect 164
users and let the card run at its roof? Let us try the plan on Qwen3-8B and
one RTX 4090 of the box, the server with four such cards on which this
chapter measures (:numref:`fig_pcie_topology`). The problem is real: with
one user the arithmetic units have nothing to do for more than 99% of a
step. The cure fails all the same. With many users the card runs out of
memory long before the batch reaches the ridge, because every user brings a
cache that nobody else can share.

The idea of this section is that training, prefill and decode sit on
different sides of the ridge and fill memory in different ways, so each is
bound by a different number of the same datasheet. We first write down what
each workload asks of a chip. Decode then gets most of our attention,
because it is where the peak rate, the bandwidth and the capacity of a chip
interact. One formula for the time of a decode step yields the batch at
which decode would turn compute-bound, the context length beyond which it
never does, and a straight line that relates what a user sees to what a GPU
produces. Finally we do for whole workloads what the previous two sections
did for single operations: we measure them on the box and ask how far a
model built from a datasheet can be trusted.

```{.python .input #workload-hardware-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #workload-hardware-extras}
%%tab pytorch
import pandas as pd
```

The first cell takes the configuration of Qwen3-8B from the Hub, without its
weights, and two rows of the chip table of
:numref:`sec_lm_accelerator_design`: the RTX 4090 that we measure, and the
A100 PCIe card with 40 GB that stands beside it as a datasheet. It uses the
class `ServingModel`, which this section builds step by step. We call it
once ahead of its derivation, to see where we are heading.

```{.python .input #workload-hardware-opening}
%%tab pytorch
specs = d2l.chip_specs()
chip, a100 = specs.loc['RTX 4090'], specs.loc['A100 PCIe 40 GB']
cfg_8b, cfg_06b, cfg_moe = (d2l.hw_config(name) for name in (
    'Qwen/Qwen3-8B', 'Qwen/Qwen3-0.6B', 'Qwen/Qwen3-30B-A3B'))
m = d2l.ServingModel(cfg_8b, chip)
t_compute, t_memory, _ = m.decode_terms(b=1, L=2048)  # seconds
t_step = m.decode_step(b=1, L=2048)
print(f'Qwen3-8B weights in bf16: {m.weight_bytes() / 1e9:.1f} GB')
print(f'decode at b = 1, L = 2,048, datasheet bound: {t_step * 1e3:.1f} ms '
      f'per token ({1 / t_step:.0f} tokens/s)')
print(f'matrix units busy for {t_compute / t_step:.1%} of that step')
print(f'largest batch at L = 8,192 in 90% of {chip.mem_gb:.0f} GB: '
      f'b_max = {m.max_batch(8192)}')
```

In bf16 the weights occupy 16.4 GB of the card's 24 GB. By the datasheet, a
decode step for one user with 2,048 tokens of context takes at least 15.3
ms, which is 65 tokens per second, and the matrix units are busy for 0.6% of
it. With 8,192 tokens of context the largest batch that fits is four. The
chip is nearly idle at batch one and full long before batch 164. Which
number of the datasheet binds each workload, then?

## Requirements of the Three Workloads
:label:`subsec_lm_hw_cards`

Of each workload we ask three things: how many FLOPs a step needs, how many
bytes it moves, and how many bytes the chip must hold. Whichever of the
three meets a limit of the chip first is the number that binds the workload.
All three are counted from a model's configuration. Parameters follow from
the shapes of the matrices, and bytes follow from the parameters. This
subsection does the counting and answers the three questions for prefill and
training. Decode has the next subsection to itself.

<!-- Figure slot: fig_lm_hw_three_workloads: the requirements of the three workloads (FLOPs per step, bytes moved, bytes held) placed against the ridge -->

### Parameters and Bytes

We collect the counts in the class `ServingModel` and add methods to it as
we need them. An instance holds a configuration and one row of the chip
table. From the row it takes the peak rate $P$ in FLOP/s, the memory
bandwidth $\beta$ in bytes per second and the capacity $C$. Of the capacity
it uses the fraction $\mu = 0.9$, as :numref:`subsec_lm_hw_sweep_floor` did,
which leaves headroom for activations and for the allocator. The argument
`calib` will later replace the datasheet's rates by measured ones. The
remaining arguments are needed only at the very end.

```{.python .input #workload-hardware-serving-model}
%%tab pytorch
class ServingModel:  #@save
    """Time and memory of serving a dense Qwen3 or Qwen3-MoE configuration
    (or DeepSeek-V3's, with MLA and a shared expert) on n_chips identical
    chips (a chip_specs row): weights of dtype_bytes, KV entries of
    kv_bytes (or kv_bytes_override bytes per token), held kv_copies times
    (MLA's latent split over heads by tensor parallelism: on every chip),
    the fraction mem_util of memory usable. A calibration (hw_calibrate)
    replaces the datasheet's FLOP/s and bandwidth by measured ones."""
    def __init__(self, cfg, chip, calib=None, dtype_bytes=2, kv_bytes=2,
                 mem_util=0.9, kv_bytes_override=None, n_chips=1,
                 kv_copies=1):
        self.cfg, self.calib = d2l._hw_cfg(cfg), dict(calib or {})
        self.n_chips, self.kv_copies = n_chips, kv_copies
        self.dtype_bytes, self.kv_bytes = dtype_bytes, kv_bytes
        self.kv_override = kv_bytes_override
        P, beta = d2l.hw_rates(chip, calib, dtype_bytes)  # FLOP/s, byte/s
        self.P, self.beta = n_chips * P, n_chips * beta
        self.C = n_chips * chip.mem_gb * 1e9 * mem_util  # usable bytes
```

First the parameters. Each layer has four attention projections and a gated
MLP of three matrices. With grouped-query attention the keys and values have
fewer heads than the queries, 8 against 32 in Qwen3-8B. A mixture of experts
(:numref:`sec_moe`) replaces the MLP by $E$ smaller ones and a router that
sends each token to $K$ of them. `n_params` therefore returns two counts:
every parameter that the model holds, and the parameters that one token
uses. For a dense model the two agree. The branches for latent attention and
for shared experts serve an architecture that appears only in the last
comparison of this section.

```{.python .input #workload-hardware-n-params}
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def experts(self):
    """(E, K, d_ff of an expert, MoE layers); (1, 1, d_ff, 0) when dense."""
    c = self.cfg
    E = getattr(c, 'num_experts', 0) or 0
    if E <= 1:
        return 1, 1, c.intermediate_size, 0
    dense = set(getattr(c, 'mlp_only_layers', None) or [])
    n_moe = sum(1 for i in range(c.num_hidden_layers)
                if i not in dense and (i + 1) % c.decoder_sparse_step == 0)
    return E, c.num_experts_per_tok, c.moe_intermediate_size, n_moe

@d2l.add_to_class(ServingModel)  #@save
def n_params(self):
    """(total, active): every expert, or the K experts a token uses (and
    the shared experts every token uses)."""
    c, (E, K, f, n_moe) = self.cfg, self.experts()
    d, n_layers, d_h = c.hidden_size, c.num_hidden_layers, c.head_dim
    attn = 2 * d * d_h * (c.num_attention_heads + c.num_key_value_heads)
    norms = 2 * d_h + 2 * d  # query and key norms, two layer norms
    if d2l._hw_mla(c):  # MLA: queries, keys and values from latents
        attn, norms = d2l._hw_mla_params(c)
    S = getattr(c, 'n_shared_experts', 0) or 0  # used by every token
    embed = c.vocab_size * d * (1 if c.tie_word_embeddings else 2) + d
    base = (embed + n_layers * (attn + norms)
            + (n_layers - n_moe) * 3 * d * c.intermediate_size)
    return (base + n_moe * ((E + S) * 3 * d * f + d * E),
            base + n_moe * ((K + S) * 3 * d * f + d * E))
```

Next the bytes. Three numbers of a model matter here, and they are easily
confused: the bytes that the card must hold, the parameters that a token is
multiplied with, and the bytes that a step reads.

The card must hold every weight, `weight_bytes`. Qwen3-8B has 8.2 billion
parameters, which are 16.4 GB in bf16. A token is multiplied with fewer. The
input embedding is a table lookup, so `n_matmul` subtracts its 0.6 billion
parameters, and we write $N_\textrm{act}$ for the 7.6 billion that remain.
`n_body` also leaves out the output head, which a prefill needs for its last
position only. We write $N_\textrm{body}$ for this count, 6.95 billion for
Qwen3-8B. The bytes read have the cell after this one to themselves.

A fourth kind of byte belongs to the context and not to the model. The
key–value cache holds a key and a value for every layer, key–value head and
token (:numref:`subsec_kv-cache-memory`):
$k_\textrm{KV} = 2\, n_\textrm{layers} H_\textrm{kv}\, d_h\, b_\textrm{el}$
bytes per token for $H_\textrm{kv}$ heads of width $d_h$ at $b_\textrm{el}$
bytes per number. (That section wrote $L$ for the number of layers. In this
chapter $L$ is the context length in tokens.) Qwen3-8B has 36 layers and 8
key–value heads of width 128, so in bf16 one token occupies
$2 \cdot 36 \cdot 8 \cdot 128 \cdot 2 = 147{,}456$ bytes. This is the 144
KiB per token of :numref:`subsec_lm_hw_sweep_floor`.

```{.python .input #workload-hardware-bytes}
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def weight_bytes(self):
    return self.n_params()[0] * self.dtype_bytes

@d2l.add_to_class(ServingModel)  #@save
def kv_bytes_per_token(self):
    c, k = self.cfg, self.kv_override
    if k is None and d2l._hw_mla(c):  # a latent and a rotary key per layer
        k = (c.num_hidden_layers * (c.kv_lora_rank + c.qk_rope_head_dim)
             * self.kv_bytes)
    elif k is None:
        k = (2 * c.num_hidden_layers * c.num_key_value_heads * c.head_dim
             * self.kv_bytes)
    return k * self.kv_copies

@d2l.add_to_class(ServingModel)  #@save
def n_matmul(self):
    """N_act: active parameters less a separate input embedding table."""
    c = self.cfg
    lookup = 0 if c.tie_word_embeddings else c.vocab_size * c.hidden_size
    return self.n_params()[1] - lookup

@d2l.add_to_class(ServingModel)  #@save
def n_body(self):
    """N_act less the LM head: the matrix parameters of the layers."""
    return self.n_matmul() - self.cfg.vocab_size * self.cfg.hidden_size
```

The third number is the weight bytes that one decode step reads: every
weight except the embedding table for a dense model, which is 15.1 GB for
Qwen3-8B, and fewer for a mixture of experts, by an amount that depends on
the batch. We return to the `coverage` argument when we need it.

```{.python .input #workload-hardware-three-workloads-three-requirement-cards-1}
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def read_bytes(self, b, coverage=None):
    """Weight bytes one step of b tokens reads; coverage: the fraction of
    experts they touch (a number, a function of b, or None for uniform
    routing)."""
    c, (E, K, f, n_moe) = self.cfg, self.experts()
    lookup = 0 if c.tie_word_embeddings else c.vocab_size * c.hidden_size
    W = self.weight_bytes() - lookup * self.dtype_bytes
    if n_moe == 0:
        return W
    frac = coverage(b) if callable(coverage) else coverage
    if frac is None:
        frac = d2l.moe_expert_coverage(E, K, b) / E
    expert_bytes = 3 * c.hidden_size * f * self.dtype_bytes
    return W - n_moe * E * expert_bytes * (1 - frac)
```

### Prefill

Prefill runs a prompt of $n$ tokens through the model once and leaves behind
a cache and the logits of the last position. Each token is multiplied with
the matrices of every layer, the head runs once, and attention compares
every token with all earlier ones. For a model of width $d$ with a
vocabulary of $V$ tokens and $H$ query heads of width $d_h$, the FLOPs of a
prefill are

$$
F_\textrm{prefill}(n) \;=\; 2 N_\textrm{body}\, n
\;+\; 2\, n_\textrm{layers} H d_h\, n^2 \;+\; 2 V d.
$$

The first term is the matrix products of the layers. The second is
attention: the scores and the weighted sums of the values cost
$4 n^2 d_h$ FLOPs per head without a mask, and half of that when a causal
mask lets a kernel skip the masked half. The third term is the head.
Dividing by $P$ gives the time, since prefill sits on the compute roof: its
products have $n$ rows, so they perform about $n$ FLOPs per byte of weights,
far above the ridge for any prompt beyond a few hundred tokens.

The quadratic term is the famous one. When does it matter? The two terms
that depend on $n$ are equal at the *crossover prompt length*

$$
n_\times \;=\; \frac{N_\textrm{body}}{n_\textrm{layers} H d_h}.
$$

A wide model has many matrix parameters for each attention dimension, so its
crossover comes late. Qwen3-8B has 36 layers and 32 query heads of width
128, and $6.95 \cdot 10^9 / (36 \cdot 32 \cdot 128)$ is about 47,000 tokens.
Far below the crossover the time of a prefill grows nearly in proportion to
the prompt, and what a chip needs for it is FLOP/s. Bandwidth hardly enters.
This is the reasoning behind accelerators that pair their arithmetic with
GDDR memory in place of HBM for the compute-bound part of inference.
NVIDIA's announced Rubin CPX is such a part.

`prefill_time` takes the larger of the time of the FLOPs and the time to
read the weights once and write the cache. The second wins only for prompts
shorter than about the ridge point, where the products have too few rows.

```{.python .input #workload-hardware-prefill}
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def prefill_time(self, n, b=1):
    """Seconds to prefill b prompts of n tokens up to the last position's
    logits: the larger of the FLOP time and the time to read the weights
    and write the cache."""
    c = self.cfg
    head = self.n_matmul() - self.n_body()  # V d, run on the last position
    attn = 2 * c.num_hidden_layers * c.num_attention_heads * c.head_dim * n**2
    flops = b * (2 * self.n_body() * n + 2 * head + attn)
    nbytes = self.read_bytes(b * n) + b * n * self.kv_bytes_per_token()
    return max(flops / self.P, nbytes / self.beta) + self.launch()

@d2l.add_to_class(ServingModel)  #@save
def prefill_crossover(self):
    """Prompt length at which attention FLOPs equal the FLOPs of the
    layers' matrix products."""
    c = self.cfg
    return self.n_body() / (c.num_hidden_layers * c.num_attention_heads
                            * c.head_dim)
```

### Training

Training needs every number of the chip at once, and one that is not on the
chip.

The FLOPs are familiar: about $6N$ per token for $N$ matrix parameters,
$2N$ in the forward and $4N$ in the backward pass
(:numref:`sec_scaling-laws`), plus attention. We take the count from
`flops_per_token` of :numref:`sec_lm_reference_model`, with causal attention
counted at half, and correct it in two places for what our benchmark runs:
an untied input embedding is a lookup, and the chunked loss computes the
forward pass of the head twice.

The state is counted per parameter. Weights, gradients and both moments of
AdamW in bf16 take 8 bytes. The mixed recipe keeps the weights and gradients
in bf16 and adds master weights and both moments in fp32, which makes
$2 + 2 + 4 + 4 + 4 = 16$ bytes per parameter
:cite:`Rajbhandari.Rasley.Ruwase.ea.2020`. (:numref:`subsec_mp-anatomy`
counted 18, because its recipe keeps the gradients in fp32 as well.) The two
are different algorithms. A bf16 weight cannot absorb an update much smaller
than a hundredth of its own size, and the master copy exists to keep such
updates (:numref:`sec_numerics`). On top of the state come the activations
that the forward pass keeps for the backward pass.

The memory traffic is the part that a count of FLOPs misses. After the
backward pass the optimizer of the pure recipe reads every weight, gradient
and moment and writes three of the four back, 14 bytes per parameter. The
mixed recipe moves 28. The update is elementwise, so it runs at the
bandwidth $\beta$ and gains nothing from the tensor cores. Our benchmark
below times the pure recipe, the cheaper of the two.

A second stream of bytes is easy to overlook. The loss works on logits in
fp32, of which Qwen3 has $V = 151{,}936$ per token. The head computes them,
the backward pass computes them a second time, and the softmax and its
gradient pass over them again. By our count each logit is read or written
about ten times. That is some 40 bytes per logit, 6 MB per token and 12 GB
for a step of 2,048 tokens, three quarters of what the weights of the whole
model occupy. This is a count and not a measurement. When we timed the loss
by itself during the build, it moved more bytes than the count says, and the
fits below change little when the constant is raised. The model keeps the
count.

The number that is not on the chip is the network. Once the state is spread
over several chips, every step also exchanges the gradients, $2N$ bytes in
bf16, which an all-reduce moves about twice for every replica, over the
links that the second half of this chapter examines.

`TrainStepModel` adds up the times of a step on one chip: the FLOPs at $P$,
the traffic of the optimizer and of the loss at $\beta$, and the launches,
to which we come below.

```{.python .input #workload-hardware-train-model}
%%tab pytorch
class TrainStepModel:  #@save
    """Seconds per training step on one chip: forward and backward at its
    FLOP/s, then one AdamW pass over the state at its bandwidth. Recipe
    'bf16_pure' keeps weights, gradients and both moments in bf16;
    'mixed16' adds fp32 master weights and fp32 moments."""
    state = {'bf16_pure': 8, 'mixed16': 16}  # bytes held per parameter
    traffic = {'bf16_pure': 14, 'mixed16': 28}  # bytes AdamW moves per one
    loss_bytes = 40  # per logit: about ten fp32 passes over the logits

    def __init__(self, cfg, chip, calib=None, recipe='bf16_pure'):
        self.cfg, self.chip, self.recipe = d2l._hw_cfg(cfg), chip, recipe
        self.serving = d2l.ServingModel(cfg, chip, calib)  # counts, rates
        self.N = self.serving.n_params()[0]

    def flops_per_token(self, s):
        """Chapter 21's count, less an untied input embedding (a lookup)
        plus the head's forward again (chunked_lm_loss recomputes it)."""
        c = self.cfg
        head = c.vocab_size * c.hidden_size
        lookup = 0 if c.tie_word_embeddings else head
        return (d2l.flops_per_token(c, T=s, causal_half=True)
                - 6 * lookup + 2 * head)
```

The method `mfu` reports *model FLOPs utilization* (MFU): the FLOPs that the
count assigns to the tokens processed in a second, divided by the peak rate
of the chip. Two conventions hide in that sentence. Our numerator counts
causal attention at half, where the previous chapter's printed MFU counts it
in full. Our denominator is the bf16 peak of the datasheet, not the rate
that the card was measured to reach. Whoever quotes an MFU should name both.

```{.python .input #workload-hardware-train-step}
%%tab pytorch
@d2l.add_to_class(TrainStepModel)  #@save
def step_time(self, b, s, ckpt=False):
    """b sequences of s tokens; ckpt recomputes the forward pass."""
    m = self.serving
    flops = self.flops_per_token(s) * b * s * (4 / 3 if ckpt else 1)
    logits = self.cfg.vocab_size * b * s  # each one moved in fp32 by the loss
    return (flops / m.P + (self.traffic[self.recipe] * self.N
                           + self.loss_bytes * logits) / m.beta
            + m.launch(passes=3))  # forward, and backward twice its kernels

@d2l.add_to_class(TrainStepModel)  #@save
def mfu(self, tokens_per_s, s):
    """Model FLOPs utilization against the datasheet's bf16 peak."""
    return d2l.mfu(tokens_per_s, self.cfg, self.chip.p16_tflops * 1e12,
                   T=s, causal_half=True)
```

### Qwen3-8B on Two Chips

We can now answer the three questions for Qwen3-8B on the two chips. The
A100 column, like every number for the A100 in this section, is computed
from a quoted datasheet. Nothing in it was measured.

```{.python .input #workload-hardware-cards}
%%tab pytorch
s, n, L = 4096, 2048, 2048  # training sequence, prompt, decode context
cards = {}
for name, c in (('RTX 4090, datasheet', chip),
                ('A100 PCIe, datasheet', a100)):
    train, serve = d2l.TrainStepModel(cfg_8b, c), d2l.ServingModel(cfg_8b, c)
    state = {r: k * train.N / 1e9 for r, k in train.state.items()}  # GB
    cards[name] = {
        'train: GFLOP per token': train.flops_per_token(s) / 1e9,
        'train: state, pure bf16 (GB)': state['bf16_pure'],
        'train: state, mixed (GB)': state['mixed16'],
        'memory of the chip (GB)': c.mem_gb,
        'prefill: crossover n': serve.prefill_crossover(),
        f'prefill: {n:,} tokens (ms)': serve.prefill_time(n) * 1e3,
        'decode: k_KV (KiB per token)': serve.kv_bytes_per_token() / 2**10,
        f'decode: b = 1, L = {L:,} (ms)': serve.decode_step(1, L) * 1e3}
d2l.show_table(pd.DataFrame(cards))
```

Let us read the table one workload at a time. A training token costs 50
GFLOP at sequences of 4,096 tokens, and the state is 65.5 GB in pure bf16
and 131 GB in the mixed recipe. It fits neither card, by a factor of 1.6 at
best and more than 5 at worst. For training a model of this size, capacity
is the first number to check, and no amount of FLOP/s makes up for it. This
is also why our training measurements below keep the full width of the model
and only a few of its 36 layers.

Prefill holds little beyond the weights and reads them once, and what it
needs is $P$. The crossover prompt length is the 47,000 tokens that we
computed by hand, so for a prompt of a few thousand tokens attention adds a
few percent and the time is nearly proportional to the prompt. A prompt of
2,048 tokens takes at least 180 ms on the RTX 4090 and 95 ms on the A100, in
the ratio of their bf16 peaks, 165 and 312 TFLOP/s.

Decode at batch one does almost no arithmetic. It holds the weights and 144
KiB for every token of context, and it reads all of that at every step, so
its number is $\beta$: at least 15.3 ms against 9.9 ms, in the ratio of the
two bandwidths. One chip has three datasheet numbers, and each workload
reads a different one.

## The Decode Step
:label:`subsec_lm_hw_decode_step`

Decode has two regimes and a wall, and one formula contains all three. Let
us derive it from the simplest assumption that could be right: a step takes
as long as the slower of its arithmetic and its memory traffic.

A step serves $b$ sequences, each with $L$ tokens of context, and produces
one new token for each of them. (We write $b$ for the batch, which
:numref:`sec_perf_model` called $B$.) The arithmetic is $b$ tokens times the
matrix parameters, $2 N_\textrm{act}\, b$ FLOPs. The memory traffic is what
:numref:`subsec_lm_hw_sweep_floor` counted: the weights once, $W$ bytes
whatever the batch, and for each sequence its own cache of
$L k_\textrm{KV}$ bytes. And the bytes that are read must also fit, in the
usable part $\mu C$ of memory:

$$
t(b, L) \;=\; \max\left(\frac{2 N_\textrm{act}\, b}{P},\;
\frac{W + b L k_\textrm{KV}}{\beta}\right)
\quad\textrm{subject to}\quad W + b L k_\textrm{KV} \;\le\; \mu C.
$$
:eqlabel:`eq_lm_hw_decode_step`

The first argument of the maximum is the compute regime, the second is the
bandwidth regime, and the constraint is the wall. One simplification hides
in the notation. The formula writes $W$ twice, although a step of Qwen3-8B
reads 15.1 GB and the card holds 16.4 GB. The difference is the embedding
table of 1.2 GB, and the code keeps the two apart. At $b = 1$ the arithmetic
is negligible and the formula reduces to the single-stream bound of
:numref:`subsec_hw-two-workloads`, the bytes per token divided by $\beta$.
The formula is worth remembering, since later chapters build on it.
:citet:`Yuan.Shang.Zhou.ea.2024` survey the same roofline view of inference
across many models and chips.

The formula leaves out the arithmetic of attention itself, and it may. Let
$g$ be the number of query heads that share one key–value head. Each cached
number meets each of these $g$ heads in one multiplication and one addition,
so attention performs $2g$ FLOPs for every cached number and
$2g / b_\textrm{el}$ for every byte of cache that the step reads. For
Qwen3-8B, with $g = 4$ and two bytes per number, this is 4 FLOPs per byte,
against a ridge of 164. Attention's time is the time of its reads, which the
second term already counts.

The formula also takes a common phrase apart. "Decode is memory-bound" is
true, and it means two different things. At a small batch the memory in
question is the weights, and batching shares them, since one read serves
every sequence. At a long context it is the caches, and batching shares
nothing (:numref:`subsec_kv-cache-batching`). The first kind of memory-bound
decode gets cheaper per token with every user who joins. The second does
not.

The names `eta_kv` and `launch` in the next cell belong to the calibration
further down. Until then they are one and zero.

```{.python .input #workload-hardware-decode-step}
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def decode_terms(self, b, L, coverage=None):
    """Seconds of one decode step of b sequences at context L: matrix
    products, memory reads (weights, then every sequence's cache), and the
    launch term of a calibrated chip."""
    t_compute = 2 * self.n_matmul() * b / self.P
    eta_kv = self.calib.get('eta_kv', 1.0)  # fitted cache-read efficiency
    t_memory = (self.read_bytes(b, coverage) / self.beta
                + b * L * self.kv_bytes_per_token() / (eta_kv * self.beta))
    return t_compute, t_memory, self.launch()

@d2l.add_to_class(ServingModel)  #@save
def decode_step(self, b, L, coverage=None):
    t_compute, t_memory, t_launch = self.decode_terms(b, L, coverage)
    return float(np.maximum(t_compute, t_memory)) + t_launch  # NaN stays

@d2l.add_to_class(ServingModel)  #@save
def max_batch(self, L):
    """Largest b whose weights and caches fit (derivation D2)."""
    free = self.C - self.weight_bytes()
    return max(0, int(free // (L * self.kv_bytes_per_token())))
```

### Batch and Context Limits

At which batch does a step turn compute-bound? We set the two arguments of
the maximum equal and solve for $b$. With the ridge point $R = P / \beta$
this gives

$$
b^* \;=\; \frac{W}{2 N_\textrm{act} / R \;-\; L k_\textrm{KV}}.
$$
:eqlabel:`eq_lm_hw_b_star`

It is instructive to read the denominator as a budget. $2 N_\textrm{act} / R$
is the number of bytes that memory delivers in the time that the matrix
units spend on one token. Every sequence in the batch contributes this many
bytes of reading time and uses $L k_\textrm{KV}$ of them on its own cache.
What is left over goes toward the weights, and $b^*$ is the number of
sequences whose leftovers add up to $W$.

Take no context at all, $L = 0$, and bf16 weights. The step reads two bytes
for each of the $N_\textrm{act}$ parameters, so $W = 2 N_\textrm{act}$ and
$b^* = R$. The batch at which decode turns compute-bound is the ridge point,
counted in sequences. :numref:`sec_perf_model` found this turn for one
matrix, between a batch of 128 and one of 256, and it now holds for a whole
model. With enough context, on the other hand, nothing is left over. Beyond
the critical context

$$
L_\textrm{crit} \;=\; \frac{2 N_\textrm{act}}{R\, k_\textrm{KV}}
$$
:eqlabel:`eq_lm_hw_l_crit`

every sequence brings more cache than its arithmetic covers, and no batch,
however large, makes the step compute-bound.

For Qwen3-8B on the RTX 4090 the case is small enough to compute by hand. A
step reads 15.1 GB of weights, so the budget is 15.1 GB divided by 164,
which is 92 MB per sequence, and one token of context uses 144 KiB of it.
The budget is spent after about 630 tokens.

`L_crit` and `b_star` compute the two quantities, and `max_batch` above gave
the wall. Since $L_\textrm{crit}$ is inversely proportional to
$k_\textrm{KV}$, a cache a tenth the size moves it tenfold, which is one of
the reasons for the cache compression of :numref:`sec_kv-cache-reduction`.

```{.python .input #workload-hardware-b-star}
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def L_crit(self):
    """Context beyond which no batch makes decode compute-bound."""
    k = self.kv_bytes_per_token() / self.calib.get('eta_kv', 1.0)
    return 2 * self.n_matmul() / (self.P / self.beta * k)

@d2l.add_to_class(ServingModel)  #@save
def b_star(self, L):
    """Batch at which decode turns compute-bound (inf beyond L_crit)."""
    k = self.kv_bytes_per_token() / self.calib.get('eta_kv', 1.0)
    slack = 2 * self.n_matmul() / (self.P / self.beta) - L * k
    return self.read_bytes(1) / slack if slack > 0 else math.inf
```

The next cell evaluates the limits for Qwen3-8B on both chips and for
Qwen3-0.6B, a model with 1.2 GB of weights, on the RTX 4090.

```{.python .input #workload-hardware-decode-limits}
%%tab pytorch
contexts = (512, 2048, 8192)
models = {'8B, RTX 4090': (cfg_8b, chip), '8B, A100 PCIe': (cfg_8b, a100),
          '0.6B, RTX 4090': (cfg_06b, chip)}
limits = {}
for name, (cfg, c) in models.items():
    sm = d2l.ServingModel(cfg, c)
    limits[name] = {'ridge R (FLOP/byte)': sm.P / sm.beta,
                    'L_crit (tokens)': sm.L_crit(),
                    'L_crit, embedding counted':
                        sm.L_crit() * sm.n_params()[1] / sm.n_matmul(),
                    'b* at L = 0': sm.b_star(0),
                    'b* at L = 512': sm.b_star(512)}
    for L in contexts:
        limits[name][f'b_max at L = {L:,}'] = sm.max_batch(L)
    assert all(sm.max_batch(L) < sm.b_star(L) for L in contexts)  # W3
print('from the datasheets (b* infinite: none)')
d2l.show_table(pd.DataFrame(limits).replace(math.inf, 'none'), digits=0)
```

The first row is the ridge point of each chip, and the fourth row repeats
it: at $L = 0$, $b^*$ equals $R$, as derived. $L_\textrm{crit}$ is 626
tokens for Qwen3-8B on the RTX 4090 and 512 tokens by the datasheet of the
A100. The row below counts the embedding table among the multiplied
parameters, as one does when the parameter count comes from a model card;
the answer moves by less than a tenth. For Qwen3-0.6B the critical context
is 63 tokens. The small model has a fourteenth of the weights and more than
three quarters of the cache per token, 112 KiB, so its budget is spent after
one paragraph of text.

Now compare $b^*$ with the wall. At 512 tokens of context the RTX 4090 would
turn compute-bound at a batch of 898, and it holds 69. At 2,048 tokens no
such batch exists and the card holds 17. At 8,192 tokens it holds 4. The
cell asserts that the wall comes first at every context of the table, on
both chips and for both models. If one result of this section is to be
remembered, it is this one. At the context lengths that a conversation or a
document produces, decode never reaches the compute roof. It is bound by
bandwidth until it is stopped by capacity.

The result has two conditions, and each is a way out. The formula assumes
one new token for each sequence in a step. A step that verifies several
drafted tokens at once does more arithmetic for the same bytes, which a
later chapter exploits. And it assumes a cache of this size: a smaller cache
per token moves both $L_\textrm{crit}$ and the wall.

### Mixtures of Experts
:label:`subsec_lm_hw_moe_bytes`

The three numbers that we kept apart in the first subsection were nearly
one number for a dense model: 8.2 billion parameters held, 7.6 billion
multiplied, and two bytes read for each of the latter. A mixture of experts
pulls them apart, and that is its purpose. All experts must be held, so the
total parameters set the capacity. A token is multiplied with $K$ experts
only, so the active parameters set the FLOPs (:numref:`sec_moe`). The bytes
of a step fall between the two, at a place that depends on the batch,
because different tokens choose different experts.

Let us start from a particularly simple router and check it against a real
one afterwards. Suppose each of $b$ tokens picks its $K$ experts out of $E$
uniformly at random and independently of the others. One token misses a
given expert with probability $1 - K/E$, and all of them miss it with
probability $(1 - K/E)^b$. The expected number of experts that the step
reads in a layer is therefore

$$
E \left(1 - (1 - K/E)^b\right).
$$

Qwen3-30B-A3B has $E = 128$ and $K = 8$. One token touches 8 experts, 11
tokens touch half of them, and 64 tokens touch all but two. The sparsity
that makes a single stream fast is used up by a modest batch.

```{.python .input #workload-hardware-moe-coverage}
%%tab pytorch
def moe_expert_coverage(E, K, b):  #@save
    """Expected number of distinct experts that b tokens touch when each
    picks K of E uniformly (and independently of the others)."""
    return E * (1 - (1 - K / E)**b)
```

Real routers are not uniform, so we recorded one. The router of
Qwen3-30B-A3B, a model of 48 layers, read 1,536 documents from the
validation split of FineWeb-Edu, the corpus of :numref:`chap_lm_data`, and
64 windows of the source code among the held-out texts of
:numref:`sec_lm_scoring`, each cut to 256 tokens. For every sequence and
layer we keep the eight experts chosen at the last position, the position
that a decode step computes. The coverage at batch $b$ is the number of
distinct experts in the union of $b$ sequences drawn at random, averaged
over the layers; the band in the plot spans 5 to 95% of 200 draws. The model
has 61 GB of weights and ran split layer by layer over the four cards of the
box, so the cell loads the recorded result and runs nothing.

```{.python .input #workload-hardware-moe}
%%tab pytorch
cov = d2l.hw_moe_coverage('box')
d2l.plot_coverage(cov, d2l.moe_expert_coverage)
```

The measured router touches fewer experts than the formula at every batch
above one. A batch of 8 prose sequences touches 0.8 of the uniform count and
a batch of 8 code sequences 0.65; at 64 the ratios are about 0.7 and 0.6.
Sequences of one kind of text share experts, code more than prose, and the
gap does not close at the largest batches that we drew.

How many bytes is that? The next cell evaluates `read_bytes` and the step
time for Qwen3-30B-A3B at 2,048 tokens of context, with the uniform formula
and with the measured coverage of prose. The times are not measurements.
They apply the datasheet bandwidth of one RTX 4090 to the bytes read, as if
the card had room for 61 GB, which it has not.

```{.python .input #workload-hardware-moe-bytes}
%%tab pytorch
moe = d2l.ServingModel(cfg_moe, chip)
L = 2048
rows = {}
for b in (1, 8, 64):
    rows[b] = dict(uniform_gb=moe.read_bytes(b) / 1e9,
                   measured_gb=moe.read_bytes(b, cov.coverage) / 1e9,
                   uniform_ms=moe.decode_step(b, L) * 1e3,
                   measured_ms=moe.decode_step(b, L, cov.coverage) * 1e3)
table = pd.DataFrame(rows).T.dropna(axis=1)  # measured: NaN while pending
d2l.show_table(table.rename_axis('b'), headers={
    'uniform_gb': 'GB, uniform', 'measured_gb': 'GB, measured',
    'uniform_ms': 'ms, uniform', 'measured_ms': 'ms, measured'})
```

One stream reads 6.1 GB of the 61 GB. That is less than half of what the
dense Qwen3-8B reads per token, in a model nearly four times its size, and
the predicted step is 6.2 ms where the dense model needed 15.3. At a batch
of 8 the step reads 21 GB where uniform routing would read 26, and at 64 it
reads 42 GB where the formula says 60, which is nearly everything. There the
real router saves about a quarter of the step, 55 against 72 ms. A mixture
of experts thus needs three numbers where a dense model needs one:
its total parameters for capacity, its active parameters for FLOPs, and its
coverage at the batch in question for bytes. Exercise
:exref:`ex_lm_hw_work-moe-limits` derives the limits that follow.

## Calibration and Measurement
:label:`subsec_lm_hw_calibrate`

So far every number came from a datasheet and a configuration. Is any of it
right? We now measure the three workloads on one card of the box and
compare. The protocol is that of :numref:`subsec_lm_hw_measure`: medians of
repeated timings taken on the GPU, tables from a recorded run, and under
each table a live check that repeats a few points on your GPU and from which
we draw no conclusion.

The first step replaces the datasheet's $P$ and $\beta$ by what this card
delivers. `hw_calibrate` reads three numbers from the microbenchmarks of the
previous two sections. $P_\textrm{eff}$ is the fastest bf16 product in the
shape sweep of :numref:`subsec_lm_hw_gemm_shapes`. $\beta_\textrm{eff}$ is
the rate of the largest copy among the bandwidth measurements of
:numref:`subsec_lm_hw_measure`, with read and write both counted.
$\alpha_k$ is the fixed cost of one kernel inside a CUDA graph: the
intercept of the line $t(s) = \alpha + s / \beta$ of
:numref:`subsec_hw-bytes`, fitted by least squares to the copy times against
their sizes.

```{.python .input #workload-hardware-hw-calibrate}
%%tab pytorch
def hw_calibrate(device=None, log=None):  #@save
    """The chip as measured: P_eff_bf16 (FLOP/s), beta_eff (byte/s),
    alpha_k (seconds per kernel in a CUDA graph), the GPU, and the
    all-reduce's alpha_ar and beta_ar (None until 22.5's fit is committed).
    From log, the box-microbench tables, or measured now on device (about
    half a minute); None without a GPU or a committed log."""
    tables = d2l._calib_tables(log, device)  # copies by size, bf16 products
    if tables is None:
        return None
    copy, bf16_tflops, gpu = tables
    alpha_k, _, _ = d2l.fit_alpha_beta(2 * copy.bytes, copy.ms / 1e3)
    return dict(P_eff_bf16=bf16_tflops.max() * 1e12,  # the best product
                beta_eff=copy.gbs.iloc[-1] * 1e9,  # the largest copy
                alpha_k=alpha_k,  # the intercept: one kernel's fixed cost
                gpu=gpu, **d2l._calib_allreduce())  # None before 22.5
```

```{.python .input #workload-hardware-calibrate}
%%tab pytorch
calib = d2l.hw_calibrate(log=d2l.hw_box_log('box-microbench'))
d2l.show_calib(calib, chip, live=d2l.hw_calibrate())
```

The best product runs at 172 TFLOP/s, 4% above the datasheet. This is no
error of measurement. A datasheet peak is a rate at one clock, and during
the shape sweep the card chose clocks above the datasheet's 2.52 GHz. The
160 TFLOP/s of :numref:`sec_lm_accelerator_design` belong to another
product, the one with 8,192 rows and columns. A large copy moves about 920
GB/s, 91% of the datasheet, and a kernel in a CUDA graph costs 0.8 µs before
it has moved a byte. (The line about the all-reduce is for the second half
of the chapter.)

### Three Benchmarks

Each workload gets a benchmark of a dozen lines. All three build the model
from its configuration with random weights, so nothing is downloaded, and
all three return a median and a median absolute deviation in milliseconds.

The decode benchmark times one step, in which each of $b$ sequences attends
with one new token over a cache of $L$ tokens. The cache is preallocated and
full, so the step reads every cached byte once, and the step is replayed
from a CUDA graph, so no Python runs between its kernels. One detail
deserves a warning if you measure your own machine. Given a mask, the
default attention path of the Transformers library copies each cached key
and value once for every query head of its group, four times for Qwen3-8B.
No serving kernel does that, and the harness avoids the path.

```{.python .input #workload-hardware-decode-bench}
%%tab pytorch
def hw_decode_bench(model, b, L, steps=64):  #@save
    """Milliseconds per decode step of b sequences at context L: median
    and MAD over steps replays of one CUDA graph."""
    token = torch.randint(model.config.vocab_size, (b, 1), device='cuda')
    with torch.inference_mode():
        cache, refill = d2l.hw_static_cache(model, b, L)
        position = torch.tensor([L], device='cuda')

        def step():  # the cache holds L tokens again: every replay is alike
            refill()
            model(token, past_key_values=cache, cache_position=position,
                  logits_to_keep=1)
        times = d2l._hw_time(step, steps, max_inner=1)  # events, graph
    ms, mad = d2l._hw_stats(times)  # median and MAD
    return dict(ms=ms, mad=mad)
```

The prefill benchmark runs one prompt of random tokens through the forward
pass and keeps the logits of the last position only, with `hf_prefill` of
:numref:`sec_lm_hf_models`. The interval ends when those logits exist. We
call this quantity the *prefill time*. The time to first token of a service
is longer, by tokenization and by the time that a request waits in a queue.

```{.python .input #workload-hardware-prefill-bench}
%%tab pytorch
def hw_prefill_bench(model, n, b=1, repeats=5):  #@save
    """Milliseconds to prefill b random prompts of n tokens: median and MAD
    after one warm-up."""
    ids = torch.randint(model.config.vocab_size, (b, n), device='cuda')
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times = []
    for _ in range(1 + repeats):
        start.record()
        out = d2l.hf_prefill(model, ids, n, keep=1)[0]
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop))
        del out
    ms, mad = d2l._hw_stats(times[1:])  # median and MAD
    return dict(ms=ms, mad=mad)
```

The training benchmark runs a forward pass, a backward pass and a fused
AdamW step in pure bf16 on random tokens. The loss is computed chunk by
chunk with `chunked_lm_loss` of :numref:`sec_lm_data_path`, because the
logits of 4,096 tokens alone would occupy 1.2 GB in bf16 and twice that in
fp32. Since the full training state does not fit the card, the Qwen3-8B
series keeps the full width and one, two or three of the 36 layers. The time
of a step should then be linear in the number of layers, and we check that
it is before we extrapolate.

```{.python .input #workload-hardware-train-bench}
%%tab pytorch
def hw_train_bench(model, b, s, repeats=10, warmup=3, chunk=2048):  #@save
    """Milliseconds per training step on b random sequences of s tokens:
    median and MAD."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    ids = torch.randint(model.config.vocab_size, (b, s + 1), device='cuda')

    def step():
        hidden = model.model(input_ids=ids[:, :-1]).last_hidden_state
        loss, n = d2l.chunked_lm_loss(hidden, model.lm_head.weight,
                                      ids[:, 1:], chunk=chunk)
        (loss / n).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    times = d2l._hw_time(step, repeats, graph=False, max_inner=1,
                         warmup=warmup)  # CUDA events around eager steps
    ms, mad = d2l._hw_stats(times)  # median and MAD
    return dict(ms=ms, mad=mad)
```

### The Grid and a Control

The recorded run covers a grid of points: decode of Qwen3-8B at batches from
1 to 64 and contexts of 512, 2,048 and 8,192 tokens, and decode of
Qwen3-0.6B; prefill of both models for prompts from 256 to 16,384 tokens;
training of the truncated Qwen3-8B on one and two sequences of 2,048 tokens,
and of the whole Qwen3-0.6B. A point whose weights and caches exceed 90% of
the card, by `max_batch`, is cut and listed.

```{.python .input #workload-hardware-grid}
%%tab pytorch
grid = d2l.hw_workload_grid('box')
```

The run has 51 points. Six points of the Qwen3-8B grid and one of Qwen3-0.6B
do not exist because the card is full: this is the wall of the previous
subsection, met by a benchmark.

The output then turns to launches. In PyTorch's default *eager* execution,
Python launches every kernel. An eager decode step takes twice as long as
the replayed graph for Qwen3-8B and seven times as long for Qwen3-0.6B. An
eager step of a small model measures the CPU.

Prefill and training we nevertheless run eagerly, as they are run in
practice. Each of their kernels works on hundreds or thousands of rows, so
for a large model the launches are a small share of the step. For a small
model they are not, and the line about the launch floor says how much. A
copy of each model with the same layers and kernels but a width of 256,
which the output calls a narrow twin, leaves the GPU almost nothing to do,
so its time is the time that the CPU needs to launch the kernels. This
*launch floor* is about 35 ms for a prefill of Qwen3-8B and about 100 ms
for a training step of Qwen3-0.6B. No prompt, however short, is prefilled
faster than its floor.

Do random weights behave like trained ones? The control times Qwen3-8B at
$b = 1$ and $L = 2{,}048$ three times in a row: with random weights, with
the released weights from the Hub, and with random weights again. The two
random arms measure the noise between runs.

```{.python .input #workload-hardware-real-weights}
%%tab pytorch
control = d2l.hw_weight_control('Qwen/Qwen3-8B', b=1, L=2048)
```

All three arms take 19.3 ms and run the same 2,189 kernels. The released
weights differ from the random ones by a few microseconds, less than the
noise. For a dense model the GPU does not know whether the weights mean
anything, and this is what permits the chapter to work from configurations.
A router is the exception, since its choices are what it has learned, which
is why we recorded a trained one above.

The control has also produced our first comparison with the datasheet: 19.3
ms measured, where the opening cell computed a bound of 15.3. Four
milliseconds, a fifth of the measured step, are unaccounted for. Which
assumption of the model is responsible?

### Four Models of a Step
:label:`subsec_lm_hw_model_ladder`

We answer with four models, each of which adds one term to the one before,
and we score every model on points that it has not seen.

- **M0** is the datasheet roofline: the formulas above with the rates of the
  chip table.
- **M1** replaces $P$ and $\beta$ by the measured $P_\textrm{eff}$ and
  $\beta_\textrm{eff}$.
- **M2** adds the launches, which are measured and not fitted. A decode step
  in a CUDA graph costs its number of kernels times $\alpha_k$, and an eager
  step takes at least its launch floor.
- **M3** adds three fitted factors: $\eta_\textrm{compute}$ scales
  $P_\textrm{eff}$ for the kernels that a model really runs,
  $\eta_\textrm{kv}$ scales the rate at which the attention kernel reads the
  cache, and $\kappa$ scales $\alpha_k$.

The three parameters of M3 are fitted on every third point of the grid, 17
of the 51. All errors below are errors on the other 34. The method `launch`
is the term that M2 adds to a step, and `fit_workload_models` then fits and
scores the four models.

```{.python .input #workload-hardware-launch}
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def launch(self, passes=1):
    """Kernel cost of passes forward passes on a calibrated chip (M2):
    kernels per forward times alpha_k (times a fitted kappa in M3)."""
    k = self.calib
    return (passes * k.get('kernels_per_step', 0) * k.get('alpha_k', 0.0)
            * k.get('kappa', 1.0))
```

```{.python .input #workload-hardware-ladder}
%%tab pytorch
fits = d2l.fit_workload_models(grid, calib, chip)
```

Each entry of the table is the median and the largest relative error on the
held-out points. The datasheet roofline misses by a quarter to a third in
the median and by up to 95%. Now look at the second row. Replacing the
datasheet's rates by measured ones sounds like the most scientific of the
three improvements, and it helps one workload of the three. The median error
of decode falls from 27 to 20%, because decode waits for memory and the card
copies at 91% of its datasheet. Training does not change, and prefill gets
slightly worse, since the best product of the card is faster than its
datasheet and a real prefill is slower. The predictions of a datasheet are
bounds and err on the fast side, so a measured rate helps only where it is
lower than the datasheet's.

The roofline counts FLOPs and bytes. It does not count kernels, and the
third row shows what the omission costs. With the measured launches the
largest error falls from between 60 and 95% to between 30 and 40%, and the
median error of decode falls again, from 20 to 12%. Our batch-one step is a
good example. Reading 15.1 GB at the measured 920 GB/s takes 1.4 ms longer
than at the datasheet rate, which is the contribution of M1. The 2,189
kernels of the step at 0.8 µs each come to 1.8 ms, the contribution of M2.
Three of the four missing milliseconds are found without fitting anything.

M3 brings the median error to 3% for training and decode and 9% for prefill.
It predicts all 18 held-out points of Qwen3-8B within 15%, and 10 of 11 for
Qwen3-0.6B. The datasheet model manages none of them. Five more held-out
points are eager steps of Qwen3-0.6B for which the model's prediction is the
launch floor itself, as we measured it on the narrow copy. These points test
the floor and not the model, so the cell counts them separately: four of the
five are within 15%.

The two largest errors that remain both belong to Qwen3-0.6B, and at both
the model predicts too short a time. The output does not name the points.
The record of the run does. One is the prefill of 8,192 tokens, predicted
16% too short. That prompt lies beyond the small model's own crossover
length, where attention does more arithmetic than the matrix products. The
other is a training step, one of the five that the model can only bound by
the launch floor, and the floor is 30% below the measured step. The model
has no term for traffic that is neither weights nor cache: the activations
that every layer writes, the elementwise work between the products, and in
training the activations that are kept and read back. A small model, with
little arithmetic in each product, is where such an omission shows. We take
it to be the cause of both misses, although we have not added the term to
see.

What did the three parameters absorb? The products of a real model, and the
elementwise work around them, run at about 0.7 of the rate of the best
product. The attention kernel reads the cache at 0.95 of the copy rate. A
kernel in a real decode graph costs about twice the 0.8 µs of a bare copy.
These are properties of this card, this library and these shapes. A model
with three fitted numbers is a calibration, and we should expect to repeat
it on another chip and not to carry its numbers there.

The last lines of the output check the truncated training series. The time
of a step is a straight line in the number of layers to within 0.4 ms: 22.9
ms per layer plus 118 ms, for one sequence of 2,048 tokens. The intercept is
the part of the step that does not depend on the depth, mostly the head and
the loss, together with the optimizer's pass over the embedding and the
head, and it is as large as five layers. Extended to 36 layers the line
gives 0.94 s per step for the full Qwen3-8B. This is an extrapolation from
three measured depths to a step that no card with 24 GB can run, and M3
predicts 0.95 s for it. The step would process about 2,200 tokens per
second. At nearly 50 GFLOP per token this is an MFU of about two thirds, in
the two conventions named above. With two sequences the step takes about 1.8
s, a little less than twice as long.

## The Throughput-Interactivity Frontier
:label:`subsec_lm_hw_frontier`

The operator of a decode server controls one number, the batch. Each user
sees tokens arrive at the rate $u = 1/t$, the *interactivity*, and the GPU
produces $T_\textrm{gpu} = b/t$ tokens per second, its *throughput*. A
larger batch raises the second and lowers the first. At what rate is one
exchanged for the other?

In the bandwidth regime, the only one that we found to matter, a step takes
$t = (W + b L k_\textrm{KV}) / \beta$. Solving $u = 1/t$ for the batch gives
$b L k_\textrm{KV} = \beta / u - W$, and multiplying by $u$ we obtain

$$
T_\textrm{gpu} \;=\; \frac{\beta - W u}{L k_\textrm{KV}}.
$$
:eqlabel:`eq_lm_hw_frontier`

The frontier is a straight line. It reaches $T_\textrm{gpu} = 0$ at
$u = \beta / W$, the single-stream bound, which no batch exceeds. Its slope
is $-W / (L k_\textrm{KV})$. For Qwen3-8B at 2,048 tokens of context the
slope is 50 in magnitude, so a user who accepts one token per second less
lets the card produce 50 more. The height of the line is proportional to
$1 / L$: a context four times as long gives a quarter of the throughput at
the same interactivity. Two things end the line. The compute roof caps it at
$T_\textrm{gpu} \le P / (2 N_\textrm{act})$, and capacity cuts it at
$b_\textrm{max}$. The cost of a token is read along the line, since a
million tokens take $10^6 / T_\textrm{gpu}$ GPU-seconds.
:citet:`Pope.Douglas.Chowdhery.ea.2023` analyzed the trade between latency
and cost per token of large models in these terms.

```{.python .input #workload-hardware-frontier-def}
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def frontier(self, L, batches):
    """Per-user and per-GPU tokens/s at each context in L and batch in
    batches and at the capacity limit max_batch(L); regime 'bw', 'compute'
    or 'infeasible' (beyond max_batch)."""
    rows = []
    for L_i in np.atleast_1d(L):
        b_max = self.max_batch(int(L_i))
        for b in sorted(set(np.atleast_1d(batches)) | {max(b_max, 1)}):
            t_c, t_m, t_l = self.decode_terms(int(b), int(L_i))
            t = max(t_c, t_m) + t_l
            regime = ('infeasible' if b > self.max_batch(L_i) else
                      'compute' if t_c > t_m else 'bw')
            rows.append(dict(b=int(b), L=int(L_i), user_tps=1 / t,
                             gpu_tps=b / t / self.n_chips, regime=regime))
    return pd.DataFrame(rows)

@d2l.add_to_class(ServingModel)  #@save
def gpu_s_per_mtok(self, b, L):
    """GPU-seconds per million generated tokens at batch b, context L."""
    return 1e6 * self.decode_step(b, L) * self.n_chips / b
```

The next cell draws the line for Qwen3-8B on the RTX 4090 under M3 at three
contexts, each up to its $b_\textrm{max}$, with the interactivity on the
horizontal axis and the throughput on the vertical one. The measured decode
points of the grid are the dots. A launch time that is the same at every
batch acts like additional weight bytes, so the frontier of M3 is still a
straight line.

```{.python .input #workload-hardware-frontier}
%%tab pytorch
m_fit = d2l.ServingModel(cfg_8b, chip, calib=fits['calib']['Qwen/Qwen3-8B'])
front = m_fit.frontier(L=(512, 2048, 8192), batches=2**np.arange(8))
measured = d2l.plot_frontier(front, m_fit, measured=grid, fits=fits)
for L, p in measured.groupby('L'):  # W2: along b, per GPU up, per user down
    assert p.gpu_tps.is_monotonic_increasing, L
    assert p.user_tps.is_monotonic_decreasing, L
```

Along each series the throughput rises and the interactivity falls with the
batch, as the cell asserts. The compute roof lies at 8,200 tokens per second
with the fitted rate, about three times the throughput of the best point
that the card can hold at 512 tokens, so it caps nothing here. On the ten
held-out points the step time of the model lies between 7% below and 4%
above the measurement. That is close. It is not on the line, and the output
shows where the points leave it.

The step from one sequence to two adds between one and a little over two
milliseconds, about a millisecond more than the cache of the second sequence
explains. A kernel trace that we took during the build, and that this page
does not show, gives the cause. At $b = 1$ the library multiplies each
weight matrix with a vector, in a kernel that reads the weights at the copy
rate. From $b = 2$ on it switches to a matrix kernel for the tensor cores,
which splits each product into parts and adds them up afterwards, and which
reads the same bytes somewhat more slowly. The roofline counts bytes. Which
kernel reads them is decided by the library.

Each further sequence then costs more than the read of its cache: 0.12 ms
against the model's 0.09 at 512 tokens of context, 0.39 against 0.35 at
2,048 and 1.49 against 1.39 at 8,192. The excess is largest in relative
terms at the short context, about 40%, where the measured series bends to
the left of the line at large batches. We have not measured where it goes.

### Cost along the Line

What does batching do to the cost of a token? The cell evaluates three
points of the frontier under M3.

```{.python .input #workload-hardware-gpu-seconds}
%%tab pytorch
L = 2048
b_cap = m_fit.max_batch(L)
points = {f'interactive, b = 1, L = {L:,}': (1, L),
          f'capacity limit, b = {b_cap}, L = {L:,}': (b_cap, L),
          'short context, b = 64, L = 512': (64, 512)}
for label, (b, context) in points.items():
    cost = m_fit.gpu_s_per_mtok(b, context)
    print(f'{label}: {round(cost, -2):,.0f} GPU-seconds per million tokens')
```

One interactive user alone on the card costs 20,100 GPU-seconds per million
tokens, which is five and a half GPU-hours. At the capacity limit of 17
sequences the same context costs 1,500, a factor of 13, and each stream is
about a fifth slower. At 512 tokens of context and 64 sequences the cost is
400. The last section of this chapter turns GPU-seconds into joules and
dollars.

## Predictions for Other Chips

The model was fitted to one card, but its formulas take any row of the chip
table, and they say which number of a chip each workload presses against.
Prefill needs $P$ and keeps the arithmetic units busy, while decode leaves
them idle and needs $\beta$ and $C$. A fleet can therefore give each phase
its own pool of chips
:cite:`Patel.Choukse.Zhang.ea.2023,Zhong.Liu.Chen.ea.2024`, an idea to which
the chapter on serving systems returns.

The frontier adds two statements about decode. The point $u = \beta / W$
limits what one user can get. On the hardware side only a chip that reads
its weights faster moves it, which is the case for the SRAM-only parts of
:numref:`sec_lm_accelerator_design` wherever latency matters more than the
number of chips. (In software, a step that verifies several drafted tokens
moves it as well.) At long contexts the line is short, because
$b_\textrm{max}$ is a handful of sequences. More capacity lengthens it,
which is the case for parts with very large memory, and so does a smaller
cache per token (:numref:`sec_kv-cache-reduction`).

A chip chosen for training, finally, is chosen for its FLOP/s and its
network links. A dense model that fits one node leaves both largely unused
in decode. A large mixture of experts served over many nodes does not, since
its experts exchange tokens over the network at every step
:cite:`Liu.Feng.Xue.ea.2024`.

### A Datasheet Bound and a Public Benchmark
:label:`subsec_lm_hw_other_chips`

For a chip that we do not own, `ServingModel` returns a bound from its
datasheet, with no launches and no fitted factor. How far below such a bound
does a real serving system run? A public benchmark lets us look.
[InferenceX](https://github.com/SemiAnalysisAI/InferenceX) of SemiAnalysis
publishes decode throughput per GPU against interactivity for open models on
current accelerators. We use a snapshot of its results for DeepSeek-R1-0528,
a model with the architecture of DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024`,
with 8-bit weights and cache on eight chips, at 45 tokens per second per
user and a context of about 8,700 tokens. That architecture is a mixture of
experts with a shared expert and with multi-head latent attention, the
compressed cache of :numref:`sec_kv-cache-reduction`, and the extra branches
of `n_params` and `kv_bytes_per_token` exist for it.

```{.python .input #workload-hardware-other-chips}
%%tab pytorch
snap = d2l.inferencex_snapshot()
ranks = d2l.rank_against(snap, specs)
```

The snapshot contains two chips of our table at this setting, the H200 and
the MI355X. Their bounds are 514 and 1,744 tokens per second per GPU, and
the benchmark measured 85 and 166. The real systems run 6 and 11 times below
the bound, and we cannot divide the factor between its two sources. The
bound takes the largest batch that still gives every user 45 tokens per
second, while the benchmark ran 16 and 32 concurrent requests. And the bound
knows none of the overheads of a serving system, of which the launches that
we measured above are only the first.

The model does rank the two chips as the benchmark does. That is one pair,
and the datasheet decides it without any model, since the MI355X leads in
bandwidth, in capacity and in 8-bit arithmetic alike. A datasheet bound,
then, is no estimate of a rate, and whether it gives an order we cannot say
from one pair. Of the other rows, the B200 has a bound and no rank, because
the snapshot does not contain it at this setting, and the H100 and the RTX
4090 cannot hold the model on eight chips. The Groq row is weaker than the
others: it counts the SRAM bandwidth of 3,647 chips and neither their
arithmetic nor the links between them.

### The Grid on an A100
:label:`subsec_lm_hw_workloads_a100`

Everything measured in this section was measured on an RTX 4090. The
experiments were designed for a data-center card, the A100 PCIe with 40 GB,
and the cell below is ready to fit the four models to the Qwen3-8B part of
the grid there, with a training series of two, four and six layers, since
that card holds more. Its status line says that the run does not exist yet
(C-T2 is the code of that planned run). Until it does, the A100 column of
this section remains a datasheet.
<!-- campaign: lm-hw-a100-workloads-v1 -->

```{.python .input #workload-hardware-a100-twin}
%%tab pytorch
fits_a100 = d2l.fit_workload_models(d2l.hw_campaign_log('a100-workloads'),
                                    chip=a100)
```

Here is what we expect, stated so that the run can contradict it. From the
datasheet: a critical context near 510 tokens; 64 sequences at 2,048 tokens
of context, so that the two grid points at batches of 32 and 64 that the RTX
4090 had to cut are measured; a batch-one step of at least 9.9 ms and a
prefill of 2,048 tokens of at least 95 ms. From the method: a calibrated
model, with its three factors fitted anew on a third of the A100's points,
that lands within 15% on the held-out ones, and a datasheet roofline that
misses by more, because launches do not shrink when a chip gets faster. One
run of that grid on one A100 PCIe card with 40 GB settles all of it. If the
calibrated model fails there in the way M0 fails here, the three factors
were an accident of one card, and calibrating in these four steps is not a
method.
<!-- campaign: lm-hw-a100-workloads-v1 -->

Twice in this section the bytes did not fit. Capacity stopped the decode
batch long before compute could, and the training state of an 8B model
exceeded the card several times over. A server has far more memory than its
GPUs, only slower and farther away. Which bytes may live there without
stalling the chip is the question of :numref:`sec_lm_memory_tiers`.

## Summary

Training, prefill and decode use the same chip and are bound by different
numbers of its datasheet: training by capacity and FLOP/s, prefill by
FLOP/s, and decode by bandwidth until capacity stops it. The time of a
decode step is the larger of an arithmetic term and a memory term under a
capacity constraint, :eqref:`eq_lm_hw_decode_step`. From it follow the batch
at which decode would turn compute-bound, which at zero context is the ridge
point, and the critical context, a few hundred tokens for Qwen3-8B, beyond
which it never does. A mixture of experts separates the bytes held, the
bytes read and the parameters multiplied, and its bytes per step grow with
the batch, more slowly for a real router than for uniform routing. Against
measurements on one RTX 4090 a datasheet roofline misses by a quarter to a
third in the median; measured rates help only decode, measured launch costs
help every workload, and three fitted factors bring the median error on
held-out points to 3% for training and decode and 9% for prefill. In the
bandwidth regime the throughput per GPU against the tokens per second per
user is a straight line, along which batching lowers the cost of a token by
an order of magnitude, and the measured points lie within a few percent of
it.

## Exercises

1. **The decode limits of a mixture of experts.** In
   :eqref:`eq_lm_hw_decode_step`, let the weight bytes that a step reads
   depend on the batch, $W(b)$.
    1. Write $W(b)$ under uniform routing for a model with $W_s$ bytes
       outside its experts and $n_\textrm{moe}$ layers of $E$ experts of
       $W_e$ bytes each, of which a token uses $K$. What are its values at
       $b = 1$ and for $b \to \infty$?
    1. Show that $L_\textrm{crit}$ keeps the form of
       :eqref:`eq_lm_hw_l_crit` with the active parameters in the
       numerator. Compute it for Qwen3-30B-A3B on the RTX 4090 with
       `d2l.ServingModel(cfg_moe, chip)`, compare it with the 626 tokens of
       Qwen3-8B, and explain the difference from the two models' counts.
    1. The method `b_star` uses the bytes read at $b = 1$. For a context
       below $L_\textrm{crit}$, find the batch at which the two terms of
       :eqref:`eq_lm_hw_decode_step` are equal numerically, once with
       uniform coverage and once with `cov.coverage`. By what factor is the
       value of `b_star` too small, and why does the measured router give
       the smaller $b^*$ of the two? (`cov.coverage` holds its value beyond
       the largest batch that was drawn, 256 sequences of prose. Say what
       that assumes about the router.)
   :exlabel:`ex_lm_hw_work-moe-limits`

1. **The crossover prompt length.**
    1. How does $n_\times$ change when the width of a model doubles while
       its depth and its attention heads stay the same? Compute
       $n_\times$ for Qwen3-0.6B with
       `d2l.ServingModel(cfg_06b, chip).prefill_crossover()`. Which prompt
       lengths of this section's grid lie beyond it?
    1. What share of the FLOPs of a prompt of 16,384 tokens is attention,
       for Qwen3-8B and for Qwen3-0.6B? The fitted factor
       $\eta_\textrm{compute}$ is one number for both kinds of arithmetic.
       What do you expect of its predictions for the long prompts of the
       small model, and what did the text report?
    1. Below which prompt length is a prefill of Qwen3-8B on the RTX 4090
       bound by bandwidth in `prefill_time`? Express the answer through
       the ridge point.
   :exlabel:`ex_lm_hw_work-crossover`

1. **The frontier by hand.** Use the datasheet of the RTX 4090
   ($\beta = 1{,}008$ GB/s, $\mu C = 21.6$ GB) and, for Qwen3-8B, 16.4 GB
   of weights held, 15.1 GB read and $k_\textrm{KV} = 144$ KiB.
    1. At $L = 2{,}048$, compute the point where the line reaches
       $T_\textrm{gpu} = 0$, its slope, $b_\textrm{max}$, and the
       interactivity and throughput at $b_\textrm{max}$.
    1. Compute the GPU-seconds per million tokens at $b = 1$ and at
       $b_\textrm{max}$. The fitted model printed 20,100 and 1,500. Which
       terms of M1 to M3 account for the difference?
    1. Show that a launch time $t_\ell$ that does not depend on the batch
       leaves the frontier a straight line, and give its new slope and the
       point where it reaches zero.
    1. A service promises every user at least $u_0$ tokens per second. Show
       that the promise and the capacity both limit the bytes of cache,
       $b L k_\textrm{KV}$, by amounts that do not depend on $L$, so that
       the same one of them binds at every context. At which $u_0$ do they
       switch? Give the cheapest operating point at 2,048 and at 8,192
       tokens of context for $u_0 = 40$ and for $u_0 = 60$.
   :exlabel:`ex_lm_hw_work-frontier`

1. **The full-depth training step.** The truncated series gave 22.9 ms per
   layer plus 118 ms for one sequence of 2,048 tokens.
    1. The text estimated the MFU of the extrapolated 36-layer step as
       about two thirds. Compute it with
       `d2l.TrainStepModel(cfg_8b, chip).mfu`. Recompute it against
       $P_\textrm{eff}$, and with causal attention counted in full
       (`d2l.mfu` takes the convention as an argument). Which of the three
       would you report, and what would you write next to it?
    1. The model has 8.2 billion parameters. At the measured copy rate,
       how long does AdamW's traffic of 14 bytes per parameter take, and
       how long the loss's 40 bytes per logit? Which share of the 0.94 s
       is each? Propose one change to the training step that shrinks the
       larger of the two.
    1. Repeat the estimate of the step for the mixed recipe, whose
       optimizer moves 28 bytes per parameter. How many cards of 40 GB
       would have to share its state at $\mu = 0.9$, before any
       activations, and which traffic does the step then gain that one
       card did not have?
   :exlabel:`ex_lm_hw_work-train-step`

1. [code] **The growth of the cache.** Build
   `d2l.hw_random_model('Qwen/Qwen3-0.6B')` and, for a fixed batch,
   allocate `d2l.hw_static_cache(model, b, L)` for several $L$ between 512
   and 8,192.
    1. Record `torch.cuda.memory_allocated()` after each allocation, fit a
       line in $L$, and compare its slope with $b\, k_\textrm{KV}$ from
       `kv_bytes_per_token`.
    1. Run `d2l.hw_decode_bench` at each $L$ and fit the step time against
       $L$. What bandwidth does the slope correspond to, and how does it
       compare with the copy rate of your card?
    1. What is in the intercept of each of the two fits?
   :exlabel:`ex_lm_hw_work-cache-growth`

1. [code] **Eager decode and the launch gap.** For Qwen3-0.6B with random
   weights at $L = 2{,}048$, time `d2l.hw_eager_decode` and
   `d2l.hw_decode_bench` at batches of 1, 8 and 32.
    1. Is the difference between the two constant in the batch? What does
       your answer say about where the time goes?
    1. Divide the difference by the number of kernels of a step
       (`d2l.hf_step_kernels` counts them) and compare the result with the
       host time per call of :numref:`tab_rules_of_thumb` and with
       $\alpha_k$.
    1. From the 2,189 kernels of Qwen3-8B and your host time per call,
       predict the eager step of Qwen3-8B at batch one, and compare it with
       the factor of two that the grid printed.
   :exlabel:`ex_lm_hw_work-eager`

1. [code] **Conventions of a FLOP count.** Run a forward pass of a small
   causal model under `torch.utils.flop_counter.FlopCounterMode`, once with
   a short sequence and once with one that is eight times as long.
    1. Does the counter include the attention scores? Does it halve them
       for a causal mask? Decide both from how the count grows with the
       sequence length.
    1. Compare the count with `d2l.flops_per_token(cfg, T=s)` with and
       without `causal_half=True`, and with $2N$.
    1. By how much do the conventions differ for Qwen3-8B at sequences of
       4,096 and of 32,768 tokens? Write one sentence that would make an
       MFU you publish reproducible.
   :exlabel:`ex_lm_hw_work-flop-conventions`

1. **A cache a tenth the size.** Build
   `d2l.ServingModel(cfg_8b, chip, kv_bytes_override=k // 10)` with $k$ the
   bytes per token of Qwen3-8B.
    1. Recompute $L_\textrm{crit}$, $b_\textrm{max}$ and the frontier at
       the three contexts of this section. Which of the three features of
       the line move: the point where it reaches zero, its slope, or its
       end?
    1. At which contexts does $b^*$ now come before $b_\textrm{max}$ on the
       RTX 4090, so that the compute roof caps the line? What does the cost
       per million tokens become there?
    1. A compressed cache has to be expanded before attention can use it,
       which raises attention's FLOPs per byte read. Extend `decode_terms`
       by an attention term with an intensity that you choose, and find the
       intensity at which the term changes your answers to the first two
       parts.
   :exlabel:`ex_lm_hw_work-small-cache`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §22.3]{.kicker}

Training, Prefill and Decode Workloads<br>**requirements · the decode step · compute-bound batch · critical context · expert coverage · calibration · the frontier**
:::
:::

::: {.slide title="Idle at Batch One, Full Long before the Ridge"}
[The question]{.kicker}

An RTX 4090 performs 164 FLOPs in the time it reads one byte, its ridge
point, and one weight matrix turns compute-bound between a batch of 128 and
256. Can a decode server collect 164 users and run Qwen3-8B at the compute
roof?

@!workload-hardware-opening

::: {.d2l-note}
With one user the matrix units work for 0.6% of a step. With 8,192 tokens of
context only four users fit. Which datasheet number binds each workload?
:::
:::

::: {.slide title="Three Workloads Read Three Datasheet Numbers"}
[The idea]{.kicker}

Training, prefill and decode sit on different sides of the ridge and fill
memory in different ways, so each is bound by a different number of one chip.

| workload | one step | bound by | Qwen3-8B on an RTX 4090 |
|---|---|---|---|
| training | $6N$ FLOPs per token; 8 or 16 bytes of state per parameter | capacity $C$, then $P$ | 65.5 GB of state for a 24 GB card |
| prefill | 2 FLOPs per matrix parameter of the layers, for every prompt token | $P$ | at least 180 ms for 2,048 tokens |
| decode | reads the weights and every sequence's cache | $\beta$, then $C$ | at least 15.3 ms per token for one user |
:::

::: {.slide title="Counts from a Configuration"}
[Parameters and bytes]{.kicker}

Every requirement is counted from the shapes in a model's configuration. No
weights are needed.

| count | meaning | Qwen3-8B, bf16 |
|---|---|---|
| weights held | every parameter | 8.2 billion, 16.4 GB |
| $N_\textrm{act}$ | parameters a token is multiplied with: the active ones less the embedding table, which is a lookup | 7.6 billion |
| $W$ | weight bytes a decode step reads: all but the embedding table | 15.1 GB |
| $N_\textrm{body}$ | $N_\textrm{act}$ less the output head: the products of a prefill | 6.95 billion |
| $k_\textrm{KV}$ | $2\, n_\textrm{layers} H_\textrm{kv} d_h b_\textrm{el}$ bytes of cache per token, at $b_\textrm{el}$ bytes per number | 144 KiB |
| $\mu C$ | usable memory, $\mu = 0.9$ | 21.6 GB of 24 GB |
:::

::: {.slide title="Prefill: a Linear Term and a Late Quadratic One"}
[Prefill]{.kicker}

A prompt of $n$ tokens passes through the model once:

$$F_\textrm{prefill}(n) = 2 N_\textrm{body}\, n + 2\, n_\textrm{layers} H d_h\, n^2 + 2 V d$$

- **Matrix products, causal attention, the head once.** A causal mask halves
  the $4 n^2 d_h$ FLOPs per head.
- **Crossover** at $n_\times = N_\textrm{body} / (n_\textrm{layers} H d_h)$:
  47,000 tokens for Qwen3-8B. Far below it, time is nearly proportional to
  the prompt.
- **About $n$ FLOPs per byte of weights:** prefill sits on the compute roof
  and needs FLOP/s, not bandwidth.

::: {.d2l-note}
We time the forward pass up to the last position's logits, the prefill
time. A service's time to first token adds tokenization and queueing.
:::
:::

::: {.slide title="Training: FLOPs, State and Memory Traffic"}
[Training]{.kicker}

Training needs $P$, $\beta$ and $C$ at once, and the network once the state
is spread over several chips. Pure bf16 and the mixed recipe are different
algorithms: a bf16 weight loses updates far below 1% of its size.

| term | count | Qwen3-8B |
|---|---|---|
| FLOPs | $6N$ per token plus attention | 50 GFLOP per token at 4,096 tokens |
| state, pure bf16 | 8 bytes per parameter | 65.5 GB |
| state, mixed precision | 16 bytes per parameter: bf16 weights and gradients, fp32 master weights and moments | 131 GB |
| optimizer traffic, at $\beta$ | 14 or 28 bytes per parameter per step | elementwise: no tensor cores |
| loss traffic, at $\beta$ | 40 bytes per fp32 logit by count; timed alone, the loss moves more | 6 MB per token, 12 GB per 2,048 tokens |
| gradients over the network | $2N$ bytes, moved about twice per replica | on several chips only |
:::

::: {.slide title="Requirements of Qwen3-8B on Two Chips"}
[Two datasheets]{.kicker}

The RTX 4090 is the card we measure. The A100 column is computed from a
quoted datasheet.

@!workload-hardware-cards

::: {.d2l-note}
The training state fits neither card. Prefill follows the bf16 peaks, 165 and
312 TFLOP/s. Decode at batch one follows the bandwidths.
:::
:::

::: {.slide title="The Decode Step: Slower of Arithmetic and Memory"}
[The model]{.kicker}

One step produces one token for each of $b$ sequences with $L$ tokens of
context:

$$t(b, L) = \max\left(\frac{2 N_\textrm{act}\, b}{P},\; \frac{W + b L k_\textrm{KV}}{\beta}\right) \quad\textrm{subject to}\quad W + b L k_\textrm{KV} \le \mu C$$

- **Arithmetic:** $b$ tokens times the matrix parameters.
- **Memory:** the weights once, $W$ bytes whatever the batch, and each
  sequence's own cache.
- **The wall:** what is read must also fit. (The card holds 16.4 GB of
  weights and a step reads 15.1 GB. The formula writes $W$ for both.)

::: {.d2l-note .rule}
At $b = 1$ this is the single-stream bound, bytes per token over $\beta$:
15.3 ms for Qwen3-8B with 2,048 tokens of context on an RTX 4090.
:::
:::

::: {.slide title="Two Kinds of Memory-Bound Decode"}
[A pitfall]{.kicker}

"Decode is memory-bound" is true and means two things. Attention's own
arithmetic can be left out: each cached number meets the $g$ query heads of
its group in one multiply-add, $2g / b_\textrm{el}$ FLOPs per byte of cache,
4 for Qwen3-8B against a ridge of 164.

| | small batch | long context |
|---|---|---|
| bytes that dominate | the weights, $W$ | the caches, $b L k_\textrm{KV}$ |
| shared by the batch | yes: one read serves every sequence | no: each sequence reads its own |
| cost per token when a user joins | falls | stays |
:::

::: {.slide title="The Compute-Bound Batch Is the Ridge in Sequences"}
[Batch and context limits]{.kicker}

Set the two terms equal and solve for $b$, with the ridge point $R = P / \beta$:

$$b^* = \frac{W}{2 N_\textrm{act} / R - L k_\textrm{KV}}$$

- $2 N_\textrm{act} / R$ is a budget: the bytes memory delivers while the
  matrix units work on one token. Each sequence spends $L k_\textrm{KV}$ of it
  on its cache, and the leftovers of $b^*$ sequences add up to $W$.
- No context and bf16 weights: $W = 2 N_\textrm{act}$, so $b^* = R$.
- Nothing is left over beyond the critical context:

$$L_\textrm{crit} = \frac{2 N_\textrm{act}}{R\, k_\textrm{KV}}$$

::: {.d2l-note .rule}
Qwen3-8B on an RTX 4090: 15.1 GB / 164 = 92 MB per sequence, 144 KiB per
token, so the budget is spent after about 630 tokens.
:::
:::

::: {.slide title="Capacity Binds before Compute" layout="tall-output"}
[Limits from the datasheets]{.kicker}

@!workload-hardware-decode-limits

::: {.d2l-note}
At 512 tokens the RTX 4090 would turn compute-bound at a batch of 898 and
holds 69. With one new token per sequence and step, decode is bound by
bandwidth until it is stopped by capacity.
:::
:::

::: {.slide title="Mixtures of Experts: Bytes Grow with the Batch"}
[Expert coverage]{.kicker}

::: {.cols .vc}
::: {.col}
- Total parameters set capacity, active ones the FLOPs. The bytes of a step
  lie between and grow with the batch.
- Uniform routing of $b$ tokens touches, per layer,
  $$E\,\bigl(1 - (1 - K/E)^b\bigr)$$
  experts: half of 128 at $b \approx 11$ for $K = 8$.
- The router of Qwen3-30B-A3B on real text touches fewer: 0.8 (prose) and
  0.65 (code) of the uniform count at $b = 8$, about 0.7 and 0.6 at 64.
:::

::: {.col .fig}
@!workload-hardware-moe[out=2]
:::
:::
:::

::: {.slide title="Bytes per Step with the Measured Router"}
[Qwen3-30B-A3B, 61 GB of weights]{.kicker}

Bytes read and predicted step time at 2,048 tokens of context, with uniform
routing and with the measured coverage of prose.

@!workload-hardware-moe-bytes

::: {.d2l-note}
One stream reads 6.1 GB, less than half of what the dense Qwen3-8B reads. At
a batch of 64 a step reads 42 GB where the formula says 60, a quarter of the
step saved. The times apply one RTX 4090's datasheet bandwidth to these
bytes. They are not measurements, and the card could not hold the model.
:::
:::

::: {.slide title="Calibration: the Chip as Measured"}
[From datasheet to measurement]{.kicker}

Three numbers replace the datasheet: the fastest bf16 product, the largest
copy, and the fixed cost of one kernel inside a CUDA graph.

@!workload-hardware-calibrate

::: {.d2l-note}
172 TFLOP/s is above the datasheet because the card raises its clock under
this load. A datasheet peak is a rate at one clock.
:::
:::

::: {.slide title="Three Benchmarks and a Control"}
[The protocol]{.kicker}

- **Decode:** one new token per sequence over a full, preallocated cache;
  the step is replayed from a CUDA graph, so no Python runs between kernels.
- **Prefill:** one prompt through the forward pass, last position's logits.
- **Training:** forward, backward and fused AdamW in pure bf16, with a
  chunked loss; 1 to 3 of Qwen3-8B's 36 layers, since the state does not fit.

@!workload-hardware-real-weights

::: {.d2l-note}
For a dense model the GPU does not know whether the weights mean anything.
For timing, a configuration with random weights is enough.
:::
:::

::: {.slide title="The Grid: 51 Points and the Launch Floor" layout="tall-output"}
[The recorded run]{.kicker}

@!workload-hardware-grid

::: {.d2l-note .warn}
An eager step of a small model measures the CPU: 7 times the graph step for
Qwen3-0.6B. A model of width 256 with the same kernels gives the launch
floor, about 35 ms for a prefill of Qwen3-8B.
:::
:::

::: {.slide title="Four Models of a Step"}
[Where do four milliseconds go?]{.kicker}

The batch-one step takes 19.3 ms measured and at least 15.3 ms by the
datasheet. Each model adds one term, and all are scored on held-out points.

| model | adds | fitted |
|---|---|---|
| M0 | the datasheet's $P$ and $\beta$ | nothing |
| M1 | measured rates: 172 TFLOP/s and 921 GB/s | nothing |
| M2 | launches: kernels times $\alpha_k$ in a graph, the launch floor for eager steps | nothing, measured |
| M3 | factors on the arithmetic rate ($\eta_\textrm{compute}$), on the rate of cache reads ($\eta_\textrm{kv}$) and on the cost of a kernel ($\kappa$) | 3 parameters on 17 of 51 points |
:::

::: {.slide title="Held-Out Errors: Launches Matter Most" layout="tall-output"}
[The roofline does not count kernels]{.kicker}

@!workload-hardware-ladder

::: {.d2l-note}
Measured rates (M1) help decode only: the card copies at 91% of its
datasheet, 1.4 ms on the batch-one step. Measured launches (M2) add 1.8 ms,
2,189 kernels at 0.8 µs. Three of the 4 missing milliseconds, nothing fitted.
:::
:::

::: {.slide title="The Frontier Is a Straight Line"}
[Throughput against interactivity]{.kicker}

Each user sees $u = 1/t$ tokens per second and the GPU produces
$T_\textrm{gpu} = b/t$. In the bandwidth regime, eliminating the batch gives

$$T_\textrm{gpu} = \frac{\beta - W u}{L k_\textrm{KV}}$$

- **Zero at $u = \beta / W$:** the single-stream bound, which no batch exceeds.
- **Slope $-W / (L k_\textrm{KV})$:** 50 for Qwen3-8B at 2,048 tokens. One
  token per second less for each user is 50 more for the card.
- **Height proportional to $1/L$:** four times the context, a quarter of the
  throughput.
- **Two ends:** the compute roof $P / (2 N_\textrm{act})$ and the capacity
  limit $b_\textrm{max}$.
:::

::: {.slide title="Measured Points near the Line, Not on It"}
[Qwen3-8B on one RTX 4090]{.kicker}

::: {.cols .vc}
::: {.col}
- Lines: the calibrated model up to $b_\textrm{max}$. Dots: measured.
- On 10 held-out points the model's step time is 7% below to 4% above the
  measurement.
- From one sequence to two: about 1 ms extra. A kernel trace (not shown)
  finds the library switching from a vector kernel to a tensor-core matrix
  kernel.
- Each further sequence costs 0.12 ms against the model's 0.09 at 512
  tokens. The cause is not measured.
:::

::: {.col .fig .big}
@!workload-hardware-frontier[out=2]
:::
:::
:::

::: {.slide title="GPU-Seconds per Million Tokens along the Line"}
[Cost]{.kicker}

A million tokens take $10^6 / T_\textrm{gpu}$ GPU-seconds.

@!workload-hardware-gpu-seconds

::: {.d2l-note}
One user alone costs five and a half GPU-hours per million tokens. Filling
the card to 17 sequences is 13 times cheaper, and each stream is about a
fifth slower.
:::
:::

::: {.slide title="What the Line Says about Hardware"}
[Four consequences]{.kicker}

Each feature of the frontier points at one kind of chip.

| observation | consequence |
|---|---|
| prefill keeps $P$ busy; decode leaves it idle and wants $\beta$ and $C$ | separate pools of chips for prefill and for decode |
| no batch gives a user more than $\beta / W$ | SRAM-only parts where latency matters more than the number of chips |
| at long contexts $b_\textrm{max}$ is a handful of sequences | parts with very large memory for long contexts |
| a training chip is chosen for FLOP/s and network links | decode of a dense model on one node leaves both idle; a mixture of experts spread over many nodes uses the links |
:::

::: {.slide title="A Datasheet Bound against a Public Benchmark"}
[Other chips]{.kicker}

InferenceX, DeepSeek-R1-0528, 8-bit weights and cache on eight chips, 45
tokens per second per user. Real systems run 6 and 11 times below the
datasheet bound, which takes the largest batch that meets the rate and knows
no overhead. The order agrees on the one pair both rank, and the datasheet
alone decides it.

| chip | bound, tokens/s per GPU | InferenceX | rank in both |
|---|---|---|---|
| MI355X | 1,744 | 166 | 1 |
| H200 SXM | 514 | 85 | 2 |
| B200 | 1,577 | not in the snapshot | not ranked |
| H100 SXM, RTX 4090 | the model does not fit eight chips | | |
:::

::: {.slide title="Pending: the Grid on an A100 PCIe 40 GB"}
[A prediction to check]{.kicker}

Not run yet. One run of the Qwen3-8B grid on one A100 PCIe 40 GB settles
every row. Until then the A100 is a datasheet.

| quantity | source | prediction |
|---|---|---|
| critical context | datasheet | about 510 tokens |
| largest batch at 2,048 tokens | datasheet | 64, where the RTX 4090 holds 17 |
| batch-one decode step at 2,048 tokens | datasheet | at least 9.9 ms |
| prefill of 2,048 tokens | datasheet | at least 95 ms |
| calibrated model, held-out points | the method | within 15% |
| datasheet roofline, held-out points | the method | misses by more |
:::

::: {.slide title="Check: Limits, Slopes and Experts"}
[Check]{.kicker}

1. A chip has a ridge point of 300 FLOP/byte. A dense bf16 model has 10
   billion matrix parameters and 100 KiB of cache per token. What is its
   critical context?
2. Qwen3-8B reads 15.1 GB of weights and caches 144 KiB per token. What is
   the slope of its frontier at 8,192 tokens of context?
3. A router sends each token to 8 of 128 experts uniformly. How many
   experts per layer does a batch of 4 touch?

::: {.fragment .fade-up}
::: {.d2l-note}
**Answers.** (1) $2 \cdot 10^{10} / (300 \cdot 102{,}400) \approx 650$ tokens.
(2) $15.1\ \textrm{GB} / (8{,}192 \cdot 144\ \textrm{KiB}) \approx 12.5$.
(3) $128\,(1 - 0.9375^4) \approx 29$.
:::
:::
:::

::: {.slide title="Summary: Three Workloads on One Chip"}
[Takeaways]{.kicker}

| question | answer | Qwen3-8B on an RTX 4090 |
|---|---|---|
| What binds training? | capacity, then FLOP/s | 65.5 or 131 GB of state; 0.94 s per step of 2,048 tokens, extrapolated |
| What binds prefill? | FLOP/s | attention equals the matrix products at 47,000 tokens |
| What binds decode? | bandwidth, then capacity | critical context 626 tokens; 17 sequences at 2,048 tokens |
| What does a mixture of experts change? | bytes grow with the batch | Qwen3-30B-A3B: 6.1 GB at $b = 1$, 42 GB at 64 |
| How good is a datasheet model? | off by 25 to 35%; 3 to 9% once calibrated | 19.3 ms measured against 15.3 |
| What does batching trade? | interactivity for throughput, along a line | 20,100 down to 1,500 GPU-seconds per million tokens |
:::
