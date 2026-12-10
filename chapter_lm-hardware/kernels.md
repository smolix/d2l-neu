# Kernels, Tiles and Fusion
:label:`sec_lm_kernels`

The fastest code in this book so far was written by somebody else. In
:numref:`sec_attention-at-scale` we derived the blockwise online softmax,
wrote it as a Python loop over chunks of keys, and then timed the
framework's fused FlashAttention kernel against our loop without opening it.
In :numref:`sec_compilation` we watched a compiler merge a chain of
elementwise operations into one kernel, and read that tiled kernels such as
FlashAttention are still written by hand. The previous section gave us a
reason to look inside at last. One large matrix product, it found, runs at
97% of the rate on the card's datasheet. Attention is two matrix products
with a softmax between them. Does it keep the 97%? And what does code that
keeps it look like?

Let us take one attention layer of the reference model of
:numref:`sec_lm_reference_model`, a decoder with 138 million parameters, on
sequences of 4,096 tokens, and compute it three ways: with our loop, with
the same loop handed to `torch.compile`, and with the library's fused
kernel. All three perform the same arithmetic and return the same numbers up
to rounding. They do not take the same time. The slowest takes about 75
times as long as the fastest. The fastest chip in the chip table of the
previous section, NVIDIA's Rubin GPU, is 24 times faster than our consumer
card in 16-bit arithmetic. Three programs on one card differ by three times
as much as those two chips.

The idea that explains the difference is the *tile*. A fast kernel cuts its
operands into tiles small enough to sit in the chip's own memory, and its
speed is set by how much arithmetic each byte takes part in between entering
that memory and leaving it. We compute this quantity for a tile of a matrix
product, where it takes two lines. Then we write two kernels in Triton
:cite:`Tillet.Kung.Cox.2019`, a language for kernels embedded in Python:
a normalization layer to learn the language, and the attention kernel
itself, which we race against the library's. At the end we ask how much of
this a compiler does for us.

```{.python .input #kernels-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #kernels-extras}
%%tab pytorch
import pandas as pd
import triton
import triton.language as tl
```

## Three Versions of Attention
:label:`subsec_lm_hw_three_ways`

We need two attention shapes. The reference model has 18 layers of width
768. Each layer has 12 query heads of dimension 64, and every three of them
share one of 4 key–value heads. This is the grouped-query attention of
:numref:`sec_kv-cache-reduction`, and we give the model a batch of 8
sequences.

Qwen3-8B, the open model of the previous section, has 32 query heads and 8
key–value heads of dimension 128, and one sequence of it is enough to keep a
card busy. Both shapes run at 4,096 tokens. `attention_shapes` prints them.
Its last two columns count the keys and values of one key–value head, in
bytes and as a fraction of the L2 cache of the GPU the cell runs on.

```{.python .input #kernels-shapes}
%%tab pytorch
specs = d2l.chip_specs()
R = d2l.r2_config('r2').arch  # the reference model's architecture
cfg_8b = d2l.hw_config('Qwen/Qwen3-8B')
shapes = {'reference': (R, 8), 'Qwen3-8B': (cfg_8b, 1)}  # (config, batch)
seq = 4096  # tokens per sequence
d2l.attention_shapes(shapes, seq,
                     l2_bytes=torch.cuda.get_device_properties(0).L2_cache_size)
```

One head's keys and values occupy 1 MiB for the reference model and 2 MiB
for Qwen3-8B, a few percent of the 72 MiB cache.

Now recall the online softmax of :numref:`sec_attention-at-scale`. For each
query it keeps three running statistics: the largest score seen so far, $m$,
the sum $s$ of the exponentials $e^{a_j - m}$ of the scores, and the sum
$\mathbf{o}$ of the values weighted by them. When a new block of scores
$a_j$ arrives with its values $\mathbf{v}_j$, the maximum may rise, and what
has been accumulated is rescaled:

$$
\begin{aligned}
m' &= \max\big(m, \max\nolimits_j a_j\big), \\
s' &= s\, e^{m - m'} + \sum\nolimits_j e^{a_j - m'}, \\
\mathbf{o}' &= \mathbf{o}\, e^{m - m'} + \sum\nolimits_j e^{a_j - m'}\, \mathbf{v}_j.
\end{aligned}
$$

After the last block, $\mathbf{o} / s$ is the output of attention for this
query, and no row of the score matrix was ever needed whole. Every version
of attention in this section runs this recurrence. They differ only in where
the scores live while it runs.

Our first version is the `chunked_attention` of :numref:`subsec_attn-chunked`,
extended to a batch and to grouped heads. It walks through the keys in
chunks of 512. The query heads that share a key–value head are stacked as
rows against it, so no key is copied. The two products of each chunk run in
bf16 on the tensor cores, and the scores and the three statistics are kept
in fp32.

```{.python .input #kernels-chunked-attention}
%%tab pytorch
def chunked_causal_attention(q, k, v, chunk=512):  #@save
    """Exact causal attention of q (B, H, N, d) against k and v
    (B, H_kv, N, d), one chunk of keys at a time with the online softmax;
    the H // H_kv query heads sharing a key-value head are stacked as rows
    against it (GQA without copying k and v)."""
    B, H, N, d = q.shape
    H_kv = k.shape[1]
    Q = q.reshape(B, H_kv, H // H_kv * N, d)  # a group's queries as rows
    pos_q = torch.arange(N, device=q.device).repeat(H // H_kv)[:, None]
    lowest = torch.finfo(torch.float32).min
    m = torch.full((B, H_kv, Q.shape[2], 1), lowest, device=q.device)
    s = torch.zeros_like(m)
    O = torch.zeros(Q.shape, device=q.device)
    for start in range(0, N, chunk):
        Kc, Vc = k[:, :, start:start + chunk], v[:, :, start:start + chunk]
        pos_k = torch.arange(start, start + Kc.shape[2], device=q.device)
        a = (Q @ Kc.transpose(-2, -1)).float() / math.sqrt(d)
        a.masked_fill_(pos_k > pos_q, lowest)
        m_new = torch.maximum(m, a.amax(-1, keepdim=True))
        scale = torch.exp(m - m_new)  # rescale the past
        P = torch.exp(a - m_new)
        s = s * scale + P.sum(-1, keepdim=True)
        O = O * scale + (P.to(Vc.dtype) @ Vc).float()
        m = m_new
    return (O / s).to(q.dtype).view(B, H, N, d)
```

Now the race. `time_attention` times each version on the reference shape and
counts the kernels that one call launches. The library's kernel is reached
through `F.scaled_dot_product_attention`, which the tables abbreviate as
SDPA, and `sdpa_causal` makes sure that it is the FlashAttention kernel that
answers and not a fallback.

The rate counts *useful* FLOPs. For a sequence of $L$ tokens and heads of
dimension $d_h$, the two products of a full score matrix cost $4 L^2 d_h$
FLOPs per head, and a causal query needs only the half below the diagonal,
so we credit $2 L^2 d_h$ per head and sequence (the footnote of the table
writes $N$ for $L$). A version that computes masked scores and throws them
away gets no credit for them. For 8 sequences and 12 heads of dimension 64,
one call does $2 \cdot 8 \cdot 12 \cdot 4{,}096^2 \cdot 64$ FLOPs of useful
work, about 206 GFLOP, so a call that took 1 ms would run at 206 TFLOP/s.
Every rate in this section can be checked in this way.

As everywhere in this chapter, the table is a recorded run on one RTX 4090
of the machine this book is built on, and the last line repeats two of the
timings on your GPU as a live check (:numref:`subsec_lm_hw_measure`
describes the protocol).

```{.python .input #kernels-three-ways}
%%tab pytorch
q, k, v = d2l.attention_inputs(R, batch=8, seq=seq)
ways = d2l.time_attention({
    'chunked': d2l.chunked_causal_attention,
    'compiled': torch.compile(d2l.chunked_causal_attention),
    'SDPA': d2l.sdpa_causal}, q, k, v)
```

The loop takes about 105 ms, the compiled loop 18 ms and the library's
kernel 1.4 ms: a factor of about 75 between the first and the last, for the
same arithmetic on the same card. In useful FLOPs the three run at about 2,
11 and 146 TFLOP/s, where the datasheet says 165. The last column shows what
changed. The loop launches 167 kernels per call, the compiled loop 19, and
the library one.

It is tempting to blame the launches. They are the smaller part: at the 10
to 100 µs of host time that :numref:`subsec_hw-bytes` reported for an eager
operation, 167 launches account for at most a sixth of the 105 ms. The
larger part is what each of those kernels does with memory. One chunk of
scores for this batch has $8 \cdot 4 \cdot 12{,}288 \cdot 512$ entries,
which is 0.8 GB in fp32, and nearly every kernel of the loop body reads such
an array from the card's memory, writes one, or does both. Counting the
passes (exercise :exref:`ex_lm_hw_kernels-traffic`) gives about 11 GB per
chunk and 90 GB per call. At the 950 GB/s that the previous section measured
for this card, moving 90 GB takes 95 ms. The loop is, in effect, a program
for moving scores that does some arithmetic on the side.

This was the diagnosis of :numref:`sec_attention-at-scale`: chunking bounds
the memory that the loop allocates and leaves its traffic unchanged. The
fused kernel computes the same scores and sends none of them to memory. How
does it arrange that? Can we write such a kernel ourselves? And if we can,
what keeps it at 146 TFLOP/s on a card whose datasheet says 165?

## Tiles and Reuse
:label:`subsec_lm_hw_tiles`

A GPU kernel is one function that many independent *programs* execute at the
same time. (CUDA calls them thread blocks.) Recall from
:numref:`subsec_hw-gpu` that the RTX 4090 has 128 SMs, that an SM runs
threads in warps of 32, and that its tensor cores multiply small tiles of
numbers in one instruction. A program is a handful of warps on one SM. It
owns one piece of the output, a tile, and it does three things. It loads the
operands that its tile needs from memory into the registers of the SM,
often by way of *shared memory*, the scratch space of an SM that a kernel
manages itself. It computes. And it stores the tile. Between the load and
the store the numbers are on the chip, and arithmetic on them moves no
bytes. This makes the tile the unit of reuse: the more arithmetic a program
does with each number it has loaded, the less the kernel depends on the
bandwidth of memory.

How many programs an SM can hold at once is called its *occupancy*, and the
limit is on-chip memory. An SM has a register file of 256 KiB, which is
65,536 registers of 32 bits, and a thread may use at most 255 of them. A
program of eight warps whose threads use all they may takes
$8 \cdot 32 \cdot 255 = 65{,}280$ registers and has the SM to itself. A
program of four warps that needs half as many registers per thread leaves
room for three more. Shared memory is a second limit of the same kind. The
previous section met it as part of the 128 KB of SRAM that an SM of this
card divides between shared memory and its L1 cache, and the programs on an
SM have to split it. Small programs keep an SM busy while some of them wait
for memory. Large programs hold large tiles.

A kernel usually has more tiles than the chip can run at once. The programs
are then dealt to the SMs in rounds, which are called *waves*. If the last
wave is nearly empty, most of the chip idles while it runs, and a kernel
with one tile too many takes as long as a kernel with a whole wave more.

The launch, finally, has a fixed cost: a few microseconds on the device and
tens of microseconds of host time in an eager framework. A fused kernel
incurs it once. We have just seen that for large tensors this is the lesser
saving, and that the greater one is the traffic between kernels, which
fusion removes.

### The Roof Condition for a Tile
:label:`subsec_lm_hw_tile_roof`

How large must a tile be? General kernels are difficult to reason about, so
let us start from the simplest one, the product
$\mathbf{C} = \mathbf{A}\mathbf{B}$ of an $M \times K$ matrix with a
$K \times N$ matrix. Attention will need one change to it.

A program owns a $T_m \times T_n$ tile of $\mathbf{C}$. The tile depends on
$T_m$ rows of $\mathbf{A}$ and $T_n$ columns of $\mathbf{B}$, each of length
$K$, and the program does not load them whole. It walks along $K$ in slabs
of depth $T_k$: it loads a $T_m \times T_k$ piece of $\mathbf{A}$ and a
$T_k \times T_n$ piece of $\mathbf{B}$, multiplies them on the tensor cores,
and adds the result to $T_m T_n$ accumulators that never leave the
registers. Let $b_\textrm{el}$ be the bytes per element of the operands, 2
for bf16 (the code calls it `b`). One slab loads
$b_\textrm{el} T_k (T_m + T_n)$ bytes and performs $2 T_m T_n T_k$ FLOPs, so
the intensity of the tile, in FLOPs per byte loaded, is

$$
I(T_m, T_n) \;=\; \frac{2\, T_m T_n}{b_\textrm{el}\,(T_m + T_n)},
$$

and for a square tile of side $T$ it is $T / b_\textrm{el}$. The depth of
the slab has cancelled, so how finely a kernel slices $K$ does not enter.
The formula has a familiar shape. :numref:`sec_perf_model` found that the
intensity of a whole matrix product is governed by the smallest of its
dimensions. A tile is a small matrix product, and it obeys the same rule
with the sides of the tile in place of those of the matrix: every number
that enters the registers meets $T$ partners there.

The tensor cores stay busy only if the bytes arrive fast enough. The measure
is the *ridge point* of the chip (:numref:`subsec_lm_hw_ratios`), the
arithmetic that it can do in the time it reads one byte: $R = P / \beta$ for
a peak rate $P$ and a memory bandwidth $\beta$. A tile that is fed from DRAM
keeps the tensor cores busy if its intensity reaches $R$, which for a square
tile requires

$$
T \;\ge\; b_\textrm{el} R.
$$
:eqlabel:`eq_lm_hw_tile_roof`

The $T^2$ accumulators of the tile are kept in fp32, at 4 bytes each, so
they occupy $4 T^2 \ge 4\, b_\textrm{el}^2 R^2$ bytes. This second
inequality is the one to remember. The on-chip memory that a tile needs
grows with the *square* of the ridge point. A chip generation that adds
arithmetic faster than bandwidth asks its kernels for quadratically more
room.

`tile_intensity` and `tile_roof` evaluate the two formulas, the second for
rows of the chip table of the previous section.

```{.python .input #kernels-tile-roof-def}
%%tab pytorch
def tile_intensity(Tm, Tn, b=2):  #@save
    """FLOPs per byte loaded of a Tm x Tn output tile: each K-slab of depth
    T_k brings b T_k (Tm + Tn) bytes for 2 Tm Tn T_k FLOPs."""
    return 2 * Tm * Tn / (b * (Tm + Tn))

def tile_roof(rows, b=2, rf_kib=256):  #@save
    """For each chip (a chip_specs row): the ridge R = P / beta (FLOP per
    byte, dense 16-bit), the smallest square tile T = ceil(b R) that
    reaches it from DRAM, its FP32 accumulators 4 T^2 (KiB), and the
    register file of one SM (KiB)."""
    R = rows.p16_tflops / rows.mem_bw_tbs  # TFLOP/s over TB/s
    T = np.ceil(b * R).astype(int)
    return pd.DataFrame({'ridge': R, 'T': T, 'acc_kib': 4 * T**2 / 2**10,
                         'rf_kib': rf_kib})
```

We print the intensity of four square bf16 tiles, and then the tile that
:eqref:`eq_lm_hw_tile_roof` demands on two chips: the RTX 4090 that we
measure, and the A100 whose datasheet we have quoted. (The table heads this
column "T >= bR", with $b$ for $b_\textrm{el}$.)

```{.python .input #kernels-tile-roof}
%%tab pytorch
for T in (64, 128, 256, 512):
    print(f'{T} x {T} tile: {d2l.tile_intensity(T, T):.0f} FLOP per byte')
d2l.show_table(d2l.tile_roof(specs.loc[['RTX 4090', 'A100 PCIe 40 GB']]),
               digits={'ridge': 0}, headers={
                   'ridge': 'ridge FLOP/B', 'T': 'T >= bR',
                   'acc_kib': 'accumulator KiB',
                   'rf_kib': 'register KiB/SM'})
```

A 128 × 128 tile does 64 FLOPs with every byte it loads. By its datasheet
the ridge of the RTX 4090 is at 164 FLOP/byte, so a tile that the card's
memory could keep busy would need a side of 328, and its accumulators would
occupy 420 KiB. An SM has 256 KiB of registers for everything. On the A100
the tile would be 402 wide with 631 KiB of accumulators. On neither chip
does a single tile reach the roof from DRAM.

And yet products do run at the roof: the previous section measured one at
97% of it. Something faster than DRAM must be feeding the tiles, and the
previous section found that too. The L2 cache serves working sets of a few
tens of MiB about five times as fast as DRAM. Against that rate the ridge
sits at a fifth of 164, about 33 FLOP/byte, and a tile of 128 clears it with
room to spare.

The cache can do this because tiles share their operands. Two tiles side by
side in a row of $\mathbf{C}$ need the same rows of $\mathbf{A}$, and two
tiles in a column need the same columns of $\mathbf{B}$. If the cache holds
a slab from its first use to its last, DRAM supplies every operand byte
once, which is the count behind the intensity of the whole product, and the
reads of the individual tiles are served by the cache.

There is a condition hidden in this "if". A cache keeps what was used
recently. The tiles that share a slab must therefore run at about the same
time, and what the programs of one wave read must fit into the cache
together. Kernels arrange this by the order in which they number their
programs: the matrix product in Triton's own tutorial renumbers its
programs in groups for no other reason.

A fast kernel therefore lives on two levels of reuse. The registers must
hold a tile that is large enough for the rate of the L2, and the L2 must
hold what the tiles that run together share. On this chip the first
condition is easy to meet. The second depends on the sizes of the operands
and on the order of the programs, and it is the one to check for every new
kernel. Below we test the argument with a kernel whose tile we control. At
128 × 128, DRAM alone could feed it at 64 FLOP/byte times the 0.95 TB/s that
the previous section measured for this card's memory, which is 61 TFLOP/s.

<!-- Figure slot: fig_lm_hw_tile_reuse: one output tile of a matrix
product, the two operand slabs it loads at each step along K, and the bytes
loaded against the FLOPs performed. -->

### The Shapes a Transformer Multiplies
:label:`subsec_lm_hw_gemm_shapes`

Which products does a language model ask a kernel library for? A decoder
layer multiplies its activations with four weight matrices: the projection
to queries, keys and values, which implementations fuse into one product;
the output projection of attention; the two input matrices of the gated
feed-forward layer, also fused and called gate-up below; and its output
matrix, called down. The model ends with the product by the output
embedding, the head. In the notation of the outputs, each of them multiplies
an $M \times K$ matrix of activations with a $K \times N$ weight matrix,
where $M$ is the number of tokens in the step. The attention scores are
products too, though not with weights, and we treat them later.
`gemm_shapes` lists the five products of a model with their FLOPs. (GEMM is
the traditional name of the library routine for a general matrix product.)

```{.python .input #kernels-gemm-shapes-def}
%%tab pytorch
def gemm_shapes(cfg, tokens):  #@save
    """The weight products of one forward pass over `tokens` tokens of a
    decoder (an Arch or a Transformers config): per product, the shape
    M x N x K of one layer's matmul and the GFLOP over all layers (the head
    once). The attention scores are not weight products."""
    L, d, H, H_kv, d_h, f, V, _ = d2l.arch_dims(cfg)  # _: tied or not
    products = [('QKV', (H + 2 * H_kv) * d_h, d, L), ('out', d, H * d_h, L),
                ('gate-up', 2 * f, d, L), ('down', d, f, L), ('head', V, d, 1)]
    return pd.DataFrame([
        dict(name=name, M=tokens, N=n, K=k, gflop=2 * tokens * n * k * c / 1e9)
        for name, n, k, c in products])
```

The next cell prints the products of both models together with the intensity
of the whole product, $2MNK / (b_\textrm{el}(MK + KN + MN))$, at two values
of $M$. One row is the decoding of one token for one user. With 4,096 rows
the model trains on a sequence of that length, or reads a prompt.

```{.python .input #kernels-gemm-shapes}
%%tab pytorch
b = 2  # bytes per bf16 element
table = pd.concat({name: d2l.gemm_shapes(cfg, seq).set_index('name')
                   for name, (cfg, _) in shapes.items()})
for M in (1, seq):
    table[M] = 2 * M * table.N * table.K / (
        b * (M * table.K + table.K * table.N + M * table.N))
d2l.show_table(table[['N', 'K', 'gflop', 1, seq]], digits={1: 1, seq: 0},
               headers={'gflop': 'GFLOP*', 1: 'FLOP/B, M=1',
                        seq: f'FLOP/B, M={seq:,}'})
print(f'* all layers (the head once), M = {seq:,} tokens')
```

At 4,096 rows every product lies far above the ridge of 164: from 350 to 630
FLOP/byte for the reference model, and from about 1,400 to 2,000 for
Qwen3-8B, whose matrices are wider. At one row every product stands at 1.0.
No kernel can change that. A tile cannot have more rows than the product, so
with $M = 1$ each weight that is loaded takes part in one multiplication and
one addition, and is gone. This column is the reason why decoding and
training behave like two different machines. The FLOP column says where the
weight products do their arithmetic: the two products of the feed-forward
layer carry about 60% of it in the reference model and about 70% in
Qwen3-8B. (The attention scores, which the table leaves out, are not small
at this length. In useful FLOPs they cost the reference model as much as its
gate-up product.)

Do the products above the ridge run at the roof? The previous section timed
one cubic product. `hw_shape_sweep` times each of the five products of
Qwen3-8B for $M$ between 512 and 16,384 rows, with the benchmark of
:numref:`sec_lm_accelerator_design`, and the plot draws the achieved rate
against $M$ with the datasheet peak as a dashed line.

```{.python .input #kernels-shape-sweep}
%%tab pytorch
sweep = d2l.hw_shape_sweep(cfg_8b, M=2**np.arange(9, 15))
d2l.plot_shape_sweep(sweep, specs,
                     reference=d2l.hw_campaign_log('a100-microbench'))
```

The median of the sweep is 166 TFLOP/s against the 165 of the datasheet:
the typical product of a real model runs at the roof. Points above the
dashed line are no error. The datasheet assumes a clock of 2.52 GHz, and
during the sweep the card chose clocks between 2.49 and 2.79 GHz, as the
last line but one reports.

One point is far off. The head product at 4,096 rows runs at 109 TFLOP/s, a
third below the median. This is not noise, since it repeats, and the kernel
names in the output point to the cause. The products are executed by cuBLAS,
NVIDIA's library of matrix routines, which chooses one of many precompiled
kernels for every shape. At 2,048 rows it picks a 128 × 128 tile in a
variant whose name carries `stages_32x1`. At 4,096 rows it picks the same
tile in a variant whose name lacks that part. The library is closed, so the
names are all we have, and we could not run the other variant at this shape
to see whether it would have been faster. What the names and the rates do
say is that the library picks a kernel for each shape, and that at this
shape its pick runs a third slower than its picks at the neighboring sizes.
The advice that follows is short: measure the shapes your model runs, at the
token counts at which it runs them, and do not conclude from a cubic
product. The last line of the output says that the same sweep has not been
run on an A100 (C-T2 is the code of that planned run). The end of the
section says what we expect of that chip.
<!-- campaign: lm-hw-a100-microbench-v1 -->

### Wave Quantization
:label:`subsec_lm_hw_waves`

A library hides a second effect, the wave. Take a product with
$M = K = 4{,}096$ and let the number of columns $N$ grow in steps of 64. A
kernel with one fixed 128 × 128 tile has $32 \lceil N / 128 \rceil$ tiles.
If each of the 128 SMs runs one tile at a time, a wave is 128 tiles, which
is four columns of tiles, or 512 columns of the matrix. In general a wave
covers $n_\textrm{SM} T_m T_n / M$ columns. Just past each multiple of 512 a
new wave begins with a quarter of the SMs at work and the others idle, so
the rate should drop there and then climb back: a saw-tooth with a period of
512 columns, deepest where the waves are few.

We test this with two kernels. One is cuBLAS. The other is
`d2l.tile_matmul`, a matrix product with one fixed 128 × 128 tile on eight
warps, which the library of this book writes in a dozen lines of Triton, the
language that we take up below. It is also the kernel that we promised to
hold against the 61 TFLOP/s that DRAM could feed. That an SM runs one of its
programs at a time is an assumption, though not a bold one. A program of
this kernel keeps up to three pairs of operand slabs in shared memory, each
pair 32 KiB in bf16, and an SM has 128 KB of SRAM for shared memory and L1
cache together. A second program would find no room.

```{.python .input #kernels-sawtooth}
%%tab pytorch
wave = d2l.hw_wave_sweep(M=4096, K=4096, N=range(1024, 8193, 64))
d2l.plot_wave(wave)
```

The fixed tile produces the saw-tooth, between 115 and 163 TFLOP/s, and the
measured period is 512 columns, as predicted, which confirms one program per
SM. The teeth are deepest at the left of the plot, where two or three waves
make up the product, and shallow at the right, where there are sixteen.
cuBLAS stays between 159 and 178 TFLOP/s over the whole range, and its
kernel names show three tiles across it: 128 × 128, 128 × 64 and 64 × 128. A
choice of tile for each shape is how a library can avoid a nearly empty last
wave. Wave quantization is real, then, and a kernel written by hand feels
all of it, because it has one tile unless its author provides more.

The top of each tooth settles the argument about the two levels of reuse.
There the kernel runs at 163 TFLOP/s with a tile that DRAM could feed at 61.
The other bytes come from the L2, and we can say which. Suppose that the
chip works through the launch grid in order, which CUDA does not promise. A
wave of this kernel is then four columns of tiles. Its programs read all of
$\mathbf{A}$, which is 32 MiB, and 4 MiB of $\mathbf{B}$, and together that
fits into the cache of 72 MiB. $\mathbf{A}$ stays there from wave to wave,
and each slab of $\mathbf{B}$ comes from DRAM once.

## Kernels in Triton
:label:`subsec_lm_hw_triton`

We now write kernels ourselves. In Triton the tile is the unit of
programming. We write the code of one program; its variables are tiles of
numbers that live in registers; the compiler distributes every tile over the
threads of the program and emits the instructions for the tensor cores.
Triton ships with PyTorch, whose own compiler generates Triton code for the
kernels it fuses (:numref:`sec_compilation`). Six notions are enough to read
every kernel in this chapter.

- **Program.** A kernel is launched on a grid of programs,
  `kernel[grid](...)`. `tl.program_id` tells a program its place in the
  grid, and with it which tile is its own.
- **Tile.** `tl.load` reads a whole tile from memory into registers, and
  `tl.store` writes one back. The shape of a tile is fixed when the kernel
  is compiled, which is why sizes are declared as `tl.constexpr`. A mask
  covers the elements that would lie beyond the end of an array.
- **Block pointer.** The addresses of a tile can be written as pointer
  arithmetic, a base plus a tile of offsets. For two-dimensional arrays
  there is a shorter form: `tl.make_block_ptr` describes a window of fixed
  shape into the array, and `tl.advance` slides the window.
- **Product.** `tl.dot` multiplies two tiles on the tensor cores.
- **Warp.** `num_warps` sets how many warps, and hence how many threads,
  share the tiles of one program.
- **Stage.** `num_stages` sets how many tiles of a loop the compiler keeps
  in flight, so that the next tiles are on their way from memory while the
  current ones are multiplied.

The last two are not part of a kernel's code. They are passed when the
kernel is launched, and one kernel can be compiled for any combination of
them. Triton can also choose for us: the decorator `triton.autotune` takes a
list of configurations, times each of them at the first call and keeps the
fastest. We shall search by hand instead, because the configurations that
lose are the instructive ones.

### An RMSNorm Kernel
:label:`subsec_lm_hw_rmsnorm`

Our first kernel is RMSNorm, the normalization of
:numref:`sec_transformer-block`: every row $\mathbf{x}$ of $d$ numbers is
divided by the root of its mean square and multiplied by a vector of gains,
$\mathbf{y} = \boldsymbol{\gamma} \odot \mathbf{x} / \sqrt{\operatorname{mean}(\mathbf{x}^2) + \epsilon}$.
It is the simplest kernel that still has something to fuse, a reduction over
the row followed by an elementwise operation that uses its result. One
program takes one row.

```{.python .input #kernels-rmsnorm-kernel}
%%tab pytorch
@triton.jit  #@save
def _rmsnorm_kernel(X, W, Y, d, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)  # one program per row
    cols = tl.arange(0, BLOCK)
    mask = cols < d
    x = tl.load(X + row * d + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / d + eps)
    tl.store(Y + row * d + cols, (x * r * w).to(Y.dtype.element_ty),
             mask=mask)

def triton_rmsnorm(x, weight, eps=1e-6):  #@save
    """RMSNorm over the last dimension of x in one Triton kernel (one
    program per row, FP32 accumulation)."""
    X = x.reshape(-1, x.shape[-1]).contiguous()
    Y = torch.empty_like(X)
    _rmsnorm_kernel[(X.shape[0],)](X, weight, Y, X.shape[1], eps,
                                   BLOCK=triton.next_power_of_2(X.shape[1]))
    return Y.view_as(x)
```

Read the kernel from the top. The program asks which row is its own.
`X + row * d + cols` is a tile of addresses, one for each element of the
row, and `tl.load` fetches them all. `BLOCK` is the length of the row
rounded up to a power of two, and the mask blanks the surplus. From there to
the `tl.store`, the row is in registers: the sum of squares, the reciprocal
root and the scaling touch no memory. The kernel reads $\mathbf{x}$ once and
writes $\mathbf{y}$ once, and the computation cannot be done with fewer
bytes. The launcher below the kernel starts one program per row.

For comparison we need the same computation as one writes it in PyTorch,
where every operation is a kernel of its own that reads an array and writes
one.

```{.python .input #kernels-rmsnorm-formula}
%%tab pytorch
def rms_norm_formula(x, weight, eps=1e-6):  #@save
    """RMSNorm as written: x / sqrt(mean(x^2) + eps) * weight."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight
```

We check the kernel against PyTorch's `F.rms_norm` on the activations of 8
sequences of 4,096 tokens at width 4,096, an array of 512 MiB in fp32. Then
we time four versions: our kernel, the formula, the formula under
`torch.compile`, and `F.rms_norm` itself, which is a fused kernel written by
the developers of PyTorch. The rate divides the bytes that have to move, one
read and one write of the array, by the time, and the table compares it with
the 950 GB/s at which the previous section read this card's memory. Before
looking, count the passes of the formula over an array of this size: the
square reads and writes one, the mean reads one, and each of the two
multiplications reads and writes one. That makes seven passes where two are
needed, so the formula should take about 3.5 times as long as a fused
kernel.

```{.python .input #kernels-rmsnorm-check}
%%tab pytorch
d = 4096
x = torch.randn(8 * 4096, d, device='cuda')  # 8 sequences of 4,096 tokens
w = torch.randn(d, device='cuda')
d2l.check_close(d2l.triton_rmsnorm(x, w), F.rms_norm(x, (d,), w, eps=1e-6),
                atol=1e-5)
norms = d2l.time_fns({
    'Triton': d2l.triton_rmsnorm, 'formula': d2l.rms_norm_formula,
    'formula, compiled': torch.compile(d2l.rms_norm_formula),
    'F.rms_norm': lambda x, w: F.rms_norm(x, (d,), w, eps=1e-6)},
    x, w, nbytes=2 * x.nbytes)
```

The kernel agrees with PyTorch's to $2 \cdot 10^{-6}$. It moves 906 GB/s,
95% of what the card's memory delivers. For a kernel that has to read and
write every byte, this is the roof. The formula launches six kernels and
takes 3.4 times as long, close to the 3.5 that we counted. Now look at the
third row. The compiled formula is one kernel and runs at 902 GB/s, the same
rate as ours within noise. For a chain of elementwise operations around one
reduction, the compiler writes the kernel that we wrote. We wrote ours to
learn the language, and nobody should write this one again. The last row is
a surprise. PyTorch's own fused kernel reaches 660 GB/s, about 70% of the
read rate, well below both. We have not measured why. The first thing to
check would be whether it passes over the array a third time.

### A Fused Attention Kernel
:label:`subsec_lm_hw_flash_kernel`

For attention the compiler will not write the kernel, as the last part of
this section shows, so here the work is worth doing. The design is that of
FlashAttention-2 :cite:`Dao.2024`, and it needs one change to the tiled
matrix product. There, the accumulators of a program stayed in registers
while slabs of both operands passed through. Here, a program owns a tile of
queries, `block_q` consecutive rows of one head. It keeps in registers the
queries themselves and the three running statistics of the online softmax
for its rows, and tiles of `block_k` keys and values pass through. For each
of them the program computes a tile of scores with `tl.dot`, updates the
maximum and the sum, turns the scores into weights, and adds the weights
times the tile of values to the accumulator with a second `tl.dot`. A score
exists only in a register, and only until the next tile of keys arrives.
When the keys are exhausted, the program divides the accumulator by the sum,
stores its tile of the output, and ends.

The order of the two loops is what this design changed. The first
FlashAttention :cite:`Dao.Fu.Ermon.ea.2022` put the loop over the tiles of
keys outside and the loop over the tiles of queries inside, so the partial
output and the statistics of a query tile went to memory and came back once
for every tile of keys. :citet:`Dao.2024` exchanged the two loops. A query
tile then belongs to one program from start to finish, its statistics stay
in registers, and the query tiles of one head run in parallel on different
SMs with nothing to tell each other. The division by $s$ is also postponed
to the end. By its author's measurement, the result reaches 50 to 73% of the
peak rate of an A100.

Four details complete the kernel. First, the grid has two axes, the query
tiles along the sequence and the pairs of sequence and head. Programs never
talk to each other, since every query row is finished by the program that
owns it. Second, causal masking sorts the tiles of keys into three kinds.
Tiles that end before the first query of the program need no mask. Tiles
that cross the diagonal are masked element by element. Tiles that begin
after the last query of the program are never loaded, and this *causal
skip* saves half of the work. The kernel has one loop for each of the first
two kinds. Both call the same helper, `_attend`, and a compile-time constant
switches the mask, so that the loop without a mask contains no trace of one.
Third, grouped heads cost one line: query head $h$ reads the keys and values
of head $\lfloor h / g \rfloor$ when $g$ query heads share a key–value head.
Fourth, the exponentials are computed as powers of two, with the factor
$\log_2 e$ folded into the scale of the scores. The exponential of the
hardware computes powers of two, so this saves one multiplication per score.

The next cell is long. A kernel is read as a whole, the way one reads a
proof, and cutting it into three cells would hide the two loops that are its
point. Read `_attend` against the recurrence at the start of the section:
`m`, `s` and `acc` are $m$, $s$ and $\mathbf{o}$.

<!-- Figure slot: fig_lm_hw_flash_tiles: a query tile sweeping the tiles of
keys and values with the running maximum, sum and accumulator in registers;
the tiles beyond the diagonal, which the causal skip never loads, shaded. -->

```{.python .input #kernels-flash-kernel}
%%tab pytorch
@triton.jit  #@save
def _attend(q, K_tile, V_tile, m, s, acc, start, rows, N, scale,
            MASK: tl.constexpr, CAUSAL: tl.constexpr, BLOCK_K: tl.constexpr):
    """One key-value tile of the online softmax of a query tile."""
    k = tl.load(K_tile, boundary_check=(0,))
    a = tl.dot(q, tl.trans(k)) * scale  # scores in log2 units
    if MASK:  # a tile on the diagonal, or past the last key
        cols = start + tl.arange(0, BLOCK_K)
        keep = cols[None, :] < N
        if CAUSAL:
            keep = keep & (rows[:, None] >= cols[None, :])
        a = tl.where(keep, a, float('-inf'))
    m_new = tl.maximum(m, tl.max(a, axis=1))
    alpha = tl.exp2(m - m_new)  # rescale the past
    p = tl.exp2(a - m_new[:, None])
    v = tl.load(V_tile, boundary_check=(0,))
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return m_new, s * alpha + tl.sum(p, axis=1), acc

@triton.jit  #@save
def _flash_fwd_kernel(Q, K, V, O, sm_scale, N, H, GROUP: tl.constexpr,
                      D: tl.constexpr, BLOCK_Q: tl.constexpr,
                      BLOCK_K: tl.constexpr, CAUSAL: tl.constexpr):
    i, bh = tl.program_id(0), tl.program_id(1)  # query tile, (batch, head)
    b, h = bh // H, bh % H
    q_base = bh * N * D
    kv_base = (b * (H // GROUP) + h // GROUP) * N * D  # the shared KV head
    Q_tile = tl.make_block_ptr(Q + q_base, (N, D), (D, 1), (i * BLOCK_Q, 0),
                               (BLOCK_Q, D), (1, 0))
    K_tile = tl.make_block_ptr(K + kv_base, (N, D), (D, 1), (0, 0),
                               (BLOCK_K, D), (1, 0))
    V_tile = tl.make_block_ptr(V + kv_base, (N, D), (D, 1), (0, 0),
                               (BLOCK_K, D), (1, 0))
    q = tl.load(Q_tile, boundary_check=(0,))
    m = tl.full([BLOCK_Q], float('-inf'), tl.float32)
    s = tl.zeros([BLOCK_Q], tl.float32)
    acc = tl.zeros([BLOCK_Q, D], tl.float32)
    scale = sm_scale * 1.4426950408889634  # e^x = 2^(x log2 e)
    rows = i * BLOCK_Q + tl.arange(0, BLOCK_Q)
    if CAUSAL:  # full tiles below the diagonal, then the diagonal tiles
        lo = i * BLOCK_Q // BLOCK_K * BLOCK_K
        hi = tl.minimum((i + 1) * BLOCK_Q, N)  # later keys: skipped
    else:
        lo, hi = N // BLOCK_K * BLOCK_K, N
    for start in range(0, lo, BLOCK_K):
        m, s, acc = _attend(q, K_tile, V_tile, m, s, acc, start, rows, N,
                            scale, False, CAUSAL, BLOCK_K)
        K_tile = tl.advance(K_tile, (BLOCK_K, 0))
        V_tile = tl.advance(V_tile, (BLOCK_K, 0))
    for start in range(lo, hi, BLOCK_K):
        m, s, acc = _attend(q, K_tile, V_tile, m, s, acc, start, rows, N,
                            scale, True, CAUSAL, BLOCK_K)
        K_tile = tl.advance(K_tile, (BLOCK_K, 0))
        V_tile = tl.advance(V_tile, (BLOCK_K, 0))
    O_tile = tl.make_block_ptr(O + q_base, (N, D), (D, 1), (i * BLOCK_Q, 0),
                               (BLOCK_Q, D), (1, 0))
    tl.store(O_tile, (acc / s[:, None]).to(O.dtype.element_ty),
             boundary_check=(0,))

def flash_attention_triton(q, k, v, causal=True, block_q=128,  #@save
                           block_k=64, num_warps=4, num_stages=2):
    """Attention forward of q (B, H, N, d) against k and v (B, H_kv, N, d)
    in one Triton kernel: one program per query tile and head, the online
    softmax over key-value tiles; no dropout, no backward. Offsets are
    32-bit: each tensor holds fewer than 2^31 elements."""
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    B, H, N, D = q.shape
    o = torch.empty_like(q)
    grid = (triton.cdiv(N, block_q), B * H)
    _flash_fwd_kernel[grid](q, k, v, o, 1 / math.sqrt(D), N, H,
                            GROUP=H // k.shape[1], D=D, BLOCK_Q=block_q,
                            BLOCK_K=block_k, CAUSAL=causal,
                            num_warps=num_warps, num_stages=num_stages)
    return o
```

The launcher at the end sets up the grid and passes the tile sizes together
with `num_warps` and `num_stages`. The kernel has no dropout and no backward
pass; exercise :exref:`ex_lm_hw_kernels-backward` takes up the latter.

Is the kernel right? We compare it with attention computed in fp32 from the
full score matrix. A bitwise comparison with the library's kernel would be
the wrong test, because both multiply in bf16 and add in different orders,
and our own order changes with the tile size. `attention_error` reports the
largest error relative to the largest output, and we accept 2%.

```{.python .input #kernels-flash-check}
%%tab pytorch
for name, shape in shapes.items():
    d2l.attention_error(d2l.flash_attention_triton, shape, seq, name=name)
```

At both shapes the error is about $2 \cdot 10^{-3}$ of the largest output, a
tenth of what we allowed, and the size one expects of products in a format
with eight significant bits.

Before we time the kernel, let us predict where it stands against the roof.
Take a sequence of $L$ tokens and query tiles of $T_q$ rows. Every query
tile reads all the keys and values of its head once, so the kernel reads
them $L / T_q$ times over. That is $(L / T_q) \cdot 2 L d_h b_\textrm{el}$
bytes for the $4 L^2 d_h$ FLOPs of the two products, and the intensity
against DRAM is

$$
\frac{4 L^2 d_h}{(L / T_q)\; 2 L d_h\, b_\textrm{el}}
\;=\; \frac{2\, T_q}{b_\textrm{el}}.
$$

The sequence length, the head dimension and the size of the key tile have
all dropped out, and the causal skip halves the FLOPs and the bytes alike.
This is the one change to the tile formula that we announced. In a matrix
product both operands stream past the accumulators, and a square tile of
side $T$ reaches $T / b_\textrm{el}$. Here the queries are loaded once and
stay. Only keys and values stream, and every byte of them meets all $T_q$
rows of the tile, which gives twice the intensity for the same side.

For 128-row tiles in bf16 that is 128 FLOP/byte, still below the ridge of
164. If every re-read came from DRAM, the roofline would hold the kernel to
$128 \times 0.95$ TB/s, about 122 TFLOP/s, and with 64-row tiles to 61. Now
recall the first table of the section. One head's keys and values are 1 or 2
MiB. They enter the cache from DRAM once, and every query tile that attends
to this head reads them from there: 32 tiles of 128 rows for each of the
three or four query heads that share it. The condition that we met for the
matrix product, that the L2 holds what the tiles that run together share,
is satisfied whatever the order of the programs. All the keys and values of
one call, 32 MiB for the reference batch and 16 MiB for Qwen3-8B, are
smaller than the cache. (Exercise :exref:`ex_lm_hw_kernels-long-context`
takes up a case where they are not.) The kernel should therefore run near
the compute roof, and the height of its tile should matter little.

### Tile Size, Warps and the Library Kernel
:label:`subsec_lm_hw_kernel_sweep`

`flash_sweep` times the kernel for query tiles of 64 and 128 rows, key tiles
of 32, 64 and 128 rows and 4 or 8 warps, twelve configurations at each
shape, against the library's kernel and the compiled loop of the opening.
The table keeps the three fastest configurations and the slowest one for
each shape.

```{.python .input #kernels-flash-sweep}
%%tab pytorch
flash = d2l.flash_sweep(shapes, seq, block_q=(64, 128), block_k=(32, 64, 128),
                        num_warps=(4, 8))
```

This is the result of the section. At the reference shape our best
configuration runs at 148 TFLOP/s and the library's kernel at 146: fewer
than sixty lines of Triton match the kernel that ships with PyTorch. The two
percentage points between them are no victory. They are within the noise of
the sweep, and the best of twelve timings is flattered by its selection when
it is held against a single one. At the shape of Qwen3-8B the best
configuration reaches 133 against 144, a little over nine tenths. The
compiled loop is seven to thirteen times slower than the library's kernel.
And the prediction held: with 64-row tiles, which DRAM could feed at 61
TFLOP/s, the kernel runs at 146. The keys and values are coming from the L2.

So does attention keep the 97%? It does not. In useful FLOPs the library's
kernel runs a little under nine tenths of the datasheet rate at both shapes,
at 146 and 144 of 165 TFLOP/s, and ours does the same at the reference
shape, while plain products came within a few percent of that rate. Where
does the tenth go? One part we can compute. The tiles on the diagonal
produce scores that the mask then discards, and the useful count gives no
credit for them; for 128-row tiles at this length they are 3% of the
arithmetic. The rest we have not taken apart. The likeliest part is the
softmax: between the two products of every pair of tiles a program takes
maxima, exponentials and sums on the ordinary arithmetic units, and within
one warp these instructions do not overlap with its products. The causal
skip and the recurrence add two costs of their own. The programs differ
greatly in length, since the first query tile reads 128 keys and the last
all 4,096, and every step rescales the whole accumulator.

The table also carries a warning. The slowest configurations run at less
than half the speed of the fastest, and they are not exotic: a 64-row tile
on 8 warps. So the sizes need to be understood, and the compiler gives us
the means. For every compiled configuration Triton records how many
registers a thread uses, and how many 32-bit words it had to *spill*. A
spilled value is one for which no register was left; the thread keeps it in
memory and loads it back when it is needed. `triton_spills` prints both
numbers next to the measured rates, with "ref" for the reference shape, "8B"
for Qwen3-8B and "w4" for 4 warps.

```{.python .input #kernels-spill}
%%tab pytorch
d2l.triton_spills(d2l.flash_attention_triton, flash)
```

A tile has to fit its threads, as it has to fit its SM. Where the register
count stands at 255, a thread has used all that it may have, and the
arithmetic of :eqref:`eq_lm_hw_tile_roof` returns in miniature. At head
dimension 128, the accumulator of a 128-row query tile holds 16,384 fp32
numbers and the scores of a 128 × 128 tile as many again. Together they take
128 KiB, half of the register file of an SM, before any operand is counted.
Four warps are 128 threads, so each thread would have to hold 256 of these
numbers in its 255 registers. The compiler spills 248 words per thread, and
the configuration runs at 75 TFLOP/s. On 8 warps the same tile is spread
over twice as many threads, spills 22 words, and is the fastest
configuration of its column at 133.

A few spilled words are harmless and a hundred are not, as far as this table
can tell. Among the configurations with 128-row query tiles, those that
spill between 1 and 99 words run at 98 to 100% of the best one at both
shapes, and the best ones themselves spill 10 and 22 words. Those that spill
100 words or more run at 84% of the best at the reference shape and at 57 to
80% for Qwen3-8B. The rule runs in one direction only. A configuration
without a spill is not thereby fast: at the reference shape the 128-row
tiles on 8 warps spill nothing and run at 84 and 87% of the best. The
configurations also differ in tile and warps as well as in spills, so the
percentages do not isolate the effect of a spill. They are a rule of thumb
for reading the compiler's report.

The height of the query tile matters little at the reference shape, as the
byte count said it would once the keys and values sit in the L2. Five of the
six configurations on 4 warps lie within 3% of each other, from 64 × 32 to
128 × 64. A reader who expects a taller query tile to be faster until the
registers run out will not find that here.

The table also holds results that we cannot explain, and we list them in one
place so that nobody takes them for understood. The strongest effect of the
whole table is among them: at the reference shape a 64-row tile on 8 warps
runs at about half the speed of the same tile on 4, without a single spill,
and for Qwen3-8B only the smallest tile is halved. The spill-free 128-row
tiles on 8 warps that we have just met lose an eighth to a sixth at the
reference shape, and the compiler's report shows no reason. At head
dimension 128 the taller tile is the better one wherever it does not spill
heavily, for example 132 against 116 TFLOP/s for a key tile of 32 on 4
warps, although the byte count gives it no advantage. And the kernel that
matches the library's at the reference shape stops at nine tenths of it at
head dimension 128, where every 128-row configuration has its threads at 255
registers. Registers and spills are not the whole account of a kernel's
speed. What the table supports as advice is modest: give a 64-row tile 4
warps, give a 128-row tile at head dimension 128 its 8, and run the sweep
before trusting either rule on another chip.

## Limits of the Compiler
:label:`subsec_lm_hw_compiler_limits`

We began with a compiled loop that was nearly six times faster than the
eager one and thirteen times slower than a fused kernel. What did the
compiler do, and why did it stop there? `inductor_kernels` runs the compiled
loop under the profiler and lists the kernels that one call launches.
Inductor, the part of `torch.compile` that generates kernels
:cite:`Ansel.Yang.He.ea.2024`, names each of its kernels after the
operations it fused, so the names are a record of its decisions.

```{.python .input #kernels-inductor-kernels}
%%tab pytorch
d2l.inductor_kernels(torch.compile(d2l.chunked_causal_attention), q, k, v)
```

Of 167 launches, 19 remain. Sixteen are matrix products from the library,
one for the scores and one for the weighted values of each of the eight
chunks. The other three are kernels that Inductor generated, and between
them they hold the softmax arithmetic of all eight chunks: the mask, the
maxima, the exponentials, the sums and the rescaling. This is fusion as
:numref:`sec_compilation` described it, and it removes most of the traffic
of the eager loop. But look at what it implies. A reduction kernel that
serves eight chunks needs the scores of all eight at once. The compiled
program therefore computes all the scores first, 3.2 GB of them in bf16 at
this shape, then the softmax, then the eight products with the values. The
compiler has undone the chunking. The score matrix that the online softmax
was invented to avoid is back in memory, whole.

The reason lies in what a compiler of this kind can see. It fuses operations
that are elementwise or reductions, because for those one pass over the data
is known to suffice. A matrix product it hands to the library, as a closed
box with tiles of its own. To arrive at our kernel, it would have to open
two such boxes and tile them anew around the softmax between them, so that a
tile of scores is produced, consumed and forgotten inside one program. That
is a different algorithm, and it took its inventors a paper to find
:cite:`Dao.Fu.Ermon.ea.2022`. The option `mode='max-autotune'` does not
change this. It tries several tiles for each single product and leaves the
chain of products as it is (exercise :exref:`ex_lm_hw_kernels-autotune`).

The division of labor is therefore clear. Chains of elementwise operations
and reductions belong to the compiler, which matched our RMSNorm kernel. A
kernel is worth writing by hand where a large intermediate result lies
between two matrix products and the algorithm allows it to be consumed tile
by tile.

Our kernel is a forward pass for a chip of 2022, and two lines of work go
beyond it. FlashAttention-3 :cite:`Shah.Bikshandi.Zhang.ea.2024` adapts the
same schedule to a faster chip. The ridge of the H100 lies at 295 FLOP/byte,
nearly twice ours, and by its authors' measurement FlashAttention-2 uses
only about 35% of that chip. The H100 has a unit that copies tiles from
memory into shared memory on its own, the Tensor Memory Accelerator. The new
kernel specializes its warps: some only issue such copies and the others
only compute, so that loading and arithmetic overlap, and the softmax of one
tile runs while the tensor cores multiply the next. The softmax, the
likeliest cause of the gap that we could not close, is hidden behind the
products. The paper reports up to 75% of the peak rate of the H100. Neither
the RTX 4090 nor the A100 has the copy unit, so this kernel stays prose
here.

The other line carries the idea to the rest of a training step, and the
clearest case is the loss. The head product writes one logit for every token
and every entry of the vocabulary. For 4,096 tokens of Qwen3-8B that is
$4{,}096 \times 151{,}936$ numbers, 2.5 GB in fp32, which the cross-entropy
then reads back several times. A fused implementation computes the logits
for a chunk of tokens, takes from them the loss and the gradient, and
discards them, so that the matrix of logits never exists as a whole. Liger
Kernel :cite:`Hsu.Dai.Kothapalli.ea.2024` is a collection of Triton kernels
for training that contains this cross-entropy and fused versions of RMSNorm
and of the rotary position encoding. In each of them a large intermediate
result is consumed where it is produced.

## The Same Kernels on an A100
:label:`subsec_lm_hw_kernels_a100`

Everything measured in this section was measured on one RTX 4090. The A100
PCIe 40 GB of the previous section has 108 SMs instead of 128, an L2 cache
of 40 MB, a little more than half of ours, a higher ridge point of 201
FLOP/byte, and the same 256 KiB of registers in each SM. The measurements of
this section have not been repeated on it, and the cell below prints one
status line in place of a table. One thing we know about that chip without a
run. Its roof tile of 402, with 631 KiB of accumulators, fits the registers
even less than ours does, so its kernels depend on its L2 as ours do. That
is arithmetic on a datasheet, and it has three consequences that a run can
contradict.

The fixed 128 × 128 tile, which DRAM alone could feed at $64 \times 1.555$
TB/s, about 100 TFLOP/s, should run well above that rate. If it does not,
the L2 of the A100 is not doing for this kernel what ours does. The
saw-tooth of the same kernel should have teeth 384 or 512 columns apart and
432 columns apart on average, which is $108 \cdot 128 \cdot 128 / 4{,}096$.
The spacing is uneven because the tiles come 32 at a time, one column of
tiles for every 128 columns of the matrix, while a wave takes 108 of them,
so that a new wave begins after three or four columns of tiles. On our card
a wave is four columns of tiles, and the period is a clean 512. An average
of 864 columns would mean that an SM of the A100 holds two of these
programs. Finally, one head's keys and values, 1 or 2 MiB, are about 5% of
that L2 at most, so we expect our attention kernel near the library's
again. The bar that we set before any run is wider: within a factor of two
of the library's kernel at both shapes, and at least ten times faster than
the eager loop. A ratio outside these bounds would send us back to the
kernel. We make no prediction for the dip of the head product at 4,096 rows.
It belongs to one library's choice for one shape on one chip.

The measurements of this section, repeated on one A100 PCIe 40 GB, settle
all three. Until then the numbers of this section are those of an RTX 4090
and of no other chip.
<!-- campaign: lm-hw-a100-microbench-v1 -->

```{.python .input #kernels-a100-twin}
%%tab pytorch
d2l.flash_sweep_table(d2l.hw_campaign_log('a100-microbench'))
```

An A100 will change the numbers of this section. It will not change what
they rest on: every product here had thousands of rows, and with thousands
of rows the roof is within reach, for a library's matrix routines on most
shapes and for sixty lines of Triton on attention, which no matrix routine
covers. Take the rows away and all of it is gone. A decode step multiplies
every weight matrix with one row for each user. For one user that is 1 FLOP
per byte, and for 64 users it is about 64: the only reuse in a decode step
is the reuse across users, and no tile, cache or compiler can add reuse that
the workload does not contain. What sets the speed then is the subject of
the next section, and the kernels that serve decoding, which
:numref:`sec_lm_decode_kernels` writes in the vocabulary of this section,
start from that fact.

## Summary

A kernel is a schedule of tiles through the memory hierarchy, and its speed
is set by how many FLOPs each byte takes part in while it is on the chip:
$T / b_\textrm{el}$ for a square tile of a matrix product. A tile that DRAM
alone could keep busy needs a side of $b_\textrm{el} R$ and accumulators
that grow with the square of the ridge point, more than the registers of an
SM hold on the RTX 4090 and on the A100. Kernels reach the roof because the
L2 cache keeps what the tiles that run together share: a fixed 128 × 128
tile runs at up to 163 TFLOP/s where DRAM could feed it at 61, and at 115
when its last wave is nearly empty. In Triton, fewer than sixty lines that
keep a tile of queries and the statistics of the online softmax in registers
match PyTorch's FlashAttention kernel at the reference shape and reach nine
tenths of it at the shape of Qwen3-8B. Attention does not keep the 97% of a
plain product: the library's kernel runs a little under nine tenths of the
datasheet rate, which at the reference shape is still about 75 times faster
than the same algorithm as a loop of framework operations. A compiler fuses
elementwise chains and reductions as well as we do by hand, it does not tile
a chain of matrix products across a softmax, and neither we nor the compiler
can help a product with one row.

## Exercises

1. **The traffic of the loop.** Take the reference shape of this section,
   with 8 sequences, 4 key–value heads, 12,288 stacked query rows and chunks
   of 512 keys.
    1. List the operations in the loop body of `chunked_causal_attention`
       that read or write an array with one entry per score of a chunk, and
       the bytes each of them moves (such an array has 0.4 GB in bf16 and
       0.8 GB in fp32). Confirm the 11 GB per chunk quoted in the text.
    1. Predict the time of one call at 950 GB/s and compare it with the
       measured 105 ms. Which operations did your count leave out, and are
       they large enough to explain the difference?
    1. Repeat the count for the compiled loop, using the list of kernels
       that `inductor_kernels` printed: each array of scores or weights is
       now written once and read once or twice. Compare your prediction
       with the measured 18 ms.
   :exlabel:`ex_lm_hw_kernels-traffic`

1. **Shapes of a tile.**
    1. Show that among all tiles with a given number of accumulators
       $T_m T_n$, the square one has the largest intensity.
    1. The compiled loop ran one of its products with a library tile of
       256 × 128. What is its intensity in bf16, and at which rate could
       DRAM feed it on the RTX 4090?
    1. Operands of 8 bits have $b_\textrm{el} = 1$, and the previous
       section measured the 8-bit peak rate at twice the bf16 rate. Show
       that the tile demanded by :eqref:`eq_lm_hw_tile_roof` has the same
       side and the same accumulators as for bf16. Explain in one sentence
       why a narrower format does not make the roof easier to reach.
   :exlabel:`ex_lm_hw_kernels-tile-shapes`

1. **Keys and values at a long context.** Consider Qwen3-8B on one sequence
   of 32,768 tokens with the kernel of this section and 128-row query tiles.
    1. How often does the kernel read the keys and values of a head, and
       what is its intensity against DRAM?
    1. How many bytes are the keys and values of one head, and those of all
       8 key–value heads? Compare both with the 72 MiB of the L2.
    1. [code] Suppose that programs start in the order of the launch grid,
       so that the query tiles of one head come before those of the next.
       Explain why this order matters for the conclusion you draw from the
       previous part. Then time the kernel at 4,096 and at
       32,768 tokens with `d2l.attention_inputs` and `d2l.Benchmark`, and
       compare the two rates in useful FLOPs.
   :exlabel:`ex_lm_hw_kernels-long-context`

1. [code] **One tile too many.** Let $n_\textrm{SM}$ be the number of SMs of
   your GPU (128 on an RTX 4090, 108 on an A100).
    1. `d2l.tile_matmul` uses a tile of 128 × 128. For $K = 4{,}096$ and
       $N = 128$, how many tiles and how many waves does a product with
       $M = 128\, n_\textrm{SM}$ rows have? And one with 128 rows more?
    1. Predict the ratio of the two times, then measure it with
       `d2l.Benchmark`.
    1. Run the larger product with `tile=(128, 64)`. How many tiles are
       there now, and what do you measure? State what a kernel with a
       choice of tiles should do at this shape.
    1. In the wave experiment of this section, every 128 columns of
       $\mathbf{B}$ add 32 tiles. For a chip with 108 SMs that holds one
       program per SM, at which numbers of columns does a new wave begin?
       Show that the teeth of the saw-tooth are 384 or 512 columns apart
       and 432 apart on average. Which of the first five is the deepest?
   :exlabel:`ex_lm_hw_kernels-wave`

1. **Occupancy of the attention kernel.** Use the register counts of the
   spill table at the reference shape.
    1. How many programs of the configuration 64 × 32 on 4 warps fit into
       the 65,536 registers of an SM? How many of the configuration
       128 × 128 on 8 warps?
    1. How many programs does the launch grid have for each of the two
       configurations at the reference shape, and how many waves do they
       make?
    1. With the causal skip, the program of query tile $i$ (counted from
       zero) reads the keys of the first $i + 1$ query tiles. What is the
       ratio of the longest program to the average one? Explain why wave
       quantization matters less for this kernel than for the fixed tile of
       a matrix product.
   :exlabel:`ex_lm_hw_kernels-occupancy`

1. **The backward pass.** :numref:`sec_attention-at-scale` noted that
   FlashAttention stores only the log-normalizer $m + \log s$ of every query
   and recomputes the scores during backpropagation.
    1. Given the gradient with respect to the output, write the gradients
       with respect to $\mathbf{V}$, the scores, $\mathbf{Q}$ and
       $\mathbf{K}$ for one pair of a query tile and a key tile. Count the
       matrix products, including the one that recomputes the scores, and
       predict the ratio of backward to forward time.
    1. Which of these gradients are accumulated over query tiles, and which
       over key tiles? What does this mean for the rule that every program
       finishes its own tile, and how many kernels does a backward pass
       need?
    1. [code] The fused-attention tutorial of the Triton documentation
       contains a backward pass. Its kernels expect as many key–value
       heads as query heads, so expand the keys and values of the
       reference shape first (`repeat_interleave(3, dim=1)`). Time the
       forward and the backward kernel and compare the ratio with your
       prediction.
   :exlabel:`ex_lm_hw_kernels-backward`

1. [code] **Autotuning the compiled loop.** Compile
   `d2l.chunked_causal_attention` with `mode='max-autotune'`.
    1. Time it at the reference shape and list its kernels with
       `d2l.inductor_kernels`. Which lines of the list have changed, and
       which have not?
    1. Explain why no choice of tiles for a single matrix product can
       remove the 3.2 GB of scores that the compiled loop keeps in memory.
    1. Reduce the chunk to 64 keys and measure the time and the peak
       memory (`d2l.peak_memory`) of the eager and of the compiled loop.
       What changes for each of them, and why?
   :exlabel:`ex_lm_hw_kernels-autotune`

1. **A norm fused into a projection.** A decoder layer applies RMSNorm and
   then the projection to queries, keys and values. Fusing the two saves one
   write of the normalized activations and one read.
    1. For 4,096 tokens of Qwen3-8B in bf16, compute the bytes that fusion
       saves and the time they take at 950 GB/s. Compare with the time of
       the projection at 160 TFLOP/s. How large can the gain be?
    1. Repeat the computation for one token. Which bytes dominate the step
       now?
    1. The norm of a row is a sum over all $K$ columns, while a tile of the
       product walks along $K$ in slabs. Describe a fused kernel that is
       correct. Must a program compute the norms of its rows before its
       first slab, or can it gather them during the walk and apply them at
       the end? (The gains multiply columns and the norms divide rows.) In
       either design, how often is the norm of one row computed across the
       tiles of that row, and from which level of memory are its bytes
       served?
    1. [code] Write the kernel, starting from the kernel behind
       `d2l.tile_matmul`, and measure it against the two separate kernels.
   :exlabel:`ex_lm_hw_kernels-fused-norm`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §22.2]{.kicker}

Kernels, Tiles and Fusion<br>**tiles and reuse · the roof condition · wave quantization · Triton · a fused attention kernel · limits of the compiler**
:::
:::

::: {.slide title="One Attention Layer, Three Ways: a Factor of 75"}
[The question]{.kicker}

Attention of the reference model (12 query heads, 4 key–value heads, head
dimension 64) on 8 sequences of 4,096 tokens. The arithmetic is the same in
all three rows. Rates count useful FLOPs: only scores below the diagonal get
credit.

@!kernels-three-ways

::: {.d2l-note}
A loop of framework operations, the same loop compiled, and SDPA: PyTorch's
`scaled_dot_product_attention`, a fused kernel. What does the fused kernel
do differently, and can we write it?
:::
:::

::: {.slide title="The Eager Loop Is a Program for Moving Scores"}
[Where the 105 ms go]{.kicker}

- One chunk of scores has $8 \cdot 4 \cdot 12{,}288 \cdot 512$ entries:
  0.8 GB in fp32. The loop body passes over such arrays until about 11 GB
  per chunk and 90 GB per call have moved.
- The card reads its memory at 950 GB/s, so 90 GB take 95 ms. Launching 167
  kernels accounts for at most a sixth of the time.

| version | kernels per call | where a score lives | ms |
|---|---|---|---|
| eager loop | 167 | in DRAM, read and written by kernel after kernel | 105 |
| compiled loop | 19 | in DRAM, all chunks at once (3.2 GB in bf16) | 18 |
| fused kernel | 1 | in a register, until the next tile of keys arrives | 1.4 |
:::

::: {.slide title="A Kernel Is Many Programs, Each Owning a Tile"}
[Vocabulary]{.kicker}

Between its load and its store a program's numbers are on the chip, and
arithmetic on them moves no bytes. The tile is the unit of reuse.

| term | meaning | on the RTX 4090 |
|---|---|---|
| program | one instance of the kernel, a few warps on one SM (a thread block in CUDA) | 128 SMs, 32 threads per warp |
| tile | the piece of the output a program owns; its operands pass through registers | tensor cores multiply tiles |
| occupancy | programs an SM holds at once, limited by its registers and shared memory | 65,536 registers per SM, at most 255 per thread |
| wave | one round of programs dealt to the SMs | a nearly empty last wave idles most SMs |
| launch | fixed cost of starting a kernel | microseconds on the device, tens in eager mode |
:::

::: {.slide title="Tile Intensity: FLOPs per Byte Loaded"}
[The derivation]{.kicker}

A program owns a $T_m \times T_n$ tile of $\mathbf{C} = \mathbf{A}\mathbf{B}$
and walks along $K$ in slabs of depth $T_k$.

- One slab loads $b_\textrm{el} T_k (T_m + T_n)$ bytes and performs
  $2 T_m T_n T_k$ FLOPs, with $b_\textrm{el}$ bytes per element:

$$I(T_m, T_n) = \frac{2\, T_m T_n}{b_\textrm{el}\,(T_m + T_n)}, \qquad I = \frac{T}{b_\textrm{el}} \ \textrm{for a square tile}$$

- The slab depth cancels. A tile is a small matrix product: every number
  loaded meets $T$ partners.
- The ridge point $R = P / \beta$, peak rate over memory bandwidth, is the
  arithmetic a chip can do while it reads one byte. To reach it from DRAM, a
  square tile needs $T \ge b_\textrm{el} R$ and
  $4 T^2 \ge 4 b_\textrm{el}^2 R^2$ bytes of fp32 accumulators.

::: {.d2l-note .rule}
The on-chip memory a tile needs grows with the square of the ridge point.
:::
:::

::: {.slide title="No Single Tile Reaches the Roof from DRAM"}
[The roof condition in numbers]{.kicker}

Intensity of square bf16 tiles, and the tile each chip would need (the
header writes $b$ for $b_\textrm{el}$):

@!kernels-tile-roof

::: {.d2l-note .warn}
RTX 4090: a side of 328 with 420 KiB of accumulators. A100: 402 with
631 KiB. An SM has 256 KiB of registers for everything.
:::
:::

::: {.slide title="Two Levels of Reuse: Registers and the L2 Cache"}
[Why products still run at the roof]{.kicker}

- Neighboring tiles share operand slabs. If the L2 holds a slab from its
  first use to its last, DRAM supplies every operand byte once.
- A cache keeps what was used recently: the tiles that share a slab must run
  at about the same time, and what one wave reads must fit into the L2.
- The registers must hold a tile large enough for the rate of the L2, and
  the L2 must hold what the tiles that run together share. Check the second
  for every kernel.

| a 128 × 128 bf16 tile (64 FLOP/byte) fed from | rate of the source | ridge against it | bound |
|---|---|---|---|
| DRAM | 0.95 TB/s measured (1.01 on the datasheet) | 164 FLOP/byte, by the datasheet | 61 TFLOP/s |
| L2 cache, 72 MiB | about 5 times DRAM | about 33 FLOP/byte | the compute roof |
:::

::: {.slide title="Weight Products: 1 FLOP per Byte at One Row" layout="tall-output"}
[The shapes a transformer multiplies]{.kicker}

Each weight product multiplies $M$ rows of activations with a $K \times N$
matrix. Intensity at one row (decoding) and at 4,096 rows (training, prefill):

@!kernels-gemm-shapes
:::

::: {.slide title="Measure the Shapes the Model Runs"}
[Shape sweep on one RTX 4090]{.kicker}

::: {.cols .vc}
::: {.col}
- Five products of Qwen3-8B at 512 to 16,384 rows: median 166 TFLOP/s,
  datasheet 165.
- Points above the dashed line: the card ran at up to 2.79 GHz, and the
  datasheet assumes 2.52 GHz.
- The head product at 4,096 rows runs at 109 TFLOP/s, a third lower: cuBLAS
  picks another variant of its 128 × 128 kernel for this shape.
:::

::: {.col .fig .big}
@!kernels-shape-sweep[out=2]
:::
:::
:::

::: {.slide title="Wave Quantization: a Saw-Tooth of 512 Columns"}
[Tiles against SMs]{.kicker}

::: {.cols .vc}
::: {.col}
- $M = K = 4{,}096$ with a fixed 128 × 128 tile: $32 \lceil N / 128 \rceil$
  tiles, 128 of them per wave.
- A wave covers $n_\textrm{SM} T_m T_n / M = 512$ columns. Measured period:
  512 columns.
- Fixed tile: 115 to 163 TFLOP/s. cuBLAS: 159 to 178, with three tiles
  across the range.
- 163 TFLOP/s from a tile that DRAM could feed at 61: the L2 at work.
:::

::: {.col .fig .big}
@!kernels-sawtooth[out=2]
:::
:::
:::

::: {.slide title="Triton: Code for One Program, Tiles as Variables"}
[The language]{.kicker}

The compiler spreads every tile over the threads of the program.
`triton.autotune` can choose `num_warps` and `num_stages` by timing a list of
configurations.

| notion | in Triton | meaning |
|---|---|---|
| program | `kernel[grid](...)`, `tl.program_id` | a place in the launch grid, hence the tile it owns |
| tile | `tl.load`, `tl.store`, `tl.constexpr` | a block of fixed shape moved between memory and registers |
| block pointer | `tl.make_block_ptr`, `tl.advance` | a window that slides over a two-dimensional array |
| product | `tl.dot` | a product of two tiles on the tensor cores |
| warp | `num_warps` | the threads that share the tiles of one program |
| stage | `num_stages` | tiles of a loop kept in flight ahead of the arithmetic |
:::

::: {.slide title="First Kernel: RMSNorm in One Read and One Write"}
[One program per row]{.kicker}

Each row is divided by the root of its mean square and multiplied by gains:
a reduction over the row, then an elementwise operation that uses it.

@-kernels-rmsnorm-kernel[1-10]

::: {.d2l-note}
Between `tl.load` and `tl.store` the row is in registers. The kernel reads
$\mathbf{x}$ once and writes $\mathbf{y}$ once.
:::
:::

::: {.slide title="The Compiler Writes This Kernel as Well as We Do"}
[RMSNorm timed]{.kicker}

512 MiB of fp32 activations. The rate is one read plus one write of the
array over the time, against the 950 GB/s at which the card reads its memory.

@!kernels-rmsnorm-check

::: {.d2l-note}
The formula makes 7 passes where 2 are needed and takes 3.4 times as long.
Compiled, it matches our kernel. PyTorch's own `F.rms_norm` reaches only 70%
of the read rate, an open question.
:::
:::

::: {.slide title="Fused Attention: One Program per Query Tile"}
[The design of FlashAttention-2]{.kicker}

- A program owns `block_q` query rows of one head. It keeps the queries and
  the statistics $m$, $s$ and $\mathbf{o}$ of its rows in registers.
- Tiles of `block_k` keys and values pass through: scores by `tl.dot`, the
  update of $m$ and $s$, weights, and a second `tl.dot` into $\mathbf{o}$.
- A score lives in a register until the next tile of keys arrives. At the
  end the program divides by $s$ once and stores its tile of the output.
- Programs never communicate. With grouped heads, query head $h$ reads
  key–value head $\lfloor h / g \rfloor$.

::: {.d2l-note .rule}
Online softmax: $m' = \max(m, \max_j a_j)$, $s' = s\,e^{m - m'} + \sum_j e^{a_j - m'}$,
$\mathbf{o}' = \mathbf{o}\,e^{m - m'} + \sum_j e^{a_j - m'}\mathbf{v}_j$. The output is $\mathbf{o} / s$.
:::
:::

::: {.slide title="One Key–Value Tile of the Online Softmax"}
[The inner step]{.kicker}

Scores in units of $\log_2$, so that `exp2` replaces the exponential; `m`,
`s` and `acc` are $m$, $s$ and $\mathbf{o}$.

@-kernels-flash-kernel[5-18]
:::

::: {.slide title="Two Loops: Unmasked Tiles, Then the Diagonal"}
[The causal skip]{.kicker}

Key tiles before the first query need no mask, and `MASK` is a compile-time
constant, so the first loop contains no mask code. Tiles on the diagonal are
masked. Tiles after the last query are never loaded: half of the work.

@-kernels-flash-kernel[40-54]
:::

::: {.slide title="Why It Runs near the Roof: K and V Stay in L2"}
[The bytes the kernel moves]{.kicker}

Every query tile of $T_q$ rows reads all keys and values of its head, so
they are read $L / T_q$ times for a sequence of $L$ tokens:

$$\frac{4 L^2 d_h}{(L / T_q)\; 2 L d_h\, b_\textrm{el}} = \frac{2\, T_q}{b_\textrm{el}}$$

- 128 FLOP/byte at 128 rows in bf16, below the ridge of 164. From DRAM
  alone: at most 122 TFLOP/s, and 61 with 64-row tiles.
- One head's keys and values are a few percent of the L2, so the re-reads
  come from the cache.

@!kernels-shapes
:::

::: {.slide title="Under Sixty Lines of Triton Match the Library Kernel"}
[The result]{.kicker}

Twelve configurations per shape against PyTorch's FlashAttention kernel
(SDPA), in useful causal TFLOP/s on one RTX 4090. The error against an fp32
reference is about $2 \cdot 10^{-3}$ of the largest output.

| shape | configuration (`block_q` × `block_k`) | TFLOP/s | of SDPA |
|---|---|---|---|
| reference | 128 × 64, 4 warps (fastest) | 148 | about 100% |
| reference | 64 × 64, 8 warps (slowest) | 68 | under half |
| reference | compiled loop | 11 | 8% |
| Qwen3-8B | 128 × 128, 8 warps (fastest) | 133 | about 90% |
| Qwen3-8B | 64 × 32, 8 warps (slowest) | 64 | under half |
| Qwen3-8B | compiled loop | 21 | 14% |

::: {.d2l-note}
The library's kernel runs at 146 and 144 of the datasheet's 165 TFLOP/s:
attention keeps a little under nine tenths, not the 97% of a plain product.
:::
:::

::: {.slide title="Registers: a Tile Must Fit Its Threads"}
[Reading the compiler's report]{.kicker}

- At $d_h = 128$, the accumulator and the scores of a 128 × 128 tile are
  32,768 fp32 numbers: 256 per thread on 4 warps, and a thread has 255
  registers.
- 128-row tiles with 1 to 99 spilled words: 98 to 100% of the best. With
  100 or more: 57 to 84%.
- No spill is no guarantee: a 64-row tile on 8 warps can run at half speed
  without one.

| Qwen3-8B: tile, warps | TFLOP/s | registers per thread | spilled words |
|---|---|---|---|
| 128 × 128, 8 warps | 133 | 255 | 22 |
| 128 × 32, 8 warps | 129 | 255 | 0 |
| 128 × 64, 4 warps | 107 | 255 | 108 |
| 128 × 128, 4 warps | 75 | 255 | 248 |
| 64 × 32, 4 warps | 116 | 203 | 0 |
| 64 × 32, 8 warps | 64 | 174 | 0 |
:::

::: {.slide title="Where the Compiler Stops"}
[The compiled loop, kernel by kernel]{.kicker}

@!kernels-inductor-kernels

- Three generated kernels hold the softmax arithmetic of all eight chunks,
  so all scores exist at once: 3.2 GB in bf16. The chunking is undone.
- Fusing elementwise chains and reductions is the compiler's work. Tiling
  two products anew around a softmax is a different algorithm.
- `max-autotune` tries tiles for single products and leaves the chain as it
  is.
:::

::: {.slide title="Beyond Our Forward Kernel"}
[What each design changes]{.kicker}

| design | what it changes |
|---|---|
| FlashAttention | key tiles in the outer loop: a query tile's output and statistics go to memory for every key tile |
| FlashAttention-2 | query tiles in the outer loop, one program each; one division by $s$. Its author reports 50 to 73% of the peak of an A100 |
| FlashAttention-3 | warps that only load or only compute, so the softmax overlaps the products; needs the H100's Tensor Memory Accelerator. Its authors report up to 75% of the H100's peak, against about 35% for FlashAttention-2 |
| fused training kernels | a cross-entropy over chunks of tokens that never holds all logits: 2.5 GB in fp32 for 4,096 tokens of Qwen3-8B |
:::

::: {.slide title="Pending: the Same Kernels on an A100 PCIe 40 GB"}
[Predictions to check]{.kicker}

Not run yet. The measurements repeated on one A100 PCIe 40 GB (108 SMs,
40 MB of L2, ridge point 201 FLOP/byte) settle every row, and no RTX 4090
number stands in for an A100's. Known without a run: its roof tile has a
side of 402 and 631 KiB of accumulators, so its kernels depend on the L2.

| quantity | prediction | what would contradict it |
|---|---|---|
| fixed 128 × 128 tile | well above the 100 TFLOP/s that DRAM can feed ($64 \times 1.555$ TB/s) | a rate near 100: the L2 does not serve the tiles |
| saw-tooth | teeth 384 or 512 columns apart, 432 on average | an average of 864: two programs per SM |
| attention kernel | near the library's kernel; the bar is a factor of 2 at both shapes and 10 times the eager loop | a ratio outside the bar |
:::

::: {.slide title="Check: Tiles, Waves and Re-Reads"}
[Check]{.kicker}

1. A square bf16 tile has a side of 256. How many FLOPs does it perform per
   byte loaded, and at which rate can DRAM at 0.95 TB/s feed it?
2. A chip has 108 SMs, each holding one program with a 128 × 128 tile. How
   many columns of a product with 4,096 rows does one wave cover on average,
   and why are the teeth of its saw-tooth unevenly spaced?
3. Attention at 16,384 tokens with 128-row query tiles and head dimension
   128 in bf16: how often are the keys and values of a head read, and how
   many bytes are they?

::: {.fragment .fade-up}
::: {.d2l-note}
**Answers.** (1) 128 FLOP/byte, about 122 TFLOP/s. (2)
$108 \cdot 128 \cdot 128 / 4{,}096 = 432$ columns; tiles come 32 per 128
columns, so a wave begins after 3 or 4 columns of tiles, 384 or 512 columns.
(3) 128 times; $16{,}384 \cdot 128 \cdot 2 \cdot 2$ bytes, which is 8 MiB.
:::
:::
:::

::: {.slide title="Summary: What Puts a Kernel at the Roof"}
[Takeaways]{.kicker}

| question | answer | numbers on the RTX 4090 |
|---|---|---|
| What sets the speed of a kernel? | the FLOPs a byte takes part in while on the chip | 128 × 128 bf16 tile: 64 FLOP/byte |
| Can one tile reach the roof from DRAM? | no: its accumulators grow as the ridge squared | side 328, 420 KiB against 256 KiB of registers |
| What closes the gap? | the L2 holds what the tiles that run together share | 163 TFLOP/s where DRAM feeds 61 |
| What does a fixed tile cost? | idle SMs in the last wave | a saw-tooth of 512 columns, 115 to 163 TFLOP/s |
| Can we write the attention kernel? | yes, in under sixty lines of Triton | about 100% and 90% of the library's kernel, itself at 146 of 165 TFLOP/s |
| What does the compiler do? | it fuses elementwise chains and reductions, not products across a softmax | RMSNorm: equal to ours; attention: 8 to 14% |
| When does none of this help? | at one row | every weight product at 1 FLOP/byte |
:::
