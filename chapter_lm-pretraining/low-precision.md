# Low-Precision Training
:label:`sec_lm_low_precision`

Every run of :numref:`sec_lm_reference_model` computed its matrix products
in sixteen bits, and we did not give the matter a thought. The recipe was
that of :numref:`sec_numerics`: the weights are kept in fp32 and the
products run in bf16, where an operand takes half the bytes and the tensor
cores multiply at twice the rate (:numref:`sec_memory_precision`).

It is natural to ask whether the width of a number can be halved again, and
the hardware suggests that it can. The GPUs that trained the reference model
also multiply eight-bit floating-point numbers, fp8 for short, and their
datasheet lists twice the bf16 rate for them (:numref:`tab_gpu_specs`). The
generation after them multiplies four-bit numbers. All of this is recent.
The two fp8 formats were proposed in 2022
:cite:`Micikevicius.Stosic.Burgess.ea.2022`, and reports of large models
pretrained in eight and in four bits followed in 2024 and 2025
:cite:`Liu.Feng.Xue.ea.2024,Abecassis.Agrusa.Ahn.ea.2025`.

Two questions stand between us and that factor of two. An eight-bit number
has 256 codes and a four-bit number has 16. Can the activations, weights
and gradients of a transformer be written with so few values without harm
to the loss? And if they can, how much of the factor arrives at the end of
a training step, in which the matrix products are one item among several?

Each answer rests on an idea that we have met before. The first is loss
scaling (:numref:`subsec_loss_scaling`), which multiplied small gradients
by a constant so that they landed where fp16 has values. A format with
sixteen values needs such a constant for every tensor that it holds. We
call it the *scale* of the tensor, and the format is as good as its scale:
one large entry can stretch the scale so far that the small entries fall
between zero and the first value of the format. The second is the
observation behind Amdahl's law (:numref:`sec_multi_gpu`): a faster matrix
product shortens only the part of the step that is a matrix product.

We begin by rounding a single tensor. We end by training one model in
sixteen bits, in eight, and in four bits that we have to simulate because
our GPUs lack them, and by timing it. The format and the datasheet will not
come out of this equally well.

```{.python .input #low-precision-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

Let us look at the problem before we name its parts. The next cell takes the
input of the feed-forward layer in the middle block of the reference model
(:numref:`sec_lm_reference_model`) for four validation sequences of 1,024
tokens. It rounds this tensor into an eight-bit format called E4M3 and into a
four-bit format called E2M1, each with one scale for the whole tensor and
again with a scale of its own for every small block of values. The two
functions that do the rounding are written out later in this section. For
each case the cell prints the share of non-zero entries that come back as
zero, and the *normalized mean squared error* (NMSE), the squared error of
the rounding divided by the squared size of the tensor.

```{.python .input #low-precision-opening}
%%tab pytorch
model = d2l.load_reference_models([6000])[6000]  # the reference run's end
X = d2l.mlp_input(model, block=len(model.blks) // 2, n_seqs=4, T=1024)

def dequant(q_scale):  # fp8 values times their scales, back in fp32
    q, scale = q_scale
    return q.float() * scale

casts = [('E4M3', 'one per tensor', dequant(d2l.fp8_quant(X))),
         ('E4M3', 'per 1x128 tile',
          dequant(d2l.fp8_quant(X, granularity='block1x128'))),
         ('E2M1', 'one per tensor',
          d2l.fake_quant_fp4(X.flatten(), X.numel(), scale='fp32')),
         ('E2M1', 'per 16 (NVFP4)', d2l.fake_quant_fp4(X))]
print(f'{"format":>6} {"scale":>15} {"zeroed":>7} {"NMSE":>7}')
for fmt, scale, Q in casts:
    Q = Q.reshape(X.shape)
    zeroed = ((Q == 0) & (X != 0)).float().mean()
    nmse = ((Q - X) ** 2).sum() / (X ** 2).sum()
    print(f'{fmt:>6} {scale:>15} {zeroed:>7.1%} {nmse:>7.4f}')
```

The four-bit rows show the problem. With one scale for the tensor, E2M1
returns more than half of the entries as zero, and its NMSE is 0.14, a
seventh. With one scale per block of 16 values, fewer than a tenth of the
entries are lost and the error is below 1%. Nothing about the format
changed between these two rows, only the places where its few values were
put. The eight-bit rows look different. E4M3 loses almost nothing under
either scale (the share rounds to 0.0%), and its error is below a
thousandth. Eight bits have range to spare on this tensor, and four bits
have none.

## Operands and Formats

### Three GEMMs per Linear Layer

Most of the arithmetic of a transformer is done by its linear layers, and a
linear layer performs three matrix products per training step. The libraries
that compute such a product call it a *GEMM*, for general matrix
multiplication, and we adopt the name. For an input $\mathbf{X}$ with one row
per token and a weight matrix $\mathbf{W}$, the forward pass computes
$\mathbf{Y} = \mathbf{X}\mathbf{W}^\top$. The backward pass receives the
gradient of the loss with respect to $\mathbf{Y}$, which we write
$\textrm{d}\mathbf{Y}$ as the code does, and computes two more products,

$$
\textrm{d}\mathbf{X} = \textrm{d}\mathbf{Y}\,\mathbf{W}
\qquad\textrm{and}\qquad
\textrm{d}\mathbf{W} = \textrm{d}\mathbf{Y}^\top\mathbf{X}.
$$

The first hands the gradient to the layer below, and the second is the
gradient of the weights. There are three GEMMs, then, and three operands,
$\mathbf{X}$, $\mathbf{W}$ and $\textrm{d}\mathbf{Y}$, each of which enters
two of the products. Low-precision training rounds these three operands into
the narrow format before the products are computed. Such a rounding is
called a *cast*. The products themselves come back in sixteen bits, and
everything else in the step stays as it was.

Which format should each operand get? There are two eight-bit layouts
(:numref:`sec_hardware`). *E4M3* has four exponent bits and three mantissa
bits. It offers eight values per power of two over about 18 powers of two,
and its largest value is 448. *E5M2* has five exponent bits and two mantissa
bits, hence four values per power of two over about 32 powers of two, up to
57,344. The first is the precise format and the second the wide one. The
proposal that introduced them :cite:`Micikevicius.Stosic.Burgess.ea.2022`
gives E4M3 to $\mathbf{X}$ and $\mathbf{W}$ and E5M2 to
$\textrm{d}\mathbf{Y}$, on the grounds that the entries of a gradient
spread over many more orders of magnitude than those of an activation.
Swapping the two is an easy mistake to make, and Exercise
:exref:`ex_lm_low_precision-formats` asks what it costs. Not every recipe
follows this assignment, and we return to it as soon as we have said how a
scale is chosen.

The operands are not the only tensors of a training step.
:numref:`tab_lm_lowp_where` lists those that are cast and those that are
not.

:Formats of the tensors in fp8 training.
:label:`tab_lm_lowp_where`

| Tensor | Format | Reason |
|---|---|---|
| $\mathbf{X}$ and $\mathbf{W}$ of the linear layers in the blocks | E4M3 | precision: eight values per power of two |
| $\textrm{d}\mathbf{Y}$ of the same layers | E5M2, or E4M3 under the finer scales of the next subsection | range: the entries of a gradient differ by orders of magnitude |
| the three products $\mathbf{Y}$, $\textrm{d}\mathbf{X}$, $\textrm{d}\mathbf{W}$ | bf16 | only the operands are narrow |
| embedding, output head, normalization, attention scores and their softmax | bf16 or fp32 | no product with a weight matrix, or found sensitive to rounding |
| loss | fp32 | as in mixed precision |
| master weights and the two moments of AdamW | fp32 | each accumulates increments far smaller than one step of a narrow format |

The last two rows are the mixed-precision recipe of
:numref:`sec_memory_precision` with its 16 bytes per parameter, and
low-precision training changes nothing there. The fourth row holds the
operators that the published recipes leave alone
:cite:`Liu.Feng.Xue.ea.2024,Abecassis.Agrusa.Ahn.ea.2025`, and most of them
have a reason that fits into a clause. The embedding is a lookup, and
normalization and the softmax are sums and elementwise operations: none of
them contains a product that a narrow format could speed up. The output
head is a product, and a large one, but its result goes straight into the
loss. For the attention scores the reports offer experience in place of an
argument: the operators of this row were found sensitive to rounding, and
several of them cost so little that nothing would be gained by converting
them.

One confusion should be cleared away here. A checkpoint that is *stored* in
eight bits is a compressed file, and a model that computes its forward pass
in eight bits is a technique for inference. Neither is fp8 training, in
which the three GEMMs of every step run on eight-bit operands while the
optimizer keeps updating fp32 weights.

### Casting to fp8

A cast needs a scale, because the values of a format sit at fixed places and
the data does not. Let $Q$ be the largest value of the format, 448 for E4M3.
The cast finds the largest magnitude in the tensor, which the code calls
`amax`, sets the scale to $s = \textrm{amax}/Q$, and rounds $x/s$ to the
nearest value of the format. Two things can go wrong with an entry. If
$|x|/s$ exceeds $Q$, the entry *saturates* at $Q$. This cannot happen when
the scale was computed from the tensor itself, but it can when the scale
comes from somewhere else. And if $|x|/s$ is below half the smallest positive
value of the format, the entry *underflows* to zero. For E4M3 that threshold
is $2^{-10}$, so an entry is lost only if it is some 460,000 times smaller
than the largest entry of its tensor. This is why the opening's tensor lost
next to nothing in eight bits.

Two choices remain. The first is the *granularity* of the scale: one for the
tensor, one per row, or one per tile. DeepSeek-V3, a large model whose fp8
training is documented in the open, scales activations in tiles of
$1 \times 128$ values and weights in blocks of $128 \times 128$
:cite:`Liu.Feng.Xue.ea.2024`. Granularity also settles the question of
formats that we left open above. A scale per row or per tile follows the
data closely and so supplies the range that E4M3 lacks. Recipes with such
scales give E4M3 to all three operands, and E5M2 for the gradient is found
where one scale has to serve a whole tensor.

The second choice is when the largest magnitude is measured. *Current
scaling* measures it on the tensor that is being cast, which costs a pass
over the tensor before the pass that rounds it. *Delayed scaling* uses the
largest of the maxima of recent steps, 16 of them in our code. That saves
the extra pass, at the risk that the tensor has grown in the meantime. The
function `fp8_quant` implements both choices. Its helper `d2l._fp8_tiles`
reshapes the tensor into one row per tile, and the conversion `.to(dtype)`
in the line before the return rounds to the nearest value.

```{.python .input #low-precision-fp8-quant}
%%tab pytorch
#@save
def fp8_quant(x, fmt='e4m3', granularity='tensor', scale_mode='current',
              state=None):
    """Cast x to fp8: (q, scale) with q.float() * scale ≈ x. One scale per
    tensor, row, 1x128 tile or 128x128 block; current scaling takes the
    amax of x, delayed scaling the largest of the last 16 amaxes kept in
    state (a dict the call updates)."""
    dtype = {'e4m3': torch.float8_e4m3fn, 'e5m2': torch.float8_e5m2}[fmt]
    fmax = torch.finfo(dtype).max  # 448 (E4M3) or 57,344 (E5M2)
    tiles, untile = d2l._fp8_tiles(x.detach().float(), granularity)
    amax = tiles.abs().amax(-1, keepdim=True)  # one per tile
    if scale_mode == 'delayed':  # state: the caller's dict, kept per operand
        if state is None:
            raise ValueError('delayed scaling needs a state dict')
        history = state.get('amax', amax.expand(16, *amax.shape))
        state['amax'] = torch.cat([history[1:], amax[None]])
        amax = history.amax(0)  # from the earlier calls only
    scale = amax.clamp(min=1e-12) / fmax
    q = (tiles / scale).clamp(-fmax, fmax).to(dtype)  # saturate, round
    return untile(q), untile(scale)
```

## Scaling Granularity and the Block-Scaling Error

How much does a scale per block gain, and how small must a block be? For the
four-bit format the question can be answered on paper, because its grid is
small enough to write down. The answer also explains both halves of the
opening's table.

### Error against Block Size

E2M1 has a sign bit, two exponent bits and one mantissa bit. Its
non-negative values are

$$0,\ 0.5,\ 1,\ 1.5,\ 2,\ 3,\ 4,\ 6.$$

There is no 5 and no 2.5; the list is complete. The largest value is
$Q = 6$, and the spacing $\Delta$ between neighbours is 0.5 up to 2, then 1
up to 4, then 2. A block of values receives the scale
$s = \max_i |x_i| / Q$, and an entry $x$ of the block lands at $z = |x|/s$
on the grid. Rounding to the nearest grid value makes an error of at most
half the spacing at $z$. If we take the error to be uniformly distributed
over that range, which is reasonable as long as the data is spread over
many grid values, its mean square is that of a uniform distribution of
width $s\Delta(z)$:

$$\mathbb{E}\bigl[(\hat{x} - x)^2\bigr] \approx \frac{s^2\,\Delta(z)^2}{12}.$$
:eqlabel:`eq_lm_lowp_uniform`

In words, the error of an entry is set by the spacing of the grid where the
entry lands, times the scale of its block. The grid has two parts, and they
behave differently.

From $z = 1$ upward the grid is that of a floating-point number with $m$
mantissa bits, here $m = 1$: between a power of two $2^e$ and the next one,
the spacing is $\Delta = 2^{-m}\,2^e$. For an entry in that range the ratio
$\Delta/z$ lies between $2^{-m}/2$, just below the next power of two, and
$2^{-m}$, at $2^e$ itself. Now $x = sz$, so by :eqref:`eq_lm_lowp_uniform`
the error is $\Delta^2/(12 z^2)$ times $x^2$, which lies between
$2^{-2m}/48$ and $2^{-2m}/12$. The scale has cancelled. Every entry is wrong
by about the same fraction of itself, wherever the scale puts it, and we
call this the *relative regime*. For E2M1 the fraction of $x^2$ ranges from
0.005 to 0.021.

Below $z = 1$ the spacing no longer shrinks with the entry. It stays at the
smallest spacing of the grid, $\Delta_{\min} = 0.5$, and the error is
$s^2\Delta_{\min}^2/12 = s^2/48$ however small the entry. This is the
*absolute regime*, and it is the only place where the scale enters. An
entry far below its scale is charged an error that takes no account of its
size, and most of what goes wrong with four bits goes wrong here.

The formula can be checked against the opening at once. E4M3 has $m = 3$, so
its relative regime predicts an NMSE between 0.0003 and 0.0013. The table
showed 0.0007 and 0.0005. The eight-bit rows were the relative regime and
nothing else.

Now let the block grow. The largest of $K$ Gaussian magnitudes rises slowly
with $K$: on average it is about 2.1 standard deviations for $K = 16$, 2.8
for $K = 128$ and 3.4 for $K = 1{,}024$. A larger maximum means a larger
scale, and a larger scale pushes more of the block into the absolute regime
and charges it more there. The next cell rounds $2^{20}$ Gaussian values in
blocks of 8 to 1,024 with `fake_quant_fp4`, the simulator that we write out
in the next section, here with exact scales. It compares the measured NMSE
with the model, which charges every entry the error
:eqref:`eq_lm_lowp_uniform` for the spacing at its place. We expect an
error of about 1%, inside the range of the relative regime, that rises
slowly.

```{.python .input #low-precision-block-error}
%%tab pytorch
x = torch.randn(2 ** 20, generator=torch.Generator().manual_seed(0))
BLOCKS = [8, 16, 32, 64, 128, 256, 512, 1024]

def model_nmse(x, block):
    """The uniform-error model: each value's error spread over its cell."""
    xb = x.reshape(-1, block)
    s = xb.abs().amax(-1, keepdim=True) / 6  # the block's scale
    z = xb.abs() / s                          # in grid units, 0 to 6
    cell = torch.where(z < 2, 0.5, torch.where(z < 4, 1.0, 2.0))
    return float(((s * cell) ** 2 / 12).sum() / (xb ** 2).sum())

fp32_scales = lambda xb, b: d2l.fake_quant_fp4(xb, b, scale='fp32')
measured = [d2l.block_nmse(x, fp32_scales, b) for b in BLOCKS]
modelled = [model_nmse(x, b) for b in BLOCKS]
ratio = [m / e for m, e in zip(modelled, measured)]
assert 1 < ratio[-1] < ratio[0] < 1.65  # claim 2: the ratio falls toward 1
print(f'{"block":>5} {"measured":>9} {"model":>7} {"ratio":>6}')
for b, e, m, r in zip(BLOCKS, measured, modelled, ratio):
    print(f'{b:>5} {e:>9.4f} {m:>7.4f} {r:>6.2f}')
d2l.plot(BLOCKS, [measured, modelled], 'block size', 'NMSE',
         legend=['measured', 'model'], xscale='log', fmts=('-o', '--s'),
         figsize=(4.5, 3))
```

The error grows from 0.7% for blocks of 8 to 1.3% for blocks of 1,024. It
does not even double while the block grows 128-fold, so Gaussian data is
forgiving about the block size. The model is too pessimistic, by 58% for
the smallest blocks and by 5% for the largest. For small blocks one entry
is responsible. The block's largest entry is stored exactly, since the
scale was chosen to put it on 6, whereas the model charges it for the
widest spacing, $s^2/3$, which is sixteen times the charge of an entry in
the absolute regime. One entry in 8 makes a difference to the average. One
in 1,024 does not, and the few percent that remain for large blocks come
from the top of the grid, between 4 and 6. The Gaussian density falls so
steeply there that the entries are not spread evenly between the two grid
values, as the model assumes.

### A Single Outlier

Gaussian blocks are the friendly case. What ruined the four-bit cast of the
opening was a tensor whose largest entry lay far outside the bulk of the
others. Transformers are known for such entries: in large language models a
handful of activations exceed the typical one by several orders of
magnitude :cite:`Sun.Chen.Kolter.ea.2024`. The smallest instance of the
problem is a block with one outlier. Let the entries of a block have
standard deviation $\sigma$, except for one of size $\rho\sigma$. The
outlier sets the scale, $s = \rho\sigma/Q$. Once $\rho$ is 8 or more,
almost every other entry lies below $2s$, where the spacing is
$s\Delta_{\min}$, and by :eqref:`eq_lm_lowp_uniform` each of them has a
mean squared error of $s^2\Delta_{\min}^2/12$. Divided by their variance
$\sigma^2$ this is

$$
\textrm{NMSE} \approx \frac{\rho^2\,\Delta_{\min}^2}{12\,Q^2} = \frac{\rho^2}{1728}.
$$
:eqlabel:`eq_lm_lowp_outlier`

The error of the bystanders grows with the square of the outlier: 0.037 for
$\rho = 8$ and four times as much for $\rho = 16$. A second effect can be
predicted as well. An entry is rounded to zero when it lies below half the
first grid step, $s/4 = \rho\sigma/24$. At $\rho = 24$ this threshold is one
standard deviation, and about two thirds of all Gaussian values lie within
one standard deviation of zero. The cell builds 10,000 blocks of 16 with one
outlier each. It reports the NMSE of the other 15 entries next to
:eqref:`eq_lm_lowp_outlier`, and the share of them that was rounded to zero.

```{.python .input #low-precision-outlier}
%%tab pytorch
B, N_BLOCKS = 16, 10_000
gen = torch.Generator().manual_seed(1)

def outlier_blocks(rho):  # blocks of 16 with one rho-sigma outlier each
    xb = torch.randn(N_BLOCKS, B, generator=gen)
    xb[:, 0] = rho
    q = d2l.fake_quant_fp4(xb, B, scale='fp32')
    rest, q = xb[:, 1:], q[:, 1:]  # the values the outlier's scale crushes
    return float(((q - rest) ** 2).sum() / (rest ** 2).sum()), float(
        (q == 0).float().mean())

print(f'{"ρ":>3} {"model":>7} {"measured":>9} {"zeroed":>7}')
for rho in (8, 16, 24, 32):
    nmse, zeroed = outlier_blocks(rho)
    formula = rho ** 2 / 1728  # rho^2 Delta_s^2 / (12 Q^2)
    if rho <= 16:
        assert abs(nmse / formula - 1) < 0.1  # claim 3
    print(f'{rho:>3} {formula:>7.4f} {nmse:>9.4f} {zeroed:>7.0%}')
```

Formula and measurement agree to within 2% up to $\rho = 24$. The zeroed
shares of 26%, 49%, 68% and 82% are the probabilities that a standard normal
variable lies within $\rho/24$ of zero. At $\rho = 32$ the formula
overshoots by 8%, because an entry that has been rounded to zero is wrong by
its own size and by no more, which the uniform model does not know.
Nothing special happens to the error at $\rho = 24$. Typical entries begin
to vanish there, and the error keeps growing beyond it, towards 1.

We can now read the opening's four-bit rows. An NMSE of 0.143 under one
scale is what :eqref:`eq_lm_lowp_outlier` gives for $\rho \approx 16$: seen
through a single scale, that activation tensor behaved like one block with
an outlier of sixteen standard deviations. In blocks of 16 its NMSE was
0.0087, no worse than that of the Gaussian blocks of 16 in the table above.
Few blocks contain a large entry, and where one does, it harms its fifteen
neighbours and nobody else. A block scale does not remove the damage that
an outlier does. It confines it.

## Four-Bit Formats

### A Simulator for MXFP4 and NVFP4

Two four-bit formats are in use. Both store E2M1 values with one scale per
block (:numref:`sec_hardware`), and they differ in the size of the block and
in the format of the scale. *MXFP4*, from the microscaling formats of the
Open Compute Project :cite:`Rouhani.Zhao.More.ea.2023`, uses blocks of 32 and
a scale that is a power of two, stored in eight bits. With the scale shared
among 32 values, that comes to 4.25 bits per value. *NVFP4* uses blocks of
16 and a scale in E4M3, under one further fp32 scale for the whole tensor
that brings the block scales into E4M3's range. That comes to 4.5 bits per
value.

The format of the scale matters more than one might expect. A power of two
is the cheapest scale to apply, since it only shifts an exponent, but it is
a coarse one. The usual rule, which our simulator follows, sets it to
$2^{\lfloor\log_2 \textrm{amax}\rfloor - 2}$. The formula can be forgotten.
Its consequence should not be: the largest entry of a block lands anywhere
between 4 and 8 on a grid that ends at 6, so in some blocks the largest
entry, of all entries, is clipped. An E4M3 scale has three mantissa bits
and misses the intended scale by at most one part in sixteen. We measure
below what the difference costs.

Our GPUs multiply neither format. What any machine can do is *fake
quantization*: round a tensor onto the grid of the format and write the
result back in a wide type. The function `fake_quant_fp4` does this. It
answers questions about numerics, such as the error of a cast and its effect
on a loss. It says nothing about speed or memory, and a model trained
through it is not trained in four bits in any sense that a budget would
notice. Besides rounding to nearest, the function offers *stochastic
rounding*, which rounds up with a probability equal to the position of the
value between its two neighbours on the grid, so that the result is correct
on average. Why anyone would want noise in a rounding rule will become clear
two subsections further on.

```{.python .input #low-precision-fake-quant}
%%tab pytorch
#@save
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # the non-negative values

#@save
def fake_quant_fp4(x, block=16, scale='e4m3', rounding='rtn', dim=-1,
                   tensor_scale=True, generator=None):
    """x rounded to E2M1 times one scale per `block` values along dim.
    Scales: 'fp32'; 'e4m3' (NVFP4, under an fp32 tensor scale); 'pow2'
    (MXFP4's E8M0). Rounding: to nearest, ties to even ('rtn'), or
    stochastic ('sr')."""
    xt = x.float().movedim(dim, -1)
    xb = xt.reshape(-1, block)
    amax = xb.abs().amax(-1, keepdim=True)
    s = amax / 6  # the block's largest value lands on 6
    if scale == 'e4m3':  # block scales in E4M3, times one fp32 scale
        t = s.amax() / 448 if tensor_scale else s.new_ones(())
        t = torch.where(t > 0, t, 1.0)
        s = (s / t).to(torch.float8_e4m3fn).float() * t
    elif scale == 'pow2':  # 2^(floor(log2 amax) - 2): the top may clip
        s = torch.exp2(torch.floor(torch.log2(amax)) - 2)
    z = torch.where(s > 0, xb.abs() / s, 0.0).clamp(max=6)  # grid units
    grid = torch.tensor(E2M1, device=x.device)
    i = (torch.bucketize(z, grid, right=True) - 1).clamp(max=6)
    lo, hi = grid[i], grid[i + 1]  # the grid values around z
    frac = (z - lo) / (hi - lo)
    if rounding == 'sr':  # up with probability frac: unbiased
        up = frac > torch.rand(z.shape, generator=generator, device=z.device)
    else:  # to nearest; a tie goes to the even code (even index), as in E2M1
        up = (frac > 0.5) | ((frac == 0.5) & (i % 2 == 1))
    q = torch.where(up, hi, lo) * torch.sign(xb) * s
    return q.reshape(xt.shape).movedim(-1, dim).to(x.dtype)

#@save
def block_nmse(x, quantizer, block):
    """||Q(x) - x||^2 / ||x||^2 with Q = quantizer(blocks, block)."""
    xb = x.float().reshape(-1, block)
    return float(((quantizer(xb, block) - xb) ** 2).sum() / (xb ** 2).sum())
```

Later chapters reuse this simulator, so it should be tested. Values that
already lie on the grid must come back unchanged, rounding to nearest
applied twice must equal rounding once, and the mean of many stochastic
roundings must return the input. The cell checks all three and then
compares the three kinds of scale on Gaussian blocks of 16.

```{.python .input #low-precision-fp4-checks}
%%tab pytorch
gen = torch.Generator().manual_seed(2)
on_grid = torch.tensor(E2M1 + tuple(-v for v in E2M1)) / 4  # 16 values
exact = all(torch.equal(fake_quant_fp4(on_grid, 16, s), on_grid)
            for s in ('fp32', 'pow2'))
DRAWS = 10 ** 5
v = torch.tensor([0.3, 1.2, 2.5, 4.7])  # between grid values (scale 1)
blocks = torch.cat([v, torch.tensor([6.0]), torch.zeros(11)]).repeat(DRAWS, 1)
mean = fake_quant_fp4(blocks, 16, 'fp32', 'sr', generator=gen)[:, :4].mean(0)
bias = float(((mean - v) / v).abs().max())
x = torch.randn(2 ** 20, generator=gen)
q = fake_quant_fp4(x)
idempotent = torch.equal(fake_quant_fp4(q), q)
n_fp32, n_e4m3, n_pow2 = (  # NMSE per scale format, blocks of 16
    block_nmse(x, lambda xb, b, s=s: fake_quant_fp4(xb, b, s), 16)
    for s in ('fp32', 'e4m3', 'pow2'))
assert exact and idempotent and bias < 0.01  # claim 5
assert n_e4m3 / n_fp32 < 1.06 and 1.3 <= n_pow2 / n_e4m3 <= 2.5  # claim 4
print(f'on-grid: {"exact" if exact else "not exact"}')
print(f'stochastic rounding bias: {bias:.1%} ({DRAWS:,} draws)')
print(f'round-to-nearest idempotent: {idempotent}')
print(f'NMSE fp32 / E4M3 scale / power-of-two (block 16): '
      f'{n_fp32:.4f} / {n_e4m3:.4f} / {n_pow2:.4f}')
print(f'power-of-two vs E4M3: ×{n_pow2 / n_e4m3:.1f}')
```

The checks pass, and the mean of 100,000 stochastic roundings is off by a
small fraction of a percent. An E4M3 scale costs about 2% in error against
an exact scale, 0.0091 against 0.0089, so eight bits per block are enough
for the scale. The power-of-two scale makes the error 1.5 times larger. All
three were measured with blocks of 16, so this is the effect of the scale
alone, and the larger blocks of MXFP4 come on top of it. In their own
training runs, the authors of the NVFP4 recipe found that MXFP4 needed
about a third more tokens to reach the loss of NVFP4
:cite:`Abecassis.Agrusa.Ahn.ea.2025`.

### Hadamard Rotation

If an outlier does the damage, why not remove it before the cast? A rotation
can. Let $\mathbf{H}$ be an orthogonal matrix, $\mathbf{H}\mathbf{H}^\top =
\mathbf{I}$. A matrix product does not change when both operands are rotated
along the dimension that the product sums over, since
$(\mathbf{A}\mathbf{H})(\mathbf{B}\mathbf{H})^\top =
\mathbf{A}\mathbf{B}^\top$. And a rotation that mixes all coordinates
equally spreads one large entry over all of them. The *Hadamard matrix* of
size $n$, whose entries are all $\pm 1/\sqrt{n}$, is such a rotation, and
apart from the factor $1/\sqrt{n}$ applying it takes additions and
subtractions only. It has one weakness. An input that happens to line up
with one of its rows, a constant vector for instance, is turned into a
single spike, the opposite of what we want. Flipping the signs of its
columns at random makes such an accident unlikely, and the result is called
a *random Hadamard transform*. The NVFP4 recipe applies one of size 16 to
the two operands of the weight-gradient GEMM, whose sum runs over the
tokens :cite:`Abecassis.Agrusa.Ahn.ea.2025`.

Let us try the idea on the case that we understand, the block of 16 with one
outlier of 16 standard deviations. The cell quantizes the block as it is,
and again after a rotation, which it undoes afterwards. It reports the NMSE
of the outlier, of the other 15 entries and of the whole block. What should
we expect? The rotation turns the outlier into sixteen entries of size
$4\sigma$, to which the rotated small entries add noise of standard
deviation $\sigma$. No entry is near zero any more, so nothing should be
rounded to zero. But every entry now sits in the upper half of the grid,
where the spacing of E2M1 is widest.

```{.python .input #low-precision-hadamard}
%%tab pytorch
gen = torch.Generator().manual_seed(3)
H = d2l._hadamard(16, generator=gen)  # random column signs
orth_err = float((H @ H.T - torch.eye(16)).abs().max())
assert orth_err < 1e-6
xb = torch.randn(10_000, 16, generator=gen)
xb[:, 0] = 16  # one outlier of 16 standard deviations per block
q_plain = fake_quant_fp4(xb)
q_rot = fake_quant_fp4(xb @ H.T) @ H  # rotate, quantize, rotate back

def part_nmse(q, cols):  # the NMSE of the values in columns cols
    return float(((q - xb)[:, cols] ** 2).sum() / (xb[:, cols] ** 2).sum())

print(f'max |H Hᵀ − I| = {orth_err:.0e}')
print(f'{"NMSE of":>14} {"plain":>7} {"rotated":>8}')
for part, cols in (('the outlier', [0]), ('the other 15', slice(1, None)),
                   ('the block', slice(None))):
    print(f'{part:>14} {part_nmse(q_plain, cols):>7.4f} '
          f'{part_nmse(q_rot, cols):>8.4f}')
```

The matrix is orthogonal, and the rotation made the block worse. Its NMSE
rises by about a third, the error on the fifteen small entries rises by a
quarter, and the outlier, which the block scale had stored exactly, now
carries an error of its own. The scale per block had already confined the
outlier to its block. Inside that block the rotation exchanges fifteen
entries in the finely spaced bottom of the grid for sixteen entries in its
coarsely spaced top. What it should remove, by the arithmetic above, is the
zeros, which were half of the small entries of such a block in the previous
table. The cell does not print that share. Nor does it measure whether an
error that is spread evenly over a block harms training less than small
entries that are set to zero again and again.

One block is therefore no evidence for the recipe, and we do not offer it as
any. The test also leaves out two things that the recipe has: the rotated
gradient is rounded stochastically there, and what counts in training is
the error of the product $\textrm{d}\mathbf{W}$, to which both operands
contribute, not the error of one operand. The evidence for the rotation is
its authors' ablation. On their model of 12 billion parameters the loss
becomes worse when the transform is removed from the weight-gradient GEMM.
On the other two GEMMs the transform degraded a model of 1.2 billion
parameters, and the authors suspect that it adds rounding error which
offsets the removal of outliers, the effect that our block shows. They add
that smaller models, trained on fewer tokens, may not need every part of
the recipe :cite:`Abecassis.Agrusa.Ahn.ea.2025`. Our four-bit layer
includes the rotation because the recipe does.

### Stochastic Rounding for Gradients

Rounding to nearest has a blind spot. We met it in :numref:`sec_numerics`
as the reason for fp32 master weights: an update smaller than half a grid
step leaves a value where it was, every time. The master weights are safe
in fp32, but in four-bit training the blind spot returns one stage
earlier, in the gradient. A contribution to $\textrm{d}\mathbf{Y}$ that is
small against the scale of its block is rounded to zero before the
products are computed, and it is rounded to zero again in every later step
in which it recurs. The fp32 weights add up faithfully whatever they are
given, and this contribution they are never given. Rounding to nearest
makes the same error every time, and equal errors add up.

Stochastic rounding exchanges this bias for noise. Since a value that lies
a fraction $f$ of the way from one grid value to the next is rounded up
with probability $f$, each rounded value is right on average, the errors of
different steps largely cancel, and the sum arrives. The cell keeps a running sum
on the grid and adds 10,000 contributions of 0.2 grid steps to it, rounding
after every addition, once with each rule. Because the sum is a grid value
at all times, this is the same as rounding each contribution and adding
the results without error, which is what fp32 weights do with a rounded
gradient. The exact sum is 2,000 steps.

```{.python .input #low-precision-sr-sum}
%%tab pytorch
N_UPDATES, DELTA = 10_000, 0.2  # updates, each 0.2 of a grid step
u = torch.rand(N_UPDATES, generator=torch.Generator().manual_seed(4))
w_rtn, w_sr, rtn, sr = 0.0, 0.0, [], []
for k in range(N_UPDATES):
    w_rtn = round(w_rtn + DELTA)  # to the nearest grid value
    w_sr = math.floor(w_sr + DELTA + float(u[k]))  # up with prob. 0.2
    rtn.append(w_rtn)
    sr.append(w_sr)
exact = [DELTA * (k + 1) for k in range(N_UPDATES)]
assert w_rtn == 0  # claim 5: round-to-nearest loses every update
print(f'sum of {N_UPDATES:,} updates of {DELTA} steps: RTN {w_rtn:.1f}, '
      f'SR {w_sr:.1f} (exact {exact[-1]:,.0f})')
d2l.plot(list(range(1, N_UPDATES + 1)), [exact, sr, rtn], 'updates',
         'sum (grid steps)', legend=['exact', 'stochastic', 'to nearest'],
         fmts=('k:', '-', '--'), figsize=(4.5, 3))
```

Rounding to nearest ends where it started, after ten thousand
contributions. Stochastic rounding arrives within a few steps of 2,000, and
in the plot its line cannot be told from the exact one. What it adds is
noise: Exercise :exref:`ex_lm_low_precision-sr` shows that a deviation of
about 40 steps would have been unremarkable here. This is why the recipe
rounds gradients stochastically and everything in the forward pass to
nearest. A gradient is summed over thousands of steps, in which noise
averages out and a bias does not. The forward pass has no such sum,
stochastic rounding doubles its squared error on average, and the recipe's
authors report that training diverges when activations or weights are
rounded this way :cite:`Abecassis.Agrusa.Ahn.ea.2025`.

## Low-Precision Linear Layers

### The fp8 Layer

We have casts, and we need layers that use them. `Fp8Linear` is an
`nn.Linear` whose three GEMMs run on fp8 operands. Automatic
differentiation knows nothing about our casts, so the layer brings its own
backward pass in a `torch.autograd.Function`, the tool of
:numref:`sec_custom_layer`. The forward pass casts $\mathbf{X}$ and
$\mathbf{W}$ to E4M3, multiplies them and keeps the cast operands. The
backward pass casts $\textrm{d}\mathbf{Y}$ to E5M2 and computes the two
gradient products. The rounding itself is treated as the identity, which is
the straight-through estimator of that section.

The products can be computed in two ways, and the distinction runs through
the rest of this section. *Simulated* means that the fp8 operands are
converted back to fp32 and multiplied there. This gives the numerics of fp8
operands on any device, and never a speedup. *Native* means that
`torch._scaled_mm` hands the eight-bit operands and their scales to the
tensor cores, on a GPU that has such cores. The method `stats` reports for
each operand the shares of saturated and of zeroed entries since its last
call. We will need it at the end.

```{.python .input #low-precision-fp8-linear}
%%tab pytorch
#@save
class _Fp8Matmul(torch.autograd.Function):
    """Y = X W^T and its two backward GEMMs on fp8 operands."""
    @staticmethod
    def forward(ctx, X, W, lin, training):
        x = lin.quant(X, 'x', training)  # (q, scale), E4M3
        w = lin.quant(W, 'w', training)
        ctx.lin, ctx.dtypes = lin, (X.dtype, W.dtype)
        ctx.save_for_backward(*x, *w)
        return d2l._fp8_mm(x, w, lin.native, d2l._out_dtype(X), tb=True)

    @staticmethod
    def backward(ctx, dY):
        xq, xs, wq, ws = ctx.saved_tensors
        dy, native = ctx.lin.quant(dY, 'dy'), ctx.lin.native  # E5M2
        dX = d2l._fp8_mm(dy, (wq, ws), native, ctx.dtypes[0])  # dY W
        dW = d2l._fp8_mm(dy, (xq, xs), native, ctx.dtypes[1], ta=True)
        return dX, dW, None, None  # dW = dY^T X

#@save
class Fp8Linear(nn.Linear):
    """nn.Linear with fp8 GEMMs: X, W in E4M3, dY in E5M2, fp32
    accumulation; simulated, or native (torch._scaled_mm, Ada or newer).
    While self.track, .stats() reports each training step's casts."""
    def __init__(self, in_features, out_features, bias=False,
                 granularity='tensor', scale_mode='current', native=False):
        super().__init__(in_features, out_features, bias=bias)
        self.granularity, self.scale_mode = granularity, scale_mode
        self.native, self.track, self.records = native, False, []
        self.state = {'x': {}, 'w': {}, 'dy': {}}  # delayed: amax histories

    def quant(self, t, role, training=True):
        """A cast of operand role; outside training (no gradients, e.g. a
        validation pass) the amax history is read but not updated."""
        fmt = 'e5m2' if role == 'dy' else 'e4m3'
        gran = d2l._fp8_granularity(self.granularity, role)
        state = self.state[role] if training else dict(self.state[role])
        q, s = fp8_quant(t, fmt, gran, self.scale_mode, state)
        if self.track and training:
            self.records.append(d2l._fp8_record(t, q, s, fmt, gran, role))
        return q, s

    def forward(self, X):
        Y = _Fp8Matmul.apply(X.reshape(-1, X.shape[-1]), self.weight, self,
                             torch.is_grad_enabled())
        Y = Y.reshape(*X.shape[:-1], -1)
        return Y if self.bias is None else Y + self.bias

    def stats(self):  # the mean per operand since the last call
        table, self.records = d2l._fp8_stats_table(self.records), []
        return table
```

The layer can be checked without training anything, and the checks are
predictions. In the relative regime a cast to E4M3 has an NMSE of about
$2^{-6}/24$, the middle of the range derived above and the value that the
opening measured. The forward product has two rounded operands. Their
errors are independent, so their squared relative errors add, and the
relative error of the product should be about
$\sqrt{2 \cdot 2^{-6}/24} = 0.036$. In the two gradient products one operand
is in E5M2, with two mantissa bits, and the same argument gives
$\sqrt{(2^{-4} + 2^{-6})/24} = 0.057$. The cell compares the simulated layer
with `F.linear` and with its gradients in fp32.

```{.python .input #low-precision-fp8-checks}
%%tab pytorch
torch.manual_seed(0)
lin = Fp8Linear(512, 256)  # simulated, on the CPU
Xc = torch.randn(1024, 512, requires_grad=True)
Y, Y_ref = lin(Xc), F.linear(Xc, lin.weight)
dY = torch.randn_like(Y)
dX, dW = torch.autograd.grad(Y, (Xc, lin.weight), dY)
dX_ref, dW_ref = torch.autograd.grad(Y_ref, (Xc, lin.weight), dY)
rel = lambda a, b: float((torch.dist(a, b) / b.norm()).detach())
analytic = math.sqrt(2 * 2 ** -6 / 24)  # two E4M3 casts
assert rel(Y, Y_ref) < 2 * analytic  # claim 6
assert rel(dX, dX_ref) < 0.1 and rel(dW, dW_ref) < 0.1
print(f'forward error: {rel(Y, Y_ref):.1e} (analytic {analytic:.1e})')
print(f'input / weight grad error: {rel(dX, dX_ref):.1e} / '
      f'{rel(dW, dW_ref):.1e}')
```

Both predictions hold to within a few percent. Two checks remain. On a GPU
with fp8 tensor cores, the native product should agree with the simulated
one up to the rounding of its bf16 output. And a delayed scale should fail
in the way that we said it would. We feed the cast sixteen tensors with
entries between $-1$ and 1, which fills its history, and then one with
entries spread evenly between $-6$ and 6. The scale still believes in a
maximum of 1, so every entry beyond 1 should saturate, five sixths of the
tensor.

```{.python .input #low-precision-fp8-native}
%%tab pytorch
dev = d2l.try_gpu()
if d2l.has_fp8_cores(dev):  # Ada or newer
    sim = Fp8Linear(512, 256).to(dev)
    nat = Fp8Linear(512, 256, native=True).to(dev)
    nat.load_state_dict(sim.state_dict())
    Xg = torch.randn(1024, 512, device=dev, dtype=torch.bfloat16)
    err = rel(nat(Xg).float(), sim(Xg).float())
    assert err < 5e-3  # claim 6: bf16 output rounding, no more
    print(f'native vs simulated ({d2l.device_name(dev)}): {err:.1e}')
else:
    print('native vs simulated: skipped (needs an Ada or newer GPU)')
state = {}  # delayed scaling: a history of 16 amaxes near 1, then a jump
for _ in range(16):
    fp8_quant(2 * torch.rand(4096) - 1, scale_mode='delayed', state=state)
q, _ = fp8_quant(12 * torch.rand(4096) - 6, scale_mode='delayed', state=state)
saturated = float((q.float().abs() == 448).float().mean())
print(f'delayed scaling after a 6× jump: {saturated:.0%} saturated at 448')
```

The native product agrees with the simulation to better than one part in a
thousand, so what we simulate is what the hardware computes. And five
entries in six were clipped, without an error or a warning. This is the
hazard of delayed scaling: when a tensor grows faster than its history the
cast clips it silently, and the only way to know is to count.

### The Four-Bit Layer

The four-bit layer `Fp4Linear` follows the training recipe of the NVFP4
paper :cite:`Abecassis.Agrusa.Ahn.ea.2025`. In the forward pass
$\mathbf{X}$ and $\mathbf{W}$ are rounded to nearest, with the weight
scaled in tiles of $16 \times 16$ entries. The reason for the tiles is that
the forward product reads $\mathbf{W}$ along its rows and the
input-gradient product reads it along its columns. With blocks of 16 in one
direction the two would see two different rounded matrices, and the
backward pass would differentiate a function that the forward pass never
computed. In the backward pass the gradients are rounded stochastically,
and the two operands of the weight-gradient product are rotated by a random
Hadamard matrix over groups of 16 tokens.

```{.python .input #low-precision-fp4-linear}
%%tab pytorch
#@save
class _Fp4Matmul(torch.autograd.Function):
    """Y = X W^T with NVFP4 operands (the NVFP4 recipe): simulated, or
    on FP4 tensor cores where the GPU has them (d2l._fp4_mm)."""
    @staticmethod
    def forward(ctx, X, W, lin):
        ctx.lin = lin
        ctx.save_for_backward(X, W)
        Wq = d2l._fp4_weight(W, lin.block, lin.weight_block2d,
                             scale=lin.scale)
        Xq = fake_quant_fp4(X, lin.block, lin.scale)
        return d2l._fp4_mm(Xq, Wq.T, lin, d2l._out_dtype(X), raw=(X, W.T))

    @staticmethod
    def backward(ctx, dY):
        (X, W), lin = ctx.saved_tensors, ctx.lin
        q = lambda t, r, dim=-1: fake_quant_fp4(t, lin.block, lin.scale,
                                                rounding=r, dim=dim)
        sr = 'sr' if lin.sr_grads else 'rtn'  # stochastic for gradients
        Wq = d2l._fp4_weight(W, lin.block, lin.weight_block2d, dim=0,
                             scale=lin.scale)
        dX = d2l._fp4_mm(q(dY, sr), Wq, lin, X.dtype, raw=(dY, W))  # dY W
        if lin.H is not None:  # rotate each 16 tokens: dY^T X is unchanged
            X, dY = d2l._rotate_rows(X, lin.H), d2l._rotate_rows(dY, lin.H)
        dW = d2l._fp4_mm(q(dY, sr, 0).T, q(X, 'rtn', 0), lin, W.dtype,
                         raw=(dY.T, X), weight=False)  # not in W's tiles
        return dX, dW, None  # dW = dY^T X, blocks along the tokens

#@save
class Fp4Linear(nn.Linear):
    """nn.Linear with NVFP4 (or MXFP4: block=32, scale='pow2') training
    GEMMs; native=None: on FP4 tensor cores where the GPU has them."""
    def __init__(self, in_features, out_features, bias=False, block=16,
                 weight_block2d=True, hadamard=16, sr_grads=True,
                 scale='e4m3', native=None):
        super().__init__(in_features, out_features, bias=bias)
        self.block, self.weight_block2d = block, weight_block2d
        self.sr_grads, self.scale, self.native = sr_grads, scale, native
        H = (d2l._hadamard(hadamard, torch.Generator().manual_seed(0))
             if hadamard else None)  # a random Hadamard transform
        self.register_buffer('H', H, persistent=False)

    def forward(self, X):
        Y = _Fp4Matmul.apply(X.reshape(-1, X.shape[-1]), self.weight, self)
        Y = Y.reshape(*X.shape[:-1], -1)
        return Y if self.bias is None else Y + self.bias
```

`Fp4Linear` has a native path as well. GPUs of the Blackwell generation have
tensor cores that multiply E2M1 operands, and on such a GPU the layer sends
them the same rounded operands as four-bit codes with their block scales.
The next cell asks the library which path this machine takes.

```{.python .input #low-precision-fp8-and-nvfp4-linear-layers-1}
%%tab pytorch
print(d2l.fp4_backend(d2l.try_gpu()))
```

It is the simulated path, as on every GPU that this chapter ran on. Every
four-bit number in this section is therefore a statement about numerics. The
native path has been tested on a CPU with the hardware call replaced by a
stand-in, where the codes and scales that it hands over reproduce the
simulator's operands exactly. It has not run on a Blackwell GPU. What should
happen there can be stated in advance. Each of the three products should
match the simulated one to a relative difference below $4 \times 10^{-3}$,
which is bf16 rounding: the simulator rounds its operands to bf16 and the
hardware does not. And the final loss of a native run should differ from
that of the simulated run with the same seed by less than the half-width of
the interval for one more seed that we compute below. Until somebody runs
both tests on a Blackwell GPU this is a prediction, and we quote no speed
for four bits. :numref:`tab_lm_lowp_hardware` summarizes what runs where.

:Where the formats of this section are multiplied natively. The GPUs of this chapter are of the Ada generation.
:label:`tab_lm_lowp_hardware`

| GPU generation | bf16 | fp8 | MXFP4 and NVFP4 |
|---|---|---|---|
| Ampere (A100) | native | simulated | simulated |
| Ada (RTX 40 series) and Hopper (H100) | native | native | simulated |
| Blackwell (B200, RTX 50 series) | native | native | native; the path is written and has not run |

## The Cost Model and the Training Runs

### The GEMM Crossover and Amdahl's Bound

We turn to the second question. The datasheet lists fp8 products at twice
the rate of bf16 products, 330 against 165 TFLOP/s on the RTX 4090
(:numref:`tab_gpu_specs`). A training step is not a GEMM, however, and there
are two separate reasons why a ratio of peak rates is not a speedup.

The first reason is the casts. The operands arrive in bf16 and must be cast
before every product, because activations and gradients are new at every
step and the weights have just been updated. A cast is no work for the
tensor cores. It is a pass over memory that reads two bytes per value and
writes one. In the language of :numref:`sec_perf_model`, fp8 saves time in a
compute-bound kernel and spends time in bandwidth-bound ones. Let us count
both for a layer with a weight matrix of $n \times n$ and a step of $M$
tokens, where $M$ is much larger than $n$.

First the time saved. Each of the three GEMMs runs over $M$ tokens and two
dimensions of size $n$, which takes $2Mn^2$ FLOPs, so the three take
$6Mn^2$. If bf16 reaches a fraction $\eta$ of its peak rate $P$ and fp8 is
$r$ times as fast, fp8 saves the time $(6Mn^2/\eta P)(1 - 1/r)$.

Then the time spent. The casts of $\mathbf{X}$ and $\textrm{d}\mathbf{Y}$
each read $Mn$ values of two bytes and write them in one byte, $6Mn$ bytes
for the two tensors. The weight adds $3n^2$ bytes, which is little as long
as $M$ is much larger than $n$, and we drop it. At a memory bandwidth of
$\beta_{\textrm{mem}}$, the $\beta$ of :numref:`sec_perf_model`, a plain
pass over these bytes would take $6Mn/\beta_{\textrm{mem}}$. Real casts are
slower, and we write $\kappa \geq 1$ for the factor by which they are.

fp8 wins when it saves more than it spends. Dividing both times by $6Mn$
leaves a condition on the width alone:

$$n > n^* = \kappa\,\eta\,\frac{P}{\beta_{\textrm{mem}}}\,\frac{r}{r-1}.$$
:eqlabel:`eq_lm_lowp_crossover`

The number of tokens has cancelled. Each token costs $6n$ bytes of casts and
$6n^2$ FLOPs of products, so the width of a layer is the arithmetic
intensity of its casts, in FLOPs per byte. And $P/\beta_{\textrm{mem}}$ is
the ridge point of :numref:`sec_perf_model`, about 164 FLOPs per byte for
bf16 on the RTX 4090. With $r = 2$ and $\kappa = \eta = 1$ the crossover
lies at $n^* \approx 330$: under ideal casts, fp8 would win for every
layer wider than twice the ridge point. Real casts are less tidy.
The two backward products need $\mathbf{X}$ and $\textrm{d}\mathbf{Y}$ in a
second memory layout, and the two transposed copies read and write another
$4Mn$ bytes, which moves the crossover to $n^* \approx 550\kappa$. As for
$\kappa$, we have to measure it.

The cell times the training step of one linear layer, the forward product
and both backward products, for $M = 16{,}384$ tokens, as many as one step
of the runs below has, and for widths from 512 to 4,096. It does so in bf16,
in fp8 with the casts that a step needs, and in fp8 with operands that were
cast beforehand, which is the GEMM alone. The sweep ran in a process of its
own on a GPU that did nothing else, and the notebook loads its stored
result.

```{.python .input #low-precision-gemm-sweep}
%%tab pytorch
cfg = d2l.r2_config('fp8')  # the preset of the arms below
arch = cfg.arch
M = cfg.global_batch * arch.T  # tokens in one step of the arms
SHAPES = [(M, arch.d, n) for n in (arch.d, arch.H_kv * arch.d_h, arch.f)] + [
    (M, arch.f, arch.d)]  # W_q and W_o; W_k and W_v; W_g and W_1; W_2
sweep = d2l.fp8_gemm_sweep(m=M, ns=(512, 768, 1024, 1536, 2048, 3072, 4096),
                           shapes=SHAPES)
t = sweep.table.set_index('n')
ratio, n_max = t['fp8 with casts'] / t['bf16'], t.index[-1]
# claim 7: the crossover, the smallest n from which every larger n wins
wins = [n for n in ratio.index if (ratio[ratio.index >= n] > 1).all()]
if wins:
    print(f'fp8 with casts beats bf16 from n = {wins[0]:,} on '
          f'(n = {n_max:,}: ×{ratio[n_max]:.2f})')
else:
    print(f'fp8 with casts does not beat bf16 at n = {n_max:,} '
          f'(×{ratio[n_max]:.2f})')
print(f'fp8 without casts / bf16 at n = {n_max:,}: '
      f'×{t["fp8 GEMM only"][n_max] / t["bf16"][n_max]:.2f} (datasheet ×2)')
d2l.plot_gemm_sweep(sweep)
```

Without the casts, fp8 runs at 1.99 times the rate of bf16 for the widest
layer. The datasheet tells the truth about the GEMM. With the casts, fp8 is
slower than bf16 up to $n = 2{,}048$ and faster from $n = 3{,}072$, and at
$n = 4{,}096$ it is ahead by 16%, where the datasheet had promised a factor
of two. If we take $\eta = 1$, a crossover between 2,048 and 3,072
corresponds to a $\kappa$ of four to five in
:eqref:`eq_lm_lowp_crossover`: the casts and copies of this sweep took four
to five times as long as their bytes would need at the bandwidth of the
datasheet. A bf16 product that runs below its peak rate would make $\kappa$
larger still. Three things contribute, and the sweep does not separate
them. A cast under current scaling reads its tensor twice, once to find the
largest magnitude and once to round. A transposed copy does not walk
through memory in order. And the sweep ran under a workaround for a
compiler fault, to which we come below, that sends every transposed fp8
copy through a kernel of its own, so a part of the factor belongs to our
tools and not to the format.

For the model that we are about to train this is unwelcome news. Its linear
layers have widths of 768, 2,048 and 256, and all of them lie below the
crossover.

The second reason would remain even if casts cost nothing. It is Amdahl's
law, which we met in :numref:`sec_multi_gpu` for GPUs that are added and
which holds unchanged for bits that are removed. If the GEMMs that are cast
take a share $\phi$ of the bf16 step, and they become $r$ times faster while
nothing else changes, the step is faster by the factor

$$\frac{1}{(1 - \phi) + \phi/r}.$$
:eqlabel:`eq_lm_lowp_amdahl`

For $\phi = 1/2$ and $r = 2$ this is $4/3$, and it reaches $r$ only when the
step consists of nothing but GEMMs. Casts can only add time, so
:eqref:`eq_lm_lowp_amdahl` is an upper bound for any $\kappa$. Its inputs
cannot be read off a datasheet. Nor can $\phi$ be read off a count of FLOPs,
because the kernels between the products perform few FLOPs and take much
time. Both must come from the profile of a run.

### Five Arms on One Model

The question about the loss needs runs as well, and more than one per
format: a difference between two runs means nothing until we know how far
apart two runs end that differ only in their seed
(:numref:`subsec_lm_ref_noise`). The model for the comparison is a decoder
of the same family as the reference model, at a preset of its own.

```{.python .input #low-precision-preset}
%%tab pytorch
a = cfg.arch  # the preset of the sweep cell
with torch.device('meta'):  # shapes only, no memory
    P = sum(p.numel() for p in d2l.PackedGPT.from_arch(a).parameters())
widths = (a.d, a.f, a.H_kv * a.d_h)
tokens = cfg.steps * cfg.global_batch * a.T
print(f'{P:,} parameters; QK-norm {"on" if a.qk_norm else "off"}; widths '
      f'{", ".join(map(str, widths))}, multiples of 16: '
      f'{all(w % 16 == 0 for w in widths)}')
print(f'{cfg.steps:,} steps × {cfg.global_batch} × {a.T:,} = {tokens:,} '
      f'tokens')
print(f'WSD: warmup {cfg.warmup}, decay from step {cfg.steps - cfg.decay:,} '
      f'over {cfg.decay}; peak learning rate {cfg.peak_lr:g}')
```

The model has 75.5 million parameters in 8 blocks. Its widths are the three
that the sweep placed below the crossover: 768 for the blocks,
2,048 inside the feed-forward layers and 256 for the key and value
projections. All are multiples of 16, which the fp8 kernels require of
every dimension. The model uses QK-norm
(:numref:`subsec_lm_ref_instabilities`), so the attention logits are
bounded in every arm. It is trained on 20 million tokens in the manner of
the reference run: AdamW with fp32 master weights, a learning rate that
warms up, stays constant and decays, and a compiled training step.

As in :numref:`sec_lm_reference_model`, an arm is one of a set of runs that
differ in a single setting. There are five here.

- `bf16` is the baseline, with four seeds. Nobody trains in fp32 any more,
  and a speedup against fp32 would be bf16's own.
- `tensorwise` is the fp8 training of the `torchao` library
  :cite:`Or.Jain.Vega-Myhre.ea.2025` with one current scale per tensor,
  E4M3 for $\mathbf{X}$ and $\mathbf{W}$ and E5M2 for
  $\textrm{d}\mathbf{Y}$, native and inside the compiled step. It has two
  seeds.
- `rowwise` is the same library's recipe with one scale per row and E4M3
  for all three operands, with one seed. Its scales are rounded to powers
  of two, upward in our convention $s = \textrm{amax}/Q$, so that no entry
  saturates.
- `delayed` uses our `Fp8Linear` with delayed scales and records the operand
  statistics at every tenth step. Its products are native but run outside
  the compiled step (`eager` in the table), so no speed is shown for it.
- `nvfp4-mlp` puts the simulated `Fp4Linear` on the three matrices of every
  feed-forward layer and leaves attention in bf16.

The fp8 arms convert every linear layer inside the blocks, the four
projections of attention and the three matrices of the feed-forward layer.
The embedding and the output head stay in bf16 in every arm. Throughput is
the median over steps 200 to 400, after compilation and with the GPU
synchronized, and IQR is the interquartile range over the same steps. The
nine runs take about an hour on one GPU, so the notebook loads their stored
results.

```{.python .input #low-precision-arms}
%%tab pytorch
ARMS = {  # name: (recipe, seeds)
    'bf16': ('bf16', (0, 1, 2, 3)),
    'tensorwise': ('torchao-tensorwise', (0, 1)),
    'rowwise': ('torchao-rowwise', (0,)),
    'delayed': ('fp8-delayed', (0,)),
    'nvfp4-mlp': ('nvfp4-mlp', (0,))}
runs = d2l.lowp_arms(cfg, ARMS)  # speeds: '—' where fp8 runs outside compile
print(runs.table.to_string(index=False, na_rep='—', formatters={
    'val loss': '{:.3f}'.format, 'tok/s': '{:,.0f}'.format,
    'IQR': '{:,.0f}'.format, '÷bf16': '{:.2f}'.format,
    'GiB': '{:.1f}'.format}))
```

The loss column is quickly read. The three fp8 arms end within 0.006 nats
of bf16, and the four-bit arm ends about 0.04 nats above it. Whether 0.006
nats is the same loss depends on the seeds, to which we come in a moment.
The column that divides the throughput by bf16's holds the surprise: fp8
with one scale per tensor is 7% *slower* than bf16, and with one scale per
row it is 30% slower. The interquartile ranges are below 1% of the medians,
so this is not noise in the measurement. Peak memory, the last column, is
about a tenth lower in these two arms, a saving whose source we did not
trace. A format whose products run twice as fast has made the step slower.
Before we blame anything, let us compute what was possible.

The first bf16 run was profiled for ten steps. The profile sorts the time of
the kernels into the GEMMs of the linear layers in the blocks, which are the
ones that fp8 converts, the GEMMs of the output head, and everything else.
The share $\phi$ is the first of these divided by the whole step. For $r$ we
take the best case, the sweep's speedup without casts at the shapes of this
model's layers. The cell prints the bound :eqref:`eq_lm_lowp_amdahl` and
the profiles of the bf16 step and the `tensorwise` step side by side. Its
plot shows the validation losses relative to the mean of the bf16 seeds,
with the range of the four seeds shaded, and the three throughputs.

```{.python .input #low-precision-amdahl}
%%tab pytorch
ms = runs.profile.pivot_table('ms', 'kernels', 'arm', sort=False)  # per step
ms.loc['whole step'] = ms.sum()
s = ms.loc['block GEMMs', 'bf16'] / ms.loc['whole step', 'bf16']
COUNTS = [2, 2, 2, 1]  # per block: W_q, W_o | W_k, W_v | W_g, W_1 | W_2
r = float((sweep.shapes['bf16'] * COUNTS).sum() /
          (sweep.shapes['fp8 GEMM only'] * COUNTS).sum())
bound = 1 / ((1 - s) + s / r)  # casts only add time: an upper bound
print(f'GEMM share of a bf16 step: {s:.2f}; fp8 GEMM-only speedup: ×{r:.2f}')
print(f'end-to-end bound: ×{bound:.2f}')
print(ms[['bf16', 'tensorwise']].rename_axis(
    index=None, columns='ms per step').round(1).to_string())
d2l.plot_lowp_runs(runs, bound)
```

The GEMMs that fp8 can reach are one fifth of this model's step. At a width
of 768 and windows of 1,024 tokens, more than half of the step falls into
the row of other kernels. The profile does not break this row down. It
must contain the scores and weighted sums of attention, which are matrix
products that fp8 does not convert, together with normalization, the
elementwise operations and the optimizer. The best speedup of the block
GEMMs at these shapes is 1.86, so by :eqref:`eq_lm_lowp_amdahl` the step
could have gained 10% at most, with casts that cost nothing. That is the
ceiling, and the dashed line in the plot.

The table of milliseconds shows what happened below it. The GEMMs in the
blocks did become faster, from 31 to 17 ms per step, which is nearly the
whole of what the sweep promised. But the fp8 step also contains 18 ms of
fp8 copies, 8 ms more in the other kernels, which now include the casts
that the compiler fuses into them, and 2 ms more on the host. Fourteen
milliseconds were saved and twenty-eight spent, and a step of 157 ms became
one of 171 ms.

The row of fp8 copies needs an explanation, because it is a fault of our
tools and not a property of the format. The compiler that this book is
built with (PyTorch 2.11 with Triton 3.6) produces a wrong kernel when it
fuses an fp8 cast with stores in two memory layouts. Our runs, like the
sweep above, therefore send every fp8 copy through a kernel of its own, and
in the training step these copies are the 18 ms. Without them the step
would take about 153 ms and be level with bf16 to within a few percent,
which is arithmetic on the table and not a measurement. Even a faultless
compiler would leave the casts, and above them the ceiling of 10%.

The `rowwise` arm fared worse, and for it we can offer a mechanism but no
measurement. A scale can be taken out of a matrix product only if it is
constant along the dimension that the product sums over. Each operand
enters two products that sum over different dimensions, so with one scale
per row it has to be cast twice, once with scales along each dimension.
That makes six casts per layer and step where one scale per tensor needs
three. The profile on this page covers the `tensorwise` arm only, and how
the 30% divide among casts, copies and products we cannot say.

The throughput gains that have been reported for fp8 belong to much larger
models; one group measured up to about a third for a model of 7 billion
parameters on other accelerators :cite:`Fishman.Chmiel.Banner.ea.2024`. The
advice that follows from our own numbers is to profile before converting.
If the products that fp8 would replace are a fifth of the step, or the
layers are narrower than the crossover, the datasheet's factor of two is not
on offer.

### Loss and Operand Statistics

Is the loss of the fp8 arms the loss of bf16? The four bf16 seeds have a
mean and a standard deviation $\hat\sigma$. If fp8 changed nothing, an fp8
run would be one more draw from the same distribution, and one more draw
falls within $t_3\,\hat\sigma\sqrt{1 + 1/4}$ of the mean with a probability
of 95%. Here $t_3 = 3.18$ is the quantile of Student's distribution for
three degrees of freedom, and the root adds the uncertainty of a mean of
four runs to the spread of a single run.

```{.python .input #low-precision-seed-noise}
%%tab pytorch
final = runs.losses.dropna(subset=['val_loss']).groupby(
    ['arm', 'seed'])['val_loss'].last()
bf16 = final['bf16'].to_numpy()
m, h = d2l.t_interval(bf16)  # mean, half-width of the 95% interval for it
sd = bf16.std(ddof=1)
half = h * math.sqrt(len(bf16) + 1)  # one more seed: t s sqrt(1 + 1/n)
lo, hi = m - half, m + half
print(f'bf16, {len(bf16)} seeds: {m:.3f} (SD {sd:.3f})')
print(f'95% interval for one more bf16 seed: [{lo:.3f}, {hi:.3f}]')
tw = final['tensorwise']
print(f'tensorwise seeds {", ".join(map(str, tw.index))}: '
      + ', '.join(f'{v:.3f} ({"inside" if lo <= v <= hi else "outside"})'
                  for v in tw))
```

The bf16 seeds scatter with a standard deviation of 0.008 nats, and one more
seed should end between 4.57 and 4.62. Both `tensorwise` runs do, and so do
the `rowwise` and `delayed` runs of the arms table. In its loss, fp8
training of this model cannot be told from another seed of bf16 training.
This agrees with what is reported at scale: under DeepSeek-V3's recipe the
loss stayed within 0.25% of the bf16 loss on two models trained for about a
trillion tokens :cite:`Liu.Feng.Xue.ea.2024`. Note what our test cannot do.
A quarter of a percent of our loss is 0.01 nats, and four seeds would not
have noticed a difference of that size. They exclude one about three times
larger. (The band in the plot above is the range of the four seeds, which
is narrower than this interval.)

The `delayed` arm lets us compare the two ways of choosing a scale on the
same tensors. At every tenth step it recorded, for each operand, the share
of entries that saturated and the share that underflowed under its delayed
scale, together with the share that would have underflowed under a current
scale, which cannot saturate. The cell averages these shares over 50 steps
on either side of the two points at which the schedule changes, the end of
warmup and the start of the decay. Shares are in parts per million (ppm),
and the last column divides the delayed underflow by the current one.

```{.python .input #low-precision-scaling-stats}
%%tab pytorch
WINDOW = 50  # steps on either side of a phase change
phases = {'warmup end': cfg.warmup, 'decay start': cfg.steps - cfg.decay}
print(f'{"in ppm":>11} {"operand":>7} {"saturated":>9} {"underflow":>9} '
      f'{"(current)":>9} {"ratio":>6}')
for phase, step in phases.items():
    near = runs.stats[(runs.stats['step'] - step).abs() <= WINDOW]
    ppm = 1e6 * near.groupby('role').mean(numeric_only=True)
    for role in ('x', 'w', 'dy'):
        sat, under, cur = ppm.loc[role, ['saturation', 'underflow',
                                         'underflow_current']]
        under_ratio = f'{under / cur:.2f}' if cur > 0 else '—'
        print(f'{phase:>11} {role:>7} {sat:>9.3g} {under:>9.3g} {cur:>9.3g} '
              f'{under_ratio:>6}')  # ratio: delayed / current
d2l.plot_lowp_stats(runs.stats, marks=(cfg.warmup, cfg.steps - cfg.decay))
```

Everything in this table is small. About one entry in a million saturates,
or fewer, and at most a few hundred in a million underflow. Within that, the
operands differ. For the weights the two scales give the same underflow,
since weights change slowly and their history is a good guide. For the
activations the two scales agree at the end of warmup, and the delayed
scale loses about an eighth more entries at the start of the decay. For the
gradient it loses about twice as many at the end of warmup and 1.6 times as
many at the start of the decay. The construction of the scale suggests the
reason. The largest of sixteen recent maxima lies above a typical maximum
whenever the maximum fluctuates from batch to batch, as that of a gradient
does. The scale is then too large, and more small entries fall below the
grid.

The plot shows the same order throughout the run, and a short burst of
saturated activations early in warmup. None of this harmed the run, whose
loss lies inside the interval. The danger of delayed scaling is the jump
that we staged above, which this run did not contain, and a run that uses
delayed scales should log its saturation for that reason.

The four-bit arm remains. The cell expresses its distance from the bf16 mean
in standard deviations of the seeds, and names the path on which it ran.

```{.python .input #low-precision-nvfp4-gap}
%%tab pytorch
gap = final['nvfp4-mlp'].mean() - m
where = 'inside' if lo <= m + gap <= hi else 'outside'
path = runs.table.set_index('arm').loc['nvfp4-mlp', 'native']
path = {'eager': 'native FP4'}.get(path, path)  # 'simulated' off Blackwell
print(f'NVFP4 ({path}, MLP) − bf16 mean: {gap:+.3f} = {gap / sd:.1f} '
      f'seed SDs, {where} the 95% interval')
```

The simulated four-bit run ends 0.035 nats above bf16. That is more than
four standard deviations of the seeds and outside the interval: one more
bf16 seed would rarely end so high. It is also under 1% of the loss, and it
is the size of gap that the recipe's authors report. For a model of 12
billion parameters trained on 10 trillion tokens, their NVFP4 loss stays
within 1% of an fp8 baseline during the stable phase of the schedule and
drifts to about 1.5% during the decay, with comparable accuracy on
downstream tasks. They recover most of the gap by finishing the run in
higher precision :cite:`Abecassis.Agrusa.Ahn.ea.2025`. The larger models of
the Nemotron 3 family were pretrained in NVFP4 on native four-bit hardware
for up to 25 trillion tokens, and in their authors' ablations the loss
stayed within 1% of bf16 :cite:`Blakeman.Grattafiori.Basant.ea.2025`. A
later refinement goes back to the widest gap of the grid, the one between 4
and 6 that our rotated block ran into. It scales some blocks so that their
largest entry lands on 4, and reports a loss closer to bf16
:cite:`Cook.Guo.Xiao.ea.2025`.

:numref:`tab_lm_lowp_recipes` sets the recipes of this section next to those
of the published runs, whose rows were read from the cited reports. Three
things are worth seeing in it. The embedding, the output head and
normalization are left alone by DeepSeek-V3 and by the NVFP4 recipe alike,
in eight bits as in four. The published four-bit recipes also keep whole
blocks at one or both ends of the network in bf16, which neither fp8 recipe
does. And only DeepSeek-V3 guards the sum inside a product, by moving
partial sums to fp32. DeepSeek-V3 and the NVFP4 paper both state that
master weights stay in fp32, and DeepSeek-V3 stores the two moments of
AdamW in bf16.

:Low-precision training recipes of this section and of three published runs.
:label:`tab_lm_lowp_recipes`

| Recipe | Operands and scales | Rounding and additions | Kept in higher precision |
|---|---|---|---|
| `tensorwise` (this section) | $\mathbf{X}$, $\mathbf{W}$ in E4M3, $\textrm{d}\mathbf{Y}$ in E5M2; one current scale per tensor | to nearest | embedding, output head, normalization, attention scores |
| `nvfp4-mlp` (this section, simulated) | NVFP4 in the feed-forward layers: blocks of 16, weights in $16 \times 16$ tiles | to nearest forward, stochastic for gradients; Hadamard rotation of size 16 on the weight-gradient operands | all of the above and the projections of attention |
| DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` | E4M3 for all operands; current scales per $1 \times 128$ tile of activations and per $128 \times 128$ block of weights | rounding mode not stated; partial sums moved to fp32 every 128 elements | embedding, output head, expert gating, normalization, attention operators |
| NVFP4 pretraining :cite:`Abecassis.Agrusa.Ahn.ea.2025` | NVFP4 for all operands; weights in $16 \times 16$ tiles | as `nvfp4-mlp` | the first two and the last eight blocks (16% of the linear layers), embedding, output head, normalization, attention scores and softmax |
| Nemotron 3 :cite:`Blakeman.Grattafiori.Basant.ea.2025` | as the row above, on native four-bit products | as the row above | the last 15% of the network and the projections of attention in bf16; the output projections of its state-space layers in an eight-bit block format |

Our own four-bit run has 75 million parameters and 20 million tokens, four
bits in its feed-forward layers only, and no four-bit hardware. It shows
that the simulated recipe trains stably and what it costs here. It leaves
two questions open, and our GPUs cannot close either. One is whether the
gap in the loss stays below a percent as models grow, as the recipe's
authors report, or needs their remedy of a final phase in higher precision.
The other is what four-bit products gain in time, since none ran here, and
this section has given reasons not to take that number from a datasheet.
Both are questions about training. Once training is over the weights no
longer change and can be rounded once, with more care than a training step
can afford, and :numref:`chap_lm_compression` takes the same formats up
from there. But training is not always over when a run ends. A finished
model can be loaded again and trained on new text, and what it then loses
of what it knew is the next question.

## Summary

Eight-bit and four-bit formats have so few values that the scale which
places them on the data decides the error. One scale per tensor is enough
for E4M3 on activations and ruins E2M1, where an outlier of $\rho$ standard
deviations leaves the rest of its block with a normalized error of
$\rho^2/1728$; a scale per block of 16 confines that damage to fifteen
neighbours. Only the operands of the three GEMMs of each linear layer are
cast, while master weights, optimizer state, the loss, normalization, the
embedding, the output head and attention scores stay in higher precision.
With gradients rounded stochastically, so that small contributions survive
in the sum over steps, simulated NVFP4 in the feed-forward layers cost
under 1% of the loss, and fp8 training ended with a loss that could not be
told from another bf16 seed. In speed, fp8 made the step of our model of 75
million parameters 7% slower: its GEMMs ran 1.8 times faster, but they were
a fifth of the step, which bounds the gain at 10%, and the casts, together
with the copies of a compiler workaround, cost more than the products
saved. A ratio of peak rates becomes a speedup only for layers wider than a
crossover and for steps that consist mostly of products, and both
conditions are checked with a profile.

## Exercises

1. **Block sizes.** For Gaussian values the mean largest magnitude in a
   block is about $2.1\sigma$ for $K = 16$ and $2.8\sigma$ for $K = 128$.
    1. Suppose that every entry were in the absolute regime. By what factor
       would the NMSE of E2M1 grow from $K = 16$ to $K = 128$? Compare with
       the measured column of the block-size table, and explain the
       difference with the two regimes.
    1. For a block of 16 with a maximum of $2.1\sigma$, which share of
       Gaussian entries lies in the absolute regime, and which share is
       rounded to zero?
    1. NVFP4 spends 8 bits on the scale of 16 values. How many bits per value
       would blocks of 8 and of 128 cost? Use the same table to argue
       whether the halving from 16 to 8 would be worth its bits.
   :exlabel:`ex_lm_low_precision-blocks`

1. **Range and precision.**
    1. The smallest positive value is $2^{-9}$ for E4M3, $2^{-16}$ for E5M2
       and 0.5 for E2M1, and an entry underflows when it lies below half of
       that value. The text found that an E4M3 cast with one scale keeps
       entries down to 460,000 times below the largest entry of the tensor.
       Compute this ratio for E5M2 and for E2M1, and express all three in
       decimal orders of magnitude.
    1. In one batch the gradient $\textrm{d}\mathbf{Y}$ of a layer has rows
       whose norms differ by a factor of $10^4$ between tokens. What happens
       to the small rows in E4M3 and in E5M2 with one scale per tensor? What
       happens with one scale per row?
    1. Someone swaps the two formats, E5M2 for $\mathbf{X}$ and
       $\mathbf{W}$ and E4M3 for $\textrm{d}\mathbf{Y}$. Predict the relative
       error of the forward product with the argument of this section, and
       say what the swap risks in the backward pass.
   :exlabel:`ex_lm_low_precision-formats`

1. **Stochastic rounding.** A value lies a fraction $f$ of the way between
   two grid values that are one step apart.
    1. Show that stochastic rounding has mean error zero and variance
       $f(1 - f)$, and that rounding to nearest has the squared error
       $\min(f, 1 - f)^2$. Average both over a uniformly distributed $f$.
       By what factor does stochastic rounding increase the mean squared
       error of a single cast?
    1. The cell of this section added 10,000 contributions with $f = 0.2$.
       Compute the standard deviation of the stochastic sum. Was the result
       that the cell printed a typical one?
    1. Use both results to explain why the NVFP4 recipe rounds gradients
       stochastically and activations to nearest.
   :exlabel:`ex_lm_low_precision-sr`

1. **The crossover at other shapes.**
    1. A layer maps width $k$ to width $n$. Repeat the derivation of
       :eqref:`eq_lm_lowp_crossover` and show that the harmonic mean
       $2kn/(k + n)$ takes the place of $n$. Evaluate it for the four shapes
       of this section's model (768 to 768, 768 to 256, 768 to 2,048 and
       2,048 to 768), and compare with the measured crossover.
    1. At inference the weights are cast once and only the forward product
       runs. Derive the crossover for this case. Is it above or below that of
       training, without and with the transposed copies?
    1. The derivation assumed that the GEMM is compute-bound. Why does it
       fail for $M = 1$, the decoding of one token, and what does a narrow
       format gain there instead (:numref:`sec_perf_model`)?
   :exlabel:`ex_lm_low_precision-crossover`

1. **Amdahl in reverse.** Use the profile of the bf16 step.
    1. Suppose that at a fixed number of tokens the time of the GEMMs grows
       with $d^2$ and the time of everything else with $d$. Which share
       $\phi$ does a bound of 1.5 need at $r = 1.86$, and at which width is
       it reached, starting from $\phi = 0.2$ at $d = 768$? Name one row of
       the profile for which the assumption is doubtful.
    1. The output head takes 20 ms of the step and was not converted. What
       would the bound be if it were? Give a reason from this section for
       leaving it in bf16.
   :exlabel:`ex_lm_low_precision-amdahl`

1. [code] **Delayed scales after a jump.** Runs on a CPU.
    1. A delayed scale with a history of maxima near 1 meets a tensor with
       entries spread evenly between $-a$ and $a$. Predict the saturated
       share as a function of $a$. The cell of this section measured it for
       $a = 6$; check your formula with `fp8_quant` for $a = 2$ and
       $a = 20$.
    1. After a single large tensor the history holds its maximum for 16
       calls. Feed the cast one tensor with $a = 100$ and then Gaussian
       tensors of unit variance. Measure the underflow share in E4M3 and in
       E5M2 over the next 20 calls, and explain why this half of the hazard
       is mild in fp8. What would the same history do to E2M1?
    1. A margin sets the scale to twice the delayed value. What does it
       cost in E4M3, and why is the same margin not affordable in four bits?
   :exlabel:`ex_lm_low_precision-delayed`

1. [code] **Blocks and scales in training.** This needs one GPU for about 40
   minutes. Shorten the preset to 5 million tokens with
   `d2l.r2_config('fp8', steps=305, decay=46)`. Replace the three
   feed-forward matrices of every block (`blk.ffn.W_g`, `W_1` and `W_2` for
   each `blk` in `model.blks`) by an `Fp4Linear` that keeps their weights,
   with blocks of 16 and of 32 and with scales `'e4m3'` and `'pow2'`, and
   train each of the four variants with two seeds through `d2l.pretrain`, as
   :numref:`sec_lm_reference_model` does. Does the order of the final losses
   follow the order of the NMSE in the simulator's checks? Which of the
   differences are larger than the difference between your two seeds?
   :exlabel:`ex_lm_low_precision-sweep`

1. [code] **An outlier from SwiGLU.** In long fp8 runs, instabilities have
   been traced to the SwiGLU feed-forward layer, whose hidden activation is
   a product of two projections of the same input, so that it grows
   quadratically when the two weight vectors align
   :cite:`Fishman.Chmiel.Banner.ea.2024`. Build the smallest version: one
   SwiGLU unit of width 256 with Gaussian inputs, in which a single pair of
   rows of the two projection matrices is made parallel and scaled up by a
   factor $c$. For $c$ from 1 to 1,024, measure the NMSE of an E4M3 cast of
   the product that enters the third matrix, with one scale per tensor and
   with tiles of $1 \times 128$, and the same for E2M1 with blocks of 16.
   At which $c$ does each cast begin to lose the ordinary entries, and how
   do your thresholds compare with the ranges that you computed in Exercise
   :exref:`ex_lm_low_precision-formats`?
   :exlabel:`ex_lm_low_precision-swiglu`
<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §21.3]{.kicker}

Eight and four bits in the matrix products of a training step<br>**scales · block-scaling error · four-bit formats · casts and the crossover · Amdahl's bound**
:::
:::

::: {.slide title="Can We Halve the Width of a Number Again?"}
[The question]{.kicker}

Training in bf16 with fp32 master weights halves the bytes of every operand
and doubles the rate of the tensor cores. Narrower formats exist.

::: {.d2l-note .rule}
Two questions. Can activations, weights and gradients be written with so few
values without harm to the loss? And how much of the factor of two arrives at
the end of a training step?
:::

| format | codes | values per power of two | largest value | datasheet rate, RTX 4090 |
|---|---|---|---|---|
| bf16 | 65,536 | 128 | $3.4 \times 10^{38}$ | 165 TFLOP/s |
| fp8, E4M3 | 256 | 8 | 448 | 330 TFLOP/s |
| fp8, E5M2 | 256 | 4 | 57,344 | 330 TFLOP/s |
| four bits, E2M1 | 16 | 2 | 6 | no such tensor cores |
:::

::: {.slide title="One Scale for a Whole Tensor"}
[A first look]{.kicker}

::: {.cols .vc}
::: {.col}
- **The tensor:** the input of the feed-forward layer in the middle block of
  the 138M-parameter reference model, for $4 \times 1{,}024$ tokens.
- **A cast** divides by a scale and rounds to the format's values. "Zeroed"
  counts non-zero entries that come back as zero; NMSE is the squared error
  over the squared size of the tensor.
- **E2M1, one scale:** more than half of the entries vanish. With a scale
  per 16 values, fewer than a tenth do, and the error is below 1%.
- **E4M3** loses almost nothing either way (the share rounds to 0.0%):
  eight bits have range to spare here, four bits have none.
:::

::: {.col .fig}
@!low-precision-opening
:::
:::
:::

::: {.slide title="Three GEMMs per Linear Layer, Three Operands"}
[Operands and formats]{.kicker}

A linear layer computes one matrix product (GEMM) forward and two backward.
With $\textrm{d}\mathbf{Y}$ the gradient of the loss with respect to
$\mathbf{Y}$:

$$\mathbf{Y} = \mathbf{X}\mathbf{W}^\top, \qquad \textrm{d}\mathbf{X} = \textrm{d}\mathbf{Y}\,\mathbf{W}, \qquad \textrm{d}\mathbf{W} = \textrm{d}\mathbf{Y}^\top\mathbf{X}$$

- **Three operands**, each in two of the products. Low-precision training
  rounds (casts) only these; the products return in sixteen bits.
- **E4M3 for $\mathbf{X}$ and $\mathbf{W}$:** eight values per power of two
  over about 18 powers of two.
- **E5M2 for $\textrm{d}\mathbf{Y}$** when there is one scale per tensor:
  four values per power of two over about 32, because the entries of a
  gradient differ by orders of magnitude.
- **Finer scales supply range:** recipes with a scale per row or per block
  use E4M3 for all three operands.
:::

::: {.slide title="What Is Cast and What Stays in Higher Precision"}
[Operands and formats]{.kicker}

fp8 *training* means eight-bit operands in the GEMMs of every step. A
checkpoint stored in eight bits, or an eight-bit forward pass, is something
else.

| tensor | format | reason |
|---|---|---|
| $\mathbf{X}$, $\mathbf{W}$ of the linear layers in the blocks | E4M3 | precision |
| $\textrm{d}\mathbf{Y}$ of the same layers | E5M2, or E4M3 with fine scales | range |
| $\mathbf{Y}$, $\textrm{d}\mathbf{X}$, $\textrm{d}\mathbf{W}$ | bf16 | only operands are narrow |
| embedding, output head, normalization, attention scores | bf16 or fp32 | no weight product, or sensitive to rounding |
| loss | fp32 | as in mixed precision |
| master weights, AdamW moments | fp32 | they accumulate increments smaller than a step of a narrow format |
:::

::: {.slide title="A Cast: Scale, Saturation, Underflow"}
[Casting to fp8]{.kicker}

The scale $s = \textrm{amax}/Q$ puts the largest magnitude of a tile (the
tensor, a row, $1 \times 128$ or $128 \times 128$ values) on the largest
value $Q$ of the format, 448 for E4M3.

@-low-precision-fp8-quant[11-19]

::: {.d2l-note}
*Current* scaling measures the maximum on the tensor being cast, in an
extra pass. *Delayed* scaling takes the largest of the last 16 maxima and
saves the pass; an entry above $Qs$ then **saturates**. An entry
**underflows** to zero below half the smallest positive value: 460,000
times below the maximum in E4M3, 24 times in E2M1.
:::
:::

::: {.slide title="The E2M1 Grid Has Two Regimes"}
[Block-scaling error]{.kicker}

The non-negative values of E2M1 are $0,\ 0.5,\ 1,\ 1.5,\ 2,\ 3,\ 4,\ 6$,
with $Q = 6$. A block has the scale $s = \max_i |x_i|/Q$, and an entry lands
at $z = |x|/s$, where the spacing is $\Delta(z)$. With a rounding error
uniform over one spacing:

$$\mathbb{E}\bigl[(\hat{x} - x)^2\bigr] \approx \frac{s^2\,\Delta(z)^2}{12}$$

| regime | where | error | depends on the scale |
|---|---|---|---|
| relative | $z \geq 1$: spacing $2^{-m}$ times the power of two below $z$ | between $2^{-2m}/48$ and $2^{-2m}/12$ of $x^2$ | no |
| absolute | $z < 1$: spacing fixed at $\Delta_{\min} = 0.5$ | $s^2/48$ for every entry | yes |

::: {.d2l-note}
One mantissa bit ($m = 1$) gives 0.005 to 0.021 of $x^2$ in the relative
regime. For E4M3 ($m = 3$) the range is 0.0003 to 0.0013, and the opening
measured 0.0007.
:::
:::

::: {.slide title="Error against Block Size for Gaussian Values"}
[Block-scaling error]{.kicker}

::: {.cols .vc}
::: {.col}
- **Larger blocks have larger maxima:** on average 2.1, 2.8 and 3.4
  standard deviations for $K = 16$, 128 and 1,024. The scale grows, and
  more entries fall into the absolute regime.
- **Measured on $2^{20}$ values:** NMSE 0.7% for blocks of 8 and 1.3% for
  blocks of 1,024. Gaussian data is forgiving about block size.
- **The model overshoots** by 58% at $K = 8$: the block's largest entry is
  stored exactly, but is charged the widest spacing, $s^2/3$. The 5% left
  at $K = 1{,}024$ come from the top of the grid, where Gaussian values are
  not spread evenly between 4 and 6.
:::

::: {.col .fig}
@!low-precision-block-error[out=2]
:::
:::
:::

::: {.slide title="A Single Outlier Sets the Scale of Its Block"}
[Block-scaling error]{.kicker}

::: {.cols .vc}
::: {.col}
- One entry of $\rho\sigma$ among entries of standard deviation $\sigma$
  sets $s = \rho\sigma/Q$. The others land where the spacing is
  $s\Delta_{\min}$, with $\Delta_{\min} = 0.5$:

$$\textrm{NMSE} \approx \frac{\rho^2\Delta_{\min}^2}{12\,Q^2} = \frac{\rho^2}{1728}$$

- **Zeroing:** an entry below $s/4 = \rho\sigma/24$ becomes zero. The
  zeroed shares are the Gaussian probabilities of $|x| < \rho\sigma/24$.
- **The opening, explained:** an NMSE of 0.143 under one scale corresponds
  to $\rho \approx 16$. A block scale confines the damage to fifteen
  neighbours.
:::

::: {.col .fig}
@!low-precision-outlier
:::
:::
:::

::: {.slide title="MXFP4 and NVFP4: E2M1 with a Scale per Block"}
[Four-bit formats]{.kicker}

- **MXFP4:** blocks of 32 with a power-of-two scale in 8 bits, 4.25 bits
  per value. The block maximum lands between 4 and 8 on the grid and is
  clipped above 6.
- **NVFP4:** blocks of 16 with an E4M3 scale under one fp32 scale per
  tensor, 4.5 bits per value. The scale is off by at most one part in
  sixteen.
- **Fake quantization:** `fake_quant_fp4` rounds onto the grid and returns
  a wide type. It measures numerics, never speed or memory.

Its checks, and the three kinds of scale on Gaussian blocks of 16:

@!low-precision-fp4-checks
:::

::: {.slide title="Hadamard Rotation Spreads an Outlier"}
[Four-bit formats]{.kicker}

::: {.cols .vc}
::: {.col}
- **Idea:** for orthogonal $\mathbf{H}$,
  $(\mathbf{A}\mathbf{H})(\mathbf{B}\mathbf{H})^\top = \mathbf{A}\mathbf{B}^\top$,
  and a Hadamard matrix (entries $\pm 1/\sqrt{n}$) spreads one large entry
  over all coordinates.
- **Test:** a block of 16 with one outlier of $16\sigma$ becomes sixteen
  entries near $\pm 4\sigma$. None should be zeroed, but all sit in the
  coarse top of the grid.
- **Result:** the block's NMSE rises by a third. The block scale had already
  confined the outlier.
- **Evidence for the recipe** is its authors' ablation at 12B parameters,
  on the weight-gradient product only; on the other two products they
  report harm, at 1.2B.
:::

::: {.col .fig}
@!low-precision-hadamard
:::
:::
:::

::: {.slide title="Stochastic Rounding Keeps Small Contributions"}
[Four-bit formats]{.kicker}

::: {.cols .vc}
::: {.col}
- **Blind spot of rounding to nearest:** a gradient entry below half a
  grid step becomes zero in every step. The fp32 weights never receive it:
  10,000 contributions of 0.2 steps sum to zero.
- **Stochastic rounding** rounds up with probability equal to the fraction
  $f$ between two grid values. Each rounding is right on average, the
  errors largely cancel, and the sum arrives near 2,000.
- **Its cost is noise:** variance $f(1-f)$ per rounding. On average over
  $f$ this is twice the mean squared error of rounding to nearest.
- **Hence the recipe:** stochastic for gradients, which are summed over
  steps; to nearest in the forward pass.
:::

::: {.col .fig}
@!low-precision-sr-sum[out=2]
:::
:::
:::

::: {.slide title="fp8 Layers: Predictions before Training"}
[Linear layers]{.kicker}

`Fp8Linear` casts $\mathbf{X}$, $\mathbf{W}$ to E4M3 and
$\textrm{d}\mathbf{Y}$ to E5M2 in a custom backward pass. An E4M3 cast has
an NMSE near $2^{-6}/24$, an E5M2 cast near $2^{-4}/24$, and the squared
relative errors of two independently rounded operands add:

$$\sqrt{2 \cdot 2^{-6}/24} = 0.036 \textrm{ forward}, \qquad \sqrt{(2^{-4} + 2^{-6})/24} = 0.057 \textrm{ for the gradients}$$

@!low-precision-fp8-checks

::: {.d2l-note}
Both predictions hold to within a few percent, before any training run.
:::
:::

::: {.slide title="Native Products and a Staged Jump"}
[Linear layers]{.kicker}

- **Simulated** products multiply the rounded operands in fp32: the
  numerics of fp8 on any device, and never a speedup.
- **Native** products run on fp8 tensor cores. They should agree with the
  simulation up to the rounding of a bf16 output.
- **A jump:** a delayed scale has seen sixteen tensors with maxima near 1
  and then meets entries spread evenly between $-6$ and 6. Every entry
  beyond 1 should saturate, five sixths of the tensor.

@!low-precision-fp8-native

::: {.d2l-note .warn}
The cast clips without an error or a warning. A run with delayed scales
has to count its saturated entries.
:::
:::

::: {.slide title="The Four-Bit Layer and Where Formats Run Natively"}
[Linear layers]{.kicker}

- **Forward:** $\mathbf{X}$ and $\mathbf{W}$ to nearest; weights in
  $16 \times 16$ tiles, so that the forward and the input-gradient product
  read the same rounded matrix.
- **Backward:** gradients rounded stochastically; a random Hadamard matrix
  of size 16 over the tokens on both operands of the weight-gradient
  product.

::: {.d2l-note .warn}
Every four-bit number in this deck is simulated, and no four-bit speed is
quoted. On Blackwell the layer hands the same rounded operands to the
tensor cores.
:::

| GPU generation | fp8 | MXFP4, NVFP4 |
|---|---|---|
| Ampere (A100) | simulated | simulated |
| Ada (RTX 40 series), Hopper (H100) | native | simulated |
| Blackwell (B200, RTX 50 series) | native | native; path written, not yet run |
:::

::: {.slide title="The Width of a Layer Is the Intensity of Its Casts"}
[Cost model]{.kicker}

A step of $M$ tokens through an $n \times n$ layer, $M \gg n$; bf16 at
$\eta P$, fp8 $r$ times faster, casts $\kappa$ times slower than a plain
pass at bandwidth $\beta_{\textrm{mem}}$.

- **Saved** in the three GEMMs: $6Mn^2$ FLOPs, hence the time
  $(6Mn^2/\eta P)(1 - 1/r)$.
- **Spent** on casting $\mathbf{X}$ and $\textrm{d}\mathbf{Y}$: $6Mn$
  bytes (read 2, write 1 per value), hence
  $\kappa \cdot 6Mn/\beta_{\textrm{mem}}$.

$$n > n^* = \kappa\,\eta\,\frac{P}{\beta_{\textrm{mem}}}\,\frac{r}{r-1}$$

- $M$ cancels: per token, $6n^2$ FLOPs against $6n$ bytes, so $n$ is the
  arithmetic intensity of the casts.
- $P/\beta_{\textrm{mem}} \approx 164$ FLOPs per byte is the ridge point of
  the RTX 4090: $n^* \approx 330$ for ideal casts, and $550\kappa$ with the
  two transposed copies of the backward products.
:::

::: {.slide title="The Crossover, Measured"}
[Cost model]{.kicker}

::: {.cols .vc}
::: {.col}
- **One layer's training step**, $16{,}384 \times n \times n$: bf16, fp8
  with the casts a step needs, and the fp8 GEMMs alone.
- **GEMM alone:** 1.99 times bf16 at $n = 4{,}096$. The datasheet is right
  about the GEMM.
- **With casts:** slower up to $n = 2{,}048$, faster from 3,072, ahead by
  16% at 4,096. With $\eta = 1$ this corresponds to a $\kappa$ of 4 to 5,
  part of which is a compiler workaround in this build.
- **The model below** has widths 768, 2,048 and 256, all under the
  crossover.
:::

::: {.col .fig}
@!low-precision-gemm-sweep[out=2]
:::
:::
:::

::: {.slide title="Amdahl's Bound from a Profile"}
[Cost model]{.kicker}

If the cast GEMMs take a share $\phi$ of the bf16 step and become $r$ times
faster while nothing else changes, the step gains at most
$1/((1-\phi) + \phi/r)$. Both inputs come from a profile:

@!low-precision-amdahl[out=1]

::: {.d2l-note}
The ceiling is 10%, with casts that cost nothing. In fact 14 ms were saved
in the GEMMs and 28 ms spent: 18 ms of fp8 copies (a workaround for a
compiler fault in this build), 8 ms more in other kernels (where the
compiled casts run), 2 ms on the host.
:::
:::

::: {.slide title="Five Arms on One Model"}
[Training runs]{.kicker}

A decoder of 75.5M parameters (8 blocks, width 768), 20M tokens, the same
recipe in every arm; throughput is the median over steps 200 to 400 of the
compiled step.

@!low-precision-arms

::: {.d2l-note}
`tensorwise` and `rowwise` are fp8 with one scale per tensor or per row,
native. `delayed` is `Fp8Linear` with delayed scales, and `nvfp4-mlp` is
simulated NVFP4 in the feed-forward layers; neither has a comparable speed.
:::
:::

::: {.slide title="Loss near the Seed Band, Throughput below bf16"}
[Training runs]{.kicker}

Left: validation loss minus the mean of the four bf16 seeds, whose range is
shaded. Right: throughput relative to bf16, with the bound of 1.10 dashed.

@!low-precision-amdahl[out=2]

::: {.d2l-note}
fp8 is 7% slower with one scale per tensor and 30% slower with one per row,
which needs six casts per layer where a scale per tensor needs three (its
profile is not shown). The simulated four-bit run leaves the band of the
seeds and stays above it.
:::
:::

::: {.slide title="fp8 against Seed Noise"}
[Training runs]{.kicker}

If fp8 changed nothing, an fp8 run would be one more bf16 seed, and one more
seed lies within $t_3\,\hat\sigma\sqrt{1 + 1/4}$ of the mean of four with
probability 95% ($t_3 = 3.18$).

@!low-precision-seed-noise

@!low-precision-nvfp4-gap

::: {.d2l-note}
Every fp8 run ends inside the interval. Simulated NVFP4 ends outside it,
under 1% of the loss above bf16, which is the size of gap that its authors
report at scale. Four seeds cannot see a difference of 0.01 nats.
:::
:::

::: {.slide title="Delayed against Current Scaling"}
[Operand statistics]{.kicker}

Shares of saturated and of zeroed entries per operand, in parts per million,
recorded at every tenth step; dotted lines mark the end of warmup and the
start of the decay.

@!low-precision-scaling-stats[out=2]

::: {.d2l-note}
Saturation is about one in a million or less. The delayed scale underflows
as often as the current one for weights, up to an eighth more for
activations and 1.6 to 2.2 times as often for the gradient, whose maximum
fluctuates from batch to batch. Harmless here; the danger is a jump, so log
the saturation.
:::
:::

::: {.slide title="Published Recipes at Scale"}
[Recipes]{.kicker}

Reported loss gaps: DeepSeek-V3's fp8 within 0.25% of bf16; NVFP4 below 1%
of fp8 in the stable phase and about 1.5% in the decay, at 12B parameters
and 10T tokens.

| recipe | operands and scales | additions | kept in higher precision |
|---|---|---|---|
| DeepSeek-V3 (fp8) | E4M3 everywhere; $1 \times 128$ tiles for activations, $128 \times 128$ blocks for weights | partial sums to fp32 every 128 elements | embedding, head, expert gating, normalization, attention |
| NVFP4 pretraining | NVFP4 everywhere; weights in $16 \times 16$ tiles | stochastic rounding of gradients; Hadamard on the weight-gradient operands | first two and last eight blocks, embedding, head, normalization, attention scores |
| Nemotron 3 | the same, on native four-bit products | the same | last 15% of the network, attention projections |
:::

::: {.slide title="Check: Three Quick Calculations"}
[Check]{.kicker}

1. A block of 16 holds one entry of $12\sigma$ among Gaussian entries.
   Estimate the E2M1 error of the other fifteen, and the size below which
   an entry becomes zero.
2. In a profile the GEMMs that fp8 would replace take 40% of the step, and
   fp8 runs them twice as fast. What is the largest possible speedup?
3. A delayed scale has seen maxima near 1. The next tensor has entries
   spread evenly between $-4$ and 4. Which share saturates?

::: {.d2l-note .fragment .fade-up}
**Answers.** (1) $\rho^2/1728 = 144/1728 \approx 0.08$; entries below
$\rho\sigma/24 = \sigma/2$ become zero. (2) $1/(0.6 + 0.2) = 1.25$, before
any cast is paid for. (3) Every entry beyond 1 in magnitude: three
quarters.
:::
:::

::: {.slide title="Summary: What Decides Error and Speed"}
[Takeaways]{.kicker}

| question | rule | measured here |
|---|---|---|
| error of a cast | set by the scale: relative regime up to $2^{-2m}/12$, absolute regime $s^2/48$ | E4M3 0.0007; E2M1 0.143 with one scale, 0.009 in blocks of 16 |
| an outlier of $\rho\sigma$ | NMSE $\rho^2/1728$ on the rest of its block | within 2% up to $\rho = 24$ |
| gradients in four bits | round stochastically | sum of 10,000 small contributions: 0 to nearest, about 2,000 stochastic |
| loss in fp8 | E4M3 operands, E5M2 or fine scales for $\textrm{d}\mathbf{Y}$ | inside the interval of four bf16 seeds |
| loss in NVFP4 | blocks of 16, parts of the model in bf16 | simulated: under 1% above bf16 |
| speed of fp8 | needs layers wider than $n^*$ and a large GEMM share $\phi$ | faster only from $n = 3{,}072$; $\phi = 0.20$, bound 1.10, measured 0.93 |
:::
